"""Qwen and WeVisOne proposals, SAM refinement and guarded DarkFusion annotation writes.

No widgets or model instances are constructed at import time. The Auto Label tab loads each model on demand.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from darkfusion_annotations import BoundingBox, class_name_index
from darkfusion_dataset_operations import label_file_version, write_label_text_atomic
from darkfusion_environment import model_directory
from prediction_size_filter import prediction_size_allowed_xyxy

logger = logging.getLogger(__name__)
MODEL_DIR = Path(model_directory(Path(__file__).resolve().parent / "Sam"))
_local_qwen = MODEL_DIR / "Qwen3-VL-2B-Instruct"
if os.name == "nt" and not _local_qwen.is_dir() and Path("D:/AI/Qwen3-VL-2B-Instruct").is_dir():
    _local_qwen = Path("D:/AI/Qwen3-VL-2B-Instruct")
QWEN = Path(os.getenv("QWEN_VL_PATH") or _local_qwen)
_local_wevis = MODEL_DIR / "WeVisOne-VL-4B"
if os.name == "nt" and not _local_wevis.is_dir() and Path("D:/AI/WeVisOne-VL-4B").is_dir():
    _local_wevis = Path("D:/AI/WeVisOne-VL-4B")
WEVISONE = Path(os.getenv("WEVISONE_VL_PATH") or _local_wevis)
SAM = MODEL_DIR / "sam3.pt"
MODE_TASKS = {"boxes": "detect", "segmentation": "segment", "obb": "obb", "keypoints": "pose"}
TASKS = ("detect", "segment", "obb", "pose")
SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
PEOPLE = {"enemy", "person", "player", "human", "character", "enemy player"}


def _image_paths(source):
    source = Path(source)
    if source.is_file():
        return [source] if source.suffix.lower() in SUFFIXES else []
    return sorted(p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in SUFFIXES)


def _scaled_roi_bounds(bounds, reference, width, height):
    if not isinstance(bounds, (list, tuple)) or len(bounds) != 4:
        return None
    try:
        x, y, w, h = (float(v) for v in bounds)
        rw, rh = reference
        if rw <= 0 or rh <= 0:
            return None
        x, w = x * width / rw, w * width / rw
        y, h = y * height / rh, h * height / rh
        x, y = max(0, min(x, width)), max(0, min(y, height))
        w, h = max(0, min(w, width - x)), max(0, min(h, height - y))
        return (x, y, x + w, y + h) if w > 0 and h > 0 else None
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _scaled_roi_bounds_list(bounds, reference, width, height):
    if isinstance(bounds, (list, tuple)) and len(bounds) == 4 and all(
            isinstance(v, (int, float)) for v in bounds):
        bounds = [bounds]
    return [v for v in (_scaled_roi_bounds(b, reference, width, height) for b in (bounds or [])) if v]


def _row_bounds(line, size):
    obj = BoundingBox.from_str(line)
    if obj is None:
        raise ValueError("Unrecognized existing label. Kept the file unchanged.")
    points = obj.segmentation or obj.obb
    if points:
        xs, ys = points[::2], points[1::2]
        bounds = min(xs), min(ys), max(xs), max(ys)
    else:
        x, y, w, h = obj.x_center, obj.y_center, obj.width, obj.height
        bounds = x-w/2, y-h/2, x+w/2, y+h/2
    return obj.class_id, tuple(v * d for v, d in zip(bounds, size * 2))


def _write_merged_labels(label_path, new_rows, selected_ids, overwrite, *,
                         size=(1, 1), rois=(), expected=None):
    """Merge rows without damaging mixed-format labels or failed predictions."""
    if not new_rows:
        return
    old = label_path.read_bytes().decode("utf-8") if label_path.exists() else ""
    body = old.removeprefix("\ufeff")
    kept = []
    for line in body.splitlines(keepends=True):
        if overwrite and line.strip() and not line.lstrip().startswith("#"):
            cid, bounds = _row_bounds(line, size)
            if cid in selected_ids and _touches(bounds, rois):
                continue
        kept.append(line)
    existing = {" ".join(line.split()) for line in kept}
    extra = [row for row in new_rows if " ".join(row.split()) not in existing]
    if not extra:
        return
    eol = "\r\n" if "\r\n" in old else "\n"
    prefix = "".join(kept)
    if prefix and not prefix.endswith(("\n", "\r")):
        prefix += eol
    text = old[:len(old)-len(body)] + prefix + eol.join(extra) + eol
    if expected is not None and label_file_version(label_path) != expected:
        raise RuntimeError("Label file changed while inference was running")
    write_label_text_atomic(label_path, text)


def _ground_images(paths, grounder, prompt, batch_size, canceled, *, skip_blanks=False):
    """Only batch grounding. Snapshot each label before the GPU sees its image."""
    import torch
    cursor = 0
    while cursor < len(paths) and not canceled():
        group = []
        for path in paths[cursor:cursor + batch_size]:
            if canceled():
                return
            label = path.with_suffix(".txt")
            before = label_file_version(label)
            # An explicitly empty label marks a negative. A missing file is
            # still eligible for auto-labeling.
            if skip_blanks and before[2] is not None and (
                    before[2] == 0 or not label.read_bytes().removeprefix(b"\xef\xbb\xbf").strip()):
                group.append((path, before, None))
                continue
            with Image.open(path) as src:
                image = ImageOps.exif_transpose(src).convert("RGB")
            group.append((path, before, image))
        images = [image for _, _, image in group if image is not None]
        if not images:
            replies = []
        elif len(images) == 1:
            replies = [grounder(images[0], prompt)]
        else:
            try:
                replies = grounder.generate_batch(images, prompt)
            except torch.cuda.OutOfMemoryError:
                logger.warning("Insufficient VRAM for vision batch. Retrying one image at a time.")
                batch_size = 1
            if batch_size == 1:
                # Retry after releasing the exception traceback, using the original
                # label versions so edits during the failed batch stay protected.
                replies = []
                for image in images:
                    if canceled():
                        return
                    replies.append(grounder(image, prompt))
        if len(replies) != len(images):
            raise RuntimeError("Vision response count differs from the image count. No batch labels saved.")
        responses = iter(replies)
        for path, before, image in group:
            if canceled():
                return
            yield path, before, image, next(responses) if image is not None else None
        cursor += len(group)


def run_qwen_auto_label(image_directory, class_names, config=None, *, overwrite=False,
                        progress_callback=None, preview_callback=None,
                        canceled=lambda: False, limit=0):
    """Keep the optional OCR worker alive only during the current job."""
    from contextlib import ExitStack
    config = dict(config or {})
    with ExitStack() as stack:
        reader = None
        if config.get("ignore_teammates") and config.get("nameplate_ocr"):
            from darkfusion_nameplate_ocr import NameplateReader
            reader = NameplateReader()
            stack.callback(reader.close)
        return _run_qwen_job(image_directory, class_names, config, overwrite, progress_callback,
                             preview_callback, canceled, limit, reader)


def _run_qwen_job(image_directory, class_names, config, overwrite, progress_callback,
                  preview_callback, canceled, limit, reader):
    """Run vision grounding followed by SAM and write guarded DarkFusion labels.

    All project policy is supplied by ``config``. Models are loaded in the worker,
    never at import time. A failed or empty image leaves its existing label file
    untouched, even when overwrite is enabled.
    """
    config = dict(config or {})
    names = [str(x).strip() for x in class_names]
    project_names = list(config.get("project_class_names") or names)
    ids = [class_name_index(name, project_names) for name in names]
    if (not names or not all(names) or None in ids or len(set(ids)) != len(names)
            or len({str(n).strip().casefold() for n in project_names}) != len(project_names)):
        raise ValueError("Select distinct classes from the active project.")
    task = str(config.get("task", "segment")).lower()
    if task not in TASKS:
        raise ValueError(f"Unsupported vision annotation task: {task}")
    source = Path(image_directory)
    paths = _image_paths(source)
    if limit:
        paths = paths[:int(limit)]
    if not paths:
        raise ValueError(f"No supported images found in {source}")
    device = str(config.get("device") or ("cuda" if _cuda_available() else "cpu"))
    backend = str(config.get("backend", "local")).lower()
    engine = "WeVisOne" if backend == "wevisone" else "Qwen"
    gameplay = bool(config.get("gameplay", False))
    sam_first = backend == "wevisone" and config.get("sam_first", True)
    sam_path = Path(config.get("sam_path") or SAM)
    half = bool(config.get("fp16", True))
    imgsz = int(config.get("imgsz", 640))
    if backend == "local":
        grounder = Qwen(Path(config.get("qwen_path") or QWEN), device)
    elif backend == "wevisone":
        if task == "pose":
            raise ValueError("WeVisOne supports boxes, segmentation and OBB. Select Qwen for keypoints.")
        grounder = WeVisOne(Path(config.get("wevisone_path") or WEVISONE), device, names, gameplay)
        if sam_first:
            grounder = SamFirst(grounder, sam_path, device, half, imgsz,
                                float(config.get("sam_conf", .35)), canceled)
    else:
        raise ValueError("Unknown vision backend")
    batch_size = 1
    if device.startswith("cuda"):
        batch_size = max(1, min(8, int(config.get("batch_size", 1))))
    masker = None if sam_first else Masker(sam_path, device, half=half, imgsz=imgsz)
    marker_filter = None
    if config.get("ignore_teammates") or (backend == "wevisone" and gameplay):
        from darkfusion_teammate_review import TeammateMarkerClassifier
        marker_filter = TeammateMarkerClassifier("cpu")
        marker_filter.nameplate_reader = reader
    roi = dict(config.get("roi_inference") or {})
    if roi.get("enabled"):
        ref = roi.get("reference_size")
        if not ref or not (roi.get("bounds_list") or roi.get("bounds")):
            raise ValueError("The selected ROI is incomplete")
        # Scale each image's ROI after its dimensions are known.
    keypoints = list(config.get("keypoints") or [])
    rules = config.get("class_thresholds") or {}
    if not rules:
        threshold_path = Path(config.get("thresholds_path") or Path(__file__).with_name("class_thresholds.json"))
        if threshold_path.is_file():
            try:
                loaded = json.loads(threshold_path.read_text(encoding="utf-8"))
                rules = loaded if isinstance(loaded, dict) else {}
            except (OSError, ValueError):
                logger.warning("Could not read class threshold policy %s", threshold_path)
    errors = 0
    last_error = ""
    total = len(paths)
    prompt = grounder.prompt if backend == "wevisone" else prompt_for(
        names, task, gameplay, fragments=bool(config.get("recover", True)))
    stream = _ground_images(paths, grounder, prompt, batch_size, canceled,
                            skip_blanks=task == "pose")
    for index, (image_path, before, image, reply) in enumerate(stream, 1):
        if canceled():
            break
        if image is None:
            if progress_callback:
                progress_callback(index, total)
            continue
        label_path = image_path.with_suffix(".txt")
        try:
            current_rois = (_scaled_roi_bounds_list(
                roi.get("bounds_list") or roi.get("bounds"), roi.get("reference_size"),
                image.width, image.height) if roi.get("enabled") else [])
            if roi.get("enabled") and not current_rois:
                raise ValueError("Selected ROI does not intersect this image.")
            unconfirmed = []
            if sam_first:
                candidates, raw = reply
                proposals, unconfirmed = grounder.verify(
                    image, candidates, raw, recheck=config.get("sam_recheck", True))

                def image_masker(im, proposal, masks=candidates):
                    return masks[proposal]
            else:
                proposals = (grounder.proposals(reply, image.size) if backend == "wevisone"
                             else parse_reply(reply, names, *image.size))
                image_masker = masker
            filters = dict(
                threshold=float(config.get("teammate_threshold", .53)), ocr=True,
                min_px=float(config.get("min_size_px", 0)),
                max_fraction=float(config.get("max_percent", 1)), rois=current_rois,
                canceled=canceled, rules=rules)
            accepted, rejected = annotate(
                image, proposals, names, task, image_masker, marker_filter,
                keypoints=keypoints, grounder=grounder,
                recover=not sam_first and bool(config.get("recover", True)), **filters)
            rejected.extend(unconfirmed)
            if backend == "wevisone" and not overwrite and accepted and before[2]:
                # Keep original annotations when merging, even if the new geometry differs slightly.
                existing = [_row_bounds(line, image.size)
                            for line in label_path.read_text(encoding="utf-8-sig").splitlines()
                            if line.strip() and not line.lstrip().startswith("#")]
                accepted = [(p, mask, row) for p, mask, row in accepted
                            if not any(cid == ids[p.cls] and _box_overlap(p.box, box) >= .50
                                       for cid, box in existing)]
            if canceled():
                break
            # Avoid clearing an existing person's label when another person
            # in the same image has valid keypoints but this one has none.
            incomplete = any(reason == "no usable keypoints" for _, reason in rejected)
            if incomplete and overwrite and before[2]:
                logger.info("Skipped incomplete pose overwrite for %s", image_path)
            elif accepted:
                project_ids = {ids[p.cls] for p, _, _ in accepted}
                rows = [str(ids[p.cls]) + row[row.index(" "):] for p, _, row in accepted]
                _write_merged_labels(label_path, rows, project_ids, bool(overwrite),
                                     size=image.size, rois=current_rois, expected=before)
            if preview_callback:
                preview_callback(str(image_path), image, accepted, rejected, names, task)
        except Exception as exc:
            logger.exception("%s auto-label failed for %s", engine, image_path)
            errors += 1
            last_error = f"{image_path.name} — {exc}"
        if progress_callback:
            progress_callback(index, total)
    if errors:
        raise RuntimeError(f"{engine} failed on {errors} image(s). Last failure on {last_error}")
    return not canceled()


def _cuda_available():
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


@dataclass(frozen=True)
class Proposal:
    cls: int
    box: tuple[int, int, int, int]  # pixel xyxy, exclusive right and bottom
    head: tuple[int, int] | None = None
    parts: tuple = ()
    sam_score: float | None = None


def class_list(text):
    names = [s.strip() for s in text.split(",")]
    if not all(names) or len({n.casefold() for n in names}) != len(names):
        raise ValueError("Enter distinct, non-empty class names in project order.")
    return names


GAMEPLAY_PROMPT = ("This is a gameplay screenshot. For people include only visible live enemy players, "
                   "including small distant ones and partial views. Exclude teammates with overhead "
                   "names or squad markers, corpses, first-person hands or guns, HUD icons, portraits, "
                   "targets, and scenery. Do not guess hidden parts. ")


def prompt_for(names, task, gameplay, *, fragments=False):
    msg = f"Locate every instance of these classes: {json.dumps(names)}. Use these exact labels. "
    if gameplay:
        msg += GAMEPLAY_PROMPT
    else:
        msg += "Include small and partially visible objects. "
    template = {"bbox_2d": [100, 200, 300, 500], "label": names[0]}
    if task == "pose":
        template["head"] = [200, 230]
        msg += "Give the center of the visible head from any angle in head. Use null if hidden. "
    if fragments:
        msg += ("Use ONE box around all visible parts of each object, even across bars, a sight or cover. "
                "For a disconnected visible part of that same object only, optionally add its tight "
                "box to parts_2d (an array of boxes). Never group separate people or infer hidden parts. ")
    return (msg + "Return only a JSON array, one object per instance, [] if none. "
            "Use tight [left,top,right,bottom] boxes and coordinates normalized to 0-1000. "
            f"Format example only: {json.dumps([template])}")


def _json_reply(text):
    raw = text.strip()
    if raw.startswith("```") and raw.endswith("```"):
        raw = raw[3:-3].strip().removeprefix("json").strip()
    return json.loads(raw)


def parse_reply(text, names, width, height):
    rows = _json_reply(text)
    if not isinstance(rows, list):
        raise ValueError("Expected an array of objects.")
    found = []
    for item in rows:
        if not isinstance(item, dict) or not isinstance(item.get("label"), str):
            raise ValueError("Missing class label.")
        cls = class_name_index(item["label"], names)
        if cls is None:
            raise ValueError(f"Unexpected class {item['label']!r}")
        def coords(values, length):
            if not isinstance(values, list) or len(values) != length or not all(
                    type(x) in (int, float) and 0 <= x <= 1000 for x in values):
                raise ValueError("Expected finite 0-1000 image coordinates.")
            return [x * dim / 1000 for x, dim in zip(values, [width, height] * 2)]
        x1, y1, x2, y2 = coords(item.get("bbox_2d"), 4)
        if x2 <= x1 or y2 <= y1:
            raise ValueError("Inverted or empty box.")
        box = math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2)
        head = None
        if _valid_point(item.get("head")):
            x, y = coords(item["head"], 2)
            if x1 <= x < x2 and y1 <= y < y2:
                head = int(x), int(y)
        parts = item.get("parts_2d") or []
        if not isinstance(parts, list) or len(parts) > 12:
            raise ValueError("Invalid component list.")
        fragments = []
        for part in parts:
            l, t, r, b = coords(part, 4)
            # A separate person outside the main box is never a fragment.
            if x1 <= l < r <= x2 and y1 <= t < b <= y2:
                fragments.append((math.floor(l), math.floor(t), math.ceil(r), math.ceil(b)))
        found.append(Proposal(cls, box, head, tuple(fragments)))
    return found


def _wevis_runtime():
    """Use the bundled SDK, never executable code from a chosen model directory."""
    import wevisone_vl
    return wevisone_vl


def _wevis_reply(text, queries, names):
    """Map complete native detection records into the shared 0–1000 box schema."""
    records = re.split(r"</box>\s*,?\s*", text.strip())
    if records[-1] or len(records) != len(queries) + 1:
        raise ValueError("Incomplete WeVisOne response. No labels saved for this image.")
    rows, seen = [], set()
    for record in records[:-1]:
        match = re.fullmatch(r"<ref>([^<>]+)</ref>\s*<box>(.*)", record, re.S)
        idx = class_name_index(match[1].strip(), queries) if match else None
        if idx is None or idx in seen:
            raise ValueError("Unexpected or duplicate WeVisOne class.")
        seen.add(idx)
        boxes = match[2].strip()
        if boxes.casefold() == "none":
            continue
        for item in boxes.split(","):
            if not re.fullmatch(r"(?:<[0-9]{1,4}>){4}", item.strip()):
                raise ValueError("Invalid WeVisOne box coordinates.")
            rows.append(dict(label=names[idx], bbox_2d=list(map(int, re.findall(r"[0-9]+", item)))))
    return json.dumps(rows)


class WeVisOne:
    def __init__(self, path, device, names, gameplay):
        for asset in ("model.safetensors", "mask_decoder.pt"):
            if not (path / asset).is_file():
                raise FileNotFoundError(f"Select a complete WeVisOne-VL-4B folder. Missing {path / asset}")
        self.names = names
        self.queries = names.copy()
        people = [i for i, name in enumerate(names) if _on_person(name)]
        if gameplay and len(people) == 1 and names[people[0]].casefold() in PEOPLE:
            self.queries[people[0]] = "person"
        sdk = _wevis_runtime()
        self.prompt = (GAMEPLAY_PROMPT if gameplay else "") + sdk.build_prompt("detection", self.queries)
        self.model = sdk.WeVisOneVL(str(path.resolve()), backend="transformers", device=device)

    def generate_batch(self, images, prompt):
        results = self.model.predict_batch(images, task="detection", prompt=prompt,
                                           temperature=0., max_new_tokens=1024)
        return [result.response for result in results]

    def __call__(self, image, prompt):
        return self.generate_batch([image], prompt)[0]

    def proposals(self, reply, size):
        return parse_reply(_wevis_reply(reply, self.queries, self.names), self.names, *size)


class Qwen:
    def __init__(self, path, device):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        if not Path(path).is_dir():
            raise FileNotFoundError(f"Choose a local Qwen3-VL model folder. Missing {path}")
        self.device = device
        self.processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        self.processor.tokenizer.padding_side = "left"
        dtype = torch.float32
        if device == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            path, local_files_only=True, dtype=dtype, use_safetensors=True).to(device).eval()

    def __call__(self, image, prompt):
        return self.generate_batch([image], prompt)[0]

    def generate_batch(self, images, prompt, *, max_new_tokens=1024):
        import torch
        chats = []
        for image in images:
            view = image.copy()
            view.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
            content = [{"type": "image", "image": view}, {"type": "text", "text": prompt}]
            chats.append([{"role": "user", "content": content}])
        batch = self.processor.apply_chat_template(
            chats, tokenize=True, add_generation_prompt=True, return_dict=True,
            processor_kwargs={"padding": True}, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            tokens = self.model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False)
        return self.processor.batch_decode(tokens[:, batch["input_ids"].shape[-1]:],
                                           skip_special_tokens=True)


class Masker:
    def __init__(self, path, device, *, half=True, imgsz=640):
        from ultralytics import SAM as SAMModel
        from darkfusion_inference import normalize_sam_imgsz
        if not path.is_file() or "sam3" not in path.stem:
            raise ValueError("Choose a local SAM 3.1 checkpoint with sam3 in its filename.")
        self.model = SAMModel(str(path.resolve()))
        self.options = dict(verbose=False, device=device, imgsz=normalize_sam_imgsz(imgsz), save=False)
        if device == "cuda" and half:
            self.options["quantize"] = 16

    def __call__(self, image, proposal):
        import torch
        bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        x1, y1, x2, y2 = proposal.box
        with torch.inference_mode():
            result = self.model.predict(source=bgr, bboxes=[[x1, y1, x2-1, y2-1]], **self.options)[0]
        if result.masks is None or not len(result.masks.data):
            return None
        mask = (result.masks.data[0].detach().cpu().numpy() > .5).astype(np.uint8)
        if mask.shape != bgr.shape[:2]:
            mask = cv2.resize(mask, image.size, interpolation=cv2.INTER_NEAREST)
        return mask


def _box_overlap(a, b):
    intersection = (max(0, min(a[2], b[2]) - max(a[0], b[0])) *
                    max(0, min(a[3], b[3]) - max(a[1], b[1])))
    area_a = (a[2]-a[0]) * (a[3]-a[1])
    area_b = (b[2]-b[0]) * (b[3]-b[1])
    return intersection / max(1, area_a + area_b - intersection)


class SamFirst:
    """SAM owns geometry. WeVisOne confirms class and location without rewriting masks."""
    def __init__(self, verifier, path, device, half, imgsz, confidence, canceled):
        from darkfusion_sam import create_sam_semantic_predictor
        from darkfusion_inference import normalize_sam_imgsz
        if not path.is_file() or "sam3" not in path.stem:
            raise ValueError("Select the local SAM 3.1 checkpoint.")
        if not 0 < confidence <= 1:
            raise ValueError("Invalid SAM confidence.")
        self.verifier = verifier
        self.prompt = verifier.prompt
        self.confidence = confidence
        self.canceled = canceled
        self.predictor = create_sam_semantic_predictor(
            path.resolve(), device, normalize_sam_imgsz(imgsz), half=half, confidence=confidence)

    def candidates(self, image):
        import torch
        bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        with torch.inference_mode():
            result = self.predictor(source=bgr, text=self.verifier.queries)[0]
        if result.masks is None:
            return {}
        scores = result.boxes.conf.detach().cpu().numpy()
        classes = result.boxes.cls.detach().cpu().numpy()
        masks = (result.masks.data.detach().cpu().numpy() > .5).astype(np.uint8)
        if not len(scores) == len(classes) == len(masks):
            raise RuntimeError("SAM search masks and scores are misaligned.")
        candidates = {}
        for idx in np.argsort(-scores):
            if self.canceled():
                break
            if not math.isfinite(scores[idx]) or float(scores[idx]) + 1e-7 < self.confidence:
                continue
            cls = int(classes[idx])
            if cls != classes[idx] or not 0 <= cls < len(self.verifier.queries):
                raise ValueError("SAM returned an unknown prompt index.")
            mask = masks[idx]
            if mask.shape != bgr.shape[:2]:
                mask = cv2.resize(mask, image.size, interpolation=cv2.INTER_NEAREST)
            x, y, w, h = cv2.boundingRect(mask)
            box = x, y, x+w, y+h
            if min(w, h) < 2 or any(cls == p.cls and _box_overlap(box, p.box) >= .5 for p in candidates):
                continue
            candidates[Proposal(cls, box, sam_score=float(scores[idx]))] = mask
        return candidates

    def generate_batch(self, images, prompt):
        groups = []
        for image in images:
            if self.canceled():
                return [(None, None)] * len(images)
            groups.append(self.candidates(image))
        nonempty = [im for im, group in zip(images, groups) if group]
        if self.canceled():
            return [(None, None)] * len(images)
        replies = self.verifier.generate_batch(nonempty, prompt) if nonempty else []
        if len(replies) != len(nonempty):
            raise RuntimeError("WeVisOne response count differs from the number of nonempty images.")
        responses = iter(replies)
        return [(group, next(responses) if group else None) for group in groups]

    def __call__(self, image, prompt):
        return self.generate_batch([image], prompt)[0]

    def verify(self, image, candidates, raw, *, recheck):
        if not candidates:
            return [], []
        detections = self.verifier.proposals(raw, image.size)
        # One full-frame detection can confirm at most one SAM instance.
        proposals = list(candidates)
        pairs = [(_box_overlap(p.box, det.box), i, j)
                 for i, p in enumerate(proposals) for j, det in enumerate(detections)
                 if p.cls == det.cls]
        matched, used = set(), set()
        for overlap, i, j in sorted(pairs, reverse=True):
            if overlap < .45:
                break
            if i not in matched and j not in used:
                matched.add(i)
                used.add(j)
        confirmed, rejected = [], []
        for i, p in enumerate(proposals):
            if self.canceled():
                break
            if i in matched or (recheck and self._confirm_crop(image, p)):
                confirmed.append(p)
            else:
                rejected.append([i, "WeVisOne did not confirm"])
        return confirmed, rejected

    def _confirm_crop(self, image, p):
        # Keep surrounding cover and overhead markers in the second view.
        x, y, r, b = p.box
        pad = max(40, max(r-x, b-y))
        left, top = max(0, x-pad), max(0, y-pad)
        crop = image.crop((left, top, min(image.width, r+pad), min(image.height, b+pad)))
        if crop.size == image.size:
            return False
        reply = self.verifier(crop, self.prompt)
        local = x-left, y-top, r-left, b-top
        return any(d.cls == p.cls and _box_overlap(local, d.box) >= .50
                   for d in self.verifier.proposals(reply, crop.size))


def xywh(mask):
    x, y, w, h = cv2.boundingRect(mask)
    height, width = mask.shape
    return [(x+w/2)/width, (y+h/2)/height, w/width, h/height]


def label_row(task, proposal, mask, keypoints=None):
    """Return one normalized YOLO row per instance. Never join different prompts."""
    height, width = mask.shape
    if not np.any(mask):
        raise ValueError("Empty mask")
    if task == "segment":
        from darkfusion_sam import bridged_segment_line
        row = bridged_segment_line(proposal.cls, mask, width, height)
        if not row or len(row.split()) < 7:
            raise ValueError("Degenerate segment")
        poly = np.rint(np.array(row.split()[1:], float).reshape(-1, 2) * [width, height]).astype(np.int32)
        if cv2.contourArea(poly) < 1:
            raise ValueError("Segment has no area")
        return row
    if task == "obb":
        rect = cv2.minAreaRect(cv2.findNonZero(mask))
        if min(rect[1]) < 1:
            raise ValueError("Degenerate oriented box")
        corners = cv2.boxPoints(rect)
        values = np.clip(corners / [width, height], 0, 1).ravel()
    elif task in ("detect", "pose"):
        values = xywh(mask)
        if task == "pose":
            x, y = proposal.head or (0, 0)
            if keypoints is not None:
                values.extend(v for point in keypoints for v in point)
            else:
                values += [x/width, y/height, 2] if proposal.head and mask[y, x] else [0, 0, 0]
    else:
        raise ValueError(f"Unsupported task {task}")
    return str(proposal.cls) + " " + " ".join(f"{v:.8f}" for v in values)


def preview_array(image, accepted, names, task):
    """Create the compact BGR preview consumed by the existing editor signal."""
    canvas = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR).copy()
    for index, (proposal, mask, row) in enumerate(accepted):
        color = ((78, 225, 129), (50, 193, 255), (255, 143, 110))[index % 3]
        if task == "segment":
            values = np.asarray(row.split()[1:], dtype=float).reshape(-1, 2)
            points = np.rint(values * [canvas.shape[1], canvas.shape[0]]).astype(np.int32)
            overlay = canvas.copy()
            cv2.fillPoly(overlay, [points], color)
            cv2.addWeighted(overlay, .28, canvas, .72, 0, canvas)
            cv2.polylines(canvas, [points], True, color, 2)
        else:
            x, y, w, h = cv2.boundingRect(mask)
            cv2.rectangle(canvas, (x, y), (x + w - 1, y + h - 1), color, 2)
        x, y = cv2.boundingRect(mask)[:2]
        cv2.putText(canvas, str(names[proposal.cls]), (x, max(16, y - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2, cv2.LINE_AA)
    return canvas



def _on_person(name):
    return name.casefold() in PEOPLE or any(
        token in name.casefold() for token in ("person", "player", "enemy", "character")
    )


def _recover_visible_parts(image, p, mask, proposals, masker, canceled):
    """Only add SAM-supported islands from this prompt. Never synthesize a hidden body."""
    w, h = image.size
    x1, y1, x2, y2 = p.box
    combined = mask.copy()
    core_area = int(mask.sum())
    dx, dy = max(3, round(.18*(x2-x1))), max(2, round(.06*(y2-y1)))
    wider = (max(0, x1-dx), max(0, y1-dy), min(w, x2+dx), min(h, y2+dy))
    # Re-prompt with context to recover an island cut off by the initial box.
    # Only take disconnected pieces, never extra background around the core.
    for box in (*p.parts, wider):
        if canceled() or min(box[2]-box[0], box[3]-box[1]) < 2 or box == p.box:
            continue
        candidate = masker(image, Proposal(p.cls, box))
        if candidate is None:
            continue
        if box == wider and np.count_nonzero(candidate & mask) < .75 * core_area:
            continue
        n, cc, stats, _ = cv2.connectedComponentsWithStats(candidate, connectivity=8)
        for k in range(1, n):
            x, y, width, height, area = stats[k].tolist()
            if area < 3 or area > .65 * core_area:
                continue
            island = cc == k
            if np.any(island & mask):
                continue
            l, t, r, b = box
            if island[t:b, l:r].sum() < .75*area:
                continue
            if any(other is not p and island[other.box[1]:other.box[3],
                                            other.box[0]:other.box[2]].sum() > .25*area
                   for other in proposals):
                continue
            combined[island] = 1
    return combined


def _valid_point(pair):
    return (isinstance(pair, list) and len(pair) == 2
            and all(type(v) in (int, float) and 0 <= v <= 1000 for v in pair))


def _pose_points(image, mask, names, grounder):
    """Use a separate crop per instance. Missing or ignored slots stay in project order."""
    x, y, w, h = cv2.boundingRect(mask)
    crop = image.crop((x, y, x+w, y+h))
    wanted = {str(i): name for i, name in enumerate(names) if name}
    points = [(0, 0, 0)] * len(names)
    if not wanted:
        return points
    prompt = ("Locate the visible landmarks on the main subject in this tight crop. "
              "Return only a JSON object mapping each listed numeric ID to [x,y] in "
              "0-1000 coordinates relative to this crop. Use null for hidden or uncertain "
              "points. Never infer hidden joints. Landmark IDs " + json.dumps(wanted))
    raw = grounder(crop, prompt)
    try:
        reply = _json_reply(raw)
    except json.JSONDecodeError:
        return points
    if not isinstance(reply, dict) or set(reply) - set(wanted):
        return points
    for key, pair in reply.items():
        # Qwen can return the string "null" as well as JSON null. Leave
        # uncertain or malformed slots invisible, never shift landmark IDs.
        if not _valid_point(pair):
            continue
        px = x + min(w-1, int(pair[0]*w/1000))
        py = y + min(h-1, int(pair[1]*h/1000))
        if mask[py, px]:
            points[int(key)] = px/image.width, py/image.height, 2
    return points


def annotate(image, proposals, names, task, masker, marker_filter=None, *,
             threshold=.90, ocr=False, keypoints=None, grounder=None, recover=False,
             min_px=0., max_fraction=1., rois=(), canceled=lambda: False, rules=None):
    from darkfusion_sam import validate_sam_mask_for_bbox
    rejected, accepted = [], []
    ignored = set()
    ids = [i for i, p in enumerate(proposals) if _on_person(names[p.cls])]
    if marker_filter is not None and ids:
        bounds = [np.divide(proposals[i].box, image.size*2).tolist() for i in ids]
        rejected_indices = marker_filter.friendly_indices(
            [image], [bounds], threshold=threshold, batch_size=96, ocr=ocr
        )[0]
        ignored = {ids[i] for i in rejected_indices}
        if getattr(marker_filter, "last_ocr_error", ""):
            logger.warning("Teammate OCR unavailable, visual checks active: %s", marker_filter.last_ocr_error)
    for i, p in enumerate(proposals):
        if canceled():
            break
        if i in ignored:
            rejected.append([i, "possible teammate marker"])
            continue
        if min(p.box[2]-p.box[0], p.box[3]-p.box[1]) < 2:
            rejected.append([i, "subpixel box"])
            continue
        if not _touches(p.box, rois):
            rejected.append([i, "outside ROI"])
            continue
        cfg = (rules or {}).get(names[p.cls], {})
        mask = masker(image, p)
        if not validate_sam_mask_for_bbox(
                None, mask, p.box, names[p.cls], min_area=int(cfg.get("sam3_min_area", 20)),
                max_area_multiplier=float(cfg.get("sam3_max_area_mult", 3.0))):
            rejected.append([i, "SAM mask missing or inconsistent with box"])
            continue
        if recover and (p.parts or _on_person(names[p.cls])):
            mask = _recover_visible_parts(image, p, mask, proposals, masker, canceled)
        x, y, w, h = cv2.boundingRect(mask)
        box = x, y, x+w, y+h
        if (w*h < float(cfg.get("min_area_frac", .0005)) * image.width * image.height
                or max(w/h, h/w) > float(cfg.get("max_ar", 8.0))):
            rejected.append([i, "class area or aspect ratio"])
            continue
        if not _touches(box, rois) or not prediction_size_allowed_xyxy(
                box, *image.size, min_size_px=min_px, max_percent=max_fraction):
            rejected.append([i, "outside ROI or size range"])
            continue
        if any(np.count_nonzero(mask & old) > (.55 if other.cls == p.cls else .80)
               * np.count_nonzero(mask | old) for other, old, _ in accepted):
            rejected.append([i, "duplicate mask"])
            continue
        if canceled():
            break
        points = _pose_points(image, mask, keypoints, grounder) if task == "pose" and keypoints else None
        if points is not None and not any(v for _, _, v in points):
            rejected.append([i, "no usable keypoints"])
            continue
        row = label_row(task, p, mask, points)
        accepted.append((p, mask, row))
    return accepted, rejected


def _touches(box, rois):
    x, y, r, b = box
    return not rois or any(r > l and x < right and b > t and y < bottom
                           for l, t, right, bottom in rois)
