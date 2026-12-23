# DarkFusion model setup

## SAM 3.1

The Windows installer and pip launcher fetch and verify the [required model bundle](https://github.com/lordofkillz/DarkFusion/releases/tag/sam-3.1-weights).
The pip launcher stores the new models in `%LOCALAPPDATA%\DarkFusion\pip\models\sam31`.
It leaves the previous SAM checkpoint in place for earlier releases.

For a source install, download all eight numbered parts into one folder.
Use 7-Zip to open `DarkFusion-SAM31.zip.001` and extract the `Sam` folder
into `UltraDarkFusion`. Keep both `Sam/sam3.pt` and `Sam/SAM-LICENSE.txt`.
The filename `sam3.pt` is intentional. The SAM 3.1 checkpoint is 3,502,755,717
bytes. See the [SHA-256 manifest](installer/windows/model-bundle.json)
and [SAM License](UltraDarkFusion/SAM-LICENSE.txt).

## Local vision models for Auto Label

Select a local [WeVisOne-VL-4B](https://huggingface.co/tencent/WeVisOne-VL-4B)
model folder including `model.safetensors` and `mask_decoder.pt`, or the
[Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)
model. These separate weights are not in the SAM archive. DarkFusion uses
Transformers locally. The [WeVisOne inference code](UltraDarkFusion/wevisone_vl/NOTICE.md)
is included.

## Visual similarity review: DINOv3

**Settings > Display > Review Preview > Matching method** defaults to
**DINOv3 Base**. DINOv3 Large, DINOv2, and Appearance and shape (CPU) remain
available. Dataset Analysis also uses DINOv3 for visual class outliers.

The first uncached DINOv3 scan downloads the selected model in its background
worker. The interface remains usable and **Stop scan** cancels the work (an
active network read may take up to ten seconds to return). No account or token
is required. Subsequent scans reuse the checkpoint and cached descriptors.

| Model | Download | File in `UltraDarkFusion/Sam` |
| --- | --- | --- |
| DINOv3 Base | 343 MB | `dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth` |
| DINOv3 Large | 1.21 GB | `dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth` |

Downloads come from the versioned
[DarkFusion 5.2.1 release](https://github.com/lordofkillz/DarkFusion/releases/tag/v5.2.1-windows.1).
Each checkpoint is checked against its pinned size and full SHA-256 before
installation. Failed or cancelled downloads leave no model file; retry the scan
when connected. Existing files are preserved and verified before loading.
For an offline machine, copy the two named checkpoints into `Sam` yourself.
The release includes the [DINOv3 license](UltraDarkFusion/darkfusion_dinov3/LICENSE.md)
and [attribution](UltraDarkFusion/darkfusion_dinov3/NOTICE.md) accompanying Meta's
unmodified weights and vendored inference code. Upstream:
[Meta DINOv3](https://github.com/facebookresearch/dinov3).

Only the selected model downloads. These weights are separate from the SAM 3.1 bundle.

Descriptors are cached under `UltraDarkFusion/.darkfusion_cache/review_similarity`.
Unchanged, fully cached searches need neither internet nor a loaded model.
Image, annotation, model, and crop-setting changes invalidate relevant entries.
GPU inference uses FP16 with CPU fallback when CUDA is unavailable or VRAM is busy.
The optional DINOv2 method still downloads its pinned official safetensors model.

The matcher preserves object crops and aspect ratio, with a small margin. It
compares annotations of the same class. A similarity percentage means visual
resemblance, not confidence that a label is wrong; inspect matches before removal.

## Teammate-ignore models

The teammate filter downloads `openai/clip-vit-base-patch32` from Hugging Face
only when an uncached candidate needs visual confirmation. Subsequent batches
reuse the model. Batches without paired overhead marker/name evidence skip
model loading, CLIP inference, and OCR entirely.

EasyOCR downloads its English reader models automatically on the first OCR
candidate and caches the reader. It reads only a compact 384 x 112 player-name
strip; visual confirmations do not require OCR. First-use downloads/loading
can take longer than normal inference. These models do not need a Google Drive
bundle update. SAM3 shape analysis uses the existing `Sam/sam3.pt` checkpoint.

For the optional YOLO OCR nameplate check in Auto Label, enable both
teammate filtering and nameplate OCR. The separate CPU reader looks for
`yolo26m-ocr.pt` and an isolated `runtime` subfolder in the OCR folder.
The tested reader uses Ultralytics 8.4.254. Keep the main training runtime
at the version pinned in the project requirements.

| Installation | OCR folder |
| --- | --- |
| Source | `UltraDarkFusion\weights\OCR` |
| Windows installer | `app\UltraDarkFusion\weights\OCR` inside the chosen installation |
| Pip | `%LOCALAPPDATA%\DarkFusion\pip\models\sam31\OCR` |

If you set `DARKFUSION_MODEL_DIR`, use its `OCR` subfolder. These optional
files are separate from SAM. EasyOCR still serves the existing teammate
review workflow.

## TensorRT engines

Do not distribute one `.engine` as a universal model. TensorRT engines depend
on the TensorRT version, GPU architecture, precision, input dimensions, and
whether the export is dynamic. Distribute the source `.pt` through a GitHub
Release or another model host, then export an engine on the target computer.

Example from the `fusion` environment:

```powershell
yolo export model="C:\path\to\best.pt" format=engine imgsz=640 half=True device=0
```

Select the resulting engine in DarkFusion after export.
