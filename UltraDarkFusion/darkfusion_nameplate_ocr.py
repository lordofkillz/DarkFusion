"""Run the newer YOLO-OCR reader without changing the trainer's Ultralytics."""
from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import threading


def assets():
    from darkfusion_environment import model_directory
    return Path(model_directory(Path(__file__).resolve().parent / "weights")) / "OCR"


class NameplateReader:
    """One local, CPU-only reader per auto-label job. Only small crops cross the pipe."""

    def __init__(self):
        self.process = None

    def close(self):
        proc, self.process = self.process, None
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=5)
            proc.stdin.close()
            proc.stdout.close()

    def read(self, crops):
        if not crops:
            return []
        if self.process is None:
            folder = assets()
            if not (folder / "yolo26m-ocr.pt").is_file():
                raise FileNotFoundError(f"Missing yolo26m-ocr.pt in {folder}")
            if getattr(sys, "frozen", False):
                raise RuntimeError("The isolated OCR reader requires a Python installation.")
            self.process = subprocess.Popen(
                [sys.executable, "-s", "-B", "-u", str(Path(__file__).resolve()), str(folder)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1", YOLO_OFFLINE="true",
                         OMP_NUM_THREADS="3", MKL_NUM_THREADS="3"),
            )
        payload = []
        for crop in crops:
            buf = io.BytesIO()
            crop.save(buf, format="PNG")
            payload.append(base64.b64encode(buf.getvalue()).decode("ascii"))
        proc = self.process
        timer = threading.Timer(120, proc.kill)
        timer.daemon = True
        timer.start()
        try:
            proc.stdin.write(json.dumps(payload).encode("ascii") + b"\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError("YOLO-OCR exited or timed out.")
            result = json.loads(line)
            if not isinstance(result, list) or len(result) != len(crops):
                raise RuntimeError("Unexpected YOLO-OCR response.")
            return result
        finally:
            timer.cancel()


def serve(folder):
    from contextlib import redirect_stdout
    from PIL import Image
    output = sys.stdout.buffer
    with redirect_stdout(sys.stderr):
        runtime = folder / "runtime"
        if runtime.is_dir():
            sys.path.insert(0, str(runtime))
        from ultralytics import YOLO
        model = YOLO(folder / "yolo26m-ocr.pt")
        for line in sys.stdin.buffer:
            crops = [Image.open(io.BytesIO(base64.b64decode(s))).convert("RGB")
                     for s in json.loads(line)]
            results = model.predict(crops, device="cpu", imgsz=448, conf=.20,
                                    verbose=False, save=False)
            output.write(json.dumps([r.texts for r in results]).encode("ascii") + b"\n")
            output.flush()


if __name__ == "__main__":
    serve(Path(sys.argv[1]))
