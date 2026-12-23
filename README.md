# UltraDarkFusion 5.5.0

> [!IMPORTANT]
> **Before installing or using GPU inference, update Windows and your GPU driver.**
> Check **Settings → Windows Update**, install available updates, and complete any
> required restart after saving your work and finishing training. Use a compatible
> current GPU driver from your PC/GPU manufacturer; setup does not update Windows
> or install GPU drivers.
>
> **Windows 11 24H2 (build 26100) or newer is required for downloadable
> hardware-specific Windows ML providers.** Older supported Windows versions can
> still use CPU/DirectML; provider availability also depends on your GPU and driver.
> Check your version with **Win + R → `winver`**. See
> [Microsoft's Windows Update instructions](https://support.microsoft.com/en-us/windows/deployment/updates-lifecycle/install-windows-updates)
> and [Windows ML provider requirements](https://learn.microsoft.com/en-us/windows/ai/new-windows-ml/supported-execution-providers).

![UltraDarkFusion](samples/darkfusion2.gif)

UltraDarkFusion is a Windows desktop application for building YOLO datasets,
labeling images and video, training models, reviewing validation failures, and
running inference through PyTorch, ONNX, or TensorRT.

## Download and install

### Recommended: Windows installer

**[Download DarkFusionSetup.exe for Windows](https://github.com/lordofkillz/DarkFusion/releases/latest/download/DarkFusionSetup.exe)**

1. Download and open **DarkFusionSetup.exe**.
2. Choose a new writable folder and click **Install**.
3. Click **Open DarkFusion** when setup finishes to start the app.

Setup adds a Start menu shortcut by default, and you can also select a desktop
shortcut so DarkFusion is easy to open next time.

Setup automatically downloads and installs the application, its private Python
runtime, and the SAM 3.1 model bundle into the app's `Sam` folder.
It also includes private, checksum-verified **FFmpeg, FFprobe, and Deno** for
YouTube playback/downloads; no separate media-tool installation or PATH edits
are needed. OpenCV retains its own video decoder for playback and extraction.
**You do not need to install Python, Conda, Git, or build tools.** Download
progress appears in the setup window; interrupted downloads can resume when you
run setup again.

Requires Windows 10 version 1903 or later, or Windows 11 x64, an internet connection,
and approximately **35 GB free during setup**. Setup shows download progress
and verifies the runtime and model files before installing them. NVIDIA drivers
are needed for GPU features.

### Prefer to manage Python yourself?

The `ultradarkfusion` Python package provides the same desktop application on
64-bit Windows with Python 3.12, without Anaconda or the EXE installer:

```powershell
python -m pip install ultradarkfusion
darkfusion
```

First launch automatically downloads and verifies the required SAM 3.1 and DINOv3 checkpoints. They stay in a shared per-user model folder
and are reused across updates. See the [pip installation guide](distribution/README.md)
for virtual environments, NVIDIA PyTorch wheels, offline model reuse and media tools.
The EXE and manual source installation methods remain available.

The [Python installation method](#python-installation) remains available below.
GitHub's **Code → Download ZIP** provides the source for that method. For the
recommended setup experience, use the **Download DarkFusionSetup.exe** link above.

## What changed in 5.5.0

- Use WeVisOne-VL-4B with SAM 3.1 or Qwen through local Transformers in Auto Label.
  No inference server is required. See [model setup](MODEL_SETUP.md) for weights.
- SAM 3.1 keeps the filename `sam3.pt`. The installer verifies each download
  part and the assembled archive. DINOv3 continues to support similarity review.
- Segmentation preserves detailed mask contours and connects visible fragments
  of an instance with narrow bridges.

## What changed in 5.4.1

- Added pip packaging and the `darkfusion` command, with verified first-launch
  installation of required SAM3, GroundingDINO and DINOv3 checkpoints.
- Source, EXE and pip installations keep their own application files; pip updates
  preserve shared settings and downloaded models.
- OpenCV DNN shares vectorized confidence filtering between image and video
  inference and keeps an OpenCL tuning cache across launches.

## What changed in 5.4.0

- The editor, canvas, annotation formats, review tools, auto-labeling, SAM,
  propagation, video workflows, augmentations, and trainer now have dedicated
  modules. Existing application entry points and annotation workflows remain
  connected through the main window.
- Optional SAHI video inference reuses the loaded model, batches compatible
  tiles, preserves ROI and annotation geometry, and tracks after merging.
- Training hyperparameters display generated values and provide accessible
  controls. GUI settings take precedence; dataset YAML generation refreshes
  the selected matching file and reports preparation errors before scanning.
- Playback and capture use background initialization, bounded frame scheduling,
  improved seeking, and an optional camera FPS-priority setting.
- Model browsing, ONNX decoding/provider handling, class mapping, SAM warmup,
  Review synchronization, and dataset file operations include the latest fixes.
- Updated installation checks include every extracted feature module and the
  reviewed dependency pins. Ultralytics updates can be checked and tested with
  the guarded updater described below.

See the [user guide](USER_GUIDE.md) for the current controls.

## Earlier 5.3.0 updates

### Latest source updates

- One product version in [VERSION](VERSION), stable application filenames, and
  matching application/installer version information. Use `run_darkfusion.bat`
  or `UltraDarkFusion/UltraDarkFusion.py`; DINO and SAHI keep stable module names.
- Faster shared image loading, reusable Review thumbnails, and unchanged-label
  save skipping preserve the annotation and preview workflow.
- Video decoding, desktop capture, preprocessing, and display use bounded
  background work; frames and their inference overlays retain matching identities.
- Object Clarity supports annotated objects, drawn regions, and the existing
  adjustable ROIs. View-only enhancement preserves source images and labels;
  separate augmentation controls create labeled training variants.
- SAM3 propagation warms after Snap when memory permits and stays ready across
  ordinary Off/On toggles. Training and other heavy GPU jobs reclaim unused
  models and pause optional annotation models until they can be used again.
- Auto Scan repeats the normal navigation workflow with the selected tools and
  delay. Reveal File follows the image currently shown in the editor.
- Standalone folder moves continue when another dataset is opened, with progress
  in their own panel and no completion dialog over other work.
- Native TensorRT setup uses one matching CUDA package family. Windows ML/ONNX
  provider comparisons, TensorRT CUDA graphs, and installer checks are updated.

See the [user guide](USER_GUIDE.md) and [ONNX backend guide](ONNX_RUNTIME_BACKEND.md)
for the current controls and runtime behavior.

### Earlier 5.2.1 updates

- FFmpeg, FFprobe and Deno are now supplied privately for video/YouTube workflows.
  Setup checks the bundled tools themselves, so system-installed copies cannot
  hide missing package files. Source setup downloads the same pinned tools.
- Windows ML is the default runtime for exported `.onnx` models, with
  hardware-aware provider selection and a cached, read-only speed comparison
  per model. `.pt` and `.engine` models retain their native Ultralytics paths.
  WebGPU is an optional experimental provider, not the automatic default.
- Annotation review stays synchronized with saved object IDs after edits and
  deletion. Atomic label replacement protects existing files on write failure.
  Segmentation and OBB labels use the same connected class badges as boxes.
- Keypoint labeling preserves custom point lists and creates editable ghost
  slots when an existing detection has no pose points.
- Save To chooses a destination only; local video, YouTube, desktop and camera
  extraction starts only from Extract. Duplicate Extract/Stop connections are fixed.
- Video frames and inference overlays stay paired; per-frame VRAM polling and
  repeated display/preprocessing work are reduced. Export batch size defaults
  to 1 unless a custom export batch is explicitly selected.
- Propagation can optionally overwrite already labeled frames; it remains off
  by default and preserves reviewed labels when overwrite is disabled.
- Dataset Analysis applies decisive later-pass class checks before expensive
  verification. SAM3 uses confirmed-good review examples and real normalized
  shape measurements, with unchanged references cached across scans. LLM checks
  use the correct object crop and content/model-specific caches; failed requests
  remain unverified and are retried instead of being cached. Conflicting evidence
  stays in review; the scan does not rewrite labels or suggest missing objects.
- Teammate-ignore auto labeling uses conditional, compact nameplate OCR; its
  CLIP and OCR models are cached after their first-use downloads.
- SAM3 shape analysis uses annotations explicitly reviewed and kept as its reference, with
  conservative handling when there is not enough reference data.
- Six new DF themes have matching names, GIFs, icons, and panorama artwork
  behind the upper Status dock controls. Idle artwork disappears when an image
  is displayed.
- The updated Windows installer removes duplicate runtime archive entries,
  and source installation uses one consistent pinned dependency list.
- Video renderer changes apply immediately from Settings.
- DINOv3 Base/Large visual matching and DINOv3 visual class outlier analysis,
  with verified model downloads on first use. Base downloads 343 MB; Large
  downloads 1.21 GB. See [model setup](MODEL_SETUP.md).
- UI language changes use cached JSON immediately and translate missing text in
  the background. File names, model paths, stylesheet choices, and class data
  retain their original values. New translations are saved for future launches.
- Manually drawn labels on extracted video frames seed propagation correctly.
- Updated annotation, review, and display controls, including a cursor-anchored
  zoom correction found during release testing.

## Short walkthrough

The walkthrough uses COCO images inside the current UltraDarkFusion 5.2
interface. It demonstrates accurately fitted boxes, polygon segmentation, OBB,
pose/keypoints, the visual review workflow, AI-assisted dataset tools, and the
integrated Trainer's live metrics, health charts, and validation review.

[Watch or download the 25-second MP4](samples/darkfusion_walkthrough.mp4)

## DarkFusion at a glance

DarkFusion keeps the full image, individual annotation previews, dataset
navigation, and editing tools together in one workspace. It supports bounding
boxes, polygon segmentation, pose/keypoints, and OBB. Left-click a preview to
locate and flash its exact annotation on the full image.

![DarkFusion visual annotation workflow](samples/Review.png)

The short walkthrough above also shows the annotation modes and the integrated
Trainer used to evaluate, train, tune, validate, and export models.

New users should follow the
[complete DarkFusion workflow guide](USER_GUIDE.md) for collecting images,
video and YouTube frame extraction, manual and automatic labeling, Dataset
Analysis, training, tuning, and validation review.

## Current capabilities

- Compact **System Monitor** with GPU load, temperature and board power,
  VRAM, system and busiest-thread CPU load, RAM, drive usage, and DarkFusion
  memory usage. Text size is adjustable.
- Prominent training time remaining and estimated finish time in Live Metrics.
- Optional hover/drawing measurements in image pixels and a small blank-image
  status badge that scales with the displayed image. Both have separate
  controls under **Settings → General → Display**.
- Bounding-box, polygon segmentation, pose/keypoint, and oriented-box labeling.
- Zoom, pan, snap-assisted editing, configurable frame skipping, and batch
  dataset workflows.
- SAM3-assisted snapping, segmentation conversion, object effects, and
  augmentation with cancellation controls.
- Stable Diffusion inpainting that removes labeled objects to create
  hard-negative images with empty labels.
- WeVisOne, Qwen and YOLO-based automatic labeling.
- Integrated Ultralytics Trainer with dataset evaluation and health checks,
  image-size recommendations, batch calibration, hyperparameter/Ray tuning,
  knowledge distillation, validation, and detached background runs.
- Live metrics and health/loss charts, artifact viewer, safe
  stop-after-epoch/stop-now controls, resume support, run-folder access, and
  checkpoint access.
- Validation Review for false positives, missed ground truth, wrong classes,
  weak localization, duplicates, and poor keypoints across detect, segment,
  pose, OBB, and classify tasks.
- Per-annotation and false-detection negative crops that retain available
  context, exclude other saved annotations, preserve native resolution, and
  share the dataset's `blanks` folder. Short dimensions are padded to at least
  32 pixels without forcing square crops.
- Similar-annotation review with an adjustable match threshold, shape-aware
  comparisons, and removal of selected matching labels.
- Dataset analysis for mixed annotations, invalid labels, small targets,
  class balance, model stride, candidate image sizes, and task-aware
  segmentation mask resolution, plus visual annotation outliers. Analysis
  stays within the selected dataset.
- PyTorch `.pt`, standalone ONNX Runtime `.onnx`, TensorRT `.engine`, and
  legacy Darknet model workflows, with selectable ONNX Runtime execution
  providers and shared thresholds, colors, resizing, and TXT output.
- SAHI/tiled inference, tracking, frame extraction, camera/desktop capture,
  themes, 19 bundled offline interface languages, and voice-assisted class
  selection.

## Supported system

- Windows 10/11, 64-bit.
- For the Python installation: Miniconda or Anaconda and Python 3.12 in a
  dedicated environment (`fusion` by default).
- For the standalone package: Windows 10 version 1903 or later, or Windows 11;
  Python and its dependencies are included.
- NVIDIA GPU and current driver recommended.
- The pinned PyTorch build uses CUDA 13.0 and supports modern NVIDIA GPUs,
  including Blackwell/RTX 50-series. CUDA training requires an NVIDIA driver
  from branch 580 or newer; update the driver before using the new runtime.
- Windows ONNX inference uses Windows ML's hardware-aware Automatic selection,
  with a read-only, cached per-model provider speed comparison by default and
  selectable DirectML and compatible catalog providers. PyTorch/CUDA training
  remains separate; provider setup does not replace the training environment.
- Downloadable hardware-specific Windows ML providers require Windows 11 24H2
  (build 26100) or newer and compatible GPU/NPU drivers. CPU/DirectML remain
  available on older supported Windows versions.

The normal Python installation does not require compiling OpenCV or installing
a separate CUDA Toolkit. The PyTorch wheel provides its matching CUDA runtime.
A locally installed CUDA Toolkit is only needed for specialized source builds.
Use only trusted models and configuration files; see [model safety](SECURITY.md).

### If Windows crashes or restarts

A stop code such as `IRQL_NOT_LESS_OR_EQUAL (0xA)` is a Windows kernel/driver
failure, not proof that Windows is outdated. If it occurs while using DarkFusion,
report your DarkFusion version, `winver` result, GPU/driver version, selected
model/provider, and the action that triggered it. A crash dump can help identify
the cause; share dumps privately, not in a public GitHub issue. See
[Microsoft's explanation of this stop code](https://learn.microsoft.com/en-us/windows-hardware/drivers/debugger/bug-check-0xa--irql-not-less-or-equal).

## Python installation

Use this method to install from the repository and manage DarkFusion's Python
environment. For the separate native setup package, see
[Download and install](#download-and-install).

Install [Git](https://git-scm.com/download/win) and
[Miniconda](https://docs.conda.io/projects/miniconda/en/latest/), then:

```powershell
git clone https://github.com/lordofkillz/DarkFusion.git C:\DarkFusion
cd C:\DarkFusion
.\fusion_install.bat
```

For SAM 3.1 snapping, segmentation, augmentation and auto-labeling, install the
[SAM 3.1 model bundle (3.50 GB)](https://github.com/lordofkillz/DarkFusion/releases/tag/sam-3.1-weights).
Download all eight parts. Open the .001 file in 7-Zip and copy its `Sam` folder into
`C:\DarkFusion\UltraDarkFusion`. The resulting paths must include:

```text
C:\DarkFusion\UltraDarkFusion\Sam\sam3.pt
C:\DarkFusion\UltraDarkFusion\Sam\SAM-LICENSE.txt
```

The installer:

1. Finds Miniconda/Anaconda without assuming a username-specific path.
2. Creates `fusion` with Python 3.12 when needed.
3. prevents packages from leaking into the user-site directory.
4. installs the pinned CUDA/ML/UI environment from `requirements.txt`.
5. installs and verifies the private FFmpeg/FFprobe/Deno tools.
6. installs the signed matching Microsoft Windows App SDK runtime if missing.
7. verifies the application files and critical imports.

Launch DarkFusion with:

```powershell
.\run_darkfusion.bat
```

The launcher also finds standard Miniconda/Anaconda installations when Conda
is not on `PATH`. To use a separate environment, use the same name when
installing and launching:

```powershell
.\install.ps1 -EnvironmentName fusion-test
.\run_darkfusion.bat fusion-test
```

The installer uses the package indexes in this repository and ignores local
pip configuration for the installation, without changing that configuration.

Manual installation is also supported:

```powershell
conda create -n fusion python=3.12.15 -y
conda activate fusion
$env:PYTHONNOUSERSITE = "1"
python -m pip install --upgrade pip setuptools wheel
python -m pip install --no-user -r requirements.txt
python scripts\verify_install.py
python UltraDarkFusion\UltraDarkFusion.py
```

### Updating Ultralytics

Release installs keep the tested Ultralytics version pinned in `requirements.txt`.
The repository's Dependabot configuration proposes weekly Ultralytics updates;
it does not merge them or change a running installation automatically.

To check the current environment from an activated Python shell:

```powershell
.\scripts\update-ultralytics.ps1 -PythonPath (Get-Command python).Source -CheckOnly
```

After closing DarkFusion, training and other Python jobs in that environment,
run the same command without `-CheckOnly` to test and install the newest stable
release. `-Version release` selects the repository pin; a numeric `-Version`
selects that specific release. The updater downloads the candidate and previous
wheels, checks the candidate separately, and restores the previous package if
post-install verification fails. It does not upgrade Torch, CUDA, TensorRT or
Windows ML dependencies. Logs and recovery wheels remain in the update cache.

Compatibility checks cover the configuration schema, tracker/ReID interfaces,
and native CPU predictions for boxes, pose, segmentation and OBB. Complete
real-model/GPU acceptance before promoting a new release pin. Source users can
also run `python scripts/verify_install.py --ultralytics-compat` independently.

## Models

Large model files are not stored in the Git repository. Download the
[required model bundle](https://github.com/lordofkillz/DarkFusion/releases/tag/sam-3.1-weights)
and extract its `Sam` folder into `UltraDarkFusion` to enable SAM 3.1 features. The application can launch without these
checkpoints, but those model-assisted tools will be unavailable. YOLO and
YOLOE models can be selected from any local location.

See [MODEL_SETUP.md](MODEL_SETUP.md) for the exact model layout and TensorRT
export notes. See
[ONNX_RUNTIME_BACKEND.md](ONNX_RUNTIME_BACKEND.md) for the
standalone ONNX backend, provider selection, TensorRT caching, and parity tests.

## What belongs in the repository

The repository contains the application source, generated PyQt UI module,
editable `.ui` file, training/validation worker scripts, styles, icons, sounds,
translations, sight overlays, installer, dependency manifest, user guide, and
verification tooling.

The following stay local and are ignored:

- `.env`, `settings.json`, databases, and machine-specific configuration.
- datasets, labels, split lists, run directories, and validation reports.
- `.pt`, `.pth`, `.weights`, `.onnx`, `.engine`, and other model artifacts.
- videos, archives, caches, debug output, recovered copies, and backups.

For large public checkpoints, use a GitHub Release or a dedicated model host
instead of committing them to normal Git history.

## Community

Join the [UltraDarkFusion Discord](https://discord.gg/fZTz8E44) to discuss
annotation workflows, share feedback, and connect with other users.

## Acknowledgments

DarkFusion builds on the work of researchers, open-source maintainers, and
platform developers. The projects below provide the models, libraries, and
tools used throughout the application. Some integrations are optional and load
only when their corresponding features are used.

### Models and computer vision

| Project | Role in DarkFusion |
| --- | --- |
| [Ultralytics](https://github.com/ultralytics/ultralytics) | YOLO inference, training, validation, tracking, model export, and integrations for YOLOE and SAM3. |
| [YOLOE](https://github.com/THU-MIG/yoloe) | Open-vocabulary detection research and models, used through the Ultralytics integration. |
| [Meta SAM 3](https://github.com/facebookresearch/sam3) | Segmentation models behind assisted annotation, snapping, propagation, and mask-based augmentation. |
| [WeVisOne](https://github.com/Tencent/WeVisOne-VL) | Local visual verification and automatic labeling. See the [notice](UltraDarkFusion/wevisone_vl/NOTICE.md). |
| [Meta DINOv3](https://github.com/facebookresearch/dinov3) | Visual embeddings for similarity search, outlier detection, and dataset review. |
| [OpenAI CLIP](https://github.com/openai/CLIP) and the [Ultralytics CLIP fork](https://github.com/ultralytics/CLIP) | Image-text similarity, semantic checks, and visual review features. |
| [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) | The SRVGGNetCompact architecture and pretrained restoration model used by Object Clarity and clarity augmentation. |
| [SAHI](https://github.com/obss/sahi) | Sliced inference for detecting objects within image regions. |
| [Darknet](https://github.com/hank-ai/darknet) | Support for Darknet detector configurations and weights. |
| [ByteTrack](https://github.com/FoundationVision/ByteTrack) and [BoT-SORT](https://github.com/NirAharon/BoT-SORT) | Object tracking algorithms accessed through Ultralytics and DarkFusion's ONNX tracking adapter. |
| [EasyOCR](https://github.com/JaidedAI/EasyOCR) | Text recognition for OCR-assisted workflows. |
| [Hugging Face Transformers](https://github.com/huggingface/transformers) | Model loading and processing for supported vision and image-text models. |
| [Stable Diffusion](https://github.com/CompVis/stable-diffusion) | Inpainting research and Runway's inpainting checkpoint, used for background augmentation through Diffusers. |
| [Hugging Face Diffusers](https://github.com/huggingface/diffusers) | Stable Diffusion inpainting for background augmentation. |
| [Ollama](https://github.com/ollama/ollama) | Optional local vision-language model verification during dataset analysis. |

### Inference and training infrastructure

| Project | Role in DarkFusion |
| --- | --- |
| [PyTorch](https://github.com/pytorch/pytorch) and [TorchVision](https://github.com/pytorch/vision) | Neural network execution, CUDA training, tensor operations, and vision transforms. |
| [ONNX](https://github.com/onnx/onnx) and [ONNX Runtime](https://github.com/microsoft/onnxruntime) | Exported model representation and the standalone ONNX inference backend. |
| [Microsoft Windows ML](https://learn.microsoft.com/en-us/windows/ai/new-windows-ml/overview) and [DirectML](https://github.com/microsoft/DirectML) | Windows ONNX execution, hardware-provider selection, and GPU acceleration. |
| [NVIDIA CUDA](https://developer.nvidia.com/cuda-toolkit), [TensorRT](https://github.com/NVIDIA/TensorRT), and [TensorRT for RTX](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/) | NVIDIA GPU execution, native TensorRT engines, and the TensorRT RTX provider available through Windows ML. |
| [NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer) | ModelOpt helpers for reduced-precision TensorRT exports. |
| [Ray Tune](https://github.com/ray-project/ray) | Optional hyperparameter tuning through the Ultralytics training workflow. |

### Desktop interface, images, and media

| Project | Role in DarkFusion |
| --- | --- |
| [Python](https://www.python.org/) | Application logic and worker processes. |
| [Qt](https://www.qt.io/) and [PyQt5](https://www.riverbankcomputing.com/software/pyqt/) | Desktop interface, annotation canvas, widgets, signals, and background UI work. |
| [OpenCV](https://github.com/opencv/opencv) | Image and video I/O, preprocessing, geometry, augmentation, and capture. |
| [PyQtGraph](https://github.com/pyqtgraph/pyqtgraph) and [qt-material](https://github.com/UN-GCPDS/qt-material) | Video display components and UI styling. |
| [Python MSS](https://github.com/BoboTiG/python-mss) | Desktop capture fallback alongside the native Windows capture path. |
| [yt-dlp](https://github.com/yt-dlp/yt-dlp) | Video and stream URL resolution and downloading. |
| [FFmpeg and FFprobe](https://github.com/FFmpeg/FFmpeg) | Media decoding, inspection, extraction, and merging; Windows binaries are supplied by [Gyan's FFmpeg builds](https://github.com/GyanD/codexffmpeg). |
| [Deno](https://github.com/denoland/deno) | The bundled JavaScript runtime used by yt-dlp's JavaScript support. |

Image handling, dataset analysis, and reporting also use
[NumPy](https://github.com/numpy/numpy),
[Pillow](https://github.com/python-pillow/Pillow),
[SciPy](https://github.com/scipy/scipy),
[pandas](https://github.com/pandas-dev/pandas),
[scikit-learn](https://github.com/scikit-learn/scikit-learn),
[Shapely](https://github.com/shapely/shapely),
[Matplotlib](https://github.com/matplotlib/matplotlib), and
[Plotly](https://github.com/plotly/plotly.py).
See [requirements.txt](requirements.txt) for the full Python dependency list
and [media-tools.json](UltraDarkFusion/media-tools.json) for bundled media tools.

### Inspiration

[DarkMark](https://github.com/stephanecharette/DarkMark), by
[Stephane Charette](https://github.com/stephanecharette), is an inspiration for
DarkFusion's image annotation and dataset preparation workflow.

## License and third-party notices

UltraDarkFusion's application source is licensed under the
[GNU Affero General Public License v3](LICENSE.txt).
Third-party libraries, tools, and model weights have their own upstream licenses
and notices. Included source attributions include the
[DINOv3 notice](UltraDarkFusion/darkfusion_dinov3/NOTICE.md),
[DINOv3 license](UltraDarkFusion/darkfusion_dinov3/LICENSE.md), and
[Real-ESRGAN notice](UltraDarkFusion/licenses/Real-ESRGAN.txt).
