# Video Privacy Protection

A local deep-learning application that detects people with YOLO11n, detects faces within person regions with YuNet, and applies adaptive head-to-neck Gaussian blur. Built for CSX4208 Deep Learning.

## Setup (Windows)

Install Python 3.11 (64-bit), [FFmpeg and FFprobe](https://ffmpeg.org/download.html) on PATH, and a compatible NVIDIA driver if using CUDA.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Download and verify the two pretrained weights using [models/README.md](models/README.md). The pinned environment was verified on Windows; the CUDA build can also run on CPU.

## Run

```powershell
.\.venv\Scripts\python.exe app.py
```

Open http://127.0.0.1:7860. Upload a video, select blur intensity, process, preview and download. Download the processed MP4 before closing the app; its working folder is temporary. Use `--device cpu` to force CPU. Audio is removed by default; preserving audio can reveal identity.

Supported input containers: MP4, AVI, MOV, MKV with supported codecs, constant frame rate, even dimensions and no rotation metadata. Unsupported timing/geometry is rejected rather than silently converted. Output: H.264 MP4 at the original supported resolution and frame rate. All processing is local; review the entire export before sharing. Missed people, incomplete masks, voice and other identity cues may remain. Gaussian blur is not guaranteed anonymization.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q -rs
```

Optional licensed test fixtures: [samples/README.md](samples/README.md). The fixture-dependent tests skip if the local files are unavailable. Raw videos, weights and generated artifacts are not included.

## License

Copyright (c) 2026 Sithu Win San. Original project code is available under [MIT](LICENSE). The integrated application using Ultralytics YOLO is distributed under [AGPL-3.0](LICENSE-AGPL) in accordance with [Ultralytics licensing](https://www.ultralytics.com/license); MIT does not override those obligations. Third-party components retain their own licenses. See [model licenses](models/README.md).
