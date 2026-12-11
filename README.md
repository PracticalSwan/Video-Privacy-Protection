# Video Privacy Protection

A local deep-learning application that detects people with YOLO11n, detects faces within person regions with YuNet, and applies adaptive head-to-neck Gaussian blur. Built for CSX4208 Deep Learning. Detection uses resolution-dependent person inference and bounded scale, brightness and augmented-inference retries, with size-adaptive privacy regions and directionally scaled Gaussian blur. Short edge-detection gaps can be recovered from nearby valid masks. Small or occluded faces and missed detections can still expose identity.

## Run (Windows)

Extract the submission ZIP. Install [Python 3.11 (64-bit)](https://www.python.org/downloads/) with the Windows Python launcher and [FFmpeg](https://ffmpeg.org/download.html) on PATH (both ffmpeg and ffprobe). For example, FFmpeg can be installed using Windows Package Manager: `winget install --id Gyan.FFmpeg -e`. Reopen the terminal or File Explorer after installation if PATH has changed.

Double-click `Run.cmd`. On the first run, it creates a local virtual environment and installs the pinned dependencies (internet access and several GB of free disk space are needed). The supplied model files are ready to use; no separate model download is needed for the course ZIP. Open http://127.0.0.1:7860 in a browser. A GPU is optional; the verified CUDA PyTorch build also supports CPU inference.

For a GitHub source checkout without weights, obtain them using [models/README.md](models/README.md) first. To set up manually in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe app.py
```

Upload a video, select blur intensity, process, preview and download. Download the result before closing the app. Use `--device cpu` to force CPU; the default selects CUDA if available. Audio is removed by default; preserving audio can reveal identity.

Upload ordinary local videos directly: MP4, AVI, MOV, MKV, WebM, WMV, MPEG, FLV, TS and other supported single-file containers. FFmpeg automatically decodes and preprocesses frames; variable frame timing, rotation, odd dimensions, non-square pixels and interlacing are handled without manual conversion. The H.264 MP4 download preserves coded frame dimensions and frame rate; variable-rate presentation timestamps are preserved when representable, while nominal CFR may normalize container timestamp rounding. Browser previews may be padded or converted separately. Audio is removed by default. Corrupt, encrypted, unsupported codecs, irreconcilable timestamps or changing coded dimensions can still fail explicitly. Available disk space and processing limits apply. Review every output before sharing; blur is not guaranteed anonymization.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q -rs
```

The course ZIP includes both weights; acquire them separately only for a source checkout. Optional licensed test fixtures and reproduction commands: [samples/README.md](samples/README.md). Fixture-dependent tests skip if the local files are unavailable. Browser regression is opt-in and requires Node.js, Playwright and Chrome. Raw videos, weights and generated artifacts are not included in the source repository. The course submission includes separate processed one-person and NASA multi-person videos, results report and screenshots.

## License

Copyright (c) 2026 Sithu Win San. Original project code is available under [MIT](LICENSE). The integrated application using Ultralytics YOLO is distributed under [AGPL-3.0](LICENSE-AGPL) in accordance with [Ultralytics licensing](https://www.ultralytics.com/license); MIT does not override those obligations. Third-party components retain their own licenses. See [model licenses](models/README.md).
