# Video Privacy Protection

A local video privacy application using YOLO11s and YuNet. It detects faces across the entire frame and inside padded person regions, merges duplicate observations, and applies adaptive Gaussian blur with fully blurred elliptical facial cores and smooth feathered edges. People without detected faces do not automatically receive masks. A short-lived face tracker smooths observations and may recover a recently missed face using local visual evidence; recovery expires after 150 ms or five missed frames. Processing is local; small, occluded or missed faces can still expose identity. Review every output before sharing.

## Release scope and limitations

This is a best-effort face-blurring application, not a certified anonymization tool. The v1.0.0 release is functionally qualified on the frozen YOLO11s and YuNet baseline; the final local regression passed 167 tests. Evaluation identified substantial missed detections and incomplete facial coverage, especially for small, crowded and occluded faces. Privacy-quality research targets were not met or fully measured. The project is released with these known limitations, not as a privacy-qualified system. Review the entire output and use additional manual redaction when necessary. Do not rely on this application as the sole safeguard for sensitive footage.

The release contains project source, setup instructions, tests and licensed UI assets only. Obtain the required pretrained models separately from the pinned upstream sources below. Private footage, processed videos, local research records and model binaries are not included.

## Run (Windows)

Clone the source repository and acquire the current model weights (see below). Install [Python 3.11 (64-bit)](https://www.python.org/downloads/) with the Windows Python launcher and [FFmpeg](https://ffmpeg.org/download.html) on PATH (both ffmpeg and ffprobe). For example, FFmpeg can be installed using Windows Package Manager: `winget install --id Gyan.FFmpeg -e`. Reopen the terminal or File Explorer after installation if PATH has changed.

Double-click `Run.cmd`. The launcher creates a local virtual environment when needed, checks all pinned versions and dependency consistency at startup, and installs or repairs dependencies only when validation fails (internet access and several GB of free disk space are needed for installation). The current source checkout requires the model assets described below. Open http://127.0.0.1:7860 in a browser. A GPU is optional; the verified CUDA PyTorch build also supports CPU inference.

For a GitHub source checkout without weights, obtain them using [models/README.md](models/README.md) first. To set up manually in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.9.1+cu128 torchvision==0.24.1+cu128 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe app.py
```

Upload a video, review the original preview, adjust blur strength, process and download. The responsive workspace includes light and dark modes and one inline progress panel. It shows actual decoded-frame counts during processing and an indeterminate indicator for work without a known total. Downloads become available only after output verification. Settings changes and failed exports retain the selected source preview when available; retry after correcting the input or settings. Download the result before closing the app. Use `--device cpu` to force CPU; the default selects CUDA if available. Audio is removed by default; preserving audio can reveal identity.

Upload ordinary local videos directly: MP4, AVI, MOV, MKV, WebM, WMV, MPEG, FLV, TS and other supported single-file containers. FFmpeg automatically decodes and preprocesses frames; variable frame timing, rotation, odd dimensions, non-square pixels and interlacing are handled without manual conversion. The H.264 MP4 download preserves coded frame dimensions and frame rate; variable-rate presentation timestamps are preserved when representable, while nominal CFR may normalize container timestamp rounding. Browser previews may be padded or converted separately. Audio is removed by default. Corrupt, encrypted, unsupported codecs, irreconcilable timestamps or changing coded dimensions can still fail explicitly. Available disk space and processing limits apply. Review every output before sharing; blur is not guaranteed anonymization.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q -rs
```

Acquire the current YOLO11s and YuNet weights before running tests. The historical course ZIP contains the original YOLO11n and YuNet assets, not YOLO11s. Optional licensed test fixtures and reproduction commands: [samples/README.md](samples/README.md). Fixture-dependent tests skip if the local files are unavailable. Browser regression is opt-in and requires Node.js, Playwright and Chrome. With the local server running, use `node tests/browser_smoke.cjs` for media regression and `node tests/browser_states.cjs` for progress, interaction and layout checks. Set `HEADED=1` for visible Chrome, `B06_URL` for the smoke server URL, and `PLAYWRIGHT_MODULE` if Playwright is installed outside the repository. The state audit supports a local axe-core script via `AXE_PATH`. Run `node tests/browser_responsive.cjs` with `AXE_PATH` set for the headed responsive, keyboard, accessibility and native browser zoom audit. It uses synthetic videos, an isolated Chrome profile and a local evidence directory. Playback supports keyboard seeking with the timeline slider. Raw videos, weights and generated artifacts are not included in the source repository. The course submission includes separate processed one-person and NASA multi-person videos, results report and screenshots.

## License

Copyright (c) 2026 Sithu Win San. Original project code is available under [MIT](LICENSE). The integrated application using Ultralytics YOLO is distributed under [AGPL-3.0](LICENSE-AGPL) in accordance with [Ultralytics licensing](https://www.ultralytics.com/license); MIT does not override those obligations. Third-party components retain their own licenses. See [model licenses](models/README.md). Inter v4.1 is bundled under the [SIL Open Font License 1.1](ui/fonts/OFL.txt) from the [official Inter repository](https://github.com/rsms/inter/tree/v4.1).
