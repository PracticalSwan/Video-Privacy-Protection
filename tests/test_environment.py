"""B01 smoke checks; no detector initialization or model inference."""
import hashlib
import importlib.metadata as metadata
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import cv2
import gradio
import numpy as np
import pytest
import torch
import torchvision
import ultralytics

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "yolo11s.pt": (19313732, "85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5"),
    "face_detection_yunet_2023mar.onnx": (232589, "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
}


def test_python_and_dependencies():
    assert sys.version_info[:2] == (3, 11)
    assert Path(sys.prefix).resolve() == (ROOT / ".venv").resolve()
    for module in (torch, torchvision, ultralytics, cv2, np, gradio, pytest):
        assert module.__version__
    installed = {d.metadata["Name"].lower().replace("_", "-") for d in metadata.distributions()}
    assert installed & {"opencv-python", "opencv-contrib-python", "opencv-python-headless", "opencv-contrib-python-headless"} == {"opencv-python"}
    assert hasattr(cv2, "FaceDetectorYN")
    result = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def _tensor_compute(device):
    x = torch.tensor([[1., 2.], [3., 4.]], device=device)
    expected = torch.tensor([[7., 10.], [15., 22.]])
    actual = x @ x
    if device == "cuda":
        torch.cuda.synchronize()
    torch.testing.assert_close(actual.cpu(), expected)
    assert actual.device.type == device
    # Exercise the native torchvision CPU/CUDA operator used by detection NMS.
    boxes = torch.tensor([[0., 0., 10., 10.], [1., 1., 9., 9.], [20., 20., 30., 30.]], device=device)
    scores = torch.tensor([.9, .8, .7], device=device)
    assert torchvision.ops.nms(boxes, scores, .5).cpu().tolist() == [0, 2]


def test_cpu_compute():
    _tensor_compute("cpu")


def test_cuda_compute():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable in this execution context; run on native GPU host")
    _tensor_compute("cuda")
    print(f"CUDA {torch.version.cuda}: {torch.cuda.get_device_name(0)}, capability {torch.cuda.get_device_capability(0)}; architectures {torch.cuda.get_arch_list()}")


@pytest.mark.parametrize("tool", ["ffmpeg", "ffprobe"])
def test_video_tools(tool):
    path = shutil.which(tool)
    assert path, f"{tool} missing from PATH"
    result = subprocess.run([path, "-version"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert f"{tool} version" in result.stdout


@pytest.mark.parametrize("filename", MODELS)
def test_model_assets(filename):
    path = ROOT / "models" / filename
    size, sha256 = MODELS[filename]
    assert path.is_file() and path.stat().st_size == size
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sha256
    if path.suffix == ".pt":
        with zipfile.ZipFile(path) as checkpoint:
            assert checkpoint.testzip() is None
