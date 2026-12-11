# Pretrained model assets

Downloaded locally on 2026-12-10 from official upstream repositories. The application will use these explicit local paths; no video is sent to a hosted inference service.

| File | Size (bytes) | SHA-256 | Integrity evidence | License |
|---|---:|---|---|---|
| `yolo11n.pt` | 5613764 | `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` | Official v8.3.0 release size matched; release API did not publish a digest, so this hash is locally computed | Ultralytics AGPL-3.0 / commercial Enterprise alternative |
| `face_detection_yunet_2023mar.onnx` | 232589 | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` | Matched official Git LFS SHA-256 and size | MIT |

## Sources and reproducible acquisition

From the project root in PowerShell (on a fresh copy without the weights):

```powershell
curl.exe --fail --location --output models/yolo11n.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt
curl.exe --fail --location --output models/face_detection_yunet_2023mar.onnx https://media.githubusercontent.com/media/opencv/opencv_zoo/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
Get-FileHash models/yolo11n.pt, models/face_detection_yunet_2023mar.onnx -Algorithm SHA256
```

Compare both hashes and sizes with the table before loading. Do not use untrusted replacement `.pt` files (PyTorch checkpoints can contain executable pickle data). The YuNet source is pinned to the OpenCV Zoo commit; the media URL retrieves the actual binary rather than a Git LFS pointer.

## Licensing and submission

- YOLO11: https://docs.ultralytics.com/models/yolo11/ ; https://www.ultralytics.com/license ; https://github.com/ultralytics/assets/releases/tag/v8.3.0 . Ultralytics distributes YOLO models under AGPL-3.0 or a separate Enterprise license. Educational use is not a blanket exemption. If distributing an AGPL-covered application or weights, comply with applicable corresponding-source, license and notice obligations; check the upstream terms before final submission. The original project code is MIT-licensed; the combined YOLO application is distributed under AGPL-3.0. Prefer linking to the acquisition instructions. Do not bundle weights unless you have verified the applicable redistribution terms.
- YuNet: https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet ; [MIT license](https://raw.githubusercontent.com/opencv/opencv_zoo/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet/LICENSE). Redistribution requires retaining the copyright and permission notice. See upstream text.
- Both binaries are excluded by the existing `.gitignore`. Actual detector inference was verified on CPU and CUDA. No generalized accuracy or privacy performance is claimed.
