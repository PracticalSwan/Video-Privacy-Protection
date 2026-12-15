# Pretrained model assets

Downloaded locally from official upstream repositories: original assets on 2026-12-10, YOLO11s on 2026-12-15. The application will use these explicit local paths; no video is sent to a hosted inference service.

| File | Size (bytes) | SHA-256 | Integrity evidence | License |
|---|---:|---|---|---|
| `yolo11s.pt` | 19313732 | `85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5` | Official v8.3.0 release asset 196201263 size matched; API digest absent, SHA-256 locally computed | Ultralytics AGPL-3.0 / commercial Enterprise alternative |
| `yolo11n.pt` | 5613764 | `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` | Official v8.3.0 release size matched; release API did not publish a digest, so this hash is locally computed | Ultralytics AGPL-3.0 / commercial Enterprise alternative |
| `face_detection_yunet_2023mar.onnx` | 232589 | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` | Matched official Git LFS SHA-256 and size | MIT |

## Sources and reproducible acquisition

The current application requires YOLO11s and YuNet. The historical course ZIP includes YOLO11n and YuNet; YOLO11n is retained locally for baseline comparison only. For a source checkout or to restore missing current weights, run from the project root in PowerShell:

```powershell
curl.exe --fail --location --output models/yolo11s.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt
curl.exe --fail --location --output models/face_detection_yunet_2023mar.onnx https://media.githubusercontent.com/media/opencv/opencv_zoo/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
Get-FileHash models/yolo11s.pt, models/face_detection_yunet_2023mar.onnx -Algorithm SHA256
```

Compare both hashes and sizes with the table before loading. Do not use untrusted replacement `.pt` files (PyTorch checkpoints can contain executable pickle data). The YuNet source is pinned to the OpenCV Zoo commit; the media URL retrieves the actual binary rather than a Git LFS pointer.

## Licensing and submission

- YOLO11s (current) and YOLO11n (historical): unmodified official [v8.3.0 asset](https://github.com/ultralytics/assets/releases/tag/v8.3.0), AGPL-3.0. The integrated application is supplied under [AGPL-3.0](../LICENSE-AGPL); its complete project source is included and available at https://github.com/PracticalSwan/Video-Privacy-Protection. Upstream code and model information: https://github.com/ultralytics/ultralytics and https://www.ultralytics.com/license. No custom training or weight modifications.
- YuNet: unmodified [OpenCV Zoo model](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet), MIT. The original copyright and permission notice is included in [LICENSE-YuNet](LICENSE-YuNet).
- Model binaries are excluded from GitHub by the existing `.gitignore`. The original course ZIP and its two model binaries remain unchanged. Actual detector inference was verified on CPU and CUDA. No generalized accuracy or privacy performance is claimed.
