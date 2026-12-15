"""Local YOLO11s person and YuNet face detection for sequential BGR frames."""
from pathlib import Path
import math
import warnings

import cv2
import numpy as np
import torch
from ultralytics import YOLO

MODEL_DIR = Path(__file__).resolve().parent / 'models'
Box = tuple[int, int, int, int, float]


class DetectionError(RuntimeError):
    """A model or inference failure, distinct from a valid empty result."""


def _create_face_detector(path: Path, confidence: float):
    return cv2.FaceDetectorYN.create(str(path), '', (320, 320), confidence, 0.3, 5000,
                                     cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_CPU)


def _image_size(image: np.ndarray) -> tuple[int, int]:
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError('Expected a BGR uint8 image with shape (height, width, 3)')
    h, w = image.shape[:2]
    return w, h


def _clip_box(x1, y1, x2, y2, score, w: int, h: int, threshold: float) -> Box | None:
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2, score)):
        return None
    if not threshold <= score <= 1 or x2 <= x1 or y2 <= y1:
        return None
    x1, x2 = max(0., min(float(w), x1)), max(0., min(float(w), x2))
    y1, y2 = max(0., min(float(h), y1)), max(0., min(float(h), y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2), float(score)


# One detection-only gamma correction for dim inputs; the source and output
# pixels are never brightened. Skip essentially black frames.
_GAMMA_LUT = np.rint(255 * np.sqrt(np.arange(256) / 255)).astype(np.uint8)


def _brighten_if_dim(image):
    b, g, r, _ = cv2.mean(image)
    if 8 < .114*b + .587*g + .299*r < 80:
        return cv2.LUT(image, _GAMMA_LUT)
    return None


class Detector:
    """Reuse local models; output integer half-open xyxy boxes and confidence.

    Sequential use only: YuNet input size and YOLO predictor state are mutable.
    Auto selects CUDA if available, retrying a failed GPU prediction on CPU once
    with an explicit warning. Explicit CUDA selection is strict. Face inference
    always uses OpenCV CPU DNN. No model download or image export is requested.
    """

    def __init__(self, device: str = 'auto', person_conf: float = .35, face_conf: float = .60):
        if device not in ('auto', 'cpu', 'cuda'):
            raise ValueError("device must be 'auto', 'cpu', or 'cuda'")
        for name, value in [('person_conf', person_conf), ('face_conf', face_conf)]:
            if not isinstance(value, (int, float)) or not 0 < value <= 1:
                raise ValueError(f'{name} must be in (0, 1]')
        self.person_conf = float(person_conf)
        self.face_conf = float(face_conf)
        self._auto = device == 'auto'
        self.device = ('cuda' if torch.cuda.is_available() else 'cpu') if self._auto else device
        if self.device == 'cuda' and not torch.cuda.is_available():
            raise DetectionError('CUDA requested but unavailable; use device=cpu or auto')
        person_path = MODEL_DIR / 'yolo11s.pt'
        face_path = MODEL_DIR / 'face_detection_yunet_2023mar.onnx'
        for path in (person_path, face_path):
            if not path.is_file() or path.stat().st_size == 0:
                raise DetectionError(f'Missing or empty local model: {path}; see models/README.md')
        try:
            self._person = YOLO(str(person_path), task='detect')
            if self._person.names.get(0) != 'person':
                raise ValueError('YOLO model must have COCO person class 0')
            self._face = _create_face_detector(face_path, self.face_conf)
        except Exception as exc:
            raise DetectionError(f'Failed to load local detection models: {exc}') from exc

    def _predict_people(self, frame, imgsz=None, confidence=None, augment=False):
        return self._person.predict(source=frame, classes=[0], conf=self.person_conf if confidence is None else confidence,
                                    imgsz=imgsz or (960 if max(frame.shape[:2]) > 640 else 640),
                                    device=self.device, verbose=False, save=False,
                                    show=False, stream=False, augment=augment)

    def detect_people(self, frame: np.ndarray) -> list[Box]:
        """Return clipped person boxes; default-policy edge retries may use lower confidence."""
        w, h = _image_size(frame)
        if not w or not h:
            raise ValueError('Cannot detect people in an empty frame')
        frame = np.ascontiguousarray(frame)
        boxes = self._detect_people_once(frame)
        if not boxes and max(w, h) > 640:
            boxes = self._detect_people_once(frame, imgsz=640)
        if not boxes:
            brighter = _brighten_if_dim(frame)
            if brighter is not None:
                boxes = self._detect_people_once(brighter)
        # Mirrored inference can recover partial people at the frame edge.
        # Uniform frames contain no usable evidence; avoid extra work there.
        if not boxes and max(w, h) > 640 and frame[::16, ::16].std(axis=(0, 1)).max() > 8:
            flipped = cv2.flip(frame, 1)
            for size in (960, 640):
                boxes = [(w-x2, y1, w-x1, y2, score)
                         for x1, y1, x2, y2, score in self._detect_people_once(flipped, imgsz=size)]
                if boxes:
                    break
            # Only the default threshold permits this conservative recovery
            # of a truncated person. Respect explicit stricter thresholds.
            if not boxes and self.person_conf == .35:
                for size in (960, 640):
                    candidates = self._detect_people_once(frame, imgsz=size, confidence=.25)
                    boxes = [b for b in candidates if
                             (b[0] <= .01*w or b[2] >= .99*w)
                             and b[3]-b[1] >= .25*h]
                    if boxes:
                        break
                if not boxes:
                    # A final augmented pass can recover a dim, tall crop;
                    # reject isolated torso fragments and interior detections.
                    candidates = self._detect_people_once(frame, imgsz=640, confidence=.20, augment=True)
                    boxes = [b for b in candidates if
                             (b[0] <= .01*w or b[2] >= .99*w)
                             and b[1] <= .50*h and b[3] >= .95*h
                             and b[3]-b[1] >= .50*h]
        return boxes

    def _detect_people_once(self, frame, imgsz=None, confidence=None, augment=False):
        h, w = frame.shape[:2]
        options = {}
        if imgsz is not None:
            options['imgsz'] = imgsz
        if confidence is not None:
            options['confidence'] = confidence
        if augment:
            options['augment'] = True
        try:
            results = self._predict_people(frame, **options)
        except Exception as exc:
            if not (self._auto and self.device == 'cuda'):
                raise DetectionError(f'YOLO inference failed on {self.device}: {exc}') from exc
            warnings.warn(f'YOLO CUDA inference failed; retrying once on CPU: {exc}', RuntimeWarning, stacklevel=2)
            try:
                self._person.to('cpu')  # Ultralytics resets its predictor on device transfer.
                self.device = 'cpu'
                results = self._predict_people(frame, **options)
            except Exception as cpu_exc:
                raise DetectionError(f'YOLO CUDA and CPU fallback failed: {cpu_exc}') from cpu_exc
        try:
            if len(results) != 1 or results[0].boxes is None:
                raise ValueError('Expected one detection result with boxes')
            rows = results[0].boxes.data.detach().cpu().numpy()
            if rows.ndim != 2 or rows.shape[1] != 6:
                raise ValueError('Expected non-tracking YOLO boxes of shape (N, 6)')
            boxes = []
            for x1, y1, x2, y2, score, cls in rows:
                if cls == 0:
                    box = _clip_box(x1, y1, x2, y2, score, w, h, self.person_conf if confidence is None else confidence)
                    if box is not None:
                        boxes.append(box)
            return boxes
        except Exception as exc:
            raise DetectionError(f'Invalid YOLO inference output: {exc}') from exc

    def detect_faces(self, roi: np.ndarray) -> list[Box]:
        """Return face boxes relative to the supplied image or ROI; empty ROI returns []."""
        w, h = _image_size(roi)
        if not w or not h:
            return []
        try:
            def infer(image):
                ih, iw = image.shape[:2]
                self._face.setInputSize((iw, ih))
                _, faces = self._face.detect(np.ascontiguousarray(image))
                if faces is None:
                    return []
                if faces.ndim != 2 or faces.shape[1] != 15:
                    raise ValueError('Expected YuNet face rows of shape (N, 15)')
                boxes = []
                for row in faces:
                    x, y, width, height = map(float, row[:4])
                    box = _clip_box(x*w/iw, y*h/ih, (x+width)*w/iw,
                                    (y+height)*h/ih, float(row[14]), w, h, self.face_conf)
                    if box is not None:
                        boxes.append(box)
                return boxes

            boxes = infer(roi)
            # YuNet's training range is approximately 10-300 px per face.
            # Retry large ROIs at a smaller scale only after a valid miss.
            if not boxes and max(w, h) > 480:
                scale = 320 / max(w, h)
                smaller = cv2.resize(roi, (max(1, round(w*scale)), max(1, round(h*scale))),
                                     interpolation=cv2.INTER_AREA)
                boxes = infer(smaller)
            if not boxes:
                brighter = _brighten_if_dim(roi)
                if brighter is not None:
                    boxes = infer(brighter)
            return boxes
        except Exception as exc:
            raise DetectionError(f'YuNet inference failed: {exc}') from exc
