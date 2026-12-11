"""B02 detector contracts with stubbed inference, no model downloads."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

import detector
from detector import Detector, DetectionError


@pytest.fixture
def backend(monkeypatch):
    person = Mock()
    person.names = {0: 'person', 1: 'bicycle'}
    person.predict.return_value = [SimpleNamespace(boxes=SimpleNamespace(data=torch.empty((0, 6))))]
    face = Mock()
    face.detect.return_value = (1, None)
    yolo = Mock(return_value=person)
    make_face = Mock(return_value=face)
    monkeypatch.setattr(detector, 'YOLO', yolo)
    monkeypatch.setattr(detector, '_create_face_detector', make_face)
    monkeypatch.setattr(detector.torch.cuda, 'is_available', lambda: False)
    return person, face, yolo, make_face


@pytest.fixture
def frame():
    return np.zeros((80, 100, 3), dtype=np.uint8)


def _rows(person, rows):
    person.predict.return_value = [SimpleNamespace(boxes=SimpleNamespace(data=torch.tensor(rows, dtype=torch.float32).reshape(-1, 6)))]


def _face_rows(face, rows):
    face.detect.return_value = (1, np.array([list(box) + [0.] * 10 + [score] for box, score in rows], dtype=np.float32).reshape(-1, 15))


def test_empty_person_and_face_results(backend, frame):
    d = Detector()
    assert d.device == 'cpu'
    assert d.detect_people(frame) == []
    assert d.detect_faces(frame) == []


def test_people_filter_clip_and_confidence(backend, frame):
    person, _, _, _ = backend
    _rows(person, [[-2.2, 1.2, 33.1, 91, .91, 0], [50, 20, 99, 75, .7, 0], [0, 0, 20, 20, .9, 1], [0, 0, 2, 2, .1, 0], [10, 10, 10, 12, .8, 0], [110, 1, 120, 10, .9, 0], [float('nan'), 1, 2, 3, .8, 0], [10, 5, 9.8, 12, .8, 0]])
    d = Detector()
    boxes = d.detect_people(frame)
    assert [b[:4] for b in boxes] == [(0, 1, 34, 80), (50, 20, 99, 75)]
    assert [b[4] for b in boxes] == pytest.approx([.91, .7])
    kwargs = person.predict.call_args.kwargs
    assert kwargs['classes'] == [0] and kwargs['conf'] == .35 and kwargs['device'] == 'cpu'
    assert kwargs['save'] is False


def test_face_coordinates_and_input_size(backend, frame):
    _, face, _, _ = backend
    _face_rows(face, [((-2.4, 1.2, 20.5, 15.1), .95), ((25, 20, 20, 30), .8), ((2, 2, 0, 5), .9), ((0, 0, 2, 2), .2), ((90, 0, 2, 3), .9), ((10, 10, -.1, 3), .9)])
    roi = frame[10:50, 20:60]
    d = Detector()
    boxes = d.detect_faces(roi)
    assert [b[:4] for b in boxes] == [(0, 1, 19, 17), (25, 20, 40, 40)]
    assert [b[4] for b in boxes] == pytest.approx([.95, .8])
    face.setInputSize.assert_called_once_with((40, 40))
    assert face.detect.call_args.args[0].flags.c_contiguous
    d.detect_faces(frame[:20, :30])
    face.setInputSize.assert_called_with((30, 20))


@pytest.mark.parametrize('bad', [None, np.zeros((4, 4), np.uint8), np.zeros((4, 4, 4), np.uint8), np.zeros((4, 4, 3), np.float32)])
def test_invalid_input(backend, bad):
    d = Detector()
    for detect in (d.detect_people, d.detect_faces):
        with pytest.raises(ValueError, match='BGR'):
            detect(bad)


def test_empty_roi_vs_empty_frame(backend):
    person, face, _, _ = backend
    d = Detector()
    empty = np.zeros((0, 10, 3), np.uint8)
    assert d.detect_faces(empty) == []
    face.detect.assert_not_called()
    with pytest.raises(ValueError, match='empty'):
        d.detect_people(empty)
    person.predict.assert_not_called()


def test_models_loaded_once_and_thresholds(backend, frame):
    _, _, yolo, create = backend
    d = Detector(device='cpu', person_conf=.5, face_conf=.7)
    d.detect_people(frame); d.detect_people(frame)
    d.detect_faces(frame); d.detect_faces(frame)
    yolo.assert_called_once()
    create.assert_called_once()
    assert Path(yolo.call_args.args[0]).name == 'yolo11n.pt'
    assert create.call_args.args[1] == .7


@pytest.mark.parametrize('kwargs', [{'device':'tpu'}, {'person_conf':0}, {'face_conf':1.1}, {'face_conf':float('nan')}])
def test_invalid_configuration(backend, kwargs):
    with pytest.raises(ValueError):
        Detector(**kwargs)


def test_missing_weights_fail_without_download(backend, monkeypatch, tmp_path):
    _, _, yolo, create = backend
    monkeypatch.setattr(detector, 'MODEL_DIR', tmp_path)
    with pytest.raises(DetectionError, match='Missing'):
        Detector()
    yolo.assert_not_called(); create.assert_not_called()


def test_model_load_error(backend):
    _, _, yolo, _ = backend
    yolo.side_effect = RuntimeError('bad checkpoint')
    with pytest.raises(DetectionError, match='load'):
        Detector()


def test_inference_errors_are_not_empty_results(backend, frame):
    person, face, _, _ = backend
    d = Detector('cpu')
    person.predict.side_effect = RuntimeError('broken YOLO')
    face.detect.side_effect = RuntimeError('broken YuNet')
    with pytest.raises(DetectionError, match='YOLO'):
        d.detect_people(frame)
    with pytest.raises(DetectionError, match='YuNet'):
        d.detect_faces(frame)


def test_malformed_model_output(backend, frame):
    person, face, _, _ = backend
    d = Detector('cpu')
    person.predict.return_value = []
    face.detect.return_value = (1, np.zeros((1, 4)))
    with pytest.raises(DetectionError, match='YOLO'):
        d.detect_people(frame)
    with pytest.raises(DetectionError, match='YuNet'):
        d.detect_faces(frame)


def test_explicit_cuda_unavailable(backend):
    with pytest.raises(DetectionError, match='CUDA'):
        Detector('cuda')


def test_auto_cuda_failure_retries_cpu_once(backend, frame, monkeypatch):
    person, _, _, _ = backend
    monkeypatch.setattr(detector.torch.cuda, 'is_available', lambda: True)
    valid = person.predict.return_value
    person.predict.side_effect = [RuntimeError('CUDA error'), valid]
    d = Detector()
    assert d.device == 'cuda'
    with pytest.warns(RuntimeWarning, match='CPU'):
        assert d.detect_people(frame) == []
    assert d.device == 'cpu'
    assert [c.kwargs['device'] for c in person.predict.call_args_list] == ['cuda', 'cpu']
    person.to.assert_called_once_with('cpu')


def test_auto_cuda_and_cpu_failure_raises(backend, frame, monkeypatch):
    person, _, _, _ = backend
    monkeypatch.setattr(detector.torch.cuda, 'is_available', lambda: True)
    person.predict.side_effect = RuntimeError('failure')
    d = Detector()
    with pytest.warns(RuntimeWarning, match='CPU'), pytest.raises(DetectionError, match='CPU'):
        d.detect_people(frame)
    assert person.predict.call_count == 2


def test_explicit_cuda_failure_is_not_silently_retried(backend, frame, monkeypatch):
    person, _, _, _ = backend
    monkeypatch.setattr(detector.torch.cuda, 'is_available', lambda: True)
    person.predict.side_effect = RuntimeError('failure')
    d = Detector('cuda')
    with pytest.raises(DetectionError, match='YOLO'):
        d.detect_people(frame)
    assert person.predict.call_count == 1


@pytest.fixture(scope='module')
def licensed_photo():
    """Optional public-domain NASA fixture; acquire per samples/README.md."""
    import hashlib
    import cv2

    path = Path(__file__).resolve().parents[1] / 'samples' / 'raw' / 'b02_nasa_sts135.jpg'
    if not path.is_file():
        pytest.skip('Acquire the licensed B02 fixture using samples/README.md')
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == 'd7c69f624e79f411089cc7dd2f3a3eb78ff30ab9b41f5f822d4569b7645020bc'
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    assert image is not None
    return cv2.resize(image, (1280, 1024), interpolation=cv2.INTER_AREA)


def _assert_real_detections(d, image):
    people = d.detect_people(image)
    assert len(people) == 4
    h, w = image.shape[:2]
    for x1, y1, x2, y2, score in people:
        assert 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h
        assert d.person_conf <= score <= 1
        roi = image[y1:y2, x1:x2]
        faces = d.detect_faces(roi)
        assert len(faces) == 1
        fx1, fy1, fx2, fy2, confidence = faces[0]
        assert 0 <= fx1 < fx2 <= x2-x1 and 0 <= fy1 < fy2 <= y2-y1
        assert d.face_conf <= confidence <= 1
    assert d.detect_people(np.zeros((320, 480, 3), np.uint8)) == []
    assert d.detect_faces(np.zeros((80, 80, 3), np.uint8)) == []
    assert d.detect_faces(np.zeros((1, 1, 3), np.uint8)) == []


@pytest.mark.parametrize('device', ['cpu', 'cuda', 'auto'])
def test_real_licensed_photo(device, licensed_photo):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable; verify on native GPU host')
    d = Detector(device)
    expected = ('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else device
    _assert_real_detections(d, licensed_photo)
    assert d.device == expected
    assert d._person.predictor.device.type == expected


def test_real_auto_cpu_when_cuda_unavailable(licensed_photo, monkeypatch):
    monkeypatch.setattr(detector.torch.cuda, 'is_available', lambda: False)
    d = Detector('auto')
    _assert_real_detections(d, licensed_photo)
    assert d.device == 'cpu' and d._person.predictor.device.type == 'cpu'


def test_real_auto_recovers_from_simulated_cuda_failure(licensed_photo, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip('CUDA unavailable; verify on native GPU host')
    d = Detector('auto')
    assert len(d.detect_people(licensed_photo)) == 4
    assert d._person.predictor.device.type == 'cuda'
    original = d._predict_people
    calls = []

    def fail_once(frame):
        calls.append(d.device)
        if len(calls) == 1:
            raise RuntimeError('Simulated CUDA failure after successful GPU inference')
        return original(frame)

    monkeypatch.setattr(d, '_predict_people', fail_once)
    with pytest.warns(RuntimeWarning, match='CPU'):
        assert len(d.detect_people(licensed_photo)) == 4
    assert calls == ['cuda', 'cpu']
    assert d.device == 'cpu' and d._person.predictor.device.type == 'cpu'
    _assert_real_detections(d, licensed_photo)


def test_high_resolution_person_inference(backend):
    person, _, _, _ = backend
    d = Detector()
    _rows(person, [[10,20,300,500,.9,0]])
    d.detect_people(np.zeros((1080,1920,3), np.uint8))
    assert person.predict.call_count == 1
    assert person.predict.call_args.kwargs['imgsz'] == 960


def test_large_roi_retries_at_smaller_scale(backend):
    _, face, _, _ = backend
    row = np.array([[100,80,80,100] + [0.]*10 + [.9]],dtype=np.float32)
    face.detect.side_effect = [(1,None),(1,row)]
    boxes = Detector().detect_faces(np.zeros((640,800,3),np.uint8))
    assert face.setInputSize.call_args_list[-1].args == ((320,256),)
    assert boxes[0][:4] == (250,200,450,450)


def test_dim_face_retry_uses_brightened_image(backend):
    _, face, _, _ = backend
    row = np.array([[10,10,20,20] + [0.]*10 + [.9]],dtype=np.float32)
    face.detect.side_effect = [(1,None),(1,row)]
    roi = np.full((80,100,3),35,np.uint8)
    boxes = Detector().detect_faces(roi)
    assert boxes[0][:4] == (10,10,30,30)
    assert face.detect.call_args.args[0].mean() > roi.mean()


def test_dim_person_retry_uses_brightened_image(backend):
    person, _, _, _ = backend
    empty = SimpleNamespace(boxes=SimpleNamespace(data=torch.empty((0,6))))
    found = SimpleNamespace(boxes=SimpleNamespace(data=torch.tensor([[10,10,50,70,.8,0]])))
    person.predict.side_effect = [[empty],[found]]
    frame = np.full((80,100,3),35,np.uint8)
    boxes = Detector().detect_people(frame)
    assert boxes[0][:4] == (10,10,50,70)
    assert person.predict.call_args.kwargs['source'].mean() > frame.mean()


def test_high_resolution_miss_retries_original_threshold_at_640(backend):
    person, _, _, _ = backend
    empty = SimpleNamespace(boxes=SimpleNamespace(data=torch.empty((0,6))))
    found = SimpleNamespace(boxes=SimpleNamespace(data=torch.tensor([[10,20,300,500,.8,0]])))
    person.predict.side_effect = [[empty],[found]]
    boxes = Detector().detect_people(np.full((1080,1920,3),110,np.uint8))
    assert boxes[0][:4] == (10,20,300,500)
    assert [c.kwargs['imgsz'] for c in person.predict.call_args_list] == [960,640]
    assert all(c.kwargs['conf'] == .35 for c in person.predict.call_args_list)


def test_high_resolution_empty_frame_stays_empty(backend):
    person, _, _, _ = backend
    assert Detector().detect_people(np.zeros((1080,1920,3),np.uint8)) == []
    assert [c.kwargs['imgsz'] for c in person.predict.call_args_list] == [960,640]


def test_missed_highres_edge_person_recovered_after_flip(backend):
    person, _, _, _ = backend
    empty = SimpleNamespace(boxes=SimpleNamespace(data=torch.empty((0,6))))
    found = SimpleNamespace(boxes=SimpleNamespace(data=torch.tensor([[0,100,200,950,.85,0]])))
    person.predict.side_effect = [[empty],[empty],[found]]
    frame = np.full((1080,1920,3),110,np.uint8)
    frame[:, :500] = 180
    boxes = Detector().detect_people(frame)
    assert boxes[0][:4] == (1720,100,1920,950)
    np.testing.assert_array_equal(person.predict.call_args.kwargs['source'],frame[:,::-1])

def test_default_edge_recovery_filters_low_confidence_interior_and_short_boxes(backend):
    person, _, _, _ = backend
    empty = SimpleNamespace(boxes=SimpleNamespace(data=torch.empty((0,6))))
    found = SimpleNamespace(boxes=SimpleNamespace(data=torch.tensor([
        [1740,360,1920,1078,.27,0], [400,200,900,1000,.31,0],
        [0,10,30,90,.30,0], [0,100,200,950,.24,0]])))
    person.predict.side_effect = [[empty]]*4 + [[found]]
    frame = np.full((1080,1920,3),110,np.uint8)
    frame[:, :500] = 180
    boxes = Detector().detect_people(frame)
    assert len(boxes) == 1 and boxes[0][:4] == (1740,360,1920,1078)
    assert boxes[0][4] == pytest.approx(.27)
    assert [c.kwargs['conf'] for c in person.predict.call_args_list] == [.35]*4+[.25]


def test_custom_person_threshold_not_lowered_on_miss(backend):
    person, _, _, _ = backend
    frame = np.full((1080,1920,3),110,np.uint8)
    frame[:, :500] = 180
    assert Detector(person_conf=.5).detect_people(frame) == []
    assert [c.kwargs['conf'] for c in person.predict.call_args_list] == [.5]*4


def test_augmented_miss_retry_recovers_plausible_side_crop_only(backend):
    person, _, _, _ = backend
    empty = SimpleNamespace(boxes=SimpleNamespace(data=torch.empty((0,6))))
    found = SimpleNamespace(boxes=SimpleNamespace(data=torch.tensor([
        [1540,320,1913,1063,.236,0], [1830,745,1920,1067,.264,0],
        [100,200,400,1060,.28,0], [0,20,140,300,.25,0]])))
    person.predict.side_effect = [[empty]]*6 + [[found]]
    frame = np.full((1080,1920,3),110,np.uint8)
    frame[:, :500] = 180
    boxes = Detector().detect_people(frame)
    assert [b[:4] for b in boxes] == [(1540,320,1913,1063)]
    assert person.predict.call_args.kwargs['augment'] is True
    assert person.predict.call_args.kwargs['conf'] == .20


def test_augmented_miss_retry_does_not_leave_augmentation_enabled(backend):
    person, _, _, _ = backend
    empty = SimpleNamespace(boxes=SimpleNamespace(data=torch.empty((0,6))))
    found = SimpleNamespace(boxes=SimpleNamespace(data=torch.tensor([[1540,320,1913,1063,.236,0]])))
    regular = SimpleNamespace(boxes=SimpleNamespace(data=torch.tensor([[100,100,400,900,.9,0]])))
    person.predict.side_effect = [[empty]]*6 + [[found],[regular]]
    frame = np.full((1080,1920,3),110,np.uint8)
    frame[:, :500] = 180
    d = Detector()
    assert d.detect_people(frame)
    assert d.detect_people(frame)[0][:4] == (100,100,400,900)
    assert person.predict.call_args.kwargs['augment'] is False
