"""B03 privacy geometry and blur contracts."""
from unittest.mock import Mock

import numpy as np
import pytest

from detector import DetectionError
from processor import estimate_regions, blur_regions, _render_regions


@pytest.fixture
def frame():
    return np.random.default_rng(42).integers(0, 256, (100, 120, 3), dtype=np.uint8)


def stub(people, faces):
    detector = Mock()
    detector.detect_people.return_value = people
    detector.detect_faces.side_effect = faces
    return detector


def test_padded_crop_global_coordinates_and_dedup(frame):
    d = stub([(20, 20, 80, 80, .9), (25, 20, 85, 80, .8)],
             [[(30, 30, 50, 50, .80), (46, 30, 66, 50, .88)],
              [(19, 19, 39, 39, .95)], [(14, 19, 34, 39, .90)]])
    from processor import _face_observations
    faces, people = _face_observations(frame, d)
    assert people == 2
    assert faces == [(30, 30, 50, 50, .95), (46, 30, 66, 50, .88)]
    np.testing.assert_array_equal(d.detect_faces.call_args_list[1].args[0], frame[11:89, 11:89])


def test_clipped_and_invalid_faces(frame):
    d = stub([], [[(-10, -5, 20, 20, .9), (10,10,10,20,.9),
                   (119,99,125,105,.8), (0,0,5,5,float('nan')),
                   (0,0,5,5,1.5), (float('inf'),0,5,5,.9)]])
    assert estimate_regions(frame, d) == [((0,0,20,20),'face'), ((119,99,120,100),'face')]


def test_empty_and_degenerate_people(frame):
    d = stub([(10,10,10,20,.9),(130,0,140,20,.9)], [[]])
    assert estimate_regions(frame,d) == []
    d.detect_faces.assert_called_once()


def test_detector_error_propagates(frame):
    for responses in [DetectionError('inference failed'), [[], DetectionError('ROI failed')]]:
        d = stub([(0,0,40,80,.9)], responses)
        with pytest.raises(DetectionError):
            estimate_regions(frame,d)


def test_exterior_unchanged_and_input_immutable(frame):
    original = frame.copy()
    regions = [((10, 15, 50, 60), 'face'), ((40, 40, 70, 70), 'face')]
    result, alpha = _render_regions(frame, regions, 1.0)
    mask = alpha > 0
    assert np.all(alpha[15:60,10:50] == 1)
    assert np.all(alpha[40:70,40:70] == 1)
    np.testing.assert_array_equal(result[~mask], frame[~mask])
    np.testing.assert_array_equal(frame, original)
    assert np.any(result[mask] != frame[mask])
    assert result.shape == frame.shape and result.dtype == frame.dtype
    np.testing.assert_array_equal(result, blur_regions(frame, regions[::-1], 1.0))


def test_empty_regions_copy(frame):
    result = blur_regions(frame, [], 1.0)
    np.testing.assert_array_equal(result, frame)
    assert not np.shares_memory(result, frame)


def test_tiny_average_and_clipping(frame):
    result, alpha = _render_regions(frame, [((-2, 0, 2, 8), 'face')], 1.0)
    assert np.all(alpha[:8,:2] == 1)
    np.testing.assert_array_equal(result[alpha==0],frame[alpha==0])
    tiny, a = _render_regions(frame,[((0,0,1,8),'face')])
    assert np.all(a[:8,:1]==1)
    assert np.unique(tiny[:8,:1].reshape(-1,3),axis=0).shape[0]==1


def test_intensity_reduces_texture(frame):
    region = [((0, 0, 120, 100), 'face')]
    low = blur_regions(frame, region, .5)
    high = blur_regions(frame, region, 2.0)
    texture = lambda im: np.mean(np.abs(np.diff(im.astype(float), axis=0)))
    assert texture(high) < texture(low) < texture(frame)


@pytest.mark.parametrize('intensity', [0, -.5, float('nan'), float('inf'), 3.1, 'bad', True])
def test_invalid_intensity(frame, intensity):
    with pytest.raises(ValueError):
        blur_regions(frame, [], intensity)


@pytest.mark.parametrize('bad', [None, np.zeros((0, 2, 3), np.uint8), np.zeros((3, 3), np.uint8), np.zeros((3, 3, 3), np.float32)])
def test_invalid_frames(bad):
    with pytest.raises(ValueError):
        estimate_regions(bad, Mock())
    with pytest.raises(ValueError):
        blur_regions(bad, [], 1.0)


def test_duplicate_and_disjoint_regions(frame):
    a = ((0, 0, 30, 30), 'face')
    b = ((80, 60, 120, 100), 'face')
    out = blur_regions(frame, [a, b, a], 1.0)
    np.testing.assert_array_equal(out, blur_regions(frame, [a, b], 1.0))
    _, alpha = _render_regions(frame,[a,b])
    np.testing.assert_array_equal(out[alpha==0],frame[alpha==0])
    assert not alpha[45,60]


def test_noncontiguous_frame_and_extreme_kernel_sizes(frame):
    from processor import _kernel
    assert _kernel(1, 2000, 3.0) == 0
    assert _kernel(3, 3, .5) == 3
    assert _kernel(4, 4, 3.0) == 3
    assert _kernel(3840, 2160, 3.0) == 255
    sliced = frame[:, ::2]
    out = blur_regions(sliced, [((1, 1, 30, 45), 'face')], 3.0)
    assert out.shape == sliced.shape
    _, alpha = _render_regions(sliced,[((1,1,30,45),'face')],3.0)
    np.testing.assert_array_equal(out[alpha==0],sliced[alpha==0])


def test_invalid_region_method(frame):
    with pytest.raises(ValueError, match='method'):
        blur_regions(frame, [((0, 0, 10, 10), 'unknown')], 1.0)


@pytest.fixture(scope='module')
def real_detector():
    from detector import Detector
    return Detector('auto')


@pytest.mark.parametrize('name,expected_face', [
    ('frontal',4), ('cropped',4), ('vr_training',2),
    ('crew_training',1), ('back_facing',0), ('blank',0)])
def test_actual_frames(name, expected_face, real_detector):
    import hashlib
    from pathlib import Path
    import cv2
    assets = {
        'frontal': ('b02_nasa_sts135.jpg', 'd7c69f624e79f411089cc7dd2f3a3eb78ff30ab9b41f5f822d4569b7645020bc'),
        'vr_training': ('b03_vr_training.jpg', '571b16e62636ed1cf51bf8600094a534d3a6f08138da496cb14e107da84852b1'),
        'crew_training': ('b03_crew_training.jpg', '0aaa323444c37fad5637876d24c44bda7b9c557fdcfff1b6ce86d33290fab715'),
        'back_facing': ('b03_back_facing.jpg', 'bc712517c9cdb9ffa838ece603efbe2d9ffc2da0922cb4b3184934b16fd7575b'),
    }
    if name == 'blank':
        frame = np.zeros((320, 480, 3), np.uint8)
    else:
        filename, digest = assets['frontal' if name == 'cropped' else name]
        path = Path(__file__).resolve().parents[1] / 'samples' / 'raw' / filename
        if not path.exists():
            pytest.skip('Acquire B03 fixtures per samples/README.md')
        data = path.read_bytes()
        assert hashlib.sha256(data).hexdigest() == digest
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        h, w = frame.shape[:2]
        frame = cv2.resize(frame, (1280, round(h*1280/w)), interpolation=cv2.INTER_AREA)
        if name == 'cropped':
            frame = frame[110:810, 100:1200]
    regions = estimate_regions(frame, real_detector)
    assert sum(m == 'face' for _, m in regions) >= expected_face
    assert all(m == 'face' for _, m in regions)
    if name in ('blank', 'back_facing'):
        assert regions == []
    mask = np.zeros(frame.shape[:2], bool)
    for (x1, y1, x2, y2), method in regions:
        assert 0 <= x1 < x2 <= frame.shape[1] and 0 <= y1 < y2 <= frame.shape[0]
        mask[y1:y2, x1:x2] = True
    out, alpha = _render_regions(frame, regions, 1.0)
    assert out.shape == frame.shape and out.dtype == frame.dtype
    assert np.all(alpha[mask]==1)
    np.testing.assert_array_equal(out[alpha==0], frame[alpha==0])
    if mask.any():
        assert np.any(out[mask] != frame[mask])


def test_large_blur_reduces_low_frequency_facial_detail():
    # A broad stripe is deliberately larger than the old capped kernel's sigma.
    frame = np.zeros((900,900,3),np.uint8)
    frame[:,400:500] = 255
    out = blur_regions(frame,[((0,0,900,900),'face')])
    assert out[450,450,0] < 120


@pytest.mark.parametrize('transpose', [False, True])
def test_narrow_blur_obscures_detail_along_long_axis(transpose):
    frame = np.zeros((420,100,3),np.uint8)
    frame[185:235,10:90] = 255
    if transpose:
        frame = frame.transpose(1,0,2).copy()
    region = (10,10,90,410) if not transpose else (10,10,410,90)
    out = blur_regions(frame,[(region,'face')])
    point = (210,50) if not transpose else (50,210)
    assert out[point][0] < 120
    _, alpha = _render_regions(frame,[(region,'face')])
    x,y,X,Y = region
    assert np.all(alpha[y:Y,x:X]==1)
    np.testing.assert_array_equal(out[alpha==0], frame[alpha==0])


def test_face_gap_recovery_expires_and_does_not_leak_jobs(frame):
    from fractions import Fraction
    from processor import _privacy_frames
    d = stub([], [[(0,10,20,40,.9)], [], []])
    stamps = [Fraction(0), Fraction(1,30), Fraction(1)]
    result = list(_privacy_frames(((t,frame) for t in stamps),d))
    assert [x[0] for x in result] == stamps
    assert [len(x[2]) for x in result] == [1,1,0]
    assert result[1][2][0][1] == 'recovered'
    assert result[1][4] == 0
    assert list(_privacy_frames([(Fraction(0),frame)],stub([], [[]])))[0][2] == []


def test_independent_face_when_person_detector_misses(frame):
    d = stub([], [[(20, 25, 40, 45, .95)]])
    regions = estimate_regions(frame, d)
    assert len(regions) == 1 and regions[0][1] == 'face'
    x,y,X,Y = regions[0][0]
    assert x <= 20 and y <= 25 and X >= 40 and Y >= 45
    d.detect_faces.assert_called_once()


def test_person_without_face_creates_no_region(frame):
    d = stub([(20, 10, 100, 90, .9)], [[], []])
    assert estimate_regions(frame, d) == []

def test_full_frame_scaled_coordinates():
    from processor import _face_observations
    frame = np.zeros((1080,1920,3), np.uint8)
    d = stub([], [[(10,20,30,40,.9)]])
    faces, _ = _face_observations(frame,d)
    assert d.detect_faces.call_args.args[0].shape == (720,1280,3)
    assert faces == [(15,30,45,60,.9)]

def test_rounded_feathered_mask_visible_behavior():
    # Random texture: outer bounding-box corners
    # must be untouched and the center must lose high-frequency detail.
    frame = np.random.default_rng(7).integers(0,256,(160,160,3),dtype=np.uint8)
    out = blur_regions(frame,[((50,50,110,110),'face')])
    assert np.array_equal(out[31,31],frame[31,31])
    assert np.any(out[80,32:50] != frame[80,32:50])
    assert np.any(out[50:110,50:110] != frame[50:110,50:110])

def test_opaque_core_overlap_does_not_restore_pixels(frame):
    a=((10,20,40,60),'face')
    b=((25,25,75,85),'recovered')
    solo, aa = _render_regions(frame,[a])
    other, ab = _render_regions(frame,[b])
    output, alpha = _render_regions(frame,[b,a,a])
    np.testing.assert_array_equal(alpha,np.maximum(aa,ab))
    # A's opaque core must remain its blurred candidate, even when B overlaps.
    np.testing.assert_array_equal(output[aa==1],solo[aa==1])
    np.testing.assert_array_equal(output[alpha==0],frame[alpha==0])
    np.testing.assert_array_equal(output,blur_regions(frame,[a,b]))
    assert np.any((alpha>0)&(alpha<1))


def test_clipped_ellipse_preserves_original_geometry():
    frame=np.random.default_rng(1).integers(0,256,(100,80,3),dtype=np.uint8)
    _,alpha=_render_regions(frame,[((-20,20,30,80),'face')])
    wide=np.pad(frame,((0,0),(40,0),(0,0)),mode='edge')
    _,reference=_render_regions(wide,[((20,20,70,80),'face')])
    np.testing.assert_allclose(alpha,reference[:,40:],atol=1e-6)
    assert np.all(alpha[20:80,:30]==1)
