"""B03 privacy geometry and blur contracts."""
from unittest.mock import Mock

import numpy as np
import pytest

from detector import DetectionError
from processor import estimate_regions, blur_regions


@pytest.fixture
def frame():
    return np.random.default_rng(42).integers(0, 256, (100, 120, 3), dtype=np.uint8)


def stub(people, faces):
    detector = Mock()
    detector.detect_people.return_value = people
    detector.detect_faces.side_effect = faces
    return detector


def test_offset_expansion(frame):
    d = stub([(20, 10, 100, 90, .9)], [[(16, 10, 36, 30, .95)]])
    assert estimate_regions(frame, d) == [((31, 12, 61, 51), 'face')]
    np.testing.assert_array_equal(d.detect_faces.call_args.args[0], frame[10:90, 20:100])


def test_clip_expansion_at_frame_edges(frame):
    d = stub([(-10, -5, 40, 60, .9)], [[(0, 0, 20, 20, .9)]])
    assert estimate_regions(frame, d) == [((0, 0, 25, 31), 'face')]


def test_multiple_people_fallback_and_rejected_lower_face(frame):
    d = stub([(0, 0, 40, 80, .9), (60, 10, 120, 100, .9)], [[(4, 60, 14, 75, .9)], []])
    assert estimate_regions(frame, d) == [((0, 0, 40, 24), 'fallback'), ((60, 10, 120, 78), 'fallback')]


def test_multiple_upper_faces_not_discarded(frame):
    d = stub([(0, 0, 100, 100, .9)], [[(10, 10, 30, 30, .9), (60, 10, 80, 30, .8)]])
    assert estimate_regions(frame, d) == [((5, 2, 35, 41), 'face'), ((55, 2, 85, 41), 'face')]


def test_empty_and_degenerate_people(frame):
    d = stub([(10, 10, 10, 20, .9), (130, 0, 140, 20, .9)], [])
    assert estimate_regions(frame, d) == []
    d.detect_faces.assert_not_called()
    d = stub([], [])
    assert estimate_regions(frame, d) == []
    d.detect_faces.assert_not_called()


def test_tiny_roi_and_invalid_face(frame):
    d = stub([(119, 99, 120, 100, .9)], [[(0, 0, 0, 1, .9)]])
    assert estimate_regions(frame, d) == [((119, 99, 120, 100), 'fallback')]


def test_detector_error_propagates(frame):
    d = stub([(0, 0, 40, 80, .9)], DetectionError('inference failed'))
    with pytest.raises(DetectionError):
        estimate_regions(frame, d)


def test_exterior_unchanged_and_input_immutable(frame):
    original = frame.copy()
    regions = [((10, 15, 50, 60), 'face'), ((40, 40, 70, 70), 'fallback')]
    result = blur_regions(frame, regions, 1.0)
    mask = np.zeros(frame.shape[:2], bool)
    mask[15:60, 10:50] = True
    mask[40:70, 40:70] = True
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
    result = blur_regions(frame, [((-2, 0, 2, 8), 'fallback')], 1.0)
    expected = np.rint(frame[:8, :2].mean(axis=(0, 1))).astype(np.uint8)
    assert np.all(result[:8, :2] == expected)
    np.testing.assert_array_equal(result[:, 2:], frame[:, 2:])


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


def test_narrow_profile_extra_horizontal_margin(frame):
    d = stub([(0, 0, 120, 100, .9)], [[(50, 20, 62, 40, .9)]])
    assert estimate_regions(frame, d) == [((33, 12, 79, 51), 'face')]


def test_internal_roi_top_clipping_recovers_visible_scalp(frame):
    d = stub([(30, 30, 100, 100, .9)], [[(20, 0, 40, 20, .9)]])
    assert estimate_regions(frame, d) == [((32, 12, 88, 61), 'face')]


def test_internal_roi_side_clipping_increases_horizontal_margin(frame):
    d = stub([(20, 10, 60, 90, .9)], [[(20, 10, 40, 30, .9)]])
    assert estimate_regions(frame, d) == [((30, 12, 70, 51), 'face')]


def test_duplicate_and_disjoint_regions(frame):
    a = ((0, 0, 30, 30), 'face')
    b = ((80, 60, 120, 100), 'fallback')
    out = blur_regions(frame, [a, b, a], 1.0)
    np.testing.assert_array_equal(out, blur_regions(frame, [a, b], 1.0))
    np.testing.assert_array_equal(out[30:60], frame[30:60])


def test_noncontiguous_frame_and_extreme_kernel_sizes(frame):
    from processor import _kernel
    assert _kernel(1, 2000, 3.0) == 0
    assert _kernel(3, 3, .5) == 3
    assert _kernel(4, 4, 3.0) == 3
    assert _kernel(3840, 2160, 3.0) == 255
    sliced = frame[:, ::2]
    out = blur_regions(sliced, [((1, 1, 30, 45), 'face')], 3.0)
    assert out.shape == sliced.shape
    np.testing.assert_array_equal(out[45:], sliced[45:])


def test_invalid_region_method(frame):
    with pytest.raises(ValueError, match='method'):
        blur_regions(frame, [((0, 0, 10, 10), 'unknown')], 1.0)


@pytest.fixture(scope='module')
def real_detector():
    from detector import Detector
    return Detector('auto')


@pytest.mark.parametrize('name,expected_face,expected_fallback', [
    ('frontal', 4, 0), ('cropped', 4, 0), ('vr_training', 2, 0),
    ('crew_training', 1, 0), ('back_facing', 0, 1), ('blank', 0, 0)])
def test_actual_frames(name, expected_face, expected_fallback, real_detector):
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
    assert sum(m == 'fallback' for _, m in regions) >= expected_fallback
    if name == 'blank':
        assert regions == []
    mask = np.zeros(frame.shape[:2], bool)
    for (x1, y1, x2, y2), method in regions:
        assert 0 <= x1 < x2 <= frame.shape[1] and 0 <= y1 < y2 <= frame.shape[0]
        mask[y1:y2, x1:x2] = True
    out = blur_regions(frame, regions, 1.0)
    assert out.shape == frame.shape and out.dtype == frame.dtype
    np.testing.assert_array_equal(out[~mask], frame[~mask])
    if mask.any():
        assert np.any(out[mask] != frame[mask])


def test_closeup_fallback_extends_past_top_third():
    frame=np.zeros((360,640,3),np.uint8)
    d=stub([(1,5,325,356,.9)], [[]])
    assert estimate_regions(frame,d)==[((1,5,325,356),'fallback')]


def test_bent_fallback_covers_lower_head():
    frame=np.zeros((360,640,3),np.uint8)
    d=stub([(392,119,640,354,.9)], [[]])
    assert estimate_regions(frame,d)==[((392,119,640,225),'fallback')]


def test_large_closeup_face_below_center_cutoff():
    frame = np.zeros((1080, 1920, 3), np.uint8)
    d = stub([(494,423,1291,1080,.91)], [[(207,150,657,657,.85)]])
    regions = estimate_regions(frame, d)
    assert len(regions) == 1 and regions[0][1] == 'face'
    x1,y1,x2,y2 = regions[0][0]
    assert x1 <= 701 and y1 <= 573 and x2 >= 1151 and y2 == 1080


def test_bottom_cropped_rear_head_and_neck_fallback():
    frame = np.zeros((1080, 1920, 3), np.uint8)
    d = stub([(603,588,1007,1080,.88)], [[]])
    (x1,y1,x2,y2), method = estimate_regions(frame,d)[0]
    assert method == 'fallback' and x2 == 1007 and y2 >= 965


def test_large_profile_padding_is_bounded():
    frame = np.zeros((1080,1920,3),np.uint8)
    d = stub([(0,0,1000,1000,.9)], [[(500,200,680,500,.9)]])
    (x1,y1,x2,y2), method = estimate_regions(frame,d)[0]
    assert method == 'face' and x2-x1 <= 480 and x1 <= 500 and x2 >= 680


def test_large_blur_reduces_low_frequency_facial_detail():
    # A broad stripe is deliberately larger than the old capped kernel's sigma.
    frame = np.zeros((900,900,3),np.uint8)
    frame[:,400:500] = 255
    out = blur_regions(frame,[((0,0,900,900),'face')])
    assert out[450,450,0] < 120


def test_small_face_preserves_conservative_neck_margin(frame):
    d = stub([(20,10,100,90,.9)], [[(16,10,36,30,.95)]])
    (x1,y1,x2,y2), method = estimate_regions(frame,d)[0]
    assert method == 'face' and x1 <= 31 and x2 >= 61 and y2 >= 51


def test_tight_upper_body_face_keeps_neck_coverage():
    frame = np.zeros((1080,1920,3),np.uint8)
    d = stub([(589,556,1221,1080,.91)], [[(209,101,431,385,.94)]])
    (x1,y1,x2,y2), method = estimate_regions(frame,d)[0]
    assert method == 'face' and y2 == 1080


def test_tall_side_cropped_person_covers_visible_neck():
    frame = np.zeros((1080,1920,3),np.uint8)
    d = stub([(1479,163,1920,1078,.87)],[[]])
    (x1,y1,x2,y2), method = estimate_regions(frame,d)[0]
    assert method == 'fallback' and x2 == 1920 and 535 <= y2 <= 575


@pytest.mark.parametrize('box', [(1480,160,1919,1078,.9),(1,160,440,1078,.9)])
def test_near_side_boundary_uses_crop_fallback(box):
    frame = np.zeros((1080,1920,3),np.uint8)
    d = stub([box],[[]])
    (x1,y1,x2,y2), method = estimate_regions(frame,d)[0]
    assert method == 'fallback' and y2 >= 530
    assert (x1,x2) == (box[0],box[2])


def test_wide_side_crop_fallback_covers_lower_face():
    frame = np.zeros((1080,1920,3),np.uint8)
    d = stub([(1282,118,1919,1070,.89)],[[]])
    (x1,y1,x2,y2), method = estimate_regions(frame,d)[0]
    assert method == 'fallback' and y2 >= 680 and y2 < 850
    assert x2 >= 1919


def test_rear_head_fallback_expands_above_clipped_person_box():
    frame = np.zeros((1080,1920,3),np.uint8)
    d = stub([(603,588,1007,1080,.89)],[[]])
    (x1,y1,x2,y2), method = estimate_regions(frame,d)[0]
    assert method == 'fallback' and y1 <= 550 and y2 >= 1000


def test_raised_chin_neck_and_side_coverage():
    frame = np.zeros((1080,1920,3),np.uint8)
    d = stub([(571,575,1216,1080,.87)],[[(229,57,412,265,.79)]])
    (x1,y1,x2,y2), method = estimate_regions(frame,d)[0]
    assert method == 'face' and x1 <= 770 and x2 >= 1040 and y2 == 1080


def test_wide_bent_figure_does_not_get_deep_side_crop_mask():
    frame = np.zeros((360,640,3),np.uint8)
    d = stub([(317,38,640,355,.75)],[[]])
    assert estimate_regions(frame,d) == [((317,38,640,181),'fallback')]


@pytest.mark.parametrize('person,minimum_bottom', [
    ((1740,350,1920,1078,.34), 720),
    ((0,350,180,1078,.34), 720),
    ((1535,96,1919,1058,.54), 595),
    ((1418,89,1919,1071,.90), 750),
    ((1282,118,1919,1070,.89), 830),
])
def test_partial_side_crop_neck_depth_uses_visible_height(person,minimum_bottom):
    frame = np.zeros((1080,1920,3),np.uint8)
    d = stub([person],[[]])
    (x1,y1,x2,y2), method = estimate_regions(frame,d)[0]
    assert method == 'fallback'
    assert (x1,x2) == (person[0],person[2])
    assert minimum_bottom <= y2 <= person[3]


def test_wide_tight_side_crop_neck_reaches_lower_boundary():
    frame = np.zeros((1080,1920,3),np.uint8)
    d = stub([(1056,394,1918,1068,.69)],[[]])
    (x1,y1,x2,y2), method = estimate_regions(frame,d)[0]
    assert method == 'fallback' and (x1,x2) == (1056,1918)
    assert 1020 <= y2 <= 1068


@pytest.mark.parametrize('transpose', [False, True])
def test_narrow_blur_obscures_detail_along_long_axis(transpose):
    frame = np.zeros((420,100,3),np.uint8)
    frame[185:235,10:90] = 255
    if transpose:
        frame = frame.transpose(1,0,2).copy()
    region = (10,10,90,410) if not transpose else (10,10,410,90)
    out = blur_regions(frame,[(region,'fallback')])
    point = (210,50) if not transpose else (50,210)
    assert out[point][0] < 120
    mask = np.zeros(frame.shape[:2],bool)
    x,y,X,Y = region
    mask[y:Y,x:X] = True
    np.testing.assert_array_equal(out[~mask], frame[~mask])


def test_edge_mask_filter_rejects_scene_changes_and_large_time_gaps():
    from fractions import Fraction
    from processor import _privacy_frames
    a = np.random.default_rng(21).integers(0, 100, (120,160,3), dtype=np.uint8)
    b = 255-a
    d = stub([], [[]])
    d.detect_people.side_effect = [[(0,10,30,110,.9)], [], [], []]
    frames = [(Fraction(0),a), (Fraction(1,30),b), (Fraction(1,15),np.zeros_like(a)),
              (Fraction(1),a)]
    result = list(_privacy_frames(frames,d))
    assert [r[2] for r in result] == [[((0,10,30,40),'fallback')],[],[],[]]
    assert [r[0] for r in result] == [t for t,_ in frames]


def test_edge_mask_filter_never_replaces_direct_regions_or_recovers_interior():
    from fractions import Fraction
    from processor import _privacy_frames
    a = np.random.default_rng(22).integers(0, 255, (120,160,3), dtype=np.uint8)
    d = stub([], [[],[],[]])
    d.detect_people.side_effect = [[(50,10,80,110,.9)], [], [(0,10,30,110,.9)],
                                   [(60,10,100,110,.9)], []]
    result = list(_privacy_frames(((Fraction(i,30),a) for i in range(5)),d))
    assert [r[2] for r in result] == [
        [((50,10,80,40),'fallback')], [((0,10,30,40),'fallback')],
        [((0,10,30,40),'fallback')], [((60,10,100,40),'fallback')],
        [((0,10,30,40),'fallback')]]
    d = stub([], [[]])
    d.detect_people.side_effect = [[(50,10,80,110,.9)], [], []]
    assert [r[2] for r in _privacy_frames(((Fraction(i,30),a) for i in range(3)),d)] == [
        [((50,10,80,40),'fallback')], [], []]
