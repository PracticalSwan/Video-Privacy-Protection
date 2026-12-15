from fractions import Fraction
import numpy as np
from tracker import FaceTracker


def frame():
    return np.random.default_rng(9).integers(0,256,(120,160,3),dtype=np.uint8)


def face(x,y=30,w=30,h=40):
    return (x,y,x+w,y+h,.95)


def test_immediate_and_one_to_one_motion_with_reversed_order():
    f=frame(); t=FaceTracker()
    a=t.update(Fraction(0),f,[face(10),face(100)])
    assert len(a)==2 and all(not o.recovered for o in a)
    for i in range(1,7):
        left=face(10+5*i);right=face(100-5*i)
        observations=t.update(Fraction(i,30),f,[right,left])
        assert [o.id for o in observations]==[1,2]
        for o,b in zip(observations,[left,right]):
            assert o.box[0]<=b[0] and o.box[1]<=b[1]
            assert o.box[2]>=b[2] and o.box[3]>=b[3]
            assert not o.recovered
        assert observations[0].smooth[0]<observations[1].smooth[0]


def test_ema_uses_elapsed_time_and_covers_current_box():
    f=frame()
    fast=FaceTracker();slow=FaceTracker()
    for t in (fast,slow):t.update(Fraction(0),f,[face(30)])
    a=fast.update(Fraction(1,60),f,[face(36)])[0]
    b=slow.update(Fraction(1,15),f,[face(36)])[0]
    assert 30<a.smooth[0]<b.smooth[0]<36
    assert a.box[0]<=36 and a.box[2]>=66
    assert b.box[0]<=36 and b.box[2]>=66


def test_miss_limit_and_no_self_refresh():
    f=frame();t=FaceTracker()
    t.update(Fraction(0),f,[face(30)])
    for i in range(1,6):
        a=t.update(Fraction(i,100),f,[])
        assert len(a)==1 and a[0].recovered
    assert t.update(Fraction(6,100),f,[])==[]
    assert t.update(Fraction(7,100),f,[])==[]


def test_time_limit_exact_boundary_and_irregular_pts():
    f=frame();t=FaceTracker()
    t.update(Fraction(0),f,[face(30)])
    for stamp in (Fraction(1,100),Fraction(7,100),Fraction(3,20)):
        assert t.update(stamp,f,[])[0].recovered
    assert t.update(Fraction(151,1000),f,[])==[]


def test_scene_cut_and_local_change_end_recovery():
    f=frame();t=FaceTracker()
    t.update(Fraction(0),f,[face(30)])
    assert t.update(Fraction(1,30),255-f,[])==[]
    t=FaceTracker();t.update(Fraction(0),f,[face(30)])
    changed=f.copy();changed[30:70,30:60]=0
    assert t.update(Fraction(1,30),changed,[])==[]
    assert t.update(Fraction(2,30),f,[])==[]


def test_recovery_while_other_face_present_and_no_duplicate():
    f=frame();t=FaceTracker()
    t.update(Fraction(0),f,[face(10),face(100)])
    a=t.update(Fraction(1,30),f,[face(100)])
    assert [(o.id,o.recovered) for o in a]==[(1,True),(2,False)]
    a=t.update(Fraction(2,30),f,[face(10),face(100)])
    assert [(o.id,o.recovered) for o in a]==[(1,False),(2,False)]


def test_textureless_patch_not_recovered_and_reset_on_nonmonotonic_pts():
    f=np.zeros((120,160,3),np.uint8);t=FaceTracker()
    t.update(Fraction(0),f,[face(30)])
    assert t.update(Fraction(1,30),f,[])==[]
    f=frame();t.update(Fraction(2,30),f,[face(30)])
    assert t.update(Fraction(2,30),f,[])==[]


def test_frozen_ema_uses_selected_30fps_weight():
    f=frame()
    t=FaceTracker()
    t.update(Fraction(0),f,[face(30)])
    observation=t.update(Fraction(1,30),f,[face(36)])[0]
    np.testing.assert_allclose(observation.smooth[:2], (32.7,30))
    assert observation.box[0]<=36 and observation.box[2]>=66
