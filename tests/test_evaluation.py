"""Local B07 measurement and annotation contracts (no private media)."""
import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

import evaluate_video as ev


def test_union_metrics_and_empty_denominators():
    result=ev.measure((10,10),[(0,0,4,4),(2,0,6,4)],[(0,0,4,4),(0,0,4,4),(8,8,10,10)])
    assert result['target_pixels']==24 and result['covered_pixels']==16
    assert result['mask_pixels']==20 and result['excess_pixels']==4
    assert result['targets']==2 and result['misses']==1
    assert ev.aggregate([result])['coverage']==pytest.approx(2/3)
    empty=ev.aggregate([ev.measure((10,10),[],[])])
    assert empty['coverage'] is None and empty['miss_rate'] is None and empty['excess'] is None


def test_sample_indices_and_invalid_boxes():
    assert ev.sample_indices(24,5)==[0,5,11,17,23]
    assert ev.sample_indices(3,5)==[0,1,2]
    with pytest.raises(ValueError):ev.sample_indices(0,5)
    with pytest.raises(ValueError):ev.mask_for((10,10),[(0,0,11,10)])


def test_annotation_writes_only_reference_json(tmp_path,monkeypatch):
    frame=np.zeros((10,12,3),np.uint8)
    cap=Mock();cap.read.side_effect=[(True,frame.copy()) for _ in range(3)]
    monkeypatch.setattr(ev,'_probe_video',lambda p:dict(frames=3,width=12,height=10))
    monkeypatch.setattr(ev.cv2,'VideoCapture',lambda p:cap)
    for name in ('namedWindow','resizeWindow','destroyAllWindows'):
        monkeypatch.setattr(ev.cv2,name,Mock())
    monkeypatch.setattr(ev.cv2,'selectROIs',Mock(side_effect=[np.array([[1,2,3,4]]),np.empty((0,4),int)]))
    path=tmp_path/'reference.json'
    ev.annotate_video(Path('private.mp4'),path,2)
    data=json.loads(path.read_text())
    assert data['clips'][0]['frames']=={'0':[[1,2,4,6]],'2':[]}
    assert list(tmp_path.iterdir())==[path]
    cap.release.assert_called_once();ev.cv2.destroyAllWindows.assert_called_once()
