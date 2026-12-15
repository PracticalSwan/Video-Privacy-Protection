"""B06 callback contracts and local video integration."""
from pathlib import Path
from unittest.mock import Mock

import pytest

import app
from detector import DetectionError
from processor import VideoProcessingError


@pytest.fixture
def service(tmp_path):
    uploads = tmp_path / 'uploads'
    uploads.mkdir()
    runs = tmp_path / 'runs'
    runs.mkdir()
    factory = Mock(return_value=Mock(device='cpu'))
    return app.VideoService(uploads, runs, detector_factory=factory), uploads, runs, factory


@pytest.mark.parametrize('name', [None, 'invalid.txt', 'missing.mp4', 'empty.mp4'])
def test_invalid_input(service, name):
    svc, uploads, runs, factory = service
    if name == 'invalid.txt': (uploads / name).write_text('bad')
    if name == 'empty.mp4': (uploads / name).touch()
    with pytest.raises((ValueError, VideoProcessingError)):
        svc.process(None if name is None else str(uploads / name), 1.0, False)
    assert not list(runs.iterdir()) and not factory.called


def test_outside_upload_root(service, tmp_path):
    svc, uploads, runs, factory = service
    source = tmp_path / 'outside.mp4'; source.write_bytes(b'private')
    with pytest.raises(ValueError, match='upload'):
        svc.process(str(source), 1.0, False)
    assert not factory.called and not list(runs.iterdir())


def test_failed_run_cleanup(service, monkeypatch):
    svc, uploads, runs, _ = service
    source = uploads / 'bad.mp4';source.write_bytes(b'video')
    def fail(src, dst, detector, **kwargs):
        dst.write_bytes(b'partial');raise DetectionError('failure')
    monkeypatch.setattr(app,'process_video',fail)
    with pytest.raises(DetectionError):svc.process(str(source), 1.0, False)
    assert not list(runs.iterdir()) and source.read_bytes()==b'video'


def test_success_unique_runs_and_lazy_model(service, monkeypatch):
    svc, uploads, runs, factory = service
    source = uploads / 'good.mp4'; source.write_bytes(b'input')
    def fake(src,dst,detector,**kwargs):
        dst.write_bytes(b'processed');return {'frames_processed':2,'width':160,'height':120,'fps':10,'person_detections':1,'face_detections':1,'face_regions':1,'recovered_regions':0,'elapsed_seconds':.2,'processing_fps':10,'audio_preserved':False}
    monkeypatch.setattr(app,'process_video',fake)
    monkeypatch.setattr(app,'_original_preview',lambda source,run:source)
    first=svc.process(str(source),1.0,False);second=svc.process(str(source),2.0,False)
    assert first.output != second.output and first.output.read_bytes()==b'processed'
    assert first.stats['frames_processed']==2 and first.stats['device']=='cpu'
    assert factory.call_count==1 and len(list(runs.iterdir()))==2
    svc.discard(first.run_dir)
    assert not first.run_dir.exists() and second.output.exists()
    svc.discard(uploads)
    assert source.exists()


def test_callback_clears_download_on_failure(service, monkeypatch):
    svc,uploads,runs,_=service
    def fail(*args,**kwargs):raise VideoProcessingError('Invalid video')
    monkeypatch.setattr(svc,'process',fail)
    states=list(app.run_ui(svc,None,1.,False,None,progress=lambda *a,**k:None))
    assert len(states)==2
    assert states[0][0:3]==(None,None,None)
    assert states[-1][0:3]==(None,None,None)
    assert 'Invalid video' in states[-1][3]
    assert states[-1][4] is None


def test_corrupt_metadata_error_is_actionable(service, monkeypatch):
    svc, _, _, _ = service
    def fail(*args, **kwargs):
        raise VideoProcessingError('FFprobe metadata failed: private temporary path')
    monkeypatch.setattr(svc, 'process', fail)
    result = list(app.run_ui(svc, None, 1., False, None, progress=lambda *a, **k: None))[-1]
    assert 'damaged or unsupported' in result[3] and 'private temporary path' not in result[3]
    assert result[:3] == (None, None, None)


def test_progress_and_success_callback(service, monkeypatch):
    svc, uploads, runs, _ = service
    source = uploads / 'input.mp4'; source.write_bytes(b'input')
    def fake(src, dst, detector, **kwargs):
        kwargs['progress'](1, 2); kwargs['progress'](2, 2)
        dst.write_bytes(b'processed')
        return {'frames_processed': 2, 'width': 160, 'height': 120, 'fps': 10, 'person_detections': 1, 'face_detections': 1, 'face_regions': 1, 'recovered_regions': 0, 'elapsed_seconds': .2, 'processing_fps': 10, 'audio_preserved': False}
    monkeypatch.setattr(app, 'process_video', fake)
    monkeypatch.setattr(app, '_original_preview', lambda src, run: src)
    events = []
    result = list(app.run_ui(svc, str(source), 1., False, None, progress=lambda value, **kw: events.append((value, kw['desc']))))
    assert result[0][:3] == (None, None, None)
    assert result[-1][1] == result[-1][2] and Path(result[-1][2]).is_file()
    assert result[-1][3].startswith('Complete')
    assert events == [(0, 'Validating input and loading models'), ((1, 2), 'Processing frame 1/2'), ((2, 2), 'Verifying output and preparing preview')]


def test_odd_video_preview_and_download(service):
    import subprocess, json
    svc,uploads,runs,factory=service
    factory.return_value.detect_people.return_value=[];factory.return_value.detect_faces.return_value=[]
    src=uploads/'odd.mp4'
    subprocess.run(['ffmpeg','-v','error','-n','-f','lavfi','-i','testsrc=size=161x121:rate=5','-frames:v','3','-c:v','libx264','-pix_fmt','yuv444p',str(src)],check=True)
    result=svc.process(str(src),1.,False)
    assert result.preview != result.output and result.preview.is_file()
    for path,size in [(result.output,(161,121)),(result.preview,(162,122)),(result.original,(162,122))]:
        stream=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_streams','-of','json',str(path)]))['streams'][0]
        assert (stream['width'],stream['height'])==size and stream['nb_read_frames']=='3'


def test_upload_nonstandard_extension(service):
    import subprocess
    svc,uploads,_,factory=service
    factory.return_value.detect_people.return_value=[];factory.return_value.detect_faces.return_value=[]
    source=uploads/'movie.data'
    subprocess.run(['ffmpeg','-v','error','-n','-f','lavfi','-i','testsrc2=size=160x120:rate=5','-frames:v','3','-c:v','libx264','-f','mp4',str(source)],check=True)
    assert svc.process(str(source),1.,False).stats['frames_processed']==3


def test_prepare_source_is_local_and_rejects_corrupt_without_loading_model(service, tmp_path):
    svc, uploads, runs, factory = service
    outside = tmp_path / 'outside.mp4'
    outside.write_bytes(b'private')
    bad = uploads / 'bad.mp4'
    bad.write_bytes(b'not video')
    with pytest.raises(ValueError, match='upload'):
        svc.prepare_source(str(outside))
    with pytest.raises(VideoProcessingError):
        svc.prepare_source(str(bad))
    assert not factory.called and not list(runs.iterdir())


def test_prepare_source_preview_before_processing(service):
    import subprocess
    svc, uploads, runs, factory = service
    src = uploads / 'source.avi'
    subprocess.run(['ffmpeg','-v','error','-n','-f','lavfi','-i',
                    'testsrc2=size=160x120:rate=5','-frames:v','3','-c:v','mpeg4',str(src)],check=True)
    selection = svc.prepare_source(str(src))
    assert selection['valid'] and Path(selection['preview']).is_file()
    assert selection['metadata'] == '160 × 120'
    assert not factory.called
    svc.discard(selection['run'])
    assert src.is_file() and not list(runs.iterdir())
