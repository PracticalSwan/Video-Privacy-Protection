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
    states=list(app.run_ui(svc,None,1.,False,None))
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
    result = list(app.run_ui(svc, None, 1., False, None))[-1]
    assert 'damaged or unsupported' in result[3] and 'private temporary path' not in result[3]
    assert result[:3] == (None, None, None)


def test_progress_and_success_callback(service, monkeypatch):
    svc, uploads, runs, _ = service
    source = uploads / 'input.mp4'; source.write_bytes(b'input')
    def fake(src, dst, detector, **kwargs):
        kwargs['phase']('frames', 0, 2)
        kwargs['progress'](1, 2); kwargs['progress'](2, 2)
        kwargs['phase']('verify')
        dst.write_bytes(b'processed')
        return {'frames_processed': 2, 'width': 160, 'height': 120, 'fps': 10, 'person_detections': 1, 'face_detections': 1, 'face_regions': 1, 'recovered_regions': 0, 'elapsed_seconds': .2, 'processing_fps': 10, 'audio_preserved': False}
    monkeypatch.setattr(app, 'process_video', fake)
    monkeypatch.setattr(app, '_original_preview', lambda src, run: src)
    monkeypatch.setattr(app, 'time', Mock(monotonic=lambda: 10.0))
    result = list(app.run_ui(svc, str(source), 1., False, None))
    assert result[0][:3] == (None, None, None)
    assert result[-1][1] == result[-1][2] and Path(result[-1][2]).is_file()
    assert result[-1][3].startswith('Complete')
    phases = [r[3] for r in result[:-1]]
    assert phases == [app.Phase('validate'), app.Phase('models'), app.Phase('preflight'),
                      app.Phase('frames', 0, 2), app.Phase('frames', 2, 2), app.Phase('verify')]
    assert all(r[2] == app.gr.skip() for r in result[1:-1])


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


def test_inline_progress_is_honest():
    html = app._status_html(app.Phase('frames', 2, 5))
    assert 'data-phase="frames"' in html
    assert 'aria-valuenow="2"' in html and 'aria-valuemax="5"' in html
    assert '2 / 5 frames' in html
    pending = app._status_html(app.Phase('verify'))
    assert 'role="progressbar"' in pending and 'aria-valuenow' not in pending
    assert 'Export ready' not in pending


def test_source_preparation_reports_preview_phase(service, monkeypatch):
    svc, uploads, _, _ = service
    source = uploads / 'input.mp4'
    source.write_bytes(b'input')
    monkeypatch.setattr(app, '_media_streams', lambda _: [
        {'codec_type': 'video', 'width': 160, 'height': 120}])
    monkeypatch.setattr(app, '_original_preview', lambda source, run: source)
    events = []
    selection = svc.prepare_source(str(source), phase=events.append)
    assert selection['valid'] and events == [app.Phase('source_preview')]



def test_cached_model_and_source_preview_reused(service, monkeypatch):
    svc, uploads, _, factory = service
    source = uploads / 'input.mp4'
    source.write_bytes(b'input')
    monkeypatch.setattr(app, '_media_streams', lambda _: [
        {'codec_type': 'video', 'width': 160, 'height': 120}])
    preview = Mock(return_value=source)
    monkeypatch.setattr(app, '_original_preview', preview)
    selection = svc.prepare_source(str(source))
    def fake(src, dst, detector, **kwargs):
        kwargs['phase']('frames', 0, 2)
        kwargs['progress'](2, 2)
        kwargs['phase']('verify')
        dst.write_bytes(b'processed')
        return {'frames_processed': 2, 'width': 160, 'height': 120, 'fps': 10,
                'person_detections': 1, 'face_detections': 1, 'face_regions': 1,
                'recovered_regions': 0, 'elapsed_seconds': .2, 'processing_fps': 10,
                'audio_preserved': False}
    monkeypatch.setattr(app, 'process_video', fake)
    first = list(app.run_ui(svc, str(source), 1., False, None, selection))
    second = list(app.run_ui(svc, str(source), 2., False, first[-1][4], selection))
    assert first[-1][3].startswith('Complete') and second[-1][3].startswith('Complete')
    assert not any(r[3] == app.Phase('models') for r in second)
    assert preview.call_count == factory.call_count == 1
    assert Path(selection['run']).is_dir() and source.is_file()


def test_stream_abandonment_discards_result():
    discarded = []
    def work(report):
        report(app.Phase('verify'))
        return 'owned result'
    stream = app._work_updates(work, discarded.append)
    assert next(stream) == app.Phase('verify')
    stream.close()
    assert discarded == ['owned result']


def test_worker_exception_reaches_retry_state(service, monkeypatch):
    svc, uploads, _, _ = service
    source = uploads / 'input.mp4'
    source.write_bytes(b'input')
    def fail(src, dst, detector, **kwargs):
        kwargs['phase']('frames', 0, 3)
        raise VideoProcessingError('decode failed')
    monkeypatch.setattr(app, 'process_video', fail)
    states = list(app.run_ui(svc, str(source), 1., False, None))
    assert states[-1][:3] == (None, None, None)
    assert 'decode failed' in states[-1][3]
    assert states[-1][4] is None
    assert all(control['interactive'] for control in states[-1][-4:])




def test_stale_and_duplicate_submission_tokens(service, monkeypatch):
    svc, uploads, _, factory = service
    source = uploads / 'input.mp4'
    source.write_bytes(b'input')
    monkeypatch.setattr(app, '_media_streams', lambda _: [
        {'codec_type': 'video', 'width': 160, 'height': 120}])
    monkeypatch.setattr(app, '_original_preview', lambda source, run: source)
    def fake(src, dst, detector, **kwargs):
        dst.write_bytes(b'processed')
        return {'frames_processed': 2, 'width': 160, 'height': 120, 'fps': 10,
                'person_detections': 1, 'face_detections': 1, 'face_regions': 1,
                'recovered_regions': 0, 'elapsed_seconds': .2, 'processing_fps': 10,
                'audio_preserved': False}
    process = Mock(side_effect=fake)
    monkeypatch.setattr(app, 'process_video', process)
    demo = app.build_app(svc)
    try:
        handlers = {fn.fn.__name__: fn.fn for fn in demo.fns.values() if fn.fn}
        chosen = list(handlers['choose'](str(source), None, None))
        assert all(len(r) == 13 for r in chosen)
        selected, token = chosen[-1][6], chosen[-1][-1]
        states = list(handlers['execute'](str(source), 1., False, None, selected, token))
        assert all(len(r) == 12 for r in states)
        assert 'data-phase="complete"' in states[-1][3]
        result, current, current_token = states[-1][4], states[-1][-2], states[-1][-1]
        assert current_token != token
        duplicate = list(handlers['execute'](str(source), 1., False, result, current, token))
        assert duplicate == [tuple(app.gr.skip() for _ in range(12))]
        assert process.call_count == factory.call_count == 1
        assert Path(result).is_dir()
        source.write_bytes(b'changed input')
        changed = list(handlers['execute'](str(source), 1., False, result, current, current_token))
        assert 'selected video changed' in changed[-1][3]
        assert 'data-phase="error"' in changed[-1][3]
        assert process.call_count == 1
    finally:
        demo.close()


def test_failed_original_preview_removes_partial_file(service, monkeypatch):
    svc, uploads, _, _ = service
    source = uploads / 'input.avi'
    source.write_bytes(b'input')
    monkeypatch.setattr(app, '_media_streams', lambda _: [
        {'codec_type': 'video', 'index': 0, 'width': 160, 'height': 120}])
    def failed_conversion(command, **kwargs):
        Path(command[-1]).write_bytes(b'partial preview')
        return Mock(returncode=1)
    monkeypatch.setattr(app.subprocess, 'run', failed_conversion)
    selection = svc.prepare_source(str(source))
    assert selection['valid'] and selection['preview'] is None
    assert not list(Path(selection['run']).iterdir())
    assert source.read_bytes() == b'input'


def test_failed_processed_preview_keeps_verified_export_only(service, monkeypatch):
    svc, uploads, _, _ = service
    source = uploads / 'input.mp4'
    source.write_bytes(b'input')
    monkeypatch.setattr(app, '_original_preview', lambda src, run: src)
    def verified_process(src, dst, detector, **kwargs):
        dst.write_bytes(b'verified export')
        return {'pixel_format': 'yuv444p'}
    def failed_conversion(command, **kwargs):
        Path(command[-1]).write_bytes(b'partial preview')
        raise app.subprocess.CalledProcessError(1, command)
    monkeypatch.setattr(app, 'process_video', verified_process)
    monkeypatch.setattr(app.subprocess, 'run', failed_conversion)
    result = svc.process(str(source), 1., False)
    assert result.preview is None
    assert list(result.run_dir.iterdir()) == [result.output]
    assert result.output.read_bytes() == b'verified export'
    assert source.read_bytes() == b'input'



def test_preview_collision_preserves_existing_file(tmp_path, monkeypatch):
    preview = tmp_path / 'existing.mp4'
    preview.write_bytes(b'existing')
    converter = Mock()
    monkeypatch.setattr(app.subprocess, 'run', converter)
    with pytest.raises(FileExistsError):
        app._convert_preview(['ffmpeg', str(preview)], preview)
    assert preview.read_bytes() == b'existing'
    converter.assert_not_called()


def test_preview_timeout_removes_partial_file(tmp_path, monkeypatch):
    preview = tmp_path / 'preview.mp4'
    def timeout(command, **kwargs):
        preview.write_bytes(b'partial')
        raise app.subprocess.TimeoutExpired(command, 300)
    monkeypatch.setattr(app.subprocess, 'run', timeout)
    with pytest.raises(app.subprocess.TimeoutExpired):
        app._convert_preview(['ffmpeg', str(preview)], preview)
    assert not preview.exists()


def test_burst_vfr_preview_preserves_frame_timestamps(service):
    import subprocess
    from processor import _probe_media
    svc, uploads, _, factory = service
    src = uploads / 'burst.mp4'
    subprocess.run(['ffmpeg','-v','error','-n','-f','lavfi','-i',
                    'testsrc=size=161x121:rate=100','-frames:v','8',
                    '-vf',r'settb=1/1000,setpts=if(lt(N\,3)\,N*100\,200+(N-2)*10)',
                    '-enc_time_base','1/1000','-fps_mode','passthrough',
                    '-c:v','libx264','-bf','0','-pix_fmt','yuv444p',
                    '-movie_timescale','1000',str(src)],check=True)
    selection = svc.prepare_source(str(src))
    assert selection['valid'] and selection['preview'] is not None
    source, preview = _probe_media(src), _probe_media(selection['preview'])
    assert preview['frames'] == source['frames'] == 8
    assert preview['times'] == source['times']
    assert (preview['width'],preview['height']) == (162,122)
    assert not factory.called
    factory.return_value.detect_people.return_value = []
    factory.return_value.detect_faces.return_value = []
    result = svc.process(str(src), 1., False, selected=selection)
    exported, padded = _probe_media(result.output), _probe_media(result.preview)
    assert exported['times'] == padded['times'] == source['times']
    assert exported['frames'] == padded['frames'] == 8
    assert (exported['width'], exported['height']) == (161,121)
    assert (padded['width'], padded['height']) == (162,122)
