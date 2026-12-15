"""B04 sequential CFR export contracts; fixtures are generated locally."""
import hashlib
import json
from pathlib import Path
import subprocess
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from detector import DetectionError
from processor import VideoProcessingError, process_video


def ffmpeg(*args):
    return subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-n', *map(str,args)], check=True, capture_output=True)


def probe(path):
    r = subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-show_streams', '-of', 'json', str(path)], check=True, capture_output=True)
    return json.loads(r.stdout)['streams']


@pytest.fixture
def source(tmp_path):
    path = tmp_path / 'synthetic input.mp4'
    ffmpeg('-f','lavfi','-i','testsrc2=size=160x120:rate=30000/1001', '-f','lavfi','-i','sine=frequency=440:sample_rate=48000','-frames:v','6','-c:v','libx264','-pix_fmt','yuv420p','-c:a','aac','-shortest',path)
    return path


def test_sequential_cfr_export(source,tmp_path):
    before=hashlib.sha256(source.read_bytes()).hexdigest()
    dest=tmp_path/'processed.mp4'
    d=Mock(); d.detect_people.side_effect=[[],[(10,10,90,110,.9)],[],[(0,0,80,100,.9)],[],[]]
    d.detect_faces.side_effect=[[],[(30,20,50,45,.95)],[],[],[],[],[],[]]
    progress=[]; phases=[]
    def phase(*args):
        assert not dest.exists()
        phases.append(args)
    stats=process_video(source,dest,d,1.0,progress=lambda done,total:progress.append((done,total)),phase=phase)
    assert phases==[('frames',0,6),('verify',)]
    assert stats['frames_processed']==6 and stats['person_detections']==2
    assert stats['face_detections']==1 and stats['face_regions']==1
    assert stats['elapsed_seconds']>0 and stats['processing_fps']>0
    assert d.detect_people.call_count==6 and d.detect_faces.call_count==8
    assert progress==[(i,6) for i in range(1,7)]
    stream,=probe(dest)
    assert stream['codec_name']=='h264' and stream['pix_fmt']=='yuv420p'
    assert (stream['width'],stream['height'])==(160,120)
    assert stream['avg_frame_rate']=='30000/1001' and int(stream['nb_read_frames'])==6
    cap=cv2.VideoCapture(str(dest)); count=0
    try:
        while True:
            ok,frame=cap.read()
            if not ok: break
            assert frame.shape==(120,160,3);count+=1
    finally:cap.release()
    assert count==6 and hashlib.sha256(source.read_bytes()).hexdigest()==before
    assert not list(tmp_path.glob('.privacy-*'))


def test_detection_failure_no_export(source,tmp_path):
    d=Mock();d.detect_people.side_effect=[[],DetectionError('failed')];d.detect_faces.return_value=[]
    dest=tmp_path/'failed.mp4'
    with pytest.raises(DetectionError):process_video(source,dest,d,1.0)
    assert not dest.exists() and not list(tmp_path.glob('.privacy-*'))


def test_collision_and_input_protection(source,tmp_path):
    dest=tmp_path/'existing.mp4';dest.write_bytes(b'keep')
    with pytest.raises(FileExistsError):process_video(source,dest,Mock(),1.0)
    with pytest.raises(FileExistsError):process_video(source,source,Mock(),1.0)
    assert dest.read_bytes()==b'keep'


def test_audio_preservation(source,tmp_path):
    d=Mock();d.detect_people.return_value=[];d.detect_faces.return_value=[]
    dest=tmp_path/'audio.mp4'
    with pytest.warns(RuntimeWarning,match='voices'):
        stats=process_video(source,dest,d,1.0,preserve_audio=True)
    assert stats['audio_preserved'] and stats['frames_processed']==6
    video,audio=probe(dest)
    assert video['codec_name']=='h264' and audio['codec_name']=='aac'
    assert int(video['nb_read_frames'])==6
    original=next(s for s in probe(source) if s['codec_type']=='audio')
    assert abs(float(audio['start_time'])-float(original['start_time']))<.05
    assert abs(float(audio['duration'])-float(original['duration']))<.05


def test_corrupt_input(tmp_path):
    src=tmp_path/'bad.mp4';src.write_bytes(b'not a video')
    with pytest.raises(VideoProcessingError):process_video(src,tmp_path/'out.mp4',Mock(),1.0)
    assert not (tmp_path/'out.mp4').exists()


def timestamps(path):
    r=subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_frames','-show_entries','frame=best_effort_timestamp_time','-of','json',str(path)],check=True,capture_output=True)
    return [float(x['best_effort_timestamp_time']) if 'best_effort_timestamp_time' in x else None for x in json.loads(r.stdout)['frames']]


def test_odd_dimensions_preserved(tmp_path):
    src=tmp_path/'odd.mkv'
    ffmpeg('-f','lavfi','-i','testsrc=size=161x121:rate=5','-frames:v','3','-c:v','libx264','-pix_fmt','yuv444p',src)
    d=Mock();d.detect_people.return_value=[];d.detect_faces.return_value=[];dest=tmp_path/'out.mp4'
    stats=process_video(src,dest,d,1.0)
    video,=probe(dest)
    assert (video['width'],video['height'],video['nb_read_frames'])==(161,121,'3')
    assert stats['frames_processed']==3 and d.detect_people.call_count==3


def test_vfr_timestamps_preserved(tmp_path):
    src=tmp_path/'vfr.mp4'
    ffmpeg('-f','lavfi','-i','testsrc2=size=160x120:rate=10','-frames:v','6','-vf',r"setpts=if(lt(N\,3)\,N\,N+2)/10/TB",'-fps_mode','vfr','-c:v','libx264',src)
    d=Mock();d.detect_people.return_value=[];d.detect_faces.return_value=[];dest=tmp_path/'out.mp4'
    stats=process_video(src,dest,d,1.0)
    assert stats['frames_processed']==6 and d.detect_people.call_count==6
    assert timestamps(dest)==pytest.approx(timestamps(src),abs=1e-5)


def test_encoder_nonzero_exit(source,tmp_path,monkeypatch):
    import sys
    import processor
    original = subprocess.Popen
    def fake_encoder(args, *a, **kw):
        if args[0] == 'ffmpeg':
            args = [sys.executable, '-c', 'import sys; sys.stdin.buffer.read(); sys.exit(7)']
        return original(args, *a, **kw)
    monkeypatch.setattr(processor.subprocess,'Popen',fake_encoder)
    d=Mock();d.detect_people.return_value=[];d.detect_faces.return_value=[]
    dest=tmp_path/'encoder_failed.mp4'
    with pytest.raises(VideoProcessingError,match='encoding failed'):
        process_video(source,dest,d,1.0)
    assert not dest.exists() and not list(tmp_path.glob('.privacy-*'))


def test_late_collision_preserves_other_output(source,tmp_path):
    d=Mock();d.detect_people.return_value=[];d.detect_faces.return_value=[]
    dest=tmp_path/'race.mp4'
    def progress(done,total):
        if done==total:dest.write_bytes(b'other output')
    with pytest.raises(FileExistsError):process_video(source,dest,d,1.0,progress=progress)
    assert dest.read_bytes()==b'other output' and not list(tmp_path.glob('.privacy-*'))


def test_incomplete_decode_no_export(source,tmp_path,monkeypatch):
    import processor
    cap=Mock();cap.isOpened.return_value=True;cap.read.side_effect=[(True,np.zeros((120,160,3),np.uint8)),(False,None)]
    monkeypatch.setattr(processor.cv2,'VideoCapture',lambda *a:cap)
    d=Mock();d.detect_people.return_value=[];d.detect_faces.return_value=[];dest=tmp_path/'incomplete.mp4'
    with pytest.raises(VideoProcessingError,match='Incomplete decode'):
        process_video(source,dest,d,1.0)
    cap.release.assert_called_once();assert not dest.exists() and not list(tmp_path.glob('.privacy-*'))


def test_real_motion_clip(tmp_path):
    import torch
    from detector import Detector
    root=Path(__file__).resolve().parents[1]
    source=root/'samples/raw/b04_crew1_cfr.mp4'
    if not source.exists():pytest.skip('Acquire the licensed B04 clip as documented in samples/README.md')
    original=hashlib.sha256(source.read_bytes()).hexdigest()
    assert original=='d00b3cb86116425c6f21b410fa76371364ddcbf174b060113bbaacf0f4bd31c4'
    dest=tmp_path/'real.mp4';d=Detector('auto')
    stats=process_video(source,dest,d,1.0)
    assert stats['frames_processed']==24 and stats['person_detections']>0
    assert stats['face_regions']>0
    assert d._person.predictor.device.type==('cuda' if torch.cuda.is_available() else 'cpu')
    stream,=probe(dest)
    assert (stream['width'],stream['height'],stream['avg_frame_rate'],int(stream['nb_read_frames']))==(640,360,'12/1',24)
    assert hashlib.sha256(source.read_bytes()).hexdigest()==original


@pytest.mark.parametrize('extension,codec', [('mp4','libx264'),('avi','mpeg4'),('mov','libx264'),('mkv','libx264')])
def test_required_containers(extension,codec,tmp_path):
    src=tmp_path/('input space \u6d4b\u8bd5.'+extension);dest=tmp_path/'processed \u6d4b\u8bd5.mp4'
    ffmpeg('-f','lavfi','-i','testsrc2=size=160x120:rate=10','-frames:v','6','-c:v',codec,'-pix_fmt','yuv420p',src)
    before=hashlib.sha256(src.read_bytes()).hexdigest();d=Mock();d.detect_people.return_value=[];d.detect_faces.return_value=[]
    stats=process_video(src,dest,d,1.0,preserve_audio=True)
    assert stats['frames_processed']==6 and not stats['audio_preserved']
    video,=probe(dest)
    assert (video['width'],video['height'],video['avg_frame_rate'],video['nb_read_frames'])==(160,120,'10/1','6')
    assert hashlib.sha256(src.read_bytes()).hexdigest()==before


def test_empty_and_truncated(source,tmp_path):
    d=Mock();d.detect_people.return_value=[];d.detect_faces.return_value=[]
    for name,data in [('empty.mp4',b''),('truncated.mp4',source.read_bytes()[:len(source.read_bytes())//2])]:
        src=tmp_path/name;src.write_bytes(data);dest=tmp_path/'bad_out.mp4'
        with pytest.raises(VideoProcessingError):process_video(src,dest,d,1.0)
        assert not dest.exists() and not list(tmp_path.glob('.privacy-*'))


def test_rotation_preserved(source,tmp_path):
    src=tmp_path/'rotated.mov';ffmpeg('-display_rotation','90','-i',source,'-map','0:v:0','-c:v','copy',src)
    d=Mock();d.detect_people.return_value=[];d.detect_faces.return_value=[];dest=tmp_path/'rotated_out.mp4'
    stats=process_video(src,dest,d,1.0)
    video,=probe(dest)
    assert (video['width'],video['height'],video['nb_read_frames'])==(160,120,'6')
    assert any(x.get('rotation')==90 for x in video.get('side_data_list',[]))
    assert d.detect_people.call_args.args[0].shape==(160,120,3)


def test_delayed_audio(source,tmp_path):
    src=tmp_path/'delayed.mov';dest=tmp_path/'delayed_out.mp4'
    ffmpeg('-f','lavfi','-i','testsrc2=size=160x120:rate=10:duration=1','-itsoffset','0.2','-f','lavfi','-i','sine=frequency=440:sample_rate=48000:duration=0.6','-map','0:v','-map','1:a','-c:v','libx264','-c:a','pcm_s16le',src)
    d=Mock();d.detect_people.return_value=[];d.detect_faces.return_value=[]
    with pytest.warns(RuntimeWarning,match='voices'):stats=process_video(src,dest,d,1.0,preserve_audio=True)
    assert stats['frames_processed']==10 and stats['audio_preserved']
    video,audio=probe(dest);assert int(video['nb_read_frames'])==10
    assert abs(float(audio['start_time'])-.2)<.05 and abs(float(audio['duration'])-.6)<.05


def test_disk_write_failure(source,tmp_path,monkeypatch):
    import errno,processor
    def fail(*args,**kwargs):raise OSError(errno.ENOSPC,'No space left on device')
    monkeypatch.setattr(processor.tempfile,'TemporaryDirectory',fail)
    d=Mock();d.detect_people.return_value=[];d.detect_faces.return_value=[];dest=tmp_path/'disk.mp4'
    with pytest.raises(VideoProcessingError,match='space|[Dd]isk|[Oo]utput'):
        process_video(source,dest,d,1.0)
    assert not dest.exists()


def test_stalled_encoder_is_killed(source,tmp_path,monkeypatch):
    import sys,time,processor
    original=subprocess.Popen; children=[]
    def stalled(args,*a,**kw):
        if args[0]=='ffmpeg':
            child=original([sys.executable,'-c','import time; time.sleep(60)'],*a,**kw)
            children.append(child);return child
        return original(args,*a,**kw)
    monkeypatch.setattr(processor.subprocess,'Popen',stalled)
    monkeypatch.setattr(processor,'ENCODE_TIMEOUT',.5)
    d=Mock();d.detect_people.return_value=[];d.detect_faces.return_value=[];dest=tmp_path/'stalled.mp4';start=time.monotonic()
    with pytest.raises(VideoProcessingError,match='timed out'):process_video(source,dest,d,1.0)
    assert time.monotonic()-start<15 and children and all(c.poll() is not None for c in children)
    assert not dest.exists() and not list(tmp_path.glob('.privacy-*'))


def test_source_changed_before_publication(source,tmp_path):
    import os
    d=Mock();d.detect_people.return_value=[];d.detect_faces.return_value=[];dest=tmp_path/'changed.mp4'
    def progress(done,total):
        if done==total:
            stat=source.stat();os.utime(source,ns=(stat.st_atime_ns,stat.st_mtime_ns-10_000_000_000))
    with pytest.raises(VideoProcessingError,match='[Cc]hanged'):
        process_video(source,dest,d,1.0,progress=progress)
    assert not dest.exists() and not list(tmp_path.glob('.privacy-*'))


@pytest.mark.parametrize('extension,video_codec',[('avi','mpeg4'),('mkv','libx264')])
def test_audio_pcm_containers(extension,video_codec,tmp_path):
    src=tmp_path/('pcm.'+extension);dest=tmp_path/'pcm_out.mp4'
    ffmpeg('-f','lavfi','-i','testsrc2=size=160x120:rate=10:duration=1','-f','lavfi','-i','sine=frequency=440:sample_rate=48000:duration=1','-c:v',video_codec,'-c:a','pcm_s16le',src)
    d=Mock();d.detect_people.return_value=[];d.detect_faces.return_value=[]
    with pytest.warns(RuntimeWarning,match='voices'):stats=process_video(src,dest,d,1.0,preserve_audio=True)
    video,audio=probe(dest);assert stats['audio_preserved'] and stats['frames_processed']==10
    assert video['nb_read_frames']=='10' and audio['codec_name']=='aac' and abs(float(audio['duration'])-1)<.05


def test_fractional_mkv(tmp_path):
    src=tmp_path/'fractional.mkv';dest=tmp_path/'fractional_out.mp4'
    ffmpeg('-f','lavfi','-i','testsrc2=size=160x120:rate=30000/1001','-frames:v','12','-c:v','libx264',src)
    d=Mock();d.detect_people.return_value=[];d.detect_faces.return_value=[];stats=process_video(src,dest,d,1.0)
    assert stats['fps_fraction']=='30000/1001' and stats['frames_processed']==12
    video,=probe(dest);assert video['avg_frame_rate']=='30000/1001' and video['nb_read_frames']=='12'


def test_multiple_audio_tracks_rejected_or_removed(tmp_path):
    src=tmp_path/'multi.mkv';dest=tmp_path/'silent.mp4'
    ffmpeg('-f','lavfi','-i','testsrc2=size=160x120:rate=5:duration=1','-f','lavfi','-i','sine=frequency=440:sample_rate=48000:duration=1','-f','lavfi','-i','sine=frequency=880:sample_rate=48000:duration=1','-map','0:v','-map','1:a','-map','2:a','-c:v','libx264','-c:a','pcm_s16le',src)
    d=Mock();d.detect_people.return_value=[];d.detect_faces.return_value=[]
    with pytest.raises(VideoProcessingError,match='exactly one audio stream'):
        process_video(src,dest,d,1.0,preserve_audio=True)
    assert not dest.exists();assert not process_video(src,dest,d,1.0)['audio_preserved']
    video,=probe(dest);assert video['nb_read_frames']=='5'


def test_audio_mux_failure_cleanup(source,tmp_path,monkeypatch):
    import processor
    def fail(video,source,destination,fps):
        destination.write_bytes(b'partial');raise VideoProcessingError('Audio mux failed')
    monkeypatch.setattr(processor,'_mux_audio',fail)
    d=Mock();d.detect_people.return_value=[];d.detect_faces.return_value=[];dest=tmp_path/'mux_failed.mp4'
    with pytest.warns(RuntimeWarning,match='voices'),pytest.raises(VideoProcessingError,match='Audio mux failed'):
        process_video(source,dest,d,1.0,preserve_audio=True)
    assert not dest.exists() and not list(tmp_path.glob('.privacy-*'))


def test_movie_timescale_rounding(tmp_path):
    # Content-dependent H.264 edit-list rounding at 30 FPS: 31 frames.
    source=tmp_path/'motion.mp4'
    rng=np.random.default_rng(42)
    cmd=['ffmpeg','-v','error','-n','-f','rawvideo','-pixel_format','bgr24','-video_size','160x120','-framerate','30','-i','pipe:0','-an','-c:v','libx264','-preset','fast','-crf','18','-pix_fmt','yuv420p','-fps_mode','passthrough','-movie_timescale','3000',str(source)]
    enc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    try:
        for i in range(31):
            frame=rng.integers(0,256,(120,160,3),dtype=np.uint8) if i%7==0 else np.full((120,160,3),i%256,np.uint8)
            enc.stdin.write(frame.tobytes())
        enc.stdin.close(); assert enc.wait()==0
    finally:
        if enc.poll() is None: enc.kill(); enc.wait()
    d=Mock(); d.detect_people.return_value=[];d.detect_faces.return_value=[]
    output=tmp_path/'motion_out.mp4'
    stats=process_video(source,output,d)
    assert stats['frames_processed']==31 and stats['fps_fraction']=='30'
    stream,=probe(output)
    assert stream['avg_frame_rate']=='30/1' and int(stream['nb_read_frames'])==31


@pytest.mark.parametrize('extension,codec', [('webm','libvpx-vp9'),('wmv','wmv2'),('mpg','mpeg2video'),('flv','flv')])
def test_extra_containers(extension,codec,tmp_path):
    src=tmp_path/('extra.'+extension);dest=tmp_path/'extra.mp4'
    ffmpeg('-f','lavfi','-i','testsrc2=size=160x120:rate=25','-frames:v','12','-c:v',codec,src)
    d=Mock();d.detect_people.return_value=[];d.detect_faces.return_value=[]
    stats=process_video(src,dest,d,1.0)
    assert stats['frames_processed']==12
    expected=timestamps(src);actual=timestamps(dest)
    assert len(actual)==len(expected)==12
    assert actual==pytest.approx([v-expected[0] if v is not None else i/25 for i,v in enumerate(expected)],abs=2e-5)


def test_anamorphic_video(tmp_path):
    src=tmp_path/'sar.mp4';dest=tmp_path/'sar_out.mp4'
    ffmpeg('-f','lavfi','-i','testsrc2=size=160x120:rate=10','-frames:v','4','-vf','setsar=4/3','-c:v','libx264',src)
    d=Mock();d.detect_people.return_value=[];d.detect_faces.return_value=[];process_video(src,dest,d)
    video,=probe(dest);assert video['sample_aspect_ratio']=='4:3' and video['nb_read_frames']=='4'


@pytest.mark.parametrize('extension,codec', [('mkv','libx265'),('webm','libaom-av1'),('mov','prores_ks'),('ts','mpeg2video')])
def test_additional_codecs(extension,codec,tmp_path):
    src=tmp_path/('codec.'+extension);dest=tmp_path/'codec.mp4'
    opts=['-threads','2']
    if codec=='libx265':opts+=['-x265-params','pools=2:frame-threads=1:log-level=error']
    if codec=='libaom-av1':opts+=['-cpu-used','8']
    ffmpeg('-f','lavfi','-i','testsrc2=size=160x120:rate=25','-frames:v','8','-c:v',codec,*opts,src)
    d=Mock();d.detect_people.return_value=[];d.detect_faces.return_value=[];stats=process_video(src,dest,d)
    assert stats['frames_processed']==8 and d.detect_people.call_count==8
    stream,=probe(dest);assert (stream['width'],stream['height'],stream['nb_read_frames'])==(160,120,'8')


def test_interlaced_preprocessing(tmp_path):
    src=tmp_path/'interlaced.mpg';dest=tmp_path/'progressive.mp4'
    ffmpeg('-f','lavfi','-i','testsrc2=size=160x120:rate=50','-vf','tinterlace=mode=interleave_top','-frames:v','8','-c:v','mpeg2video','-flags','+ilme+ildct',src)
    d=Mock();d.detect_people.return_value=[];d.detect_faces.return_value=[];stats=process_video(src,dest,d)
    video,=probe(dest);assert stats['frames_processed']==8 and video['field_order']=='progressive'
    assert video['nb_read_frames']=='8' and (video['width'],video['height'])==(160,120)


def test_nonstandard_extension_content_probe(source,tmp_path):
    src=tmp_path/'recording.data';src.write_bytes(source.read_bytes());dest=tmp_path/'processed.mp4'
    d=Mock();d.detect_people.return_value=[];d.detect_faces.return_value=[];assert process_video(src,dest,d)['frames_processed']==6


def test_vfr_audio_preserved(tmp_path):
    src=tmp_path/'vfr_audio.mp4';dest=tmp_path/'processed.mp4'
    ffmpeg('-f','lavfi','-i','testsrc2=size=160x120:rate=10','-f','lavfi','-i','sine=frequency=440:sample_rate=48000:duration=0.8','-frames:v','6','-vf',r'setpts=if(lt(N\,3)\,N\,N+2)/10/TB','-fps_mode','vfr','-c:v','libx264','-c:a','aac',src)
    d=Mock();d.detect_people.return_value=[];d.detect_faces.return_value=[]
    with pytest.warns(RuntimeWarning,match='voices'):stats=process_video(src,dest,d,preserve_audio=True)
    assert stats['frames_processed']==6 and stats['audio_preserved']
    assert timestamps(dest)==pytest.approx(timestamps(src),abs=1e-5)


def test_burst_vfr_timestamps_preserved(tmp_path):
    src=tmp_path/'burst.mp4';dest=tmp_path/'burst_out.mp4'
    ffmpeg('-f','lavfi','-i','testsrc2=size=160x120:rate=100','-frames:v','8','-vf',r'settb=1/1000,setpts=if(lt(N\,3)\,N*100\,200+(N-2)*10)','-enc_time_base','1/1000','-fps_mode','passthrough','-c:v','libx264','-bf','0','-movie_timescale','1000',src)
    d=Mock();d.detect_people.return_value=[];d.detect_faces.return_value=[];stats=process_video(src,dest,d)
    assert stats['frames_processed']==8 and d.detect_people.call_count==8
    assert timestamps(dest)==pytest.approx(timestamps(src),abs=1e-6)
    assert min(np.diff(timestamps(src)))==pytest.approx(.01)


@pytest.mark.parametrize('extension', ['mp4', 'mkv'])
def test_person_only_does_not_mask_and_preserves_sequence(tmp_path, monkeypatch, extension):
    import processor
    source = tmp_path / ('edge.' + extension)
    timing = ['-vf', r"setpts=if(lt(N\,8)\,N\,N+3)/30/TB", '-fps_mode', 'vfr'] if extension == 'mkv' else []
    ffmpeg('-f','lavfi','-i','testsrc2=size=320x240:rate=30',
           '-frames:v','10',*timing,'-c:v','libx264','-pix_fmt','yuv420p',source)
    dest = tmp_path/'face_only.mp4'
    d=Mock()
    d.detect_people.side_effect=[[(0,30,50,220,.9)] if i==4 else [] for i in range(10)]
    d.detect_faces.return_value=[]
    actual=[]; original=processor.blur_regions
    def capture(frame, regions, intensity):
        actual.append(list(regions))
        return original(frame,regions,intensity)
    monkeypatch.setattr(processor,'blur_regions',capture)
    progress=[]; phases=[]
    def phase(*args):
        assert not dest.exists()
        phases.append(args)
    stats=process_video(source,dest,d,progress=lambda i,n:progress.append((i,n)),phase=phase)
    assert phases==[('frames',0,10),('verify',)]
    assert [i for i,r in enumerate(actual) if r] == []
    assert stats['frames_processed']==10 and stats['person_detections']==1
    assert stats['face_regions']==0 and d.detect_people.call_count==10
    assert progress==[(i,10) for i in range(1,11)]
    assert timestamps(dest)==pytest.approx(timestamps(source),abs=1e-5)

@pytest.mark.parametrize("extension", ["mp4", "mkv"])
def test_recovery_count_and_timing_across_export_paths(tmp_path, extension):
    source = tmp_path / ("static." + extension)
    timing = ["-vf", r"setpts=if(lt(N\,4)\,N\,N+10)/30/TB", "-fps_mode", "vfr"] if extension == "mkv" else []
    ffmpeg("-f","lavfi","-i","testsrc=size=160x120:rate=30",
           "-vf","loop=loop=9:size=1:start=0" if not timing else r"loop=loop=9:size=1:start=0,setpts=if(lt(N\,4)\,N\,N+10)/30/TB",
           "-frames:v","10","-fps_mode","vfr","-c:v","libx264","-pix_fmt","yuv420p",source)
    d=Mock();d.detect_people.return_value=[]
    d.detect_faces.side_effect=[[(20,20,80,80,.95)]]+[[] for _ in range(9)]
    dest=tmp_path/"result.mp4"
    stats=process_video(source,dest,d)
    assert stats["frames_processed"]==10
    assert stats["face_regions"]==1 and stats["face_detections"]==1
    assert stats["recovered_regions"]==(3 if extension=="mkv" else 4)
    assert timestamps(dest)==pytest.approx(timestamps(source),abs=1e-5)
