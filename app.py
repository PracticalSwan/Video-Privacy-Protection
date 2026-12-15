"""Local Gradio workspace for face privacy protection."""
import argparse
import base64
from html import escape
import logging
import os
import queue
import time
import shutil
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import gradio as gr
from gradio.processing_utils import video_is_playable

from detector import Detector, DetectionError
from processor import (MIN_INTENSITY, MAX_INTENSITY, VIDEO_EXTENSIONS, MEDIA_FORMATS,
                       VideoProcessingError, process_video, _media_streams, _source_signature)

TITLE = 'Video Privacy Protection'
PROJECT_ROOT = Path(__file__).resolve().parent
LOG = logging.getLogger(__name__)


@dataclass
class Result:
    run_dir: Path
    original: Path | None
    output: Path
    stats: dict
    preview: Path | None = None


def _convert_preview(command, preview):
    """Keep only a complete preview from a new, owned output path."""
    if os.path.lexists(preview):
        raise FileExistsError(f'Preview already exists: {preview}')
    try:
        result = subprocess.run(command, capture_output=True, timeout=300)
        if result.returncode or not preview.is_file() or not preview.stat().st_size:
            raise VideoProcessingError('Preview conversion failed')
        return preview
    except (VideoProcessingError, OSError, subprocess.SubprocessError):
        try:
            preview.unlink(missing_ok=True)
        except OSError:
            LOG.warning('Could not remove partial preview: %s', preview, exc_info=True)
        raise


def _original_preview(source, run):
    """Convert only the comparison preview when needed; never the actual input."""
    streams = _media_streams(source)
    videos = [s for s in streams if s['codec_type']=='video' and not s.get('disposition',{}).get('attached_pic')]
    selected = next((s for s in videos if s.get('disposition',{}).get('default')), videos[0])
    if source.suffix.lower() == '.mp4' and len(videos)==1 and selected.get('pix_fmt')=='yuv420p' and video_is_playable(str(source)):
        return source
    preview = run / 'original-preview.mp4'
    command = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-xerror', '-nostdin', '-n',
               '-protocol_whitelist', 'file', '-format_whitelist', MEDIA_FORMATS,
               '-i', str(source), '-map', f"0:{selected['index']}", '-an', '-c:v', 'libx264', '-preset', 'fast',
               '-crf', '23', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-pix_fmt', 'yuv420p', '-enc_time_base', 'demux', '-fps_mode', 'passthrough', '-movflags', '+faststart', str(preview)]
    return _convert_preview(command, preview)


@dataclass(frozen=True)
class Phase:
    name: str
    done: int | None = None
    total: int | None = None


def _work_updates(work, abandon):
    """Bridge blocking local media work to Gradio's generator."""
    updates = queue.SimpleQueue()
    last_frame = 0.0

    def report(phase):
        nonlocal last_frame
        now = time.monotonic()
        if phase.name == 'frames':
            if phase.done not in (0, phase.total) and now - last_frame < .25:
                return
            last_frame = now
        updates.put(('phase', phase))

    def worker():
        try:
            updates.put(('result', work(report)))
        except BaseException as exc:
            updates.put(('error', exc))

    thread = threading.Thread(target=worker, name='vpp-media-work')
    thread.start()
    delivered = False
    try:
        while True:
            kind, value = updates.get()
            if kind == 'phase':
                yield value
            elif kind == 'error':
                raise value
            else:
                delivered = True
                return value
    finally:
        # Keep ownership of model work until it finishes, even on cancellation.
        thread.join()
        if not delivered:
            while not updates.empty():
                kind, value = updates.get()
                if kind == 'result':
                    abandon(value)


class VideoService:
    """Serialize model use; keep each output in an independently owned directory."""
    def __init__(self, uploads, runs, device='auto', detector_factory=Detector):
        self.uploads = Path(uploads).resolve()
        self.runs = Path(runs).resolve()
        self.device = device
        self.factory = detector_factory
        self.detector = None
        self.lock = threading.Lock()

    def discard(self, run_dir):
        if not run_dir:
            return
        path = Path(run_dir)
        if (not path.is_symlink() and path.resolve().parent == self.runs
                and path.name.startswith('run-') and path.is_dir()):
            try:
                shutil.rmtree(path)
            except OSError:
                LOG.warning('Could not discard owned video run: %s', path, exc_info=True)

    def _source_path(self, upload):
        if not upload:
            raise ValueError('Upload a video before processing.')
        source = Path(upload).resolve()
        if not source.is_relative_to(self.uploads):
            raise ValueError('Select a local video using the upload control.')
        if not source.is_file() or not source.stat().st_size:
            raise ValueError('The uploaded video is missing or empty.')
        return source

    def prepare_source(self, upload, phase=None):
        """Validate the selected local video and prepare a separate source preview."""
        source = self._source_path(upload)
        signature = _source_signature(source)
        streams = _media_streams(source)
        videos = [v for v in streams if v['codec_type'] == 'video' and not v.get('disposition', {}).get('attached_pic')]
        if not videos:
            raise ValueError('Select a file containing a video stream.')
        video = next((v for v in videos if v.get('disposition', {}).get('default')), videos[0])
        metadata = f"{video.get('width', '—')} × {video.get('height', '—')}"
        if phase is not None:
            phase(Phase('source_preview'))
        run = Path(tempfile.mkdtemp(prefix='run-source-', dir=self.runs))
        try:
            try:
                preview = _original_preview(source, run)
            except (VideoProcessingError, OSError, subprocess.SubprocessError):
                LOG.warning('Selected source preview unavailable; processing may still be possible.')
                preview = None
            if _source_signature(source) != signature:
                raise VideoProcessingError('Input video changed during preview preparation.')
            return dict(valid=True, path=str(source), run=str(run), signature=signature,
                        preview=str(preview) if preview else None, metadata=metadata,
                        duration=video.get('duration'))
        except BaseException:
            self.discard(run)
            raise

    def process(self, upload, intensity, preserve_audio, progress=None, phase=None, selected=None):
        source = self._source_path(upload)
        if selected is not None and (str(source) != selected['path'] or
                                     _source_signature(source) != selected['signature']):
            raise ValueError('The selected video changed. Select it again before processing.')
        if source.suffix.lower() not in VIDEO_EXTENSIONS:
            if not any(s['codec_type']=='video' and not s.get('disposition',{}).get('attached_pic') for s in _media_streams(source)):
                raise ValueError('Select a local video file containing a video stream.')
        if isinstance(intensity, bool) or not isinstance(intensity, (int, float)) or not MIN_INTENSITY <= intensity <= MAX_INTENSITY:
            raise ValueError('Blur intensity must be between 0.5 and 3.0.')
        with self.lock:
            run = Path(tempfile.mkdtemp(prefix='run-', dir=self.runs))
            try:
                if self.detector is None:
                    if phase is not None:
                        phase(Phase('models'))
                    self.detector = self.factory(self.device)
                if phase is not None:
                    phase(Phase('preflight'))
                output = run / 'processed.mp4'
                stats = process_video(source, output, self.detector, intensity=intensity,
                                      preserve_audio=preserve_audio, progress=progress,
                                      phase=(lambda *args: phase(Phase(*args))) if phase else None)
                if not output.is_file() or not output.stat().st_size:
                    raise VideoProcessingError('No validated processed output was produced.')
                stats['device'] = self.detector.device
                if selected is not None:
                    original = Path(selected['preview']) if selected.get('preview') else None
                else:
                    try:
                        original = _original_preview(source, run)
                    except (VideoProcessingError, OSError, subprocess.SubprocessError) as exc:
                        LOG.warning('Original preview unavailable: %s', exc)
                        original = None
                preview = output
                if stats.get('pixel_format') == 'yuv444p':
                    if phase is not None:
                        phase(Phase('output_preview'))
                    preview = run / 'processed-preview.mp4'
                    command = ['ffmpeg','-v','error','-xerror','-nostdin','-n','-protocol_whitelist','file','-i',str(output),'-map','0:v:0','-map','0:a?','-vf','pad=ceil(iw/2)*2:ceil(ih/2)*2','-c:v','libx264','-pix_fmt','yuv420p','-enc_time_base','demux','-fps_mode','passthrough','-c:a','copy','-movflags','+faststart',str(preview)]
                    try:
                        _convert_preview(command, preview)
                    except (VideoProcessingError, OSError, subprocess.SubprocessError):
                        LOG.warning('Processed preview conversion failed; validated download remains available.')
                        preview = None
                return Result(run, original, output, stats, preview)
            except BaseException:
                self.discard(run)
                raise


def _status_html(message):
    if isinstance(message, Phase):
        phase = message.name
        title, detail = {
            'validate': ('Validating file', 'Checking the selected local video.'),
            'source_preview': ('Preparing source preview', 'Preparing browser-compatible playback.'),
            'models': ('Preparing models', 'Loading local detection models.'),
            'preflight': ('Checking video', 'Validating frame geometry and timestamps.'),
            'frames': ('Processing frames', 'Applying face privacy masks.'),
            'verify': ('Verifying output', 'Checking encoded video, frame count and timing.'),
            'output_preview': ('Preparing processed preview', 'Preparing browser-compatible playback.'),
        }[phase]
        attrs = 'aria-label="Video processing progress"'
        determinate = (phase == 'frames' and message.total is not None
                       and message.done is not None and 0 <= message.done <= message.total
                       and message.total > 0)
        if determinate:
            attrs += f' aria-valuemin="0" aria-valuenow="{message.done}" aria-valuemax="{message.total}"'
            detail = f'{message.done} / {message.total} frames'
            fill = f'<span style="--fraction:{message.done / message.total:.6f}"></span>'
        else:
            fill = '<span class="indeterminate"></span>'
        bar = f'<div class="vpp-progress" role="progressbar" {attrs}>{fill}</div>'
        style = ''
        busy = 'true'
    else:
        detail = message
        busy = 'false'
        bar = '<div class="vpp-progress resting" aria-hidden="true"></div>'
        if message.startswith('Complete'):
            title, style, phase = 'Export ready', 'success', 'complete'
        elif message.startswith('Processing failed'):
            title, style, phase = 'Unable to process', 'error', 'error'
        elif message.startswith('Ready to process'):
            title, style, phase = 'Ready to process', '', 'ready'
        else:
            title, style, phase = 'Ready', '', 'idle'
    return (f'<section class="vpp-status {style}" data-phase="{phase}" data-busy="{busy}" '
            f'role="region" aria-label="Processing status">'
            f'<h2>{title}</h2><p>{escape(detail)}</p>{bar}</section>')


def _stats_html(stats=None):
    # Six fixed metric slots keep the result panel compact before and after work.
    values = ('—',)*6 if stats is None else (
        stats['frames_processed'], f"{stats['width']} × {stats['height']}",
        stats['device'].upper(), f"{stats['processing_fps']:.2f} FPS",
        stats['face_detections'], stats['recovered_regions'])
    labels = ('Frames', 'Resolution', 'Device', 'Speed', 'Face observations', 'Recovered masks')
    cards = ''.join(f'<div><dt>{label}</dt><dd>{escape(str(value))}</dd></div>'
                    for label,value in zip(labels,values))
    details = ''
    if stats is not None:
        details = (f"Person detections: {stats['person_detections']} · Face regions: {stats['face_regions']}<br>"
                   f"Average FPS: {stats['fps']:.3g} · Elapsed: {stats['elapsed_seconds']:.2f} s · "
                   f"Audio: {'preserved' if stats['audio_preserved'] else 'removed / absent'}<br>"
                   "Counts are frame-level occurrences, not unique people.")
        if stats.get('inferred_timestamps'):
            details += f"<br>Reconstructed missing timestamps: {stats['inferred_timestamps']}"
    return ('<section class="vpp-results"><h2>Result details</h2>'
            f'<dl class="metric-grid">{cards}</dl>'
            + (f'<details><summary>More details</summary><p>{details}</p></details>' if details else '')
            + '</section>')


def _ui_css():
    # Serve the original licensed font in the local stylesheet, without expanding
    # Gradio's file allowlist or making a CDN request.
    font = base64.b64encode((PROJECT_ROOT/'ui/fonts/InterVariable.woff2').read_bytes()).decode('ascii')
    face = "@font-face{font-family:Inter;src:url(data:font/woff2;base64," + font + ") format('woff2');font-weight:100 900;font-style:normal;font-display:swap;}"
    return face + chr(10) + (PROJECT_ROOT/'ui/styles.css').read_text(encoding='utf-8')


def run_ui(service, upload, intensity, preserve_audio, previous, selected=None):
    """Stream status only while working; publish verified outputs together."""
    disabled = tuple(gr.update(interactive=False) for _ in range(4))
    enabled = tuple(gr.update(interactive=True) for _ in range(4))
    yield (None, None, None, Phase('validate'), None, '', *disabled)
    service.discard(previous)
    try:
        def work(report):
            return service.process(upload, intensity, preserve_audio,
                                   progress=lambda done, total: report(Phase('frames', done, total)),
                                   phase=report, selected=selected)

        stream = _work_updates(work, abandon=lambda result: service.discard(result.run_dir))
        try:
            while True:
                phase = next(stream)
                yield (gr.skip(), gr.skip(), gr.skip(), phase, gr.skip(), gr.skip(),
                       *(gr.skip() for _ in range(4)))
        except StopIteration as finished:
            result = finished.value
        finally:
            stream.close()

        status = 'Complete. Review the processed video before sharing.'
        if result.original is None:
            status += ' Original preview unavailable; verified export is ready.'
        if result.preview is None:
            status += ' Processed preview unavailable; verified export is ready.'
        yield (str(result.original) if result.original else None, str(result.preview) if result.preview else None, str(result.output),
               status, str(result.run_dir), _stats_html(result.stats), *enabled)
    except (ValueError, VideoProcessingError, DetectionError, OSError) as exc:
        LOG.warning('Processing rejected: %s', exc)
        message = str(exc)
        if message.startswith('FFprobe metadata failed:'):
            message = 'Cannot read the uploaded video. It may be damaged or unsupported.'
        elif isinstance(exc, (DetectionError, OSError)):
            message = 'Model or file operation failed. See the local terminal for details.'
        yield (None, None, None, f'Processing failed: {message}', None, '', *enabled)
    except Exception:
        LOG.exception('Unexpected processing failure')
        yield (None, None, None, 'Processing failed. See the local terminal for details.', None, '', *enabled)


def build_app(service):
    with gr.Blocks(title=TITLE, analytics_enabled=False, delete_cache=(600, 86400)) as demo:
        gr.HTML('<header class="vpp-brand"><div><h1>Video Privacy Protection</h1>'
                '<p>Local face anonymization</p></div><button id="theme-toggle" type="button" '
                'aria-pressed="false" aria-label="Switch to dark mode">'
                '<span class="long">Dark mode</span><span class="short">Dark</span></button></header>',
                elem_id='vpp-header', apply_default_css=False, js_on_load=None)
        with gr.Row(elem_id='workspace'):
            with gr.Column(scale=1, min_width=0, elem_id='settings'):
                gr.HTML('<h2>Video settings</h2>', elem_id='settings-title', apply_default_css=False, js_on_load=None)
                upload = gr.File(label='Upload video', show_label=False, height=76,
                                 file_types=None, type='filepath', min_width=0, elem_id='upload')
                source_meta = gr.HTML('<p class="vpp-note">MP4, AVI, MOV, MKV and more</p>',
                                      elem_id='source-meta', apply_default_css=False, js_on_load=None)
                intensity = gr.Slider(MIN_INTENSITY, MAX_INTENSITY, value=1.0, step=.1,
                                      label='Blur strength', elem_id='intensity')
                audio = gr.Checkbox(value=False, label='Keep original audio', elem_id='audio')
                gr.HTML('<p class="vpp-note">Audio is removed by default. Voices can identify people.</p>',
                        elem_id='audio-note', apply_default_css=False, js_on_load=None)
                process = gr.Button('Process video', variant='primary', interactive=False, elem_id='process')
            with gr.Column(scale=2, min_width=0, elem_id='media-workspace'):
                with gr.Row(elem_id='comparison'):
                    with gr.Column(min_width=0, elem_classes=['video-monitor']):
                        gr.HTML('<h2 class="monitor-title">Original · Unprotected</h2>',
                                apply_default_css=False, js_on_load=None)
                        original = gr.Video(label='Original unprotected video', show_label=False,
                                            interactive=False, height=280, buttons=[], min_width=0, elem_id='original')
                    with gr.Column(min_width=0, elem_classes=['video-monitor']):
                        gr.HTML('<h2 class="monitor-title">Processed</h2>', apply_default_css=False, js_on_load=None)
                        processed = gr.Video(label='Processed video', show_label=False,
                                             interactive=False, height=280, buttons=[], min_width=0, elem_id='processed')
                status = gr.HTML(_status_html('Upload a video to begin.'), elem_id='status',
                                 apply_default_css=False, js_on_load=None)
                stats = gr.HTML(_stats_html(), elem_id='stats', apply_default_css=False, js_on_load=None)
                with gr.Row(elem_id='export-row'):
                    download = gr.DownloadButton('Download MP4', variant='primary',
                                                 interactive=False, elem_id='download')
                    gr.HTML('<p class="vpp-note">Review output before sharing. Missed faces and other identity cues can remain.</p>',
                            elem_id='export-note', apply_default_css=False, js_on_load=None)
        state = gr.State(None, time_to_live=86400, delete_callback=service.discard)
        selection = gr.State(None, time_to_live=86400,
                             delete_callback=lambda v: service.discard(v['run']) if v else None)
        # A client snapshot token rejects stale or duplicate queued process requests.
        # It is not an authorization credential; input paths are still validated.
        revision = gr.Textbox(value='', visible=False, elem_id='source-revision')
        outputs = [original, processed, download, status, state, stats, upload, intensity, audio, process]

        def execute(file, strength, keep_audio, previous, selected, token):
            if not selected or not selected.get('valid') or token != selected.get('revision'):
                # An older browser request must not clear a newer result.
                yield tuple(gr.skip() for _ in range(len(outputs) + 2))
                return
            if not file or Path(file).resolve() != Path(selected['path']):
                service.discard(previous)
                yield (gr.skip(), None, gr.update(value=None, interactive=False),
                       _status_html('Processing failed: Select a valid video.'), None, _stats_html(),
                       gr.update(interactive=True), gr.update(interactive=True),
                       gr.update(interactive=True), gr.update(interactive=False), gr.skip(), gr.skip())
                return
            for values in run_ui(service, file, strength, keep_audio, previous, selected):
                values = list(values)
                # The selected source preview has its own lifetime; changing settings
                # or failing an export must not discard it.
                values[0] = gr.skip()
                if not isinstance(values[3], Phase) or values[3].name == 'validate':
                    values[2] = gr.update(value=values[2], interactive=bool(values[2]))
                    values[5] = values[5] or _stats_html()
                is_final = not isinstance(values[3], Phase)
                values[3] = _status_html(values[3])
                if is_final:
                    selected = dict(selected, revision=uuid4().hex)
                    yield (*values, selected, selected['revision'])
                else:
                    yield (*values, gr.skip(), gr.skip())

        def choose(file, previous, selected):
            empty = (None, None, gr.update(value=None, interactive=False))
            hint = '<p class="vpp-note">MP4, AVI, MOV, MKV and more</p>'
            disabled = tuple(gr.update(interactive=False) for _ in range(4))
            enabled = tuple(gr.update(interactive=True) for _ in range(3))
            if file:
                yield (*empty, _status_html(Phase('validate')), None, _stats_html(), None, hint, *disabled, '')
            service.discard(previous)
            if selected:
                service.discard(selected['run'])
            if not file:
                yield (*empty, _status_html('Upload a video to begin.'), None, _stats_html(),
                       None, hint, *enabled, gr.update(interactive=False), '')
                return
            try:
                stream = _work_updates(lambda report: service.prepare_source(file, phase=report),
                                       abandon=lambda result: service.discard(result['run']))
                try:
                    while True:
                        phase = next(stream)
                        yield (*(gr.skip() for _ in range(3)), _status_html(phase),
                               *(gr.skip() for _ in range(9)))
                except StopIteration as finished:
                    selected = finished.value
                finally:
                    stream.close()
                selected = dict(selected, revision=uuid4().hex)
                message = 'Ready to process. Adjust settings or process the video.'
                if not selected['preview']:
                    message += ' Source preview unavailable.'
                info = selected['metadata']
                try:
                    if selected['duration'] is not None:
                        info += f" · {float(selected['duration']):.1f} s"
                except (ValueError, TypeError):
                    pass
                yield (selected['preview'], None, gr.update(value=None, interactive=False),
                       _status_html(message), None, _stats_html(), selected,
                       f'<p class="vpp-note">{escape(info)}</p>', *enabled, gr.update(interactive=True), selected['revision'])
            except Exception:
                LOG.warning('Selected source rejected', exc_info=True)
                yield (*empty, _status_html('Processing failed: Cannot read the selected video. It may be damaged or unsupported.'),
                       None, _stats_html(), None, '<p class="vpp-note">Select a supported video.</p>',
                       *enabled, gr.update(interactive=False), '')

        def clear_results(previous, selected):
            service.discard(previous)
            message = 'Ready to process. Settings changed.' if selected else 'Upload a video to begin.'
            return None, gr.update(value=None, interactive=False), _status_html(message), None, _stats_html()

        process.click(execute, [upload, intensity, audio, state, selection, revision], outputs+[selection, revision],
                      concurrency_limit=1, concurrency_id='video', trigger_mode='once', api_visibility='private', show_progress='hidden')
        for event in (upload.upload, upload.clear):
            event(choose, [upload, state, selection], outputs[:6]+[selection, source_meta, upload, intensity, audio, process, revision],
                  concurrency_id='video', concurrency_limit=1, api_visibility='private', show_progress='hidden')
        for event in (intensity.input, audio.input):
            event(clear_results, [state, selection], outputs[1:6], concurrency_id='video',
                  concurrency_limit=1, api_visibility='private', show_progress='hidden')
    return demo.queue(api_open=False, max_size=4, default_concurrency_limit=1)


def main():
    parser = argparse.ArgumentParser(description=TITLE)
    parser.add_argument('--device', choices=['auto','cpu','cuda'], default='auto')
    parser.add_argument('--port', type=int, default=7860)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    os.environ['GRADIO_ANALYTICS_ENABLED'] = 'False'
    with tempfile.TemporaryDirectory(prefix='csx4208-video-') as temp:
        root = Path(temp)
        uploads = root / 'cache'; uploads.mkdir()
        runs = root / 'runs'; runs.mkdir()
        os.environ['GRADIO_TEMP_DIR'] = str(uploads)
        service = VideoService(uploads, runs, args.device)
        demo = build_app(service)
        try:
            demo.launch(server_name='127.0.0.1', server_port=args.port, share=False,
                        show_error=False, allowed_paths=[str(runs)], blocked_paths=[str(PROJECT_ROOT)],
                        footer_links=[], enable_monitoring=False, strict_cors=True,
                        theme=gr.themes.Base(primary_hue='teal', neutral_hue='slate',
                                             font=['Inter', 'Arial', 'sans-serif'], font_mono=['monospace']),
                        css=_ui_css(), js=(PROJECT_ROOT/'ui/interactions.js').read_text(encoding='utf-8'))
        finally:
            demo.close()


if __name__ == '__main__':
    main()
