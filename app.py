"""Local Gradio UI for the CSX4208 video privacy assignment."""
import argparse
import logging
import os
import shutil
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

import gradio as gr
from gradio.processing_utils import video_is_playable

from detector import Detector, DetectionError
from processor import (MIN_INTENSITY, MAX_INTENSITY, VIDEO_EXTENSIONS, MEDIA_FORMATS,
                       VideoProcessingError, process_video, _media_streams)

TITLE = 'Automatic Video Privacy Protection'
PROJECT_ROOT = Path(__file__).resolve().parent
LOG = logging.getLogger(__name__)


@dataclass
class Result:
    run_dir: Path
    original: Path | None
    output: Path
    stats: dict
    preview: Path | None = None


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
               '-crf', '23', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-pix_fmt', 'yuv420p', '-fps_mode', 'passthrough', '-movflags', '+faststart', str(preview)]
    result = subprocess.run(command, capture_output=True, timeout=300)
    if result.returncode or not preview.is_file() or not preview.stat().st_size:
        raise VideoProcessingError('Original preview conversion failed')
    return preview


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
            shutil.rmtree(path, ignore_errors=True)

    def process(self, upload, intensity, preserve_audio, progress=None):
        if not upload:
            raise ValueError('Upload a video before processing.')
        source = Path(upload).resolve()
        if not source.is_relative_to(self.uploads):
            raise ValueError('Select a local video using the upload control.')
        if not source.is_file() or not source.stat().st_size:
            raise ValueError('The uploaded video is missing or empty.')
        if source.suffix.lower() not in VIDEO_EXTENSIONS:
            if not any(s['codec_type']=='video' and not s.get('disposition',{}).get('attached_pic') for s in _media_streams(source)):
                raise ValueError('Select a local video file containing a video stream.')
        if isinstance(intensity, bool) or not isinstance(intensity, (int, float)) or not MIN_INTENSITY <= intensity <= MAX_INTENSITY:
            raise ValueError('Blur intensity must be between 0.5 and 3.0.')
        with self.lock:
            run = Path(tempfile.mkdtemp(prefix='run-', dir=self.runs))
            try:
                if self.detector is None:
                    self.detector = self.factory(self.device)
                output = run / 'processed.mp4'
                stats = process_video(source, output, self.detector, intensity=intensity,
                                      preserve_audio=preserve_audio, progress=progress)
                if not output.is_file() or not output.stat().st_size:
                    raise VideoProcessingError('No validated processed output was produced.')
                stats['device'] = self.detector.device
                try:
                    original = _original_preview(source, run)
                except (VideoProcessingError, OSError, subprocess.SubprocessError) as exc:
                    LOG.warning('Original preview unavailable: %s', exc)
                    original = None
                preview = output
                if stats.get('pixel_format') == 'yuv444p':
                    preview = run / 'processed-preview.mp4'
                    command = ['ffmpeg','-v','error','-xerror','-nostdin','-n','-protocol_whitelist','file','-i',str(output),'-map','0:v:0','-map','0:a?','-vf','pad=ceil(iw/2)*2:ceil(ih/2)*2','-c:v','libx264','-pix_fmt','yuv420p','-fps_mode','passthrough','-c:a','copy','-movflags','+faststart',str(preview)]
                    try:
                        subprocess.run(command,check=True,capture_output=True,timeout=300)
                    except (OSError,subprocess.SubprocessError):
                        LOG.warning('Processed preview conversion failed; validated download remains available.')
                        preview = None
                return Result(run, original, output, stats, preview)
            except BaseException:
                self.discard(run)
                raise


def _stats_text(stats):
    return (f"Frames processed: {stats['frames_processed']}\n"
            f"Resolution: {stats['width']} x {stats['height']} | Average FPS: {stats['fps']:.3g}\n"
            f"Person detections: {stats['person_detections']} | Face detections: {stats['face_detections']}\n"
            f"Face regions: {stats['face_regions']} | Fallback regions: {stats['fallback_regions']}\n"
            f"Device: {stats['device'].upper()} | Audio: {'preserved' if stats['audio_preserved'] else 'removed / absent'}\n"
            f"Elapsed: {stats['elapsed_seconds']:.2f} s | Processing: {stats['processing_fps']:.2f} FPS\n"
            "Counts are frame-level occurrences, not unique people."
            + (f"\nReconstructed missing timestamps: {stats['inferred_timestamps']}" if stats.get('inferred_timestamps') else ""))


def run_ui(service, upload, intensity, preserve_audio, previous, progress):
    """Clear stale media before work; publish all successful outputs together."""
    disabled = tuple(gr.update(interactive=False) for _ in range(4))
    enabled = tuple(gr.update(interactive=True) for _ in range(4))
    yield (None, None, None, 'Preparing video and models...', None, '', *disabled)
    service.discard(previous)
    try:
        progress(0, desc='Validating input and loading models')
        def report(done, total):
            progress((done, total), desc=f'Processing frame {done}/{total}' if done < total else 'Verifying output and preparing preview')
        result = service.process(upload, intensity, preserve_audio, progress=report)
        status = 'Complete. Review the processed video before sharing.'
        if result.original is None:
            status += ' Original preview unavailable; verified export is ready.'
        if result.preview is None:
            status += ' Processed preview unavailable; verified export is ready.'
        yield (str(result.original) if result.original else None, str(result.preview) if result.preview else None, str(result.output),
               status, str(result.run_dir), _stats_text(result.stats), *enabled)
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
        gr.Markdown('# Automatic Video Privacy Protection\nCSX4208 Deep Learning | Face and head-to-neck blurring')
        gr.Markdown('Upload a supported video, adjust blur, then process and review the complete result. All processing runs on this computer. **Review before sharing:** missed detections and other identity cues can remain.')
        with gr.Row():
            with gr.Column(scale=1, min_width=300):
                upload = gr.File(label='Upload video (MP4, AVI, MOV, MKV, WebM and more)', file_types=None, type='filepath', elem_id='upload')
                intensity = gr.Slider(MIN_INTENSITY, MAX_INTENSITY, value=1.0, step=.1, label='Blur intensity', elem_id='intensity')
                audio = gr.Checkbox(value=False, label='Preserve original audio (voices may identify people)', elem_id='audio')
                process = gr.Button('Process video', variant='primary', elem_id='process')
                status = gr.Textbox(value='Upload a video to begin.', label='Status', interactive=False, lines=2, elem_id='status')
                gr.Markdown('Preprocessing handles supported codecs, variable frame rates, rotation and odd dimensions automatically. The original file is unchanged. Browser previews may use compatible padding or conversion; the download preserves coded dimensions and frame timing.')
            with gr.Column(scale=2, min_width=340):
                with gr.Row():
                    original = gr.Video(label='Original preview (unprotected)', interactive=False, height=280, buttons=[], elem_id='original')
                    processed = gr.Video(label='Processed preview', interactive=False, height=280, buttons=[], elem_id='processed')
                download = gr.File(label='Download processed MP4', interactive=False, elem_id='download')
                stats = gr.Textbox(label='Processing statistics', interactive=False, lines=7, max_lines=16, elem_id='stats')
        state = gr.State(None, time_to_live=86400, delete_callback=service.discard)
        outputs = [original, processed, download, status, state, stats, upload, intensity, audio, process]
        def execute(file, strength, keep_audio, previous, progress=gr.Progress()):
            yield from run_ui(service, file, strength, keep_audio, previous, progress)
        def clear_results(previous):
            service.discard(previous)
            return None, None, None, 'Ready to process. Select a supported video.', None, ''
        process.click(execute, [upload, intensity, audio, state], outputs,
                      concurrency_limit=1, concurrency_id='video', trigger_mode='once', api_visibility='private')
        for event in (upload.upload, upload.clear, intensity.input, audio.input):
            event(clear_results, state, outputs[:6], concurrency_id='video', concurrency_limit=1, api_visibility='private', show_progress='hidden')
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
                        theme=gr.themes.Soft(primary_hue='teal', neutral_hue='slate'),
                        css='@media (max-width: 600px) { #stats textarea { min-height: 260px !important; } }')
        finally:
            demo.close()


if __name__ == '__main__':
    main()
