"""Frame privacy regions, adaptive blur and validated sequential video export."""
import math
import json
import os
import subprocess
import tempfile
import time
import threading
import warnings
from contextlib import contextmanager
from fractions import Fraction
from numbers import Real
from pathlib import Path

import cv2
import numpy as np

Bounds = tuple[int, int, int, int]
Region = tuple[Bounds, str]

FACE_UPPER_FRACTION = .60
FALLBACK_FRACTION = .30
MIN_INTENSITY = .5
MAX_INTENSITY = 3.0
MAX_KERNEL = 255


def _frame_size(frame):
    if (not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3
            or frame.dtype != np.uint8 or not all(frame.shape[:2])):
        raise ValueError('Expected a nonempty BGR uint8 frame')
    return frame.shape[1], frame.shape[0]


def _clip(bounds, w: int, h: int) -> Bounds | None:
    x1, y1, x2, y2 = map(float, bounds)
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
        return None
    x1, x2 = max(0., min(w, x1)), max(0., min(w, x2))
    y1, y2 = max(0., min(h, y1)), max(0., min(h, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2)


def estimate_regions(frame: np.ndarray, detector) -> list[Region]:
    """Estimate face-expanded or fallback regions in full-frame coordinates.

    Retain all plausible upper-person faces (not only the highest score).
    A valid empty face result triggers fallback; inference errors propagate.
    Coordinates are half-open. Margins may extend beyond the person box but
    never the frame. One fallback per person lacking an accepted face.
    """
    return _estimate_with_counts(frame, detector)[0]


def _estimate_with_counts(frame, detector):
    w, h = _frame_size(frame)
    regions = []
    people = detector.detect_people(frame)
    face_count = 0
    for person in people:
        bounds = _clip(person[:4], w, h)
        if bounds is None:
            continue
        px1, py1, px2, py2 = bounds
        pw, ph = px2 - px1, py2 - py1
        roi = frame[py1:py2, px1:px2]
        accepted = []
        faces = detector.detect_faces(roi)
        face_count += len(faces)
        for face in faces:
            fb = _clip(face[:4], pw, ph)
            if fb is None:
                continue
            fx1, fy1, fx2, fy2 = fb
            if (fy1 + fy2) / 2 > FACE_UPPER_FRACTION * ph:
                continue
            fw, fh = fx2 - fx1, fy2 - fy1
            # Narrow profiles and faces truncated by an internal person-ROI
            # boundary may omit visible scalp. Expand conservatively; this is
            # a geometry heuristic, not a pose classifier.
            side, top = .25 * fw, .40 * fh
            if fw / fh <= .67:
                side = max(side, .85 * fh)
            if fy1 == 0 and py1 > 0:
                top = max(top, .90 * fh)
                side = max(side, .90 * fh)
            if (fx1 == 0 and px1 > 0) or (fx2 == pw and px2 < w):
                side = max(side, .50 * fh)
            expanded = _clip((px1 + fx1 - side, py1 + fy1 - top,
                              px1 + fx2 + side, py1 + fy2 + .55 * fh), w, h)
            if expanded is not None:
                accepted.append((expanded, 'face'))
        if accepted:
            regions.extend(accepted)
        else:
            # A tight top/bottom crop can contain mostly head and neck; the
            # usual 30% estimate is unsafe in this case. Wider, bent-person
            # boxes likewise need a deeper upper-region estimate.
            depth = FALLBACK_FRACTION * ph
            if py1 <= .025 * h and py2 >= .95 * h and ph >= .8 * h and pw >= .25 * w and pw / ph >= .6:
                depth = max(depth, min(ph, 1.5 * pw))
            elif pw / ph >= .8:
                depth = max(depth, .45 * ph)
            regions.append(((px1, py1, px2, min(py2, py1 + max(1, math.ceil(depth)))), 'fallback'))
    return regions, len(people), face_count


def _kernel(w: int, h: int, intensity: float) -> int:
    """Odd kernel near half the shorter side times intensity, bounded by ROI."""
    short = min(w, h)
    if short < 3:
        return 0
    limit = min(short if short % 2 else short - 1, MAX_KERNEL)
    return min(limit, max(3, 2 * int(.5 * short * intensity / 2) + 1))


def blur_regions(frame: np.ndarray, regions: list[Region], intensity: float = 1.0) -> np.ndarray:
    """Return a new frame; only pixels inside the union of regions may change.

    Apply overlapping regions in deterministic small-to-large order using the
    already blurred output, never restoring original pixels. Exact duplicate
    bounds are processed once. Intensity range is [0.5, 3.0], default 1.0.
    """
    w, h = _frame_size(frame)
    if isinstance(intensity, bool) or not isinstance(intensity, Real) or not MIN_INTENSITY <= intensity <= MAX_INTENSITY:
        raise ValueError(f'Blur intensity must be between {MIN_INTENSITY} and {MAX_INTENSITY}')
    boxes = set()
    for bounds, method in regions:
        if method not in ('face', 'fallback'):
            raise ValueError(f'Unknown privacy-region method: {method}')
        clipped = _clip(bounds, w, h)
        if clipped is not None:
            boxes.add(clipped)
    output = frame.copy()
    for x1, y1, x2, y2 in sorted(boxes, key=lambda b: ((b[2]-b[0])*(b[3]-b[1]), b)):
        roi = output[y1:y2, x1:x2]
        k = _kernel(x2-x1, y2-y1, float(intensity))
        if k == 0:
            # A 1x1 ROI has no spatial variation; averaging cannot change it.
            roi[:] = np.rint(roi.mean(axis=(0, 1))).astype(np.uint8)
        else:
            # Isolate the ROI: do not sample unmasked neighboring frame pixels.
            roi[:] = cv2.GaussianBlur(np.ascontiguousarray(roi), (k, k), 0,
                                      borderType=cv2.BORDER_REPLICATE | cv2.BORDER_ISOLATED)
    return output


PROBE_TIMEOUT = 300
ENCODE_TIMEOUT = 3600
MUX_TIMEOUT = 300
VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv'}


class VideoProcessingError(RuntimeError):
    """Video cannot be processed or validated without silent data loss."""


def _stop_process(process):
    if process.poll() is None:
        process.kill()
    process.wait()
    if process.stdout is not None:
        process.stdout.close()
    if process.stdin is not None and not process.stdin.closed:
        try:
            process.stdin.close()
        except OSError:
            pass



@contextmanager
def _process_deadline(process, seconds, label):
    """Kill a stalled child even if Python is blocked on its pipe."""
    expired = threading.Event()
    def expire():
        if process.poll() is None:
            expired.set()
            try:
                process.kill()
            except OSError:
                pass
    timer = threading.Timer(seconds, expire)
    timer.daemon = True
    timer.start()
    try:
        yield
    finally:
        timer.cancel()
        timer.join()
        if expired.is_set():
            raise VideoProcessingError(f'{label} timed out after {seconds} seconds')


@contextmanager
def _frame_records(path, selector, entries):
    """Stream FFprobe records and verify decode errors/exit status."""
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(['ffprobe', '-v', 'error', '-protocol_whitelist', 'file', '-format_whitelist', 'mov,avi,matroska',
            '-select_streams', selector, '-show_frames', '-show_entries', 'frame='+entries,
            '-of', 'compact=p=0:nk=0', str(path)], stdout=subprocess.PIPE, stderr=errors,
            text=True, encoding='utf-8', errors='replace')
        try:
            with _process_deadline(process, PROBE_TIMEOUT, 'FFprobe decode'):
                yield (dict(item.split('=', 1) for item in line.strip().split('|') if '=' in item)
                       for line in process.stdout if line.strip())
                code = process.wait(timeout=60)
                message = _stderr_text(errors)
                if code or message:
                    raise VideoProcessingError(f'FFprobe decode failed: {message or code}')
        finally:
            _stop_process(process)


def _stderr_text(handle):
    handle.seek(0, os.SEEK_END)
    handle.seek(max(0, handle.tell() - 4000))
    return handle.read().decode('utf-8', errors='replace').strip()


def _probe_video(path):
    """Preflight actual decoded frame timestamps without accumulating frames.

    The baseline accepts only ordinary zero-origin, square-pixel CFR
    video with one unrotated stream and even dimensions. Reject rather than
    silently alter unsupported geometry or cadence.
    """
    try:
        result = subprocess.run(['ffprobe', '-v', 'error', '-protocol_whitelist', 'file', '-format_whitelist', 'mov,avi,matroska', '-show_streams', '-show_format', '-of', 'json', str(path)],
                                capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=30)
        if result.returncode or result.stderr.strip():
            raise VideoProcessingError(f'FFprobe metadata failed: {result.stderr.strip()}')
        metadata = json.loads(result.stdout)
        streams = metadata['streams']
        formats = set(metadata['format']['format_name'].split(','))
        if not formats.intersection({'mov', 'mp4', 'avi', 'matroska'}):
            raise VideoProcessingError('Unsupported container; use MP4, AVI, MOV or MKV')
        videos = [s for s in streams if s.get('codec_type') == 'video']
        if len(videos) != 1 or videos[0].get('disposition', {}).get('attached_pic'):
            raise VideoProcessingError('Expected exactly one ordinary video stream')
        stream = videos[0]
        w, h = int(stream['width']), int(stream['height'])
        if w <= 0 or h <= 0 or w % 2 or h % 2:
            raise VideoProcessingError('H.264/yuv420p requires positive even dimensions; convert the input explicitly before processing')
        if stream.get('sample_aspect_ratio') not in (None, 'N/A', '0:1', '1:1'):
            raise VideoProcessingError('Non-square pixel geometry is unsupported; convert explicitly to square pixels')
        if stream.get('field_order') not in (None, 'unknown', 'progressive'):
            raise VideoProcessingError('Interlaced video is unsupported; deinterlace explicitly before processing')
        if float(stream.get('tags', {}).get('rotate', 0)) % 360 or any(
            float(s.get('rotation', 0)) % 360 or s.get('side_data_type') == 'Display Matrix'
            for s in stream.get('side_data_list', [])
        ):
            raise VideoProcessingError('Rotated/display-matrix video is unsupported; explicitly normalize its display orientation before processing')
        fps = Fraction(stream['avg_frame_rate'])
        time_base = Fraction(stream['time_base'])
        if fps <= 0 or time_base <= 0:
            raise VideoProcessingError('Invalid video FPS or timing base')
        ticks = 1 / (fps * time_base)
        if ticks < 1:
            raise VideoProcessingError('Unsupported CFR timing resolution')
        count = 0
        previous = -1
        with _frame_records(path, 'v:0', 'best_effort_timestamp,duration,width,height') as records:
            for fields in records:
                if 'best_effort_timestamp' not in fields:
                    if 'width' in fields or 'height' in fields:
                        raise VideoProcessingError('Missing decoded frame timestamp')
                    continue
                pts = int(fields['best_effort_timestamp'])
                if pts <= previous or (count == 0 and pts != 0) or abs(pts - count * ticks) >= 1:
                    raise VideoProcessingError('Unsupported CFR timing (VFR, nonzero start or missing frame); convert explicitly to CFR before processing')
                if (int(fields['width']), int(fields['height'])) != (w, h):
                    raise VideoProcessingError('Changing video dimensions are not supported')
                duration = fields.get('duration')
                if duration not in (None, 'N/A', '0') and abs(int(duration) - ticks) >= 1:
                    raise VideoProcessingError('Unsupported CFR frame duration')
                previous = pts
                count += 1
        if not count:
            raise VideoProcessingError('Video contains no decodable frames')
        declared = stream.get('nb_frames')
        if declared not in (None, 'N/A', '0') and int(declared) != count:
            raise VideoProcessingError('Declared frame count disagrees with decoded frames; possible truncation')
        duration_ts = stream.get('duration_ts')
        if duration_ts not in (None, 'N/A', 0, '0') and abs(int(duration_ts) - count * ticks) >= 1:
            raise VideoProcessingError('Video duration disagrees with decoded CFR timing')
        return {'width': w, 'height': h, 'fps': fps, 'frames': count,
                'codec': stream.get('codec_name'), 'pixel_format': stream.get('pix_fmt'),
                'audio_streams': sum(s.get('codec_type') == 'audio' for s in streams),
                'audio': [s for s in streams if s.get('codec_type') == 'audio']}
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, ZeroDivisionError) as exc:
        raise VideoProcessingError(f'Unable to probe video: {exc}') from exc



def _audio_bounds(path, info):
    """Verify one continuous mono/stereo audio stream and its decoded extent."""
    if info['audio_streams'] != 1:
        raise VideoProcessingError('Audio preservation requires exactly one audio stream')
    stream = info['audio'][0]
    rate = int(stream['sample_rate'])
    if rate not in (32000, 44100, 48000) or int(stream['channels']) not in (1, 2):
        raise VideoProcessingError('Audio preservation supports mono/stereo at 32, 44.1 or 48 kHz')
    base = Fraction(stream['time_base'])
    start = end = None
    with _frame_records(path, 'a:0', 'best_effort_timestamp,nb_samples') as records:
        for fields in records:
            if 'nb_samples' not in fields:
                continue
            if fields.get('best_effort_timestamp') in (None, 'N/A'):
                raise VideoProcessingError('Missing audio frame timestamp')
            pts = int(fields['best_effort_timestamp']) * base
            samples = int(fields['nb_samples'])
            if samples <= 0 or (end is not None and abs(pts-end) > max(2*base, Fraction(2, rate))):
                raise VideoProcessingError('Discontinuous audio timing; disable audio or normalize source explicitly')
            if start is None:
                start = pts
            end = pts + Fraction(samples, rate)
    if start is None or start < 0:
        raise VideoProcessingError('Missing or negative-origin audio; disable audio or normalize source explicitly')
    return start, end, rate, int(stream['channels'])


def _movie_timescale(fps):
    # MP4 edit-list duration must be expressible at the movie timescale.
    # Keep at least millisecond resolution when possible, without overflow.
    scale = math.lcm(1000, fps.numerator)
    return scale if scale <= 2147483647 else fps.numerator


def _mux_audio(video, source, destination, fps):
    command = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-xerror', '-nostdin', '-n',
               '-copyts', '-protocol_whitelist', 'file', '-format_whitelist', 'mov,avi,matroska', '-i', str(video),
               '-protocol_whitelist', 'file', '-format_whitelist', 'mov,avi,matroska', '-i', str(source), '-map', '0:v:0', '-map', '1:a:0',
               '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-map_metadata', '-1',
               '-map_metadata:s:a', '-1', '-map_chapters', '-1', '-movie_timescale', str(_movie_timescale(fps)), '-movflags', '+faststart', str(destination)]
    result = subprocess.run(command, capture_output=True, timeout=MUX_TIMEOUT)
    if result.returncode or result.stderr.strip():
        raise VideoProcessingError('Audio mux failed: '+result.stderr.decode('utf-8', errors='replace')[-4000:])


def process_video(input_path, output_path, detector, intensity=1.0, preserve_audio=False, progress=None):
    """Process ordinary CFR video; return only after validated publication."""
    try:
        return _process_video(input_path, output_path, detector, intensity, preserve_audio, progress)
    except FileExistsError:
        raise
    except (OSError, subprocess.SubprocessError) as exc:
        raise VideoProcessingError(f'Video input/output failed: {exc}') from exc


def _source_signature(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _process_video(input_path, output_path, detector, intensity, preserve_audio, progress):
    """Process every CFR frame and publish only a verified H.264 MP4.

    Progress receives (processed_frames, preflight_decoded_frames). Returning
    stats means encoding, output decode verification and publication succeeded.
    Counts are per-frame detections/regions, not unique people or identities.
    """
    started = time.perf_counter()
    if isinstance(intensity, bool) or not isinstance(intensity, Real) or not MIN_INTENSITY <= intensity <= MAX_INTENSITY:
        raise ValueError(f'Blur intensity must be between {MIN_INTENSITY} and {MAX_INTENSITY}')
    source = Path(input_path).resolve(strict=True)
    destination = Path(output_path).absolute()
    if os.path.lexists(destination):
        raise FileExistsError(f'Output already exists: {destination}')
    if not source.is_file() or not destination.parent.is_dir() or destination.suffix.lower() != '.mp4':
        raise VideoProcessingError('Expected an input file and a new MP4 path in an existing output directory')
    if source.suffix.lower() not in VIDEO_EXTENSIONS:
        raise VideoProcessingError('Unsupported input extension; use MP4, AVI, MOV or MKV')
    source_signature = _source_signature(source)
    info = _probe_video(source)
    audio_bounds = None
    if preserve_audio and info['audio_streams']:
        audio_bounds = _audio_bounds(source, info)
        warnings.warn('Preserving original audio; voices can identify people.', RuntimeWarning, stacklevel=2)
    w, h, total = info['width'], info['height'], info['frames']
    fps = info['fps']
    stats = {'frames_processed': 0, 'person_detections': 0, 'face_detections': 0,
             'face_regions': 0, 'fallback_regions': 0, 'width': w, 'height': h,
             'fps': float(fps), 'fps_fraction': str(fps), 'audio_preserved': False}
    with tempfile.TemporaryDirectory(prefix='.privacy-', dir=destination.parent) as directory:
        temporary = Path(directory) / 'video.mp4'
        cap = cv2.VideoCapture(str(source), cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 30000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 30000])
        try:
            if not cap.isOpened():
                raise VideoProcessingError('OpenCV could not open the probed video')
            with tempfile.TemporaryFile() as errors:
                command = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-xerror', '-nostdin', '-n',
                           '-f', 'rawvideo', '-pixel_format', 'bgr24', '-video_size', f'{w}x{h}',
                           '-framerate', str(fps), '-i', 'pipe:0', '-an', '-c:v', 'libx264',
                           '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p', '-fps_mode', 'passthrough',
                           '-movie_timescale', str(_movie_timescale(fps)), '-movflags', '+faststart', str(temporary)]
                encoder = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors)
                try:
                    with _process_deadline(encoder, ENCODE_TIMEOUT, 'FFmpeg encoding'):
                        while True:
                            ok, frame = cap.read()
                            if not ok:
                                break
                            if _frame_size(frame) != (w, h) or stats['frames_processed'] >= total:
                                raise VideoProcessingError('Decoded geometry or frame count differs from preflight')
                            regions, people, faces = _estimate_with_counts(frame, detector)
                            processed = blur_regions(frame, regions, intensity)
                            encoder.stdin.write(processed.tobytes())
                            stats['frames_processed'] += 1
                            stats['person_detections'] += people
                            stats['face_detections'] += faces
                            stats['face_regions'] += sum(method == 'face' for _, method in regions)
                            stats['fallback_regions'] += sum(method == 'fallback' for _, method in regions)
                            if progress is not None:
                                progress(stats['frames_processed'], total)
                        if stats['frames_processed'] != total:
                            raise VideoProcessingError(f'Incomplete decode: {stats["frames_processed"]}/{total} frames')
                        encoder.stdin.close()
                        code = encoder.wait(timeout=120)
                        message = _stderr_text(errors)
                        if code or message:
                            raise VideoProcessingError(f'FFmpeg encoding failed: {message or code}')
                except (BrokenPipeError, OSError, subprocess.SubprocessError) as exc:
                    raise VideoProcessingError(f'FFmpeg pipeline failed: {exc}; {_stderr_text(errors)}') from exc
                finally:
                    _stop_process(encoder)
        finally:
            cap.release()
        if _source_signature(source) != source_signature:
            raise VideoProcessingError('Input video changed during processing; retry with an unchanged file')
        if audio_bounds is not None:
            muxed = Path(directory) / 'with_audio.mp4'
            _mux_audio(temporary, source, muxed, fps)
            temporary = muxed
        output = _probe_video(temporary)
        if any(output[key] != info[key] for key in ('width', 'height', 'fps', 'frames')) or (
                output['codec'] != 'h264' or output['pixel_format'] != 'yuv420p' or output['audio_streams'] != int(audio_bounds is not None)):
            raise VideoProcessingError('Encoded video failed geometry, timing, frame count, codec or audio validation')
        if audio_bounds is not None:
            actual = _audio_bounds(temporary, output)
            tolerance = Fraction(2048, audio_bounds[2]) + Fraction(1, 1000)
            if output['audio'][0].get('codec_name') != 'aac' or actual[2:] != audio_bounds[2:] or any(abs(a-b)>tolerance for a,b in zip(actual[:2],audio_bounds[:2])):
                raise VideoProcessingError('Encoded audio failed decoded A/V timing or format validation')
            stats['audio_preserved'] = True
        if _source_signature(source) != source_signature:
            raise VideoProcessingError('Input video changed during validation; retry with an unchanged file')
        # Same-volume, no-overwrite publication; an intervening collision fails.
        if os.name == 'nt':
            os.rename(temporary, destination)
        else:
            os.link(temporary, destination)
    stats['elapsed_seconds'] = time.perf_counter() - started
    stats['processing_fps'] = stats['frames_processed'] / stats['elapsed_seconds']
    return stats
