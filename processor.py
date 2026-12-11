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
from collections import deque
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

    Retain all plausible upper-person faces, including large cropped faces.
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
            fw, fh = fx2 - fx1, fy2 - fy1
            # A close-up can fill the lower part of a cropped person box.
            # Reject small torso detections, not large faces starting near the top.
            close_face = fy1 <= .35 * ph and fh >= .40 * ph
            if (fy1 + fy2) / 2 > FACE_UPPER_FRACTION * ph and not close_face:
                continue
            # Preserve conservative margins on small, uncertain boxes; taper
            # smoothly for larger faces instead of changing abruptly at a size cutoff.
            uncertainty = max(0., min(1., (240 - fh) / 60))
            side = (.18 + .07 * uncertainty) * fw
            top, bottom = .40 * fh, (.45 + .10 * uncertainty) * fh
            if py2 >= .98 * h and fh >= .50 * ph:
                bottom = max(bottom, .55 * fh)
            if fw / fh <= .67:
                side = max(side, (.50 + .35 * uncertainty) * fh)
            if fy1 == 0 and py1 > 0:
                top = max(top, (.65 + .25 * uncertainty) * fh)
                side = max(side, (.35 + .55 * uncertainty) * fh)
            if (fx1 == 0 and px1 > 0) or (fx2 == pw and px2 < w):
                side = max(side, (.35 + .15 * uncertainty) * fh)
            # A raised chin can make the face box short relative to the neck
            # when the upper-body crop continues to the bottom of the image.
            if py2 >= .98 * h and pw >= .8 * ph and fy2 <= .55 * ph and fh >= .30 * ph:
                bottom = max(bottom, min(1.20 * fh, .40 * pw))
                side = max(side, .33 * fw)
            expanded = _clip((px1 + fx1 - side, py1 + fy1 - top,
                              px1 + fx2 + side, py1 + fy2 + bottom), w, h)
            if expanded is not None:
                accepted.append((expanded, 'face'))
        if accepted:
            regions.extend(accepted)
        else:
            # A tight top/bottom crop can contain mostly head and neck; the
            # usual 30% estimate is unsafe in this case. Wider, bent-person
            # boxes likewise need a deeper upper-region estimate.
            depth = FALLBACK_FRACTION * ph
            upper = py1
            if py1 <= .025 * h and py2 >= .95 * h and ph >= .8 * h and pw >= .25 * w and pw / ph >= .6:
                depth = max(depth, min(ph, 1.5 * pw))
            elif py2 >= .995 * h and pw / ph >= .75 and px1 > 0 and px2 < w:
                # Bottom-cropped upper bodies: depth must scale with shoulder
                # width, not only the visible (possibly truncated) body height.
                depth = max(depth, min(ph, 1.05 * pw))
                upper = max(0, py1 - math.ceil(.10 * pw))
                if pw / ph >= 1.0:
                    inset = math.floor(.10 * pw)
                    px1, px2 = px1 + inset, px2 - inset
            elif (px1 <= .005 * w or px2 >= .995 * w) and py2 >= .95 * h:
                # Side-cropped upper bodies can lack the usual full-body
                # proportions. Bound depth by both visible width and height.
                if pw / ph < .35 and ph >= .50 * h and py1 >= .20 * h:
                    # A narrow visible sliver is not a reliable measure of
                    # head width. Use the visible body height instead.
                    depth = max(depth, .52 * ph)
                elif pw / ph < .60:
                    depth = max(depth, min(.50 * ph, .90 * pw))
                    if ph >= .85 * h and pw >= .20 * w and py1 < .20 * h:
                        depth = max(depth, .68 * ph)
                elif (.60 <= pw / ph < 1.0 and pw >= .25 * w and ph >= .75 * h
                      or pw / ph >= 1.0 and pw >= .40 * w and ph <= .75 * h):
                    # Upright side crops and tightly framed upper bodies need
                    # more depth; wide bent figures retain the smaller mask.
                    depth = max(depth, min(.85 * ph, max(.75 * ph, .95 * pw)))
                    if pw / ph >= 1.0 and py1 >= .30 * h:
                        depth = max(depth, .95 * ph)
                elif pw / ph >= .8:
                    depth = max(depth, .45 * ph)
            elif pw / ph >= .8:
                depth = max(depth, .45 * ph)
            regions.append(((px1, upper, px2, min(py2, py1 + max(1, math.ceil(depth)))), 'fallback'))
    return regions, len(people), face_count


def _privacy_frames(frames, detector):
    """Yield sequential frames with a bounded, non-tracking edge-mask filter.

    Direct detections are never changed. For a wholly missed frame, reuse
    a narrow side-edge mask from at most three frames / 150 ms away, only
    when the scene and the corresponding patch are visually similar.
    Recovered masks cannot themselves serve as evidence for later frames.
    """
    radius = 3
    history, pending = deque(maxlen=radius), deque()

    def difference(a, b, size):
        a = cv2.resize(a, size, interpolation=cv2.INTER_AREA)
        b = cv2.resize(b, size, interpolation=cv2.INTER_AREA)
        return sum(cv2.mean(cv2.absdiff(a, b))[:3]) / 3

    def emit():
        item = pending.popleft()
        stamp, frame, regions, people, faces = item
        recovered = []
        if not regions:
            w, h = _frame_size(frame)
            neighbors = sorted([*reversed(history), *pending],
                               key=lambda other: abs(other[0] - stamp))
            for other_stamp, other_frame, other_regions, _, _ in neighbors:
                if abs(other_stamp - stamp) > Fraction(3, 20):
                    break
                if not other_regions or other_frame.shape != frame.shape:
                    continue
                edge = [b for b, _ in other_regions
                        if (b[0] <= .01*w or b[2] >= .99*w)
                        and b[2]-b[0] <= .25*w and b[3]-b[1] >= .10*h]
                if not edge or difference(frame, other_frame, (96, 54)) > 12:
                    continue
                for x, y, X, Y in edge:
                    patch = frame[y:Y, x:X]
                    if patch[::4, ::4].std(axis=(0, 1)).max() < 3:
                        continue
                    if difference(patch, other_frame[y:Y, x:X], (32, 32)) <= 20:
                        recovered.append(((x,y,X,Y), 'fallback'))
                if recovered:
                    break
        history.append(item)
        return stamp, frame, regions or recovered, people, faces

    for stamp, frame in frames:
        regions, people, faces = _estimate_with_counts(frame, detector)
        pending.append((stamp, frame, regions, people, faces))
        if len(pending) > radius:
            yield emit()
    while pending:
        yield emit()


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
        rw, rh = x2-x1, y2-y1
        # Scale each dimension independently, so a narrow crop still
        # obscures coarse detail along its long axis. Bound both work axes.
        sw, sh = min(rw, 240), min(rh, 240)
        kx, ky = _kernel(sw, sw, 1.8 * float(intensity)), _kernel(sh, sh, 1.8 * float(intensity))
        if not kx or not ky:
            roi[:] = np.rint(roi.mean(axis=(0, 1))).astype(np.uint8)
        else:
            resize = (sw, sh) != (rw, rh)
            work = cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_AREA) if resize else np.ascontiguousarray(roi)
            blurred = cv2.GaussianBlur(work, (kx, ky), .14 * sw * float(intensity),
                                       sigmaY=.14 * sh * float(intensity),
                                       borderType=cv2.BORDER_REPLICATE | cv2.BORDER_ISOLATED)
            roi[:] = cv2.resize(blurred, (rw, rh), interpolation=cv2.INTER_LINEAR) if resize else blurred
    return output


PROBE_TIMEOUT = 300
ENCODE_TIMEOUT = 3600
MUX_TIMEOUT = 300
CFR_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv'}
VIDEO_EXTENSIONS = CFR_EXTENSIONS | {'.webm', '.wmv', '.asf', '.mpg', '.mpeg', '.ts', '.mts', '.m2ts', '.flv', '.f4v', '.3gp', '.3g2', '.m4v', '.ogv', '.ogg', '.mxf', '.vob', '.rm', '.rmvb', '.dv', '.nut', '.ivf', '.gif', '.apng', '.h264', '.hevc', '.av1'}
# Local, single-file demuxers only. Never allow playlist/script/device demuxers.
MEDIA_FORMATS = 'mov,avi,matroska,asf,asf_o,mpeg,mpegts,mpegvideo,flv,live_flv,ogg,mxf,rm,dv,nut,ivf,gif,apng,h264,hevc,av1,vc1,roq,wtv,gxf'


class VideoProcessingError(RuntimeError):
    """Video cannot be processed or validated without silent data loss."""


class _CompatibilityRequired(VideoProcessingError):
    """Valid media needs the timestamp-aware compatibility path."""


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
        process = subprocess.Popen(['ffprobe', '-v', 'error', '-protocol_whitelist', 'file', '-format_whitelist', MEDIA_FORMATS,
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
        result = subprocess.run(['ffprobe', '-v', 'error', '-protocol_whitelist', 'file', '-format_whitelist', MEDIA_FORMATS, '-show_streams', '-show_format', '-of', 'json', str(path)],
                                capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=30)
        if result.returncode or result.stderr.strip():
            raise VideoProcessingError(f'FFprobe metadata failed: {result.stderr.strip()}')
        metadata = json.loads(result.stdout)
        streams = metadata['streams']
        formats = set(metadata['format']['format_name'].split(','))
        if not formats.intersection({'mov', 'mp4', 'avi', 'matroska'}):
            raise _CompatibilityRequired('Additional video container')
        videos = [s for s in streams if s.get('codec_type') == 'video']
        if len(videos) != 1 or videos[0].get('disposition', {}).get('attached_pic'):
            raise _CompatibilityRequired('Select an ordinary video stream')
        stream = videos[0]
        w, h = int(stream['width']), int(stream['height'])
        if w <= 0 or h <= 0 or w % 2 or h % 2:
            raise _CompatibilityRequired('Odd or nonstandard video geometry')
        if stream.get('sample_aspect_ratio') not in (None, 'N/A', '0:1', '1:1'):
            raise _CompatibilityRequired('Non-square pixel geometry')
        if stream.get('field_order') not in (None, 'unknown', 'progressive'):
            raise _CompatibilityRequired('Interlaced video')
        if float(stream.get('tags', {}).get('rotate', 0)) % 360 or any(
            float(s.get('rotation', 0)) % 360 or s.get('side_data_type') == 'Display Matrix'
            for s in stream.get('side_data_list', [])
        ):
            raise _CompatibilityRequired('Display transformation metadata')
        fps = Fraction(stream['avg_frame_rate'].replace('0/0','0/1'))
        time_base = Fraction(stream['time_base'])
        if fps <= 0 or time_base <= 0:
            raise _CompatibilityRequired('Missing nominal video rate or timing base')
        ticks = 1 / (fps * time_base)
        if ticks < 1:
            raise _CompatibilityRequired('Nonstandard timing resolution')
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
                    raise _CompatibilityRequired('Nonconstant or nonzero-origin frame timing')
                if (int(fields['width']), int(fields['height'])) != (w, h):
                    raise VideoProcessingError('Changing video dimensions are not supported')
                duration = fields.get('duration')
                if duration not in (None, 'N/A', '0') and abs(int(duration) - ticks) >= 1:
                    raise _CompatibilityRequired('Nonconstant frame duration')
                previous = pts
                count += 1
        if not count:
            raise VideoProcessingError('Video contains no decodable frames')
        declared = stream.get('nb_frames')
        if declared not in (None, 'N/A', '0') and int(declared) != count:
            raise VideoProcessingError('Declared frame count disagrees with decoded frames; possible truncation')
        duration_ts = stream.get('duration_ts')
        if duration_ts not in (None, 'N/A', 0, '0') and abs(int(duration_ts) - count * ticks) >= 1:
            raise _CompatibilityRequired('Container duration differs from decoded CFR timing')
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
               '-copyts', '-protocol_whitelist', 'file', '-format_whitelist', MEDIA_FORMATS, '-i', str(video),
               '-protocol_whitelist', 'file', '-format_whitelist', MEDIA_FORMATS, '-i', str(source), '-map', '0:v:0', '-map', '1:a:0',
               '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-map_metadata', '-1',
               '-map_metadata:s:a', '-1', '-map_chapters', '-1', '-movie_timescale', str(_movie_timescale(fps)), '-movflags', '+faststart', str(destination)]
    result = subprocess.run(command, capture_output=True, timeout=MUX_TIMEOUT)
    if result.returncode or result.stderr.strip():
        raise VideoProcessingError('Audio mux failed: '+result.stderr.decode('utf-8', errors='replace')[-4000:])


def process_video(input_path, output_path, detector, intensity=1.0, preserve_audio=False, progress=None):
    """Process decodable local video; return only after validated publication."""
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
    source_signature = _source_signature(source)
    try:
        if source.suffix.lower() not in CFR_EXTENSIONS:
            raise _CompatibilityRequired('Additional video container')
        info = _probe_video(source)
    except _CompatibilityRequired:
        return _process_compatible(source, destination, detector, intensity, preserve_audio, progress, source_signature, started)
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
                cap.release()
                return _process_compatible(source, destination, detector, intensity, preserve_audio, progress, source_signature, started)
            with tempfile.TemporaryFile() as errors:
                command = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-xerror', '-nostdin', '-n',
                           '-f', 'rawvideo', '-pixel_format', 'bgr24', '-video_size', f'{w}x{h}',
                           '-framerate', str(fps), '-i', 'pipe:0', '-an', '-c:v', 'libx264',
                           '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p', '-fps_mode', 'passthrough',
                           '-movie_timescale', str(_movie_timescale(fps)), '-movflags', '+faststart', str(temporary)]
                encoder = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors)
                try:
                    with _process_deadline(encoder, ENCODE_TIMEOUT, 'FFmpeg encoding'):
                        def decoded_frames():
                            i = 0
                            while True:
                                ok, frame = cap.read()
                                if not ok:
                                    break
                                if _frame_size(frame) != (w, h) or i >= total:
                                    raise VideoProcessingError('Decoded geometry or frame count differs from preflight')
                                yield Fraction(i, 1) / fps, frame
                                i += 1
                        for _, frame, regions, people, faces in _privacy_frames(decoded_frames(), detector):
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


def _media_streams(path):
    """Inspect only a local, allowlisted media container."""
    result = subprocess.run(['ffprobe', '-v', 'error', '-protocol_whitelist', 'file',
        '-format_whitelist', MEDIA_FORMATS, '-show_streams', '-of', 'json', str(path)],
        capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=30)
    if result.returncode or result.stderr.strip():
        raise VideoProcessingError('FFprobe metadata failed: '+result.stderr.strip())
    return json.loads(result.stdout)['streams']


def _probe_media(path):
    """Inspect decoded presentation timestamps and geometry."""
    streams = _media_streams(path)
    videos = [s for s in streams if s['codec_type']=='video' and not s.get('disposition', {}).get('attached_pic')]
    if not videos:
        raise VideoProcessingError('The uploaded file contains no ordinary video stream')
    stream = next((s for s in videos if s.get('disposition', {}).get('default')), videos[0])
    w, h = int(stream['width']), int(stream['height'])
    if w < 1 or h < 1:
        raise VideoProcessingError('Invalid video geometry')
    base = Fraction(stream['time_base'])
    if base <= 0:
        raise VideoProcessingError('Invalid video time base')
    rate = Fraction(stream.get('avg_frame_rate','0/1').replace('0/0','0/1'))
    if rate <= 0:
        rate = Fraction(stream.get('r_frame_rate','0/1').replace('0/0','0/1'))
    pts, durations = [], []
    inferred = 0
    with _frame_records(path, str(stream['index']), 'best_effort_timestamp,duration,width,height') as records:
        for fields in records:
            if 'width' not in fields or 'height' not in fields:
                continue
            if (int(fields['width']),int(fields['height'])) != (w,h):
                raise VideoProcessingError('Changing coded dimensions cannot be preserved in a single MP4 export')
            raw = fields.get('best_effort_timestamp')
            duration = fields.get('duration')
            durations.append(int(duration)*base if duration not in (None,'N/A','0') else None)
            if raw not in (None,'N/A'):
                pts.append(int(raw)*base)
            elif pts and durations[-2]:
                inferred += 1
                pts.append(pts[-1]+durations[-2])
            elif rate > 0:
                inferred += 1
                pts.append(pts[-1]+1/rate if pts else Fraction(0))
            else:
                raise VideoProcessingError('Video has missing timestamps and no usable nominal rate')
            if len(pts)>1 and pts[-1]<=pts[-2]:
                raise VideoProcessingError('Duplicate or nonmonotonic decoded video timestamps')
    if not pts:
        raise VideoProcessingError('Video contains no decodable frames')
    declared=stream.get('nb_frames')
    if declared not in (None,'N/A','0') and int(declared)!=len(pts):
        raise VideoProcessingError('Declared frame count disagrees with decoded frames; possible truncation')
    tail=durations[-1] or (pts[-1]-pts[-2] if len(pts)>1 else (1/rate if rate>0 else base))
    if tail<=0:
        raise VideoProcessingError('Invalid final frame duration')
    start=pts[0]; times=[v-start for v in pts]; end=times[-1]+tail
    sar=stream.get('sample_aspect_ratio','1:1')
    sar=Fraction(sar.replace(':','/')) if sar not in ('N/A','0:1',None) else Fraction(1)
    side=next((x for x in stream.get('side_data_list',[]) if x.get('side_data_type')=='Display Matrix'),{})
    rotation=float(side.get('rotation',stream.get('tags',{}).get('rotate',0)))
    matrix=None
    if side.get('displaymatrix'):
        matrix=[int(v) for line in side['displaymatrix'].splitlines() if ':' in line for v in line.split(':',1)[1].split()]
        if len(matrix)!=9:raise VideoProcessingError('Invalid display matrix')
    return dict(width=w,height=h,frames=len(times),fps=Fraction(len(times),1)/end,
                times=times,duration=end,start=start,base=base,index=int(stream['index']),
                codec=stream.get('codec_name'),pixel_format=stream.get('pix_fmt'),sar=sar,
                rotation=rotation,matrix=matrix,inferred_timestamps=inferred,interlaced=stream.get('field_order') not in (None,'unknown','progressive'),
                audio_streams=sum(s['codec_type']=='audio' for s in streams),audio=[s for s in streams if s['codec_type']=='audio'])


def _timing_scale(info):
    scale=info['duration'].denominator
    for t in info['times']:
        scale=math.lcm(scale,t.denominator)
        if scale>2147483647:
            break
    if scale>2147483647:
        raise VideoProcessingError('Video timestamps exceed the MP4 time-base range')
    return scale


def _validate_media(source, output):
    if any(source[k]!=output[k] for k in ('width','height','frames','sar','times','duration')):
        raise VideoProcessingError('Encoded video does not preserve decoded geometry, timestamps or duration')
    if source['matrix'] is not None and source['matrix']!=output['matrix']:
        raise VideoProcessingError('Encoded video does not preserve the display matrix')
    if source['rotation']%360!=output['rotation']%360:
        raise VideoProcessingError('Encoded video does not preserve display rotation')


def _process_compatible(source,destination,detector,intensity,preserve_audio,progress,signature,started):
    """Timestamp-aware encoding of each source frame, without CFR conversion."""
    import av
    info=_probe_media(source);w,h,total=info['width'],info['height'],info['frames']
    scale=_timing_scale(info);base=Fraction(1,scale)
    pix_fmt='yuv444p' if w%2 or h%2 else 'yuv420p'
    stats=dict(frames_processed=0,person_detections=0,face_detections=0,face_regions=0,fallback_regions=0,
               width=w,height=h,fps=float(info['fps']),fps_fraction=str(info['fps']),audio_preserved=False,
               timing='source timestamps',pixel_format=pix_fmt,video_index=info['index'],
               inferred_timestamps=info['inferred_timestamps'])
    audio_bounds=None
    if preserve_audio and info['audio_streams']:
        audio_bounds=_audio_bounds(source,info)
        if info['start']!=0:
            raise VideoProcessingError('Optional audio preservation requires zero-origin video; disable audio to process this source')
        warnings.warn('Preserving original audio; voices can identify people.',RuntimeWarning,stacklevel=2)
    # Decode with the system FFmpeg, preserving coded geometry; rotate model input
    # into display orientation and undo the rotation before encoding.
    turn=round(info['rotation']/90)%4
    filters=['yadif=mode=send_frame:parity=auto:deint=interlaced'] if info['interlaced'] else []
    with tempfile.TemporaryDirectory(prefix='.privacy-',dir=destination.parent) as directory:
        temporary=Path(directory)/'video.mp4'
        command=['ffmpeg','-hide_banner','-loglevel','error','-xerror','-nostdin','-protocol_whitelist','file','-format_whitelist',MEDIA_FORMATS,
                 '-noautorotate','-i',str(source),'-map',f"0:{info['index']}",'-an','-sn','-dn']
        # The raw pixel pipe has no timestamp payload. Give it a synthetic,
        # monotonic clock; the independently probed timeline is reapplied below.
        filters += ['settb=1/25','setpts=N']
        command+=['-vf',','.join(filters),'-enc_time_base','1/25','-fps_mode','passthrough','-pix_fmt','bgr24','-f','rawvideo','pipe:1']
        with tempfile.TemporaryFile() as errors:
            decoder=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=errors)
            try:
                with _process_deadline(decoder,ENCODE_TIMEOUT,'FFmpeg decoding'), av.open(str(temporary),'w',format='mp4',options={'movflags':'+faststart','movie_timescale':str(scale),'video_track_timescale':str(scale)}) as container:
                    rate=info['fps'].limit_denominator(100000)
                    stream=container.add_stream('libx264',rate=rate)
                    stream.width=w;stream.height=h;stream.pix_fmt=pix_fmt
                    stream.time_base=base;stream.codec_context.time_base=base
                    stream.codec_context.sample_aspect_ratio=info['sar']
                    stream.codec_context.max_b_frames=0
                    stream.options={'preset':'fast','crf':'18','tune':'zerolatency'}
                    if info['matrix'] is not None:stream.set_display_matrix(info['matrix'])
                    elif info['rotation']:stream.set_display_rotation(info['rotation'])
                    frame_ticks=[int(t*scale) for t in info['times']]
                    ends=frame_ticks[1:]+[int(info['duration']*scale)]
                    duration_by_pts=dict(zip(frame_ticks,(b-a for a,b in zip(frame_ticks,ends))))
                    def mux(packets):
                        for packet in packets:
                            key=int(packet.pts*packet.time_base*scale)
                            packet.duration=int(Fraction(duration_by_pts[key],scale)/packet.time_base)
                            container.mux(packet)
                    def decoded_frames():
                        for pts in frame_ticks:
                            data=decoder.stdout.read(w*h*3)
                            if len(data)!=w*h*3:raise VideoProcessingError('Incomplete decoded frame stream')
                            frame=np.frombuffer(data,np.uint8).reshape(h,w,3)
                            yield pts*base, np.ascontiguousarray(np.rot90(frame,turn))
                    for i,(stamp,upright,regions,people,faces) in enumerate(_privacy_frames(decoded_frames(),detector)):
                        processed=blur_regions(upright,regions,intensity)
                        encoded=av.VideoFrame.from_ndarray(np.ascontiguousarray(np.rot90(processed,-turn)),format='bgr24')
                        encoded.pts=int(stamp*scale);encoded.time_base=base
                        mux(stream.encode(encoded))
                        stats['frames_processed']+=1;stats['person_detections']+=people;stats['face_detections']+=faces
                        stats['face_regions']+=sum(m=='face' for _,m in regions);stats['fallback_regions']+=sum(m=='fallback' for _,m in regions)
                        if progress is not None:progress(i+1,total)
                        if time.perf_counter()-started>ENCODE_TIMEOUT:raise VideoProcessingError('Video processing timed out')
                    if decoder.stdout.read(1):raise VideoProcessingError('Unexpected extra decoded frames')
                    code=decoder.wait(timeout=120);message=_stderr_text(errors)
                    if code or message:raise VideoProcessingError('FFmpeg decode failed: '+(message or str(code)))
                    mux(stream.encode(None))
            except av.error.FFmpegError as exc:
                raise VideoProcessingError(f'Timestamp-aware encoding failed: {exc}') from exc
            finally:_stop_process(decoder)
        if _source_signature(source)!=signature:raise VideoProcessingError('Input video changed during processing')
        if audio_bounds is not None:
            muxed=Path(directory)/'with_audio.mp4'
            _mux_audio(temporary,source,muxed,Fraction(scale));temporary=muxed
        output=_probe_media(temporary);_validate_media(info,output)
        if output['codec']!='h264' or output['audio_streams']!=int(audio_bounds is not None):
            raise VideoProcessingError('Encoded video failed codec or audio validation')
        if audio_bounds is not None:
            actual=_audio_bounds(temporary,output);tolerance=Fraction(2048,audio_bounds[2])+Fraction(1,1000)
            if output['audio'][0].get('codec_name')!='aac' or actual[2:]!=audio_bounds[2:] or any(abs(a-b)>tolerance for a,b in zip(actual[:2],audio_bounds[:2])):
                raise VideoProcessingError('Encoded audio failed decoded A/V timing or format validation')
            stats['audio_preserved']=True
        if _source_signature(source)!=signature:raise VideoProcessingError('Input video changed during validation')
        if os.name=='nt':os.rename(temporary,destination)
        else:os.link(temporary,destination)
    stats['elapsed_seconds']=time.perf_counter()-started
    stats['processing_fps']=total/stats['elapsed_seconds']
    return stats
