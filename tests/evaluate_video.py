"""Opt-in local evaluation; reference boxes must be marked before inference."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from fractions import Fraction

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from detector import Detector
from processor import estimate_regions, blur_regions, process_video, _probe_video, _privacy_frames

MISS_THRESHOLD = .90


def mask_for(shape, boxes):
    h, w = shape[:2]
    mask = np.zeros((h, w), bool)
    for x1, y1, x2, y2 in boxes:
        if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
            raise ValueError(f'Invalid rectangle: {(x1,y1,x2,y2)}')
        mask[y1:y2, x1:x2] = True
    return mask


def measure(shape, targets, boxes):
    target = mask_for(shape, targets)
    predicted = mask_for(shape, boxes)
    covered = int((target & predicted).sum())
    pixels = int(target.sum())
    masked = int(predicted.sum())
    individual = [float(predicted[y1:y2,x1:x2].mean()) for x1,y1,x2,y2 in targets]
    return dict(target_pixels=pixels, covered_pixels=covered, mask_pixels=masked,
                excess_pixels=masked-covered, targets=len(targets),
                misses=sum(x < MISS_THRESHOLD for x in individual), individual=individual)


def aggregate(records):
    keys = ('target_pixels','covered_pixels','mask_pixels','excess_pixels','targets','misses')
    total = {key:sum(r[key] for r in records) for key in keys}
    def ratio(n,d): return total[n]/total[d] if total[d] else None
    return dict(total, coverage=ratio('covered_pixels','target_pixels'),
                miss_rate=ratio('misses','targets'), excess=ratio('excess_pixels','mask_pixels'))


class RecordFaces:
    """Capture the same detector calls for the face-only comparison."""
    def __init__(self, detector):
        self.detector=detector
        self.people=[]
        self.faces=[]
        self.index=0
    def detect_people(self, frame):
        self.faces=[]
        self.index=0
        self.people=self.detector.detect_people(frame)
        return self.people
    def detect_faces(self, roi):
        px,py,*_=self.people[self.index];self.index+=1
        faces=self.detector.detect_faces(roi)
        self.faces.extend((px+x1,py+y1,px+x2,py+y2) for x1,y1,x2,y2,_ in faces)
        return faces



def file_hash(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def sample_indices(frame_count, count):
    if frame_count < 1 or not 1 <= count <= 30:
        raise ValueError('Use 1-30 sample frames and a nonempty video')
    n=min(frame_count,count)
    return sorted(set(int(x) for x in np.linspace(0,frame_count-1,n)))


def annotate_video(source, destination, count):
    """Manual boxes only, local HighGUI; no model predictions shown."""
    info=_probe_video(source)
    wanted=set(sample_indices(info['frames'],count))
    capture=cv2.VideoCapture(str(source))
    frames={};i=0;window='Local reference annotation'
    print('Draw a rectangle around each visible head and neck. Press ENTER/SPACE after each box, ESC when the frame is finished. If no person is visible, press ESC immediately.',flush=True)
    try:
        cv2.namedWindow(window,cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window,min(info['width'],960),min(info['height'],720))
        while i<=max(wanted):
            ok,frame=capture.read()
            if not ok:raise RuntimeError('Video ended before selected frame')
            if i in wanted:
                print(f'Annotating frame {i}; {len(frames)+1}/{len(wanted)}',flush=True)
                selected=cv2.selectROIs(window,frame,showCrosshair=True,fromCenter=False)
                boxes=[[int(x),int(y),int(x+w),int(y+h)] for x,y,w,h in selected if w>0 and h>0]
                mask_for(frame.shape,boxes)
                frames[str(i)]=boxes
            i+=1
    finally:
        capture.release()
        cv2.destroyAllWindows()
    destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.open('x',encoding='utf-8') as f:
        json.dump({'protocol':'User-marked local head-to-neck rectangles before inference; miss threshold 0.90.', 'clips':[{'name':'private','file':source.name,'frames':frames}]},f,indent=2)
    print('Saved local reference JSON:',destination,flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotations',type=Path,default=None)
    parser.add_argument('--annotate-video',type=Path,help='Open local annotation windows; save reference JSON without processing/uploading the video')
    parser.add_argument('--sample-count',type=int,default=5)
    parser.add_argument('--input-dir',type=Path,default=ROOT/'samples/raw')
    parser.add_argument('--output-dir',type=Path,help='New directory; contains processed outputs and numeric metrics')
    parser.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    parser.add_argument('--comparisons',action='store_true',help='Opt in to unprotected original comparison images; use licensed footage only')
    args=parser.parse_args()
    if args.annotate_video is not None:
        if args.annotations is None or args.annotations.exists():
            parser.error('Provide a new --annotations JSON path for local annotation')
        annotate_video(args.annotate_video, args.annotations, args.sample_count)
        return
    if args.output_dir is None:
        parser.error('--output-dir is required for evaluation')
    spec=json.loads((args.annotations or ROOT/'samples/b07_annotations.json').read_text(encoding='utf-8'))
    args.output_dir.mkdir(parents=True,exist_ok=False)
    detector=Detector(args.device)
    results=[]
    for clip in spec['clips']:
        name=clip['name']; source=args.input_dir/clip['file']; info=_probe_video(source)
        if not name.isidentifier(): raise ValueError('Clip name must be an identifier')
        chosen={int(k):v for k,v in clip['frames'].items()}
        if not chosen or min(chosen)<0 or max(chosen)>=info['frames']:raise ValueError('Invalid sampled frame indices')
        c=cv2.VideoCapture(str(source));rows=[];records=[];i=0
        record=RecordFaces(detector);face_samples={}
        def decoded_frames():
            index=0
            while True:
                ok,frame=c.read()
                if not ok:break
                yield Fraction(index,1)/info['fps'],frame
                if index in chosen:
                    face_samples[index]=list(record.faces)
                index+=1
        try:
            for _,frame,regions,people,_ in _privacy_frames(decoded_frames(),record):
                if i in chosen:
                    boxes=[b for b,_ in regions];targets=chosen[i]
                    out=blur_regions(frame,regions,1.)
                    mask=mask_for(frame.shape,boxes)
                    assert np.array_equal(frame[~mask],out[~mask])
                    result=dict(frame=i,people=people,face_regions=sum(m=='face' for _,m in regions),fallback_regions=sum(m=='fallback' for _,m in regions),expanded=measure(frame.shape,targets,boxes),face_only=measure(frame.shape,targets,face_samples.pop(i)))
                    records.append(result)
                    if args.comparisons:
                        diag=frame.copy()
                        for x1,y1,x2,y2 in targets:cv2.rectangle(diag,(x1,y1),(x2-1,y2-1),(0,0,255),2)
                        for (x1,y1,x2,y2),method in regions:cv2.rectangle(diag,(x1,y1),(x2-1,y2-1),(0,220,0) if method=='face' else (0,180,255),1)
                        tiles=[]
                        for label,img in [('Original',frame),('Reference red / prediction green or amber',diag),('Blurred',out)]:
                            tile=cv2.resize(img,(480,270));tile=cv2.copyMakeBorder(tile,24,0,0,0,cv2.BORDER_CONSTANT);cv2.putText(tile,f'{i}: {label}',(5,17),cv2.FONT_HERSHEY_SIMPLEX,.46,(255,255,255),1);tiles.append(tile)
                        rows.append(np.hstack(tiles))
                i+=1
        finally:c.release()
        assert i==info['frames'] and len(records)==len(chosen)
        output=args.output_dir/f'{name}_processed.mp4'
        stats=process_video(source,output,detector,1.)
        final=_probe_video(output)
        assert all(info[k]==final[k] for k in ('frames','width','height','fps'))
        assert final['audio_streams']==0
        if rows:assert cv2.imwrite(str(args.output_dir/f'{name}_comparison.jpg'),np.vstack(rows))
        item=dict(name=name,source_sha256=file_hash(source),device=detector.device,stats=stats,frames=records,expanded=aggregate([r['expanded'] for r in records]),face_only=aggregate([r['face_only'] for r in records]))
        results.append(item);print(name,json.dumps({k:item[k] for k in ('device','stats','expanded','face_only')}),flush=True)
    summary=dict(protocol=spec['protocol'],miss_threshold=MISS_THRESHOLD,clips=results,expanded=aggregate([r['expanded'] for c in results for r in c['frames']]),face_only=aggregate([r['face_only'] for c in results for r in c['frames']]))
    (args.output_dir/'metrics.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('TOTAL',json.dumps({k:summary[k] for k in ('expanded','face_only')}),flush=True)

if __name__=='__main__':main()
