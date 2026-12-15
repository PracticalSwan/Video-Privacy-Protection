"""Short-lived face geometry tracking; no recognition or persistent identity."""
from dataclasses import dataclass
from fractions import Fraction
import math

import cv2
import numpy as np

MAX_GAP = Fraction(3, 20)
MAX_MISSES = 5
MATCH_IOU = .25
EMA_ALPHA = .45  # Frozen by B20 matched development comparisons.


def iou(a, b):
    lo = np.maximum(a[:2], b[:2])
    hi = np.minimum(a[2:], b[2:])
    inter = float(np.prod(np.maximum(hi-lo, 0)))
    return inter / (float(np.prod(a[2:]-a[:2]) + np.prod(b[2:]-b[:2])) - inter)


def _clip(box, w, h):
    return np.clip(box, [0,0,0,0], [w,h,w,h])


def _center(box):
    return (box[:2]+box[2:])*.5


def _patch(frame, box):
    h,w = frame.shape[:2]
    x,y,X,Y = _clip(box, w,h)
    x,y,X,Y = math.floor(x),math.floor(y),math.ceil(X),math.ceil(Y)
    if X-x < 4 or Y-y < 4:
        return None
    return cv2.resize(frame[y:Y,x:X], (24,24), interpolation=cv2.INTER_AREA).astype(np.float32)


@dataclass
class _Track:
    id: int
    raw: np.ndarray
    smooth: np.ndarray
    velocity: np.ndarray
    stamp: Fraction
    patch: np.ndarray | None
    misses: int = 0


@dataclass(frozen=True)
class Observation:
    id: int
    box: tuple
    smooth: tuple
    recovered: bool


class FaceTracker:
    """Associate only face observations; every new face is emitted immediately.

    State belongs to one sequential video. Local patches are transient pixel
    evidence, not identity features. A missed observation never refreshes evidence.
    """
    def __init__(self, smoothing=True):
        self.smoothing = smoothing
        self.tracks = []
        self.next_id = 1
        self.previous_stamp = None
        self.previous_scene = None
        self.previous_shape = None

    def update(self, stamp, frame, faces):
        h,w = frame.shape[:2]
        scene = cv2.resize(frame, (64,36), interpolation=cv2.INTER_AREA).astype(np.float32)
        if self.previous_stamp is not None and (
                stamp <= self.previous_stamp or stamp-self.previous_stamp > MAX_GAP
                or frame.shape != self.previous_shape
                or np.mean(np.abs(scene-self.previous_scene)) > 30):
            self.tracks.clear()
        self.previous_stamp, self.previous_scene, self.previous_shape = stamp, scene, frame.shape
        self.tracks = [t for t in self.tracks if stamp-t.stamp <= MAX_GAP and t.misses <= MAX_MISSES]
        boxes = [np.asarray(f[:4], dtype=float) for f in faces]
        predictions = []
        pairs = []
        for i,t in enumerate(self.tracks):
            dt = float(stamp-t.stamp)
            # Extrapolate center only, with displacement bounded by face size.
            delta = np.clip(t.velocity*dt, -.5*(t.raw[2:]-t.raw[:2]), .5*(t.raw[2:]-t.raw[:2]))
            pred = _clip(t.raw+np.tile(delta,2),w,h)
            predictions.append(pred)
            for j,box in enumerate(boxes):
                if np.any(pred[2:] <= pred[:2]):
                    continue
                overlap = iou(pred,box)
                size = np.maximum(t.raw[2:]-t.raw[:2],1)
                distance = float(np.linalg.norm((_center(box)-_center(pred))/size))
                ratio = (box[2:]-box[:2])/size
                if overlap >= MATCH_IOU and distance <= .65 and np.all((ratio>=.5)&(ratio<=2)):
                    pairs.append((-(overlap-.1*distance),t.id,i,j))
        assigned, used, output = set(),set(),[]
        for _,__,i,j in sorted(pairs):
            if i in assigned or j in used:
                continue
            assigned.add(i);used.add(j)
            t,box = self.tracks[i],boxes[j]
            dt = float(stamp-t.stamp)
            alpha = 1-(1-EMA_ALPHA)**(dt*30)
            # Time-aware EMA; current evidence overrides lag in the rendered box.
            smooth = t.smooth+alpha*(box-t.smooth) if self.smoothing else box.copy()
            cover = np.r_[np.minimum(smooth[:2],box[:2]),np.maximum(smooth[2:],box[2:])]
            t.velocity = (_center(box)-_center(t.raw))/dt
            t.raw,t.smooth,t.stamp,t.patch,t.misses = box,smooth,stamp,_patch(frame,box),0
            output.append(Observation(t.id,tuple(cover),tuple(smooth),False))
        active = []
        for i,t in enumerate(self.tracks):
            if i in assigned:
                active.append(t)
                continue
            t.misses += 1
            if t.misses > MAX_MISSES or stamp-t.stamp > MAX_GAP:
                continue
            pred = predictions[i]
            # A direct observation has priority; never add competing recovered masks.
            if np.any(pred[2:]<=pred[:2]) or any(iou(pred,b) >= MATCH_IOU for b in boxes):
                continue
            patch = _patch(frame,pred)
            # Reject textureless or changed patches and terminate the stale track.
            if (patch is None or t.patch is None or float(t.patch.std(axis=(0,1)).max()) < 5
                    or float(np.mean(np.abs(patch-t.patch))) > 18):
                continue
            if any(o.recovered and iou(pred,np.asarray(o.box)) >= MATCH_IOU for o in output):
                continue
            output.append(Observation(t.id,tuple(pred),tuple(pred),True))
            active.append(t)
        for j,box in enumerate(boxes):
            if j in used:
                continue
            t = _Track(self.next_id,box,box.copy(),np.zeros(2),stamp,_patch(frame,box))
            self.next_id += 1
            active.append(t)
            output.append(Observation(t.id,tuple(box),tuple(box),False))
        self.tracks = active
        return sorted(output,key=lambda o:o.id)
