"""アバターの顔の位置を求め、ワイプの切り抜き範囲を決める。"""
import cv2
import numpy as np

CONFIDENCE = 0.45
WIPE_ASPECT = 1080 / 840
MARGIN = 2.2


def detect_faces(model, cap, times):
    """各時刻のフレームで検出した顔 (x1, y1, x2, y2) のリストを返す。"""
    found = []
    for t in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if ok:
            boxes = model(frame, conf=CONFIDENCE, verbose=False)[0].boxes
            found.append(boxes.xyxy.float().cpu().numpy())
    return found


def dominant_face(frames, near=None, min_ratio=0.5):
    """最も多くのフレームで同じ位置に現れる顔を返す。なければ None。

    ゲーム内の顔は位置が定まらないため、出現回数で区別できる。
    near を渡すと、その位置にある顔だけを対象にする。
    """
    best, best_hits = None, 0
    anchors = [near] if near is not None else [b for faces in frames for b in faces]
    for anchor in anchors:
        matches = []
        for faces in frames:
            close = [b for b in faces if _same_place(anchor, b)]
            if close:
                matches.append(min(close, key=lambda b: _distance(anchor, b)))
        if len(matches) > best_hits:
            best, best_hits = np.median(matches, axis=0), len(matches)
    if best is None or best_hits < len(frames) * min_ratio:
        return None
    return best


def _center(b):
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])


def _distance(a, b):
    return float(np.linalg.norm(_center(a) - _center(b)))


def _same_place(a, b):
    wa, wb = a[2] - a[0], b[2] - b[0]
    return _distance(a, b) < 0.6 * wa and 0.5 < wb / wa < 2.0


def crop_box(face, width, height):
    """顔を中心にワイプ比率で切り抜く範囲 (x, y, w, h)。必ず画面内に収まる。"""
    size = max(face[2] - face[0], face[3] - face[1]) * MARGIN
    h = min(size, height, width / WIPE_ASPECT)
    h = int(h) // 2 * 2
    w = min(int(h * WIPE_ASPECT) // 2 * 2, width)
    cx, cy = _center(face)
    x = int(np.clip(cx - w / 2, 0, width - w))
    y = int(np.clip(cy - h / 2, 0, height - h))
    return x, y, w, h
