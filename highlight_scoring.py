"""音声とチャットから見どころ区間を選ぶ。GPU は使わない。"""
import re
import subprocess
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter

SAMPLE_RATE = 16000
BASELINE_SEC = 301      # 突出度の基準にする周辺の長さ (約5分)
SMOOTH_SEC = 10
Z_MAX = 6.0
CHAT_WINDOW_SEC = 20
CHAT_LAG_SEC = 8        # 出来事からコメントが付くまでの遅れ
CHAT_EDGE_SEC = 300     # 配信の最初と最後は挨拶が集中するため除外
CHAT_LINE = re.compile(r"\[(\d+):(\d{2}):(\d{2})\] ([^:]+): (.*)")
LAUGH = re.compile(r"[wｗ]{2,}|[wｗ]$|草|笑|lol|LUL|KEKW")


@dataclass
class Segment:
    start: float
    end: float
    peak: float
    score: float


def read_loudness(ffmpeg, video_path):
    """1秒ごとの音量 (dB, 50ms RMS の90パーセンタイル) を返す。"""
    cmd = [ffmpeg, "-v", "error", "-i", str(video_path), "-map", "0:a:0",
           "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "s16le", "-"]
    levels = []
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        while len(chunk := proc.stdout.read(SAMPLE_RATE * 2)) == SAMPLE_RATE * 2:
            samples = np.frombuffer(chunk, np.int16).astype(np.float32) / 32768
            rms = np.sqrt((samples.reshape(20, -1) ** 2).mean(axis=1))
            levels.append(np.percentile(20 * np.log10(rms + 1e-5), 90))
    if proc.returncode != 0 or not levels:
        raise RuntimeError(f"音声を読み込めませんでした: {video_path}")
    return np.array(levels)


def audio_score(loudness):
    """周辺5分の普段の音量と比べて、どれだけ突出しているか。"""
    base = median_filter(loudness, BASELINE_SEC, mode="nearest")
    spread = median_filter(np.abs(loudness - base), BASELINE_SEC, mode="nearest") * 1.4826 + 1.0
    z = np.clip((loudness - base) / spread, 0, Z_MAX)
    return np.convolve(z, np.ones(SMOOTH_SEC) / SMOOTH_SEC, "same")


def read_chat(path):
    """TwitchDownloader の Relative 形式を (秒, 本文) のリストにする。"""
    messages = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            if m := CHAT_LINE.match(line.rstrip("\n")):
                h, mi, s = int(m[1]), int(m[2]), int(m[3])
                messages.append((h * 3600 + mi * 60 + s, m[5]))
    return messages


def chat_score(messages, length):
    """コメント数と笑いの急増。audio_score と同程度の大きさに揃える。"""
    counts = np.zeros(length)
    for sec, text in messages:
        t = sec - CHAT_LAG_SEC
        if CHAT_EDGE_SEC <= sec < length - CHAT_EDGE_SEC:
            counts[t] += 3.0 if LAUGH.search(text) else 1.0
    density = np.convolve(counts, np.ones(CHAT_WINDOW_SEC), "same")
    std = density.std()
    if std == 0:
        return density
    return np.clip((density - density.mean()) / std, 0, Z_MAX) / 2


def select_segments(score, count, min_len=15, max_len=60, pre=8, post=7, skip_edge=0):
    """スコアの高い順に、互いに重ならない区間を最大 count 件返す。

    ピークが両端 skip_edge 秒以内にあるものは選ばない。
    """
    total = len(score)
    if total < min_len:
        return []
    remaining = score.astype(float).copy()
    if skip_edge:
        remaining[:skip_edge] = remaining[-skip_edge:] = 0
    taken = np.zeros(total, bool)
    segments = []
    while len(segments) < count:
        peak = int(remaining.argmax())
        if remaining[peak] <= 0:
            break
        # ピークの半分を超える間を見どころとし、前後に余白を付ける
        lo = hi = peak
        while lo > 0 and score[lo - 1] > score[peak] / 2 and hi - lo < max_len - pre - post:
            lo -= 1
        while hi < total - 1 and score[hi + 1] > score[peak] / 2 and hi - lo < max_len - pre - post:
            hi += 1
        start, end = max(0, lo - pre), min(total, hi + post)
        if end - start < min_len:
            start = max(0, min(start, total - min_len))
            end = start + min_len
        if taken[start:end].any():
            remaining[peak] = 0
            continue
        taken[start:end] = True
        remaining[start:end] = 0
        segments.append(Segment(float(start), float(end), float(peak), float(score[peak])))
    return segments
