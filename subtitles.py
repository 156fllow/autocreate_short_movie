"""ショート動画に字幕を付ける。字幕ファイル (.srt) を直してから再実行すると、字幕だけを焼き直す。"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ffmpeg_tools import HERE, encode, find_tool, probe_duration

MODEL = "turbo"
WORDS_PATH = HERE / "words.txt"
LINE_WIDTH = 28         # 1行の幅 (半角換算。全角14文字)
MAX_WIDTH = LINE_WIDTH * 2
GAP_SEC = 0.6           # これ以上の無言があれば字幕を分ける
MIN_SHOW_SEC = 0.8
MARGIN_WITH_AVATAR = 860    # ゲーム画面の下端 (アバターのすぐ上)
MARGIN_FULL_SCREEN = 420    # アバターなしの全面表示
# 無音のとき Whisper が出力する定型文
PHANTOM = re.compile(r"(ご視聴|ご清聴)(いただき)?ありがとうございま(した|す)[。!\uff01]*")
BREAK_AFTER = "、。!?\uff01\uff1f… "
NOT_AT_LINE_START = "、。!?\uff01\uff1f…ー\uff5e〜」』)\uff09ぁぃぅぇぉっゃゅょァィゥェォッャュョん"
ASS_ESCAPES = str.maketrans("{}\\", "\uff5b\uff5d\uffe5")     # ASS の制御文字を全角にする
TIME = r"(\d+):(\d{1,2}):(\d{1,2})[,.](\d{1,3})"
TIME_LINE = re.compile(rf"\s*{TIME}\s*-->\s*{TIME}\s*")

ASS_HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, OutlineColour, Bold, BorderStyle, Outline, Alignment, MarginL, MarginR, MarginV
Style: D,Meiryo,68,&H00FFFFFF,&H00000000,1,1,6,2,40,40,{margin}

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


@dataclass
class Cue:
    start: float
    end: float
    text: str


def width(text):
    return sum(2 if unicodedata.east_asian_width(c) in "FWA" else 1 for c in text)


# --- 単語リスト ---

def load_words(path=None):
    """(ヒントの単語, 置換の組) を返す。1行に「単語」または「誤=正」を書く。"""
    path = path or (WORDS_PATH if WORDS_PATH.is_file() else None)
    if path is None:
        return [], []
    try:
        lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeDecodeError) as e:
        sys.exit(f"単語リストを読み込めません (UTF-8 で保存してください): {path}: {e}")
    hints, fixes = [], []
    for line in map(str.strip, lines):
        if not line or line.startswith("#"):
            continue
        wrong, sep, right = (s.strip() for s in line.partition("="))
        if sep and wrong:
            fixes.append((wrong, right))
        word = right if sep else wrong
        if word and word not in hints:
            hints.append(word)
    return hints, fixes


# --- 文字起こし ---

def split_words(words):
    """[(開始, 終了, 文字)] を、2行に収まる長さまで切れ目のよい所で分ける。"""
    total = width("".join(w[2] for w in words).strip())
    if total <= MAX_WIDTH or len(words) < 2:
        return [words]

    def quality(i):
        left = width("".join(w[2] for w in words[:i]))
        pause = min(words[i][0] - words[i - 1][1], 1.0)
        mark = words[i - 1][2][-1:] in BREAK_AFTER or words[i][2][:1] == " "
        bad = words[i][2].strip()[:1] in NOT_AT_LINE_START
        return 2 * pause + mark - 2 * bad - abs(2 * left / total - 1)
    i = max(range(1, len(words)), key=quality)
    return split_words(words[:i]) + split_words(words[i:])


def make_cues(segments, fixes, length):
    groups = []
    for segment in segments:
        group = []
        for w in segment["words"]:
            if not w["word"]:
                continue
            if group and (w["start"] - group[-1][1] >= GAP_SEC or group[-1][2][-1] in "。!?\uff01\uff1f"):
                groups.append(group)
                group = []
            group.append((w["start"], w["end"], w["word"]))
        if group:
            groups.append(group)
    cues = []
    for words in (part for group in groups for part in split_words(group)):
        text = "".join(w[2] for w in words).strip().rstrip("、。")
        for wrong, right in fixes:
            text = text.replace(wrong, right)
        if text and words[0][0] < length:
            cues.append(Cue(float(words[0][0]), float(words[-1][1]), text))
    for cue, following in zip(cues, [c.start for c in cues[1:]] + [length]):
        cue.end = min(max(cue.end, cue.start + MIN_SHOW_SEC), max(following, cue.start + 0.1))
    return cues


def drop_phantoms(segments):
    return [s for s in segments if not PHANTOM.fullmatch(s["text"].strip())]


def drop_hint_echoes(hinted, plain, hints):
    """ヒントなしでは発話がなかった時間に出た、ヒントの単語だけの字幕を除く。"""
    echo = re.compile("(" + "|".join(map(re.escape, hints)) + r"|[\s、。!?])+")
    return [s for s in hinted if not echo.fullmatch(s["text"])
            or any(p["start"] < s["end"] and s["start"] < p["end"] for p in plain)]


def confidence(segments):
    """長さで重み付けした平均の対数確率。"""
    if not segments:
        return -np.inf
    return np.average([s["avg_logprob"] for s in segments],
                      weights=[s["end"] - s["start"] + 0.01 for s in segments])


class Transcriber:
    """最初に必要になったときだけモデルを読み込む。"""

    def __init__(self, ffmpeg, hints, fixes):
        self.ffmpeg, self.hints, self.fixes, self.model = ffmpeg, hints, fixes, None

    def __call__(self, clip):
        cmd = [self.ffmpeg, "-v", "error", "-i", str(clip), "-map", "0:a:0",
               "-ac", "1", "-ar", "16000", "-f", "s16le", "-"]
        result = subprocess.run(cmd, capture_output=True)
        if result.returncode != 0 or not result.stdout:
            raise ValueError("音声を読み込めませんでした")
        audio = np.frombuffer(result.stdout, np.int16).astype(np.float32) / 32768
        if self.model is None:
            import whisper
            print(f"  文字起こしモデルを読み込んでいます: {MODEL}")
            self.model = whisper.load_model(MODEL)
        segments = drop_phantoms(self._run(audio))
        if self.hints:
            # ヒントは固有名詞に効くが、無関係な場面では誤出力を招くため、確信度の高い方を使う
            hinted = drop_phantoms(self._run(audio, initial_prompt="、".join(self.hints), carry_initial_prompt=True))
            segments = max(segments, drop_hint_echoes(hinted, segments, self.hints), key=confidence)
        return make_cues(segments, self.fixes, len(audio) / 16000)

    def _run(self, audio, **options):
        # fp16 は GTX 16 シリーズで結果が壊れるため使わない
        return self.model.transcribe(audio, language="ja", fp16=False, word_timestamps=True,
                                     condition_on_previous_text=False, **options)["segments"]


# --- 字幕ファイル ---

def srt_time(sec):
    ms = round(sec * 1000)
    return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"


def write_srt(path, cues):
    path.write_text("".join(f"{i}\n{srt_time(c.start)} --> {srt_time(c.end)}\n{c.text}\n\n"
                            for i, c in enumerate(cues, 1)), encoding="utf-8-sig")


def read_srt(path):
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except UnicodeDecodeError:
        raise ValueError(f"{path.name} を UTF-8 で保存してください") from None
    entries = []
    for number, line in enumerate(lines, 1):
        if "-->" in line:
            m = TIME_LINE.fullmatch(line)
            if not m:
                raise ValueError(f"{path.name} の {number} 行目: 時刻の形式が正しくありません: {line.strip()}")
            start, end = (int(h) * 3600 + int(mi) * 60 + int(s) + int(ms.ljust(3, "0")) / 1000
                          for h, mi, s, ms in (m.groups()[:4], m.groups()[4:]))
            if end <= start:
                raise ValueError(f"{path.name} の {number} 行目: 終了が開始より前です: {line.strip()}")
            if entries and entries[-1][2] and entries[-1][2][-1].isdecimal():
                entries[-1][2].pop()    # この字幕の通し番号
            entries.append((start, end, []))
        elif line.strip():
            if entries:
                entries[-1][2].append(line.strip())
            elif not line.strip().isdecimal():
                raise ValueError(f"{path.name} の {number} 行目: 時刻より前に文字があります: {line.strip()}")
    return [Cue(start, end, "\n".join(text)) for start, end, text in entries if text]


# --- 焼き込み ---

def char_kind(c):
    if c.isascii() and c.isalnum():
        return "ascii"
    name = unicodedata.name(c, "")
    return next((k for k in ("KATAKANA", "CJK UNIFIED") if name.startswith(k)), None)


def wrap(text):
    """1行に収まるよう、切れ目のよい所で均等に折り返す。"""
    text = text.strip()
    total = width(text)
    if total <= LINE_WIDTH:
        return [text]
    target = total / -(-total // LINE_WIDTH)

    def cost(i):
        before, after = text[i - 1], text[i]
        value = abs(width(text[:i].rstrip()) - target)
        if before not in BREAK_AFTER and after != " ":
            value += 8
            if char_kind(before) and char_kind(before) == char_kind(after):
                value += 16
        return value + 50 * (after in NOT_AT_LINE_START)
    i = min((i for i in range(1, len(text)) if width(text[:i].rstrip()) <= LINE_WIDTH), key=cost)
    return [text[:i].rstrip()] + wrap(text[i:])


def ass_time(sec):
    cs = round(sec * 100)
    return f"{cs // 360000}:{cs // 6000 % 60:02}:{cs // 100 % 60:02}.{cs % 100:02}"


def build_ass(cues, margin):
    events = []
    for cue in cues:
        text = cue.text.translate(ASS_ESCAPES)
        lines = [part for line in text.split("\n") for part in wrap(line)]
        events.append(f"Dialogue: 0,{ass_time(cue.start)},{ass_time(cue.end)},D,,0,0,0,,"
                      + r"\N".join(lines) + "\n")
    return ASS_HEADER.format(margin=margin) + "".join(events)


def subtitled_path(clip):
    return clip.with_name(clip.stem + ".sub.mp4")


def burn(ffmpeg, ffprobe, clip, cues, margin, encoder):
    length = probe_duration(ffprobe, clip)
    if length is None:
        return "動画を読み込めませんでした"
    with tempfile.TemporaryDirectory() as d:
        # パスの記号をフィルターの構文と混同させないため、作業フォルダーからの相対名で渡す
        (Path(d) / "sub.ass").write_text(build_ass(cues, margin), encoding="utf-8")
        options = ["-i", str(clip.resolve()), "-vf", "ass=sub.ass",
                   "-map", "0:v:0", "-map", "0:a:0", "-c:a", "copy"]
        return encode(ffmpeg, ffprobe, options, subtitled_path(clip), length, encoder, cwd=d)


def margin_for(clip):
    """アバターなしの全面表示なら、字幕を下げる。"""
    try:
        report = json.loads((clip.parent / "report.json").read_text(encoding="utf-8"))
        entry = next(r for r in report if r["file"] == clip.name)
        return MARGIN_WITH_AVATAR if entry["avatar_crop"] else MARGIN_FULL_SCREEN
    except (OSError, ValueError, KeyError, TypeError, StopIteration):
        return MARGIN_WITH_AVATAR


def add_subtitles(ffmpeg, ffprobe, clips, words, encoder, retranscribe=False):
    """字幕入り動画を作り、失敗した動画の {ファイル名: 理由} を返す。"""
    transcribe = Transcriber(ffmpeg, *words)
    errors = {}
    for clip in clips:
        srt = clip.with_suffix(".srt")
        try:
            reuse = srt.is_file() and not retranscribe
            if not reuse:
                write_srt(srt, transcribe(clip))
            cues = read_srt(srt)
            error = burn(ffmpeg, ffprobe, clip, cues, margin_for(clip), encoder)
        except (ValueError, OSError) as e:
            error = str(e)
        if error:
            errors[clip.name] = error
            print(f"  失敗 {clip.name}: {error}")
        else:
            print(f"  完了 {subtitled_path(clip).name} ({'既存の' if reuse else ''}字幕 {len(cues)} 件)")
    return errors


def find_clips(paths):
    clips = []
    for path in paths:
        if path.is_dir():
            clips += sorted(p for p in path.glob("*.mp4") if not p.name.endswith((".sub.mp4", ".partial.mp4")))
            continue
        name = path.name.removesuffix(".mp4").removesuffix(".srt").removesuffix(".sub")
        clip = path.with_name(name + ".mp4")
        if not clip.is_file():
            sys.exit(f"動画が見つかりません: {clip}")
        clips.append(clip)
    return list(dict.fromkeys(clips))


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", type=Path, nargs="+", help="ショート動画、字幕ファイル、またはそのフォルダー")
    p.add_argument("--words", type=Path, help="単語リスト (省略時は words.txt があれば使う)")
    p.add_argument("--retranscribe", action="store_true",
                   help="字幕ファイルがあっても文字起こしをやり直す (手直しした内容は消える)")
    p.add_argument("--encoder", default="h264_nvenc", help="映像エンコーダ (既定: h264_nvenc)")
    args = p.parse_args(argv)
    clips = find_clips(args.paths)
    if not clips:
        sys.exit("対象の動画がありません。")
    errors = add_subtitles(find_tool("ffmpeg"), find_tool("ffprobe"), clips, load_words(args.words),
                           args.encoder, args.retranscribe)
    print(f"成功 {len(clips) - len(errors)} 本 / 失敗 {len(errors)} 本")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
