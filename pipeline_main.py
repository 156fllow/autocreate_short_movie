"""配信アーカイブから見どころを選び、縦型ショート動画 (1080x1920) を書き出す。"""
import argparse
import gc
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

import highlight_scoring as hs

HERE = Path(__file__).resolve().parent
YOLO_MODEL_PATH = HERE / "yolov8x6_animeface.pt"
MIN_VIDEO_SEC = 60


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", type=Path, help="入力動画")
    p.add_argument("--chat", type=Path, help="チャット (省略時は <動画名>.chat.txt があれば使う)")
    p.add_argument("--output", type=Path, help="出力先 (省略時は output_shorts/<動画名>)")
    p.add_argument("--top", type=int, default=20, help="書き出す本数 (既定: 20)")
    p.add_argument("--min-len", type=int, default=15, help="最短の秒数 (既定: 15)")
    p.add_argument("--max-len", type=int, default=60, help="最長の秒数 (既定: 60)")
    p.add_argument("--skip-edge", type=int, default=120,
                   help="配信の最初と最後を除外する秒数 (既定: 120)")
    p.add_argument("--vlm", default="auto", help="表情判定: auto / off / Hugging Face のモデルID (既定: auto)")
    p.add_argument("--encoder", default="h264_nvenc", help="映像エンコーダ (既定: h264_nvenc)")
    p.add_argument("--dry-run", action="store_true", help="区間の選択だけを行い、書き出さない")
    args = p.parse_args(argv)
    if args.top < 1:
        p.error("--top は1以上にしてください")
    if not 15 <= args.min_len <= args.max_len:
        p.error("--min-len は15以上、--max-len 以下にしてください")
    if args.skip_edge < 0:
        p.error("--skip-edge は0以上にしてください")
    if not args.video.is_file():
        p.error(f"動画が見つかりません: {args.video}")
    if args.chat and not args.chat.is_file():
        p.error(f"チャットが見つかりません: {args.chat}")
    if args.chat is None:
        default = args.video.with_suffix(".chat.txt")
        args.chat = default if default.is_file() else None
    args.output = args.output or HERE / "output_shorts" / args.video.stem
    return args


def find_tool(name):
    """同じフォルダーの exe を優先し、なければ PATH から探す。"""
    local = HERE / f"{name}.exe"
    path = str(local) if local.is_file() else shutil.which(name)
    if not path:
        sys.exit(f"{name} が見つかりません。{HERE} に置くか、PATH に追加してください。")
    return path


def timestamp(sec):
    sec = int(sec)
    return f"{sec // 3600}h{sec % 3600 // 60:02}m{sec % 60:02}s"


def select_highlights(ffmpeg, args):
    print(f"[1/3] 音声を解析しています: {args.video}")
    try:
        loudness = hs.read_loudness(ffmpeg, args.video)
    except RuntimeError as e:
        sys.exit(str(e))
    if len(loudness) < MIN_VIDEO_SEC:
        sys.exit(f"動画が短すぎます ({len(loudness)}秒)。{MIN_VIDEO_SEC}秒以上必要です。")
    score = hs.audio_score(loudness)
    if args.chat:
        messages = hs.read_chat(args.chat)
        print(f"  チャット {len(messages)} 件を加味します: {args.chat}")
        if messages and messages[-1][0] > len(loudness) + 60:
            print("  警告: チャットが動画より長く続いています。別の配信のチャットではありませんか?")
        score = score + hs.chat_score(messages, len(loudness))
    # 表情判定で落ちる分を見込んで多めに選ぶ
    pool = args.top if args.vlm == "off" else args.top * 2
    segments = hs.select_segments(score, pool, args.min_len, args.max_len,
                                  skip_edge=min(args.skip_edge, len(loudness) // 10))
    print(f"  候補 {len(segments)} 件")
    return segments, len(loudness)


def read_frames(cap, times):
    import cv2
    for t in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if ok:
            yield frame


def locate_avatar(video, segments, duration):
    """区間ごとの切り抜き範囲を返す。アバターがいない区間は None。"""
    import cv2
    import torch
    from ultralytics import YOLO
    import avatar

    if not YOLO_MODEL_PATH.is_file():
        sys.exit(f"顔検出モデルが見つかりません: {YOLO_MODEL_PATH}")
    model = YOLO(str(YOLO_MODEL_PATH)).to("cuda", dtype=torch.bfloat16)
    cap = cv2.VideoCapture(str(video))
    size = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    margin = duration * 0.02
    overall = avatar.dominant_face(
        avatar.detect_faces(model, cap, np.linspace(margin, duration - margin, 30)), min_ratio=0.3)
    boxes = []
    for seg in segments:
        faces = avatar.detect_faces(model, cap, np.linspace(seg.start + 1, seg.end - 1, 5))
        face = avatar.dominant_face(faces, near=overall) if overall is not None else None
        if face is None:
            face = avatar.dominant_face(faces, min_ratio=0.8)
        boxes.append(None if face is None else avatar.crop_box(face, *size))
    cap.release()
    del model
    free_vram()
    print(f"  アバターを検出: {sum(b is not None for b in boxes)}/{len(boxes)} 区間")
    return boxes


def free_vram():
    import torch
    gc.collect()
    torch.cuda.empty_cache()


def load_judge(option):
    import torch
    import expression
    if option == "off":
        return None
    vram = torch.cuda.get_device_properties(0).total_memory / 2**30
    model_id = expression.choose_model(vram) if option == "auto" else option
    if model_id is None:
        print(f"  表情判定なし (7B モデルには VRAM {vram:.1f}GB では不足)")
        return None
    print(f"  表情判定モデル: {model_id}")
    judge = expression.ExpressionJudge(model_id)
    if judge.is_reliable():
        return judge
    print("  警告: このモデルは無地の画像にも感情を答えるため、表情判定を使いません。")
    del judge
    free_vram()
    return None


def filter_by_expression(video, segments, boxes, top, option):
    """スコア順に見て、平常の表情だと確認できた区間だけを除く。"""
    import cv2
    from PIL import Image
    import expression
    judge = load_judge(option)
    if judge is None:
        return [(s, b, None) for s, b in zip(segments, boxes)][:top]
    cap = cv2.VideoCapture(str(video))
    chosen, undecided = [], 0
    for seg, box in zip(segments, boxes):
        label = None
        if box and undecided < expression.GIVE_UP_AFTER:
            x, y, w, h = box
            times = np.clip([seg.peak - 2, seg.peak, seg.peak + 2], seg.start, seg.end - 0.5)
            images = [Image.fromarray(cv2.cvtColor(f[y:y + h, x:x + w], cv2.COLOR_BGR2RGB)).resize((462, 360))
                      for f in read_frames(cap, times)]
            label = judge.judge(images) if images else None
            undecided = 0 if label else undecided + 1
            print(f"  {timestamp(seg.peak)} 表情: {label or '判定不能'}")
            if undecided == expression.GIVE_UP_AFTER:
                print("  警告: 判定不能が続くため、以降の表情判定を省略します。")
        if label != expression.NORMAL:
            chosen.append((seg, box, label))
        if len(chosen) == top:
            break
    cap.release()
    del judge
    free_vram()
    return chosen


def build_filter(box):
    if box is None:
        return "[0:v]crop=ih*9/16:ih,scale=1080:1920,setsar=1[outv]"
    x, y, w, h = box
    return ("[0:v]crop=ih:ih,scale=1080:1080,setsar=1[main];"
            f"[0:v]crop={w}:{h}:{x}:{y},scale=1080:840,setsar=1[wipe];"
            "[main][wipe]vstack=inputs=2[outv]")


def render(ffmpeg, ffprobe, video, seg, box, path, encoder):
    """書き出しに成功したら None、失敗したら理由を返す。"""
    partial = path.with_name(path.stem + ".partial.mp4")
    length = seg.end - seg.start
    quality = ["-preset", "p6", "-tune", "hq"] if encoder.endswith("_nvenc") else []
    cmd = [ffmpeg, "-y", "-v", "error", "-ss", f"{seg.start:.3f}", "-i", str(video),
           "-filter_complex", build_filter(box), "-map", "[outv]", "-map", "0:a:0",
           "-t", f"{length:.3f}", "-map_chapters", "-1", "-c:v", encoder, *quality, "-b:v", "14M",
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(partial)]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    error = None
    if result.returncode != 0:
        error = result.stderr.strip()[-500:] or f"FFmpeg 終了コード {result.returncode}"
    else:
        actual = probe_duration(ffprobe, partial)
        if actual is None or abs(actual - length) > 1.0:
            error = f"長さが合いません (期待 {length:.1f}秒, 実際 {actual}秒)"
    if error:
        partial.unlink(missing_ok=True)
        return error
    partial.replace(path)
    return None


def probe_duration(ffprobe, path):
    result = subprocess.run([ffprobe, "-v", "error", "-show_entries", "format=duration",
                             "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    try:
        return float(result.stdout)
    except ValueError:
        return None


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    ffmpeg, ffprobe = find_tool("ffmpeg"), find_tool("ffprobe")

    segments, duration = select_highlights(ffmpeg, args)
    if not segments:
        print("見どころの候補がありませんでした。")
        return 0
    if args.dry_run:
        for i, seg in enumerate(segments[:args.top], 1):
            print(f"  {i:2} {timestamp(seg.start)} - {timestamp(seg.end)} score={seg.score:.2f}")
        return 0

    import torch
    if not torch.cuda.is_available():
        sys.exit("CUDA が使える GPU が必要です (区間の確認だけなら --dry-run)。")
    print("[2/3] アバターの位置と表情を調べています")
    boxes = locate_avatar(args.video, segments, duration)
    chosen = filter_by_expression(args.video, segments, boxes, args.top, args.vlm)

    print(f"[3/3] {len(chosen)} 本を書き出します: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    report, failed = [], 0
    for rank, (seg, box, label) in enumerate(chosen, 1):
        path = args.output / f"{rank:02}_{timestamp(seg.start)}{'_' + label if label else ''}.mp4"
        error = render(ffmpeg, ffprobe, args.video, seg, box, path, args.encoder)
        failed += error is not None
        print(f"  {'失敗' if error else '完了'} {path.name} ({seg.end - seg.start:.0f}秒){': ' + error if error else ''}")
        report.append({"rank": rank, "file": path.name, "start": seg.start, "end": seg.end, "peak": seg.peak,
                       "score": round(seg.score, 3), "expression": label, "avatar_crop": box, "error": error})
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    stale = {p.name for p in args.output.glob("*.mp4")} - {r["file"] for r in report}
    if stale:
        print(f"  注意: 以前の実行で作られた動画が {len(stale)} 本残っています。今回の結果は report.json を見てください。")
    print(f"成功 {len(chosen) - failed} 本 / 失敗 {failed} 本")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
