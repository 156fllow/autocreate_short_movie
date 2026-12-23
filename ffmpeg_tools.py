"""FFmpeg の呼び出しと、出力の検証。"""
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def find_tool(name):
    """同じフォルダーの exe を優先し、なければ PATH から探す。"""
    local = HERE / f"{name}.exe"
    path = str(local) if local.is_file() else shutil.which(name)
    if not path:
        sys.exit(f"{name} が見つかりません。{HERE} に置くか、PATH に追加してください。")
    return str(Path(path).resolve())


def probe_duration(ffprobe, path):
    result = subprocess.run([ffprobe, "-v", "error", "-show_entries", "format=duration",
                             "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    try:
        return float(result.stdout)
    except ValueError:
        return None


def encode(ffmpeg, ffprobe, options, path, length, encoder, cwd=None):
    """映像を符号化して path に書く。成功したら None、失敗したら理由を返す。"""
    path = Path(path).resolve()
    partial = path.with_name(path.stem + ".partial.mp4")
    quality = ["-preset", "p6", "-tune", "hq"] if encoder.endswith("_nvenc") else []
    cmd = [ffmpeg, "-y", "-v", "error", *options, "-c:v", encoder, *quality, "-b:v", "14M",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(partial)]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=cwd)
    error = None
    if result.returncode != 0:
        error = result.stderr.strip()[-500:] or f"FFmpeg 終了コード {result.returncode}"
    else:
        actual = probe_duration(ffprobe, partial)
        if actual is None or abs(actual - length) > 1.0:
            error = f"長さが合いません (期待 {length:.1f}秒, 実際 {actual}秒)"
    if error is None:
        try:
            partial.replace(path)
            return None
        except OSError as e:
            error = f"上書きできません。動画を再生中なら閉じてください: {e}"
    partial.unlink(missing_ok=True)
    return error
