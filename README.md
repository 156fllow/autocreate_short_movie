# VTuber自動ショート動画抽出システム

長時間の配信アーカイブから見どころを選び、YouTube Shorts 向けの縦型動画（1080x1920）を書き出す個人用ツールです。

## 使い方

```powershell
pip install -r requirements.txt

# 1. VOD とチャットを video/ に保存
.\download_vod.ps1 -VideoId 2963952254

# 2. 選ばれる区間だけを確認（GPU 不要）
python pipeline_main.py video/2963952254.mp4 --dry-run

# 3. 書き出し（output_shorts/2963952254/ に保存）
python pipeline_main.py video/2963952254.mp4

# 字幕も付ける場合
python pipeline_main.py video/2963952254.mp4 --subtitles
```

### 必要なもの

次のファイルは git に含まれません。このフォルダーに置いてください。

| ファイル | 用途 |
|---|---|
| `ffmpeg.exe`、`ffprobe.exe` | 音声の読み込みと書き出し（PATH にあれば不要） |
| `yolov8x6_animeface.pt` | アバターの顔検出 |
| `tools/TwitchDownloaderCLI.exe` | VOD の取得（[1.56.7 以降](https://github.com/lay295/TwitchDownloader/releases)） |

Python 3.13 と、CUDA が使える NVIDIA GPU が必要です。

### 主なオプション

| オプション | 既定 | 内容 |
|---|---|---|
| `--top` | 20 | 書き出す本数 |
| `--min-len` / `--max-len` | 15 / 60 | 1本の長さ（秒） |
| `--skip-edge` | 120 | 配信の最初と最後を除外する秒数（最大で動画の1割） |
| `--chat` | `<動画名>.chat.txt` | チャット（Relative 形式）。なければ音声だけで選ぶ |
| `--vlm` | auto | 表情判定。`off` で無効、モデルIDの指定も可 |
| `--encoder` | h264_nvenc | 映像エンコーダ |
| `--subtitles` | なし | 字幕入りの動画と字幕ファイルも作る |
| `--words` | `words.txt` | 字幕の単語リスト（ファイルがあれば使う） |

書き出しに1本でも失敗すると、終了コード 1 を返します。区間・スコア・失敗理由は出力先の `report.json` に残ります。

## 字幕

`--subtitles` を付けると、1本につき次の3つができます。初回は Whisper のモデル（約1.6GB）をダウンロードします。

| ファイル | 内容 |
|---|---|
| `01_0h36m39s.mp4` | 字幕なし（焼き直しの元になるので残してください） |
| `01_0h36m39s.srt` | 字幕の文字と時刻。メモ帳で編集できます |
| `01_0h36m39s.sub.mp4` | 字幕入り |

自動の文字起こしには聞き間違いが残り、話者も区別しません。投稿前に確認し、`.srt` を直して焼き直してください。

```powershell
# 直した字幕で焼き直す（1本だけ / フォルダー全部）
python subtitles.py output_shorts/2963952254/01_0h36m39s.srt
python subtitles.py output_shorts/2963952254

# 文字起こしからやり直す（手直しした内容は消えます）
python subtitles.py output_shorts/2963952254 --retranscribe
```

`.srt` がすでにある動画は、パイプラインを再実行しても文字起こしをやり直しません。
`subtitles.py` は、字幕なしで書き出した動画にも後から使えます。

### 単語リスト

固有名詞を間違えるときは、このフォルダーに `words.txt`（UTF-8）を作ります。git には含まれません。

```text
# 単語だけを書くと、聞き取りのヒントになる
バジリスク
# 「誤=正」と書くと、必ず置き換える
甲賀忍法帳=甲賀忍法帖
```

ヒントは無関係な場面で誤った字幕を招くことがあるため、ヒントあり・なしの両方で文字起こしし、確信度の高い方を使います。そのぶん時間は約2倍になります。

## 処理の流れ

1. **見どころの選択**（`highlight_scoring.py`）
   1秒ごとの音量を周辺約5分の中央値と比べ、急に盛り上がった場面に点を付けます。チャットがあれば、コメント数と「草・ｗ・笑」の急増を加点します。
2. **アバターの検出**（`avatar.py`）
   動画全体で最も安定して同じ位置に現れる顔をアバターとみなします。画面配置は配信ごとに自動で決まります。見つからない区間は、ワイプなしの全面表示になります。
3. **表情判定**（`expression.py`）
   Qwen2-VL に3フレームを見せ、平常の表情だと確認できた区間を除きます。VRAM が 15GB 以上なら 7B を使い、足りなければ判定を省きます。2B は選択肢の順序で答えることを確認したため、自動では使いません。
   - 選択肢の順序を変えて4回尋ね、3回以上一致した答えだけを使います。
   - 無地の画像にも感情を答えるモデルや、判定不能が5回続いたモデルは、途中で使用をやめます。
4. **書き出し**（`pipeline_main.py`）
   上部にゲーム画面（1080x1080）、下部にアバター（1080x840）を並べます。終了コードと動画の長さを確認し、不完全なファイルは残しません（`ffmpeg_tools.py`）。
5. **字幕**（`subtitles.py`、`--subtitles` のとき）
   Whisper（turbo）で文字起こしし、間や句読点で区切って、ゲーム画面の下端に最大2行で表示します。無音のときに出やすい「ご視聴ありがとうございました」は除きます。

## テスト

```powershell
python -m unittest discover -s tests
```

## 旧スクリプト

`phase1_soundscan.py`、`phase2_vision_filter.py`、`phase3_clipper.py` は初期の検証用で、現在のパイプラインからは使いません。
