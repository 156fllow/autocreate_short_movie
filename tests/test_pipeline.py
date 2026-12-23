import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import avatar
import expression
import ffmpeg_tools
import highlight_scoring as hs
import pipeline_main as pm
import subtitles as st


class ScoringTest(unittest.TestCase):
    def test_local_burst_beats_constantly_loud_section(self):
        rng = np.random.default_rng(0)
        loud = np.r_[np.full(1000, -40.0), np.full(1000, -15.0)] + rng.normal(0, 1, 2000)
        loud[500:510] += 15
        self.assertTrue(500 <= hs.audio_score(loud).argmax() <= 510)

    def test_segments_respect_length_and_do_not_overlap(self):
        score = np.random.default_rng(1).random(3000)
        score[1000:1400] = 5
        segs = hs.select_segments(score, 20)
        self.assertEqual(len(segs), 20)
        for s in segs:
            self.assertTrue(15 <= s.end - s.start <= 60)
            self.assertTrue(s.start <= s.peak <= s.end)
        ordered = sorted(segs, key=lambda s: s.start)
        self.assertTrue(all(a.end <= b.start for a, b in zip(ordered, ordered[1:])))

    def test_segments_at_video_edges(self):
        for peak in (0, 99):
            score = np.zeros(100)
            score[peak] = 1
            seg, = hs.select_segments(score, 5)
            self.assertTrue(0 <= seg.start and seg.end <= 100 and seg.end - seg.start >= 15)

    def test_stream_edges_are_skipped(self):
        score = np.zeros(1000)
        score[[10, 500, 990]] = 5, 1, 5
        self.assertEqual([s.peak for s in hs.select_segments(score, 5, skip_edge=120)], [500])

    def test_silence_has_no_segments(self):
        self.assertEqual(hs.select_segments(hs.audio_score(np.full(600, -90.0)), 5), [])

    def test_chat_parsing_and_burst(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "c.txt"
            path.write_text("[0:00:05] a: hi\n[1:02:03] ユーザー: 草: www\nbroken\n", encoding="utf-8")
            self.assertEqual(hs.read_chat(path), [(5, "hi"), (3723, "草: www")])
        score = hs.chat_score([(10, "草")] * 50 + [(1000, "草")] * 5 + [(5000, "x")], 2000)
        self.assertTrue(980 <= score.argmax() <= 1005)
        self.assertEqual(hs.chat_score([], 600).max(), 0)


class AvatarTest(unittest.TestCase):
    AVATAR = np.array([180, 590, 370, 780.0])

    def test_stable_face_wins_over_moving_game_faces(self):
        frames = [np.array([[900 + 90 * i, 100, 1200 + 90 * i, 400], self.AVATAR + i]) for i in range(8)]
        np.testing.assert_allclose(avatar.dominant_face(frames), self.AVATAR + 3.5)

    def test_no_face(self):
        self.assertIsNone(avatar.dominant_face([np.empty((0, 4))] * 5))
        self.assertIsNone(avatar.dominant_face([]))

    def test_crop_stays_inside_frame(self):
        for face in (self.AVATAR, [0, 0, 50, 50], [1850, 1000, 1920, 1080], [200, 0, 1700, 1080]):
            for size in ((1920, 1080), (1280, 720)):
                x, y, w, h = avatar.crop_box(np.array(face, float), *size)
                self.assertTrue(x >= 0 and y >= 0 and x + w <= size[0] and y + h <= size[1], (face, size))
                self.assertAlmostEqual(w / h, 1080 / 840, delta=0.05)


class ExpressionTest(unittest.TestCase):
    def test_position_biased_model_is_rejected(self):
        self.assertIsNone(expression.vote(lambda options: options[0]))

    def test_consistent_answer_is_accepted(self):
        self.assertEqual(expression.vote(lambda options: "絶叫。"), "絶叫")

    def test_parse(self):
        self.assertEqual(expression.parse_label("通常"), expression.NORMAL)
        self.assertIsNone(expression.parse_label("大爆笑, 絶叫"))
        self.assertIsNone(expression.parse_label("わかりません"))

    def test_model_choice(self):
        self.assertEqual([expression.choose_model(v) for v in (15.9, 6.0, 4.0)],
                         [expression.MODEL_7B, None, None])


class ExpressionFilterTest(unittest.TestCase):
    def run_filter(self, answers, top):
        judge = mock.Mock()
        judge.judge.side_effect = answers
        segments = [hs.Segment(i * 30, i * 30 + 20, i * 30 + 5, 1) for i in range(8)]
        frame = np.zeros((100, 100, 3), np.uint8)
        with mock.patch.object(pm, "load_judge", return_value=judge), \
                mock.patch.object(pm, "free_vram"), mock.patch("builtins.print"), \
                mock.patch.object(pm, "read_frames", side_effect=lambda *_: iter([frame])):
            chosen = pm.filter_by_expression("v.mp4", segments, [(0, 0, 50, 40)] * 8, top, "x")
        return [int(s.start // 30) for s, _, _ in chosen], judge.judge.call_count

    def test_normal_expression_is_replaced_by_next_candidate(self):
        answers = ["大爆笑", expression.NORMAL, None, "絶叫"]
        self.assertEqual(self.run_filter(answers, 3), ([0, 2, 3], 4))

    def test_gives_up_when_model_cannot_decide(self):
        self.assertEqual(self.run_filter([None] * 5, 8), (list(range(8)), 5))


class RenderTest(unittest.TestCase):
    SEG = hs.Segment(0, 20, 5, 1)

    def run_render(self, returncode, duration):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "a.mp4"

            def fake(cmd, **_):
                Path(cmd[-1]).write_bytes(b"x")
                return SimpleNamespace(returncode=returncode, stderr="boom")
            with mock.patch.object(ffmpeg_tools.subprocess, "run", fake), \
                    mock.patch.object(ffmpeg_tools, "probe_duration", return_value=duration):
                error = pm.render("ffmpeg", "ffprobe", "v.mp4", self.SEG, None, out, "h264_nvenc")
            return error, sorted(p.name for p in Path(d).iterdir())

    def test_success(self):
        self.assertEqual(self.run_render(0, 20.02), (None, ["a.mp4"]))

    def test_ffmpeg_failure_is_reported_and_cleaned_up(self):
        self.assertEqual(self.run_render(1, 20), ("boom", []))

    def test_truncated_output_is_reported(self):
        error, files = self.run_render(0, 7.0)
        self.assertIn("長さ", error)
        self.assertEqual(files, [])


def segment(*words, logprob=-0.3):
    return {"text": "".join(w[2] for w in words), "avg_logprob": logprob, "start": words[0][0],
            "end": words[-1][1], "words": [dict(zip(("start", "end", "word"), w)) for w in words]}


class SubtitleTest(unittest.TestCase):
    def read(self, text, encoding="utf-8"):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "a.srt"
            path.write_text(text, encoding=encoding)
            return st.read_srt(path)

    def test_srt_round_trip(self):
        cues = [st.Cue(0.5, 1.25, "こんにちは"), st.Cue(3661.0, 3662.5, "2行の\n字幕")]
        with tempfile.TemporaryDirectory() as d:
            st.write_srt(Path(d) / "a.srt", cues)
            self.assertEqual(st.read_srt(Path(d) / "a.srt"), cues)

    def test_hand_edited_srt(self):
        text = "1\n00:00:01.5 --> 00:00:02,000\n100\n2\n00:00:03,000 --> 00:00:04,000\n\n3\n00:00:05,000 --> 00:00:06,000\n7\n"
        self.assertEqual(self.read(text), [st.Cue(1.5, 2, "100"), st.Cue(5, 6, "7")])

    def test_broken_srt_names_the_line(self):
        for bad in ("00:00:01 -> --> x", "00:00:05,000 --> 00:00:01,000"):
            with self.assertRaisesRegex(ValueError, "2 行目"):
                self.read(f"1\n{bad}\nあ\n")
        with self.assertRaisesRegex(ValueError, "UTF-8"):
            self.read("1\n00:00:01,000 --> 00:00:02,000\nあいう\n", "cp932")

    def test_wrap_fits_and_keeps_all_text(self):
        for text in ("短い", "あ" * 15, "これ言っていいかわからなかったんで言ってなかったんですけど", "ー" * 40,
                     "Thequickbrownfoxjumpsoverthelazydogagain", "でも、ギリギリヘンディさんもこういう感じだよ。", "あ" * 100):
            lines = st.wrap(text)
            self.assertEqual("".join(lines), text)
            self.assertTrue(all(0 < st.width(line) <= st.LINE_WIDTH for line in lines), lines)
        self.assertEqual(st.wrap("妹がちょうど土曜日だったから 久々にゲームできる"), ["妹がちょうど土曜日だったから", "久々にゲームできる"])

    def test_cues_split_long_speech_and_pauses(self):
        words = [(i * 0.2, i * 0.2 + 0.2, "あい") for i in range(30)] + [(8, 8.1, "うん")]
        cues = st.make_cues([segment(*words)], [], 20)
        self.assertEqual("".join(c.text for c in cues), "あい" * 30 + "うん")
        self.assertTrue(all(st.width(c.text) <= st.MAX_WIDTH for c in cues))
        self.assertEqual((cues[-1].start, cues[-1].end), (8, 8.8))
        self.assertTrue(all(a.end <= b.start for a, b in zip(cues, cues[1:])))

    def test_phantom_line_is_dropped_and_words_are_fixed(self):
        segments = [segment((0, 1, "こうが"), (1, 2, "人報調。")), segment((5, 6, "ご視聴ありがとうございました"))]
        cues = st.make_cues(st.drop_phantoms(segments), [("こうが人報調", "甲賀忍法帖")], 10)
        self.assertEqual([c.text for c in cues], ["甲賀忍法帖"])

    def test_hints_are_used_only_when_more_confident(self):
        for hinted_logprob, expected in ((-0.2, "甲賀"), (-4.1, "こうが")):
            t = st.Transcriber("ffmpeg", ["甲賀"], [])
            t.model = mock.Mock()
            t.model.transcribe.side_effect = [{"segments": [segment((0, 1, "こうが"))]},
                                              {"segments": [segment((0, 1, "甲賀"), logprob=hinted_logprob)]}]
            with mock.patch.object(st.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout=bytes(64000))):
                self.assertEqual([c.text for c in t("a.mp4")], [expected])

    def test_hint_echo_in_silence_is_dropped(self):
        hinted = [segment((0, 1, "甲賀!")), segment((5, 6, "甲賀、甲賀")), segment((8, 9, "甲賀だ"))]
        kept = st.drop_hint_echoes(hinted, [segment((0, 1, "こうが"))], ["甲賀"])
        self.assertEqual([s["text"] for s in kept], ["甲賀!", "甲賀だ"])

    def test_word_list(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "words.txt"
            path.write_text("# メモ\n\nバジリスク\nこうが = 甲賀\n", encoding="utf-8-sig")
            self.assertEqual(st.load_words(path), (["バジリスク", "甲賀"], [("こうが", "甲賀")]))

    def test_ass_control_characters_are_neutralised(self):
        event = st.build_ass([st.Cue(0, 1, r"{\b0}a\N")], 860).splitlines()[-1]
        self.assertEqual(event, "Dialogue: 0,0:00:00.00,0:00:01.00,D,,0,0,0,,\uff5b\uffe5b0\uff5da\uffe5N")

    def test_edited_subtitles_are_kept(self):
        with tempfile.TemporaryDirectory() as d, mock.patch("builtins.print"), \
                mock.patch.object(st, "Transcriber") as transcriber, \
                mock.patch.object(st, "burn", return_value=None) as burn:
            transcriber.return_value.return_value = [st.Cue(0, 1, "自動")]
            clip = Path(d) / "a.mp4"
            st.write_srt(clip.with_suffix(".srt"), [st.Cue(0, 1, "手直し")])
            for redo, expected in ((False, "手直し"), (True, "自動")):
                self.assertEqual(st.add_subtitles("f", "p", [clip], ([], []), "e", redo), {})
                self.assertEqual(burn.call_args.args[3][0].text, expected)

    def test_clip_lookup(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ("a.mp4", "a.sub.mp4", "a.srt", "b.partial.mp4"):
                (Path(d) / name).touch()
            clip = Path(d) / "a.mp4"
            self.assertEqual(st.find_clips([Path(d), clip.with_suffix(".srt"), Path(d) / "a.sub.mp4"]), [clip])

    def test_position_without_avatar(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "report.json").write_text('[{"file": "a.mp4", "avatar_crop": null}]')
            self.assertEqual([st.margin_for(Path(d) / n) for n in ("a.mp4", "b.mp4")],
                             [st.MARGIN_FULL_SCREEN, st.MARGIN_WITH_AVATAR])


if __name__ == "__main__":
    unittest.main()
