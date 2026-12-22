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
import highlight_scoring as hs
import pipeline_main as pm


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
            with mock.patch.object(pm.subprocess, "run", fake), \
                    mock.patch.object(pm, "probe_duration", return_value=duration):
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


if __name__ == "__main__":
    unittest.main()
