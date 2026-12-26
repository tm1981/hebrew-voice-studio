"""BlueV3's "Closer match": off by default, tuned once per voice, and the plain clone stays as it was.

Run from the project folder: python -m unittest discover tests
"""
import json
import os
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import model_files

try:
    import blue_onnx  # noqa: F401
    import torch
except ImportError:  # an env without the app's packages
    match = engines = None
else:
    import bluev3_match as match
    import engines

RATE = 48000


@unittest.skipIf(match is None, "needs the voice env")
class PiecesTest(unittest.TestCase):
    def speech(self, seconds, *pauses):
        audio = 0.3 * np.sin(np.arange(int(RATE * seconds)) / 20).astype(np.float32)
        for start, end in pauses:
            audio[int(start * RATE):int(end * RATE)] = 0
        return audio

    def test_cut_at_the_longest_pause_in_reach(self):
        cuts = match.pieces(self.speech(14, (5, 5.3), (7, 7.8)), RATE)
        self.assertEqual(len(cuts), 2)
        self.assertAlmostEqual(cuts[0][1], 7.4, delta=0.05)
        self.assertEqual(cuts[0][1], cuts[1][0])

    def test_no_piece_is_longer_than_the_model_reads(self):
        cuts = match.pieces(self.speech(40), RATE)
        self.assertLessEqual(max(end - start for start, end in cuts), match.PIECE_SECONDS + 0.01)
        self.assertAlmostEqual(cuts[-1][1], 40, delta=0.05)

    def test_short_recording_is_one_piece(self):
        self.assertEqual(len(match.pieces(self.speech(6, (3, 3.5)), RATE)), 1)


@unittest.skipIf(match is None, "needs the voice env")
class TuneTest(unittest.TestCase):
    def test_moves_towards_the_recording_but_not_all_the_way(self):
        start, target = torch.zeros(1, 50, 256), torch.full((1, 50, 256), 0.5)
        tuned = match.tune(lambda style, step: (style - target).abs().mean(), start)
        self.assertGreater(float(tuned.mean()), 0.05)
        self.assertLess(float(tuned.mean()), 0.5)
        self.assertFalse(tuned.requires_grad)
        self.assertEqual(float(start.abs().max()), 0)  # the plain clone's style isn't changed

    def test_same_recording_gives_the_same_voice(self):
        def loss(style, step):
            return (style - torch.rand(1, 50, 256, generator=step)).abs().mean()

        first, second = (match.tune(loss, torch.zeros(1, 50, 256)) for _ in range(2))
        self.assertTrue(torch.equal(first, second))


@unittest.skipIf(engines is None, "needs the voice env")
class EngineTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.recording = Path(folder.name) / "Dana.wav"
        self.recording.write_bytes(b"recording")
        self.engine = e = engines.BlueV3Engine.__new__(engines.BlueV3Engine)  # without loading the model
        e.lock, e.match_lock = threading.Lock(), threading.Lock()
        e.voices, e.closer, e.recordings = {"noa": "noa", "Dana": "plain"}, {}, {"Dana": self.recording}
        e._style_from_payload = lambda payload: payload["style"]
        e._limit_peak = lambda audio: audio
        self.read = []

        def tts(text, style, cfg_scale, **_):
            self.read.append((style, cfg_scale))
            return np.zeros((1, 10), np.float32), None

        e.tts = mock.Mock(side_effect=tts, release={"model": "v3"})
        self.made = []

        def closer_style(path, text_ids, onnx_dir):
            self.made.append(path)
            return {"style": f"closer {len(self.made)}"}

        for patch in (mock.patch.object(engines.hebrew_phonemes, "load", lambda name: name),
                      mock.patch.object(match, "closer_style", closer_style),
                      mock.patch.object(engines.OnDemand, "before_load", None)):
            patch.start()
            self.addCleanup(patch.stop)

    def test_off_by_default_and_reads_as_before(self):
        self.engine.synthesize("שלום", "Dana", 1.0)
        self.assertEqual((self.read, self.made), ([("plain", 4.0)], []))

    def test_closer_voice_is_made_once_and_read_with_less_guidance(self):
        for _ in range(2):
            self.engine.synthesize("שלום", "Dana", 1.0, match=True)
        self.assertEqual((self.read, len(self.made)), ([("closer 1", 3.0)] * 2, 1))

    def test_plain_clone_is_still_there_afterwards(self):
        self.engine.synthesize("שלום", "Dana", 1.0, match=True)
        self.engine.synthesize("שלום", "Dana", 1.0)
        self.assertEqual(self.read[-1], ("plain", 4.0))

    def test_built_in_voices_ignore_it(self):
        self.engine.synthesize("שלום", "noa", 1.0, match=True)
        self.assertEqual((self.read, self.made), ([("noa", 4.0)], []))

    def test_kept_on_disk_until_the_recording_changes(self):
        self.engine.synthesize("שלום", "Dana", 1.0, match=True)
        self.engine.closer.clear()  # a restart
        self.engine.synthesize("שלום", "Dana", 1.0, match=True)
        self.assertEqual(len(self.made), 1)
        cache = self.recording.with_suffix(".bluev3-match.json")
        later = cache.stat().st_mtime + 10
        os.utime(self.recording, (later, later))
        self.engine.closer.clear()
        self.engine.synthesize("שלום", "Dana", 1.0, match=True)
        self.assertEqual((self.read[-1][0], len(self.made)), ("closer 2", 2))

    def test_recording_replaced_while_the_voice_is_tuned(self):
        def replace():
            later = self.recording.stat().st_mtime + 10
            os.utime(self.recording, (later, later))

        self.assert_thrown_away_after(replace)
        self.engine.synthesize("שלום", "Dana", 1.0, match=True)
        self.assertEqual(self.read[-1][0], "closer 1")

    def test_voice_deleted_while_it_is_tuned(self):
        def delete():  # as the server does: the engine first, then the files
            self.engine.remove_voice("Dana")
            self.recording.unlink()

        self.assert_thrown_away_after(delete)

    def test_voice_deleted_just_before_it_is_tuned(self):
        self.engine.remove_voice("Dana")
        with self.assertRaisesRegex(ValueError, "deleted or re-recorded"):
            self.engine._closer("Dana")

    def assert_thrown_away_after(self, change):
        """Nothing of a voice may be kept, on disk or in memory, once its recording is gone."""
        def changed_meanwhile(path, text_ids, onnx_dir):
            change()
            return {"style": "of the old recording"}

        with mock.patch.object(match, "closer_style", changed_meanwhile), \
                self.assertRaisesRegex(ValueError, "deleted or re-recorded"):
            self.engine.synthesize("שלום", "Dana", 1.0, match=True)
        self.assertEqual((self.read, self.engine.closer), ([], {}))
        self.assertFalse(self.recording.with_suffix(".bluev3-match.json").exists())

    def test_made_again_when_the_method_changes(self):
        self.engine.synthesize("שלום", "Dana", 1.0, match=True)
        cache = self.recording.with_suffix(".bluev3-match.json")
        cache.write_text(json.dumps({**json.loads(cache.read_text(encoding="utf-8")), "match": 0}), encoding="utf-8")
        self.engine.closer.clear()
        self.engine.synthesize("שלום", "Dana", 1.0, match=True)
        self.assertEqual(len(self.made), 2)

    def test_a_replaced_or_deleted_voice_loses_its_closer_one(self):
        self.engine.closer["Dana"] = 1, "closer"
        self.engine.remove_voice("Dana")
        self.assertEqual((self.engine.closer, self.engine.recordings), ({}, {}))

    def test_makes_room_on_the_gpu_first(self):
        asked = []
        with mock.patch.object(engines.OnDemand, "before_load", asked.append):
            self.engine.synthesize("שלום", "Dana", 1.0, match=True)
            self.engine.synthesize("שלום", "Dana", 1.0, match=True)
        self.assertEqual(asked, [self.engine])


@unittest.skipIf(engines is None, "needs the voice env")
class SettingTest(unittest.TestCase):
    def test_switch_needs_an_nvidia_gpu(self):
        with mock.patch.object(torch.cuda, "is_available", lambda: True):
            self.assertIs(engines.clean_options(engines.bluev3_options(), {})["match"], False)
        with mock.patch.object(torch.cuda, "is_available", lambda: False):
            self.assertNotIn("match", engines.clean_options(engines.bluev3_options(), {"match": True}))

    def test_download_is_a_fixed_version(self):
        _, repo, files, _ = model_files.SOURCES["bluev3-torch"]
        self.assertRegex(repo, r"@[0-9a-f]{40}$")
        self.assertTrue(files)


CHECKPOINT = match and model_files.MODELS_DIR / match.CHECKPOINT
GRAPHS = model_files.MODELS_DIR / "bluev3" / "onnx"


@unittest.skipUnless(CHECKPOINT and CHECKPOINT.exists() and GRAPHS.exists(), "needs BlueV3's downloaded weights")
class NetTest(unittest.TestCase):
    """The PyTorch copy that is tuned against is the model that then reads: same numbers as its ONNX files."""

    def test_same_output_as_the_onnx_files(self):
        import onnxruntime as ort

        rng = np.random.default_rng(0)
        ids = rng.integers(20, 90, (1, 40))
        style, latent = (rng.normal(0, 0.1, (1, 50, 256)).astype(np.float32), rng.normal(0, 1, (1, 144, 60)).astype(np.float32))
        text_mask, latent_mask = np.ones((1, 1, 40), np.float32), np.ones((1, 1, 60), np.float32)
        graph = {n: ort.InferenceSession(str(GRAPHS / f"{n}.onnx"), providers=["CPUExecutionProvider"])
                 for n in ("text_encoder", "vector_estimator")}
        words = graph["text_encoder"].run(None, {"text_ids": ids, "style_ttl": style, "text_mask": text_mask})[0]
        after = graph["vector_estimator"].run(None, {
            "noisy_latent": latent, "text_emb": words, "style_ttl": style, "text_mask": text_mask, "latent_mask": latent_mask,
            "current_step": np.float32([3]), "total_step": np.float32([8]), "cfg_scale": np.float32([1])})[0]
        net = match.load_net("cpu")
        with torch.inference_mode():
            as_torch = [torch.from_numpy(a) for a in (ids, style, text_mask, latent, latent_mask)]
            ids, style, text_mask, latent, latent_mask = as_torch
            mine = net.text_encoder(ids, style, text_mask)
            flow = net.flow(latent, mine, style, latent_mask, text_mask, torch.tensor([3 / 8]))
        np.testing.assert_allclose(mine.numpy(), words, atol=1e-3)
        np.testing.assert_allclose((latent + flow / 8).numpy(), after, atol=1e-3)


if __name__ == "__main__":
    unittest.main()
