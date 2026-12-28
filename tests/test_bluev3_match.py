"""BlueV3's "Closer match": tuned once per voice, and the plain clone stays as it was and is there to
read with whenever a match can't be made.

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
    import stt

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


@unittest.skipIf(match is None, "needs the voice env")
class TranscribeTest(unittest.TestCase):
    """The Hebrew Whisper, told to write Hebrew, translates English speech; told to write English, it
    writes down what it hears, whichever language that is."""
    HEARD = {"he": {"he": "שלום לכם", "en": "שלום לכם."}, "en": {"he": "ערב טוב", "en": "Good evening"},
             "ar": {"he": "ערב", "en": "مساء الخير"}, "none": {"he": "", "en": ""}}

    def words(self, *spoken):
        whisper = mock.Mock(transcribe=lambda audio, language: self.HEARD[audio][language])
        with mock.patch.dict(sys.modules, stt=mock.Mock(SpeechToText=lambda device: whisper, resample_16k=lambda part, rate: part,
                                                        script_language=stt.script_language)):
            found = match.transcribe(list(spoken))
        whisper.unload.assert_called_once()
        return found

    def test_each_piece_in_the_language_it_is_spoken_in(self):
        self.assertEqual(self.words("he", "en"), [("שלום לכם", "he"), ("Good evening", "en")])

    def test_nothing_from_silence_or_a_language_bluev3_does_not_read(self):
        self.assertEqual(self.words("none", "ar"), [None, None])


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
        e.match_again, e.match_failed = {}, {}
        e.clone_pace, self.paces = {"he": 1.08, "en": 1.03}, []

        def style_from_payload(payload):
            self.paces.append(payload["speed_scale"])
            return payload["style_ttl"]

        e._style_from_payload = style_from_payload
        e._limit_peak, e.sample_rate = lambda audio: audio, 44100
        self.read = []

        def tts(text, style, cfg_scale, **_):
            self.read.append((style, cfg_scale))
            return np.zeros((1, 10), np.float32), None

        e.tts = mock.Mock(side_effect=tts, release={"model": "v3"})
        self.made = []

        def closer_style(path, text_ids, onnx_dir):
            self.made.append(path)
            return {"style_ttl": f"closer {len(self.made)}"}

        for patch in (mock.patch.object(engines.hebrew_phonemes, "load", lambda name, **_: name),
                      mock.patch.object(match, "closer_style", closer_style),
                      mock.patch.object(engines.OnDemand, "before_load", None)):
            patch.start()
            self.addCleanup(patch.stop)

    def fail_with(self, error):
        return mock.patch.object(match, "closer_style", mock.Mock(side_effect=error))

    def test_plain_voice_when_the_recording_cannot_be_matched(self):
        """No speech in it, or a language BlueV3 doesn't read: found out once, then remembered."""
        with self.fail_with(match.NothingToMatch("no speech")) as tried:
            self.engine.synthesize("שלום", "Dana", 1.0, match=True)
            self.engine.closer.clear()  # a restart
            self.engine.synthesize("שלום", "Dana", 1.0, match=True)
        self.assertEqual((self.read, tried.call_count), ([("plain", 4.0)] * 2, 1))

    def test_plain_voice_when_making_the_match_fails(self):
        """A full GPU or no internet: the reading goes on, and the match is tried again later."""
        with self.fail_with(RuntimeError("CUDA out of memory")) as tried:
            for _ in range(3):  # the sentences of one text
                self.engine.synthesize("שלום", "Dana", 1.0, match=True)
        self.assertEqual((self.read, tried.call_count), ([("plain", 4.0)] * 3, 1))
        self.assertFalse(self.recording.with_suffix(".bluev3-match.json").exists())
        later = self.engine.match_again["Dana"] + 1
        with mock.patch.object(engines.time, "monotonic", lambda: later):
            with self.fail_with(RuntimeError("still full")) as tried:
                for _ in range(3):
                    self.engine.synthesize("שלום", "Dana", 1.0, match=True)
            self.assertEqual(tried.call_count, 1)
        with mock.patch.object(engines.time, "monotonic", lambda: later + engines.BlueV3Engine.MATCH_RETRY_SECONDS + 1):
            self.engine.synthesize("שלום", "Dana", 1.0, match=True)
        self.assertEqual(self.read[-1], ("closer 1", 3.0))

    def note(self):
        return self.engine.reading_note("Dana", match=True)

    def test_a_reading_without_its_match_says_why(self):
        self.assertIsNone(self.note())
        with self.fail_with(RuntimeError("CUDA out of memory. Tried to allocate 494.00 MiB")):
            self.engine.synthesize("שלום", "Dana", 1.0, match=True)
        self.assertEqual(self.note(), {"kind": "match_failed", "voice": "Dana", "reason": "The GPU's memory is full."})
        self.assertIsNone(self.engine.reading_note("Dana", match=False))  # not asked for, so nothing went wrong
        self.assertIsNone(self.engine.reading_note("noa", match=True))
        self.engine.match_again.clear()  # the wait is over, and there is room now
        self.engine.synthesize("שלום", "Dana", 1.0, match=True)
        self.assertIsNone(self.note())

    def test_the_reason_says_how_much_memory_was_short(self):
        with self.fail_with(RuntimeError("CUDA out of memory")), \
                mock.patch.object(engines.OnDemand, "before_load", lambda engine: "It needs about 4.3 GB."):
            self.engine.synthesize("שלום", "Dana", 1.0, match=True)
        self.assertEqual(self.note()["reason"], "It needs about 4.3 GB.")

    def test_a_deleted_voice_leaves_no_reason(self):
        with self.fail_with(RuntimeError("no internet")):
            self.engine.synthesize("שלום", "Dana", 1.0, match=True)
        self.engine.remove_voice("Dana")
        self.assertIsNone(self.note())

    def test_room_is_given_back_whether_the_match_worked_or_not(self):
        given = []
        with mock.patch.object(engines.OnDemand, "after_match", given.append):
            with self.fail_with(RuntimeError("CUDA out of memory")):
                self.engine.synthesize("שלום", "Dana", 1.0, match=True)
            self.engine.match_again.clear()
            self.engine.synthesize("שלום", "Dana", 1.0, match=True)
        self.assertEqual(given, [self.engine] * 2)

    def test_voice_deleted_while_its_match_fails(self):
        def delete_and_fail(*_):
            self.engine.remove_voice("Dana")
            self.recording.unlink()
            raise RuntimeError("CUDA out of memory")

        with self.fail_with(delete_and_fail), self.assertRaisesRegex(ValueError, "deleted or re-recorded"):
            self.engine.synthesize("שלום", "Dana", 1.0, match=True)

    def test_a_new_recording_is_tried_at_once(self):
        with self.fail_with(RuntimeError("CUDA out of memory")):
            self.engine.synthesize("שלום", "Dana", 1.0, match=True)
        self.engine.remove_voice("Dana")
        self.engine.voices["Dana"], self.engine.recordings["Dana"] = "plain", self.recording
        self.engine.synthesize("שלום", "Dana", 1.0, match=True)
        self.assertEqual(self.read[-1][0], "closer 1")

    def test_a_closer_voice_has_the_pace_of_the_plain_one(self):
        self.engine.synthesize("שלום", "Dana", 1.0, match=True)
        self.engine.closer.clear()  # a restart: from the file, which may be older than the pace
        self.engine.synthesize("שלום", "Dana", 1.0, match=True)
        self.assertEqual(self.paces, [self.engine.clone_pace] * 2)

    def test_only_when_asked_for(self):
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
            return {"style_ttl": "of the old recording"}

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
            self.assertIs(engines.clean_options(engines.bluev3_options(), {})["match"], True)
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
