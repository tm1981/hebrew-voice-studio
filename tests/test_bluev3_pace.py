"""BlueV3's pace: a recorded voice reads as fast as the built-in ones, and sentences don't end in long silence.

Run from the project folder: python -m unittest discover tests
"""
import json
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from blue_onnx.style import style_from_payload

    import engines
except ImportError:  # an env without the app's packages
    engines = None

RATE = 44100


def sound(*parts):
    """parts: (seconds, loudness)"""
    return np.concatenate([loud * np.sin(np.arange(int(RATE * s)) / 20) for s, loud in parts]).astype(np.float32)


@unittest.skipIf(engines is None, "needs the voice env")
class EdgeSilenceTest(unittest.TestCase):
    def seconds(self, *parts):
        return len(engines.shorten_edges(sound(*parts), RATE, 0.1)) / RATE

    def test_long_silence_is_cut_to_what_is_kept(self):
        self.assertAlmostEqual(self.seconds((0.3, 0), (1, 0.5), (0.6, 0)), 1.2, delta=0.02)

    def test_short_silence_is_not_added_to(self):
        self.assertAlmostEqual(self.seconds((0.04, 0), (1, 0.5), (0.05, 0)), 1.09, delta=0.001)

    def test_a_soft_last_sound_and_pauses_inside_stay(self):
        self.assertAlmostEqual(self.seconds((1, 0.5), (0.4, 0), (1, 0.5), (0.2, 0.005), (0.5, 0)), 2.7, delta=0.02)

    def test_silence_alone_and_no_sound_at_all(self):
        self.assertEqual(self.seconds((0.5, 0)), 0.5)
        self.assertEqual(len(engines.shorten_edges(np.zeros(0, np.float32), RATE, 0.1)), 0)


@unittest.skipIf(engines is None, "needs the voice env")
class PaceTest(unittest.TestCase):
    def setUp(self):
        self.engine = e = engines.BlueV3Engine.__new__(engines.BlueV3Engine)  # without loading the model
        e.lock, e.sample_rate = threading.Lock(), RATE
        e.voices, e.recordings = {"noa": "noa"}, {}
        e._limit_peak = lambda audio: audio
        self.speeds = []

        def tts(text, speed, **_):
            self.speeds.append(speed)
            return sound((0.2, 0), (1, 0.5), (0.5, 0))[None], None

        e.tts = mock.Mock(side_effect=tts)
        patch = mock.patch.object(engines.hebrew_phonemes, "load", lambda name, **_: name)
        patch.start()
        self.addCleanup(patch.stop)

    def test_hebrew_is_read_faster_than_the_models_own_pace(self):
        self.engine.synthesize("שלום", "noa", 1.0)
        self.engine.synthesize("שלום", "noa", 1.5)
        self.engine.synthesize("Hello", "noa", 1.5, language="en")
        self.assertEqual(self.speeds, [engines.BlueV3Engine.HEBREW_PACE, 1.5 * engines.BlueV3Engine.HEBREW_PACE, 1.5])

    def test_the_pace_is_between_the_two_the_owner_tried(self):
        """1.05 was "a bit slow" (6 of 6 texts, 2026-12-27); 1.2 on top of the clones' correction "a bit fast"."""
        self.assertTrue(1.05 < engines.BlueV3Engine.HEBREW_PACE < 1.2)

    def test_a_reading_has_short_silence_at_its_ends(self):
        self.assertAlmostEqual(len(self.engine.synthesize("שלום", "noa", 1.0)) / RATE, 1.2, delta=0.02)

    def test_a_recorded_voice_gets_the_pace_of_the_built_in_ones(self):
        """The bundle's voices each carry a correction ("speed_scale"); a voice made from a recording has none."""
        self.engine.voices = {name: types.SimpleNamespace(speed_scale=[{"he": he, "en": 1.0}]) for name, he in (("a", 1.06), ("b", 1.1))}
        self.engine.clone_pace = self.engine._built_in_pace()
        with tempfile.TemporaryDirectory() as folder:
            recording = Path(folder) / "Dana.wav"
            recording.write_bytes(b"recording")
            style = {"data": [0.0], "dims": [1]}
            cache = recording.with_suffix(".bluev3.json")
            cache.write_text(json.dumps({"style_ttl": style, "style_dp": style}), encoding="utf-8")
            self.engine._style_from_payload = style_from_payload
            self.engine.add_voice("Dana", recording)
        pace = self.engine.voices["Dana"].speed_scale[0]
        self.assertAlmostEqual(pace["he"], 1.08)
        self.assertAlmostEqual(pace["en"], 1.0)


@unittest.skipIf(engines is None, "needs the voice env")
class OlderReadingsTest(unittest.TestCase):
    def test_a_changed_engine_does_not_replay_its_older_readings(self):
        self.assertEqual(engines.readings_versions(["bluev3", "lightblue", "gone"], {"bluev3": engines.BlueV3Engine, "lightblue": engines.LightBlueEngine}),
                         {"bluev3": 6})

    def test_other_engines_keep_theirs(self):
        self.assertEqual(engines.readings_versions(["lightblue"], {"lightblue": engines.LightBlueEngine}), {})

    def test_old_readings_of_years_are_not_played_again(self):
        """VoXtream3 paused inside years before its version 2."""
        info = {"sample_rate": 24000, "native_speed": True, "custom_voices": False, "builtin_voices": []}
        with mock.patch.object(engines.RemoteEngine, "_python", lambda self: Path(sys.executable)):
            workers = {name: engines.RemoteEngine(name, name, name, "x.py", 1, 1, info) for name in ("voxtream3", "qwen")}
        self.assertEqual(engines.readings_versions(["voxtream3", "qwen"], workers), {"voxtream3": 2})


if __name__ == "__main__":
    unittest.main()
