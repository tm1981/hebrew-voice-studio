"""Pokka reads Levantine Arabic: each sentence in its language, never running on, and on the GPU
only while there is room for it.

Run from the project folder: python -m unittest discover tests
"""
import contextlib
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import engines  # noqa: E402

RATE = 24000


class FakePokka:
    """Gives readings of the lengths it was told, and remembers what it was asked."""

    def __init__(self, *seconds):
        self.seconds, self.calls, self.encoded = list(seconds), [], 0

    def generate(self, text, lang, **settings):
        self.calls.append({"text": text, "lang": lang, **settings})
        seconds = self.seconds.pop(0) if len(self.seconds) > 1 else self.seconds[0]
        return np.full(int(seconds * RATE), 0.1, np.float32), {}

    def encode_voice(self, audio, **_):
        self.encoded += 1
        return np.ones((3, 32), np.float32)


def engine(*seconds):
    pokka = engines.PokkaEngine.__new__(engines.PokkaEngine)
    pokka.tts, pokka.lock, pokka.voices = FakePokka(*seconds), threading.RLock(), {"female": "ar"}
    pokka.gpu_tts, pokka.folder = None, Path("pokka-q8")
    return pokka


def gpu_machine(on_gpu, room=None, available=True):
    """A machine where loading Pokka on the GPU gives on_gpu (or raises it); room: what
    before_load says, None when it fits."""
    def from_pretrained(folder, backend):
        assert backend == "cuda"
        if isinstance(on_gpu, Exception):
            raise on_gpu
        return on_gpu

    package = types.SimpleNamespace(PokkaTTS=types.SimpleNamespace(from_pretrained=from_pretrained))
    patches = [mock.patch.dict(sys.modules, {"pokka": package}),
               mock.patch.object(engines.gpu, "device", return_value="cuda" if available else "cpu"),
               mock.patch.object(engines.OnDemand, "before_load", staticmethod(lambda _: room))]
    stack = contextlib.ExitStack()
    for patch in patches:
        stack.enter_context(patch)
    return stack


class PokkaGpuTest(unittest.TestCase):
    TEXT = "كيف الحال اليوم؟"

    def test_reads_on_the_gpu_when_there_is_room(self):
        pokka, fast = engine(1.0), FakePokka(1.0)
        with gpu_machine(fast):
            pokka.synthesize(self.TEXT, "female", 1.0)
        self.assertEqual((len(fast.calls), len(pokka.tts.calls)), (1, 0))
        self.assertTrue(pokka.loaded)
        self.assertGreater(pokka.last_used, 0)

    def test_reads_on_the_cpu_when_the_gpu_is_full(self):
        pokka, fast = engine(1.0), FakePokka(1.0)
        with gpu_machine(fast, room="It needs about 1.1 GB of GPU memory and 0.2 GB is free."):
            pokka.synthesize(self.TEXT, "female", 1.0)
        self.assertEqual((len(fast.calls), len(pokka.tts.calls)), (0, 1))
        self.assertFalse(pokka.loaded)

    def test_reads_on_the_cpu_without_an_nvidia_gpu(self):
        pokka, fast = engine(1.0), FakePokka(1.0)
        with gpu_machine(fast, available=False):
            pokka.synthesize(self.TEXT, "female", 1.0)
        self.assertEqual((len(fast.calls), len(pokka.tts.calls)), (0, 1))

    def test_reads_on_the_cpu_when_the_gpu_load_fails(self):
        pokka = engine(1.0)
        with gpu_machine(RuntimeError("no CUDA")):
            audio = pokka.synthesize(self.TEXT, "female", 1.0)
        self.assertEqual((len(pokka.tts.calls), len(audio)), (1, RATE))

    def test_a_reading_that_fails_on_the_gpu_is_made_on_the_cpu(self):
        """Another program can fill the memory after Pokka loaded."""
        pokka, fast = engine(1.0), FakePokka(1.0)
        fast.generate = mock.Mock(side_effect=RuntimeError("out of memory"))
        with gpu_machine(fast):
            audio = pokka.synthesize(self.TEXT, "female", 1.0)
        self.assertEqual((len(pokka.tts.calls), len(audio)), (1, RATE))
        self.assertFalse(pokka.loaded)

    def test_unloading_leaves_the_cpu_one(self):
        pokka = engine(1.0)
        with gpu_machine(FakePokka(1.0)):
            pokka.synthesize(self.TEXT, "female", 1.0)
        self.assertTrue(pokka.unload())
        self.assertIsNone(pokka.gpu_tts)
        with gpu_machine(FakePokka(1.0), room="full"):
            pokka.synthesize(self.TEXT, "female", 1.0)
        self.assertEqual(len(pokka.tts.calls), 1)

    def test_hebrew_is_refused_without_trying_the_cpu(self):
        pokka = engine(1.0)
        with gpu_machine(FakePokka(1.0)), self.assertRaisesRegex(ValueError, "Hebrew"):
            pokka.synthesize("שלום לכולם", "female", 1.0)
        self.assertTrue(pokka.loaded)


class PokkaTest(unittest.TestCase):
    def test_arabic_is_read_as_levantine(self):
        pokka = engine(2.0)
        pokka.synthesize("بعتلك رسالة على WhatsApp، شفتها؟", "female", 1.0)
        self.assertEqual((pokka.tts.calls[0]["lang"], pokka.tts.calls[0]["variety"]), ("ar", "ar-LEV"))

    def test_another_dialect(self):
        pokka = engine(1.0)
        pokka.synthesize("كيف الحال اليوم؟", "female", 1.0, dialect="egyptian")
        self.assertEqual(pokka.tts.calls[0]["variety"], "ar-EG")

    def test_english_sentence_is_read_as_english(self):
        pokka = engine(1.0)
        pokka.synthesize("Good morning to you.", "female", 1.0)
        self.assertEqual(pokka.tts.calls[0]["lang"], "en")

    def test_hebrew_is_refused_with_a_reason(self):
        with self.assertRaisesRegex(ValueError, "Hebrew"):
            engine(1.0).synthesize("שלום לכולם", "female", 1.0)

    def test_a_reading_that_runs_on_is_read_again(self):
        """One word came out as 2 to 3 seconds of babble in 5 of 8 readings."""
        pokka = engine(3.2, 0.7)
        audio = pokka.synthesize("مرحبا", "female", 1.0, seed=5)
        self.assertEqual([call["seed"] for call in pokka.tts.calls], [5, 6])
        self.assertAlmostEqual(len(audio) / RATE, 0.7, delta=0.05)

    def test_when_every_try_runs_on_the_shortest_is_kept(self):
        pokka = engine(3.2, 2.0, 3.0)
        audio = pokka.synthesize("مرحبا", "female", 1.0)
        self.assertEqual(len(pokka.tts.calls), pokka.TRIES)
        self.assertAlmostEqual(len(audio) / RATE, 2.0, delta=0.05)

    def test_leaves_room_for_the_longest_good_readings(self):
        for text, longest in (("صباح الخير", 1.4), ("مرحبا، كيفك اليوم؟ شو أخبارك وأخبار العيلة؟", 3.3)):
            self.assertGreater(engines.PokkaEngine.max_seconds(text), longest)

    def test_speed(self):
        pokka = engine(2.0)
        self.assertAlmostEqual(len(pokka.synthesize("كيف الحال اليوم يا صديقي؟", "female", 2.0)) / RATE, 1.0, delta=0.15)

    def test_saved_voices_are_there_from_the_start(self):
        package = types.SimpleNamespace(PokkaTTS=types.SimpleNamespace(from_pretrained=lambda *_, **__: FakePokka(1.0)))
        with mock.patch.dict(sys.modules, {"pokka": package}), \
                mock.patch.object(engines, "ensure_model", return_value=Path("models/pokka/pokka-q8/model.safetensors")), \
                mock.patch.object(engines, "load_custom_voices") as load:
            pokka = engines.PokkaEngine()
        load.assert_called_once_with(pokka)

    def test_a_voice_is_prepared_once(self):
        pokka = engine(1.0)
        with tempfile.TemporaryDirectory() as folder:
            recording = Path(folder) / "me.wav"
            recording.touch()
            pokka.add_voice("me", recording)
            pokka.voices.pop("me")
            pokka.add_voice("me", recording)
        self.assertEqual(pokka.tts.encoded, 1)
        self.assertEqual(pokka.voices["me"].shape, (3, 32))


if __name__ == "__main__":
    unittest.main()
