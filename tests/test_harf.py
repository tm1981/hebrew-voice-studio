"""Replica Harf SY: Levantine Arabic on OmniVoice's code, with its own model, voices and transcripts.

Run from the project folder: python -m unittest discover tests
"""
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "workers")]
import engines  # noqa: E402

try:
    import torch  # noqa: F401
except ImportError:  # an env without the worker's packages
    worker = omnivoice_worker = None
else:
    import harf_worker as worker
    import omnivoice_worker


@unittest.skipIf(worker is None, "needs torch")
class HarfWorkerTest(unittest.TestCase):
    def setUp(self):
        self.backend = worker.HarfBackend()

    def test_language_of_a_sentence(self):
        self.assertEqual(self.backend.language("شو أخبارك؟"), "levantine arabic")
        self.assertEqual(self.backend.language("بعتلك رسالة على WhatsApp Business"), "levantine arabic")
        self.assertEqual(self.backend.language("Good morning."), "en")
        self.assertEqual(self.backend.language("בוקר טוב"), "he")

    def test_omnivoice_still_reads_as_hebrew(self):
        self.assertEqual(omnivoice_worker.OmniVoiceBackend().language("Good morning."), "he")

    def test_text_without_a_final_mark_gets_a_full_stop(self):
        """Without one, 22 of 50 readings were still speaking when the audio ended."""
        for text, read in (("وين رايح اليوم", "وين رايح اليوم."), ("إذا بدك تجي معنا، ", "إذا بدك تجي معنا."),
                           ("كيفك اليوم؟", "كيفك اليوم؟"), ("Good morning!", "Good morning!"),
                           ('قال: "وين رايح؟"', 'قال: "وين رايح؟"'), ("tamer (Mansour)", "tamer (Mansour).")):
            with self.subTest(text=text), mock.patch.object(omnivoice_worker.OmniVoiceBackend, "synthesize") as synthesize:
                self.backend.synthesize(text, "female", 1.0)
                self.assertEqual(synthesize.call_args.args[0], read)

    def test_voices_are_kept_apart_from_omnivoice(self):
        """An Arabic recording's transcript differs between the two, so they can't share a cache."""
        self.assertNotEqual(self.backend.cache_suffix, omnivoice_worker.OmniVoiceBackend.cache_suffix)

    def transcribe(self, heard):
        hebrew = [(0.0, 1.0, "from the Hebrew Whisper")]
        with mock.patch.object(worker, "hear", return_value=heard), \
                mock.patch.object(omnivoice_worker, "hear", return_value=hebrew):
            return self.backend._transcribe(np.zeros(24000, np.float32), 24000)

    def test_hebrew_recording_uses_the_hebrew_whisper(self):
        self.assertEqual(self.transcribe([(0.0, 1.0, "שלום")]), [(0.0, 1.0, "from the Hebrew Whisper")])

    def test_arabic_recording_keeps_its_arabic_words(self):
        self.assertEqual(self.transcribe([(0.0, 1.0, "مرحبا")]), [(0.0, 1.0, "مرحبا")])

    def test_preparing_a_voice_gives_its_memory_back(self):
        """Encoding a recording left 3.6 GB reserved on the GPU for as long as the engine was loaded."""
        order = []
        prompt = types.SimpleNamespace(ref_audio_tokens=torch.zeros(1), ref_text="x", ref_rms=0.1)
        package = types.SimpleNamespace(VoiceClonePrompt=lambda **data: types.SimpleNamespace(**data))
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.dict(sys.modules, {"omnivoice": package, "omnivoice.models": package, "omnivoice.models.omnivoice": package}), \
                mock.patch.object(self.backend, "_clone_prompt", side_effect=lambda path: order.append("encode") or prompt), \
                mock.patch.object(omnivoice_worker.gpu, "empty_cache", side_effect=lambda: order.append("free")):
            recording = Path(folder) / "me.wav"
            recording.touch()
            self.backend.add_voice("me", recording)
        self.assertEqual(order, ["encode", "free"])


class HarfEngineTest(unittest.TestCase):
    def test_is_marked_as_arabic_first(self):
        info = engines.WORKER_INFO["harf"]
        with mock.patch.object(engines.RemoteEngine, "_python", return_value=ROOT):
            harf = engines.RemoteEngine("harf", "Harf", "omnivoice", "harf_worker.py", 1, 1, info)
            omnivoice = engines.RemoteEngine("omnivoice", "OmniVoice", "omnivoice", "x.py", 1, 1, info)
        self.assertTrue(harf.arabic_first)
        self.assertEqual(harf.readings_version, 2)  # the readings with cut endings aren't played again
        self.assertFalse(omnivoice.arabic_first)
        self.assertLessEqual({"female", "male"}, set(harf.voices))

    def test_every_worker_has_its_own_port(self):
        offsets = [w[4] for w in engines.WORKERS]
        self.assertEqual(len(offsets), len(set(offsets)))
        self.assertIn("harf", [w[0] for w in engines.WORKERS])


if __name__ == "__main__":
    unittest.main()
