"""Replica Harf SY worker: Syrian and Levantine Arabic (conda env 'omnivoice').

Harf (tokenaii/Replica-Harf-SY) is OmniVoice trained further on Levantine speech, so it runs on
OmniVoice's worker with its own weights. It won a blind test of 6 Levantine sentences in a cloned
voice: 5 sounded like good Levantine, against 3 for Pokka and 1 for Chatterbox. It reads English
too, but Hebrew only sometimes: one of two test sentences came out as nonsense.

A voice's recording can be in Arabic here, which the Hebrew Whisper would write down wrong, so
OpenAI's Whisper hears it first and the Hebrew one is used only if the speech is Hebrew.
"""
import re
from unittest import mock

import omnivoice_worker
from omnivoice_worker import DEVICE, DTYPE, OmniVoiceBackend, hear
from worker_common import serve

MODEL, MODEL_REVISION = "tokenaii/Replica-Harf-SY", "e83b1b97da442243191673a649d4208652663c5e"
ASR_MODEL, ASR_REVISION = "openai/whisper-large-v3-turbo", "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"  # as stt.py
ENDED = re.compile(r"[.!?؟…][\"'»”)\]]*$")
ARABIC, HEBREW = re.compile("[ء-ي]"), re.compile("[א-ת]")


class HarfBackend(OmniVoiceBackend):
    designed = {"female": ("female, young adult", 1234), "male": ("male, low pitch", 4321)}
    cache_suffix = ".harf.pt"
    warm_up = "مرحبا، كيفك اليوم؟"

    def _load_model(self):
        from huggingface_hub import snapshot_download
        from omnivoice.models import omnivoice

        print("Loading Replica Harf SY...", flush=True)
        # Harf's repository has no audio tokenizer. OmniVoice's own has the same one, at a fixed
        # version, where the package would download another copy at its latest version.
        tokenizer = snapshot_download("k2-fsa/OmniVoice", revision=omnivoice_worker.MODEL_REVISION,
                                      allow_patterns=["audio_tokenizer/*"])
        weights = snapshot_download(MODEL, revision=MODEL_REVISION)
        paths = {weights: weights, "eustlb/higgs-audio-v2-tokenizer": f"{tokenizer}/audio_tokenizer"}
        with mock.patch.object(omnivoice, "_resolve_model_path", paths.__getitem__):
            return omnivoice.OmniVoice.from_pretrained(weights, device_map=DEVICE, dtype=DTYPE)

    def language(self, text: str) -> str:
        if ARABIC.search(text):
            return "levantine arabic"
        return "he" if HEBREW.search(text) else "en"

    def _transcribe(self, audio, sr: int):
        phrases = hear(audio, sr, ASR_MODEL, ASR_REVISION, None)
        if HEBREW.search(" ".join(p[2] for p in phrases)):
            return super()._transcribe(audio, sr)
        return phrases

    @staticmethod
    def finish(text: str) -> str:
        """Harf speaks up to the last moment of a text with no final mark, so its last sound was cut in 22
        of 50 readings. With a full stop: 2 of 50. (More steps don't help; OmniVoice in Hebrew is fine.)"""
        text = text.rstrip(" \t\n,،;؛:")
        return text if ENDED.search(text) else text + "."

    def synthesize(self, text: str, voice: str, speed: float, steps=16, **options):
        text = self.finish(text)
        return super().synthesize(text, voice, speed, steps=steps, **options)


if __name__ == "__main__":
    serve(HarfBackend(), "Replica Harf SY worker")
