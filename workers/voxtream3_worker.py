"""VoXtream3 worker (env 'voxtream3').

herimor/voxtream3 (CC BY-NC 4.0): a small streaming model that reads 80 languages, Hebrew and
Arabic among them, in the voice of a recording. It only clones: every voice is a recording in
voices/. The library turns the text into phonemes itself: CATT's vowel marks and espeak-ng for
Arabic, espeak-ng for English. For Hebrew it has ReNikud, which is replaced here by the app's
pronunciation models (hebrew_phonemes.py): on MILIM-Bench ReNikud reads 55% of the sentences right,
RenikudPlus 72%, and it can't read acronyms (3% against 75%).

Measured on an RTX 5090: about 8x real time in the app, about 2.4 GB of GPU memory.

The recording decides how it sounds, noise included:
- "clean" runs Sidon, the library's prompt enhancer, on it first. It has to come before the cut
  below: the library's own enhance_prompt cleans after it and leaves a made-up sound at the end, and
  28 of 69 readings went wrong.
- It is cut to about 10 seconds, on a pause. The library cuts at 20 seconds wherever that falls, and
  with a word cut in half there, readings started with a piece of it.
With both, and temperature 0.7 instead of 0.9: estimated naturalness (UTMOS) 2.85 -> 3.47, wrong
readings 11 -> 5 of 138, with three voices. In a blind test the user marked it good in 9 of 9
sentences, the earlier version in 5.

Readings were sped up by 15% before; that alone cost 0.1 of naturalness, and the pace is now left as
it comes (about 10 letters a second). The library can be given a speaking rate, but follows it
loosely and misreads more.

A year is given to it as one word (join_years), because it paused between the words of one.
"""
import functools
import os
import re
import secrets
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("NO_TORCH_COMPILE", "1")  # moshi's: it needs Triton, which Windows doesn't have
import espeakng_loader  # noqa: E402

os.environ.setdefault("ESPEAK_LIBRARY", str(espeakng_loader.get_library_path()))
os.environ.setdefault("ESPEAK_DATA_PATH", str(espeakng_loader.get_data_path()))

import huggingface_hub  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import hebrew_phonemes  # noqa: E402
from speed import change_speed  # noqa: E402
from voxtream_worker import trim_silence  # noqa: E402
from worker_common import serve  # noqa: E402

# The versions the app was tested with: a repository's latest one can change under the app.
REVISIONS = {
    "herimor/voxtream3": "85b52c66842b2b6547455be1c258a25d306b09b4",
    "kyutai/moshiko-pytorch-bf16": "2bfc9ae6e89079a5cc7ed2a68436010d91a3d289",  # the audio codec
    "sarulab-speech/sidon-v0.1": "b3b02d8bbd55fdbc410e6e46e76ef95ace4fbf52",  # cleans recordings
}
SPEAKER_ENCODER = "PalabraAI/redimnet2:c5bbe0b76e37df698c403f8844e41304ceab6307"  # GitHub, through torch.hub
PROMPT_SECONDS = 10  # of a recording, plus the silence after it
CLEAN_SECONDS = 40   # of a recording that are cleaned, to have a pause to cut at
TEMPERATURE = 0.7
MIN_PACE, MIN_LETTERS = 4.5, 12  # letters per second: no good reading is slower

# The words of a year, as the app writes them out: "אלפיים עשרים ושבע", "אלף תשע מאות וחמישים". Not other
# numbers ("אלפיים שלוש מאות"): joining those gave no fewer pauses, and they were heard wrong more often.
_ONES = "אחת|אחד|שתיים|שניים|שלושה?|ארבעה?|חמש|חמישה|שש|שישה|שבעה?|שמונה|תשעה?"
_TEENS = f"(?:{_ONES}|שתים|שנים)[ -]עשרה?|עשרה?"
_TENS = "עשרים|שלושים|ארבעים|חמישים|שישים|שבעים|שמונים|תשעים"
_MORE = "אחת אחד שתיים שניים שלוש שלושה ארבע ארבעה חמש חמישה שש שישה שבע שבעה שמונה תשע תשעה עשר עשרה מאה מאות מאתיים"
_AFTER_NUMBER = "".join(f"(?<!{word} )" for word in f"{_MORE} מיליון {_TENS.replace('|', ' ')}".split())  # "שנים עשר אלף ..."
YEAR = re.compile(rf"(?<![א-ת]){_AFTER_NUMBER}[ובלמהשכ]{{0,3}}(?:אלפיים|אלף[ -](?:מאה|מאתיים|(?:{_ONES})[ -]מאות))"
                  rf"[ -](?:(?:{_TENS})[ -]ו(?:{_ONES})|ו(?:{_TEENS}|{_TENS}|{_ONES}))(?![א-ת]|[ -](?:אלף|מאות)(?![א-ת]))")
PREFIX_STRESS = re.compile(r"(?:(?<=\s)|^)([^\s-]{1,4})-(?=[A-Za-z])")  # "ב-" in "ב-WhatsApp"
ARABIC_RUN = re.compile(r"[ء-ي][ء-ٰٟ\s،؛؟.,!?:\-]*")


def by_language(text: str) -> list[tuple[str, str]]:
    """The text as (language, piece) pairs: Arabic runs apart from the rest, which is Hebrew if it
    has a Hebrew letter (its front end reads English words too) and English otherwise."""
    pieces, end = [], 0

    def rest(piece: str):
        if re.search(r"\w", piece):
            pieces.append(("he" if re.search("[א-ת]", piece) else "en", piece))
        elif pieces:  # punctuation goes with what it follows
            pieces[-1] = (pieces[-1][0], pieces[-1][1] + piece)

    for run in ARABIC_RUN.finditer(text):
        rest(text[end:run.start()])
        pieces.append(("ar", run.group()))
        end = run.end()
    rest(text[end:])
    return pieces


def end_on_pause(audio: np.ndarray, rate: int) -> np.ndarray:
    """The recording up to its last pause before PROMPT_SECONDS (all of it when it is
    shorter than that), with a moment of silence after it."""
    if len(audio) > PROMPT_SECONDS * rate:
        hop, quiet_hops = int(rate * 0.02), 8  # a pause: 0.16 s
        frames = audio[: len(audio) // hop * hop].reshape(-1, hop)
        level = np.sqrt((frames**2).mean(axis=1))
        quiet = level < level.max() * 10 ** (-35 / 20)
        last, first = int(PROMPT_SECONDS / 0.02), int(5 / 0.02)  # keep at least 5 s of the voice
        end = next((i for i in range(last, first, -1) if quiet[i - quiet_hops:i].all()), last)
        audio = audio[: end * hop]
    return np.concatenate([audio, np.zeros(int(rate * 0.3), dtype=audio.dtype)])


def join_years(text: str) -> str:
    """Written as separate words, a year was read with a pause between them in 29 of 48 readings (and
    "אלפיים ועשרים ושבע" for 2027); as one word in 3 of 48."""
    return YEAR.sub(lambda m: m.group().replace(" ", "-"), text)


class HebrewReader:
    """One of the app's pronunciation models, as the library's Hebrew front end calls its own."""

    def __init__(self, name: str):
        self.name, self.g2p = name, hebrew_phonemes.load(name)

    def phonemize(self, text: str) -> str:
        apart = YEAR.sub(lambda m: m.group().replace("-", " "), text)
        words = self.g2p.phonemize(apart).split()
        if apart != text and len(words) == len(apart.split()):  # the years of join_years: one word, one stress
            words, each = [], iter(words)
            for word in text.split():
                *first, last = [next(each) for _ in YEAR.sub(lambda m: m.group().replace("-", " "), word).split()]
                words.append("-".join([part.replace("ˈ", "") for part in first] + [last]))
        # a prefix written onto an English word isn't a word of its own: no stress on it
        return PREFIX_STRESS.sub(lambda m: m.group().replace("ˈ", ""), " ".join(words))


def pin_downloads() -> None:
    """The library names no versions for what it downloads: fill them in. Before importing it."""
    download, load = huggingface_hub.hf_hub_download, torch.hub.load

    @functools.wraps(download)
    def pinned(repo_id, *args, **kwargs):
        if repo_id in REVISIONS:
            kwargs.setdefault("revision", REVISIONS[repo_id])
        return download(repo_id, *args, **kwargs)

    huggingface_hub.hf_hub_download = pinned
    # torch.hub only looks for a commit among the branches' newest ones, so it is told not to look
    torch.hub.load = functools.partial(load, skip_validation=True)


class Voxtream3Backend:
    native_speed = True
    custom_voices = True
    sample_rate = 24000

    def __init__(self):
        self.voices: dict = {}   # name -> the recording's path
        self.prompts: dict = {}  # (name, clean) -> the encoded recording, built when first used
        self.builtin_voices: set = set()

    def load(self):
        import json

        pin_downloads()
        from voxtream.generator import SpeechGenerator, SpeechGeneratorConfig
        from voxtream.resources import find_file

        print("Loading VoXtream3...", flush=True)
        config = json.loads(Path(find_file("configs/generator.json")).read_text(encoding="utf-8"))
        config.update(spk_enc_repo=SPEAKER_ENCODER, temperature=TEMPERATURE)
        self.generator = SpeechGenerator(SpeechGeneratorConfig(**config))
        self.sample_rate = self.generator.config.mimi_sr

    def add_voice(self, name: str, path: Path):
        self.remove_voice(name)
        self.voices[name] = Path(path)

    def remove_voice(self, name: str):
        self.voices.pop(name, None)
        for key in [k for k in self.prompts if k[0] == name]:
            del self.prompts[key]

    def _clean(self, audio: np.ndarray, rate: int) -> tuple[np.ndarray, int]:
        import torchaudio

        audio = audio[: CLEAN_SECONDS * rate]
        cleaner = self.generator.ctx.sidon_se
        samples = torchaudio.functional.resample(torch.from_numpy(audio)[None], rate, 16000)
        cleaned, cleaned_rate = cleaner(samples, 16000)
        cleaner._model = None  # about 1 GB of GPU memory, needed once per voice
        torch.cuda.empty_cache()
        return cleaned.squeeze().numpy()[: int(len(audio) / rate * cleaned_rate)], cleaned_rate

    def _encode(self, path: Path, clean: bool):
        audio, rate = sf.read(str(path), dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)
        if clean:
            audio, rate = self._clean(audio, rate)
        with tempfile.TemporaryDirectory() as folder:
            clip = Path(folder) / "clip.wav"
            sf.write(str(clip), end_on_pause(audio, rate), rate)
            return self.generator.encode_prompt(clip)

    def _use_phonemes(self, name: str) -> None:
        reader = self.generator.ctx.frontends.g2p("he")
        if getattr(reader._model, "name", None) != name:
            reader._model = HebrewReader(name)
            reader._cache.clear()  # readings by the other model

    def synthesize(self, text: str, voice: str, speed: float, clean=True, seed=None,
                   phonemes=hebrew_phonemes.DEFAULT, **_):
        pieces = by_language(join_years(text))
        if not pieces:
            return np.zeros(int(0.1 * self.sample_rate), dtype=np.float32)
        key = (voice, bool(clean))
        if key not in self.prompts:
            self.prompts[key] = self._encode(self.voices[voice], bool(clean))
        self._use_phonemes(phonemes)
        letters = max(sum(c.isalpha() for c in text), MIN_LETTERS)
        # a reading that gets this long has gone wrong: cut it off instead of running on for minutes
        self.generator.config.max_audio_length_ms = int((letters / MIN_PACE + 3) * 1000)
        torch.manual_seed(secrets.randbelow(2**31) if seed is None else seed)
        frames = [np.asarray(frame, dtype=np.float32) for frame, _ in self.generator.generate_stream(
            prompt_audio_path=self.voices[voice], prompt_encoding=self.prompts[key],
            text=pieces if len(pieces) > 1 else pieces[0][1], language=pieces[0][0])]
        if not frames:
            raise RuntimeError("VoXtream3 gave an empty reading")
        audio = trim_silence(np.concatenate(frames), self.sample_rate)  # it ends on a quarter of a second of silence
        return change_speed(audio, self.sample_rate, speed)


if __name__ == "__main__":
    serve(Voxtream3Backend(), "VoXtream3 worker")
