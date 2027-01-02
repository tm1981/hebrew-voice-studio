"""TTS engines behind one interface.

In-process (conda env 'voice'):  LightBlue, Blue 2.5, Kokoro (CPU, ONNX) and Chatterbox (GPU).
Workers in their own env:          OmniVoice, Higgs, QwenTTS-he, Magpie, F5-TTS and VibeVoice (English),
                                   see workers/. Their
                                   dependencies conflict with Chatterbox, so each runs as a
                                   small HTTP server started by RemoteEngine.
GPU engines (Chatterbox and the workers) start unloaded and can be unloaded again; see OnDemand.
On another machine (optional):     Zonos-Hebrew (Docker, Gradio API at ZONOS_URL / --zonos-url).

Every engine exposes:
    name, label, sample_rate, voices (name -> voice data), builtin_voices
    options: request settings it uses (beyond text, voice, speed)
    custom_voices: whether it can build a voice from a recording
    synthesize(text, voice, speed, **options) -> float32 mono numpy array
    diacritize(text) -> text with niqqud, as this engine will read it (uses_niqqud=False:
                        the engine reads plain text and this returns it unchanged)
    add_voice(name, audio_path) / remove_voice(name)

Custom voices live in voices/, as one recording (voices/<name>.wav) or a folder of a few
recordings of the same speaker (voices/<name>/*.wav). Each is prepared once into
voices/.cache/<name>.wav (silence trimmed, clips joined), which is what engines clone from;
LightBlue also averages a style per clip. Engines cache what they build next to it
(<name>.pt Chatterbox, <name>.lightblue.json LightBlue, <name>.omnivoice.pt OmniVoice).
"""
import io
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import requests
import soundfile as sf
import torch

import gpu
import hebrew_phonemes
from niqqud import strip_niqqud

from model_files import ensure as ensure_model
from paths import DATA_DIR, ROOT

VOICES_DIR = DATA_DIR / "voices"
VOICE_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg"}
PAUSE_SECONDS = 0.25
HEBREW_LETTER = re.compile(r"[א-ת]")
LANG_TAG = re.compile(r"<[a-z]{2}>")
# A run of Latin-script words ("Claude Code", "rock'n'roll", "e-mail"), joined by spaces,
# commas, colons or hyphens. Digits alone stay Hebrew; text_prep has already written numbers
# in English sentences as English words, so they join the run.
LATIN_RUN = re.compile(r"[A-Za-z][\w'’\-]*(?:[ \t,:\-]+[A-Za-z][\w'’\-]*)*")
# Each worker's Python env: <VOICE_ENVS>/<env>, conda's envs folder by default (the Docker
# image sets VOICE_ENVS=/opt/envs). On macOS the envs are uv venvs in ~/.voice-envs (see start.sh).
ENVS_DIR = Path(os.environ.get("VOICE_ENVS")
                or Path.home() / (".voice-envs" if sys.platform == "darwin" else ".conda/envs"))


PREPARED_DIR = VOICES_DIR / ".cache"
PREPARED_SAMPLE_RATE = 44100
CLIP_GAP_SECONDS = 0.3
TRIM_TOP_DB = 35  # quieter than peak by this much counts as silence
# Clips are leveled before cloning: a quiet home recording made quiet clones (OmniVoice copies
# the reference's level), and clips of one voice recorded at different levels now match.
CLIP_RMS, CLIP_PEAK = 0.1, 0.95  # about -20 dBFS, peaks kept under -0.5 dB


def is_audio(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in VOICE_EXTENSIONS


def voice_clips(name: str) -> list[Path]:
    """The recordings behind a custom voice: voices/<name>/* or the single voices/<name>.<ext>."""
    folder = VOICES_DIR / name
    if folder.is_dir():
        return sorted(p for p in folder.iterdir() if is_audio(p))
    return sorted(p for p in VOICES_DIR.glob(f"{name}.*") if is_audio(p))[:1]


def custom_voice_names() -> list[str]:
    VOICES_DIR.mkdir(exist_ok=True)
    names = {p.stem for p in VOICES_DIR.iterdir() if is_audio(p)}
    names |= {p.name for p in VOICES_DIR.iterdir() if p.is_dir() and not p.name.startswith(".")}
    return sorted(n for n in names if voice_clips(n))


def load_trimmed(path: Path, sample_rate: int = PREPARED_SAMPLE_RATE) -> np.ndarray:
    """Mono audio with leading/trailing silence cut (zero-shot engines read the start of a
    clip, so silence there is wasted reference), leveled to CLIP_RMS."""
    import librosa

    audio, _ = librosa.load(str(path), sr=sample_rate, mono=True)
    trimmed, _ = librosa.effects.trim(audio, top_db=TRIM_TOP_DB)
    return level(trimmed if trimmed.size else audio, CLIP_RMS, CLIP_PEAK)


def level(audio: np.ndarray, rms: float, peak: float) -> np.ndarray:
    """audio scaled to the given RMS, or less where that would push a peak over `peak`."""
    now, top = float(np.sqrt(np.mean(audio**2))) if audio.size else 0.0, float(np.abs(audio).max()) if audio.size else 0.0
    if now < 1e-4:
        return audio
    return (audio * min(rms / now, peak / top)).astype(np.float32)


def shorten_edges(audio: np.ndarray, sample_rate: int, keep: float) -> np.ndarray:
    """audio without the silence at its start and end, but for `keep` seconds of each. Silence is 55 dB
    under the loud parts: a soft last consonant is far above that, a model's own silence far below."""
    frame = sample_rate // 100
    frames = len(audio) // frame
    if not frames:
        return audio
    loudness = np.sqrt((audio[: frames * frame].reshape(-1, frame) ** 2).mean(axis=1))
    heard = np.flatnonzero(loudness > max(np.percentile(loudness, 95) * 10 ** (-55 / 20), 1e-5))
    if not len(heard):
        return audio
    margin = int(keep * sample_rate)
    return audio[max(0, heard[0] * frame - margin): (heard[-1] + 1) * frame + margin]


def is_fresh(cache: Path, *sources: Path) -> bool:
    return cache.exists() and all(cache.stat().st_mtime >= s.stat().st_mtime for s in sources)


def prepared_clip(name: str) -> Path:
    """voices/.cache/<name>.wav: the voice's clips trimmed and joined, rebuilt when a clip changes."""
    clips = voice_clips(name)
    if not clips:
        raise FileNotFoundError(f"No recordings for voice '{name}'")
    out = PREPARED_DIR / f"{name}.wav"
    if not is_fresh(out, *clips):
        PREPARED_DIR.mkdir(parents=True, exist_ok=True)
        gap = np.zeros(int(PREPARED_SAMPLE_RATE * CLIP_GAP_SECONDS), dtype=np.float32)
        parts = []
        for clip in clips:
            parts += [load_trimmed(clip), gap]
        sf.write(out, np.concatenate(parts[:-1]), PREPARED_SAMPLE_RATE)
    return out


def check_recording(path: Path) -> dict:
    """Rough quality check of a voice recording: length, clipping, level and background noise
    (speech level vs. the quietest frames). Warnings are in Hebrew for the UI."""
    import librosa

    audio, sr = librosa.load(str(path), sr=16000, mono=True)
    seconds = len(audio) / sr
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    clipped = float(np.mean(np.abs(audio) > 0.98)) if audio.size else 0.0
    rms = librosa.feature.rms(y=audio, frame_length=480, hop_length=240)[0] if audio.size else np.zeros(1)
    noise, speech = np.percentile(rms, 10), np.percentile(rms, 90)
    snr = float(20 * np.log10(max(speech, 1e-6) / max(noise, 1e-6)))
    warnings, codes = [], []  # codes let the UI show the warnings in its own language
    if seconds < 6:
        codes.append("short")
        warnings.append(f"קצר מדי ({seconds:.0f} שניות): עדיף 10 עד 15 שניות של דיבור.")
    elif seconds > 30:
        codes.append("long")
        warnings.append(f"ארוך ({seconds:.0f} שניות): רוב המנועים משתמשים רק בתחילת ההקלטה.")
    if clipped > 0.001:
        codes.append("clipped")
        warnings.append("יש עיוות (הקלטה חזקה מדי). הרחיקו מעט את המיקרופון או הנמיכו את עוצמת הקלט.")
    if peak < 0.1:
        codes.append("quiet")
        warnings.append("ההקלטה שקטה מאוד. התקרבו למיקרופון.")
    if snr < 20:
        codes.append("noisy")
        warnings.append("יש רעש רקע משמעותי. הקליטו בחדר שקט.")
    return {"seconds": round(seconds, 1), "peak": round(peak, 3), "clipped_percent": round(clipped * 100, 2),
            "snr_db": round(snr, 1), "warnings": warnings, "codes": codes, "ok": not warnings}


def remove_voice_files(name: str) -> None:
    import shutil

    folder = VOICES_DIR / name
    if folder.is_dir():
        shutil.rmtree(folder)
    for path in [*VOICES_DIR.glob(f"{name}.*"), *PREPARED_DIR.glob(f"{name}.*")]:
        path.unlink()


def stash_voice_files(name: str) -> Path | None:
    """Moves a voice's recordings aside while new ones are tried, so a bad upload can't lose
    the voice. -> the folder holding them (for restore_voice_files), or None if there were none."""
    import shutil

    sources = [p for p in [VOICES_DIR / name, *VOICES_DIR.glob(f"{name}.*")] if p.is_dir() or is_audio(p)]
    if not sources:
        return None
    stash = PREPARED_DIR / f".old-{name}"
    if stash.exists():
        shutil.rmtree(stash)
    stash.mkdir(parents=True)
    for path in sources:
        shutil.move(str(path), str(stash / path.name))
    return stash


def restore_voice_files(name: str, stash: Path | None) -> None:
    """Puts back what stash_voice_files moved, in place of whatever is there now."""
    import shutil

    remove_voice_files(name)
    if stash:
        for path in stash.iterdir():
            shutil.move(str(path), str(VOICES_DIR / path.name))
        shutil.rmtree(stash)


def discard_voice_stash(stash: Path | None) -> None:
    """The new recordings were good: the old ones go."""
    import shutil

    if stash:
        shutil.rmtree(stash, ignore_errors=True)


def load_custom_voices(engine) -> None:
    """One unreadable recording skips that voice, not the whole engine."""
    for name in custom_voice_names():
        try:
            engine.add_voice(name, prepared_clip(name))
        except Exception as e:
            engine.voices.pop(name, None)  # it may have been listed while the engine loaded
            print(f"[WARN] {engine.label}: skipped voice '{name}': {e}")


def split_sentences(text: str, max_chars: int = 200) -> list[str]:
    """Sentence-sized chunks; autoregressive engines generate short inputs more reliably."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?؟…\n])\s+", text.strip()) if s.strip()]
    chunks: list[str] = []
    for sentence in sentences:
        while len(sentence) > max_chars:
            cut = max(sentence.rfind(",", 0, max_chars), sentence.rfind("،", 0, max_chars))
            if cut <= 0:
                cut = sentence.rfind(" ", 0, max_chars)
            if cut <= 0:
                cut = max_chars
            chunks.append(sentence[: cut + 1].strip())
            sentence = sentence[cut + 1 :].strip()
        if sentence:
            chunks.append(sentence)
    return chunks


def join_with_pauses(parts: list[np.ndarray], sample_rate: int) -> np.ndarray:
    pause = np.zeros(int(sample_rate * PAUSE_SECONDS), dtype=np.float32)
    out: list[np.ndarray] = []
    for part in parts:
        out += [part.astype(np.float32), pause]
    return np.concatenate(out[:-1]) if out else np.zeros(0, dtype=np.float32)


# Per-engine settings (the web UI's Advanced panel). Each engine lists specs; the UI draws a
# control per spec (its label and hint come from the UI's translations, "opt.<key>") and the
# server passes the cleaned values to engine.synthesize() as keyword arguments. A request that
# doesn't mention a setting gets its "api_default" if it has one, else its "default", which is also
# where the web UI's control starts.
def rng(key: str, default: float, lo: float, hi: float, step: float) -> dict:
    return {"key": key, "type": "range", "default": default, "min": lo, "max": hi, "step": step}


def choice(key: str, choices: list[str], default: str = "") -> dict:
    return {"key": key, "type": "select", "default": default, "choices": choices}


def toggle(key: str, default: bool = False) -> dict:
    return {"key": key, "type": "toggle", "default": default}


def text(key: str, default: str = "", limit: int = 300) -> dict:
    return {"key": key, "type": "text", "default": default, "limit": limit}


SEED = {"key": "seed", "type": "seed", "default": None}  # None: random (or the engine's fixed seed)
# The web UI starts on RenikudPlus; the API reads with KolAI unless asked for RenikudPlus.
PHONEMES = {**choice("phonemes", list(hebrew_phonemes.FILES), hebrew_phonemes.DEFAULT), "api_default": "kolai"}


def bluev3_options() -> list[dict]:
    """The bundle's 8 steps and guidance 4.0. KolAI and "match" (bluev3_match.py) are on: the owner's
    choice by ear. "match" tunes a voice on an NVIDIA GPU; without one it would take minutes, so it
    isn't offered."""
    match = [toggle("match", True)] if torch.cuda.is_available() else []
    return [choice("phonemes", list(hebrew_phonemes.FILES), "kolai"), *match, rng("steps", 8, 4, 16, 1), rng("guidance", 4.0, 1.0, 8.0, 0.5), SEED]


# F5 on a Mac: almost all its time is the flow model's steps, and 16 read like 32 at twice the speed
# (M5 Pro, 12 sentences x 2 seeds, Whisper: 17 of 24 word for word with either, 10 word errors vs 8;
# 0.85x vs 0.42x real time). NVIDIA keeps the 32 it was tested with.
F5_STEPS = 16 if sys.platform == "darwin" else 32


def clean_options(specs: list[dict], values: dict) -> dict:
    """Every spec's value: from `values` when valid (clamped, cast), else the default."""
    out = {}
    for spec in specs:
        key, value, default = spec["key"], values.get(spec["key"]), spec["default"]
        try:
            if spec["type"] == "range":
                value = min(max(float(value), spec["min"]), spec["max"]) if value is not None else default
                if isinstance(spec["step"], int):
                    value = int(round(value))
            elif spec["type"] == "select":
                value = value if value in spec["choices"] else default
            elif spec["type"] == "toggle":
                value = bool(value) if value is not None else default
            elif spec["type"] == "text":
                value = str(value).strip()[:spec["limit"]] if value is not None else default
            elif spec["type"] == "seed":
                value = int(value) if value not in (None, "", -1) else None
                value = value if value is None or 0 <= value < 2**31 else None
        except (TypeError, ValueError):
            value = default
        out[key] = value
    return out


# The settings whose defaults have changed, with what they were. A saved reading that doesn't mention
# them was made with these, so they are the values that are left out when a reading is saved: readings
# made before the change keep their cache keys and, when a sentence is edited, their pronunciation and voice.
FORMER_DEFAULTS = {"phonemes": "renikud", "match": False}


def with_defaults(specs: list[dict], given: dict) -> dict:
    """An engine's settings from a request, with today's defaults written out for those that changed."""
    now = {s["key"]: s.get("api_default", s["default"]) for s in specs if s["key"] in FORMER_DEFAULTS}
    return {**now, **{key: value for key, value in given.items() if value is not None}}


def options_to_save(options: dict, specs: dict[str, list[dict]]) -> dict:
    """A request's options ({engine: {key: value}}) as kept with the reading, which was made by the
    engines in specs ({engine: its settings})."""
    used = {**options, **{name: with_defaults(own, options.get(name, {})) for name, own in specs.items()}}
    kept = {name: {k: v for k, v in given.items() if k not in FORMER_DEFAULTS or v != FORMER_DEFAULTS[k]}
            for name, given in used.items()}
    return {name: given for name, given in kept.items() if given}


def saved_options(saved: dict, specs: dict[str, list[dict]]) -> dict:
    """The options of a saved reading as a request that reads the same way again."""
    then = {name: {s["key"]: FORMER_DEFAULTS[s["key"]] for s in own if s["key"] in FORMER_DEFAULTS}
            for name, own in specs.items()}
    return {**saved, **{name: {**former, **saved.get(name, {})} for name, former in then.items() if former}}


def readings_versions(names, engines: dict) -> dict[str, int]:
    """{engine: version} for those of the named engines whose sound has changed since their first readings
    ("readings_version"). Part of a reading's cache key, so an older reading isn't played for a new request."""
    versions = {name: getattr(engines.get(name), "readings_version", 1) for name in names}
    return {name: version for name, version in versions.items() if version > 1}


class OnDemand:
    """A GPU engine that starts unloaded and can be unloaded to free its memory; the next request
    loads it (20-60 s, the biggest about 3 minutes). Subclasses hold self.lock (an RLock) while they work, so unloading never cuts
    a running job, and implement _load() / _unload(). Voice names stay listed while unloaded."""

    gpu = True
    loaded = False
    last_used = 0.0
    loading_since = None  # time.monotonic() while _load() runs, for the page and the log
    load_error = None     # why the last load failed, until one succeeds
    load_waiting = None   # time.monotonic() while a load waits for the engine to finish other work
    reads_on_cpu = False  # while unloaded it reads on the CPU instead of loading first
    LOG_EVERY = 30        # seconds between "still loading" lines in the log
    # Set by the server: called with the engine just before it loads, to free GPU memory for it
    # (gpu_room.py). -> None, or a sentence saying it doesn't fit, used if the load then fails.
    before_load = None
    after_match = None  # set by the server: called with BlueV3 after a closer match, made or not, to give room back

    def ensure_loaded(self) -> None:
        """Call with self.lock held."""
        if not self.loaded:
            self.loading_since = time.monotonic()
            done = threading.Event()

            def still_loading():
                while not done.wait(self.LOG_EVERY):
                    print(f"[load] {self.label}: still loading, {time.monotonic() - self.loading_since:.0f}s", flush=True)

            print(f"[load] {self.label}: loading", flush=True)
            threading.Thread(target=still_loading, daemon=True).start()
            short = None
            try:
                if OnDemand.before_load:
                    try:
                        short = OnDemand.before_load(self)
                    except Exception as e:  # making room is a help, never a reason not to load
                        print(f"[WARN] {self.label}: couldn't check GPU memory: {e}", flush=True)
                self._load()
                self.loaded = True
                self.load_error = None
                print(f"[load] {self.label}: loaded in {time.monotonic() - self.loading_since:.0f}s", flush=True)
            except BaseException as e:
                self.load_error = str(e) or type(e).__name__
                if short:  # it didn't fit, and that is very likely why
                    self.load_error = f"{self.label} could not load. {short}"
                print(f"[load] {self.label}: failed after {time.monotonic() - self.loading_since:.0f}s: {self.load_error}", flush=True)
                if short and isinstance(e, Exception):
                    raise RuntimeError(self.load_error) from e
                raise
            finally:
                done.set()
                self.loading_since = None
        self.last_used = time.monotonic()

    def unload(self, wait: bool = True) -> bool:
        """Returns False when the engine is busy and wait is False."""
        if not self.lock.acquire(blocking=wait):
            return False
        try:
            if self.loaded:
                print(f"[load] {self.label}: unloading to free GPU memory", flush=True)
                self._unload()
                self.loaded = False
        finally:
            self.lock.release()
        return True


CHATTERBOX_REPO, CHATTERBOX_REVISION = "ResembleAI/chatterbox", "5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18"
CHATTERBOX_FILES = ["ve.pt", "t3_mtl23ls_v2.safetensors", "s3gen.pt", "grapheme_mtl_merged_expanded_v1.json", "conds.pt",
                    "Cangjie5_TC.json"]


class ChatterboxEngine(OnDemand):
    name = "chatterbox"
    label = "Chatterbox"
    option_specs = [
        rng("exaggeration", 0.5, 0.25, 2.0, 0.05),  # below 0.25 is outside Chatterbox's own range
        rng("cfg_weight", 0.5, 0.0, 1.0, 0.05),
        rng("temperature", 0.4, 0.1, 1.5, 0.05),
        SEED,
    ]
    custom_voices = True
    uses_niqqud = True
    sample_rate = 24000  # the model's, needed before it loads

    def __init__(self, device: str):
        from chatterbox.mtl_tts import Conditionals

        from chatterbox_fixes import is_arabic, load_dicta, speech_token_ratio

        self._Conditionals = Conditionals
        self._speech_token_ratio = speech_token_ratio
        self._is_arabic = is_arabic
        self.device = device
        self.dicta = load_dicta()  # CPU; stays when the model is unloaded
        self.lock = threading.RLock()
        self.voices = dict.fromkeys(["default", *custom_voice_names()])
        self.builtin_voices = {"default"}

    def _load(self) -> None:
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS

        import chatterbox_fast
        from chatterbox_fixes import enable_speed_control, guard_speech_tokens, optimize_t3

        print(f"Loading Chatterbox Multilingual on {self.device}...")
        # The library's own from_pretrained() asks for the repository's latest version; this is the
        # same download at the version the app was tested with (the multilingual V2 files).
        from huggingface_hub import snapshot_download

        files = snapshot_download(CHATTERBOX_REPO, revision=CHATTERBOX_REVISION, allow_patterns=CHATTERBOX_FILES)
        self.model = ChatterboxMultilingualTTS.from_local(files, self.device)
        guard_speech_tokens(self.model)
        chatterbox_fast.install(self.model.t3)  # before optimize_t3, which wraps it
        optimize_t3(self.model)
        enable_speed_control(self.model)
        self.sample_rate = self.model.sr
        # Custom voices stay listed while they are built below, so a reading started meanwhile
        # waits for the lock instead of failing with "No voice".
        self.voices = {**dict.fromkeys(custom_voice_names()), "default": self.model.conds}
        self.loaded = True  # so the voices below are built now
        load_custom_voices(self)
        self.model.generate("שלום", language_id="he")  # warm-up so the first request isn't slow

    def _unload(self) -> None:
        import gc

        self.model = None
        self.voices = dict.fromkeys(self.voices)  # the conditionals are GPU tensors too
        gc.collect()
        import gpu

        gpu.empty_cache()

    def add_voice(self, name: str, audio_path: Path) -> None:
        cache = audio_path.with_suffix(".pt")
        with self.lock:
            if not self.loaded:
                self.voices[name] = None  # built when the model loads again
                return
            if is_fresh(cache, audio_path):
                self.voices[name] = self._Conditionals.load(cache, map_location=self.device).to(self.device)
                return
            saved = self.model.conds
            try:
                self.model.prepare_conditionals(str(audio_path))
                conds = self.model.conds
            finally:
                self.model.conds = saved
            conds.save(cache)
            self.voices[name] = conds

    def remove_voice(self, name: str) -> None:
        with self.lock:
            self.voices.pop(name, None)

    def diacritize(self, text: str) -> str:
        return self.dicta.add_diacritics(text)

    def synthesize(self, text, voice, speed, language="he", exaggeration=0.5, cfg_weight=0.5, temperature=0.4,
                   seed=None, **_):
        parts: list[np.ndarray] = []
        with self.lock:
            self.ensure_loaded()
            self.model.conds = self.voices[voice]
            self.model.speech_speed = speed
            for chunk in split_sentences(text):
                self.model.t3.speech_ratio = self._speech_token_ratio(chunk)
                if seed is not None:
                    torch.manual_seed(seed)
                wav = self.model.generate(
                    chunk,
                    language_id="ar" if language == "he" and self._is_arabic(chunk) else language,
                    exaggeration=exaggeration,
                    cfg_weight=cfg_weight,
                    temperature=temperature,
                )
                parts.append(wav.squeeze(0).cpu().numpy())
            self.last_used = time.monotonic()  # idle time counts from the end of a long job
        return join_with_pauses(parts, self.sample_rate)


class LightBlueEngine:
    reads_stress = True  # U+05AB; Blue 2.5 too
    name = "lightblue"
    label = "LightBlue"
    custom_voices = True
    uses_niqqud = True
    onnx_dir = ROOT / "models" / "blue-onnx-v2"
    # Local path: RenikudPlus's auto-download also fetches a datastore.json that is
    # missing from its Hugging Face repo, and fails.
    renikud_model = ROOT / "models" / "renikud-plus" / "model.onnx"
    repo = ROOT / "vendor" / "BlueTTS"
    voices_dir = repo / "voices"
    total_steps = 5
    pace_blend = None  # the runtime's own choice
    steps_range = (2, 32)
    cfg_scale = 4.0

    @property
    def option_specs(self) -> list[dict]:
        return [PHONEMES, rng("steps", self.total_steps, *self.steps_range, 1), rng("guidance", self.cfg_scale, 1.0, 8.0, 0.5), SEED]

    onnx_source = "blue-onnx-v2"  # model_files.SOURCES key for onnx_dir

    def _fetch_models(self) -> None:
        ensure_model(self.onnx_source, f"{self.onnx_dir.name}/tts.json")
        ensure_model("renikud-plus", "renikud-plus/model.onnx")

    def __init__(self):
        if not sys.flags.utf8_mode:
            raise RuntimeError("LightBlue reads its files as UTF-8; run Python with -X utf8 or PYTHONUTF8=1.")
        self._fetch_models()
        sys.path.insert(0, str(self.repo))
        from src.blue_onnx import Style, limit_peak, load_text_to_speech, load_voice_style
        from src.blue_onnx.style import export_voice_style, style_from_payload

        self._limit_peak = limit_peak
        self._export_voice_style = export_voice_style
        self._style_from_payload = style_from_payload
        self._style = Style
        self._load_text_to_speech = load_text_to_speech
        print(f"Loading {self.label} (CPU)...")
        self.tts = self._load_tts()
        # RenikudPlus ignores niqqud in its input by default; "use" makes typed niqqud
        # decide the reading (per word), and leaves unpointed text as before.
        self.tts.g2p.renikud = self._phonemizer()
        self.sample_rate = self.tts.sample_rate
        self.lock = threading.Lock()
        self.voices = {p.stem: load_voice_style([str(p)]) for p in sorted(self.voices_dir.glob("*.json"))}
        self.builtin_voices = set(self.voices)
        if self.custom_voices:
            load_custom_voices(self)
        self.synthesize("שלום", next(iter(self.voices)), 1.0)  # warm-up; also loads the G2P model

    def _load_tts(self):
        return self._load_text_to_speech(
            onnx_dir=str(self.onnx_dir),
            config_path=str(self.onnx_dir / "tts.json"),
            renikud_path=str(self.renikud_model),
        )

    def add_voice(self, name: str, audio_path: Path) -> None:
        """LightBlue only reads the first few seconds of a clip, so joined clips would waste
        all but the first: build a style per clip and average them (its documented blending)."""
        cache = audio_path.with_suffix(".lightblue.json")
        if is_fresh(cache, audio_path):
            payload = json.loads(cache.read_text(encoding="utf-8"))
        else:
            clips = voice_clips(name)
            sources = [audio_path]
            if len(clips) > 1:
                sources = []
                for i, clip in enumerate(clips):
                    part = PREPARED_DIR / f"{name}.part{i}.wav"
                    sf.write(part, load_trimmed(clip), PREPARED_SAMPLE_RATE)
                    sources.append(part)
            payloads = [
                self._export_voice_style(str(s), onnx_dir=str(self.onnx_dir), config=str(self.onnx_dir / "tts.json"))
                for s in sources
            ]
            payload = {
                key: {
                    "data": np.mean([np.asarray(p[key]["data"], dtype=np.float32) for p in payloads], axis=0).tolist(),
                    "dims": payloads[0][key]["dims"],
                }
                for key in ("style_ttl", "style_dp")
            }
            cache.write_text(json.dumps(payload), encoding="utf-8")
        with self.lock:
            self.voices[name] = self._style_from_payload(payload)

    def remove_voice(self, name: str) -> None:
        with self.lock:
            self.voices.pop(name, None)

    @staticmethod
    def _phonemizer(phonemes=hebrew_phonemes.DEFAULT):
        return hebrew_phonemes.load(phonemes, niqqud="use")

    def diacritize(self, text: str, phonemes=hebrew_phonemes.DEFAULT) -> str:
        return self._phonemizer(phonemes).vocalize(text)

    # Text with no Hebrew: LightBlue's lang="en" mode reads short sentences unevenly ("Good
    # night." at a third of the usual loudness, now and then almost silent), while the same
    # text marked <en> in Hebrew mode is steady and as clear (Whisper: 20/20 vs 19/20 exact).
    english_as_tagged_hebrew = True

    def tag_languages(self, text: str, language: str) -> tuple[str, str]:
        """LightBlue's Hebrew G2P can't read Latin script; English must be marked
        <en>...</en> so it goes through espeak."""
        if language != "he" or LANG_TAG.search(text):
            return text, language
        if not HEBREW_LETTER.search(text):
            return (f"<en>{text}</en>", language) if self.english_as_tagged_hebrew else (text, "en")
        return LATIN_RUN.sub(lambda m: f"<en>{m.group(0)}</en>", text), language

    @staticmethod
    def pad_ending(text: str) -> str:
        """LightBlue's duration predictor gives a sentence the same length for every voice, so a
        voice that speaks slower (common with clones) gets its last word squeezed or cut.
        A trailing "..." buys the ending room; the silence it adds is trimmed afterwards.
        Whisper check on cloned voices: last word wrong in 6 of 69 sentences before, 1 after."""
        text = text.rstrip()
        return text if text.endswith(("...", "…")) else text.rstrip(".") + "..."

    def trim_tail(self, audio: np.ndarray) -> np.ndarray:
        loud = np.flatnonzero(np.abs(audio) > 0.01 * (np.max(np.abs(audio)) or 1))
        return audio[: loud[-1] + int(self.sample_rate * 0.08)] if loud.size else audio

    def synthesize(self, text, voice, speed, language="he", steps=None, guidance=None, seed=None,
                   phonemes=hebrew_phonemes.DEFAULT, **_):
        text, language = self.tag_languages(self.pad_ending(text), language)
        phonemizer = self._phonemizer(phonemes)  # before the lock: the first use may download it
        with self.lock:
            self.tts.g2p.renikud = phonemizer
            if seed is not None:
                np.random.seed(seed)  # the flow starts from np.random noise
            audio = self._generate(text, language, voice, speed, steps or self.total_steps, guidance or self.cfg_scale)
        audio = audio[0] if audio.ndim == 2 else audio
        return self._limit_peak(self.trim_tail(audio)).astype(np.float32)

    def _generate(self, text, language, voice, speed, steps, guidance) -> np.ndarray:
        """Called with the lock held."""
        audio, _ = self.tts(
            text,
            lang=language,
            style=self.voices[voice],
            total_step=steps,
            cfg_scale=guidance,
            speed=speed,
            pace_blend=self.pace_blend,
            silence_duration=PAUSE_SECONDS,
        )
        return audio


class BlueTTS25Engine(LightBlueEngine):
    """BlueTTS v2.5, the newer model from LightBlue's author (same 44.1 kHz), with he/en/de/it/es
    in the training mix (ru/yi need front ends we don't have). Same runtime code as LightBlue
    (vendor/BlueTTS), separate ONNX bundle.

    Cloning: the bundle has no audio encoder, so a recording goes through the BlueCodec
    encoder (pip package `bluecodec`, weights in models/blue-codec; the model the bundle was
    exported with). Its latents, normalized with the bundle's stats, feed reference_encoder
    for the voice and duration_predictor (the reference-audio form) for its pacing; there is
    no ONNX that turns a recording into the style_dp the shipped voices carry. Check: speech
    from each shipped voice, encoded back, is closest to its own style (cosine 0.66-0.86,
    others 0.01-0.44)."""

    name = "blue25"
    label = "Blue 2.5"
    english_as_tagged_hebrew = False  # trained on English too; its English voices read it natively
    codec_dir = ROOT / "models" / "blue-codec"
    onnx_dir = ROOT / "models" / "bluetts-2.5"
    onnx_source = "bluetts-2.5"
    voices_dir = onnx_dir / "voices"
    total_steps = 16  # the bundle's documented settings
    steps_range = (5, 16)  # as its own demo
    cfg_scale = 3.0
    max_ref_frames = 150  # what the runtime gives reference_encoder (~10 s)
    # The duration model gives a sentence nearly the same length for every voice (within 2%,
    # from style_dp or from the recording), and cloned voices speak slower, so their last word
    # got squeezed or dropped. Whisper, 4 cloned voices x 8 sentences: last word wrong 5/32 at
    # 1.0, 5/32 at 1.15, 0/32 at 1.25 (words heard 89-98% -> 98-100%). The tail trim was not it.
    clone_duration_scale = 1.25
    # As the bundle's own demo: long sentences rush without it. Whisper, 4 voices x 20 sentences:
    # words added or dropped in 3/80 -> 0/80, a word misheard in 4/80 -> 2/80.
    pace_blend = 0.30

    def __init__(self):
        self._fetch_models()  # the stats below come from the bundle
        self.z_refs: dict[str, np.ndarray] = {}  # cloned voice -> normalized codec latents
        self._codec = None
        stats = np.load(self.onnx_dir / "stats.npz")
        self._mean, self._std = stats["mean"], stats["std"]
        self._scale = float(stats["normalizer_scale"][0])
        self._ref_encoder = ort.InferenceSession(str(self.onnx_dir / "reference_encoder.onnx"), providers=["CPUExecutionProvider"])
        self._durations = _DurationRouter(
            ort.InferenceSession(str(self.onnx_dir / "duration_predictor.onnx"), providers=["CPUExecutionProvider"]),
            self.clone_duration_scale,
        )
        super().__init__()

    def _load_tts(self):
        tts = super()._load_tts()
        self._durations.style = tts.dp_ort
        tts.dp_ort = self._durations
        return tts

    def _latents(self, audio: np.ndarray) -> np.ndarray:
        """44.1 kHz mono -> normalized latents [1, 144, T], the tail trimmed as the runtime does."""
        import torch
        from bluecodec.utils import compress_latents

        if self._codec is None:
            from bluecodec import BlueCodec

            ensure_model("blue-codec", "blue-codec/model.safetensors")
            self._codec = BlueCodec.from_pretrained(str(self.codec_dir))
        with torch.no_grad():
            mel = self._codec.mel_transform(torch.from_numpy(audio.astype(np.float32))[None])
            mel = mel[..., : mel.shape[-1] // 6 * 6]
            z = compress_latents(self._codec.encoder(mel), factor=6).numpy()
        z = (z - self._mean) / self._std * self._scale
        t = z.shape[2]
        return z[:, :, : max(1, t - max(2, int(t * 0.05)))].astype(np.float32)

    def add_voice(self, name: str, audio_path: Path) -> None:
        """Each clip gives a style (averaged, as LightBlue does); the clips' latents, joined,
        give the pacing."""
        cache = audio_path.with_suffix(f".{self.name}.json")
        if is_fresh(cache, audio_path):
            payload = json.loads(cache.read_text(encoding="utf-8"))
        else:
            latents = [self._latents(load_trimmed(clip)) for clip in voice_clips(name) or [audio_path]]
            styles = [
                self._ref_encoder.run(None, {"z_ref": z[:, :, : self.max_ref_frames], "mask": np.ones((1, 1, min(z.shape[2], self.max_ref_frames)), np.float32)})[0]
                for z in latents
            ]
            style_ttl = np.mean(styles, axis=0)
            z_ref = np.concatenate(latents, axis=2)[:, :, : self.max_ref_frames]
            payload = {
                "style_ttl": {"data": style_ttl.tolist(), "dims": list(style_ttl.shape)},
                "z_ref": {"data": z_ref.tolist(), "dims": list(z_ref.shape)},
            }
            cache.write_text(json.dumps(payload), encoding="utf-8")
        style_ttl, z_ref = (np.asarray(payload[k]["data"], np.float32).reshape(payload[k]["dims"]) for k in ("style_ttl", "z_ref"))
        with self.lock:
            # style_dp is unused for these voices (_DurationRouter); the runtime only needs its shape.
            self.voices[name] = self._style(style_ttl, np.zeros((1, 8, 16), np.float32))
            self.z_refs[name] = z_ref

    def remove_voice(self, name: str) -> None:
        with self.lock:
            self.voices.pop(name, None)
            self.z_refs.pop(name, None)

    def _generate(self, text, language, voice, speed, steps, guidance) -> np.ndarray:
        self._durations.z_ref = self.z_refs.get(voice)
        return super()._generate(text, language, voice, speed, steps, guidance)


class _DurationRouter:
    """Stands in for Blue 2.5's duration model: shipped voices use the style_dp form, cloned
    voices (z_ref set) the reference-audio form."""

    def __init__(self, by_reference, clone_scale=1.0):
        self.by_reference = by_reference
        self.clone_scale = clone_scale
        self.style = None
        self.z_ref = None

    def run(self, outputs, feed):
        if self.z_ref is None:
            return self.style.run(outputs, feed)
        duration, *rest = self.by_reference.run(outputs, {
            "text_ids": feed["text_ids"],
            "z_ref": self.z_ref,
            "text_mask": feed["text_mask"],
            "ref_mask": np.ones((1, 1, self.z_ref.shape[2]), np.float32),
        })
        return [duration * self.clone_scale, *rest]


class BlueV3Engine:
    """BlueV3 (notmax123/BlueV3-onnx, v3.0.1), the successor of Blue 2.5: Hebrew first, also English,
    German, Spanish, Italian and Russian, 44.1 kHz, CPU (ONNX). It brings its own front end: a Hebrew
    normaliser (numbers, dates, currency, Latin words), RenikudPlus for Hebrew and polyg2p for the
    other languages, and a reference encoder, so a recording becomes a voice without PyTorch.

    It runs on the pip package blue_onnx (3.1.0 and the text rules of 2026-12-20, pinned by commit in
    requirements/: stress marks, and abbreviations read better), not on vendor/BlueTTS like LightBlue and Blue 2.5:
    their code is older and reads neither the release's language tags nor its G2P.

    Measured on an M5 Pro, 12 Hebrew sentences, Whisper word check: about 21x real time; 10 of 12
    word for word with noa, 11 of 12 with adam and with a recorded voice (LightBlue noa 10, Blue 2.5 12).
    Prices ("250 ₪") reach it as words.

    Pace (2026-12-26, syllables a second, 39 Hebrew sentences): noa 5.6 and cloned voices 5.2 to 5.3, which
    the owner set to 1.2-1.35x to sound normal. The bundle's voices carry a pace correction per language
    that a clone lacks, so clones get their mean (1.08 in Hebrew); and all Hebrew is read HEBREW_PACE times
    as fast (1.1 was "maybe a bit fast" to the owner and
    1.05 "a bit slow" in all of 6 texts, so 1.1 again). A clone at 1.2x or 1.4x had no more wrong words (Whisper, 3 voices x 46 readings each: 9 at
    1.0, 10 at 1.2, 8 at 1.4). The model also ends a sentence with 0.4 s of silence, now EDGE_SILENCE.
    The model adds about 0.9 s to a sentence of any length, so short ones are read slower (4.7 syllables a
    second against 6.2); evened out, the owner heard almost no difference in a blind test, so it was left.
    The pace that suits a sentence differs by about 8% from one to the next, in the other engines too."""

    name = "bluev3"
    # 2 and 3: the pace above; 4: pace, and no plain reading kept for one with a match; 5: typed niqqud is
    # read; 6: the stress mark, and the package's newer text rules
    readings_version = 6
    HEBREW_PACE = 1.1
    EDGE_SILENCE = 0.1  # seconds kept before and after a sentence
    label = "BlueV3"
    custom_voices = True
    uses_niqqud = True
    reads_stress = True
    reads_latin_letters = True  # as Hebrew letter names ("סי-אן-אן") Whisper heard 4 of 12 right, as written 12 of 12
    LATIN_AFTER_PREFIX = re.compile(r"(?<![א-ת\u0591-\u05c7])([והבלמשכ]{1,3})[-־](?=[A-Za-z])")
    onnx_dir = ROOT / "models" / "bluev3" / "onnx"
    voices_dir = ROOT / "models" / "bluev3" / "voices"
    MATCH_RETRY_SECONDS = 300
    LANGUAGES = {"he", "en", "de", "es", "it", "ru"}  # Yiddish needs the bundle's frontend/yi, not fetched
    option_specs = bluev3_options()

    def __init__(self):
        ensure_model("bluev3", "bluev3/onnx/tts.json")
        renikud = ensure_model("renikud-plus", "renikud-plus/model.onnx")  # the weights the bundle ships
        from blue_onnx import limit_peak, load_text_to_speech, load_voice_style
        from blue_onnx.style import export_voice_style, style_from_payload

        self._limit_peak, self._export_voice_style, self._style_from_payload = limit_peak, export_voice_style, style_from_payload
        print(f"Loading {self.label} (CPU)...")
        self.tts = load_text_to_speech(str(self.onnx_dir), renikud_path=str(renikud))
        self.sample_rate = self.tts.sample_rate
        self.lock = threading.Lock()
        self.match_lock = threading.Lock()  # one voice is tuned at a time, while others are read
        self.recordings: dict[str, Path] = {}  # custom voice -> its prepared recording
        self.closer: dict = {}  # custom voice -> (its recording's time stamp, the style tuned to it or None)
        self.match_again: dict[str, float] = {}  # voice whose match failed -> when to try it again
        self.match_failed: dict[str, str] = {}  # and why it failed, until one is made
        self.voices = {p.stem: load_voice_style([str(p)]) for p in sorted(self.voices_dir.glob("*.json"))}
        self.builtin_voices = set(self.voices)
        self.clone_pace = self._built_in_pace()
        load_custom_voices(self)
        self.synthesize("שלום", "noa", 1.0)  # warm-up; also loads the G2P model

    def _built_in_pace(self) -> dict[str, float] | None:
        """The built-in voices' mean pace correction, {language: factor}. The model gives a sentence nearly
        the same length in every voice, so it suits a recorded voice as well."""
        from blue_onnx import mean_speed_scale

        mean = mean_speed_scale([scale for style in self.voices.values() for scale in style.speed_scale or []])
        return mean[0] if mean else None

    def add_voice(self, name: str, audio_path: Path) -> None:
        """The reference encoder reads the first 9 s of a clip, so several clips each give a style,
        averaged (as LightBlue does)."""
        cache = audio_path.with_suffix(".bluev3.json")
        if is_fresh(cache, audio_path):
            payload = json.loads(cache.read_text(encoding="utf-8"))
        else:
            sources = []
            for i, clip in enumerate(voice_clips(name) or [audio_path]):
                part = PREPARED_DIR / f"{name}.part{i}.wav"
                sf.write(part, load_trimmed(clip), PREPARED_SAMPLE_RATE)
                sources.append(part)
            payloads = [self._export_voice_style(str(s), onnx_dir=str(self.onnx_dir)) for s in sources]
            payload = {**payloads[0], **{
                key: {"data": np.mean([np.asarray(p[key]["data"], np.float32) for p in payloads], axis=0).tolist(),
                      "dims": payloads[0][key]["dims"]}
                for key in ("style_ttl", "style_dp")}}
            cache.write_text(json.dumps(payload), encoding="utf-8")
        with self.lock:
            self.voices[name] = self._style_from_payload({**payload, "speed_scale": self.clone_pace})
            self.recordings[name] = audio_path

    def remove_voice(self, name: str) -> None:
        with self.lock:
            for kept in (self.voices, self.recordings, self.closer, self.match_again, self.match_failed):
                kept.pop(name, None)

    def _text_ids(self, text: str, language: str) -> np.ndarray:
        """Text as the numbers the model reads, by the same steps as a reading."""
        from blue_onnx import prepare_text_for_synthesis, strip_lang_tags_from_phoneme_string, tag_latin_runs

        phonemizer = self._phonemizer()
        with self.lock:
            self._read_with(phonemizer)
            tagged = tag_latin_runs(prepare_text_for_synthesis(text, lang=language, mark_slow=False), language)
            phonemes = strip_lang_tags_from_phoneme_string(self.tts.g2p.phonemize(tagged, lang=language))
            return self.tts.text_processor([phonemes], [language], self.tts.affricate_ligatures, self.tts.lang_tags)[0][0]

    def _closer(self, name: str):
        """The voice tuned to its recording (bluev3_match.py) and its share of the guidance: made on first
        use, then kept on disk. The plain voice where there is nothing to tune to, and for the next
        MATCH_RETRY_SECONDS after a match failed (a full GPU, no internet): reading goes on without it."""
        import bluev3_match

        def stamp_now():
            """When the voice's recording was made, or None once the voice is deleted (call with self.lock held)."""
            recording = self.recordings.get(name)
            return recording.stat().st_mtime_ns if recording and recording.exists() else None

        gone = ValueError(f"The voice '{name}' was deleted or re-recorded while its closer match was being made, "
                          "so the match was thrown away. Read again to use the current recording.")
        with self.match_lock:
            with self.lock:
                recording, stamp, plain = self.recordings.get(name), stamp_now(), (self.voices.get(name), 1.0)
                known, style = self.closer.get(name, (None, None))
            if stamp is None:
                raise gone
            if known != stamp:
                cache = recording.with_suffix(".bluev3-match.json")
                payload = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
                made_by = {"match": bluev3_match.VERSION, "recording": stamp}
                make = any(payload.get(key) != value for key, value in made_by.items())
                if make:
                    if time.monotonic() < self.match_again.get(name, 0):
                        return plain
                    payload, why = self._make_match(name, recording)
                style = None
                if payload and "style_ttl" in payload:
                    style = self._style_from_payload({**payload, "speed_scale": self.clone_pace})
                # Deleting a voice calls remove_voice, which takes this lock, and then removes its files. So
                # either the voice is seen to be gone here, or what is written here is removed with the rest.
                with self.lock:
                    if stamp_now() != stamp:
                        raise gone
                    if payload is None:
                        self.match_again[name] = time.monotonic() + self.MATCH_RETRY_SECONDS
                        self.match_failed[name] = why
                        return plain
                    if make:
                        cache.write_text(json.dumps({**payload, **made_by}), encoding="utf-8")
                    self.closer[name] = stamp, style
                    self.match_failed.pop(name, None)
            return plain if style is None else (style, bluev3_match.GUIDANCE)

    def _make_match(self, name: str, recording: Path) -> tuple[dict | None, str]:
        """A voice file; one without a style where there is nothing to tune to; None and the reason if it failed."""
        import bluev3_match

        short = None
        try:
            if OnDemand.before_load:
                short = OnDemand.before_load(self)
            return {**bluev3_match.closer_style(recording, self._text_ids, self.onnx_dir), "model": self.tts.release["model"]}, ""
        except bluev3_match.NothingToMatch as e:
            print(f"[bluev3] {name}: no closer match, {e}", flush=True)
            return {}, ""
        except Exception as e:  # the reading matters more than how close the voice is
            print(f"[WARN] {name}: making a closer match failed, so it is read in the plain voice: {e}", flush=True)
            full = "The GPU's memory is full." if "out of memory" in str(e).lower() else ""
            return None, short or full or (str(e).strip().splitlines() or [type(e).__name__])[0][:200]
        finally:
            if OnDemand.after_match:
                OnDemand.after_match(self)

    def reading_note(self, voice: str, match=False, **_) -> dict | None:
        """What the listener should know about the reading just made: its closer match failed, and why.
        The server doesn't keep such a reading for the next request."""
        reason = self.match_failed.get(voice) if match else None
        return {"kind": "match_failed", "voice": voice, "reason": reason} if reason else None

    @staticmethod
    def _phonemizer(phonemes=hebrew_phonemes.DEFAULT):
        # The package's own setting drops typed niqqud; this one lets it decide a word's vowels.
        return hebrew_phonemes.load(phonemes, niqqud="use")

    def _read_with(self, phonemizer) -> None:
        """Called with the lock held. The package's text front end keeps the first model it was given, so a
        later choice has to reach it too."""
        self.tts.g2p.renikud = phonemizer
        front = getattr(self.tts.g2p, "site_front", None)
        if front:
            front()._renikud = phonemizer

    def diacritize(self, text: str, phonemes=hebrew_phonemes.DEFAULT) -> str:
        return self._phonemizer(phonemes).vocalize(text)

    def synthesize(self, text, voice, speed, language="he", steps=8, guidance=4.0, seed=None,
                   phonemes=hebrew_phonemes.DEFAULT, match=False, **_):
        if language not in self.LANGUAGES:
            raise ValueError(f"BlueV3 doesn't read '{language}'")
        phonemizer = self._phonemizer(phonemes)  # before the lock: the first use may download it
        closer = match and voice in self.recordings  # the built-in voices have no recording to tune to
        style, share = self._closer(voice) if closer else (self.voices[voice], 1.0)
        pace = self.HEBREW_PACE if language == "he" else 1.0
        if language == "he":
            text = self.LATIN_AFTER_PREFIX.sub(r"\1 ", text)  # the dash is read as a break: "ב- what's up"
        with self.lock:
            self._read_with(phonemizer)
            if seed is not None:
                np.random.seed(seed)  # the flow starts from np.random noise
            audio, _ = self.tts(text, lang=language, style=style, total_step=int(steps),
                                cfg_scale=float(guidance) * share, speed=speed * pace, normalize_text=True,
                                silence_duration=PAUSE_SECONDS)
        audio = shorten_edges(audio[0] if audio.ndim == 2 else audio, self.sample_rate, self.EDGE_SILENCE)
        return self._limit_peak(audio).astype(np.float32)


class KokoroEngine:
    """Kokoro-82M fine-tuned on SASPEECH (one male voice). Non-commercial license (inherited from the
    dataset). It came with Phonikud for the pronunciation and now has the app's models, which write the
    same sounds: on MILIM-Bench (1,653 sentences) Phonikud reads 43% right, RenikudPlus 72%, KolAI 73%."""

    name = "kokoro"
    readings_version = 2  # 2: RenikudPlus or KolAI instead of Phonikud
    label = "Kokoro"
    custom_voices = False
    uses_niqqud = True
    reads_stress = True
    model_dir = ROOT / "models" / "kokoro-hebrew"
    # Kokoro's English voice styles have the same shape and read Hebrew clearly with this
    # model (Whisper heard 85-98% of words alone, 98-100% blended 50/50 with Shaul).
    # name -> (English voice, its share; the rest is Shaul). Needs voices-english.bin
    # (voices-v1.0.bin from the kokoro-onnx releases).
    EXTRA_VOICES = {
        "heart": ("af_heart", 1.0), "emma": ("bf_emma", 1.0), "michael": ("am_michael", 1.0),
        # The ones that sound least like those and like one another, at most 0.70 alike. af_bella isn't
        # here: with this model she is Heart (0.85, and two readings by one voice are 0.82).
        "alice": ("bf_alice", 1.0), "lewis": ("bm_lewis", 1.0), "onyx": ("am_onyx", 1.0), "puck": ("am_puck", 1.0),
        "heart_shaul": ("af_heart", 0.5), "emma_shaul": ("bf_emma", 0.5), "michael_shaul": ("am_michael", 0.5),
    }

    def __init__(self):
        import onnxruntime as rt
        from kokoro_onnx import Kokoro

        print("Loading Kokoro (CPU)...")
        ensure_model("kokoro-hebrew", "kokoro-hebrew/kokoro.onnx")
        # Explicit CPU session: kokoro-onnx otherwise tries every provider onnxruntime-gpu
        # lists, and TensorRT/cuDNN DLLs aren't installed here.
        session = rt.InferenceSession(str(self.model_dir / "kokoro.onnx"), providers=["CPUExecutionProvider"])
        self.kokoro = Kokoro.from_session(
            session, str(self.model_dir / "voices-hebrew.bin"), vocab_config=str(self.model_dir / "config.json")
        )
        self.sample_rate = 24000
        self.lock = threading.Lock()
        self.voices = {v.removeprefix("he_"): v for v in self.kokoro.get_voices()}
        self.voices.update(self._extra_voices())
        self.builtin_voices = set(self.voices)
        self.synthesize("שלום", next(iter(self.voices)), 1.0)  # warm-up

    def _extra_voices(self) -> dict:
        try:
            path = ensure_model("kokoro-english-voices", "kokoro-hebrew/voices-english.bin")
        except Exception as e:  # optional: without it Kokoro has Shaul only
            print(f"[WARN] Kokoro: English voice styles unavailable ({e}), only Shaul is available")
            return {}
        english, shaul = np.load(path), np.load(self.model_dir / "voices-hebrew.bin")["he_shaul"]
        return {
            name: (share * english[voice] + (1 - share) * shaul).astype(np.float32)
            for name, (voice, share) in self.EXTRA_VOICES.items()
        }

    def add_voice(self, name: str, audio_path: Path) -> None:
        raise NotImplementedError("Kokoro has fixed voices")

    def remove_voice(self, name: str) -> None:
        pass

    @staticmethod
    def _phonemizer(phonemes=hebrew_phonemes.DEFAULT):
        return hebrew_phonemes.load(phonemes, niqqud="use")  # typed niqqud decides a word's reading

    def diacritize(self, text: str, phonemes=hebrew_phonemes.DEFAULT) -> str:
        return self._phonemizer(phonemes).vocalize(text)

    def _phonemes(self, text: str, g2p) -> str:
        """English runs go through espeak (en-us), which kokoro-onnx ships: the Hebrew models pass
        Latin letters through raw, and Kokoro mumbled English and the words around it (Whisper:
        "ב-WhatsApp אתמול" heard as "בעץ פתמול"; with espeak, right)."""
        def hebrew(piece: str, english: str = "") -> None:
            piece = re.sub(r"[-־](?=.)", " ", piece)  # Kokoro has no "-": it would join two words
            if not piece.strip():
                return
            if not piece.endswith(("-", "־")):
                out.append(g2p.phonemize(piece))
                return
            # "ב-" is a part of the English word after it, with no stress of its own. The model sees that
            # word, to know "ב-" for a prefix, and gives it back as it is
            *said, prefix = g2p.phonemize(piece + english).removesuffix(english).rstrip("-־ ").split(" ")
            out.extend(said)
            joined.append(prefix.replace("ˈ", ""))

        out, joined, pos = [], [], 0
        for m in LATIN_RUN.finditer(text):
            hebrew(text[pos : m.start()], m.group(0))
            out.append("".join(joined) + self.kokoro.tokenizer.phonemize(m.group(0), "en-us"))
            joined.clear()
            pos = m.end()
        hebrew(text[pos:])
        return " ".join(" ".join(out + joined).split())

    option_specs = [PHONEMES, rng("blend", 0, 0, 100, 5)]

    def _style(self, voice: str, blend: int):
        """blend: percent of Shaul (the Hebrew-trained voice) mixed into the chosen voice."""
        style = self.voices[voice]
        if not blend:
            return style
        if isinstance(style, str):
            style = self.kokoro.get_voice_style(style)
        shaul = self.kokoro.get_voice_style("he_shaul")
        return ((1 - blend / 100) * style + blend / 100 * shaul).astype(np.float32)

    def synthesize(self, text, voice, speed, blend=0, phonemes=hebrew_phonemes.DEFAULT, **_):
        g2p = self._phonemizer(phonemes)
        parts = []
        with self.lock:
            style = self._style(voice, blend)
            for chunk in split_sentences(text, max_chars=300):
                samples, self.sample_rate = self.kokoro.create(
                    self._phonemes(chunk, g2p), voice=style, speed=speed, is_phonemes=True
                )
                parts.append(samples)
        return join_with_pauses(parts, self.sample_rate)


class PokkaEngine(OnDemand):
    """Pokka 1.1 (large, 8-bit): Arabic dialects. In a blind test of 6 Levantine sentences in a cloned
    voice 3 sounded like good Levantine and all 6 like the speaker (Replica Harf SY: 5 and 6; Pokka's own
    "mini": 2 and 5). It reads English too, and has no Hebrew.

    It reads on an NVIDIA GPU about 10 times faster than on the CPU, in 1.1 GB, so it does that while there
    is room. "Loaded" means on the GPU: the CPU one (0.7 GB of normal memory) is always there, and reads
    when the GPU is full, missing or fails."""

    name = "pokka"
    label = "Pokka"
    custom_voices = True
    uses_niqqud = False
    native_speed = False
    arabic_first = no_hebrew = reads_on_cpu = True
    sample_rate = 24000
    DIALECTS = {"levantine": "ar-LEV", "standard": "ar-MSA", "egyptian": "ar-EG", "gulf": "ar-GLF", "maghrebi": "ar-MAG"}
    TRIES = 6
    option_specs = [choice("dialect", list(DIALECTS), "levantine"), rng("temperature", 0.25, 0.0, 1.0, 0.05), SEED]

    def __init__(self):
        from pokka import PokkaTTS

        print("Loading Pokka (CPU)...")
        self.folder = ensure_model("pokka", "pokka/pokka-q8/model.safetensors").parent
        self.tts = PokkaTTS.from_pretrained(self.folder, backend="cpu")
        self.gpu_tts = None
        self.lock = threading.RLock()
        self.voices = {"female": "ar"}  # its one Arabic voice; the others are speakers of other languages
        self.builtin_voices = set(self.voices)
        load_custom_voices(self)

    def _load(self) -> None:
        from pokka import PokkaTTS

        self.gpu_tts = PokkaTTS.from_pretrained(self.folder, backend="cuda")

    def _unload(self) -> None:
        self.gpu_tts = None

    def ensure_loaded(self) -> None:
        """Call with self.lock held. Onto the GPU if there is room (under a second); if not, it stays on the CPU."""
        if not self.loaded:
            if not gpu.device().startswith("cuda"):
                return
            full = OnDemand.before_load(self) if OnDemand.before_load else None
            if full:
                print(f"[load] {self.label}: stays on the CPU. {full}", flush=True)
                return
        try:
            super().ensure_loaded()
        except Exception:  # logged there, and kept in load_error
            pass

    def add_voice(self, name: str, audio_path: Path) -> None:
        cache = audio_path.with_suffix(".pokka.npy")
        if is_fresh(cache, audio_path):
            latents = np.load(cache)
        else:
            with self.lock:
                latents = self.tts.encode_voice(audio_path)  # the first 10 s of speech
            np.save(cache, latents)
        with self.lock:
            self.voices[name] = latents

    def remove_voice(self, name: str) -> None:
        with self.lock:
            self.voices.pop(name, None)

    def diacritize(self, text: str) -> str:
        return text

    @staticmethod
    def max_seconds(text: str) -> float:
        """The longest a good reading of this text gets: normal ones take 0.07 s per letter, 0.14 for a few words."""
        return 0.8 + 0.1 * len(text)

    def _read(self, text: str, *settings) -> np.ndarray:
        self.ensure_loaded()
        if self.loaded:
            try:
                return self._generate(self.gpu_tts, text, *settings)
            except ValueError:  # the text's fault, not the GPU's
                raise
            except Exception as e:
                print(f"[WARN] {self.label}: failed on the GPU ({e}), so it reads on the CPU", flush=True)
                self.unload()
        return self._generate(self.tts, text, *settings)

    def _generate(self, tts, text: str, voice, dialect: str, temperature: float, seed: int) -> np.ndarray:
        if re.search("[ء-ي]", text):
            language = {"lang": "ar", "variety": self.DIALECTS[dialect]}
        elif re.search("[א-ת]", text):
            raise ValueError("Pokka reads Arabic and English, not Hebrew. Choose another engine for Hebrew text.")
        else:
            language = {"lang": "en"}
        # Sentences come out the same length every time (40 of 40), but a word or two alone can run on
        # into babble ("مرحبا": 3 of 8 readings to the length cap), so a reading too long for its text is made again.
        tries = []
        for i in range(self.TRIES):
            audio, _ = tts.generate(text, voice=voice, temp=temperature, seed=seed + i, **language)
            if len(audio) / self.sample_rate <= self.max_seconds(text):
                return audio
            tries.append(audio)
        return min(tries, key=len)

    def synthesize(self, text, voice, speed, dialect="levantine", temperature=0.25, seed=None, **_):
        with self.lock:
            parts = [self._read(chunk, self.voices[voice], dialect, temperature, 470 if seed is None else seed)
                     for chunk in split_sentences(text, max_chars=300)]
            self.last_used = time.monotonic()
        audio = join_with_pauses(parts, self.sample_rate)
        if speed != 1.0:
            from speed import change_speed

            audio = change_speed(audio, self.sample_rate, speed)
        return audio


OMNIVOICE_AGES = ["", "child", "teenager", "young adult", "middle-aged", "elderly"]
OMNIVOICE_PITCHES = ["", "very low pitch", "low pitch", "moderate pitch", "high pitch", "very high pitch"]
OMNIVOICE_ACCENTS = ["", "american accent", "british accent", "australian accent", "canadian accent", "indian accent",
                     "russian accent", "chinese accent", "japanese accent", "korean accent", "portuguese accent"]
WORKER_OPTIONS = {
    # design_*: words OmniVoice accepts as its instruct, for designed voices and clones
    # steps below 16 cut sentence endings; F5 sway at -0.3 or above garbles speech (Whisper)
    "omnivoice": [rng("steps", 32, 16, 64, 4), rng("guidance", 2.0, 0.0, 4.0, 0.1), SEED,
                  toggle("denoise", True), toggle("postprocess", True),
                  choice("design_age", OMNIVOICE_AGES), choice("design_pitch", OMNIVOICE_PITCHES),
                  toggle("design_whisper"), choice("design_accent", OMNIVOICE_ACCENTS)],
    "higgs": [rng("temperature", 0.8, 0.1, 1.5, 0.05), rng("top_p", 0.95, 0.5, 1.0, 0.01),
              rng("top_k", 50, 0, 200, 5), SEED],
    # sampling off is the adapter card's greedy decoding (and the fast CUDA-graph path)
    # needs: only works with that toggle on (the UI greys it out otherwise)
    "qwen": [PHONEMES, toggle("sampling"), {**rng("temperature", 0.9, 0.1, 1.5, 0.05), "needs": "sampling"},
             {**rng("top_p", 1.0, 0.5, 1.0, 0.01), "needs": "sampling"},
             rng("repetition_penalty", 1.0, 1.0, 1.5, 0.05), {**SEED, "needs": "sampling"}],
    # temperature: the checkpoint's own 0.6
    "magpie": [PHONEMES, rng("temperature", 0.6, 0.1, 1.5, 0.05), rng("top_k", 80, 1, 200, 1),
               rng("guidance", 2.5, 1.0, 5.0, 0.1), SEED],
    "f5": [rng("steps", F5_STEPS, 16, 64, 4), rng("guidance", 2.0, 1.0, 3.0, 0.1), rng("sway", -1.0, -1.0, -0.5, 0.1), SEED],
    "vibevoice": [rng("guidance", 1.3, 1.0, 1.4, 0.05), rng("steps", 10, 5, 30, 1), SEED, toggle("retake", True)],
    # Ming: direction only works with a recorded voice, and the effect is weak in testing
    "ming": [rng("guidance", 2.0, 1.0, 4.0, 0.1), rng("temperature", 0.0, 0.0, 1.0, 0.1), text("direction"), SEED],
    # Drama: top_k 0 is no cap; retake reads again when a take ends after the first clause
    "drama": [rng("temperature", 1.0, 0.5, 1.5, 0.05), rng("top_p", 0.9, 0.5, 1.0, 0.05),
              rng("top_k", 0, 0, 200, 1), SEED, toggle("retake", True)],
    # Breeze: temperature 1.1 raises the floor between words; guidance only works with an instruction
    "breeze": [rng("temperature", 0.9, 0.5, 1.1, 0.05), rng("top_k", 50, 10, 200, 10),
               rng("repetition_penalty", 1.1, 1.0, 1.3, 0.05), text("instruction"),
               {**rng("guidance", 4.0, 1.0, 6.0, 0.5), "needs": "instruction"}, SEED],
}
WORKER_OPTIONS["zonos3"] = [SEED]
WORKER_OPTIONS["voxtream"] = [toggle("clean", True), SEED]  # clean: Sidon on the voice's recording
WORKER_OPTIONS["voxtream3"] = [PHONEMES, toggle("clean", True), SEED]
WORKER_OPTIONS["harf"] = [rng("steps", 16, 16, 64, 4), rng("guidance", 2.0, 0.0, 4.0, 0.1), SEED, toggle("denoise", True)]
# The lists are also in workers/qwen_arabic_worker.py. Temperature: at 0.3 readings ran on, at 0.9 more words were wrong
WORKER_OPTIONS["qwenarabic"] = [
    choice("dialect", ["levantine", "palestinian", "lebanese", "syrian", "egyptian", "gulf", "saudi", "emirati", "yemeni",
                       "maghrebi", "standard"], "levantine"),
    choice("emotion", ["", "elation", "affection", "contentment", "surprise", "sadness", "anger", "awe"]),
    rng("temperature", 0.6, 0.4, 1.0, 0.05), SEED]
WORKER_OPTIONS["vibevoice7b"] = WORKER_OPTIONS["vibevoice"]
WORKER_OPTIONS["breezefast"] = WORKER_OPTIONS["breeze"]


class RemoteEngine(OnDemand):
    """An engine served by a worker process in its own conda env (see workers/).

    The worker protocol: GET /info, POST /synthesize {text, voice, speed} -> WAV,
    POST /voices {name, path}, DELETE /voices/{name}, POST /shutdown. Text is split into
    sentences here and sent one at a time; speed is applied here if the worker can't do it.
    The worker process starts on the first reading; unloading stops it, which frees all of its
    GPU memory."""

    uses_niqqud = False  # these models read the text as-is; there's no niqqud step to preview
    ONE_LANGUAGE = {"f5"}  # two models, Hebrew and English: a sentence mixing them comes out wrong
    ENGLISH_ONLY = {"vibevoice", "vibevoice7b"}  # trained on English and Chinese, Hebrew is accented
    NO_HEBREW = {"ming", "breeze", "breezefast"}  # Hebrew text comes out as nonsense
    ARABIC_FIRST = {"harf", "qwenarabic"}  # Levantine Arabic; English is fine, Hebrew often isn't
    STRIPS_NIQQUD = {"voxtream3"}  # its phonemizer removes typed niqqud
    # QwenTTS-he ends a reading by itself after about 13 s, with or without the fast decode loop.
    # All 24 readings of up to 150 characters finished; at 170 the clone stopped early on both test texts.
    MAX_CHARS = {"qwen": 120}
    READINGS_VERSIONS = {"voxtream3": 2, "harf": 2}  # no pauses inside a year; no cut endings

    def __init__(self, name: str, label: str, env: str, script: str, port: int, startup_timeout: float, info: dict):
        """info: what the worker's /info will say, to list the engine before it loads."""
        self.name, self.label = name, label
        self.one_language = name in self.ONE_LANGUAGE
        self.english_only = name in self.ENGLISH_ONLY
        self.no_hebrew = name in self.NO_HEBREW
        self.arabic_first = name in self.ARABIC_FIRST
        self.strips_niqqud = name in self.STRIPS_NIQQUD
        self.option_specs = WORKER_OPTIONS.get(name, [])
        self.readings_version = self.READINGS_VERSIONS.get(name, 1)
        self.env, self.script, self.port = env, script, port
        self.url = f"http://127.0.0.1:{port}"
        self.startup_timeout = startup_timeout
        self.process = None
        self.lock = threading.RLock()
        if not self._python().exists():
            raise RuntimeError(f"conda env '{self.env}' not found")
        self.sample_rate, self.native_speed, self.custom_voices = (
            info["sample_rate"], info["native_speed"], info["custom_voices"])
        self.builtin_voices = set(info["builtin_voices"])
        self.voices = dict.fromkeys([*info["builtin_voices"], *(custom_voice_names() if self.custom_voices else [])])

    def _start(self) -> None:
        if self._info() is None:  # not already running: start it
            python = self._python()
            if not python.exists():
                raise RuntimeError(f"conda env '{self.env}' not found")
            print(f"Starting {self.label} worker (env '{self.env}', port {self.port})...")
            self.process = subprocess.Popen(
                [str(python), "-X", "utf8", str(ROOT / "workers" / self.script.split()[0]), *self.script.split()[1:],
                 "--port", str(self.port)],
                cwd=str(ROOT),
            )

    def _python(self) -> Path:
        return ENVS_DIR / self.env / ("python.exe" if os.name == "nt" else "bin/python")

    def _load(self) -> None:
        self._start()
        self.wait_ready()

    def _unload(self) -> None:
        # /shutdown also stops a worker this server didn't start (one left running earlier).
        try:
            requests.post(f"{self.url}/shutdown", timeout=5)
        except requests.RequestException:
            pass
        if self.process and self.process.poll() is None:
            try:
                self.process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self.process = None
        deadline = time.monotonic() + 20
        while self._info() is not None and time.monotonic() < deadline:
            time.sleep(0.5)

    def _info(self):
        try:
            return requests.get(f"{self.url}/info", timeout=2).json()
        except (requests.RequestException, ValueError):
            return None

    def wait_ready(self) -> "RemoteEngine":
        deadline = time.monotonic() + self.startup_timeout
        while (info := self._info()) is None:
            if self.process and self.process.poll() is not None:
                raise RuntimeError(f"{self.label} worker exited with code {self.process.returncode}")
            if time.monotonic() > deadline:
                raise RuntimeError(f"{self.label} worker didn't start within {self.startup_timeout:.0f}s")
            time.sleep(1)
        self.sample_rate = info["sample_rate"]
        self.builtin_voices = set(info["builtin_voices"])
        self.native_speed = info["native_speed"]
        self.custom_voices = info["custom_voices"]
        # Custom voices stay listed while they are registered below (F5 transcribes each one,
        # which takes a while): a reading started meanwhile waits for the lock, not "No voice".
        self.voices = dict.fromkeys([*info["voices"], *(custom_voice_names() if self.custom_voices else [])])
        self.loaded = True  # so the voices below are registered now
        self.last_used = time.monotonic()
        if self.custom_voices:
            load_custom_voices(self)  # the worker knows no custom voices until we register them
        return self

    def stop(self) -> None:
        if self.process and self.process.poll() is None:
            self.process.terminate()

    def add_voice(self, name: str, audio_path: Path) -> None:
        with self.lock:
            if self.loaded:  # else it's registered when the worker starts again
                r = requests.post(f"{self.url}/voices", json={"name": name, "path": str(audio_path)}, timeout=600)
                if r.status_code != 200:
                    raise RuntimeError(self._detail(r))
            self.voices[name] = None

    def remove_voice(self, name: str) -> None:
        with self.lock:
            if self.loaded:
                requests.delete(f"{self.url}/voices/{name}", timeout=30)
            self.voices.pop(name, None)

    def diacritize(self, text: str) -> str:
        return text

    @staticmethod
    def _detail(r) -> str:
        """Why a worker refused: its JSON detail, or the plain text a crash inside it answers with."""
        try:
            detail = r.json().get("detail")
        except (ValueError, AttributeError):
            detail = None
        detail = str(detail or r.text.strip()[:300] or f"HTTP {r.status_code}")
        if "out of memory" in detail.lower():
            return "not enough GPU memory. Unload another engine (Status page) and try again."
        return detail

    def _ask_worker(self, body: dict):
        """One sentence from the worker. A worker that died (killed for memory, a crash) is
        started again once, instead of failing every reading until someone unloads the engine."""
        for attempt in (1, 2):
            self.ensure_loaded()
            try:
                return requests.post(f"{self.url}/synthesize", json=body, timeout=600)
            except requests.ConnectionError:
                print(f"[load] {self.label}: the worker stopped answering", flush=True)
                self._unload()
                self.loaded = False
                if attempt == 2:
                    raise RuntimeError(f"{self.label} stopped while reading, twice. It may not fit in the free GPU memory.")
            except requests.Timeout:
                raise RuntimeError(f"{self.label} took more than 10 minutes on one sentence.")

    def _prepare(self, chunk: str, language: str) -> tuple[str, dict]:
        """A sentence as the worker gets it, and settings for it beyond the engine's options."""
        return chunk, {}

    def synthesize(self, text, voice, speed, language="he", **options):
        options = {spec["key"]: options[spec["key"]] for spec in self.option_specs if spec["key"] in options}
        parts = []
        with self.lock:
            self.ensure_loaded()
            for chunk in split_sentences(text, self.MAX_CHARS.get(self.name, 200)):
                chunk, extra = self._prepare(chunk, language)
                body = {"text": chunk, "voice": voice, "speed": speed if self.native_speed else 1.0,
                        "options": {**options, **extra}}
                r = self._ask_worker(body)
                if r.status_code != 200:
                    raise RuntimeError(f"{self.label}: {self._detail(r)}")
                audio, _ = sf.read(io.BytesIO(r.content), dtype="float32")
                parts.append(audio)
            self.last_used = time.monotonic()
        audio = join_with_pauses(parts, self.sample_rate)
        if speed != 1.0 and not self.native_speed:
            from speed import change_speed

            audio = change_speed(audio, self.sample_rate, speed)
        return audio


class MlxChatterboxEngine(RemoteEngine):
    """Chatterbox on a Mac through MLX (workers/mlx_worker.py), about 3 times as fast as PyTorch on
    mps. The niqqud and the speech-token cap are added here as ChatterboxEngine adds them, so the
    preview shows what it reads and the worker needs neither Dicta nor chatterbox_fixes."""

    uses_niqqud = True

    def __init__(self, *args):
        super().__init__(*args)
        from chatterbox_fixes import DICTA_MODEL, is_arabic, speech_token_ratio
        from dicta_onnx import Dicta

        from model_files import ensure as ensure_model
        from niqqud import RespectfulDicta

        self.dicta = RespectfulDicta(Dicta(str(ensure_model("dicta", DICTA_MODEL))))  # CPU, small
        self._is_arabic, self._speech_token_ratio = is_arabic, speech_token_ratio

    def diacritize(self, text: str) -> str:
        return self.dicta.add_diacritics(text)

    def _prepare(self, chunk: str, language: str) -> tuple[str, dict]:
        if language == "he" and self._is_arabic(chunk):
            language = "ar"
        if language == "he":
            chunk = self.diacritize(chunk)
        return chunk, {"language": language, "speech_ratio": self._speech_token_ratio(chunk)}


class ZonosEngine:
    """Zonos-Hebrew running elsewhere (Docker on another machine), reached through its
    Gradio API. Set ZONOS_URL to point at it. License: check Zonos-Hebrew's (likely
    non-commercial) before commercial use."""

    name = "zonos"
    label = "Zonos"
    hebrew_only = True
    option_specs = [
        choice("emotion", ["neutral", "happy", "sad", "angry", "fear", "surprise"], "neutral"),
        rng("pitch_std", 45.0, 0.0, 300.0, 5.0),  # Zonos's own default and range
        rng("guidance", 2.0, 1.0, 5.0, 0.1),
        SEED,  # None: the fixed 420, which decides the default voice
    ]
    custom_voices = True
    uses_niqqud = False  # Zonos reads plain Hebrew text through its own phonemizer
    strips_niqqud = True  # and garbles pointed text, so niqqud is removed before sending
    sample_rate = 44100
    model_choice = "notmax123/Zonos-Hebrew"
    default_rate = 15.0  # Zonos's speaking_rate (phonemes/sec) at speed 1.0
    seed = 420  # fixed: without a reference recording, the seed decides the voice
    # Gradio inputs e1..e8 = happiness, sadness, disgust, fear, surprise, anger, other, neutral
    EMOTIONS = {
        "happy": [0.9, 0.05, 0.05, 0.05, 0.05, 0.05, 0.1, 0.1],
        "sad": [0.05, 0.9, 0.05, 0.05, 0.05, 0.05, 0.1, 0.1],
        "angry": [0.05, 0.05, 0.05, 0.05, 0.05, 0.9, 0.1, 0.1],
        "fear": [0.05, 0.05, 0.05, 0.9, 0.05, 0.05, 0.1, 0.1],
        "surprise": [0.05, 0.05, 0.05, 0.05, 0.9, 0.05, 0.1, 0.1],
    }

    def __init__(self, url: str):
        from gradio_client import Client, handle_file

        print(f"Connecting to Zonos at {url}...")
        self._handle_file = handle_file
        self.client = Client(url, verbose=False)
        self.lock = threading.Lock()
        self.voices: dict[str, Path | None] = {"default": None}
        self.builtin_voices = {"default"}
        load_custom_voices(self)

    def add_voice(self, name: str, audio_path: Path) -> None:
        self.voices[name] = audio_path  # uploaded with each request; Zonos encodes it itself

    def remove_voice(self, name: str) -> None:
        self.voices.pop(name, None)

    def diacritize(self, text: str) -> str:
        return strip_niqqud(text)

    def _generate(self, text: str, voice: str, speed: float, emotion: str, pitch_std: float, guidance: float,
                  seed: int) -> np.ndarray:
        speaker = self.voices[voice]
        unconditional = [] if emotion in self.EMOTIONS else ["emotion"]
        if speaker is None:
            unconditional.append("speaker")
        e = self.EMOTIONS.get(emotion, [1.0, 0.05, 0.05, 0.05, 0.05, 0.05, 0.1, 0.2])
        path, _ = self.client.predict(
            model_choice=self.model_choice, text=text, language="he",
            speaker_audio=self._handle_file(str(speaker)) if speaker else None, prefix_audio=None,
            **{f"e{i}": v for i, v in enumerate(e, 1)},
            # Measured: audio length goes roughly with rate^-0.5 (rate x1.5 -> 18% shorter), and
            # rates far from 15 drag or stop helping. So the rate covers sqrt of the speed
            # change and synthesize() time-stretches the other sqrt.
            speaking_rate=float(np.clip(self.default_rate * speed, 5.0, 30.0)),
            pitch_std=pitch_std, cfg_scale=guidance,
            seed=seed, randomize_seed=False, unconditional_keys=unconditional,
            api_name="/generate_audio",
        )
        audio, self.sample_rate = sf.read(path, dtype="float32")
        return audio.mean(axis=1) if audio.ndim == 2 else audio

    def synthesize(self, text, voice, speed, emotion="neutral", pitch_std=45.0, guidance=2.0, seed=None, **_):
        text = strip_niqqud(text)  # Zonos's phonemizer falls apart on pointed text
        parts = []
        with self.lock:
            for chunk in split_sentences(text):
                try:
                    parts.append(self._generate(chunk, voice, speed, emotion, pitch_std, guidance,
                                                self.seed if seed is None else seed))
                except Exception as e:  # network or remote failure: report it like a worker
                    raise RuntimeError(f"Zonos: {e}") from e
        audio = join_with_pauses(parts, self.sample_rate)
        if speed != 1.0:
            from speed import change_speed

            audio = change_speed(audio, self.sample_rate, speed**0.5)
        return audio


# Zonos-Hebrew is optional: off unless ZONOS_URL (or server.py --zonos-url) points at its
# Gradio server, e.g. http://<docker-host>:7860/ (docker/zonos-hebrew).
ZONOS_URL = os.environ.get("ZONOS_URL", "")

WORKERS = [
    # name, label, conda env, script (and its arguments), port offset from the server's port,
    # startup timeout (first run downloads/loads weights). Offsets keep each server instance's
    # workers apart: server 8010 -> workers 8031 to 8047 (34 is Chatterbox on a Mac).
    ("omnivoice", "OmniVoice", "omnivoice", "omnivoice_worker.py", 21, 600),
    ("higgs", "Higgs", "higgs", "higgs_worker.py", 22, 600),
    ("qwen", "QwenTTS-he", "qwentts", "qwen_worker.py", 23, 600),
    ("magpie", "Magpie-TTS Hebrew", "magpie", "magpie_worker.py", 24, 600),
    ("f5", "F5-TTS Hebrew", "f5", "f5_worker.py", 25, 600),
    # VibeVoice runs in OmniVoice's env (same transformers); the first start downloads 5 / 19 GB
    ("vibevoice", "VibeVoice 1.5B", "omnivoice", "vibevoice_worker.py --size 1.5b", 26, 1800),
    ("vibevoice7b", "VibeVoice 7B", "omnivoice", "vibevoice_worker.py --size 7b", 27, 1800),
    ("ming", "Ming-3.0-tts", "ming", "ming_worker.py", 28, 600),
    # The first start downloads about 40 GB and converts it, which needs about 32 GB of system memory
    ("drama", "Fish Audio Drama 3", "drama", "drama_worker.py", 29, 3600),
    # One process each: fast holds about twice the GPU memory for about 7 times the speed
    ("breeze", "Breeze TTS 2", "breeze", "breeze_worker.py", 30, 1800),
    ("breezefast", "Breeze TTS 2 Fast", "breeze", "breeze_worker.py --fast", 31, 1800),
    # Its C++ server is built in the Docker image, or on a Mac by tools/build_zonos3_mac.sh
    # (ZONOS3_SERVER); the worker itself needs nothing the server's env doesn't have
    ("zonos3", "ZONOS3-Mini", "voice", "zonos3_worker.py", 32, 900),
    ("voxtream", "voxtream2-he", "voxtream", "voxtream_worker.py", 33, 900),
    ("voxtream3", "VoXtream3", "voxtream3", "voxtream3_worker.py", 35, 900),
    # OmniVoice trained further on Levantine Arabic, in OmniVoice's env
    ("harf", "Replica Harf SY", "omnivoice", "harf_worker.py", 36, 900),
    # Qwen3-TTS trained further on Arabic dialects and emotions, in QwenTTS-he's env; a 4.5 GB download
    ("qwenarabic", "Qwen3-TTS Arabic", "qwentts", "qwen_arabic_worker.py", 37, 1200),
]
# On a Mac with the 'mlx' env (requirements/mac/mlx.txt), Chatterbox, OmniVoice and Drama 3 run on
# MLX (workers/mlx_worker.py) instead: 1.9 to 3.4 times as fast as PyTorch there, and Drama 3 at all.
MLX = sys.platform == "darwin" and (ENVS_DIR / "mlx").exists()
if MLX:
    MLX_WORKERS = {
        "omnivoice": ("omnivoice", "OmniVoice", "mlx", "mlx_worker.py --model omnivoice", 21, 600),
        "drama": ("drama", "Fish Audio Drama 3", "mlx", "mlx_worker.py --model drama", 29, 3600),  # 24 GB download
    }
    WORKERS = [MLX_WORKERS.get(w[0], w) for w in WORKERS]
    WORKERS.append(("chatterbox", "Chatterbox", "mlx", "mlx_worker.py --model chatterbox", 34, 600))
    WORKER_OPTIONS["chatterbox"] = ChatterboxEngine.option_specs
    # mlx-audio's OmniVoice has no denoise or postprocess switch
    WORKER_OPTIONS["omnivoice"] = [o for o in WORKER_OPTIONS["omnivoice"] if o["key"] not in ("denoise", "postprocess")]
ZONOS3_SERVER = Path(os.environ.get("ZONOS3_SERVER", "/opt/zonos3/zonos3-server"))
# Engines that only exist in the Docker image (and ZONOS3-Mini on a Mac where it was built), or whose
# env may not have been made: left out quietly where what they need is missing, instead of a
# warning at every start.
WORKER_NEEDS = {"zonos3": ZONOS3_SERVER, "voxtream": ENVS_DIR / "voxtream",
                "voxtream3": ENVS_DIR / "voxtream3"}
# What each worker's /info says, for listing it while it's unloaded (see the worker's own voices).
HIGGS_PRESETS = ROOT / "models" / "higgs-voices"  # optional, see the README
VIBEVOICE_INFO = {"sample_rate": 24000, "native_speed": False, "custom_voices": True,
                  "builtin_voices": ["alice", "carter", "frank", "maya", "samuel"]}
BREEZE_INFO = {"sample_rate": 24000, "native_speed": False, "custom_voices": True, "builtin_voices": ["default"]}
WORKER_INFO = {
    "omnivoice": {"sample_rate": 24000, "native_speed": True, "custom_voices": True, "builtin_voices": ["female", "male"]},
    "higgs": {"sample_rate": 24000, "native_speed": False, "custom_voices": True,
              "builtin_voices": [p.stem for p in sorted(HIGGS_PRESETS.glob("*.wav"))]},
    "qwen": {"sample_rate": 24000, "native_speed": False, "custom_voices": True, "builtin_voices": ["female", "male"]},
    "magpie": {"sample_rate": 22050, "native_speed": False, "custom_voices": False,
               "builtin_voices": ["female1", "female1-he", "female2", "female3", "female4", "female5", "male1", "male1-he",
                                  "male2", "male3", "male4", "male5", "voice1", "voice2", "voice3"]},
    "f5": {"sample_rate": 24000, "native_speed": True, "custom_voices": True, "builtin_voices": []},
    "vibevoice": VIBEVOICE_INFO,
    "vibevoice7b": VIBEVOICE_INFO,
    "ming": {"sample_rate": 44100, "native_speed": False, "custom_voices": True,
             "builtin_voices": ["emma", "george", "charlotte"]},
    "drama": {"sample_rate": 44100, "native_speed": False, "custom_voices": True, "builtin_voices": ["default"]},
    "breeze": BREEZE_INFO,
    "breezefast": BREEZE_INFO,
    "zonos3": {"sample_rate": 44100, "native_speed": True, "custom_voices": True, "builtin_voices": []},
    "voxtream": {"sample_rate": 24000, "native_speed": False, "custom_voices": True, "builtin_voices": []},
    "voxtream3": {"sample_rate": 24000, "native_speed": True, "custom_voices": True, "builtin_voices": []},
    "harf": {"sample_rate": 24000, "native_speed": True, "custom_voices": True, "builtin_voices": ["female", "male"]},
    "qwenarabic": {"sample_rate": 24000, "native_speed": False, "custom_voices": True, "builtin_voices": ["female", "male"]},
}


if MLX:  # none of the three has a speed setting in mlx-audio: the server stretches the audio
    WORKER_INFO["omnivoice"] = {**WORKER_INFO["omnivoice"], "native_speed": False}
    WORKER_INFO["chatterbox"] = {"sample_rate": 24000, "native_speed": False, "custom_voices": True,
                                 "builtin_voices": ["default"]}


def engine_enabled(name: str) -> bool:
    """VOICE_ENGINES, e.g. "lightblue,kokoro,qwen,magpie", limits which engines start (and so
    which models get downloaded); unset means all."""
    wanted = os.environ.get("VOICE_ENGINES", "").replace(" ", "")
    return not wanted or name in wanted.split(",")


def load_engines(device: str, server_port: int, zonos_url: str = ZONOS_URL) -> dict:
    """The CPU engines load here; GPU engines are only listed and load when first used.
    LightBlue comes first in the list: it's the fastest and the UI's default."""
    workers = []
    for name, label, env, script, offset, timeout in WORKERS:
        if not engine_enabled(name) or (name in WORKER_NEEDS and not WORKER_NEEDS[name].exists()):
            continue
        try:
            kind = MlxChatterboxEngine if name == "chatterbox" else RemoteEngine
            workers.append(kind(name, label, env, script, server_port + offset, timeout, WORKER_INFO[name]))
        except Exception as e:
            print(f"[WARN] {label} isn't available: {e}")

    engines = {}
    factories = [("lightblue", LightBlueEngine), ("blue25", BlueTTS25Engine), ("bluev3", BlueV3Engine),
                 ("kokoro", KokoroEngine), ("pokka", PokkaEngine),
                 *([] if MLX else [("chatterbox", lambda: ChatterboxEngine(device))])]
    if zonos_url:
        factories.append(("zonos", lambda: ZonosEngine(zonos_url)))
    for name, factory in factories:
        if not engine_enabled(name):
            continue
        try:
            engine = factory()
            engines[engine.name] = engine
        except Exception as e:  # keep serving with whatever engine did load
            print(f"[WARN] engine failed to load: {e}")

    engines.update((worker.name, worker) for worker in workers)
    if not engines:
        raise RuntimeError("No TTS engine could be loaded.")
    return engines


def stop_workers(engines: dict) -> None:
    for engine in engines.values():
        if isinstance(engine, RemoteEngine):
            engine.stop()


def default_device() -> str:
    import gpu

    return gpu.device().removesuffix(":0")  # "cuda", "mps" or "cpu"
