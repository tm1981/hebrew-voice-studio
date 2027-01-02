"""Local Hebrew TTS API over several engines: LightBlue, Blue 2.5 and Kokoro (fast, CPU),
Chatterbox (GPU), OmniVoice, Higgs, QwenTTS-he, Magpie and F5-TTS (GPU workers in their own conda envs, which
this server starts and stops itself), and optionally Zonos-Hebrew on another machine (its address is set on the web UI's
Settings screen, or with --zonos-url / ZONOS_URL; off when not set).

Run:
    conda activate voice
    python server.py                         # port 8010, Chatterbox on GPU 0
    set TTS_DEVICE=cuda:1 & python server.py --port 8011

Voices are addressed as "<engine>/<name>", e.g. "lightblue/noa" or "chatterbox/default".
Custom voices: drop a clean 10-15s recording of one speaker (wav/mp3/flac/ogg) into
voices/ and restart, or upload it from the web UI. It becomes a voice in every engine
that can clone (all but Kokoro and Magpie).

Access: requests from this PC need nothing. Anything else (LAN, phone, other tools) needs
the API key, sent as "Authorization: Bearer <key>", "X-API-Key: <key>" or ?api_key=<key>.
The key comes from --api-key or TTS_API_KEY, else it's generated once into api_key.txt.
--no-auth turns the check off.

Text: every request goes through the pronunciation dictionary (pronunciations.json) and,
unless "normalize": false, Hebrew normalization of numbers, dates, currency and
abbreviations (text_prep.py). [הפסקה 2] inserts a pause; with "dialogue": true, lines like
"נועה: ..." are read by the voice in "speakers" (script.py).

Library and cache: readings made through /tts/stream (the web UI) are saved in
outputs/library with their sentences, for replay, download and per-sentence editing, and
an identical request is replayed from there. /tts and /v1 use a memory cache instead.

Endpoints:
    GET    /                                             -> web UI
    GET    /health
    GET    /voices                                       -> [{"id", "engine", "name", "builtin", "options"}]
    GET    /options                                      -> {engine: [setting specs]}; a request's "options"
                                                            can leave any out (see "api_default" there)
    POST   /voices  (multipart: name, files)             -> add a custom voice (1-5 clips) to every cloning engine
    DELETE /voices/{name}
    POST   /diacritize {"text": "...", "engine": "lightblue"} -> {"text": "<with niqqud>"}
    POST   /tts {"text": "...", "voice": "lightblue/noa", "speed": 1.0, "format": "wav"|"mp3"} -> audio
    POST   /tts/stream (same body)                       -> audio sentence by sentence (see tts_stream)
    GET    /tts?text=...&voice=...&speed=...             -> audio (handy for browsers)
    POST   /prepare {"text": "..."}                      -> the text as engines will receive it
    POST   /speakers {"text": "..."}                     -> speaker names for dialogue mode
    GET    /library, /library/{id}, /library/{id}/audio?format=mp3, /library/{id}/sentences/{n}
    POST   /library/{id}/sentences/{n} {"text"?}         -> regenerate (or edit) one sentence
    DELETE /library/{id}
    GET    /presets  /  PUT /presets {"name", "settings"}  /  DELETE /presets/{name}
    GET    /podcasts  /  PUT /podcasts {"name", "speakers", "lines"}  /  DELETE /podcasts?name=...
    POST   /documents (multipart: file, settings)        -> background job; GET /jobs/{id}, /documents/{id}/zip
    POST   /voices/check (multipart: files)              -> recording quality warnings
    GET    /status                                       -> engines, GPU, library, jobs
    GET    /engines/info                                 -> what each engine can do, from tests (engine_info.json)
    GET    /gpu/memory                                   -> used and total GPU memory, or null without a GPU
    GET    /settings/auto  /  PUT /settings/auto {"arabic": "harf"} -> the engine for each language in "auto/..." voices
    GET    /settings/zonos  /  PUT /settings/zonos {"url"} -> connect to / drop Zonos-Hebrew (saved in settings.json)
    POST   /engines/{name}/unload, /engines/{name}/load  -> free / take a GPU engine's memory (it also
                                                            loads by itself on its next request)
    POST   /gpu/free                                     -> unload every GPU engine that isn't busy
    GET    /settings/auto-unload  /  PUT {"minutes"}     -> unload GPU engines unused that long (0 = off)
    PUT    /settings/keep-loaded {"engine", "keep"}      -> load a GPU engine at startup and never auto-unload it
    GET    /settings/voices  /  PUT {"default", "openai"} -> default voice; what OpenAI voice names play
    GET    /settings/api-key  /  PUT {"key"}             -> show the API key; set it ("" = a new random one)
    GET    /backup?library=true  /  POST /restore (file)  -> one zip of your data; add a backup back
    GET    /pronunciations                               -> {"word": "reading", ...}
    PUT    /pronunciations {"word", "reading"}  /  DELETE /pronunciations/{word}
    POST   /v1/audio/speech                              -> OpenAI-compatible TTS (see openai_speech)
    POST   /v1/audio/transcriptions (file)               -> OpenAI-compatible speech-to-text (Hebrew Whisper)
    GET    /v1/models, /v1/audio/voices, /v1/audio/models
    GET    /docs                                         -> interactive Swagger UI

Home Assistant: a Wyoming protocol server on port 10200 (--wyoming-port, 0 = off) for speech
and speech-to-text (stt.py; --stt-model, "off" = no speech-to-text); see wyoming_service.py.
"""
import subprocess
import sys

# LightBlue opens its files without an encoding, which on Windows means the Hebrew ANSI
# codepage and a crash. Re-run in Python's UTF-8 mode rather than depend on PYTHONUTF8.
if not sys.flags.utf8_mode:
    try:
        sys.exit(subprocess.call([sys.executable, "-X", "utf8", *sys.argv]))
    except KeyboardInterrupt:  # Ctrl+C reaches the child too; it shuts itself down
        sys.exit(130)

import os
from pathlib import Path

# Self-contained: model downloads (Hugging Face, torch hub) go into models/ in this folder, not
# the user's profile. Set before torch/transformers are imported; the workers inherit it.
for _var, _dir in (("HF_HOME", "hf"), ("TORCH_HOME", "torch")):
    os.environ.setdefault(_var, str(Path(__file__).resolve().parent / "models" / _dir))

import argparse
import atexit
import io
import ipaddress
import json
import re
import secrets
import threading
import time
import traceback
from typing import Any, Iterator
from urllib.parse import quote

import numpy as np
import soundfile as sf
import torch
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field, model_validator

import backup
import gpu
from chatterbox_fixes import DEFAULT_TEMPERATURE
from paths import DATA_DIR
from engines import (
    ROOT,
    VOICE_EXTENSIONS,
    VOICES_DIR,
    clean_options,
    default_device,
    discard_voice_stash,
    level,
    load_engines,
    options_to_save,
    prepared_clip,
    readings_versions,
    remove_voice_files,
    restore_voice_files,
    saved_options,
    split_sentences,
    stash_voice_files,
    stop_workers,
    voice_clips,
    with_defaults,
)
from documents import MAX_DOCUMENT_CHARS, Jobs, extract_text, split_chapters, zip_chapters
from engines import check_recording
from library import SENTENCE_GAP, Library, MemoryCache, cache_key, to_rate
from auto_voice import AutoEngine
import podcast
from script import LINE_PAUSE, PARAGRAPH_PAUSE, detect_speakers, line_pieces, parse, word_map
from stt import BUILTIN_MODELS, DEFAULT_MODEL as DEFAULT_STT_MODEL, SpeechToText, decode_audio
from text_prep import Dictionary, prepare, prepare_for

parser = argparse.ArgumentParser()
parser.add_argument("--host", default="127.0.0.1")
parser.add_argument("--port", type=int, default=8010)  # 8000 is taken by a Windows service here
parser.add_argument("--api-key", default=os.environ.get("TTS_API_KEY"), help="key required off this PC")
parser.add_argument("--no-auth", action="store_true", help="accept requests from anywhere without a key")
parser.add_argument("--zonos-url", default=None,
                    help="Zonos-Hebrew Gradio server, e.g. http://<docker-host>:7860/ (\"\" turns it off). "
                         "Without it: the address saved in the web UI, else ZONOS_URL")
parser.add_argument("--lan-needs-key", action="store_true", help="also require the key from the home network")
parser.add_argument("--wyoming-port", type=int, default=int(os.environ.get("WYOMING_PORT", 10200)),
                    help="Wyoming protocol port for Home Assistant (0 turns it off)")
parser.add_argument("--stt-model", default=None,
                    help="Whisper model for speech-to-text (Hugging Face id; \"off\" turns it off). Without it: "
                         "the model picked in Settings, else STT_MODEL, else ivrit-ai/whisper-large-v3-turbo")
args = parser.parse_args()

DEVICE = os.environ.get("TTS_DEVICE", default_device())
VOICE_NAME = re.compile(r"^[\w\- ]{1,40}$")  # \w covers Hebrew letters
DEFAULT_VOICE = "chatterbox/default"  # kept for API clients written before LightBlue
MAX_CLIPS = 5
API_KEY_FILE = DATA_DIR / "api_key.txt"
LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost"}


def docker_gateway() -> str | None:
    """Inside a Docker container, the bridge's gateway address. Requests that Docker's userland
    proxy forwards (IPv6, some setups) arrive from it whatever their real origin, so it can't
    count as the home network."""
    if not os.path.exists("/.dockerenv"):
        return None
    try:
        for line in open("/proc/net/route").read().splitlines()[1:]:
            fields = line.split()
            if fields[1] == "00000000":  # the default route
                return str(ipaddress.IPv4Address(int(fields[2], 16).to_bytes(4, "little")))
    except (OSError, IndexError, ValueError):
        pass
    return None


DOCKER_GATEWAY = docker_gateway()


def trusted_client(host: str) -> bool:
    """This PC always; the home network (192.168.x.x, 10.x, 172.16-31.x) unless --lan-needs-key."""
    if host in LOCAL_HOSTS:
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    if ip.version == 6 and ip.ipv4_mapped:  # ::ffff:172.17.0.1 is 172.17.0.1
        ip = ip.ipv4_mapped
    if DOCKER_GATEWAY and ip == ipaddress.ip_address(DOCKER_GATEWAY):
        return False
    return ip.is_loopback or (not args.lan_needs_key and ip.is_private and not ip.is_link_local)


# A home-network name for this server: an IP address, localhost, a one-word machine name, or
# .local/.lan/.home/.internal/.home.arpa; more with TTS_ALLOWED_HOSTS="voice.example.com,...".
LOCAL_NAME = re.compile(r"^(?:[a-z0-9-]+|[a-z0-9.-]+\.(?:local|lan|home|internal|home\.arpa))$", re.I)
EXTRA_HOSTS = {h.strip().lower() for h in os.environ.get("TTS_ALLOWED_HOSTS", "").split(",") if h.strip()}


def keyless_request(request: Request) -> bool:
    """May this request skip the key? It must come from a trusted address (trusted_client) and,
    since that address may be a browser on the home network visiting some other site:
    - name the server by a home-network name (Host), not a public domain, which is how a
      DNS-rebinding page would reach it;
    - if it comes from a web page (Origin), from this server's own pages, not another site
      posting a form to it.
    Apps, scripts and Home Assistant send no Origin; requests with the key skip all this."""
    if not request.client or not trusted_client(request.client.host):
        return False
    host = request.headers.get("host", "").lower()
    name = host[1:].split("]")[0] if host.startswith("[") else host.rsplit(":", 1)[0]
    try:
        ipaddress.ip_address(name)
    except ValueError:
        if not (LOCAL_NAME.match(name) or name in EXTRA_HOSTS or host in EXTRA_HOSTS):
            return False
    origin = request.headers.get("origin")
    return origin is None or origin.split("://", 1)[-1].lower() == host


OPEN_PATHS = {"/", "/favicon.ico", "/docs", "/openapi.json", "/health"}  # the UI page asks for the key itself


def load_api_key() -> str | None:
    if args.no_auth:
        return None
    if args.api_key:
        return args.api_key
    if not API_KEY_FILE.exists():
        API_KEY_FILE.write_text(secrets.token_urlsafe(24), encoding="utf-8")
    return API_KEY_FILE.read_text(encoding="utf-8").strip()


API_KEY = load_api_key()  # replaced when the key is changed from the web UI (set_api_key)
dictionary = Dictionary()
library = Library()
api_cache = MemoryCache()
jobs = Jobs(DATA_DIR / "jobs.json")  # its reader is set below, with the reading pipeline
PRESETS_FILE = DATA_DIR / "presets.json"
podcasts = podcast.Store(DATA_DIR / "podcasts.json")
SETTINGS_FILE = DATA_DIR / "settings.json"  # settings changed from the web UI


def load_settings() -> dict:
    return json.loads(SETTINGS_FILE.read_text(encoding="utf-8")) if SETTINGS_FILE.exists() else {}


# Zonos address: --zonos-url, else the one saved from the web UI, else ZONOS_URL; empty = off.
zonos_url = args.zonos_url if args.zonos_url is not None else load_settings().get("zonos_url", os.environ.get("ZONOS_URL", ""))
engines = load_engines(DEVICE, args.port, zonos_url)
auto = AutoEngine(engines, load_settings().get("auto_engines", {}))
if auto.available():  # Hebrew and Arabic engines are both there
    engines["auto"] = auto
# Speech-to-text model: --stt-model, else the one picked in Settings, else STT_MODEL; "off" in
# --stt-model or STT_MODEL turns speech-to-text off.
stt_requested = (args.stt_model if args.stt_model is not None else os.environ.get("STT_MODEL", DEFAULT_STT_MODEL)).strip()
stt_model_fixed = args.stt_model is not None  # then Settings shows the model but can't switch it
if stt_requested.lower() in ("", "off", "none"):
    stt = None
else:
    saved_stt_model = None if stt_model_fixed else load_settings().get("stt_model")
    if saved_stt_model not in (*BUILTIN_MODELS, stt_requested):
        saved_stt_model = None
    stt = SpeechToText(DEVICE, saved_stt_model or stt_requested)


def gpu_parts() -> dict:
    """The engines plus speech-to-text: everything that can be loaded, unloaded and kept loaded."""
    parts = {name: engine for name, engine in engines.items() if engine is not auto}
    return {**parts, "stt": stt} if stt else parts
zonos_state = {"url": zonos_url, "error": "Couldn't connect at startup." if zonos_url and "zonos" not in engines else None}
atexit.register(stop_workers, engines)
app = FastAPI(title="Hebrew TTS")
if API_KEY:
    print(f"API key for requests from outside the home network: {API_KEY}  (also in {API_KEY_FILE.name})")


API_KEY_PATTERN = re.compile(r"^[A-Za-z0-9_\-.~]{16,128}$")


class ApiKeySetting(BaseModel):
    key: str = ""  # empty: generate a new random key


@app.get("/settings/api-key")
def api_key_settings():
    """The key, for the web UI (anyone who can call this already has access). fixed: it comes
    from --api-key / TTS_API_KEY and can't be changed here."""
    return {"enabled": API_KEY is not None, "key": API_KEY, "fixed": bool(args.api_key), "file": str(API_KEY_FILE)}


@app.put("/settings/api-key")
def set_api_key(body: ApiKeySetting):
    """Replace the key (saved to api_key.txt, used at once). Clients using the old key stop working."""
    global API_KEY
    if API_KEY is None:
        raise HTTPException(409, "The server runs with --no-auth; there's no key to change.")
    if args.api_key:
        raise HTTPException(409, "The key is set with --api-key or TTS_API_KEY; change it there.")
    key = body.key.strip() or secrets.token_urlsafe(24)
    if not API_KEY_PATTERN.match(key):
        raise HTTPException(400, "A key is 16 to 128 letters, digits, - _ . or ~.")
    API_KEY_FILE.write_text(key, encoding="utf-8")
    API_KEY = key
    return api_key_settings()


@app.middleware("http")
async def require_api_key(request: Request, call_next):
    """Requests from this PC and the home network pass (see keyless_request); others need the
    key. Compared in constant time."""
    path = request.url.path
    open_path = path in OPEN_PATHS or path.startswith("/fonts/")
    if API_KEY and not open_path and not keyless_request(request):
        auth = request.headers.get("authorization", "")
        given = (
            request.headers.get("x-api-key")
            or (auth[7:] if auth.lower().startswith("bearer ") else "")
            or request.query_params.get("api_key", "")
        )
        if not secrets.compare_digest(given.encode(), API_KEY.encode()):
            return JSONResponse({"detail": "Missing or wrong API key"}, status_code=401)
    return await call_next(request)


class TTSRequest(BaseModel):
    text: str = Field("", max_length=5000)  # needed unless there are "lines"
    voice: str = DEFAULT_VOICE
    language: str = "he"
    speed: float = Field(1.0, ge=0.5, le=2.0)
    format: str = Field("wav", pattern="^(wav|mp3|flac|opus|pcm)$")
    # Per-engine settings, {engine: {key: value}}; the keys each engine takes are in GET /options.
    # Missing keys get the setting's "api_default" if it has one, else its "default".
    options: dict[str, dict[str, Any]] = {}
    # Silence between sentences, seconds.
    sentence_pause: float = Field(SENTENCE_GAP, ge=0.0, le=2.0)
    # Older form of a few of those settings, still accepted: Chatterbox and Zonos.
    exaggeration: float = Field(0.5, ge=0.0, le=2.0)
    cfg_weight: float = Field(0.5, ge=0.0, le=1.0)
    temperature: float = Field(DEFAULT_TEMPERATURE, ge=0.05, le=2.0)
    emotion: str = Field("neutral", pattern="^(neutral|happy|sad|angry|fear|surprise)$")
    # Numbers, dates, currency and abbreviations into words (the dictionary always applies).
    normalize: bool = True
    # "שם: טקסט" lines read by the voice mapped to each speaker (see script.py).
    dialogue: bool = False
    speakers: dict[str, str] = {}
    # A podcast, in place of text and voice: [{"voice", "text", "speaker": a name, optional}] (podcast.py).
    lines: list[podcast.Line] = Field([], max_length=podcast.MAX_LINES)
    title: str = Field("", max_length=60)  # the reading's name in the library; its first line without it
    # Reuse an identical earlier reading (library or memory cache) instead of generating.
    use_cache: bool = True
    # Time every word with Whisper after its sentence is read (about 0.1 s each, and the speech-
    # to-text model in memory), so the page marks the word being heard. Off: it estimates.
    word_timing: bool = False

    @model_validator(mode="after")
    def text_or_lines(self):
        if self.lines:
            if sum(len(line.text) for line in self.lines) > podcast.MAX_CHARS:
                raise ValueError(f"A podcast can have up to {podcast.MAX_CHARS} characters.")
            self.text, self.voice, self.dialogue = podcast.as_text(self.lines), self.lines[0].voice, False
        elif not self.text:
            raise ValueError("There's no text to read.")
        return self

    def settings(self) -> dict:
        """What's saved with a library item and reused when a sentence is regenerated. Settings
        left at their defaults are left out, so readings made before they existed keep their
        cache keys."""
        out = self.model_dump(exclude={"text", "format", "use_cache", "lines", "title"})
        out["options"] = options_to_save(self.options, option_specs(
            self.voice, *self.speakers.values(), *(line.voice for line in self.lines), auto_options=self.options.get("auto")))
        if not out["options"]:
            out.pop("options")
        if self.sentence_pause == SENTENCE_GAP:
            out.pop("sentence_pause")
        if not self.word_timing:
            out.pop("word_timing")
        return out

    def engine_options(self, engine) -> dict:
        """The settings for one engine, cleaned against its specs (older fields as defaults)."""
        legacy = {"exaggeration": self.exaggeration, "cfg_weight": self.cfg_weight,
                  "temperature": self.temperature, "emotion": self.emotion}
        specs = getattr(engine, "option_specs", [])
        given = with_defaults(specs, self.options.get(engine.name, {}))
        return clean_options(specs, {**{k: v for k, v in legacy.items() if engine.name in ("chatterbox", "zonos")}, **given})


def option_specs(*voice_ids: str, auto_options: dict | None = None) -> dict[str, list[dict]]:
    """{engine: its settings} for the engines of these voices."""
    names = {voice_id.rpartition("/")[0] or "chatterbox" for voice_id in voice_ids}
    if "auto" in names and "auto" in engines:
        names |= auto.engines_used(auto_options)
    return {name: getattr(engines[name], "option_specs", []) for name in names if name in engines}


class DiacritizeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)
    engine: str = "chatterbox"
    normalize: bool = True
    options: dict[str, dict[str, Any]] = {}  # as TTSRequest: the pronunciation model changes the niqqud


class PrepareRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)
    normalize: bool = True


class PronunciationRequest(BaseModel):
    word: str = Field(..., min_length=1, max_length=60)
    reading: str = Field(..., min_length=1, max_length=200)


# Engines come out at their own loudness (one sentence: LightBlue -15 dBFS, Chatterbox -20,
# Kokoro -25), so every sentence is leveled: switching engines or voices keeps the volume.
OUTPUT_RMS, OUTPUT_PEAK = 0.125, 0.95  # about -18 dBFS


def synthesize(engine, voice: str, text: str, req: TTSRequest) -> np.ndarray:
    """Run an engine with the request's settings, mapping failures to HTTP errors."""
    try:
        audio = engine.synthesize(text, voice, req.speed, language=req.language, **req.engine_options(engine))
        return level(np.asarray(audio, dtype=np.float32), OUTPUT_RMS, OUTPUT_PEAK)
    except ValueError as e:  # e.g. a language this engine doesn't support
        raise HTTPException(400, str(e))
    except RuntimeError as e:  # a worker or remote engine failed or went away
        raise HTTPException(502, str(e))
    except Exception as e:  # anything else still reaches the user as a message, not a cut connection
        traceback.print_exc()
        raise HTTPException(500, f"{engine.label}: {str(e) or type(e).__name__}")


def resolve_voice(voice_id: str):
    """'lightblue/noa' -> (engine, 'noa'). A bare name means a Chatterbox voice."""
    engine_name, _, name = voice_id.rpartition("/")
    engine = engines.get(engine_name or "chatterbox")
    if engine is None or name not in engine.voices:
        raise HTTPException(400, f"No voice '{voice_id}'. Available: {', '.join(v['id'] for v in list_voices())}")
    return engine, name


def resample(audio: np.ndarray, sample_rate: int, target: int) -> np.ndarray:
    if sample_rate == target:
        return audio
    import librosa

    return librosa.resample(audio, orig_sr=sample_rate, target_sr=target)


def encode(audio: np.ndarray, sample_rate: int, fmt: str) -> bytes:
    """wav, mp3, flac; opus (Ogg, 48 kHz); pcm (raw 16-bit little-endian, 24 kHz, as OpenAI sends)."""
    if fmt == "pcm":
        pcm = np.clip(resample(audio, sample_rate, 24000), -1.0, 1.0)
        return (pcm * 32767).astype("<i2").tobytes()
    buf = io.BytesIO()
    if fmt == "opus":
        sf.write(buf, resample(audio, sample_rate, 48000), 48000, format="OGG", subtype="OPUS")
    else:
        sf.write(buf, audio, sample_rate, format=fmt.upper())
    return buf.getvalue()


MEDIA_TYPES = {"wav": "audio/wav", "mp3": "audio/mpeg", "flac": "audio/flac", "opus": "audio/ogg", "pcm": "audio/pcm"}


# Where a sentence is cut because its language changes: shorter than between sentences
INSIDE_PAUSE = 0.05


def segments(req: TTSRequest) -> list[tuple]:
    """The text in order: ("pause", seconds) | ("speech", voice_id, text, joint). An auto voice is
    already the voice of the engine that reads each part. joint, to the part before it: "turn" (another
    voice was asked for), or for an auto voice "inside" a sentence, "sentence", "line" or "paragraph"."""
    out, last = [], {}  # last: per voice, what its last part was, so an English line stays with the speaker's engine
    parsed = podcast.segments(req.lines) if req.lines else parse(req.text, req.voice, req.dialogue, req.speakers)
    for seg in parsed:
        if seg[0] == "pause":
            out.append(seg)
            continue
        engine, name = resolve_voice(seg[1])  # 400 now for an unknown voice, not halfway through
        if engine is not auto:
            out.append((*seg, "turn"))
            continue
        parts, last[seg[1]] = auto.route(seg[2], req.options.get("auto"), last.get(seg[1]))
        for part_engine, text, joint in parts:
            voice_id = auto.voice_in(part_engine, name)
            resolve_voice(voice_id)
            out.append(("speech", voice_id, text, joint or "turn"))
    return out


def plan(req: TTSRequest) -> list[tuple]:
    """The reading as [("speech", voice_id, sentence) | ("pause", seconds)]: dialogue and
    pause markers resolved, dictionary and normalization applied, split into sentences."""
    items = []
    joints = {"turn": req.sentence_pause + LINE_PAUSE, "line": req.sentence_pause + LINE_PAUSE,
              "paragraph": req.sentence_pause + PARAGRAPH_PAUSE, "inside": INSIDE_PAUSE}
    for seg in segments(req):
        if seg[0] == "pause":
            items.append(seg)
            continue
        engine, _ = resolve_voice(seg[1])
        if items and items[-1][0] == "speech" and seg[3] in joints:  # the next speaker: a new line
            items.append(("pause", round(joints[seg[3]], 2)))
        for piece, extra in line_pieces(prepare_for(engine, seg[2], dictionary, req.normalize)):
            items += [("speech", seg[1], s) for s in split_sentences(piece)]
            if extra:
                items.append(("pause", round(req.sentence_pause + extra, 2)))
    if not any(i[0] == "speech" for i in items):
        raise HTTPException(400, "There's no text to read.")
    return items


def request_key(req: TTSRequest, items: list[tuple]) -> str:
    used = {i[1].rpartition("/")[0] or "chatterbox" for i in items if i[0] == "speech"}
    changed = readings_versions(used, engines)
    return cache_key(items=items, **req.settings(), **({"versions": changed} if changed else {}))


def reading_note(item: tuple, req: TTSRequest) -> dict | None:
    """Right after speak_item: what went less than well ({"kind": "match_failed", "voice", "reason"}), or
    None. A reading with a note isn't kept for the next identical request."""
    engine, voice = resolve_voice(item[1])
    note = getattr(engine, "reading_note", None)
    return note(voice, **req.engine_options(engine)) if note else None


def speak_item(item: tuple, req: TTSRequest) -> tuple[np.ndarray, int]:
    engine, voice = resolve_voice(item[1])
    return synthesize(engine, voice, item[2], req), engine.sample_rate


def assemble(results: list[tuple], gap: float = SENTENCE_GAP) -> tuple[np.ndarray, int]:
    """results: [(item, audio, sample_rate)] -> one track at the highest sample rate used
    (a dialogue can mix engines), with a short gap between sentences and pauses as given."""
    rate = max(sr for item, _, sr in results if item[0] == "speech")
    parts, previous_speech = [], False
    for item, audio, sr in results:
        if item[0] == "pause":
            parts.append(np.zeros(int(rate * item[1]), dtype=np.float32))
            previous_speech = False
            continue
        if previous_speech:
            parts.append(np.zeros(int(rate * gap), dtype=np.float32))
        parts.append(to_rate(audio, sr, rate).astype(np.float32))
        previous_speech = True
    return np.concatenate(parts), rate


def pause_frame(seconds: float) -> bytes:
    return frame(b"p", json.dumps({"seconds": seconds}).encode())


def item_summary(meta: dict) -> list[dict]:
    return [{k: i.get(k) for k in ("kind", "text", "voice", "seconds", "start", "words")} for i in meta["items"]]


def readalong(req: TTSRequest, items: list[tuple]) -> list[list]:
    """The typed text as the page shows it while the reading plays: [[piece, first, last]] where
    first and last are the [item index, word index] the piece was read as (None for spaces and
    anything not read). Pause markers and speaker names are left out; a part whose sentences
    don't add up to its words (a word cut at max_chars) is shown without marking."""
    out, speech = [], [k for k, item in enumerate(items) if item[0] == "speech"]
    taken = 0
    for seg in segments(req):
        if seg[0] == "pause":
            continue
        spoken = prepare_for(resolve_voice(seg[1])[0], seg[2], dictionary, req.normalize).split()
        owners = []  # spoken word n -> (item index, word index in that sentence)
        while len(owners) < len(spoken) and taken < len(speech):
            k = speech[taken]
            taken += 1
            owners += [[k, w] for w in range(len(items[k][2].split()))]
        if out:
            out.append([" " if seg[3] in ("inside", "sentence") else "\n", None, None])
        if len(owners) != len(spoken):
            out.append([seg[2], None, None])
            continue
        out += [[piece, owners[r[0]], owners[r[1]]] if r else [piece, None, None] for piece, r in word_map(seg[2], spoken)]
    return out


def time_words(req: TTSRequest, audio: np.ndarray, rate: int, text: str) -> list | None:
    """Word times for one sentence when the request asks for them and speech-to-text is on."""
    if not (req.word_timing and stt):
        return None
    try:
        return stt.word_times(audio, rate, text)
    except Exception as e:  # marking words is a nicety; the reading must not fail over it
        print(f"[words] timing failed: {e}", flush=True)
        return None


@app.get("/", include_in_schema=False)
def web_ui():
    # no-cache: browsers revalidate, so an updated page shows on reload, not an old cached copy
    return FileResponse(ROOT / "web" / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/fonts/{name}", include_in_schema=False)
def web_font(name: str):
    """The UI's default fonts, bundled so the page works without internet (tools/fetch_fonts.py)."""
    path = ROOT / "web" / "fonts" / name
    if not re.fullmatch(r"[\w.-]+\.(woff2|css)", name) or not path.is_file():
        raise HTTPException(404, "No such font file.")
    return FileResponse(path, headers={"Cache-Control": "max-age=604800"})


@app.get("/health")
def health():
    return {
        "status": "ok",
        "device": DEVICE,
        "gpu": gpu.name() if DEVICE != "cpu" else None,
        "engines": {e.name: {"label": e.label, "sample_rate": e.sample_rate} for e in engines.values()},
    }


@app.get("/voices")
def list_voices():
    return [
        {
            "id": f"{e.name}/{name}",
            "engine": e.name,
            "engine_label": e.label,
            "name": name,
            "builtin": name in e.builtin_voices,
            "options": [spec["key"] for spec in getattr(e, "option_specs", [])],
            "hebrew_only": getattr(e, "hebrew_only", False),  # English in the text comes out wrong
            "one_language": getattr(e, "one_language", False),  # Hebrew or English, not both in a sentence
            "english_only": getattr(e, "english_only", False),  # Hebrew in the text is accented and less exact
            "no_hebrew": getattr(e, "no_hebrew", False),  # Hebrew in the text comes out as nonsense
            "arabic_first": getattr(e, "arabic_first", False),  # made for Arabic, Hebrew often comes out wrong
            "reads_stress": getattr(e, "reads_stress", False),  # U+05AB on a letter sets the word's stress
        }
        for e in engines.values()
        for name in e.voices
    ]


@app.get("/options")
def list_options():
    """Each engine's settings: [{key, type: range|select|toggle|seed, default, min, max, step, choices}].
    "api_default", where it differs from the web UI's "default": what a request without the setting gets."""
    return {e.name: getattr(e, "option_specs", []) for e in engines.values()}


@app.get("/engines/info")
def engines_info():
    """What each engine can do, from our tests and the owner's listening: engine_info.json."""
    return json.loads((ROOT / "engine_info.json").read_text(encoding="utf-8"))


@app.post("/voices")
def add_voice(name: str = Form(...), files: list[UploadFile] = File(...)):
    """One recording, or up to MAX_CLIPS recordings of the same speaker (stored as a folder)."""
    name = name.strip()
    builtin = {n for e in engines.values() for n in e.builtin_voices}
    if not VOICE_NAME.match(name) or name in builtin:
        raise HTTPException(400, "Voice name must be 1-40 letters, digits, spaces, - or _, and not a built-in voice.")
    if len(files) > MAX_CLIPS:
        raise HTTPException(400, f"Upload at most {MAX_CLIPS} recordings per voice.")
    suffixes = [os.path.splitext(f.filename or "")[1].lower() for f in files]
    if any(s not in VOICE_EXTENSIONS for s in suffixes):
        raise HTTPException(400, f"Upload {', '.join(sorted(VOICE_EXTENSIONS))} files.")
    clips = [f.file.read(MAX_UPLOAD_BYTES + 1) for f in files]
    if any(len(c) > MAX_UPLOAD_BYTES for c in clips):
        raise HTTPException(413, f"A recording is over {MAX_UPLOAD_BYTES // 2**20} MB.")
    for engine in engines.values():
        engine.remove_voice(name)
    old = stash_voice_files(name)  # a voice being replaced comes back if the new recording is no good

    def keep_old(why: str):
        for engine in engines.values():
            engine.remove_voice(name)
        restore_voice_files(name, old)
        if old:
            try:
                register_voice(name)
            except Exception as e:
                print(f"[WARN] voice '{name}': could not bring back the earlier recording: {e}")
        reason = f": {why.rstrip('.')}." if why else "."
        raise HTTPException(400, "Could not read that recording" + reason + (" The voice was left as it was." if old else ""))

    VOICES_DIR.mkdir(exist_ok=True)
    if len(files) == 1:
        (VOICES_DIR / f"{name}{suffixes[0]}").write_bytes(clips[0])
    else:
        folder = VOICES_DIR / name
        folder.mkdir()
        for i, (clip, suffix) in enumerate(zip(clips, suffixes), 1):
            (folder / f"clip{i}{suffix}").write_bytes(clip)
    try:
        errors = register_voice(name)
    except Exception as e:
        keep_old(str(e) or "the file isn't audio the app can open")
    if not any(name in e.voices for e in engines.values()):
        keep_old("; ".join(errors.values()))
    discard_voice_stash(old)
    for label, error in errors.items():
        print(f"[WARN] {label}: voice '{name}' not added: {error}")
    return list_voices()


def register_voice(name: str) -> dict[str, str]:
    """Hands a custom voice's recordings (already in voices/) to every engine that clones
    voices. Returns {engine label: error} for engines that couldn't use them; raises if the
    recordings can't be read at all."""
    clip = prepared_clip(name)
    errors = {}
    for engine in engines.values():
        if engine.custom_voices:
            try:
                engine.add_voice(name, clip)
            except Exception as e:  # one engine failing shouldn't lose the voice everywhere
                errors[engine.label] = str(e)
    return errors


@app.delete("/voices/{name}")
def delete_voice(name: str):
    if not any(name in e.voices and name not in e.builtin_voices for e in engines.values()):
        raise HTTPException(404, f"No custom voice named '{name}'.")
    for engine in engines.values():
        if name not in engine.builtin_voices:
            engine.remove_voice(name)
    remove_voice_files(name)
    return list_voices()


def saved_clips(name: str) -> list[Path]:
    """A custom voice's recordings as saved (before the preparation engines clone from)."""
    clips = voice_clips(name) if VOICE_NAME.match(name) else []
    if not clips:
        raise HTTPException(404, f"No custom voice named '{name}'.")
    return clips


@app.get("/voices/{name}/clips")
def voice_clip_list(name: str):
    """For editing a voice: its recordings, fetched one by one from /voices/{name}/clips/{index}."""
    return [{"index": i, "file": p.name} for i, p in enumerate(saved_clips(name))]


@app.get("/voices/{name}/clips/{index}")
def voice_clip(name: str, index: int):
    clips = saved_clips(name)
    if not 0 <= index < len(clips):
        raise HTTPException(404, f"The voice '{name}' has {len(clips)} recordings.")
    return FileResponse(clips[index], filename=f"{name} {index + 1}{clips[index].suffix}")


@app.get("/voices/{name}/zip")
def voice_zip(name: str):
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for i, clip in enumerate(saved_clips(name), 1):
            z.write(clip, f"{name} {i}{clip.suffix}")
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(name)}.zip"})


@app.post("/diacritize")
def diacritize(req: DiacritizeRequest):
    """Return the text with the niqqud the chosen engine will actually read. Words the
    user already pointed keep their niqqud. uses_niqqud=False: the engine reads plain
    text, and the text comes back unchanged."""
    engine = engines.get(req.engine)
    if engine is None:
        raise HTTPException(400, f"Unknown engine '{req.engine}'")
    text = prepare_for(engine, req.text, dictionary, req.normalize)
    specs = getattr(engine, "option_specs", [])
    options = clean_options(specs, with_defaults(specs, req.options.get(engine.name, {})))
    chosen = {"phonemes": options["phonemes"]} if engine.uses_niqqud and "phonemes" in options else {}
    return {
        "text": engine.diacritize(text, **chosen),
        "uses_niqqud": engine.uses_niqqud,
        "strips_niqqud": getattr(engine, "strips_niqqud", False),
    }


@app.post("/prepare")
def prepare_text(req: PrepareRequest):
    """The text after the dictionary and normalization, as every engine receives it."""
    return {"text": prepare(req.text, dictionary, req.normalize)}


@app.get("/pronunciations")
def list_pronunciations():
    return dict(sorted(dictionary.entries.items()))


@app.put("/pronunciations")
def set_pronunciation(req: PronunciationRequest):
    dictionary.set(req.word.strip(), req.reading.strip())
    return list_pronunciations()


@app.delete("/pronunciations/{word}")
def delete_pronunciation(word: str):
    if word not in dictionary.entries:
        raise HTTPException(404, f"'{word}' isn't in the dictionary.")
    dictionary.remove(word)
    return list_pronunciations()


@app.post("/tts")
def tts(req: TTSRequest):
    """One finished file. Not saved to the library (API callers would flood it); identical
    requests come from a memory cache, or from the library if the UI already made it."""
    items = plan(req)
    key = request_key(req, items)
    t0 = time.perf_counter()
    cached, note = cached_reading(req, key), None
    if cached is not None:
        audio, rate = cached
    else:
        results = []
        for item in items:
            results.append((item, *speak_item(item, req)) if item[0] == "speech" else (item, None, 0))
            if item[0] == "speech":
                note = note or reading_note(item, req)
        audio, rate = assemble(results, req.sentence_pause)
        if not note:
            api_cache.put(key, audio, rate)
    return Response(
        encode(audio, rate, req.format),
        media_type=MEDIA_TYPES[req.format],
        headers={
            "X-Audio-Seconds": f"{len(audio) / rate:.2f}",
            "X-Generation-Seconds": f"{time.perf_counter() - t0:.2f}",
            "X-Engine": resolve_voice(req.voice)[0].name,
            "X-Cache": "hit" if cached is not None else "miss",
            **({"X-Note": note["kind"]} if note else {}),
        },
    )


def cached_reading(req: TTSRequest, key: str) -> tuple[np.ndarray, int] | None:
    """An identical earlier reading: memory cache, else the library."""
    if not req.use_cache:
        return None
    cached = api_cache.get(key)
    if cached is None and (meta := library.find(key)):
        cached = sf.read(library.full_path(meta["id"]), dtype="float32")
    return cached


def reading_pieces(req: TTSRequest) -> tuple[int, Iterator[np.ndarray]]:
    """For players that start before the end (Wyoming, streamed /v1 audio): (sample rate, the
    reading as audio pieces at that rate, each sentence with the gap or pause before it). The
    next sentence is generated when the next piece is asked for; the whole reading then goes
    into the memory cache. Errors (HTTPException) come from plan() at once, or from the
    generator part-way."""
    items = plan(req)
    key = request_key(req, items)
    cached = cached_reading(req, key)
    if cached is not None:
        return cached[1], iter([cached[0]])
    rate = max(resolve_voice(i[1])[0].sample_rate for i in items if i[0] == "speech")

    def pieces():
        results, silence, note = [], np.zeros(0, dtype=np.float32), None
        for item in items:
            if item[0] == "pause":
                results.append((item, None, 0))
                silence = np.concatenate([silence, np.zeros(int(rate * item[1]), dtype=np.float32)])
                continue
            audio, sr = speak_item(item, req)
            note = note or reading_note(item, req)
            if results and results[-1][0][0] == "speech":
                silence = np.concatenate([silence, np.zeros(int(rate * req.sentence_pause), dtype=np.float32)])
            results.append((item, audio, sr))
            yield np.concatenate([silence, to_rate(audio, sr, rate).astype(np.float32)])
            silence = np.zeros(0, dtype=np.float32)
        if len(silence):
            yield silence
        if not note:
            api_cache.put(key, *assemble(results, req.sentence_pause))

    return rate, pieces()


def frame(kind: bytes, payload: bytes) -> bytes:
    return kind + len(payload).to_bytes(4, "big") + payload


@app.post("/tts/stream")
def tts_stream(req: TTSRequest):
    """Sentence-by-sentence audio, so playback can start before long text is done. The
    result is saved to the library (sentences kept separately for editing); an identical
    earlier reading is replayed from there instead of generated again.

    Body: frames of 1-byte type + 4-byte big-endian length + payload:
      a  WAV (16-bit) of one sentence, sent as soon as it's ready
      r  JSON {"items": [{"kind", "text"}], "readalong"} first: what will be read, for marking it live
      p  JSON {"seconds"}: a pause, in place of the gap between sentences (as in the saved file)
      w  JSON {"item", "words"} after a sentence's audio, with "word_timing": when each word starts and ends
      m  JSON {"id", "audio_seconds", "generation_seconds", "cached", "items", "note"} at the end (note: reading_note)
      f  the whole result in the requested format (for download)
      e  JSON {"detail"} if generation failed part-way
    """
    items = plan(req)
    key = request_key(req, items)

    def outline(listed, marks):
        return frame(b"r", json.dumps({"items": listed, "readalong": marks}, ensure_ascii=False).encode())

    def replay(meta):
        yield outline([{"kind": i["kind"], "text": i.get("text")} for i in meta["items"]], meta.get("readalong"))
        for n, item in enumerate(meta["items"]):
            if item["kind"] == "pause":
                yield pause_frame(item["seconds"])
            else:
                audio, sr = library.sentence_audio(meta, n)
                yield frame(b"a", encode(audio, sr, "wav"))
                if item.get("words"):
                    yield frame(b"w", json.dumps({"item": n, "words": item["words"]}).encode())
        yield from finish(meta, cached=True)

    def finish(meta, cached, note=None):
        info = {"id": meta["id"], "audio_seconds": meta["audio_seconds"], "cached": cached,
                "generation_seconds": 0.0 if cached else meta["generation_seconds"], "items": item_summary(meta), "note": note}
        yield frame(b"m", json.dumps(info, ensure_ascii=False).encode())
        full, rate = sf.read(library.full_path(meta["id"]), dtype="float32")
        yield frame(b"f", encode(full, rate, req.format))

    def generate():
        t0 = time.perf_counter()
        results, marks, note = [], readalong(req, items), None
        yield outline([{"kind": i[0], "text": i[2] if i[0] == "speech" else None} for i in items], marks)
        try:
            for n, item in enumerate(items):
                if item[0] == "pause":
                    results.append({"kind": "pause", "seconds": item[1]})
                    yield pause_frame(item[1])
                    continue
                audio, rate = speak_item(item, req)
                note = note or reading_note(item, req)
                yield frame(b"a", encode(audio, rate, "wav"))  # heard first; the words are timed while it plays
                words = time_words(req, audio, rate, item[2])
                results.append({"kind": "speech", "voice": item[1], "text": item[2], "audio": audio, "sample_rate": rate,
                                "words": words})
                if words:
                    yield frame(b"w", json.dumps({"item": n, "words": words}).encode())
        except HTTPException as e:
            yield frame(b"e", json.dumps({"detail": e.detail}).encode())
            return
        except Exception as e:  # the page shows this instead of "the connection dropped"
            traceback.print_exc()
            yield frame(b"e", json.dumps({"detail": f"{type(e).__name__}: {e}"}).encode())
            return
        meta = library.save(
            title=req.title.strip() or req.text.strip().split("\n")[0][:60],
            kind="podcast" if req.lines else "dialogue" if req.dialogue else "reading",
            text=req.text, voice=req.voice, settings=req.settings(), items=results,
            generation_seconds=time.perf_counter() - t0, key=None if note else key, readalong=marks,
        )
        yield from finish(meta, cached=False, note=note)

    hit = library.find(key) if req.use_cache else None
    return StreamingResponse(replay(hit) if hit else generate(), media_type="application/octet-stream")


@app.post("/speakers")
def speakers(req: PrepareRequest):
    """Speaker names in "שם: טקסט" lines, for mapping each to a voice."""
    return {"speakers": detect_speakers(req.text)}


# --- Library: saved readings, playable, downloadable, editable sentence by sentence

class SentenceEdit(BaseModel):
    text: str | None = Field(None, max_length=1000)  # None: same text, a new take


def library_meta(item_id: str) -> dict:
    try:
        return library.get(item_id)
    except KeyError:
        raise HTTPException(404, f"No saved reading '{item_id}'.")


@app.get("/library")
def library_list():
    return library.list()


@app.get("/library/{item_id}")
def library_get(item_id: str):
    meta = library_meta(item_id)
    return {**{k: v for k, v in meta.items() if k != "items"}, "items": item_summary(meta)}


@app.get("/library/{item_id}/audio")
def library_audio(item_id: str, format: str = Query("wav", pattern="^(wav|mp3|flac|opus)$")):
    meta = library_meta(item_id)
    audio, rate = sf.read(library.full_path(meta["id"]), dtype="float32")
    return Response(encode(audio, rate, format), media_type=MEDIA_TYPES[format],
                    headers={"Content-Disposition": f'attachment; filename="{item_id}.{format}"'})


@app.get("/library/{item_id}/sentences/{index}")
def library_sentence(item_id: str, index: int):
    meta = library_meta(item_id)
    if not (0 <= index < len(meta["items"])) or meta["items"][index]["kind"] != "speech":
        raise HTTPException(404, "No such sentence.")
    audio, rate = library.sentence_audio(meta, index)
    return Response(encode(audio, rate, "wav"), media_type="audio/wav")


@app.post("/library/{item_id}/sentences/{index}")
def library_regenerate(item_id: str, index: int, edit: SentenceEdit):
    """Regenerate one sentence (optionally with new text) with the reading's original
    settings and voice, then rebuild the full file."""
    meta = library_meta(item_id)
    if not (0 <= index < len(meta["items"])) or meta["items"][index]["kind"] != "speech":
        raise HTTPException(404, "No such sentence.")
    item = meta["items"][index]
    saved = meta["settings"]
    req = TTSRequest(text="x", **{**saved, "options": saved_options(saved.get("options", {}), option_specs(item["voice"]))})
    text = prepare_for(resolve_voice(item["voice"])[0], edit.text, dictionary, req.normalize) if edit.text else item["text"]
    audio, rate = speak_item(("speech", item["voice"], text), req)
    meta = library.replace_sentence(item_id, index, text, audio, rate)
    return library_get(meta["id"])


@app.delete("/library/{item_id}")
def library_delete(item_id: str):
    library_meta(item_id)
    library.delete(item_id)
    return {"ok": True}


class PinRequest(BaseModel):
    pinned: bool


@app.put("/library/{item_id}/pin")
def library_pin(item_id: str, body: PinRequest):
    """A pinned reading is kept when old readings are deleted (keep readings for N days)."""
    library_meta(item_id)
    library.pin(item_id, body.pinned)
    return {"ok": True, "pinned": body.pinned}


# --- Presets: named settings, shared by every browser that uses this server

class Preset(BaseModel):
    name: str = Field(..., min_length=1, max_length=40)
    settings: dict


def load_presets() -> dict:
    return json.loads(PRESETS_FILE.read_text(encoding="utf-8")) if PRESETS_FILE.exists() else {}


@app.get("/presets")
def presets_list():
    return load_presets()


@app.put("/presets")
def presets_set(preset: Preset):
    presets = load_presets()
    presets[preset.name.strip()] = preset.settings
    PRESETS_FILE.write_text(json.dumps(presets, ensure_ascii=False, indent=2), encoding="utf-8")
    return presets


@app.get("/podcasts")
def podcasts_list():
    """The saved podcasts: {name: {"speakers": [{"name", "voice"}], "lines": [{"speaker": 0, "text"}]}}."""
    return podcasts.load()


@app.put("/podcasts")
def podcasts_set(body: podcast.Podcast):
    return podcasts.save(body)


@app.delete("/podcasts")
def podcasts_delete(name: str):  # in the query: a name can have a "/"
    return podcasts.delete(name)


@app.delete("/presets/{name}")
def presets_delete(name: str):
    presets = load_presets()
    presets.pop(name, None)
    PRESETS_FILE.write_text(json.dumps(presets, ensure_ascii=False, indent=2), encoding="utf-8")
    return presets


# --- Settings from the web UI: the optional Zonos-Hebrew server

class ZonosSettings(BaseModel):
    url: str = Field("", max_length=300)


@app.get("/settings/zonos")
def zonos_settings():
    return {"url": zonos_state["url"], "connected": "zonos" in engines, "error": zonos_state["error"]}


@app.put("/settings/zonos")
def zonos_settings_set(body: ZonosSettings):
    """Connects to (or, with an empty url, drops) Zonos without a restart, and saves the
    address for the next start. A failed connection is reported but the address is kept."""
    from engines import ZonosEngine

    url = body.url.strip()
    if url and not re.match(r"^https?://", url):
        raise HTTPException(400, "The address must start with http:// or https://")
    engines.pop("zonos", None)
    zonos_state.update(url=url, error=None)
    if url:
        try:
            engines["zonos"] = ZonosEngine(url)
        except Exception as e:
            zonos_state["error"] = str(e) or type(e).__name__
    save_settings(zonos_url=url)
    return zonos_settings()


def save_settings(**values) -> None:
    SETTINGS_FILE.write_text(json.dumps({**load_settings(), **values}, indent=2), encoding="utf-8")


# --- GPU memory: GPU engines can be unloaded, and load again on their next request

def gpu_engine(name: str):
    from engines import OnDemand

    engine = gpu_parts().get(name)
    if not isinstance(engine, OnDemand):
        raise HTTPException(404, f"No GPU engine '{name}'")
    return engine


@app.post("/engines/{name}/unload")
def engine_unload(name: str):
    if not gpu_engine(name).unload(wait=False):
        raise HTTPException(409, "busy")  # reading right now; try again when it's done
    return status()


@app.post("/engines/{name}/load")
def engine_load(name: str):
    """Starts loading and returns at once; /status shows it loading (and why, if it failed)."""
    load_in_background(gpu_engine(name))
    return status()


@app.post("/gpu/free")
def gpu_free():
    """Unloads every GPU engine that isn't reading right now; busy ones are listed."""
    from engines import OnDemand

    busy = [e.label for e in gpu_parts().values() if isinstance(e, OnDemand) and not e.unload(wait=False)]
    return {**status(), "busy": busy}


class AutoUnloadSettings(BaseModel):
    minutes: int = Field(..., ge=0, le=24 * 60)  # 0 = off


auto_unload = {"minutes": int(load_settings().get("auto_unload_minutes", 30))}


@app.get("/settings/auto-unload")
def auto_unload_settings():
    return auto_unload


@app.put("/settings/auto-unload")
def auto_unload_settings_set(body: AutoUnloadSettings):
    auto_unload["minutes"] = body.minutes
    save_settings(auto_unload_minutes=body.minutes)
    return auto_unload


class KeepLoadedSetting(BaseModel):
    engine: str
    keep: bool


# GPU engines that load at startup and are never unloaded for being idle (e.g. the voice Home
# Assistant uses, so announcements don't wait for a model to load). Unload and Free GPU memory
# still unload them.
keep_loaded = set(load_settings().get("keep_loaded", []))


def load_in_background(engine) -> None:
    """Loads a GPU engine in its own thread, unless it's loaded or a load is already on its way."""
    if engine.loaded or engine.loading_since or engine.load_waiting:
        return
    engine.load_waiting = time.monotonic()

    def run():
        try:
            if not engine.lock.acquire(blocking=False):  # reading or unloading right now
                print(f"[load] {engine.label}: waiting for its current work to finish", flush=True)
                engine.lock.acquire()
            try:
                engine.load_waiting = None
                engine.ensure_loaded()
            finally:
                engine.lock.release()
        except Exception:
            pass  # ensure_loaded logged it, and /status shows load_error
        finally:
            engine.load_waiting = None

    threading.Thread(target=run, daemon=True, name=f"load-{engine.name}").start()


@app.put("/settings/keep-loaded")
def keep_loaded_set(body: KeepLoadedSetting):
    """Keep one GPU engine loaded (it starts loading now), or let it unload when idle again."""
    engine = gpu_engine(body.engine)
    if body.keep:
        keep_loaded.add(engine.name)
        load_in_background(engine)
    else:
        keep_loaded.discard(engine.name)
    save_settings(keep_loaded=sorted(keep_loaded))
    return status()


def preload_kept_engines() -> None:
    from engines import OnDemand

    for name in keep_loaded:
        if isinstance(gpu_parts().get(name), OnDemand):
            load_in_background(gpu_parts()[name])


def auto_unload_loop() -> None:
    """Unloads a GPU engine that hasn't read anything for auto_unload minutes."""
    from engines import OnDemand

    while True:
        time.sleep(30)
        limit = auto_unload["minutes"] * 60
        for engine in list(gpu_parts().values()):
            if engine.name in keep_loaded:
                continue
            if limit and isinstance(engine, OnDemand) and engine.loaded and time.monotonic() - engine.last_used > limit:
                try:
                    engine.unload(wait=False)
                except Exception as e:
                    print(f"[WARN] couldn't unload {engine.label}: {e}")


threading.Thread(target=auto_unload_loop, daemon=True, name="auto-unload").start()


# --- Auto voices: which engine reads each language, for every client

@app.get("/settings/auto")
def auto_settings():
    """{"chosen": {language: engine}, "choices": {language: [engine]}}; English "same": as the sentence before it."""
    return {"available": "auto" in engines, "chosen": auto.chosen() if "auto" in engines else {}, "choices": auto.able()}


@app.put("/settings/auto")
def auto_settings_set(body: dict[str, str]):
    """{"arabic": "harf"} changes one language and leaves the others; "" goes back to the default."""
    if "auto" not in engines:
        raise HTTPException(404, "Auto needs an engine for Hebrew and one for Arabic.")
    for language, choices in auto.able().items():
        if body.get(language) and body[language] not in choices:
            raise HTTPException(400, f"For {language}, choose one of: {', '.join(choices)}")
    if unknown := set(body) - set(auto.able()):
        raise HTTPException(400, f"No such language: {', '.join(sorted(unknown))}")
    auto.saved = {k: v for k, v in {**auto.saved, **body}.items() if v}
    save_settings(auto_engines=auto.saved)
    return auto_settings()


# --- Old readings: every reading is saved, so the library only grows. With "keep_days" set,
# unpinned readings older than that are deleted, now and every hour. 0 keeps everything (the default).

class LibrarySettings(BaseModel):
    keep_days: int = Field(..., ge=0, le=3650)


library_keep = {"days": int(load_settings().get("library_keep_days", 0))}


def library_summary() -> dict:
    return {"keep_days": library_keep["days"], "items": len(library.index), "bytes": library.size()}


@app.get("/settings/library")
def library_settings(preview_days: int = Query(0, ge=0, le=3650)):
    """preview_days: also says how many readings that setting would delete right now."""
    out = library_summary()
    if preview_days:
        out["would_delete"] = len(library.prunable(preview_days))
    return out


@app.put("/settings/library")
def library_settings_set(body: LibrarySettings):
    library_keep["days"] = body.keep_days
    save_settings(library_keep_days=body.keep_days)
    deleted = library.prune(body.keep_days) if body.keep_days else []
    return {**library_summary(), "deleted": len(deleted)}


def library_prune_loop() -> None:
    while True:
        if library_keep["days"]:
            try:
                deleted = library.prune(library_keep["days"])
                if deleted:
                    print(f"[library] deleted {len(deleted)} readings older than {library_keep['days']} days", flush=True)
            except Exception as e:
                print(f"[WARN] couldn't delete old readings: {e}")
        time.sleep(3600)


threading.Thread(target=library_prune_loop, daemon=True, name="library-prune").start()


# GPU memory each engine needs, measured ("gpu_gb" in engine_info.json), so room can be made
# before one loads instead of it failing half-way (gpu_room.py).
GPU_GB = {name: info["gpu_gb"] for name, info in json.loads((ROOT / "engine_info.json").read_text(encoding="utf-8")).items()
          if info.get("gpu_gb")}
GPU_GB["stt"] = 1.7  # Whisper large-v3-turbo
GPU_GB["bluev3"] = 4.3  # only while "Closer match" is made for a voice, about 15 s


def make_room_for(engine) -> str | None:
    import gpu_room
    from engines import OnDemand

    need = GPU_GB.get(engine.name)
    if not need or not gpu.available():
        return None

    def free_gb() -> float:
        used, total = gpu_memory()
        return (total - used) / 2**30

    others = [e for e in gpu_parts().values() if isinstance(e, OnDemand) and e is not engine and e.loaded]
    # A match is made in under a minute, once for a voice, so it may take the room of "keep loaded" engines too
    return gpu_room.make_room(engine, need, free_gb, others, keep_loaded,
                              borrowed=borrowed_room if engine.name == "bluev3" else None)


borrowed_room: list = []  # "keep loaded" engines unloaded for a closer match that is being made


def give_room_back(engine) -> None:
    while borrowed_room:
        other = borrowed_room.pop()
        if other.name in keep_loaded:
            load_in_background(other)


def watch_gpu_room() -> None:
    from engines import OnDemand

    OnDemand.before_load = make_room_for
    OnDemand.after_match = give_room_back


watch_gpu_room()


# --- Backup and restore of the user's data (see backup.py), from the web UI: in Docker the data
# is inside a volume

@app.get("/backup")
def backup_download(library: bool = False):
    """A zip of the custom voices, presets, settings, pronunciations and the API key; with
    library=true also every reading in the library."""
    import tempfile

    from starlette.background import BackgroundTask

    fd, path = tempfile.mkstemp(suffix=".zip")
    os.close(fd)
    try:
        backup.write_backup(Path(path), library)
    except Exception:
        os.unlink(path)
        raise
    return FileResponse(path, media_type="application/zip", filename=f"hebrew-voice-backup-{time.strftime('%Y%m%d-%H%M')}.zip",
                        background=BackgroundTask(os.unlink, path))


@app.post("/restore")
def restore_upload(file: UploadFile = File(...)):
    """Adds a backup to what's here and applies it at once: voices and readings of the same
    name are replaced; presets, pronunciations and settings are merged (the backup's values
    win); the key is taken unless it's set with --api-key or the server runs with --no-auth."""
    global API_KEY
    builtin = {n for e in engines.values() for n in e.builtin_voices}

    def clear_voice(name: str) -> bool:
        if not VOICE_NAME.match(name) or name in builtin:
            return False
        for engine in engines.values():
            engine.remove_voice(name)
        remove_voice_files(name)
        return True

    try:
        result = backup.restore(file.file, clear_voice)
    except backup.BackupError as e:
        raise HTTPException(400, str(e))
    errors = {}
    for name in result["voices"]:
        try:
            errors.update({f"{name} ({label})": error for label, error in register_voice(name).items()})
        except Exception as e:
            errors[name] = f"Could not read that recording: {e}"
    library.reindex()
    restored = result["json"]
    words = {k: v for k, v in restored.get("pronunciations.json", {}).items() if isinstance(v, str) and k.strip()}
    if words:
        dictionary.merge(words)
    if restored.get("presets.json"):
        PRESETS_FILE.write_text(json.dumps({**load_presets(), **restored["presets.json"]}, ensure_ascii=False, indent=2),
                                encoding="utf-8")
    podcasts.merge(restored.get("podcasts.json", {}))
    if restored.get("settings.json"):
        apply_settings(restored["settings.json"])
    key = result["api_key"]
    key_changed = bool(key and API_KEY and not args.api_key and API_KEY_PATTERN.match(key) and key != API_KEY)
    if key_changed:
        API_KEY_FILE.write_text(key, encoding="utf-8")
        API_KEY = key
    return {"voices": result["voices"], "library": len(result["library"]), "pronunciations": len(words),
            "presets": len(restored.get("presets.json", {})), "settings": "settings.json" in restored,
            "api_key_changed": key_changed, "skipped": result["skipped"], "errors": errors}


RESTORABLE_SETTINGS = {"auto_engines", "zonos_url", "auto_unload_minutes", "keep_loaded", "openai_voices", "default_voice", "stt_words",
                       "stt_model", "stt_remote_host", "stt_remote_port"}


def apply_settings(values: dict) -> None:
    """Settings from a restored backup: saved (merged), and the ones held in memory updated."""
    from engines import OnDemand

    values = {k: v for k, v in values.items() if k in RESTORABLE_SETTINGS}
    save_settings(**values)
    if isinstance(values.get("auto_unload_minutes"), int):
        auto_unload["minutes"] = values["auto_unload_minutes"]
    if isinstance(values.get("keep_loaded"), list):
        keep_loaded.clear()
        keep_loaded.update(n for n in values["keep_loaded"] if isinstance(gpu_parts().get(n), OnDemand))
        preload_kept_engines()
    if isinstance(values.get("auto_engines"), dict):
        auto.saved = values["auto_engines"]
    url = values.get("zonos_url")
    if isinstance(url, str) and args.zonos_url is None and url != zonos_state["url"]:
        try:
            zonos_settings_set(ZonosSettings(url=url))
        except HTTPException as e:
            zonos_state["error"] = e.detail


# --- Long documents: read chapter by chapter in the background into the library

MAX_UPLOAD_BYTES = 50 * 2**20
MAX_STT_WORDS = 1000  # characters of hint words; Whisper reads up to about 200 tokens of them


@app.post("/documents")
def documents_start(file: UploadFile = File(...), settings: str = Form("{}")):
    """TXT/MD/DOCX/PDF -> chapters -> one library item each. settings: the same JSON fields
    as /tts (voice, speed, normalize...). Poll GET /jobs/{id} for progress."""
    try:
        data = file.file.read(MAX_UPLOAD_BYTES + 1)  # capped before parsing, not after
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"The file is over {MAX_UPLOAD_BYTES // 2**20} MB.")
        text = extract_text(file.filename or "", data)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if not text.strip():
        raise HTTPException(400, "No text found in that file (a scanned PDF has none to extract).")
    if len(text) > MAX_DOCUMENT_CHARS:
        raise HTTPException(400, f"That document is too long ({len(text):,} characters; the limit is {MAX_DOCUMENT_CHARS:,}).")
    try:
        chosen = json.loads(settings)
        base = TTSRequest(text="x", **chosen)
    except (ValueError, TypeError) as e:
        raise HTTPException(400, f"Bad settings: {e}")
    resolve_voice(base.voice)
    return jobs.start(os.path.splitext(file.filename or "document")[0], split_chapters(text), chosen)


def read_chapter(title: str, settings: dict, chapter_title: str, chapter_text: str, group: str) -> dict:
    """One chapter of a document job into the library, with the settings the job started with
    (kept in the job, so it can go on after a restart)."""
    req = TTSRequest(text=chapter_text, **settings)
    try:
        resolve_voice(req.voice)
    except HTTPException as e:
        raise RuntimeError(e.detail)
    t0 = time.perf_counter()
    results, items = [], plan(req)
    for item in items:
        if item[0] == "pause":
            results.append({"kind": "pause", "seconds": item[1]})
        else:
            audio, rate = speak_item(item, req)
            results.append({"kind": "speech", "voice": item[1], "text": item[2], "audio": audio, "sample_rate": rate,
                            "words": time_words(req, audio, rate, item[2])})
    return library.save(title=f"{title}: {chapter_title}", kind="chapter", text=chapter_text, voice=req.voice,
                        settings=req.settings(), items=results, generation_seconds=time.perf_counter() - t0,
                        group=group, readalong=readalong(req, items))


jobs.read = read_chapter


@app.get("/jobs")
def jobs_list():
    return sorted(jobs.jobs.values(), key=lambda j: j["started"], reverse=True)


@app.get("/jobs/{job_id}")
def jobs_get(job_id: str):
    if job_id not in jobs.jobs:
        raise HTTPException(404, "No such job.")
    return jobs.get(job_id)


@app.post("/jobs/{job_id}/cancel")
def jobs_cancel(job_id: str):
    if job_id not in jobs.jobs:
        raise HTTPException(404, "No such job.")
    return jobs.cancel(job_id)


@app.post("/jobs/{job_id}/resume")
def jobs_resume(job_id: str):
    """Goes on with a stopped, failed or interrupted job from the first chapter not read yet."""
    if job_id not in jobs.jobs:
        raise HTTPException(404, "No such job.")
    try:
        return jobs.resume(job_id)
    except ValueError as e:
        raise HTTPException(409, str(e))


@app.get("/documents/{group}/zip")
def documents_zip(group: str, format: str = Query("mp3", pattern="^(wav|mp3|flac|opus)$")):
    """Every chapter of one document, as numbered audio files in a ZIP."""
    chapters = sorted((m for m in library.list() if m.get("group") == group), key=lambda m: m["created"])
    if not chapters:
        raise HTTPException(404, "No chapters for that document yet.")
    files = []
    for n, m in enumerate(chapters, 1):
        audio, rate = sf.read(library.full_path(m["id"]), dtype="float32")
        safe = re.sub(r'[\\/:*?"<>|]', "", m["title"])[:60]
        files.append((f"{n:02d} - {safe}.{format}", encode(audio, rate, format)))
    return Response(zip_chapters(files), media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="document-{group}.zip"'})


# --- Voice recording quality check (before saving a voice)

@app.post("/voices/check")
def voices_check(files: list[UploadFile] = File(...)):
    import tempfile

    results = []
    for f in files:
        suffix = os.path.splitext(f.filename or "")[1].lower() or ".wav"
        data = f.file.read()
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(data)
        try:
            results.append({"file": f.filename, **check_recording(Path(tmp.name)), "transcript": check_transcript(data)})
        except Exception as e:
            results.append({"file": f.filename, "ok": False, "warnings": [f"לא ניתן לקרוא את הקובץ: {e}"],
                            "codes": ["unreadable"], "error": str(e)})
        finally:
            os.unlink(tmp.name)
    return results


def check_transcript(data: bytes) -> str | None:
    """What the built-in Whisper hears in a recording, so a mumbled or noisy part shows before
    cloning; None with speech-to-text off. Engines given a wrong transcript add words."""
    if stt is None:
        return None
    try:
        return stt.transcribe(decode_audio(data), "he", stt_words())
    except Exception as e:
        print(f"[WARN] voice check transcript: {e}")
        return None


# --- Status of everything, for the UI's status panel

def gpu_memory() -> tuple[int, int]:
    """(used, total) bytes on the GPU, by every process: the workers too (see gpu.py)."""
    return gpu.memory()


def gpu_summary():
    if not gpu.available():
        return None
    used, total = gpu_memory()
    return {"name": gpu.name(), "used_gb": round(used / 2**30, 1), "total_gb": round(total / 2**30, 1)}


@app.get("/gpu/memory")
def gpu_memory_now():
    """For the meter in the page's top bar, which asks every few seconds: /status also asks every worker."""
    return gpu_summary()


@app.get("/status")
def status():
    from engines import OnDemand, RemoteEngine, ZonosEngine

    rows = []
    for e in gpu_parts().values():
        kind = ("worker" if isinstance(e, RemoteEngine) else "remote" if isinstance(e, ZonosEngine)
                else "stt" if e is stt else "local")
        gpu = isinstance(e, OnDemand)
        loaded = e.loaded if gpu else True
        alive = e._info() is not None if isinstance(e, RemoteEngine) and loaded else loaded
        idle = round((time.monotonic() - e.last_used) / 60, 1) if gpu and loaded else None
        since = lambda t: round(time.monotonic() - t, 1) if t else None  # noqa: E731
        rows.append({"name": e.name, "label": e.label, "kind": kind, "voices": len(e.voices), "alive": alive,
                     "gpu": gpu, "loaded": loaded, "idle_minutes": idle, "keep_loaded": e.name in keep_loaded,
                     "loading_seconds": since(getattr(e, "loading_since", None)) if gpu else None,
                     "waiting_seconds": since(getattr(e, "load_waiting", None)) if gpu else None,
                     "load_error": getattr(e, "load_error", None) if gpu and not loaded else None,
                     "reads_on_cpu": gpu and e.reads_on_cpu})  # while unloaded
    return {
        "engines": rows, "gpu": gpu_summary(), "library_items": len(library.index), "library_bytes": library.size(), "memory_cache": len(api_cache.items),
        "jobs_running": sum(1 for j in jobs.jobs.values() if j["status"] == "running"),
        "auth": bool(API_KEY), "auto_unload_minutes": auto_unload["minutes"],
        "wyoming_port": args.wyoming_port or None,
    }


@app.get("/tts")
def tts_get(
    text: str = Query(..., min_length=1, max_length=5000),
    voice: str = DEFAULT_VOICE,
    speed: float = Query(1.0, ge=0.5, le=2.0),
    format: str = "wav",
):
    return tts(TTSRequest(text=text, voice=voice, speed=speed, format=format))


# --- OpenAI-compatible API, so tools that speak OpenAI TTS (Open WebUI, Home Assistant,
# n8n, the openai SDK...) can use this server by pointing base_url at http://<host>:8010/v1

# OpenAI's voice names, mapped to the closest voices here (female/male as OpenAI's are).
OPENAI_VOICES = {
    "alloy": "lightblue/noa", "nova": "lightblue/noa", "shimmer": "lightblue/lily", "coral": "lightblue/lily",
    "sage": "omnivoice/female", "fable": "lightblue/daniel", "echo": "lightblue/adam", "ash": "lightblue/adam",
    "onyx": "kokoro/shaul", "ballad": "lightblue/daniel", "verse": "lightblue/adam",
}
OPENAI_MODELS = {"tts-1", "tts-1-hd", "gpt-4o-mini-tts"}


class OpenAISpeechRequest(BaseModel):
    model: str = "tts-1"
    input: str = Field(..., min_length=1, max_length=5000)
    voice: str = "alloy"
    response_format: str = "mp3"
    speed: float = Field(1.0, ge=0.25, le=4.0)
    instructions: str | None = None  # accepted for compatibility; not used


def voice_map() -> dict[str, str]:
    """OpenAI voice names -> voices here: the defaults above, with changes saved from the web UI."""
    return {**OPENAI_VOICES, **load_settings().get("openai_voices", {})}


def default_voice() -> str:
    """The voice for clients that don't name one (Home Assistant over Wyoming): the one chosen
    in the web UI, else LightBlue's Noa, else the first voice."""
    for voice_id in (load_settings().get("default_voice"), "lightblue/noa"):
        if voice_id and resolve_voice_id_exists(voice_id):
            return voice_id
    return next((v["id"] for v in list_voices()), DEFAULT_VOICE)


def resolve_openai_voice(model: str, voice: str) -> str:
    """'lightblue/noa' as-is; model=<engine> + voice=<name>; an OpenAI voice name; or any
    voice of that name in the first engine that has it."""
    if "/" in voice:
        return voice
    if model in engines:
        return f"{model}/{voice}"
    mapped = voice_map().get(voice)
    if mapped and resolve_voice_id_exists(mapped):
        return mapped
    for engine in engines.values():
        if voice in engine.voices:
            return f"{engine.name}/{voice}"
    return voice  # resolve_voice reports it as unknown


def resolve_voice_id_exists(voice_id: str) -> bool:
    engine_name, _, name = voice_id.partition("/")
    return engine_name in engines and name in engines[engine_name].voices


def wav_stream_header(rate: int) -> bytes:
    """A 16-bit mono WAV header for audio of unknown length (sizes at their maximum, as
    streaming servers send it; players read until the data ends)."""
    import struct

    return (b"RIFF" + struct.pack("<I", 0xFFFFFFFF) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16)
            + b"data" + struct.pack("<I", 0xFFFFFFFF))


@app.post("/v1/audio/speech")
def openai_speech(req: OpenAISpeechRequest):
    """OpenAI's POST /v1/audio/speech. Formats: mp3, wav, flac, opus, pcm (aac isn't
    available here). Speed is clamped to this server's 0.5-2.0. pcm and wav are streamed
    sentence by sentence, as OpenAI does, so playback can start after the first sentence;
    the others come as one finished file."""
    fmt = req.response_format.lower()
    if fmt not in MEDIA_TYPES:
        raise HTTPException(400, f"response_format '{fmt}' isn't supported; use {', '.join(MEDIA_TYPES)}")
    voice_id = resolve_openai_voice(req.model, req.voice)
    tts_req = TTSRequest(text=req.input, voice=voice_id, speed=min(max(req.speed, 0.5), 2.0), format=fmt)
    if fmt not in ("pcm", "wav"):
        return tts(tts_req)
    rate, pieces = reading_pieces(tts_req)
    first = next(pieces)  # the first sentence before answering, so a failure is still an HTTP error

    def body():
        # pcm: encode() makes it 24 kHz, as OpenAI's; wav keeps the voice's own rate
        pack = (lambda a: encode(a, rate, "pcm")) if fmt == "pcm" else to_pcm16
        if fmt == "wav":
            yield wav_stream_header(rate)
        yield pack(first)
        try:
            for piece in pieces:
                yield pack(piece)
        except HTTPException as e:  # too late for an error status; the audio just ends
            print(f"[WARN] /v1/audio/speech stopped part-way: {e.detail}")

    return StreamingResponse(body(), media_type=MEDIA_TYPES[fmt], headers={"X-Engine": resolve_voice(voice_id)[0].name})


def to_pcm16(audio: np.ndarray) -> bytes:
    return (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()


class VoiceSettings(BaseModel):
    default: str = ""
    openai: dict[str, str] = {}


@app.get("/settings/voices")
def voice_settings():
    """The default voice (Wyoming clients that don't pick one) and what each OpenAI voice name plays."""
    return {"default": default_voice(), "openai": voice_map(), "openai_defaults": OPENAI_VOICES}


@app.put("/settings/voices")
def voice_settings_set(body: VoiceSettings):
    unknown = [v for v in [body.default, *body.openai.values()] if v and not resolve_voice_id_exists(v)]
    if unknown:
        raise HTTPException(400, f"No voice {', '.join(sorted(set(unknown)))}")
    if set(body.openai) - set(OPENAI_VOICES):
        raise HTTPException(400, f"OpenAI voice names are {', '.join(OPENAI_VOICES)}")
    changed = {name: v for name, v in body.openai.items() if v and v != OPENAI_VOICES[name]}
    save_settings(default_voice=body.default, openai_voices=changed)
    return voice_settings()


@app.get("/v1/models")
def openai_models():
    ids = sorted(OPENAI_MODELS) + list(engines)
    return {"object": "list", "data": [{"id": i, "object": "model", "owned_by": "local"} for i in ids]}


@app.get("/v1/audio/models")
def openai_audio_models():
    return {"models": [{"id": i} for i in sorted(OPENAI_MODELS) + list(engines)]}


@app.get("/v1/audio/voices")
def openai_audio_voices():
    """Every voice id here plus OpenAI's names, for tools that list voices."""
    ids = [v["id"] for v in list_voices()] + [n for n, v in voice_map().items() if resolve_voice_id_exists(v)]
    return {"voices": [{"id": i, "name": i} for i in ids]}


class SttSettings(BaseModel):
    words: str = Field("", max_length=MAX_STT_WORDS)


def stt_words() -> str:
    words = load_settings().get("stt_words", "")
    return words if isinstance(words, str) else ""


@app.get("/settings/stt")
def stt_settings():
    """Speech-to-text: the built-in model and the ones Settings can switch to (fixed: set with
    --stt-model), hint words (names of rooms, devices and people, spelled as Home Assistant
    knows them, so Whisper writes them that way) and the homelab Wyoming server."""
    models = [{"id": m, "label": label} for m, (_, label) in BUILTIN_MODELS.items()]
    if stt and stt.model_id not in BUILTIN_MODELS:
        models.append({"id": stt.model_id, "label": stt.model_id})
    host, port = stt_remote()
    return {"enabled": stt is not None, "model": stt.model_id if stt else "", "models": models,
            "fixed": stt_model_fixed, "words": stt_words(), "remote": {"host": host, "port": port}}


@app.put("/settings/stt")
def stt_settings_set(body: SttSettings):
    save_settings(stt_words=body.words.strip())
    return stt_settings()


class SttModel(BaseModel):
    model: str = Field(max_length=200)


@app.put("/settings/stt/model")
def stt_model_set(body: SttModel):
    """Switches the built-in Whisper model (Home Assistant's too); it loads on the next request,
    or now if it's kept loaded."""
    if stt is None:
        raise HTTPException(404, "Speech-to-text is off (--stt-model off).")
    if stt_model_fixed:
        raise HTTPException(409, "The model is set with --stt-model.")
    if body.model not in (*BUILTIN_MODELS, stt_requested):
        raise HTTPException(400, f"Unknown model '{body.model}'.")
    if body.model != stt.model_id:
        stt.set_model(body.model)
        save_settings(stt_model=body.model)
        if "stt" in keep_loaded:
            load_in_background(stt)
    return stt_settings()


DEFAULT_REMOTE_PORT = 10300  # wyoming-faster-whisper's
REMOTE_HOST = re.compile(r"^[A-Za-z0-9.\-]{1,253}$|^[0-9A-Fa-f:]{2,45}$")  # a name, IPv4 or IPv6


class SttRemote(BaseModel):
    host: str = Field("", max_length=255)
    port: int = Field(DEFAULT_REMOTE_PORT, ge=1, le=65535)


def stt_remote() -> tuple[str, int]:
    """The homelab Wyoming speech-to-text server saved in Settings; host "" = none."""
    settings = load_settings()
    port = settings.get("stt_remote_port", DEFAULT_REMOTE_PORT)
    return str(settings.get("stt_remote_host", "")), port if isinstance(port, int) else DEFAULT_REMOTE_PORT


def checked_remote(body: SttRemote) -> str:
    host = body.host.strip().strip("[]")
    if host and not REMOTE_HOST.match(host):
        raise HTTPException(400, "That isn't a host name or IP address.")
    return host


@app.put("/settings/stt/remote")
def stt_remote_set(body: SttRemote):
    save_settings(stt_remote_host=checked_remote(body), stt_remote_port=body.port)
    return stt_settings()


@app.post("/settings/stt/remote/test")
def stt_remote_test(body: SttRemote):
    """Asks the server what it offers: {"models": [...]}, or 502 with what went wrong."""
    import wyoming_service

    host = checked_remote(body)
    if not host:
        raise HTTPException(400, "Enter the server's host name or IP address.")
    try:
        return {"models": wyoming_service.remote_models(host, body.port)}
    except ValueError as e:
        raise HTTPException(502, str(e))


@app.post("/stt/transcribe")
def stt_transcribe_upload(file: UploadFile = File(...), engine: str = Form("builtin"), language: str = Form("")):
    """The Transcribe page: a recording (the page sends 16 kHz WAV) -> {"text", "language",
    "seconds" (the work), "duration" (the audio)}. engine: builtin (with the saved hint words
    for Hebrew) or remote (the homelab server in Settings). language "" = detect."""
    import wyoming_service

    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"The file is over {MAX_UPLOAD_BYTES // 2**20} MB.")
    try:
        audio = decode_audio(data)
    except ValueError as e:
        raise HTTPException(400, str(e))
    language = language.strip().lower()[:12] or None
    started = time.monotonic()
    if engine == "remote":
        host, port = stt_remote()
        if not host:
            raise HTTPException(400, "No homelab server is set in Settings.")
        try:
            text, found = wyoming_service.remote_transcribe(host, port, audio, language)
        except ValueError as e:
            raise HTTPException(502, str(e))
    elif engine == "builtin":
        if stt is None:
            raise HTTPException(404, "Speech-to-text is off (--stt-model off).")
        text, found = stt.transcribe(audio, language, stt_words() if language == "he" else ""), language
    else:
        raise HTTPException(400, f"Unknown engine '{engine}'.")
    return {"text": text, "language": found, "seconds": round(time.monotonic() - started, 2),
            "duration": round(len(audio) / 16000, 2)}


def stt_transcribe(audio: np.ndarray, language: str | None) -> str:
    """For Wyoming: with the saved hint words."""
    return stt.transcribe(audio, language, stt_words())


@app.post("/v1/audio/transcriptions")
def openai_transcriptions(file: UploadFile = File(...), model: str = Form("whisper-1"), language: str = Form("he"),
                          response_format: str = Form("json"), prompt: str = Form(""), temperature: float = Form(0.0)):
    """OpenAI-compatible speech-to-text (see stt.py). Any model name is accepted; prompt: hint
    words (the saved ones if empty); temperature is accepted and not used. response_format:
    json or text (verbose_json comes back as json with the duration)."""
    if stt is None:
        raise HTTPException(404, "Speech-to-text is off (--stt-model off).")
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"The file is over {MAX_UPLOAD_BYTES // 2**20} MB.")
    try:
        audio = decode_audio(data)
    except ValueError as e:
        raise HTTPException(400, str(e))
    text = stt.transcribe(audio, language or None, prompt[:MAX_STT_WORDS] or stt_words())
    if response_format == "text":
        return Response(text, media_type="text/plain; charset=utf-8")
    if response_format == "verbose_json":
        return {"task": "transcribe", "language": language, "duration": round(len(audio) / 16000, 2), "text": text}
    return {"text": text}


# --- Wyoming protocol for Home Assistant (see wyoming_service.py)

def wyoming_speak(text: str, voice_id: str) -> tuple[int, Iterator[np.ndarray]]:
    """The app's reading pipeline (dictionary, normalization, sentences, cache) for Wyoming,
    with failures as ValueError messages."""
    try:
        rate, pieces = reading_pieces(TTSRequest(text=text, voice=voice_id))
    except HTTPException as e:
        raise ValueError(e.detail)

    def checked():
        try:
            yield from pieces
        except HTTPException as e:
            raise ValueError(e.detail)

    return rate, checked()


if __name__ == "__main__":
    preload_kept_engines()
    if args.wyoming_port:
        import wyoming_service

        allowed = wyoming_service.client_policy(trusted_client, os.environ.get("WYOMING_ALLOW", ""))
        wyoming_service.start(args.host, args.wyoming_port, list_voices, wyoming_speak, default_voice, allowed,
                              transcribe=stt_transcribe if stt else None,
                              stt_model=lambda: (stt.model_id, stt.languages))
    import logging

    class QuietPolling(logging.Filter):
        """Leaves the page's every-few-seconds requests out of the log, so loading and errors stand out."""
        def filter(self, record):
            return not any(f'"GET {path} ' in record.getMessage() for path in ("/gpu/memory", "/status", "/health"))

    logging.getLogger("uvicorn.access").addFilter(QuietPolling())
    # After shutting down, uvicorn raises the SIGTERM it caught again, and Python's default action
    # ends the process at once, without atexit: the workers were left running (with their GPU
    # memory) when the server was stopped by kill, launchd or `docker stop`. Exit normally instead.
    import signal

    signal.signal(signal.SIGTERM, lambda *_: sys.exit(128 + signal.SIGTERM))
    uvicorn.run(app, host=args.host, port=args.port)
