"""ZONOS3-Mini worker (runs in the server's own env; Linux and macOS).

Zyphra's small text-to-speech model (800M parameters, Apache-2.0), through its C++/ggml server
built with CUDA in the Docker image (/opt/zonos3), or with Metal on a Mac by
tools/build_zonos3_mac.sh (start.sh sets ZONOS3_SERVER). This worker starts that server on a free
local port and passes requests on. The model's PyTorch server needs kernels that only exist for
some GPUs, so the portable ggml build with the quantized weights is what runs here: about 7x
real time and about 3.4 GB of GPU memory on an RTX 5090.

Hebrew is not on the model's language list, but it reads Hebrew well when the voice is cloned
from a Hebrew recording (0-1 of 30 test sentences with words added or dropped); with its own
English voices Hebrew comes out as babble (13 of 15). So the voices are only the recordings in
voices/, by speaker embedding.

Pace: the model takes a speaking rate in UTF-8 bytes per second (Hebrew letters are 2 bytes).
Left unset it reads Hebrew slowly, about 14; 18 sounds like the other engines. From 22 up words
start to go missing (2 of 5 at 22, 5 of 5 at 26), so speed is kept inside that range.
"""
import atexit
import base64
import ctypes
import io
import json
import os
import secrets
import signal
import site
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf
from huggingface_hub import hf_hub_download

from worker_common import serve

SERVER = Path(os.environ.get("ZONOS3_SERVER", "/opt/zonos3/zonos3-server"))
REPO = "Zyphra/ZONOS3-Mini"
# A fixed revision, the one the server in the image was built for and tested with. The repository's
# latest version renamed these files three days after this engine was added (zonos3-ptq.gguf became
# backbone-ptq.gguf), and every first load failed with "404 Not Found".
REVISION = "24f39592cf5521d675d96db41fc379af3ad369be"
FILES = ["gguf/zonos3-ptq.gguf", "gguf/zac-keep2.gguf", "gguf/spk-encoder.gguf"]  # the server finds the last two beside the first
RATE, MIN_RATE, MAX_RATE = 18.0, 12.0, 21.0
FRAME_RATE = 15  # the codec's frames per second
END_DB, END_FRAMES = -40.0, 3  # a reading whose last 20 ms is louder than END_DB is retaken END_FRAMES longer
FADE_SECONDS = 0.04
EMPTY_RETRIES = 3


def end_level(audio, sample_rate: int) -> float:
    """The last 20 ms against the loud part of the reading, in dB."""
    w = int(sample_rate * 0.02)
    n = len(audio) // w
    if n < 2:
        return -200.0
    rms = np.sqrt((audio[: n * w].reshape(n, -1) ** 2).mean(1)) + 1e-9
    return float(20 * np.log10(rms[-1] / np.percentile(rms, 95)))


def fade_out(audio, sample_rate: int):
    """Takes the click off whatever sound is left at the very end."""
    n = min(len(audio), int(sample_rate * FADE_SECONDS))
    if n:
        audio = audio.copy()
        audio[-n:] *= np.linspace(1.0, 0.0, n, dtype=audio.dtype)
    return audio


def die_with_parent() -> None:
    """The ggml server must not outlive this worker, which exits abruptly when the engine is unloaded."""
    ctypes.CDLL("libc.so.6").prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG


def start_server(args: list[str], env: dict) -> subprocess.Popen:
    if sys.platform == "linux":
        return subprocess.Popen(args, preexec_fn=die_with_parent, env=env)
    # macOS has no PR_SET_PDEATHSIG: a shell runs the server (its exit code is the server's) with a
    # watcher beside it that stops the server once this worker is gone.
    watch = f'"$@" & s=$!; (while kill -0 {os.getpid()} 2>/dev/null; do sleep 1; done; kill $s 2>/dev/null) & ' \
            'w=$!; wait $s; code=$?; kill $w 2>/dev/null; exit $code'
    return subprocess.Popen(["/bin/sh", "-c", watch, "zonos3", *args], env=env)


class Zonos3Backend:
    native_speed = True
    custom_voices = True
    sample_rate = 44100

    def __init__(self):
        self.voices: dict = {}  # name -> the recording, base64
        self.speaker_ids: dict = {}  # name -> the server's id for it
        self.builtin_voices: set = set()
        # The server keeps uploaded speakers per session, in memory, for as long as it runs.
        self.session = secrets.token_hex(16)
        self.min_frames = True  # cleared if the server turns out to be built without the patch

    def load(self):
        print("Loading ZONOS3-Mini...", flush=True)
        model = [hf_hub_download(REPO, f, revision=REVISION) for f in FILES][0]
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        # The server's CUDA libraries are the nvidia-* wheels of this env (the image has no CUDA
        # toolkit); its own ggml libraries sit beside it.
        libs = [str(SERVER.parent), *(str(p) for folder in site.getsitepackages() for p in Path(folder, "nvidia").glob("*/lib"))]
        self.process = start_server([str(SERVER), model, "--gpu", "--port", str(port)],
                                    {**os.environ, "LD_LIBRARY_PATH": ":".join(libs)})
        atexit.register(self.process.kill)
        deadline = time.monotonic() + 600  # the first start warms up the model, about a minute
        while True:
            try:
                urllib.request.urlopen(f"{self.url}/v2/capabilities", timeout=2).read()
                break
            except (urllib.error.URLError, OSError):
                if self.process.poll() is not None:
                    raise RuntimeError(f"the ZONOS3 server exited with code {self.process.returncode}")
                if time.monotonic() > deadline:
                    raise RuntimeError("the ZONOS3 server didn't start within 10 minutes")
                time.sleep(1)

    def _post(self, path: str, body: dict) -> bytes:
        request = urllib.request.Request(f"{self.url}{path}", json.dumps(body).encode(),
                                         {"Content-Type": "application/json", "X-TTS-Session-ID": self.session})
        try:
            return urllib.request.urlopen(request, timeout=570).read()
        except urllib.error.HTTPError as e:
            raise RuntimeError(e.read().decode(errors="replace")[:300])

    # A recording sent with every sentence is decoded (ffmpeg) and turned into a speaker embedding
    # every time: on an M5 Pro 1.55 s of the 1.85 s a sentence took (2.7x real time). Uploaded once
    # as a cached speaker, its embedding is made on first use and kept: 0.29 s (17x), and the same
    # audio sample for sample. (Its exported embedding sent back as a .npy file changes the voice.)
    def add_voice(self, name: str, path: Path):
        self.voices[name] = base64.b64encode(Path(path).read_bytes()).decode()
        self.speaker_ids[name] = json.loads(self._post("/v2/speakers", {"speaker_audio_base64": self.voices[name], "label": name}))["id"]

    def remove_voice(self, name: str):
        # The server has no way to delete a cached speaker; it is dropped when the worker stops.
        self.voices.pop(name, None)
        self.speaker_ids.pop(name, None)

    def _generate(self, text: str, voice: str, speed: float, seed: int, min_frames: int = 0):
        body = {"text": text.rstrip() + "\n\n", "stream": False, "format": "wav", "fade_out_ms": 0, "seed": seed,
                "speaker_embedding_id": self.speaker_ids[voice], "speaker_mode": "embedding",
                "condition_values": {"speaking_rate": min(max(RATE * speed, MIN_RATE), MAX_RATE)}}
        if min_frames:
            body["min_frames"] = min_frames
        audio, self.sample_rate = sf.read(io.BytesIO(self._post("/v2/generate", body)), dtype="float32")
        return audio

    def synthesize(self, text: str, voice: str, speed: float, seed=None, **_):
        # The model stops on a whole frame (15 a second), and often a frame too early: half of 24 test
        # readings ended while the voice was still sounding (the last 20 ms above -25 dB). Blank lines
        # after the text help a little; streaming, other endings ("...", " .") and other condition values
        # didn't. A cut-off reading is taken again with the same seed, which gives the same audio up to
        # that point, and the end held off for END_FRAMES more frames (min_frames, a patched server; see
        # tools/zonos3-min-frames.patch): the voice then dies away and the model ends on silence.
        if seed is None:
            seed = secrets.randbelow(2**31)
        # Now and then the model stops at once and the reading is a blink of silence (0.07 s; 5 of 90
        # test readings, mostly with one recorded voice). For some sentences it is the text itself:
        # "אנחנו נוסעים לים בסוף השבוע." with that voice was empty with 7 of 12 seeds, but with a space
        # before it was read 11 of 12 times. So an empty reading is asked for again with a space in
        # front and the next seed.
        for attempt in range(EMPTY_RETRIES + 1):
            if attempt:
                text, seed = " " + text.lstrip(), (seed + 1) % 2**31
            audio = self._generate(text, voice, speed, seed)
            if len(audio) >= 0.25 * self.sample_rate and abs(audio).max() > 0.01:
                break
            print(f"ZONOS3 gave an empty reading (try {attempt + 1}), asking again", flush=True)
        else:
            raise RuntimeError(f"ZONOS3-Mini gave an empty reading {EMPTY_RETRIES + 1} times in a row")
        if self.min_frames and len(audio) and end_level(audio, self.sample_rate) > END_DB:
            frames = round(len(audio) * FRAME_RATE / self.sample_rate)
            try:
                audio = self._generate(text, voice, speed, seed, frames + END_FRAMES)
            except RuntimeError as e:
                if "min_frames" not in str(e):
                    raise
                # a server built without the patch: keep the cut-off reading
                print("ZONOS3: this server has no min_frames (rebuild it), so endings stay as they are", flush=True)
                self.min_frames = False
        return fade_out(audio, self.sample_rate)


if __name__ == "__main__":
    serve(Zonos3Backend(), "ZONOS3-Mini worker")
