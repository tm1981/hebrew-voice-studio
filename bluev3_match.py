"""BlueV3's "Closer match": a cloned voice tuned to its recording, so it sounds more like the speaker.

BlueV3 makes a voice (its "style", 50 x 256 numbers) in one pass over the first 9 seconds of a recording.
Here that style is a starting point: the recording is cleaned, cut at its pauses and transcribed, and the
style is moved, 110 small steps, to where the model best predicts those pieces. The model itself isn't
changed. The part of the voice that sets its pace stays the encoder's.

Measured on 5 recordings, 345 readings each (2026-12-25): speaker likeness (ReDimNet2) 0.64 -> 0.70,
naturalness (UTMOS) 3.16 -> 3.35, wrong readings 26 -> 25. By ear, on 9 sentences in 3 voices: closer for
one of them every time, no clear difference for the other two. On by default, as the owner chose.

It takes the original PyTorch weights (288 MB; the app reads with the ONNX files) and an NVIDIA GPU:
on a CPU the tuning would take about 5 minutes. Recordings in Hebrew or English.
"""
import gc
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

import gpu
from bluev3_net import BlueV3Net
from model_files import MODELS_DIR, ensure

VERSION = 2       # of the method: voices made by another one are made again
GUIDANCE = 0.75   # of the "guidance" setting: a tuned voice sounds best at 3.0 where the plain one does at 4.0
CHECKPOINT = "bluev3-torch/checkpoints/text2latent/ckpt_step_702000.pt"
SAMPLE_RATE, FRAME = 44100, 3072  # BlueV3's; one step of its latents is FRAME samples
RECORDING_SECONDS = 60            # of the recording that are used
PIECE_SECONDS, SHORTEST_PIECE = 9.0, 2.5
STEPS, WARM_UP, LEARNING_RATE = 110, 20, 5e-3
PULL = 1.0        # back to where it started: without it the voice drifts to the noise of these few seconds
PIECES_PER_STEP, NOISES_PER_STEP = 8, 24

CLEANER, CLEANER_REVISION = "sarulab-speech/sidon-v0.1", "b3b02d8bbd55fdbc410e6e46e76ef95ace4fbf52"


class NothingToMatch(ValueError):
    """The recording has no speech in a language BlueV3 is tuned in here."""


def clean(audio: np.ndarray, rate: int) -> tuple[np.ndarray, int]:
    """Noise and room sound removed by Sidon (MIT), up to 96 s. As in its authors' demo. -> 48 kHz"""
    import torchaudio
    from huggingface_hub import hf_hub_download
    from transformers import SeamlessM4TFeatureExtractor

    kind = "cuda" if torch.cuda.is_available() else "cpu"
    heard, spoken = (torch.jit.load(hf_hub_download(CLEANER, f"{part}_{kind}.pt", revision=CLEANER_REVISION), map_location=kind).eval()
                     for part in ("feature_extractor", "decoder"))
    sound = torchaudio.functional.resample(torch.from_numpy(audio)[None], rate, 16000)
    sound = torchaudio.functional.highpass_biquad(0.9 * sound / sound.abs().max().clamp_min(1e-8), 16000, 50.0)
    sound = torch.nn.functional.pad(sound, (160, 24000 + 160))[0].numpy()  # it needs silence after the last word
    features = SeamlessM4TFeatureExtractor()(sound, sampling_rate=16000, return_tensors="pt")["input_features"]
    with torch.inference_mode():
        out = spoken(heard(features.to(kind))["last_hidden_state"].transpose(1, 2)).flatten()
    return out[: int(len(audio) / rate * 48000)].clamp(-1, 1).float().cpu().numpy(), 48000


def pieces(audio: np.ndarray, rate: int) -> list[tuple[float, float]]:
    """(start, end) in seconds of parts up to PIECE_SECONDS long, cut in the longest pause in reach."""
    hop = int(rate * 0.02)
    frames = len(audio) // hop
    level = np.sqrt((audio[: frames * hop].reshape(-1, hop) ** 2).mean(1))
    quiet = np.concatenate([[False], level < level.max() * 10 ** (-32 / 20), [False]])
    starts, ends = (np.flatnonzero(np.diff(quiet.astype(int)) == way) for way in (1, -1))
    pauses = [((s + e) / 2 * 0.02, e - s) for s, e in zip(starts, ends) if e - s >= 8]  # at least 0.16 s
    cuts, total = [0.0], frames * 0.02
    while total - cuts[-1] > PIECE_SECONDS:
        reach = [(length, at) for at, length in pauses if cuts[-1] + SHORTEST_PIECE <= at <= cuts[-1] + PIECE_SECONDS]
        cuts.append(max(reach)[1] if reach else cuts[-1] + PIECE_SECONDS)
    return list(zip(cuts, cuts[1:] + [total]))


class Encoder:
    """BlueV3's own reference encoder, which also shows the latents it makes of the sound on the way."""

    LATENTS = "/Mul_2_output_0"  # in the pinned reference_encoder.onnx, before it is cut to 9 s

    def __init__(self, onnx_dir: Path):
        import onnx
        import onnxruntime as ort

        graph = onnx.load(str(onnx_dir / "reference_encoder.onnx"))
        graph.graph.output.append(onnx.helper.make_tensor_value_info(self.LATENTS, onnx.TensorProto.FLOAT, None))
        self.session = ort.InferenceSession(graph.SerializeToString(), providers=["CPUExecutionProvider"])

    def _run(self, names: list[str], audio: np.ndarray):
        padded = np.pad(audio, (0, -len(audio) % FRAME))[None].astype(np.float32)
        return self.session.run(names, {"wav": padded})

    def style(self, audio: np.ndarray):
        return self._run(["style_ttl", "style_dp"], audio)

    def latents(self, audio: np.ndarray) -> np.ndarray:
        return self._run([self.LATENTS], audio)[0][0]


def transcribe(parts: list[np.ndarray]) -> list[tuple[str, str] | None]:
    """(words, "he" or "en") of each part, None where neither is spoken. The Hebrew Whisper takes any
    speech for Hebrew and translates it; told that it is English, it writes what is said, Hebrew too."""
    from stt import SpeechToText, resample_16k, script_language

    whisper, found = SpeechToText(gpu.device()), []
    try:
        for part in parts:
            sound = resample_16k(part, SAMPLE_RATE)
            words = whisper.transcribe(sound, "en")
            language = script_language(words)
            if language == "he":
                words = whisper.transcribe(sound, "he")
            found.append((words, language) if words and language in ("he", "en") else None)
        return found
    finally:
        whisper.unload()


def load_net(device: str) -> BlueV3Net:
    path = ensure("bluev3-torch", CHECKPOINT)
    return BlueV3Net(torch.load(path, map_location="cpu", weights_only=True)).to(device)


def prediction_loss(net: BlueV3Net, examples: list[tuple[np.ndarray, np.ndarray]]):
    """-> loss(style, generator): how far off the model is when it reads the examples (text ids, latents)
    in that style, each from several points between noise and speech, as in its training."""
    device = next(net.parameters()).device

    def batch(chosen):
        ids = torch.zeros(len(chosen), max(len(i) for i, _ in chosen), dtype=torch.long)
        latents = torch.zeros(len(chosen), chosen[0][1].shape[0], max(z.shape[1] for _, z in chosen))
        text_mask, mask = torch.zeros(len(ids), 1, ids.shape[1]), torch.zeros(len(ids), 1, latents.shape[2])
        for row, (i, z) in enumerate(chosen):
            ids[row, : len(i)], text_mask[row, :, : len(i)] = torch.from_numpy(i), 1
            latents[row, :, : z.shape[1]], mask[row, :, : z.shape[1]] = torch.from_numpy(z), 1
        copies = max(6, NOISES_PER_STEP // len(chosen))
        return [x.to(device).repeat_interleave(copies, 0) for x in (ids, text_mask, latents, mask)]

    def loss(style, generator):
        order = torch.randperm(len(examples), generator=generator, device=generator.device)[:PIECES_PER_STEP]
        ids, text_mask, speech, mask = batch([examples[i] for i in order.tolist()])
        style = style.expand(len(ids), -1, -1)
        t = torch.rand(len(ids), generator=generator, device=device)
        noise = torch.randn(speech.shape, generator=generator, device=device)
        at = noise + t[:, None, None] * (speech - noise)
        flow = net.flow(at * mask, net.text_encoder(ids, style, text_mask), style, mask, text_mask, t)
        return ((flow - (speech - noise)).abs() * mask).sum() / (mask.sum() * speech.shape[1])

    return loss


def tune(loss, start: torch.Tensor) -> torch.Tensor:
    """The style near `start` where loss(style, generator) is lowest."""
    moved = torch.zeros_like(start, requires_grad=True)
    optimizer = torch.optim.AdamW([moved], weight_decay=0.0)
    generator = torch.Generator(start.device).manual_seed(0)  # the same recording gives the same voice
    for step in range(1, STEPS + 1):
        optimizer.param_groups[0]["lr"] = LEARNING_RATE * min(1, step / WARM_UP) * (1 - 0.9 * step / STEPS)
        optimizer.zero_grad()
        (loss(start + moved, generator) + PULL * (moved ** 2).mean()).backward()
        torch.nn.utils.clip_grad_norm_([moved], 1.0)
        optimizer.step()
    return (start + moved).detach()


def closer_style(recording: Path, text_ids, onnx_dir: Path) -> dict:
    """The recording's voice as a BlueV3 voice file. text_ids(words, language) -> the ids BlueV3 reads
    them as. NothingToMatch if it has no speech to go by."""
    import librosa
    from blue_onnx.style import _resample_training

    from engines import CLIP_PEAK, CLIP_RMS, TRIM_TOP_DB, level

    began = time.monotonic()
    print(f"[bluev3] {recording.stem}: making a closer match, once for this recording", flush=True)
    try:
        audio, rate = sf.read(str(recording), dtype="float32", always_2d=True)
        audio, rate = clean(audio.mean(axis=1)[: RECORDING_SECONDS * rate], rate)
        audio = _resample_training(audio, rate, SAMPLE_RATE)  # as BlueV3 resamples a recording
        audio, _ = librosa.effects.trim((np.round(audio * 32767) / 32767).astype(np.float32), top_db=TRIM_TOP_DB)
        audio = level(audio, CLIP_RMS, CLIP_PEAK)
        gpu.empty_cache()
        parts = [audio[int(start * SAMPLE_RATE): int(end * SAMPLE_RATE)] for start, end in pieces(audio, SAMPLE_RATE)]
        encoder = Encoder(onnx_dir)
        examples = [(text_ids(*said), encoder.latents(part)) for part, said in zip(parts, transcribe(parts)) if said]
        if not examples:
            raise NothingToMatch("no Hebrew or English speech was heard in the recording")
        style, pace = encoder.style(audio)
        net = load_net(gpu.device())
        style = tune(prediction_loss(net, examples), torch.from_numpy(style).to(gpu.device())).cpu().numpy()
        print(f"[bluev3] {recording.stem}: closer match made from {len(examples)} pieces in "
              f"{time.monotonic() - began:.0f}s", flush=True)
        return {key: {"data": value.tolist(), "dims": list(value.shape)}
                for key, value in (("style_ttl", style), ("style_dp", pace))}
    finally:
        net = None
        gc.collect()
        gpu.empty_cache()
