"""Model files that don't come through an engine's own Hugging Face download, fetched into
models/ the first time an engine needs them (Hugging Face models the engines load themselves
already land in models/hf). Lets a fresh install, or the Docker image with an empty models
volume, start without the manual download steps.

Only the standard library and huggingface_hub here: the GPU workers import it from their envs.
"""
import os
import tempfile
import urllib.request
from pathlib import Path

from paths import MODELS_DIR

# name -> (kind, source, files, target): ("hf", repo@revision, [files] or None for the whole repo, folder)
# or ("url", url, None, file). The revisions are the versions the app was tested with: a repository's
# latest one can change under the app.
SOURCES = {
    "blue-onnx-v2": ("hf", "notmax123/blue-onnx-v2@cd1093eaa920136e7a727dfb92d5f7879039e587", None, "blue-onnx-v2"),
    "bluetts-2.5": ("hf", "notmax123/BlueTTS2.5-onnx@95feb5d0cbfc8e5a95bffb067d03537cbf35be3e", None, "bluetts-2.5"),
    # Tag v3.0.0: its top-level model.safetensors is the BlueCodec 1.5M that BlueTTS 2.5 was
    # exported with (the earlier pin, b75ba36, was removed when the history was rewritten).
    # Later commits replace that file with the BlueV3 codec, whose latents Blue 2.5 can't use.
    "blue-codec": ("hf", "notmax123/blue-codec@bb44c859e1467a076b2ad42f7947578eec023240", ["model.safetensors", "README.md"], "blue-codec"),
    # BlueV3: the CPU/Mac graphs (onnx/, without the ungated int8 one), its voices and the polyg2p data for
    # English, German, Spanish and Italian. Hebrew reads with renikud-plus below, the same weights it ships.
    "bluev3": ("hf", "notmax123/BlueV3-onnx@e9fbcd90b01e0f265c176ce00533bb14fc329944",
               ["onnx/*.json", "onnx/*.npz", "onnx/duration_predictor_style.onnx", "onnx/reference_encoder.onnx",
                "onnx/text_encoder.onnx", "onnx/vector_estimator.onnx", "onnx/vocoder.onnx", "voices/*.json",
                "frontend/polyg2p_data/*", "LICENSE*", "LICENSES.md", "README.md"], "bluev3"),
    # The same version of BlueV3 in PyTorch, for "Closer match" only (bluev3_match.py).
    "bluev3-torch": ("hf", "notmax123/BlueV3@0320f8ced50658ee7ce703822c704852be845f69",
                     ["checkpoints/text2latent/ckpt_step_702000.pt", "README.md"], "bluev3-torch"),
    "renikud-plus": ("hf", "notmax123/RenikudPlus@679c56ca449d41873fb8ff7711ddf7563d28198f", ["model.onnx"], "renikud-plus"),
    # The other choice of the "phonemes" setting (hebrew_phonemes.py). fp16: the int8 file is as accurate on
    # paper, but a voice tested with both read worse with it.
    "kolai-nikud": ("hf", "kolai-he/KolAI-Nikud@9002cd55d701e66c402f33cb1cb584688f35318b",
                    ["kolai-nikud-v10c-fp16.onnx"], "kolai-nikud"),
    "kokoro-hebrew": ("hf", "thewh1teagle/kokoro-hebrew-nc@07e2334fc252d7965cb8dbd503bf7565bad71228", None, "kokoro-hebrew"),
    "phonikud": ("hf", "thewh1teagle/phonikud-onnx@b806189fe1fc0085b1012b7560ffb5e8ecfd72a2", ["phonikud-1.0.int8.onnx"], "kokoro-hebrew"),
    "kokoro-english-voices": ("url", "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
                                     "model-files-v1.0/voices-v1.0.bin", None, "kokoro-hebrew/voices-english.bin"),
    # The large variant of Pokka 1.1; its smaller "mini" did worse in Levantine (see PokkaEngine)
    "pokka": ("hf", "bgub/pokka@1d01f1defb43f71f35869675f0dd00be3a366ed1", ["pokka-q8/*", "README.md", "LICENSE*"], "pokka"),
    "dicta": ("url", "https://github.com/thewh1teagle/dicta-onnx/releases/download/"
                     "model-files-v1.0/dicta-1.0.int8.onnx", None, "dicta-1.0.int8.onnx"),
}


def ensure(name: str, marker: str) -> Path:
    """Path of models/<marker>, downloading SOURCES[name] first if it isn't there."""
    path = MODELS_DIR / marker
    if path.exists():
        return path
    kind, source, files, target = SOURCES[name]
    print(f"Downloading {name} into {MODELS_DIR.name}/{Path(target).parts[0]} (first use)...", flush=True)
    if kind == "hf":
        from huggingface_hub import snapshot_download

        repo, _, revision = source.partition("@")
        snapshot_download(repo, revision=revision or None, allow_patterns=files, local_dir=str(MODELS_DIR / target))
    else:
        out = MODELS_DIR / target
        out.parent.mkdir(parents=True, exist_ok=True)
        # to a temp name first: two processes may want the same file, and a broken
        # download must not look finished
        fd, tmp = tempfile.mkstemp(dir=out.parent, suffix=".part")
        os.close(fd)
        try:
            urllib.request.urlretrieve(source, tmp)
            os.replace(tmp, out)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
    if not path.exists():
        raise FileNotFoundError(f"{name}: downloaded, but {path} is still missing")
    return path
