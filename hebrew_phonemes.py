"""The Hebrew pronunciation models an engine can read with (the "phonemes" setting).

renikud: RenikudPlus, where the web UI starts (but for BlueV3), and what these engines' voices were
         trained on.
kolai:   KolAI-Nikud, a fine-tune of it in the same file format. On MILIM-Bench (1,653 sentences) it is
         better at names, stress and gender, and worse at everyday speech, because it reads more formally
         ("umachar" where people say "vemachar"). Overall 73.1% against 71.6%. BlueV3's default, and
         what the API reads with unless asked for another (engines.PHONEMES).

Only the standard library here: the GPU workers import it from their envs too.
"""
import threading

from model_files import ensure

DEFAULT = "renikud"
FILES = {  # name -> (model_files.SOURCES key, file in models/)
    "renikud": ("renikud-plus", "renikud-plus/model.onnx"),
    "kolai": ("kolai-nikud", "kolai-nikud/kolai-nikud-v10c-fp16.onnx"),
}
_loaded: dict = {}
_lock = threading.Lock()


def _read_stress_mark(g2p) -> None:
    """U+05AB on a letter sets its word's stress: BlueV3's own addition to the pronunciation model. It is
    made to a shared copy, so it is made here, for every engine that reads niqqud, and not on BlueV3's first use."""
    try:
        from blue_onnx.siteflow import reads_points
    except ImportError:  # the GPU workers' envs, or a blue-onnx older than requirements/ asks for
        return
    reads_points(g2p)


def load(name: str, **settings):
    """The model as a renikud_onnx.G2P, downloaded and loaded on first use, then shared by the engines
    in this process. settings: G2P's own, such as niqqud="use"."""
    key = (name, *sorted(settings.items()))
    with _lock:
        if key not in _loaded:
            path = ensure(*FILES[name])
            from renikud_onnx import G2P

            g2p = G2P(str(path), **settings)
            if settings.get("niqqud") == "use":
                _read_stress_mark(g2p)
            _loaded[key] = g2p
        return _loaded[key]
