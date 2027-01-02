# Hebrew Voice Studio

A local text-to-speech server for Hebrew that runs several open models behind one API and
one web UI (English and Hebrew). Everything runs on your own machines: nothing is sent to
a cloud service.

- **Web UI** at `http://localhost:8010`: read text aloud, compare engines, edit single
  sentences, a library of everything you made, long documents chapter by chapter, voice
  cloning with a clip editor, and a pronunciation dictionary.
- **HTTP API**, including an **OpenAI-compatible** `/v1/audio/speech`, so tools that speak
  to OpenAI TTS (Home Assistant, Open WebUI, scripts) can use it by changing the base URL.

## Engines

| Engine | Runs on | Built-in voices | Clones a voice from a recording | Notes |
|---|---|---|---|---|
| **LightBlue** (BlueTTS v2) | CPU, in the server | adam, daniel, lily, noa | yes (rough: tone only) | Very fast; the default. Reads English inside Hebrew text. |
| **Blue 2.5** (BlueTTS v2.5) | CPU, in the server | Female (Hebrew), Christabel, Liberty, Decker, Jason | yes (voice likeness on par with LightBlue) | Newer model by LightBlue's author (more training, 7 languages in its mix); about half LightBlue's speed. |
| **BlueV3** | CPU, in the server | maya, noa, lily, tamar, shira, yael, emma, sara, adam, daniel, david, jonathan, ethan, michael, ariel | yes | Successor of Blue 2.5 by the same author (Nov 2026). Reads Hebrew, English, German, Spanish, Italian and Russian, and reads numbers, dates and Latin words inside Hebrew itself. Niqqud you type sets a word's vowels, and the stress mark its stress. About 21x real time on an M5 Pro; 10 to 11 of 12 test sentences word for word, with a recorded voice too. The app reads Hebrew a little faster than the model's own pace, which sounded slow, and shortens the silence after each sentence. |
| **Kokoro** Hebrew | CPU, in the server | shaul, plus alice, emma, heart, lewis, michael, onyx, puck, and heart, emma and michael blended with Shaul | no | Fast and clear. Non-commercial license. |
| **Pokka** 1.1 | GPU or CPU, in the server | female (Arabic) | yes | **Levantine Arabic** even when the GPU is full, and four other Arabic dialects (a setting in Advanced). Reads English, not Hebrew. Second to Replica Harf SY in a blind test of Levantine sentences. About 50x real time on an RTX 5090 with 1.1 GB of GPU memory; without room there it reads on the CPU, at 1.5 to 6x, with about 0.7 GB of normal memory. |
| **Chatterbox** Multilingual | GPU, in the server | default | yes | Expression and voice-adherence controls. About 4x real time, about 4 GB. Also reads Arabic. |
| **OmniVoice** | GPU, worker process (env `omnivoice`) | female, male | yes (good) | Started and stopped by the server. |
| **Higgs Audio v3** (Boson AI's Higgs TTS 3, 4B) | GPU, worker process (env `higgs`) | 6 generic presets | yes (good) | About 2.5x real time. 9 of 60 test sentences had a garbled word in testing. |
| **QwenTTS-he** (Qwen3-TTS 1.7B + Hebrew adapter) | GPU, worker process (env `qwentts`) | female, male | yes (good) | Clearest in testing; about 8x real time. |
| **Magpie-TTS Hebrew** (NVIDIA Magpie 357M + Hebrew fine-tune) | GPU, worker process (env `magpie`) | 15 Hebrew voices (female1-5, male1-5, voice1-3, female1-he, male1-he) | no | Very clear (98-99% of words heard in testing); about 1.4x real time, 22 kHz. |
| **F5-TTS Hebrew** (F5-TTS + Hebrew fine-tune) | GPU, worker process (env `f5`) | your recorded voices only | yes | Clear (no words added or dropped in 30 test sentences); about 2.5x real time, 24 kHz. Needs at least one recorded voice. |
| **VibeVoice 1.5B / 7B** (Microsoft) | GPU, worker process (env `omnivoice`) | alice, carter, frank, maya, samuel | yes (no transcript needed) | **English first.** Long-form, natural English; Hebrew with an English accent; about real time (1.5B). Starts unloaded: the first reading loads it (1.5B: about 7 GB of GPU memory, 7B: about 19 GB). |
| **Ming-3.0-tts** (inclusionAI, 0.5B) | GPU, worker process (env `ming`) | emma, george, charlotte | yes | **English only:** Hebrew text comes out as nonsense, though a recording of a Hebrew speaker works as the voice. About real time, 3.7 GB of GPU memory, 44 kHz. |
| **Fish Audio Drama 3** (35B, 4-bit weights) | GPU, worker process (env `drama`) | a random voice | yes | Reads Hebrew and English. Very good English; in Hebrew 5 of 60 test readings had words added or dropped and 23 had a misheard word. About 1.5x real time, up to 21 GB of GPU memory, 44 kHz. The first start downloads about 40 GB. |
| **Breeze TTS 2 / Fast** (BreezeBlue) | GPU, worker process (env `breeze`) | a random voice, a new one for each sentence | yes | **English only**, like Ming. The normal mode takes about 2.5 s per second of audio and 9.2 GB of GPU memory; Fast about 3x real time and 16 to 19 GB. Can follow a written description of the voice. |
| **ZONOS3-Mini** (Zyphra, 800M) | GPU, **Docker image or Mac** (its C++ server is built there, or [on the Mac](#macos-apple-silicon)) | none: recorded voices only | yes | Reads Hebrew well with a voice recorded in Hebrew (1 of 30 test readings had words added or dropped); its own English voices babble in Hebrew, so they aren't offered. The model often stops a moment before the last sound has died away; such a reading is made again with the same seed and the end held off a little (a small patch to its server, `tools/zonos3-min-frames.patch`), which fixed all 15 of 24 test readings that needed it. About 7x real time on an RTX 5090 before that fix, which makes about 6 in 10 readings twice (on a Mac it went from 17x to 10x). 3.4 GB of GPU memory, 44 kHz. |
| **voxtream2-he** (flowty1, 0.5B) | GPU, **Docker image only** (env `voxtream`) | none: recorded voices only | yes | A Hebrew fine-tune of the streaming model Voxtream 2. About 4x real time, 2.5 GB. Its own page says the output is not always stable; the recording is cleaned first (Sidon), which removed the errors and the background sound in testing. |
| **VoXtream3** (KTH) | GPU, worker process (env `voxtream3`) | none: recorded voices only | yes | The successor of the model under voxtream2-he, with 80 languages; the app sends it Hebrew, English and Arabic. It copies the recording's noise too, so the recording is cleaned first (**Clean the recording first**, in Advanced). 6 of 138 test readings had words added or dropped. About 8x real time, 2.5 GB, 24 kHz. Ignores typed niqqud. Non-commercial license. |
| **Replica Harf SY** (OmniVoice trained further) | GPU, worker process (env `omnivoice`) | female, male | yes | **Levantine Arabic first.** Best of four in a blind test of Levantine sentences. Reads English; Hebrew often comes out wrong. About 3 to 4 GB of GPU memory, 6.3 GB for a moment when a new recorded voice is prepared. Non-commercial license. |
| **Qwen3-TTS Arabic** (Qwen3-TTS trained further) | GPU, worker process (env `qwentts`) | female, male | yes | **Arabic dialects with emotions:** Levantine (the default), Palestinian, Lebanese, Syrian, Egyptian and others, and joy, sadness, anger and more, in its settings. Reads English. Not yet judged by listening. About 5.3 GB of GPU memory. Research use only. |
| **Zonos-Hebrew** | GPU, Docker on another machine | default | yes | Optional, off by default. Hebrew only; has emotions. |

Chatterbox and VoXtream3 also read Arabic. They find Arabic by themselves in each sentence, so there's nothing to
choose, and Hebrew, English and Arabic sentences can share one text. Numbers, dates, times
and phone numbers in Arabic sentences become Arabic words. Replica Harf SY is made for Levantine Arabic and is
the best one for it; Pokka also reads it when the GPU is full. The other engines haven't been tested with Arabic.

English words inside Hebrew text, and English-only text, are read by every engine except
Zonos, which reads Hebrew only, and F5-TTS, which reads a sentence in Hebrew or in English but
not a mix of both (the app marks them). Kokoro and Magpie
read English with their Hebrew voices, so with a Hebrew accent. VibeVoice is the reverse
(marked "English first"): Hebrew comes out with an English accent and some words added or
dropped. It does best on the 7B model with a clean recording of a Hebrew speaker, and worse with
niqqud or romanized text. Some takes come out with sound behind the voice, so a noisy take is
read again, up to 3 times; turn this off in Advanced for readings about twice as fast.
Ming-3.0-tts and Breeze TTS 2 (marked "English only") don't read Hebrew at all: it comes out as
nonsense.

Every engine is optional at runtime: one that fails to load is skipped, and the server
runs with the rest.

### Auto: Hebrew, Arabic and English in one voice

Choose the engine **Auto** and one of your recorded voices, and each sentence is read by the engine
for its language: BlueV3 for Hebrew and Pokka for Arabic, unless you choose others under the engine box.
English words stay in their sentence; a sentence only in English is read like the one before it, or by an
engine of its own. A sentence with both Hebrew and Arabic is cut where the language changes. `female`
(and `male`, when both engines have one) are built-in voices, different people in each engine.

In the API it's the voice `auto/<name>`, everywhere a voice is accepted. The choices are saved on the server
(`PUT /settings/auto {"arabic": "harf"}`), and one request can have its own: `"options": {"auto": {"arabic": "harf"}}`.

### Choosing which engines start

`VOICE_ENGINES` is a comma-separated list of engine names. Only those engines start, and only
their models get downloaded. Unset, every engine starts (Zonos only if `ZONOS_URL` is set).

| Name | Engine |
|---|---|
| `lightblue` | LightBlue |
| `blue25` | Blue 2.5 |
| `bluev3` | BlueV3 |
| `kokoro` | Kokoro Hebrew |
| `pokka` | Pokka |
| `chatterbox` | Chatterbox Multilingual |
| `omnivoice` | OmniVoice |
| `harf` | Replica Harf SY |
| `qwenarabic` | Qwen3-TTS Arabic |
| `higgs` | Higgs Audio v3 |
| `qwen` | QwenTTS-he |
| `magpie` | Magpie-TTS Hebrew |
| `f5` | F5-TTS Hebrew |
| `vibevoice` | VibeVoice 1.5B |
| `vibevoice7b` | VibeVoice 7B |
| `ming` | Ming-3.0-tts |
| `drama` | Fish Audio Drama 3 |
| `breeze` | Breeze TTS 2 |
| `breezefast` | Breeze TTS 2 Fast |
| `zonos3` | ZONOS3-Mini (Docker image, or a Mac) |
| `voxtream` | voxtream2-he (Docker image only) |
| `voxtream3` | VoXtream3 |
| `zonos` | Zonos-Hebrew (also needs `ZONOS_URL`) |

If you set `VOICE_ENGINES` and want Zonos, include `zonos` in the list. A misspelled name gives
no error: that engine just doesn't start.

**Self-contained:** the code, models, voices and fonts all live inside this folder. Model
downloads go to `models\hf` (the server points `HF_HOME` and `TORCH_HOME` at folders under
`models\`), not to your user profile, so the folder can be copied or packed into a Docker
image as it is. The only things outside it are the conda environments themselves.

## Requirements

- Windows 10/11 (developed and tested on Windows 11). Linux should work for everything
  except the `.bat` files, but is untested. On a Mac, the CPU engines run: see
  [macOS](#macos-apple-silicon).
- An NVIDIA GPU for Chatterbox, OmniVoice, Higgs, QwenTTS-he, Magpie and F5-TTS: about 23 GB
  with all of them loaded. Tested on an RTX 5090 (32 GB), which needs the CUDA 12.8 build of PyTorch.
  LightBlue, Blue 2.5, BlueV3 and Kokoro run on the CPU.
- [Miniconda](https://docs.anaconda.com/miniconda/) (or Anaconda) and Git.
- About 50 GB of disk for all models (most of it for Chatterbox, OmniVoice, Higgs,
  QwenTTS-he, Magpie and F5-TTS in `models\hf`), plus 25 GB for Drama 3 (with 40 GB free for its
  first start) and 7 GB for Breeze TTS 2.
- About 32 GB of system memory for Drama 3.

## Install

All commands are for a normal Command Prompt in the project folder (`C:\dev\voice` here).

### 1. The main environment (`voice`)

```bat
conda create -y -n voice python=3.12
conda activate voice
pip install --no-deps -r requirements\voice.lock.txt
```

The lock file includes `bluecodec` (BlueTTS's audio codec, installed from GitHub as it is
not on PyPI), which Blue 2.5 needs to clone voices. `voice.lock.txt` holds the exact versions of the working setup. Install it with `--no-deps`:
Chatterbox asks for an older torch, but the RTX 50xx needs `torch 2.9.1+cu128`, so the lock
file deliberately overrides it. Don't run `pip install -U` on torch, setuptools (must stay
below 81), diffusers (0.29) or numpy (1.26) in this env.

### 2. Third-party code

```bat
python tools\fetch_vendor.py
```

This downloads BlueTTS's runtime into `vendor\` at the version this app was tested with
(it isn't part of this repository).

**Models download by themselves** into `models\` the first time you use an engine (Hugging
Face models into `models\hf`), so that first use takes a while. All engines need about 40 GB of
disk. Some models ask you to accept their terms on the Hugging Face website first;
then run `hf auth login`. To start only some engines (and download only their models), set
`VOICE_ENGINES`, for example `set VOICE_ENGINES=lightblue,kokoro,qwen,magpie`
([all the names](#choosing-which-engines-start)).

- If you already have models in another Hugging Face cache on this PC,
  `python tools\copy_hf_models.py [other cache folders]` copies them in instead.
- Higgs's built-in voice presets aren't downloadable; without them Higgs speaks with your
  own recorded voices only.
- The web UI's default fonts are in `web\fonts` (`python tools\fetch_fonts.py` downloads them again).

### 3. OmniVoice (optional)

```bat
conda create -y -n omnivoice python=3.12
conda activate omnivoice
pip install --no-deps -r requirements\omnivoice.lock.txt
```

The server finds the env by name and starts `workers\omnivoice_worker.py` in it. Without
this env OmniVoice is skipped. Replica Harf SY (`workers\harf_worker.py`, a 2.4 GB download) and
VibeVoice run in the same env (`workers\vibevoice_worker.py`),
so this env also gives you VibeVoice 1.5B and 7B; their models (5.4 and 18.7 GB) download on
their first reading.

### 4. Higgs Audio v3 (optional)

```bat
conda create -y -n higgs python=3.12
conda activate higgs
pip install --no-deps -r requirements\higgs.lock.txt
```

The model code comes with the model from Hugging Face (the transformers port, at a pinned
revision) and the voice presets are in `models\higgs-voices`. The server starts
`workers\higgs_worker.py` in this env. Without the env Higgs is skipped.

### 5. QwenTTS-he (optional)

```bat
conda create -y -n qwentts python=3.12
conda activate qwentts
pip install --no-deps -r requirements\qwentts.lock.txt
```

`qwen-tts` needs `transformers 4.57.3`, hence its own env. The base model
(`Qwen/Qwen3-TTS-12Hz-1.7B-Base`) and the Hebrew adapter (`notmax123/QwenTTS-he-1.7B`)
download into `models\hf` on the first start. The worker converts the text to IPA with the
same RenikudPlus model as LightBlue (`models\renikud-plus`). Without the env QwenTTS-he is
skipped. The "SoX could not be found" message at its start is harmless (it's for a
tokenizer this model doesn't use).

### 6. Magpie-TTS Hebrew (optional)

```bat
conda create -y -n magpie python=3.12
conda activate magpie
pip install --no-deps -r requirements\magpie.lock.txt
```

The model runs on NVIDIA NeMo (`nemo_toolkit` 3.0.0 from PyPI). The Hebrew fine-tune
(`notmax123/magpie_tts_multilingual_357m-he`) and its audio codec
(`nvidia/nemo-nano-codec-22khz-1.89kbps-21.5fps`) download into `models\hf` on the first
start. Like QwenTTS-he, the text is converted to IPA with RenikudPlus. Magpie can't clone
voices (NVIDIA removed the reference-audio encoder from the release), so it has its fixed
voices only. Two NeMo extras don't install on Windows and aren't needed for Hebrew:
`nemo_text_processing` and `pyopenjtalk` (the worker stands in for the latter).

### 7. F5-TTS Hebrew (optional)

```bat
conda create -y -n f5 python=3.12
conda activate f5
pip install -r requirements\f5.lock.txt
```

The Hebrew fine-tune (`Yzamari/f5tts-hebrew-v2`) and its vocoder download into `models\hf`
on the first start. Text gets niqqud from Phonikud. F5 has no voices of its
own: it clones each voice in `voices\`. The first time it uses a voice it cuts the recording to
under 12 seconds and writes down its words with Whisper (cached next to the voice). Don't
install `torchcodec` in this env: it needs FFmpeg DLLs and breaks Whisper without them.

The fine-tune reads Hebrew only, so a sentence with no Hebrew in it goes to the F5-TTS v1 base
model, which downloads on the first English sentence (about 1.4 GB). English comes out best from
a recording whose first seconds hold finished sentences. A sentence that mixes the two languages
stays with the Hebrew model, so the English in it comes out wrong: use another engine for that.

### 8. Ming-3.0-tts (optional)

```bat
conda create -y -n ming -c conda-forge python=3.10 pynini=2.1.6
conda activate ming
pip install -r requirements\ming.lock.txt
```

The first start downloads the 0.5B model into `models\hf`. Its code is in `vendor\Ming-3.0-tts`
(step 2). The first reading with a recorded voice writes down its words with Whisper, cached next
to the voice. `transformers` has to stay at 4.46.3: on newer versions the model doesn't stop, and
every reading runs to about 28 seconds.

### 9. Fish Audio Drama 3 (optional)

```bat
conda create -y -n drama python=3.12
conda activate drama
pip install -r requirements\drama.lock.txt
```

The first start downloads about 40 GB, converts it to a 24.6 GB 4-bit file in `models\drama3`
(about 2.5 minutes) and deletes the download. This env uses the CUDA 13.2 build of PyTorch: on
older builds every reading fails with "Unsupported Flash Attention tensor strides". It runs Drama
through the code in `vendor\ComfyUI` and `vendor\ComfyUI-Drama3` (step 2), with no ComfyUI server.
Up to 21 GB of GPU memory, which fits an RTX 3090 with no other engine loaded.

### 10. Breeze TTS 2 (optional)

```bat
conda create -y -n breeze python=3.12
conda activate breeze
pip install -r requirements\breeze.lock.txt
```

The first start downloads the 7.2 GB model into `models\hf`. Its code is in `vendor\breeze-tts`
(step 2). The env gives you two engines: the normal one, and Fast, which starts about 25 to 60
seconds slower and holds about twice the GPU memory. The default voice changes with every
sentence, so use a recorded voice or a voice description for anything longer.

### 11. VoXtream3 (optional)

```bat
conda create -y -n voxtream3 python=3.12
conda activate voxtream3
pip install --no-deps -r requirements\voxtream3.lock.txt
```

The first start downloads the model (about 1 GB) and its audio codec into `models\hf`, and its speaker
encoder into `models\torch`. The first reading downloads Sidon (about 1 GB), which cleans the voice's recording. The first Arabic sentence downloads a 72 MB model that adds the vowel
marks, into the env itself. It has no voices of its own: it clones each voice in `voices\`.

### 12. Zonos-Hebrew (optional, off by default)

Zonos runs in Docker on a machine with an NVIDIA GPU (an RTX 3090 here).
`docker\zonos-hebrew\docker-compose.yml` has the stack and instructions for Portainer.

Then turn it on in the web UI: **Settings → Zonos-Hebrew**, enter its address (for
example `http://<docker-host>:7860/`) and press **Connect**. It connects right away, no
restart needed, and the address is saved in `settings.json` for the next start. **Turn off**
drops it again.

Instead of the web UI you can also use the `ZONOS_URL` environment variable, or
`start.bat --zonos-url <address>` for one run. The order is: `--zonos-url`, then the address
saved in the web UI, then `ZONOS_URL`. Without any of them, Zonos is not used.

## macOS (Apple Silicon)

The whole app runs on a Mac: the web UI, library, long documents, the OpenAI-compatible API and
the Wyoming port for Home Assistant. GPU engines run on the Mac's GPU, through PyTorch's `mps`
or, for Chatterbox, OmniVoice and Drama 3, through Apple's [MLX](https://github.com/ml-explore/mlx)
([mlx-audio](https://github.com/Blaizzy/mlx-audio)) when the `mlx` env is installed. The GPU
shares the system memory: the GPU memory meter and the unloading of idle engines go by the whole
machine's memory. Tested on an M5 Pro (64 GB):

| Engine | Speed (times real time) | Notes |
|---|---|---|
| LightBlue, Blue 2.5, Kokoro | 7 to 13x | CPU, as on Windows. |
| BlueV3 | about 21x | CPU. 538 MB download on first use. |
| Chatterbox (MLX) | about 1.8x (2.3x with the default voice) | Resemble's multilingual v3 (v2 elsewhere), with the same Dicta niqqud and run-on guard. 2 small misreads in 4 test sentences, as with PyTorch. Without the `mlx` env it runs on PyTorch at about 0.6x. |
| QwenTTS-he | about 0.45x | float32: in bfloat16 or float16 it garbles words on a Mac. The fast decode loop is NVIDIA-only. |
| F5-TTS Hebrew | about 0.85x | float16 (1.8x faster than float32, same words), and 16 steps by default instead of 32: twice as fast, and Whisper heard almost the same words (Steps in the Advanced panel). |
| Speech-to-text | about 10x | float32: in float16 Whisper writes only "!!!!" on a Mac. |
| ZONOS3-Mini | about 10x | Its C++ server built with Metal (below). 4 of 4 test sentences read right. 17x before the fix for cut-off endings, which makes about 6 in 10 readings twice; run `tools/build_zonos3_mac.sh` again after updating, or endings stay cut off. |
| OmniVoice (MLX) | about 7.9x (5.4x with a recorded voice) | Through PyTorch, 2.2x and 1.1x. In 4 test sentences it misheard a few more words than PyTorch did with a recorded voice; the Denoise and Postprocess switches aren't there. |
| Fish Audio Drama 3 (MLX) | about 1.7x | mlx-community's 4-bit build: a 24 GB download, up to 26 GB of memory, about 15 s to load. 2 of 4 test sentences word for word, 2 with one misheard word. Not available through PyTorch on a Mac. |
| Higgs | about 0.7x | bfloat16, as on NVIDIA. 4 of 4 read word for word. Compiling adds about a minute to loading for 13% more speed. |
| Magpie-TTS Hebrew | about 0.5x | On the CPU: the Mac's GPU was slower (0.39x), since each step runs many tiny operations. 12 of 12 test sentences word for word (Whisper wrote one number as digits). English words inside Hebrew work ("WhatsApp"; "iPhone" came out as "afon"). |
| VibeVoice 1.5B | about 0.3x | float32: in bfloat16 it babbles on a Mac. English test sentences. |
| VibeVoice 7B | about 0.14x | float32, which takes about 30 GB of the shared memory. 4 of 4 read right. |

Ming, Breeze, voxtream2-he and VoXtream3 haven't been tried on a Mac (Breeze needs NVIDIA).

The envs are [uv](https://docs.astral.sh/uv/) venvs in `~/.voice-envs/<env>` instead of conda
(set `VOICE_ENVS` to use another folder):

```bash
brew install uv
uv python install 3.12
uv venv --python 3.12 ~/.voice-envs/voice
uv pip install --python ~/.voice-envs/voice/bin/python --no-deps -r requirements/mac/voice.txt
~/.voice-envs/voice/bin/python tools/fetch_vendor.py
# optional, one env per engine group, e.g. f5 (F5-TTS Hebrew):
uv venv --python 3.12 ~/.voice-envs/f5
uv pip install --python ~/.voice-envs/f5/bin/python --no-deps -r requirements/mac/f5.txt
# the same for qwentts (QwenTTS-he), magpie (Magpie-TTS Hebrew), omnivoice (VibeVoice, and OmniVoice without mlx) and higgs (Higgs)
# mlx: Chatterbox, OmniVoice and Drama 3 on MLX, faster (recorded voices also use the voice env's Whisper)
uv venv --python 3.12 ~/.voice-envs/mlx
uv pip install --python ~/.voice-envs/mlx/bin/python --no-deps -r requirements/mac/mlx.txt
# ZONOS3-Mini: build its server (needs Xcode, about two minutes) and ffmpeg, which reads your recordings
brew install ffmpeg
tools/build_zonos3_mac.sh
VOICE_ENGINES=lightblue,blue25,bluev3,kokoro,chatterbox,f5,qwen,omnivoice,magpie,higgs,vibevoice,zonos3,drama ./start.sh
```

`start.sh` takes the same options as `start.bat` (`--port`, `--no-auth`...). The files in
`requirements/mac/` have the same versions as those in `requirements/linux/`, with the macOS
builds of torch and onnxruntime and no NVIDIA packages (`mlx.txt` is Mac-only). Stop the server with Ctrl+C or `kill`:
either stops the workers with it.

## Docker

The image holds the code and every engine's Python environment (about 9.4 GB to pull), and no
models: the app downloads them into a volume the first time each engine is used.

```bash
docker run -d --gpus all -p 8010:8010 -p 10200:10200   -v /srv/voice/models:/app/models   -v /srv/voice/data:/data   ghcr.io/tm1981/hebrew-voice-studio:latest
```

To build the image yourself: `docker build -t hebrew-voice:dev .` in this folder.

- `/app/models` holds the models (about 75 GB with every engine, and 40 GB more during Drama 3's
  first start). Keep it on a local Linux disk: Drama 3 crashes reading its weights from a Windows
  folder mounted into WSL.
- Map `/app/models` to a host folder to
  keep downloads across rebuilds, or to reuse a models folder you already have.
- `/data` holds your data: recorded voices, the library, presets, settings, pronunciations and
  `api_key.txt`. It also keeps `cache/`, compiled GPU code (up to about 1 GB) that makes the
  first reading after an update faster; it's safe to delete and isn't in backups.
- `VOICE_ENGINES=lightblue,kokoro,qwen,magpie` starts only those engines (and downloads only
  their models; [all the names](#choosing-which-engines-start)). GPU engines start unloaded and load when you choose one of their voices, so
  only what you use takes GPU memory; unused ones unload by themselves after 30 minutes. When
  an engine is about to load and doesn't fit in the free GPU memory, idle engines are unloaded
  first, longest idle first (never ones marked "keep loaded").
- `ZONOS_URL=http://<host>:7860/` connects Zonos-Hebrew (or set it in the web UI).
- Port 10200 is the Wyoming port for [Home Assistant](#home-assistant).
- In Docker, clients that reach the app through Docker's own gateway address (for example
  from the Docker host itself) always need the API key, since that address can stand for
  anyone. The key is in the log at startup and under **Settings → API key**, where it can
  be changed.
- For Portainer or `docker compose`, use [`docker/voice/docker-compose.yml`](docker/voice/docker-compose.yml).
- The host needs the NVIDIA driver and the NVIDIA Container Toolkit. The image is built for
  CUDA 12.8 and runs on RTX 30xx, 40xx and 50xx cards.
- Higgs's built-in voice presets aren't downloadable; copy `*.wav` + `*.lab` presets into
  `models/higgs-voices` if you have them, or use your own recorded voices.

### Docker in WSL on Windows

WSL 2 puts its containers behind a private network address, so `http://localhost:<port>`
works on the Windows PC itself but other devices on the home network can't reach the app.
Two ways to open it to them:

- **Mirrored networking (Windows 11 22H2 and later):** put this in
  `C:\Users\<you>\.wslconfig`, run `wsl --shutdown`, and start the container again:

  ```ini
  [wsl2]
  networkingMode=mirrored
  ```

  WSL then shares the PC's addresses, and the app is at `http://<this PC's IP>:8010` (the
  port on the left of `-p`). Windows Firewall must allow that port: in an administrator
  PowerShell, `New-NetFirewallRule -DisplayName "Hebrew Voice Studio" -Direction Inbound
  -Protocol TCP -LocalPort 8010,10200 -Action Allow`.
- **A port proxy (older Windows):** in an administrator PowerShell, with the address that
  `wsl hostname -I` prints first (it changes when WSL restarts):
  `netsh interface portproxy add v4tov4 listenport=8010 listenaddress=0.0.0.0 connectport=8010 connectaddress=<WSL address>`,
  plus the same firewall rule.

Requests forwarded this way can arrive from WSL's or Docker's gateway address rather than
the device's own, and then need the API key (see above).

## Run

Double-click **`start.bat`**, or from a Command Prompt:

```bat
start.bat
```

Only the CPU engines load at startup, so it starts quickly; each GPU engine loads when you
choose one of its voices. When the console shows
`Uvicorn running on http://0.0.0.0:8010`, open:

- **On this PC:** http://localhost:8010
- **From your phone or another computer on the home network:** `http://<this PC's IP>:8010`

Close the window (or press Ctrl+C) to stop the server; the worker processes stop with it.

Options (they pass through `start.bat`):

| Option | What it does |
|---|---|
| `--port 8011` | Use another port (default 8010; port 8000 is taken by Windows on this PC). Worker ports follow it (+21, +22). |
| `--zonos-url URL` | Use Zonos-Hebrew at that address for this run (normally set in the web UI instead). |
| `--no-auth` | Accept requests from anywhere without the API key. |
| `--lan-needs-key` | Also require the key from the home network. |
| `--api-key KEY` | Use this key instead of the one in `api_key.txt`. |

Environment: `TTS_DEVICE=cuda:1` puts Chatterbox on another GPU.

**Start with Windows:** run `install_autostart.bat` once (it adds a shortcut to your Startup
folder; the server starts minimized when you sign in). `remove_autostart.bat` undoes it.

### Access and the API key

- This PC and the home network (192.168.x.x, 10.x.x.x, 172.16-31.x.x) need nothing.
- Anything else needs the key from `api_key.txt` (created on the first start and printed in
  the console), sent as `Authorization: Bearer <key>`, `X-API-Key: <key>` or `?api_key=<key>`.
  The web UI asks for it once and remembers it.
- The microphone recorder in the web UI only works on `http://localhost:8010` (browsers
  block the microphone on plain-HTTP network addresses). From other devices, upload a file.

## Using the web UI

- **Read:** type or paste Hebrew, pick a voice, press **Read aloud** (Ctrl+Enter). Sentences
  play as soon as each one is ready. **With niqqud** shows how the engine will read the text.
  **Compare engines** opens a list of the engines: tick two or more and each reads the text in
  turn, into the library. A GPU engine that loads just for the comparison is unloaded after its
  reading, so only one is in GPU memory at a time.
- **Text tricks:** `[הפסקה 2]` or `[pause 2]` adds a 2-second pause. A new line (a heading, a
  list item) pauses a little longer than the end of a sentence, and a blank line (a new
  paragraph) longer still: 0.5 and 0.75 seconds with the default pause. Turn on **Dialogue** and
  write lines like `נועה: שלום` to give each speaker its own voice. Numbers, dates, times,
  prices ("49.90 ₪"), phone numbers (digit by digit), fractions ("3/4"), year ranges
  ("1990-2000") and common abbreviations are read as words, in English when the words around
  a number are English ("I am 10 years old", "on 12/03/2025"). Niqqud you type is respected
  word by word. Niqqud doesn't say which syllable is stressed: in BlueV3, LightBlue, Blue 2.5 and
  Kokoro, put the cursor after the first letter of the stressed syllable and press **Stress mark**
  (it adds U+05AB: הַסַפָּ֫ר is read hasapár).
- **Sentences** (button on the player): replay, re-read or edit one sentence; the full file is
  rebuilt.
- **Library:** every reading, kept across restarts, with search and download (WAV, MP3, FLAC, Opus).
  It shows how many readings there are and their size on disk. **Keep readings** (forever by
  default) can delete readings older than 7, 30, 90 or 365 days by themselves; the pin on a
  reading keeps it whatever its age.
- **Long documents:** a TXT, DOCX or PDF is read chapter by chapter in the background, with a
  ZIP of all chapters at the end. Text over 5,000 characters typed or pasted in the Read page is
  offered here too. A job is shown again after a reload or from another device. A chapter that
  fails is tried once more; a job that failed, was stopped, or was cut off by a restart can be
  **continued** from the first chapter not read yet.
- **Voices:** all voices by engine. **Add a voice** takes up to 5 recordings of one speaker
  (upload or record); each can be played, trimmed by dragging, cut to the speech, and leveled
  before saving. **Check quality** flags noise, clipping and length and shows what Whisper
  hears in each recording. The new voice appears in every engine that can clone, from
  recordings leveled to the same volume. On your own voices, **Edit** loads the saved
  recordings back into the form to add, trim or remove some and save again, and the download
  button saves them as a ZIP.
- **Pronunciation:** words an engine says wrong, with how to read them; applies to every engine.
- **Transcribe:** upload an audio or video file, or record from the microphone, and get the
  text back, with Copy and Download .txt. It runs on the built-in speech-to-text or on a
  Whisper server elsewhere on the network (see [Speech-to-text](#speech-to-text)); any
  language, automatic by default. The browser decodes the audio, so m4a, webm and mp4 work too.
- **Settings:** which engines run, and GPU memory. GPU engines (Chatterbox, OmniVoice, Higgs,
  QwenTTS-he, Magpie, F5-TTS, VibeVoice) start unloaded, and choosing a voice loads its engine.
  **Unload** frees one engine's memory, **Free GPU memory** frees all of them, and engines
  unused for a while (30 minutes by default; can be changed or turned off) unload by
  themselves. An unloaded engine stays in the voice list; API requests load it too. Loading
  takes 10 to 60 seconds (VibeVoice 7B about 3 minutes). An engine that is reading isn't unloaded.
- **Advanced** (under the Read settings): the pause between sentences, and the selected engine's own
  settings, such as quality steps, text adherence, variation, a seed (the same number gives the same
  reading again), Kokoro's blend with Shaul, OmniVoice's voice design (age, pitch, whisper, accent)
  and Zonos's emotion and pitch variation. Each engine keeps its own values. Settings are saved with
  each reading, so re-reading a sentence uses the same ones.
- **Hebrew pronunciation** (in Advanced, for LightBlue, Blue 2.5, BlueV3, Kokoro,
  QwenTTS-he, Magpie and VoXtream3) picks the model that decides how each word is said. **KolAI** is better with
  names, stress and gender, and reads more formally ("umachar" where people say "vemachar");
  **RenikudPlus** reads more like everyday speech. BlueV3 starts on KolAI and the other engines on
  RenikudPlus. Requests from other programs (the API, the OpenAI-style API, Home Assistant) get KolAI
  in every one of these engines unless they ask otherwise:
  `"options": {"lightblue": {"phonemes": "renikud"}}`. KolAI downloads 620 MB into `models\kolai-nikud`
  the first time it's used.
- **Closer match** (in Advanced, for BlueV3 with your own voices; needs an NVIDIA GPU) tunes the voice
  to its recording. It is on by default, in the API too; turning it off brings back the usual clone.
  It works from up to a minute of the recording, in Hebrew or English. The first reading of each voice
  waits about 15 to 30 seconds on an RTX 5090 while the match is made, using up to 4.3 GB of GPU
  memory; after that BlueV3 reads on the CPU as fast as before. It helps most when reading Hebrew:
  with four recordings in English, German and Arabic, Hebrew came out closer to the speaker and
  English no closer. If the match can't be made (no speech in the recording, a full GPU, no internet),
  the voice is read as the usual clone and the server's log says why; after a failure it is tried
  again 5 minutes later. The very first time it also downloads 288 MB into `models\bluev3-torch`, and
  the recording cleaner (1 GB) and Whisper (1.6 GB) if they aren't there yet. In a blind test one
  voice of three came out closer every time and the other two showed no clear difference. With it on,
  Text adherence works at three quarters of its setting (4 acts as 3), which suits these voices. To
  turn it off in the API: `"options": {"bluev3": {"match": false}}`.
- **Presets** keep a set of settings under a name; **Aa** changes the fonts and text size;
  **EN | עב** switches the interface language.

### Podcast

The **Podcast** page makes one recording with one to five speakers. Give each speaker a name, an
engine and a voice, then write the lines: each has its speaker, can be heard by itself, and moves by
dragging or with the arrows. **Create podcast** reads them all into the library, where a single
sentence can be made again. **Save** keeps the podcast itself, to come back to. Up to 20,000
characters. With several GPU engines it is slower, as they may have to take turns in memory.

In the API, send `lines` in place of `text` and `voice` (to `/tts` or `/tts/stream`):

```json
{"title": "Episode 1", "lines": [{"speaker": "Tamer", "voice": "bluev3/daniel", "text": "שלום!"},
                                 {"speaker": "Noa", "voice": "lightblue/noa", "text": "היי, מה נשמע?"}]}
```

## API examples

```bash
# Hebrew text to MP3 (put Hebrew in a file: Windows curl mangles Hebrew arguments)
curl -X POST http://localhost:8010/tts -H "Content-Type: application/json" --data-binary @request.json -o out.mp3
#   request.json: {"text": "שלום עולם", "voice": "lightblue/noa", "speed": 1.0, "format": "mp3"}

# OpenAI-compatible
curl http://localhost:8010/v1/audio/speech -H "Content-Type: application/json" --data-binary @openai.json -o out.mp3
#   openai.json: {"model": "tts-1", "input": "שלום עולם", "voice": "nova", "response_format": "mp3"}

# All voices
curl http://localhost:8010/voices

# Each engine's settings (key, type, default, range)
curl http://localhost:8010/options
#   "api_default", where a setting has one, is what a request without it gets; "default" is where the page starts
curl http://localhost:8010/engines/info
#   used in a request as {"options": {"magpie": {"temperature": 0.5, "seed": 7}}, "sentence_pause": 0.4, ...}
```

Voices are named `<engine>/<voice>`, for example `lightblue/noa`, `kokoro/emma_shaul` or
`omnivoice/<your voice>`. OpenAI voice names (alloy, nova, shimmer, onyx...) map to voices
here; which voice each one plays can be changed under **Settings → Home Assistant and
other apps**. With `"response_format": "pcm"` or `"wav"` the OpenAI endpoint streams the audio
sentence by sentence; the other formats come as one finished file. The full list of
endpoints is at the top of `server.py`, and interactive docs are at http://localhost:8010/docs.

## Home Assistant

The server also speaks the **Wyoming protocol** (port 10200), which Home Assistant uses for
local voices and speech-to-text:

1. In Home Assistant: **Settings → Devices & services → Add integration → Wyoming Protocol**.
2. Host: the address of the machine running this app; port: `10200`.
3. Every voice appears in Home Assistant (in the TTS options of automations and of voice
   assistants). Without a choice there, the **default voice** set under **Settings** is
   used.

Audio goes back sentence by sentence, and a voice assistant's reply is read while it's still
being written. For quick announcements:

- Tick **Keep loaded** for the GPU engine you use (Settings): it loads when the server
  starts and isn't unloaded for being idle, so announcements don't wait 10-60 seconds for a
  model. The CPU engines (LightBlue, Blue 2.5, BlueV3, Kokoro) are always ready.
- Wyoming has no API key, so it lets in only the clients the HTTP API lets in without one:
  this machine and the home network (neither with `--lan-needs-key`, and never Docker's
  gateway address). To allow exactly some addresses instead, set e.g.
  `WYOMING_ALLOW=192.168.1.20` (Home Assistant's address; networks like `10.0.0.0/24` work
  too). Don't forward port 10200 from the internet. `--wyoming-port 0` turns it off.

The OpenAI-compatible endpoint works too (e.g. the OpenAI TTS custom integration): URL
`http://<host>:8010/v1/audio/speech`, your API key, any voice name from this app.

### Speech-to-text

The same Wyoming entry also offers **Hebrew speech-to-text**, so the voice assistant can
understand spoken Hebrew without the cloud. In **Settings → Voice assistants**, pick a
Hebrew assistant and choose this app as both speech-to-text and text-to-speech.

- The model is [ivrit-ai/whisper-large-v3-turbo](https://huggingface.co/ivrit-ai/whisper-large-v3-turbo),
  Whisper fine-tuned on Hebrew (Apache-2.0). It downloads (about 1.6 GB) on first use and takes
  about 2 GB of GPU memory.
- It shows up in **Settings** with the engines: tick **Keep loaded** so the first command
  doesn't wait a few seconds for it to load. Once loaded, a short command takes about 0.1 s on
  an RTX 5090.
- **Settings → Speech-to-text → Built-in model** switches to OpenAI's
  [whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) (MIT, same
  size) for other languages, for Home Assistant too. `--stt-model` picks any Whisper model from
  Hugging Face instead (then it can't be switched in Settings); `STT_MODEL` sets the model used
  until one is picked in Settings; `off` in either turns speech-to-text off.
- **Settings → Speech-to-text → Homelab Whisper server:** the address of a Wyoming
  speech-to-text server, such as the `lscr.io/linuxserver/faster-whisper` container Home
  Assistant uses (port 10300), for the Transcribe page. **Test connection** shows the model it
  runs, which is set in its own compose file (`WHISPER_MODEL`). An ivrit-ai model there hears
  every recording as Hebrew; it writes English correctly with Hebrew or automatic as the
  language, but forced to English it writes English speech in Hebrew.
- **Words for speech-to-text** (Settings → Home Assistant): names of rooms, devices and
  people, spelled the way Home Assistant knows them (`סלון, נאנוליף, יואב`). Whisper then
  writes them that way (נאנוליף, not ננוליף), so the command matches.
- Recordings without speech (a false wake word, room noise) come back empty instead of as
  Whisper's made-up "תודה רבה": each part is checked with [Silero VAD](https://github.com/snakers4/silero-vad)
  first.
- OpenAI-compatible too: `POST /v1/audio/transcriptions` with a `file` (wav, mp3, flac, ogg; up to 15 minutes),
  optional `language` (default `he`), `prompt` (hint words; the saved ones if empty) and
  `response_format` (`json` or `text`).

## The API key

**Settings → API key** shows the key, copies it, sets your own or generates a new one
(saved to `api_key.txt` in the data folder, and used at once). A key passed with `--api-key` or
`TTS_API_KEY` is shown but can only be changed there.

The home network needs no key only when the server is opened by an IP address, `localhost`, a
one-word machine name or a `.local`/`.lan`/`.home`/`.internal` name, and, for requests from a
web page, only from the app's own page. This stops other websites you visit from using the
server through your browser. To skip the key under another name, set
`TTS_ALLOWED_HOSTS=voice.example.com` (comma-separated).

## Backup and restore

**Settings → Backup** downloads one zip with your recorded voices, presets, settings,
pronunciations and the API key, and optionally the whole library of readings. **Restore** adds a
backup to what's there: voices and readings with the same name are replaced, presets,
pronunciations and settings are merged, and everything applies without a restart. This is the
easy way to move to another machine or rebuild the Docker container, where the data otherwise
sits inside a volume. The backup holds the API key, so keep it private. From scripts:
`GET /backup?library=true` and `POST /restore` (a file upload named `file`).

## Project layout

| Path | What's there |
|---|---|
| `server.py` | The API and web server; start here. |
| `engines.py` | One class per engine behind a common interface, and the worker launcher. |
| `workers/` | The GPU engines' servers, each run in its own conda env. |
| `engine_info.json` | What each engine can do, from tests and listening: the page's engine info box. |
| `auto_voice.py` | Auto voices: which engine reads each sentence, by its language. |
| `text_prep.py`, `niqqud.py`, `script.py` | Hebrew normalization, niqqud handling, pauses and dialogue. |
| `podcast.py` | Podcasts: a request's lines, and the saved podcasts (`podcasts.json`). |
| `tests/` | Checks for how text becomes words, engine loading and failures, the library and document jobs, defaults, and speed; run `python -m unittest discover tests`. |
| `library.py`, `documents.py` | Saved readings and long-document jobs. |
| `speed.py`, `gpu_room.py` | Changing a reading's pace without changing its sound; making room on the GPU before an engine loads. |
| `backup.py`, `wyoming_service.py` | Backup/restore of your data; the Wyoming server for Home Assistant. |
| `chatterbox_fixes.py` | Fixes that make Chatterbox stable on Hebrew. |
| `chatterbox_fast.py` | Fast decode loop for Chatterbox: the same tokens as the stock loop, about 6x faster. |
| `web/index.html` | The whole web UI (one file). |
| `voices/` | Your cloned voices (one file or folder per voice); `voices/.cache` is rebuilt as needed. These and the next two rows are in `DATA_DIR` (this folder unless set; `/data` in Docker). |
| `outputs/library/` | Saved readings. |
| `pronunciations.json`, `presets.json`, `podcasts.json`, `settings.json` | Your dictionary, presets, podcasts and web UI settings. |
| `bluev3_match.py`, `bluev3_net.py` | BlueV3's Closer match: tuning a cloned voice to its recording, and the PyTorch model it is tuned with. |
| `paths.py`, `model_files.py` | Where data and models live; models downloaded on first use. |
| `models/`, `vendor/` | Downloaded models and third-party code; `models/hf` is the Hugging Face cache. |
| `requirements/` | Exact package versions for each env (`*.lock.txt` for Windows, `linux/` for Docker). |
| `tools/` | Helpers: fetch the third-party code, copy existing Hugging Face models in, download the UI fonts. `tools/container-test/` checks a Docker image before it is published. |
| `Dockerfile`, `docker/voice/` | The Docker image and its Compose file. |
| `docker/zonos-hebrew/` | Docker Compose file for Zonos-Hebrew. |

## Troubleshooting

- **`UnicodeDecodeError` / cp1255 errors:** the server re-runs itself in Python's UTF-8 mode;
  if you start it some other way, add `-X utf8` (`python -X utf8 server.py`).
- **Port already in use:** use `--port`. On this PC, 8000 belongs to a Windows service.
- **An engine is missing from the voice list:** look for `[WARN]` lines in the console; the
  **Settings** screen shows which engines are running.
- **Out of GPU memory:** another program, or a second copy of this server, is using the GPU.
  Use **Free GPU memory** on the Settings screen, or a shorter auto-unload time.
- **`pkg_resources` not found:** `pip install "setuptools<81"` in the `voice` env.
- **CUDA errors on an RTX 50xx:** torch must be the `cu128` build (see Install, step 1).
- **The web UI keeps asking for an API key:** you're coming from outside the home network;
  paste the key from `api_key.txt`.

## Models and licenses

The code in this folder is yours. Each model has its own license, and several are
**non-commercial**: check them before any commercial use. Cloning a voice needs the
consent of the person whose voice it is.

### Speech engines

| Engine | Model | License | Links |
|---|---|---|---|
| LightBlue | BlueTTS v2 ONNX (`notmax123/blue-onnx-v2`), by Max Melichov | MIT | [model](https://huggingface.co/notmax123/blue-onnx-v2) · [code](https://github.com/maxmelichov/BlueTTS) |
| Blue 2.5 | BlueTTS v2.5 ONNX (`notmax123/BlueTTS2.5-onnx`), same author | MIT. Its "Female (Hebrew)" voice is an in-house recording, and the author asks to check its rights before shipping it. | [model](https://huggingface.co/notmax123/BlueTTS2.5-onnx) · [code](https://github.com/maxmelichov/BlueTTS) |
| Kokoro | Kokoro-82M fine-tuned on SASPEECH (`thewh1teagle/kokoro-hebrew-nc`, from `avris/kokoro-hebrew-saspeech`) | **Non-commercial** (SASPEECH dataset terms) | [model](https://huggingface.co/thewh1teagle/kokoro-hebrew-nc) · [original](https://huggingface.co/avris/kokoro-hebrew-saspeech) · [dataset](https://www.openslr.org/134/) |
| Kokoro extra voices | Kokoro-82M English voice styles (`voices-v1.0.bin`) | Apache-2.0 | [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) · [kokoro-onnx](https://github.com/thewh1teagle/kokoro-onnx) |
| Chatterbox | Chatterbox Multilingual (`ResembleAI/chatterbox`), by Resemble AI | MIT | [model](https://huggingface.co/ResembleAI/chatterbox) · [code](https://github.com/resemble-ai/chatterbox) |
| OmniVoice | OmniVoice (`k2-fsa/OmniVoice`), by k2-fsa | Code Apache-2.0, model CC-BY-NC (non-commercial, from its training data); its audio tokenizer has its own license, see the model page | [model](https://huggingface.co/k2-fsa/OmniVoice) · [code](https://github.com/k2-fsa/OmniVoice) |
| QwenTTS-he | Hebrew LoRA adapter `notmax123/QwenTTS-he-1.7B` (by Max Melichov) on Alibaba's `Qwen/Qwen3-TTS-12Hz-1.7B-Base` | Apache-2.0 (adapter and base model) | [adapter](https://huggingface.co/notmax123/QwenTTS-he-1.7B) · [base model](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) · [code](https://github.com/QwenLM/Qwen3-TTS) |
| Magpie-TTS Hebrew | Hebrew fine-tune `notmax123/magpie_tts_multilingual_357m-he` (by Max Melichov) of NVIDIA's `nvidia/magpie_tts_multilingual_357m`, with the codec `nvidia/nemo-nano-codec-22khz-1.89kbps-21.5fps` | NVIDIA Open Model License (commercial use allowed under its terms) | [model](https://huggingface.co/notmax123/magpie_tts_multilingual_357m-he) · [base model](https://huggingface.co/nvidia/magpie_tts_multilingual_357m) · [code](https://github.com/maxmelichov/magpie_tts_multilingual_357m-he) |
| Higgs | Higgs TTS 3 (4B) by Boson AI (`bosonai/higgs-tts-3-4b`), run through the plain-transformers port `multimodalart/higgs-audio-v3-tts-4b-transformers` (the same weights file, plus modeling code), with the codec `bosonai/higgs-audio-v2-tokenizer` | **Research and non-commercial** (Boson Higgs TTS 3 license; its Creator Use Grant allows monetized creator content if it credits Boson AI's Higgs Audio) | [model](https://huggingface.co/bosonai/higgs-tts-3-4b) · [port](https://huggingface.co/multimodalart/higgs-audio-v3-tts-4b-transformers) · [codec](https://huggingface.co/bosonai/higgs-audio-v2-tokenizer) |
| VibeVoice | `vibevoice/VibeVoice-1.5B-hf` and `vibevoice/VibeVoice-7B-hf` (Microsoft's VibeVoice in Transformers format); sample voices from `bezzam/vibevoice_samples` | MIT | [1.5B](https://huggingface.co/vibevoice/VibeVoice-1.5B-hf) · [7B](https://huggingface.co/vibevoice/VibeVoice-7B-hf) · [code](https://github.com/microsoft/VibeVoice) |
| F5-TTS Hebrew | Hebrew fine-tune `Yzamari/f5tts-hebrew-v2` of F5-TTS v1 Base, with the Vocos vocoder `charactr/vocos-mel-24khz` | Apache 2.0 (the F5-TTS v1 Base weights it starts from are CC BY-NC 4.0, so commercial use is unclear) | [model](https://huggingface.co/Yzamari/f5tts-hebrew-v2) · [code](https://github.com/SWivid/F5-TTS) |
| Ming-3.0-tts | `inclusionAI/Ming-3.0-tts-0.5B` | MIT | [model](https://huggingface.co/inclusionAI/Ming-3.0-tts-0.5B) · [code](https://github.com/inclusionAI/Ming-3.0-tts) |
| Fish Audio Drama 3 | `fishaudio/drama-3` (on a Mac, `mlx-community/fish-audio-drama-3-4bit`), run through [ComfyUI](https://github.com/comfyanonymous/ComfyUI) (GPL-3.0) and [ComfyUI-Drama3](https://github.com/PedroMarinhoDev/ComfyUI-Drama3) | **Fish Audio Community License:** personal and non-commercial use; no cloning of a real person's voice without their consent | [model](https://huggingface.co/fishaudio/drama-3) |
| Breeze TTS 2 | `BreezeBlue/Breeze-TTS-2` | **Research and non-commercial** (weights); Apache 2.0 (code); consent needed to clone a voice | [model](https://huggingface.co/BreezeBlue/Breeze-TTS-2) · [code](https://github.com/breezeblue-ai/breeze-tts) |
| ZONOS3-Mini | `Zyphra/ZONOS3-Mini` (the quantized GGUF files), run by its own C++/ggml server | Apache 2.0 | [model](https://huggingface.co/Zyphra/ZONOS3-Mini) · [code](https://github.com/Zyphra/ZONOS3-Mini) |
| voxtream2-he | Hebrew fine-tune `flowty1/voxtream2-he` of `herimor/voxtream2`, with the Mimi codec, the ReDimNet speaker encoder and the Sidon speech enhancer | **GPL-3.0** (the parts keep their own licenses) | [model](https://huggingface.co/flowty1/voxtream2-he) · [code](https://github.com/flowtyone/voxtream2-he) |
| VoXtream3 | `herimor/voxtream3`, by KTH, with the Mimi codec, the ReDimNet2 speaker encoder, RenikudPlus (Hebrew phonemes), CATT (Arabic vowel marks) and Sidon (cleans the voice's recording) | **CC BY-NC 4.0** (non-commercial; the parts keep their own licenses) | [model](https://huggingface.co/herimor/voxtream3) · [code](https://github.com/herimor/voxtream) |
| Pokka | Pokka 1.1 (`bgub/pokka`, the large 8-bit variant), run with the `pokka-tts` package | Apache 2.0; its Arabic voice (FLEURS-R) is CC BY 4.0 | [model](https://huggingface.co/bgub/pokka) |
| Replica Harf SY | `tokenaii/Replica-Harf-SY` (its license calls it Replica Tashkeel SY), by TokenAI, OmniVoice trained further on Levantine Arabic | **Non-commercial** (see the model page) | [model](https://huggingface.co/tokenaii/Replica-Harf-SY) |
| Qwen3-TTS Arabic | `vadimbelsky/qwen3-tts-arabic-emotion-public`, trained from `Qwen/Qwen3-TTS-12Hz-1.7B-Base` | **Research use only, non-commercial**; its output can't be used to train other models | [model](https://huggingface.co/vadimbelsky/qwen3-tts-arabic-emotion-public) |
| Zonos (optional) | Zonos-Hebrew (`notmax123/Zonos-Hebrew`), built on Zyphra's Zonos | **CC BY-NC 4.0** (non-commercial) | [model](https://huggingface.co/notmax123/Zonos-Hebrew) · [code](https://github.com/maxmelichov/Zonos-Hebrew) |
| Speech-to-text | Hebrew fine-tune `ivrit-ai/whisper-large-v3-turbo` of OpenAI's Whisper large-v3-turbo | Apache 2.0 | [model](https://huggingface.co/ivrit-ai/whisper-large-v3-turbo) |
| Speech detection | Silero VAD | MIT | [code](https://github.com/snakers4/silero-vad) |

### Hebrew text and helper models

| Used for | Model | License | Links |
|---|---|---|---|
| Niqqud for Chatterbox | DictaBERT char menaked, ONNX export (`dicta-1.0.int8.onnx`) | CC BY 4.0 (Dicta's model) | [ONNX](https://github.com/thewh1teagle/dicta-onnx) · [original](https://huggingface.co/dicta-il/dictabert-large-char-menaked) |
| Niqqud for F5 | Phonikud (`phonikud-1.0.int8.onnx`) | No license stated; see the project | [model](https://huggingface.co/thewh1teagle/phonikud-onnx) · [code](https://github.com/thewh1teagle/phonikud) |
| BlueV3 | BlueV3 ONNX (`notmax123/BlueV3-onnx`, v3.0.1), same author, run with the `blue-onnx` package; English, German, Spanish, Italian and Russian phonemes by polyg2p (Apache-2.0) | MIT, except the audio decoder (OpenRAIL-M, use restrictions in its `LICENSE.OpenRAIL-M`) and the German and Italian pronunciation lexicons (CC BY-SA, from Wiktionary); see the bundle's `LICENSES.md` | [model](https://huggingface.co/notmax123/BlueV3-onnx) · [code](https://github.com/maxmelichov/BlueTTS) |
| BlueV3's Closer match | BlueV3 in PyTorch (`notmax123/BlueV3`), same author; `bluev3_net.py` is written after its training code | MIT | [model](https://huggingface.co/notmax123/BlueV3) · [code](https://github.com/maxmelichov/BlueTTS) |
| Turning a recording into a Blue 2.5 voice | BlueCodec (`notmax123/blue-codec`, `model.safetensors`), same author | MIT | [model](https://huggingface.co/notmax123/blue-codec) · [code](https://github.com/maxmelichov/blue-codec) |
| Hebrew phonemes for LightBlue, Blue 2.5, BlueV3 and Kokoro | RenikudPlus (`notmax123/RenikudPlus`) | Apache-2.0 | [model](https://huggingface.co/notmax123/RenikudPlus) |
| The same, when KolAI is chosen under Hebrew pronunciation | KolAI-Nikud (`kolai-he/KolAI-Nikud`), a fine-tune of RenikudPlus | Apache-2.0 | [model](https://huggingface.co/kolai-he/KolAI-Nikud) |
| Transcribing cloned-voice recordings for OmniVoice | Whisper large-v3 turbo (`openai/whisper-large-v3-turbo`) | MIT | [model](https://huggingface.co/openai/whisper-large-v3-turbo) |
| Chatterbox's sample voice (`female1.wav`) | phonikud-chatterbox | No license stated; see the project | [code](https://github.com/thewh1teagle/phonikud-chatterbox) |

The Blue 2.5 voices Christabel, Liberty, Decker and Jason, and all 15 BlueV3 voices, come from
LibriTTS-R readers (CC BY 4.0, Google LLC). The interface fonts (Heebo, Noto Serif Hebrew and the others in
the font menu) are under the SIL Open Font License.
