#!/bin/bash
# Starts the Hebrew TTS server on macOS: web UI at http://localhost:8010 (and http://<this-Mac-IP>:8010
# on the home network without a key; the key from api_key.txt is needed only from outside).
# Extra arguments pass through, e.g.  ./start.sh --port 8011  or  ./start.sh --no-auth
# The Python envs are uv venvs in ~/.voice-envs/<env> (set VOICE_ENVS to use another folder);
# see "macOS" in the README for setting them up.
cd "$(dirname "$0")" || exit 1
export VOICE_ENVS="${VOICE_ENVS:-$HOME/.voice-envs}"
# Ops the Metal (mps) backend lacks run on the CPU instead of failing
export PYTORCH_ENABLE_MPS_FALLBACK=1
# ZONOS3-Mini's server, built by tools/build_zonos3_mac.sh
export ZONOS3_SERVER="${ZONOS3_SERVER:-$VOICE_ENVS/zonos3/zonos3-server}"
exec "$VOICE_ENVS/voice/bin/python" -X utf8 server.py --host 0.0.0.0 "$@"
