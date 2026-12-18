#!/usr/bin/env bash
# Prompt -> image generation (ChatGPT/Gemini-level quality).
#
# HONEST NOTE: this does NOT use our tiny from-scratch Rust model (that one
# is 16x16 and unconditional — see README). It calls the FLUX model, a large
# pretrained text-to-image model (billions of parameters), through the free
# Pollinations API. That pretrained model is what provides photorealistic,
# prompt-following quality. No training happens here — just one image
# download, so it is light on your phone.
#
# Usage:
#   bash scripts/generate_from_prompt.sh "a red sports car at sunset" [output.jpg]
# Env vars:
#   PROMPT_SEED   (default 42)
#   PROMPT_MODEL  flux | turbo   (default flux; turbo is faster)
set -euo pipefail

PROMPT="${1:?usage: generate_from_prompt.sh \"<prompt>\" [output.jpg]}"
OUT="${2:-artifacts/prompt-generated.jpg}"
SEED="${PROMPT_SEED:-42}"
MODEL="${PROMPT_MODEL:-flux}"

mkdir -p "$(dirname "$OUT")"

# URL-encode the prompt for the API path (python3 is on Ubuntu runners + most systems).
ENC="$(python3 -c 'import sys,urllib.parse; print(urllib.parse.quote(sys.argv[1], safe=""))' "$PROMPT")"
URL="https://image.pollinations.ai/prompt/${ENC}?model=${MODEL}&seed=${SEED}&nologo=true&width=1024&height=1024"

echo "Prompt: $PROMPT"
echo "Model:  $MODEL (pretrained FLUX via Pollinations API), seed=$SEED"
echo "Calling: $URL"

attempt=1
until curl -sL --fail --max-time 300 -o "$OUT" "$URL"; do
  if [ "$attempt" -ge 3 ]; then
    echo "error: image API failed after 3 attempts" >&2
    exit 1
  fi
  echo "API attempt $attempt failed, retrying in 10s..."
  attempt=$((attempt + 1))
  sleep 10
done

# Verify it is really a JPEG (FF D8) or PNG (89 50) and not an error page.
MAGIC="$(head -c 2 "$OUT" | od -An -tx1 | tr -d ' \n')"
if [ "$MAGIC" != "ffd8" ] && [ "$MAGIC" != "8950" ]; then
  echo "error: response was not an image (magic=$MAGIC), first bytes:" >&2
  head -c 300 "$OUT" >&2 || true
  exit 1
fi

echo "Done: $OUT ($(du -h "$OUT" | cut -f1), $MODEL, seed $SEED)"
