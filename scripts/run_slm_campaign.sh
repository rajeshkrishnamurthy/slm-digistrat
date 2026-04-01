#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 1 ]; then
  echo "Usage: $0 <input-json-file>"
  exit 1
fi

INPUT_FILE="$1"
PROMPT_FILE="$(cd "$(dirname "$0")/.." && pwd)/prompts/slm_campaign_strategy_v1.txt"

if [ ! -f "$INPUT_FILE" ]; then
  echo "Input file not found: $INPUT_FILE"
  exit 1
fi

if [ ! -f "$PROMPT_FILE" ]; then
  echo "Prompt file not found: $PROMPT_FILE"
  exit 1
fi

MODEL="${MODEL:-qwen2.5:3b}"
RETRIES="${RETRIES:-1}"

FULL_PROMPT="$(cat "$PROMPT_FILE")

Now generate output for this input JSON:
$(cat "$INPUT_FILE")"

generate_once() {
  local prompt_text="$1"
  curl -s http://127.0.0.1:11434/api/generate -d @- <<JSON | jq -r '.response'
{
  "model": "$MODEL",
  "stream": false,
  "prompt": $(jq -Rs . <<<"$prompt_text")
}
JSON
}

is_valid_json_no_dupe_keys() {
  local json_text="$1"
  python3 - "$json_text" <<'PY'
import json
import sys

raw = sys.argv[1]

def hook(pairs):
    data = {}
    for k, v in pairs:
        if k in data:
            raise ValueError(f"duplicate key: {k}")
        data[k] = v
    return data

try:
    json.loads(raw, object_pairs_hook=hook)
except Exception:
    sys.exit(1)

sys.exit(0)
PY
}

attempt=0
prompt_text="$FULL_PROMPT"
last_output=""

while [ "$attempt" -le "$RETRIES" ]; do
  output="$(generate_once "$prompt_text")"
  last_output="$output"

  if is_valid_json_no_dupe_keys "$output"; then
    printf '%s\n' "$output"
    exit 0
  fi

  if [ "$attempt" -lt "$RETRIES" ]; then
    prompt_text="$FULL_PROMPT

IMPORTANT:
- Your previous output was invalid JSON.
- Return strict JSON only.
- Do not repeat any key in any object.
- No markdown, no commentary, no notes."
  fi

  attempt=$((attempt + 1))
done

# Emit last model output for debugging even if invalid.
printf '%s\n' "$last_output"
