#!/usr/bin/env bash
set -euo pipefail

# router-mimic.sh
#
# Purpose:
#   Isolate whether long TTFB/TTFT comes from the router layer or from PD handoff (prefill->decode).
#   This script mimics the PD router behavior by injecting bootstrap_* fields and calling
#   prefill/decode endpoints directly.
#
# How it works (high level):
#   - Pick a bootstrap_room id
#   - Send a request to PREFILL_URL to trigger prefill + KV transfer to decode (PD path)
#   - Send a request to DECODE_URL and measure time-to-first-byte (TTFB) and time-to-first SSE `data:`
#   - Compare with router TTFB to decide where the ~12s is coming from
#
# Usage:
#   PREFILL_URL=http://10.0.0.141:30000 DECODE_URL=http://10.0.0.145:30001 \
#   BOOTSTRAP_HOST=10.0.0.141 BOOTSTRAP_PORT=8998 \
#   ./router-mimic.sh
#
# Notes:
#   - For disaggregation warmup, SGLang uses bootstrap_host + bootstrap_room (bootstrap_port optional).
#   - Field names are validated in sgl-model-gateway PD routing tests:
#       bootstrap_host, bootstrap_port, bootstrap_room
#   - This script intentionally uses /generate (SGLang native) instead of OpenAI /v1/*.

PREFILL_URL="${PREFILL_URL:-http://10.0.0.141:30000}"
DECODE_URL="${DECODE_URL:-http://10.0.0.145:30001}"

BOOTSTRAP_HOST="${BOOTSTRAP_HOST:-10.0.0.141}"
BOOTSTRAP_PORT="${BOOTSTRAP_PORT:-8998}"
BOOTSTRAP_ROOM="${BOOTSTRAP_ROOM:-$(( (RANDOM << 16) + RANDOM ))}"

PROMPT="${PROMPT:-hi}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-16}"
TEMPERATURE="${TEMPERATURE:-0.0}"

# When running dp_size>1, these fields can also be arrays. We keep it scalar for now.

# Put artifacts under repo by default so they are easy to collect.
TMP_DIR="${TMP_DIR:-./pd_glm5_pd/_logs}"
mkdir -p "$TMP_DIR"
RID="mimic-${BOOTSTRAP_ROOM}-$(date +%s)"
PREFILL_OUT="${TMP_DIR}/pd-mimic-prefill-${RID}.log"
DECODE_HDR="${TMP_DIR}/pd-mimic-decode-${RID}.hdr"
DECODE_OUT="${TMP_DIR}/pd-mimic-decode-${RID}.stream"

cleanup() {
  # Keep files by default to allow inspection; set CLEANUP=1 to remove.
  if [[ "${CLEANUP:-0}" == "1" ]]; then
    rm -f "$PREFILL_OUT" "$DECODE_HDR" "$DECODE_OUT" || true
  fi
}
trap cleanup EXIT

prefill_payload() {
  cat <<JSON
{
  "text": "$PROMPT",
  "sampling_params": {
    "temperature": $TEMPERATURE,
    "max_new_tokens": $MAX_NEW_TOKENS,
    "ignore_eos": false
  },
  "bootstrap_host": "$BOOTSTRAP_HOST",
  "bootstrap_port": $BOOTSTRAP_PORT,
  "bootstrap_room": $BOOTSTRAP_ROOM
}
JSON
}

decode_payload() {
  cat <<JSON
{
  "text": "$PROMPT",
  "sampling_params": {
    "temperature": $TEMPERATURE,
    "max_new_tokens": $MAX_NEW_TOKENS,
    "ignore_eos": false
  },
  "stream": true,
  "bootstrap_host": "$BOOTSTRAP_HOST",
  "bootstrap_port": $BOOTSTRAP_PORT,
  "bootstrap_room": $BOOTSTRAP_ROOM
}
JSON
}

now_ms() {
  python3 - <<'PY'
import time
print(int(time.time() * 1000))
PY
}

# (Helper removed: keeping everything inline to avoid bash/python env portability issues.)

echo "[router-mimic] PREFILL_URL=$PREFILL_URL"
echo "[router-mimic] DECODE_URL=$DECODE_URL"
echo "[router-mimic] bootstrap_host=$BOOTSTRAP_HOST bootstrap_port=$BOOTSTRAP_PORT bootstrap_room=$BOOTSTRAP_ROOM"

# Start decode request first (so it's waiting), then trigger prefill.
#  - decode: measure TTFB via curl -w '%{time_starttransfer}'
#  - decode: capture stream to file for first 'data:' measurement
#  - prefill: fire-and-forget in background, capture response+timing

echo "[router-mimic] starting decode stream (stream=true) ..."
DECODE_START_MS="$(now_ms)"

(
  # -D captures response headers; -o captures body stream
  # --no-buffer ensures curl flushes promptly (important for SSE)
  # --connect-timeout avoids hanging forever if 10.x is unreachable from this host.
  curl -sS --no-buffer --connect-timeout "${CONNECT_TIMEOUT_SECS:-3}" -D "$DECODE_HDR" -o "$DECODE_OUT" \
    -w "\n[curl] decode time_connect=%{time_connect}s time_starttransfer=%{time_starttransfer}s time_total=%{time_total}s\n" \
    -H 'Content-Type: application/json' \
    --data "$(decode_payload)" \
    "${DECODE_URL}/generate" \
    2>&1 | tee "${DECODE_OUT}.curl"
) &
DECODE_PID=$!

# Give decode a moment to connect.
sleep 0.1

echo "[router-mimic] triggering prefill request ..."
PREFILL_START_MS="$(now_ms)"
(
  curl -sS --connect-timeout "${CONNECT_TIMEOUT_SECS:-3}" \
    -w "\n[curl] prefill time_connect=%{time_connect}s time_starttransfer=%{time_starttransfer}s time_total=%{time_total}s\n" \
    -H 'Content-Type: application/json' \
    --data "$(prefill_payload)" \
    "${PREFILL_URL}/generate" \
    >"$PREFILL_OUT" 2>&1
) &
PREFILL_PID=$!

# Wait for prefill to finish (it should return quickly for short prompt).
wait "$PREFILL_PID" || true
PREFILL_END_MS="$(now_ms)"

# Wait a bit for decode stream to produce first data line.
# Keep this short: we only want to decide if the path is "fast" vs "stuck".
FIRST_DATA_TIMEOUT_SECS="${FIRST_DATA_TIMEOUT_SECS:-15}"

# Poll decode output for first data line.
# Pass the path as argv (do not rely on exported env).
FIRST_DATA_MS="$(python3 - "$DECODE_OUT" <<'PY'
import sys, time
path = sys.argv[1]
start = time.time()
timeout = float(__import__('os').environ.get('FIRST_DATA_TIMEOUT_SECS', '60'))
while True:
    try:
        with open(path, 'rb') as f:
            for line in f:
                if line.startswith(b'data:'):
                    print(int((time.time() - start) * 1000))
                    raise SystemExit(0)
    except FileNotFoundError:
        pass
    if time.time() - start > timeout:
        print(-1)
        raise SystemExit(0)
    time.sleep(0.01)
PY
)"

# Let decode keep streaming a bit, then stop it (optional).
SLEEP_BEFORE_KILL_SECS="${SLEEP_BEFORE_KILL_SECS:-0.5}"
sleep "$SLEEP_BEFORE_KILL_SECS" || true

if kill -0 "$DECODE_PID" >/dev/null 2>&1; then
  kill "$DECODE_PID" >/dev/null 2>&1 || true
  # Avoid leaving a stuck curl around.
  wait "$DECODE_PID" || true
fi

DECODE_END_MS="$(now_ms)"

prefill_dur_ms=$((PREFILL_END_MS - PREFILL_START_MS))
decode_dur_ms=$((DECODE_END_MS - DECODE_START_MS))

echo "[router-mimic] results:"
echo "  prefill_total_ms=${prefill_dur_ms}"
echo "  decode_first_data_ms=${FIRST_DATA_MS}   (first SSE line starting with 'data:')"
echo "  decode_observed_runtime_ms=${decode_dur_ms}   (until we stopped curl)"

echo "[router-mimic] artifacts:"
echo "  prefill: $PREFILL_OUT"
echo "  decode headers: $DECODE_HDR"
echo "  decode stream: $DECODE_OUT"
echo "  decode curl log: ${DECODE_OUT}.curl"