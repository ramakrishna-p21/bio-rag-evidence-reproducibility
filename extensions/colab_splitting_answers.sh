#!/usr/bin/env bash
# Splitting-intervention answers on one Colab L4. Usage: colab_splitting_answers.sh PACKAGE_DIR OUTPUT_DIR
# Rebuilds the confirmatory campaign environment and verifies it against the approved lock, checks
# every rendered input, runs the 165 computational controls, and generates the 445 changed inputs
# only if all controls reproduce. Re-running resumes: completed observations are never repeated.
set -euo pipefail
PKG=$(cd "$1" && pwd); mkdir -p "$2"; OUT=$(cd "$2" && pwd); WORK=${WORK:-/content/split_work}
REV=b968826d9c46dd6066d109eabc6255188de91218
COMMIT=b79e4117b48c667adca20ca6d6402e0e807fe811
LOCK_SHA=db728642a012f612450a88c15859e8b9908cfa27a44b0023ee57a2df269eaeae
mkdir -p "$WORK"
(cd "$PKG" && sha256sum --quiet -c SHA256SUMS)
PY="$WORK/env/bin/python"
if [ ! -x "$PY" ]; then
  git clone -q "$PKG/repo.bundle" "$WORK/code"
  git -C "$WORK/code" checkout -q "$COMMIT"
  locale -a | grep -qix 'en_US.utf8' || { apt-get install -y -qq locales >/dev/null; locale-gen en_US.UTF-8; }
  PHASE8_WORK_ROOT="$WORK" PHASE8_CODE_ROOT="$WORK/code" PHASE8_CODE_COMMIT="$COMMIT" bash "$PKG/bootstrap.sh"
fi
# the campaign environment = historical lock (checked by bootstrap.sh) + the amended rank-bm25 wheel
"$PY" -m pip install -q --no-index --no-deps "$PKG"/wheels/rank_bm25-0.2.2-py3-none-any.whl
"$PY" -m pip install -q --no-deps setuptools==84.2.1 wheel==0.48.0
mkdir -p "$WORK/code/extensions"; cp "$PKG"/extensions/*.py "$WORK/code/extensions/"
cd "$WORK/code"

E="$OUT/environment/$(date -u +%Y%m%dT%H%M%SZ)"; mkdir -p "$E"
nvidia-smi -q > "$E/nvidia_smi_q.txt"
"$PY" -m pip freeze > "$E/pip_freeze_raw.txt"
"$PY" -m biorag_repro.generation.environment_lock capture --output "$E/inventory.json"
if ! "$PY" -m biorag_repro.generation.environment_lock verify --spec configs/environment.toml \
  --spec-sha256 "$LOCK_SHA" --output "$E/verification.json"; then
  "$PY" -c "import json,sys; [print(c) for c in json.load(open(sys.argv[1]))['checks'] if c['status']!='pass']" \
    "$E/verification.json" || true
  echo "ENVIRONMENT DIFFERS FROM THE APPROVED LOCK. Nothing was generated." >&2
  exit 1
fi

MODEL="$WORK/models/$REV"
TOK="$PKG/tokenizer/$REV"
IN="$PKG/inputs"
"$PY" extensions/splitting_answers.py preflight --package "$PKG" --tokenizer-root "$TOK"
"$PY" -c "from huggingface_hub import snapshot_download as d; d('Qwen/Qwen3-8B', revision='$REV', local_dir='$MODEL')"

mkdir -p "$WORK/out"; cp -r -n --no-preserve=mode "$OUT/." "$WORK/out/"
sync_out() { cp -r -u --no-preserve=mode "$WORK/out/." "$OUT/"; }
( while sleep 60; do sync_out 2>/dev/null || true; done ) &
SYNC=$!
trap 'kill $SYNC; sync_out' EXIT

generate_set() {
  "$PY" extensions/splitting_answers.py guard --out "$WORK/out/$1"
  "$PY" extensions/generate_answers.py run --contexts "$IN/contexts_$1.json" \
    --contexts-sha256 "$(sha256sum "$IN/contexts_$1.json" | cut -d' ' -f1)" \
    --prompt "$IN/prompt.json" --seeds "$IN/seeds.json" --tokenizer-root "$TOK" \
    --model-root "$MODEL" --device cuda:0 --out "$WORK/out/$1"
  "$PY" extensions/splitting_answers.py guard --out "$WORK/out/$1"
}

generate_set controls
"$PY" extensions/splitting_answers.py gate --package "$PKG" --out "$WORK/out"   # stops on any mismatch
generate_set changed
DONE=$(find "$WORK/out/controls/results" "$WORK/out/changed/results" -name '*.json' | wc -l)
echo "completed observations: $DONE of 610"
[ "$DONE" -eq 610 ] || { echo "INCOMPLETE: re-run this command to retry out-of-memory failures." >&2; exit 1; }
