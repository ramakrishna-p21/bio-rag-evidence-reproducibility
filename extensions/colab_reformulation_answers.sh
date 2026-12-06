#!/usr/bin/env bash
# Production answer generation on one Colab GPU. Usage: colab_reformulation_answers.sh PACKAGE_DIR OUTPUT_DIR
# Runs the frozen confirmatory generator on every planned observation (30 accepted rewrites + the
# original, JATS and PDF_DOCLING). Re-running resumes: completed observations are never repeated.
set -euo pipefail
PKG=$(cd "$1" && pwd); OUT=$2; WORK=${WORK:-/content/ext}
REV=b968826d9c46dd6066d109eabc6255188de91218
mkdir -p "$OUT" "$WORK"
(cd "$PKG" && sha256sum --quiet -c SHA256SUMS)
if [ ! -x "$WORK/env/bin/python" ]; then
  git clone -q "$PKG/repo.bundle" "$WORK/code"
  git -C "$WORK/code" checkout -q b79e4117b48c667adca20ca6d6402e0e807fe811
  locale -a | grep -qix 'en_US.utf8' || { apt-get install -y -qq locales >/dev/null; locale-gen en_US.UTF-8; }
  PHASE8_WORK_ROOT="$WORK" PHASE8_CODE_ROOT="$WORK/code" \
    PHASE8_CODE_COMMIT=b79e4117b48c667adca20ca6d6402e0e807fe811 bash "$PKG/bootstrap.sh"
fi
PY="$WORK/env/bin/python"
mkdir -p "$WORK/code/extensions"; cp "$PKG"/extensions/*.py "$WORK/code/extensions/"
MODEL="$WORK/models/$REV"
"$PY" -c "from huggingface_hub import snapshot_download as d; d('Qwen/Qwen3-8B', revision='$REV', local_dir='$MODEL')"
cp "$WORK/pip_freeze_raw.txt" "$OUT/" 2>/dev/null || true
cd "$WORK/code"
IN="$PKG/inputs"
mkdir -p "$WORK/out"; cp -r -n --no-preserve=mode "$OUT/." "$WORK/out/"
sync_out() { cp -r -u --no-preserve=mode "$WORK/out/." "$OUT/"; }
( while sleep 60; do sync_out || true; done ) &
SYNC=$!
trap 'kill $SYNC; sync_out' EXIT
"$PY" extensions/generate_answers.py run --contexts "$IN/contexts_production.json" \
  --contexts-sha256 "$(sha256sum "$IN/contexts_production.json" | cut -d' ' -f1)" \
  --prompt "$IN/prompt.json" --seeds "$IN/seeds.json" --tokenizer-root "$PKG/tokenizer/$REV" \
  --model-root "$MODEL" --device cuda:0 --out "$WORK/out/run" --replay 5
