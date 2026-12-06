#!/usr/bin/env bash
# Build the production Colab package. No generation. Usage:
#   build_reformulation_package.sh MANIFEST CONTEXTS BASE_PACKAGE OUT_DIR
# MANIFEST must be the researcher-accepted freeze (30 rewrites per question); CONTEXTS the output
# of `reformulation_study.py contexts` for it; BASE_PACKAGE the pilot package (bootstrap, lock, tokenizer, bundle).
set -euo pipefail
MANIFEST=$1; CONTEXTS=$2; BASE=$3; OUT=$4
HERE=$(cd "$(dirname "$0")" && pwd)
[ ! -e "$OUT" ] || { echo "$OUT exists; choose a new directory" >&2; exit 1; }
python3 -I - "$MANIFEST" "$CONTEXTS" <<'PY'
import hashlib, json, sys
m, c = (json.load(open(p)) for p in sys.argv[1:3])
assert m["status"] == "researcher_accepted", "manifest is not researcher_accepted"
assert m["per_question"] == 30 and len(m["wordings"]) == 24 * 31, len(m["wordings"])
assert c["manifest_status"] == "researcher_accepted" and c["scope"] == "final_test"
assert c["manifest_sha256"] == hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest()
assert len(c["records"]) == 1488 and c["originals_verified"] == 48, (len(c["records"]), c["originals_verified"])
assert len({r["ext_id"] for r in c["records"]}) == 744
print("manifest and contexts agree: 744 wordings, 1,488 observations, 48 original controls verified")
PY
mkdir -p "$OUT/package/inputs" "$OUT/package/extensions"
B="$OUT/package"
cp -r "$BASE/bootstrap.sh" "$BASE/environment" "$BASE/tokenizer" "$BASE/repo.bundle" "$B/"
cp "$BASE/inputs/prompt.json" "$BASE/inputs/seeds.json" "$B/inputs/"
cp "$CONTEXTS" "$B/inputs/contexts_production.json"
cp "$HERE/colab_reformulation_answers.sh" "$B/"
cp "$HERE/generate_answers.py" "$HERE/reformulation_study.py" "$B/extensions/"
(cd "$B" && find . -type f ! -name SHA256SUMS | sort | xargs sha256sum > SHA256SUMS)
tar -czf "$OUT/production_package.tar.gz" -C "$OUT" package
sha256sum "$OUT/production_package.tar.gz" | tee "$OUT/production_package.sha256"
