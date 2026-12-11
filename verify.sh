#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python3}"
export PYTHONPATH="$ROOT/src"
export PYTHONDONTWRITEBYTECODE=1

echo "==> 1. Running unit & integration test suite"
"$PY" -B -m unittest discover -s "$ROOT/tests" -v

echo "==> 2. Validating all bundled YAML rubric packs"
for rubric in "$ROOT"/rubrics/*.yaml; do
  "$PY" -B -m syntropy_eval.cli validate-rubric "$rubric"
done

TMP_OUT="$(mktemp -d)"
trap 'rm -rf "$TMP_OUT"' EXIT

echo "==> 3. Running biomedical manuscript worked example (offline)"
"$PY" -B -m syntropy_eval.cli run \
  --input "$ROOT/examples/biomedical_manuscript/manuscript.md" \
  --rubric "$ROOT/rubrics/manuscript_peer_review.yaml" \
  --findings "$ROOT/examples/biomedical_manuscript/findings_demo.json" \
  --out-dir "$TMP_OUT/biomedical" \
  --mode offline
"$PY" -B -m syntropy_eval.cli verify-report "$TMP_OUT/biomedical"

echo "==> 4. Running public policy receipts worked example (offline)"
"$PY" -B -m syntropy_eval.cli run \
  --input "$ROOT/examples/public_policy_receipt/transcript.md" \
  --rubric "$ROOT/rubrics/public_policy_receipts.yaml" \
  --evidence "$ROOT/examples/public_policy_receipt/primary_sources.json" \
  --findings "$ROOT/examples/public_policy_receipt/findings_demo.json" \
  --out-dir "$TMP_OUT/policy" \
  --mode offline
"$PY" -B -m syntropy_eval.cli verify-report "$TMP_OUT/policy"

echo "==> 5. Running multi-reviewer panel worked example (offline)"
"$PY" -B -m syntropy_eval.cli panel \
  --input "$ROOT/examples/biomedical_manuscript/manuscript.md" \
  --rubric "$ROOT/rubrics/manuscript_peer_review.yaml" \
  --panel-findings "$ROOT/examples/biomedical_manuscript/panel_findings_demo.json" \
  --out-dir "$TMP_OUT/panel"
"$PY" -B -m syntropy_eval.cli verify-report "$TMP_OUT/panel"

echo "==> ALL VERIFICATION CHECKS PASSED"
