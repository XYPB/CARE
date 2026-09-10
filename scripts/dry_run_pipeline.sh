#!/usr/bin/env bash
set -euo pipefail

CARE_RELEASE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CARE_PYTHON_BIN="${CARE_PYTHON:-python3}"
export PYTHONPATH="${CARE_RELEASE_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
cd "${CARE_RELEASE_ROOT}"

"${CARE_PYTHON_BIN}" -m care data prepare --config configs/data/entity_synthesis.yaml --dry-run
"${CARE_PYTHON_BIN}" -m care train --config configs/train/entity_dapo.yaml --dry-run
"${CARE_PYTHON_BIN}" -m care train --config configs/train/segmenter.yaml --dry-run
for dataset in vqa_rad slake omnimedvqa; do
  "${CARE_PYTHON_BIN}" -m care data prepare --config "configs/data/annotate_${dataset}.yaml" --dry-run
  "${CARE_PYTHON_BIN}" -m care data prepare --config "configs/data/build_evidence_${dataset}.yaml" --dry-run
done
for dataset in vqa_rad slake omnimedvqa vqamed2019; do
  "${CARE_PYTHON_BIN}" -m care data prepare --config "configs/data/normalize_${dataset}_test.yaml" --dry-run
done

# The remaining commands accept the normalized path even when artifacts are absent.

"${CARE_PYTHON_BIN}" -m care train --config configs/train/egvqa_sft_2b.yaml --dry-run
"${CARE_PYTHON_BIN}" -m care train --config configs/train/egvqa_sft_8b.yaml --dry-run
"${CARE_PYTHON_BIN}" -m care train --config configs/train/egvqa_dapo_2b.yaml --dry-run
"${CARE_PYTHON_BIN}" -m care train --config configs/train/egvqa_dapo_8b.yaml --dry-run
"${CARE_PYTHON_BIN}" -m care infer --config configs/inference/care_flow.yaml --dry-run
"${CARE_PYTHON_BIN}" -m care infer --config configs/inference/care_coord.yaml --dry-run
"${CARE_PYTHON_BIN}" -m care infer --config configs/inference/care_coord_local.yaml --dry-run
"${CARE_PYTHON_BIN}" -m care evaluate --config configs/evaluation/closed.yaml --dry-run
"${CARE_PYTHON_BIN}" -m care evaluate --config configs/evaluation/open.yaml --dry-run
"${CARE_PYTHON_BIN}" -m care evaluate --config configs/evaluation/paper_baselines.yaml --dry-run
