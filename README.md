# CARE

[![arXiv:2603.01607](https://img.shields.io/badge/arXiv-2603.01607-B31B1B.svg)](https://arxiv.org/abs/2603.01607)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

Official code for [CARE: Towards Clinical Accountability in Multi-Modal Medical Reasoning with an Evidence-Grounded Agentic Framework](https://arxiv.org/abs/2603.01607), published at ICLR 2026.

CARE answers medical visual questions through three specialist stages: question-conditioned entity proposal, entity-referring segmentation, and evidence-grounded VQA (EG-VQA). `CARE-Flow` runs global, mask, and zoom-in evidence and votes over the three answers. `CARE-Coord` lets a coordinator choose evidence and review the expert model's reasoning before returning an answer.

> CARE is research software. It is not a medical device and must not be used for diagnosis, treatment, or clinical decision-making.

## Release contents

| Area | Implementation |
|---|---|
| Entity proposal | InternVL3-2B DAPO with semantic entity matching, count, repetition, and format rewards |
| Referring segmentation | SA-Med2D with BioClinicalBERT text conditioning and entropy-based mask confidence |
| EG-VQA | InternVL3-2B and 8B SFT followed by DAPO over global, binary-mask, and zoom-in clues |
| Inference | OpenAI-compatible endpoints for the entity and EG-VQA models, local SA-Med2D, majority vote, GPT-5 coordination, and a separately labeled local selector |
| Evaluation | Closed-answer accuracy, GPT-4o open-answer judging, and baseline adapters |

This release contains source code, [prepared JSONL annotations](annotations/README.md), and the pretrained CARE checkpoints linked below. Dataset images are obtained separately from their original providers. See [docs/ARTIFACTS.md](docs/ARTIFACTS.md) for the expected local artifact layout and [docs/INSTALL.md](docs/INSTALL.md) for dependencies.

## Model checkpoints

Download the final trained CARE checkpoints from Google Drive:

| Component | Backbone | Download |
|---|---|---|
| Entity proposal | InternVL3-2B | [Google Drive](https://drive.google.com/file/d/14JePvr1iP8pjTFoZ4WjCOUUDDfCb10Ud/view?usp=sharing) |
| Segmentation | SA-Med2D | [Google Drive](https://drive.google.com/file/d/1gEfSVa-l7nUYKMPMiMPd0bdgvvtPU4RK/view?usp=sharing) |
| Evidence-grounded VQA | InternVL3-2B | [Google Drive](https://drive.google.com/file/d/131mxTqhOIKMtbrWs6nr7LEq8EziEKu-T/view?usp=sharing) |
| Evidence-grounded VQA (**best-performing version**) | InternVL3-8B | [Google Drive](https://drive.google.com/file/d/1QX3qtpF3e5423-oI_fs_PZ6u1baPcrRw/view?usp=sharing) |

The InternVL checkpoints are merged models ready for serving. Follow the
[inference instructions](#run-inference-and-evaluation) below to use them.
SFT intermediates and the local clue-selection ablation are not part of this release.

## Install

Run from the repository root:

```bash
conda create -y -n care-core -c conda-forge --override-channels python=3.11 pip
conda activate care-core
python -m pip install -e ".[test]"
pytest -q -s
```

Training and inference use different framework versions. Create the task-specific environments in [docs/INSTALL.md](docs/INSTALL.md) instead of installing all requirement files into one environment.

## Prepare data

The repository includes the prepared VQA train/test annotations (including the
exact OmniMedVQA 4k/3k subsets) and historical entity-training annotations.
[annotations/README.md](annotations/README.md) lists the original image sources,
exact image-directory mappings, record counts, and checksums.

Download and link the original images as described there, then validate every
image reference and install the annotations at the paths used by the configs:

```bash
python scripts/prepare_annotations.py
# Or select only the datasets you have downloaded:
python scripts/prepare_annotations.py --dataset vqa_rad slake
```

The release includes an explicit mask-annotation stage. It calls the entity endpoint, runs the local segmenter, records each mask confidence, then builds global, mask, and zoom rows for every source row with a non-empty answer. The canonical SLAKE config reports and skips the one blank-answer row in the audited archive.
Generated evidence is isolated by output dataset under
`data/processed/evidence/<output-stem>/<record-id>/`; identical record IDs in
different datasets therefore cannot overwrite one another. Advanced configs may
set `evidence_root` and `evidence_namespace` explicitly.

```bash
care data prepare --config configs/data/annotate_vqa_rad.yaml
care data prepare --config configs/data/annotate_slake.yaml
care data prepare --config configs/data/annotate_omnimedvqa.yaml

care data prepare --config configs/data/build_evidence_vqa_rad.yaml
care data prepare --config configs/data/build_evidence_slake.yaml
care data prepare --config configs/data/build_evidence_omnimedvqa.yaml
```

Normalize a final evaluation split from its legacy InternVL row format before inference:

```bash
care data prepare --config configs/data/normalize_vqa_rad_test.yaml
care data prepare --config configs/data/normalize_slake_test.yaml
care data prepare --config configs/data/normalize_omnimedvqa_test.yaml
care data prepare --config configs/data/normalize_vqamed2019_test.yaml
```

These commands preserve the reference answer and evaluation method, and fail if any referenced image is missing. OmniMedVQA's `Images/...` paths are rebased to `OmniMedVQA/Images/...` under `data/`.

The historical entity-training JSONL can be installed after linking its
SA-Med2D-20M images. Read its [quality notes](annotations/README.md#preserved-data-quality-findings)
before training; the snapshot is preserved without filtering.

```bash
python scripts/prepare_annotations.py --dataset entity
```

Alternatively, synthesize fresh entity-proposal supervision from SA-Med-20M metadata:

```bash
care data prepare --config configs/data/entity_synthesis.yaml
```

The exact schemas, record counts, and data-quality notes are in [docs/DATA.md](docs/DATA.md).

## Train

Every command supports `--dry-run`. Dotted overrides use `--set KEY=VALUE`.

```bash
care train --config configs/train/entity_dapo.yaml
care train --config configs/train/segmenter.yaml
care train --config configs/train/egvqa_sft_2b.yaml
care train --config configs/train/egvqa_dapo_2b.yaml
```

Replace `2b` with `8b` for the larger EG-VQA model. The canonical configs enforce a global batch of 64 and the paper's DAPO settings. [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) maps every setting to the paper and retained development code.

DAPO produces a PEFT adapter. Merge it into the base or SFT checkpoint before standard vLLM serving:

```bash
python scripts/merge_lora.py \
  --base-model OpenGVLab/InternVL3-2B-Instruct \
  --adapter outputs/entity-dapo \
  --output outputs/entity-dapo-merged

python scripts/merge_lora.py \
  --base-model outputs/egvqa-sft-8b \
  --adapter outputs/egvqa-dapo-8b \
  --output outputs/egvqa-dapo-8b-merged
```

## Run inference and evaluation

Set a non-secret local API key consistently in vLLM and the CARE configs. The model names exposed by the servers must match the `model` values in `configs/inference/*.yaml`.

```bash
export CARE_API_KEY=local-development-key

vllm serve outputs/entity-dapo-merged \
  --served-model-name care-entity-proposal --port 8001 --api-key "$CARE_API_KEY" \
  --trust-remote-code --limit-mm-per-prompt 'image=8'

vllm serve outputs/egvqa-dapo-8b-merged \
  --served-model-name care-egvqa --port 8002 --api-key "$CARE_API_KEY" \
  --trust-remote-code --limit-mm-per-prompt 'image=8'
```

The serving commands above use locally trained and merged checkpoints. To use the
[released checkpoints](#model-checkpoints), extract the entity-proposal archive to
`checkpoints/care-entity-proposal/` and the 8B EG-VQA archive to
`checkpoints/care-egvqa-8b/`, then replace the two `outputs/...` arguments above
with those directories. The released InternVL models do not need another LoRA merge.
For the 2B EG-VQA variant, use `checkpoints/care-egvqa-2b/` instead.

Place the downloaded `last_sam_entity_new_prompt.pth` at
`checkpoints/care-segmenter.pth`, or set `models.segmenter.checkpoint` to its
location. Keep the served model names `care-entity-proposal` and `care-egvqa`
consistent with the inference configs.

Run the fixed workflow or a coordinator in another shell:

```bash
care infer --config configs/inference/care_flow.yaml --set input=data/evaluation/vqa_rad.jsonl
care infer --config configs/inference/care_coord.yaml --set input=data/evaluation/vqa_rad.jsonl
care infer --config configs/inference/care_coord_local.yaml --set input=data/evaluation/vqa_rad.jsonl

care evaluate --config configs/evaluation/closed.yaml
care evaluate --config configs/evaluation/open.yaml
```

Inference output retains the input question, answer, image path, and metadata alongside the CARE trace. When a mask or zoom request degrades to the global image, the effective fallback reason is recorded in the trace's `fallbacks` field. This makes the evaluation configs usable without a separate join step.

## Verify the release

```bash
pytest -q -s
python scripts/check_release.py
bash scripts/dry_run_pipeline.sh
```

GPU tests are opt-in because they require checkpoints:

```bash
CARE_RUN_GPU_TESTS=1 pytest -q -s -m gpu
```

## License and citation

CARE's original code is Apache-2.0. The source release also contains vendored
MIT, Apache-2.0, and BSD-2-Clause components. Their complete texts and component
mapping are in [`third_party/licenses/`](third_party/licenses/) and
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). Dataset and checkpoint
licenses are separate and must be verified before those artifacts are
redistributed. See [PROVENANCE.md](PROVENANCE.md) and
[CITATION.cff](CITATION.cff).

```bibtex
@inproceedings{du2026care,
  title={CARE: Towards Clinical Accountability in Multi-Modal Medical Reasoning with an Evidence-Grounded Agentic Framework},
  author={Du, Yuexi and Wang, Jinglu and Liu, Shujie and Dvornek, Nicha C. and Lu, Yan},
  booktitle={International Conference on Learning Representations},
  year={2026},
  eprint={2603.01607},
  archivePrefix={arXiv}
}
```
