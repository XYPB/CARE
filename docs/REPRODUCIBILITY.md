# Reproducibility guide

## Paper settings

| Component | Config | Canonical setting |
|---|---|---|
| Entity proposal RFT | `configs/train/entity_dapo.yaml` | InternVL3-2B, DAPO, 8 generations, beta 0, epsilon 0.2/0.28, rank 32, 1,200 steps |
| Referring segmentation | `configs/train/segmenter.yaml` | SA-Med2D, frozen BioClinicalBERT, LR 8e-5, batch 64, 30 epochs |
| EG-VQA SFT | `configs/train/egvqa_sft_{2b,8b}.yaml` | Rank 16, alpha 32, LR 2e-5, one epoch, sequence length 16,384 |
| EG-VQA RFT | `configs/train/egvqa_dapo_{2b,8b}.yaml` | DAPO, rank 32, alpha 64, one epoch, 200-character CoT reward cap |
| CARE-Flow | `configs/inference/care_flow.yaml` | Global, mask, and zoom calls; majority vote; zoom wins a three-way divergence |
| CARE-Coord | `configs/inference/care_coord.yaml` | GPT-5 evidence planning and iterative CoT-answer review |
| Local selector | `configs/inference/care_coord_local.yaml` | InternVL3-8B clue selection only; this is not the GPT-5 result. The client reproduces the trained `visual_clue_selection_single` prompt and coordination system prompt. |

The paper describes a maximum CoT length of 200. The retained `long_length` reward measures Python string length, so the release calls this a 200-character cap and exposes it as `training.cot_length_cap`.

## End-to-end command path

Run every command from the release root after editable installation.

```bash
# 1. Synthesize entity supervision and train the entity proposer.
care data prepare --config configs/data/entity_synthesis.yaml
care train --config configs/train/entity_dapo.yaml

# 2. Train the referring segmenter.
care train --config configs/train/segmenter.yaml

# 3. Serve the entity model, annotate raw VQA data, and build all clues.
care data prepare --config configs/data/annotate_vqa_rad.yaml
care data prepare --config configs/data/annotate_slake.yaml
care data prepare --config configs/data/annotate_omnimedvqa.yaml
care data prepare --config configs/data/build_evidence_vqa_rad.yaml
care data prepare --config configs/data/build_evidence_slake.yaml
care data prepare --config configs/data/build_evidence_omnimedvqa.yaml

# 4. Train one EG-VQA scale.
care train --config configs/train/egvqa_sft_2b.yaml
care train --config configs/train/egvqa_dapo_2b.yaml

# 5. Merge DAPO adapters, serve the two VLMs, and run CARE.
python scripts/merge_lora.py --base-model OpenGVLab/InternVL3-2B-Instruct \
  --adapter outputs/entity-dapo --output outputs/entity-dapo-merged
python scripts/merge_lora.py --base-model outputs/egvqa-sft-2b \
  --adapter outputs/egvqa-dapo-2b --output outputs/egvqa-dapo-2b-merged
care data prepare --config configs/data/normalize_vqa_rad_test.yaml
care infer --config configs/inference/care_flow.yaml --set input=data/evaluation/vqa_rad.jsonl
care infer --config configs/inference/care_coord.yaml --set input=data/evaluation/vqa_rad.jsonl

# 6. Evaluate closed and open questions.
care evaluate --config configs/evaluation/closed.yaml
care evaluate --config configs/evaluation/open.yaml
```

Use `--dry-run` on any `care` command to validate configuration without loading models. `scripts/dry_run_pipeline.sh` checks all canonical stages.

## Batch accounting

CARE checks this invariant before launching training:

```text
GPU count * per-device batch * gradient accumulation = 64
```

The paper-aligned four-GPU settings are:

| Stage | Per device | Accumulation | Global |
|---|---:|---:|---:|
| Entity DAPO | 8 | 2 | 64 |
| EG-VQA SFT | 4 | 4 | 64 |
| EG-VQA DAPO | 8 | 2 | 64 |

The historical 2B EG-VQA DAPO shell script used eight GPUs with batch 2 and accumulation 4. The manuscript states four GPUs and the same batch settings as entity DAPO, so the public config follows the manuscript.

## Checkpoint flow

1. `entity_dapo` starts from `OpenGVLab/InternVL3-2B-Instruct` and produces a LoRA adapter.
2. `egvqa_sft` starts from the matching InternVL3 base and produces the SFT checkpoint.
3. `egvqa_dapo` starts from that SFT checkpoint and produces a DAPO adapter.
4. `scripts/merge_lora.py` merges a DAPO adapter into its exact base or SFT checkpoint for standard vLLM serving.

Do not merge an adapter into a different model revision or scale. Keep the base model identifier and revision in the artifact manifest.

## Expected compute time

The paper reports the following runs on A100-80GB GPUs:

- Entity DAPO: about 10 hours on four GPUs.
- Segmenter: about 18 hours on one GPU.
- EG-VQA SFT: about one hour for 2B and two hours for 8B on four GPUs.
- EG-VQA DAPO: about 1.5 days on four GPUs.

These are reference measurements, not runtime guarantees.

## Reproduction status

The release has unit, contract, dry-run, secret/path, and optional GPU smoke checks. The four published CARE checkpoints support inference, but the SA-Med2D initialization, EG-VQA SFT intermediates, and local-selector ablation are not part of the current publication. Full retraining and checkpoint-level numerical reproduction therefore still require separately sourced data splits, immutable base-model revisions, and the unreleased training artifacts listed in [ARTIFACTS.md](ARTIFACTS.md).

The public data builder fixes verified defects in the retained artifacts and consolidates the historical mask/zoom files into per-dataset all-view files. It reproduces the documented method and interfaces, not the historical defects or byte-for-byte training rows. Use the exact released processed artifacts and checksums when checkpoint-level numerical reproduction requires the original sample composition.
