# Provenance

The release was audited against the CARE manuscript, the available training archives and logs, and these retained repositories:

| Component | Source commit | License | Material used |
|---|---:|---|---|
| InternVL SFT | Retained Med-InternVL snapshot at `7359814` | MIT | InternVL training package and ZeRO-1 config |
| Referring SA-Med2D | Retained Med-InternVL snapshot at `7359814` | Apache-2.0 (Meta segment-anything / SA-Med2D) plus upstream notices | Language-conditioned model, data loader, predictor, and trainer |
| DAPO and CARE inference | Retained Med-VLM-R1 snapshot at `515fec8` | Apache-2.0 | InternVL DAPO trainer, rewards, CARE workflow/coordinator behavior, and ZeRO-2 config |
| vLLM evaluation and SFT-data generation | Retained Med-VLLM snapshot at `77263c1` | MIT and Apache-2.0 notices | Serving conventions, answer extraction, baseline evaluation, and answer-only SFT generation |

The original CARE workflow and coordinator live under `Med-VLM-R1/src/open-r1-multimodal/src/`, not in the older Med-VLLM model tree. Med-VLLM still supplies the retained vLLM evaluation and SFT-data behavior. This distinction matters when comparing implementations.

## Vendored code

`third_party/internvl/internvl` matches the required InternVL source files at the commit above. Unused pretraining, MPO, retrieval, classification, GUI, and notebook code is not included.

The Open-R1 vendor removes environment-specific credentials and Qwen-only imports, fixes package-relative imports, and limits the public trainer to InternVL. CARE-specific changes register the `sentence_similarity_entity` reward, use the manuscript's `min(P, Q)` matching denominator, enforce zero count reward above five proposals, and expose the 200-character length cap.

The SA-Med2D vendor removes machine-specific paths, makes W&B optional, reads the entity-category mapping from `CARE_ENTITY_CATEGORY_PATH`, and restricts checkpoint deserialization to weights-only state. The model and training behavior otherwise follows the retained source. The upstream Meta `segment-anything` and SA-Med2D Apache-2.0 license and notices are retained in `third_party/licenses/Segment-Anything-Apache-2.0.txt`.

The vendored COCO evaluation helpers retain the COCO API's BSD-2-Clause notice. BioClinicalBERT is fetched at runtime rather than redistributed and is listed separately in the artifact inventory. All new orchestration, schema, evidence, evaluation, configuration, and release-check code is under Apache-2.0. Original license texts and the component mapping remain in `third_party/licenses/` and `THIRD_PARTY_NOTICES.md`.

The source code is published at [XYPB/CARE](https://github.com/XYPB/CARE). Prepared annotation snapshots and their checksums are in `annotations/`. Pretrained CARE checkpoints are available through the links in the [README](README.md#model-checkpoints); original dataset images are obtained separately from their providers.

See [docs/AUDIT.md](docs/AUDIT.md) for the paper-versus-code decisions made during release review.
