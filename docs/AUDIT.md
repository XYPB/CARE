# Release correctness audit

## Sources of truth

The review used four inputs:

1. The 35-page ICLR 2026 manuscript, arXiv 2603.01607v2.
2. `Med-InternVL` commit `7359814` for InternVL SFT and language-conditioned SA-Med2D.
3. `Med-VLM-R1` commit `515fec8` for DAPO, static workflow, coordination, rewards, and mask confidence.
4. `Med-VLLM` commit `77263c1`, plus the linked training archives and inference logs, for answer-only SFT generation, serving conventions, row formats, and evaluation behavior.

## Resolved mismatches

| Area | Problem found | Release behavior |
|---|---|---|
| CARE-Flow vote | A three-way divergence returned the first inserted answer, which was global | Zoom-in wins a full divergence, matching the paper and original workflow |
| Global clue | The original image was sent without the all-ones mask described in the paper | Global always contains the original image and an all-ones mask |
| Low-confidence fallback | Mask and zoom kept their requested mode while silently using the global image | The effective mode becomes global and the trace records the fallback reason in its `fallbacks` field |
| EG-VQA metadata | Entity names were sent without mask confidence | Prompt rows and online inference include entity names and confidence percentages |
| Data preparation | `build_evidence` expected masks that no public stage produced | `annotate_masks` now calls the entity endpoint and local segmenter first |
| Evidence image isolation | Different datasets reused record IDs under one shared evidence directory | Generated images are namespaced by output stem, preventing cross-dataset overwrite |
| Relative paths | Dataset-relative image and mask paths were opened from the process directory | Data preparation can resolve through `source_image_root`, rebases generated rows to `image_root`, and inference/baselines use that output root |
| Evaluation | Inference output dropped the reference answer and question, and final split files used legacy conversations | Per-dataset normalization configs preserve reference fields before inference; traces then remain directly evaluable |
| EG-VQA DAPO data | Configs pointed to nine files that the builder never created | SFT and DAPO consume the same three corrected per-dataset all-view files; this release contract is method-aligned, not byte-identical to historical files |
| EG-VQA DAPO batch | Public configs used SFT's 4 by 4 batch settings | DAPO uses 8 by 2 on four GPUs, matching the manuscript's stated shared settings |
| CoT length | Documentation called the original string-length reward a token cap | The config and docs state the implemented 200-character cap |
| Entity count | The vendored count reward gave partial credit above five proposals | More than five proposals receive zero count reward, matching Equation 2 |
| ROI prompt | Online and trainer prompts allowed only four proposals | Prompts allow one to five, matching the paper |
| Checkpoint serving | No portable export step connected PEFT output to vLLM | `scripts/merge_lora.py` takes explicit base, adapter, and output paths |
| Checkpoint loading | Vendored loaders explicitly allowed arbitrary pickle objects | All vendored `torch.load` calls use `weights_only=True`; artifact provenance and checksums remain required |
| Citation verification | The release review questioned whether arXiv `2603.01607` was a placeholder | The official arXiv record confirms the CARE title, authors, v2, and ICLR 2026 acceptance |
| License inventory | The vendored COCO evaluator cited a missing BSD notice | The COCO BSD-2-Clause text, source header, component map, and PEP 639 package metadata are included |

The manuscript takes precedence over stale or contradictory development launchers when it states an unambiguous canonical setting. Such cases are called out in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## Audited artifact deviations

The complete local train/evaluation archives were scanned after the initial release audit. The retained builder had a cross-row mode-token state leak, one SLAKE training target is blank, 44 entity-supervision rows exceed five actions and 24 lack a usable entity prompt, and the supplied VQA-RAD/OmniMedVQA splits contain image overlap. The released annotation snapshots preserve the source rows and document these findings. The current preparation code addresses the builder and newly synthesized supervision as follows:

- evidence tokens are derived per row and requested/effective modes are stored separately;
- blank evidence-training targets fail by default, with the known SLAKE row explicitly skipped by its canonical config;
- public entity synthesis caps supervision at five entities.

## Verification

The release check covers configuration construction, global batch invariants, data schemas, confidence and fallback behavior, prompt/image counts, vote behavior, iterative coordination, reward formulas, inference traces, and vendor contracts. GPU tests remain opt-in because checkpoints are not part of the repository.

Passing unit tests establish interface and control-flow correctness. They do not establish numerical reproduction of the paper tables. That requires the final artifact manifest and checkpoint checksums.
