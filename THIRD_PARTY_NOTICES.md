# Third-party notices

CARE's original code is licensed under Apache-2.0. The source release also
contains vendored components under compatible permissive licenses:

| Component | Material included | License file |
|---|---|---|
| InternVL | Model and training source files | `third_party/licenses/InternVL-MIT.txt` |
| Open-R1 / TRL-derived trainer | DAPO trainer and reward integration | `third_party/licenses/Open-R1-Apache-2.0.txt` |
| Segment Anything / SA-Med2D | Segmentation model, predictor, loader, and trainer | `third_party/licenses/Segment-Anything-Apache-2.0.txt` |
| COCO API | COCO evaluation helpers used by the Open-R1 reward code | `third_party/licenses/COCO-API-BSD-2-Clause.txt` |
| Med-VLLM-derived behavior | Evaluation and SFT-data-generation conventions | `third_party/licenses/Med-VLLM-NOTICE.txt` |

BioClinicalBERT is downloaded at runtime and is not redistributed in this
repository. Its upstream model distribution is MIT-licensed. Model weights and
datasets remain separate artifacts; their licenses and redistribution terms
must be verified before those artifacts are published.
