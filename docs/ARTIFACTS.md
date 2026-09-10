# Artifact manifest

This release contains source code only. Pretrained CARE weights are not available
at this time. Datasets and model checkpoints are not distributed with this
repository. The paths below describe artifacts supplied or trained locally.

| Artifact | Expected location | License status | URL/revision/checksum status |
|---|---|---|---|
| SA-Med-20M metadata and images | `data/SA-Med2D/` or configured equivalent | Pending source terms | Pending |
| Entity RFT train/test JSONL | `data/processed/entity_{train,test}.jsonl` | Derived-artifact review pending | Pending |
| VQA-RAD raw train/test | `data/VQA_RAD/` | Pending source terms | Pending |
| SLAKE raw train/test | `data/SLAKE/` | Pending source terms | Pending |
| OmniMedVQA raw train/test | `data/OmniMedVQA/` | Pending source terms | Pending |
| VQA-Med-2019 test | `data/ImageCLEF-2019/VQAMed2019Test/` | Pending source terms; evaluation only | Pending |
| Entity-category mapping | `data/MeCoVQA/entity_category.json` | Derived-artifact review pending | Pending; set `CARE_ENTITY_CATEGORY_PATH` |
| BioClinicalBERT | Hugging Face cache at runtime | MIT; model is not redistributed here | Revision `d5892b39a4adaed74b92212a44081509db72f87b`; URL pending |
| SA-Med2D initialization | `checkpoints/sam-med2d_b.pth` | Not distributed | Not planned for the current release; required only to retrain the CARE segmenter |
| CARE entity proposer | `checkpoints/care-entity-proposal/` | Not distributed | Pretrained weights are not available at this time |
| CARE segmenter | `checkpoints/care-segmenter.pth` | Not distributed | Pretrained weights are not available at this time |
| CARE EG-VQA 2B | `checkpoints/care-egvqa-2b/` | Not distributed | Pretrained weights are not available at this time |
| CARE EG-VQA 8B (paper/best) | `checkpoints/care-egvqa-8b/` | Not distributed | Pretrained weights are not available at this time |
| EG-VQA SFT 2B/8B | `checkpoints/care-egvqa-sft-{2b,8b}/` | Not distributed | Not planned for the current release; training intermediates only |
| Local clue selector | `checkpoints/care-local-coordinator/` | Not distributed | Not planned for the current release; optional ablation only |

Use the training configs to produce local CARE checkpoints. BioClinicalBERT
remains an external runtime dependency; obtain upstream model initializations
from their official sources under the corresponding terms.

For every model checkpoint, record:

- base model repository and immutable revision;
- adapter and merged-checkpoint relationship;
- training config filename and code commit;
- SHA-256 checksum;
- model license and acceptable-use terms.

Only load checkpoints from a trusted source and verify their recorded SHA-256. Vendored loaders use PyTorch's `weights_only=True`, but
this restriction is defense in depth and does not establish artifact
authenticity.

The `checkpoints/care-*` paths are stable runtime locations used by the configs.
For locally trained models, either place checkpoints at these locations or override
the corresponding config paths. Merge DAPO adapters before vLLM serving as shown
in the README. The served model names must match the client configs.

For every dataset artifact, record the source URL, version, split construction, preprocessing command, checksum, and redistribution terms. The presence of a local archive does not grant redistribution rights.
