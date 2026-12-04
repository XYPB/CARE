# Artifact manifest

This release contains source code, [prepared JSONL annotations](../annotations/README.md),
and four pretrained CARE checkpoints available through the Google Drive links below.
Dataset images are obtained separately from their original providers. Annotation
checksums and runtime destinations are recorded in
[annotations/manifest.json](../annotations/manifest.json).

| Artifact | Expected location | License status | URL/revision/checksum status |
|---|---|---|---|
| SA-Med-20M metadata and images | `data/SA-Med2D/` or configured equivalent | Pending source terms | Pending |
| Entity RFT train JSONL | `data/processed/entity_train.jsonl` | Historical CARE supervision; source dataset terms apply | Included in `annotations/entity/train.jsonl`; see quality notes |
| VQA-RAD raw train/test annotations | `data/VQA_RAD/` | Source dataset terms apply; images obtained separately | Included in `annotations/vqa_rad/`; manifest records checksums |
| SLAKE raw train/test annotations | `data/SLAKE/` | Source dataset terms apply; images obtained separately | Included in `annotations/slake/`; manifest records checksums |
| OmniMedVQA raw train/test annotations | `data/OmniMedVQA/` | Source dataset terms apply; images obtained separately | Included in `annotations/omnimedvqa/`; manifest records checksums |
| VQA-Med-2019 test annotations | `data/ImageCLEF-2019/VQAMed2019Test/` | Source dataset terms apply; images obtained separately | Included in `annotations/vqamed2019/`; manifest records checksums |
| Entity-category mapping | `data/MeCoVQA/entity_category.json` | Derived-artifact review pending | Pending; set `CARE_ENTITY_CATEGORY_PATH` |
| BioClinicalBERT | Hugging Face cache at runtime | MIT; model is not redistributed here | Revision `d5892b39a4adaed74b92212a44081509db72f87b`; URL pending |
| SA-Med2D initialization | `checkpoints/sam-med2d_b.pth` | Not distributed | Not planned for the current release; required only to retrain the CARE segmenter |
| CARE entity proposer | `checkpoints/care-entity-proposal/` | Model terms are separate from the source-code license | [Google Drive](https://drive.google.com/file/d/14JePvr1iP8pjTFoZ4WjCOUUDDfCb10Ud/view?usp=sharing) |
| CARE segmenter | `checkpoints/care-segmenter.pth` | Model terms are separate from the source-code license | [Google Drive](https://drive.google.com/file/d/1gEfSVa-l7nUYKMPMiMPd0bdgvvtPU4RK/view?usp=sharing) |
| CARE EG-VQA 2B | `checkpoints/care-egvqa-2b/` | Model terms are separate from the source-code license | [Google Drive](https://drive.google.com/file/d/131mxTqhOIKMtbrWs6nr7LEq8EziEKu-T/view?usp=sharing) |
| CARE EG-VQA 8B (paper/best) | `checkpoints/care-egvqa-8b/` | Model terms are separate from the source-code license | [Google Drive](https://drive.google.com/file/d/1QX3qtpF3e5423-oI_fs_PZ6u1baPcrRw/view?usp=sharing) |
| EG-VQA SFT 2B/8B | `checkpoints/care-egvqa-sft-{2b,8b}/` | Not distributed | Not planned for the current release; training intermediates only |
| Local clue selector | `checkpoints/care-local-coordinator/` | Not distributed | Not planned for the current release; optional ablation only |

The four released checkpoints are the final entity proposer, segmenter, and 2B
and 8B EG-VQA models. The 8B EG-VQA model is our best-performing version.
BioClinicalBERT remains an external runtime dependency; obtain upstream model
initializations from their official sources under the corresponding terms.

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
Extract the released InternVL archives into their corresponding model directories
and place the segmenter file `last_sam_entity_new_prompt.pth` at
`checkpoints/care-segmenter.pth`. The released InternVL models are already merged.
For locally trained models, either place checkpoints at these locations or override
the corresponding config paths. Merge locally trained DAPO adapters before vLLM
serving as shown in the README. The served model names must match the client configs.

For every dataset artifact, record the source URL, version, split construction, preprocessing command, checksum, and redistribution terms. The presence of a local archive does not grant redistribution rights.
