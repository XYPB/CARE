# Data preparation and contracts

CARE uses UTF-8 JSONL. Paths in generated JSONL files are relative to `image_root` unless they are absolute. `source_image_root` may differ while normalizing or annotating a source archive; the canonical output root is `data/`.

## Released prepared annotations

The prepared source JSONL files are included in [`annotations/`](../annotations/README.md).
Use its original-dataset download links and image-directory mappings, then run
`python scripts/prepare_annotations.py` to validate image paths and install the
VQA annotations. The optional `--dataset entity` installs the historical entity
supervision. Record counts and SHA-256 checksums are in
[`annotations/manifest.json`](../annotations/manifest.json).

This removes the need to obtain the local archives listed below. The historical
mask/zoom annotations are not required: CARE rebuilds its evidence views locally.
Images and pretrained CARE weights are not included.

## Source archive provenance

The following source artifacts supplied the released annotation snapshots and the earlier release audit. These files were used by the retained launchers:

| Purpose | Archive or file | Records |
|---|---|---:|
| Entity proposal RFT train | `medvqa_synth_stage1_roi_prop_rl_tool_call_train.jsonl` | 10,000 |
| VQA-RAD train | `vqa_rad_train.tar.gz` | 1,797 |
| SLAKE train | `slake_train.tar.gz` | 4,881 raw; 4,880 non-empty targets |
| OmniMedVQA train | `omnimedvqa_train_4k.tar.gz` | 4,000 |
| VQA-RAD test | `VQA_RAD/vqa_rad_test.jsonl` | 451 |
| SLAKE test | `SLAKE/slake_test.jsonl` | 1,048 |
| OmniMedVQA test | `OmniMedVQA/QA_information/Open-access/omnimedvqa_test_3k.jsonl` | 3,000 |
| VQA-Med-2019 test | `ImageCLEF-2019/VQAMed2019Test/VQAMed2019_Test_Questions_w_Ref_Answers.jsonl` | 500 |

Processed archives with names such as `*_with_70_conf_rp_mask_filled.tar.gz` and `*_with_70_conf_rp_mask_zoom_in_filled.tar.gz` were inspected for historical row composition, paths, and image-token alignment. The public preparation code rebuilds those clues instead of requiring the processed archives.

The regenerated public data is method-aligned and deliberately does not preserve known defects in the retained builder or its outputs.

The data link is local evidence for this audit, not permission to redistribute the datasets. Follow each source dataset's license and access rules.

## Archived data-quality findings

- SLAKE train row `1623` has an empty answer in both the raw and processed archives. `build_evidence` rejects empty targets by default; the canonical SLAKE config reports and skips this row.
- The retained mask/zoom builder leaked a fallback `<Global>` mode token into later rows. Consequently, all 21,356 final DAPO rows are labeled `<Global>`, including 3,174 rows whose auxiliary image is actually a mask and 3,174 whose auxiliary image is actually a zoom. The public builder derives the token independently for every row and records requested and effective modes separately.
- The released entity snapshot has 44 of 10,000 rows with more than five ground-truth actions (up to nine), and 24 rows without a usable entity prompt. This corrects the earlier summary that grouped all 68 cases as over-five rows. The snapshot is unchanged; public entity synthesis enforces the paper's one-to-five contract for newly generated supervision.
- The supplied source splits inherit image overlap: VQA-RAD has 202 train/test images in common and one exact duplicated image-question-answer example; OmniMedVQA has 19 images in common. CARE does not resplit source datasets, so comparisons with the paper use these supplied splits.
- Full archive-member scans found no absolute or parent-traversal paths, no missing referenced images, no duplicate row IDs within a split, and no prompt/image-count mismatch in the processed final archives.

These findings describe the inspected local artifacts; they are not permission to redistribute them or silently alter benchmark splits.

## Optional: use retained source archives

The public annotation setup above is the normal path. These extraction commands
are for users who already have the original CARE preparation archives.

List an archive before extracting it:

```bash
export ARCHIVE_ROOT=/path/to/care-archives
tar -tzf "$ARCHIVE_ROOT/vqa_rad_train.tar.gz" | sed -n '1,40p'
```

Reject archives that contain absolute paths or `..` path components. Then extract the required raw training archives:

```bash
mkdir -p data data/OmniMedVQA
tar -xzf "$ARCHIVE_ROOT/vqa_rad_train.tar.gz" -C data --no-same-owner --no-same-permissions
tar -xzf "$ARCHIVE_ROOT/slake_train.tar.gz" -C data --no-same-owner --no-same-permissions
tar -xzf "$ARCHIVE_ROOT/omnimedvqa_train_4k.tar.gz" -C data/OmniMedVQA --no-same-owner --no-same-permissions
```

The audited OmniMedVQA raw archives contain `Images/` and `QA_information/` at their root, so they must be extracted into `data/OmniMedVQA/`. Processed OmniMedVQA archives use a different, already-prefixed layout; always list an archive before selecting its extraction directory.

Extract evaluation archives with the same rule:

```bash
tar -xzf "$ARCHIVE_ROOT/vqa_rad_test.tar.gz" -C data --no-same-owner --no-same-permissions
tar -xzf "$ARCHIVE_ROOT/slake_test.tar.gz" -C data --no-same-owner --no-same-permissions
tar -xzf "$ARCHIVE_ROOT/omnimedvqa_test_3k.tar.gz" -C data/OmniMedVQA --no-same-owner --no-same-permissions
tar -xzf "$ARCHIVE_ROOT/VQAMed2019_Test_Questions_w_Ref_Answers.tar.gz" -C data --no-same-owner --no-same-permissions
```

Then convert the legacy evaluation rows to the canonical inference schema. The canonical configs validate every referenced image before writing output:

```bash
care data prepare --config configs/data/normalize_vqa_rad_test.yaml
care data prepare --config configs/data/normalize_slake_test.yaml
care data prepare --config configs/data/normalize_omnimedvqa_test.yaml
care data prepare --config configs/data/normalize_vqamed2019_test.yaml
```

## Canonical VQA input

```json
{"id":"case-1","image":"VQA_RAD/VQA_RAD_Image_Folder/synpic00001.jpg","question":"What abnormality is present?","answer":"pneumonia","split":"train","metadata":{}}
```

`image` may also be a non-empty list. Evidence-building rows require a non-empty `answer`; inference rows may omit it. Legacy `accu_reward_method` is preserved in `metadata` during normalization.

Legacy InternVL rows are accepted too:

```json
{"id":1,"image":"VQA_RAD/VQA_RAD_Image_Folder/synpic00001.jpg","conversations":[{"from":"human","value":"What abnormality is present?"},{"from":"gpt","value":"pneumonia"}],"accu_reward_method":"closed_answer"}
```

## Entity proposal data

Entity synthesis reads SA-Med-20M metadata with `image_path` or `image` and `instance_info[].class_name`. GPT-4o generates a question whose relevant entities are restricted to that list. CARE writes the action contract consumed by the DAPO reward loader.

This example is adapted from the first audited entity-training row. The image is from BraTS2019 through the SA-Med2D layout and contains no patient identifier:

```json
{"id":0,"image":["SA-Med2D/raw/MeCoVQA/SAMed2Dv1/images/mr_flair--BraTS2019--HGG__BraTS19_TCIA02_471_1--y_0110.png"],"conversations":[{"from":"human","value":"<image>\nAre there enhancing, non-enhancing tumors, or edema in the upper right region?"},{"from":"gpt","value":"<action>{\"name\":\"segmentation_tool\",\"arguments\":{\"prompt\":\"tiny size upper right enhancing tumor\"}}</action><action>{\"name\":\"segmentation_tool\",\"arguments\":{\"prompt\":\"very tiny size upper right non enhancing tumor\"}}</action><action>{\"name\":\"segmentation_tool\",\"arguments\":{\"prompt\":\"tiny size right edema\"}}</action>"}],"accu_reward_method":"yes_no"}
```

The loader accepts either a string or a one-element list for `image`. The reward extracts ground-truth entity prompts from the assistant's `<action>` values. Entity-model outputs use `<think>...</think><answer>[SIZE, POSITION, NAME],...</answer>`; only `NAME` enters the semantic matching reward.

## Add masks to raw VQA rows

`annotate_masks` calls the entity endpoint, runs language-conditioned SA-Med2D, and writes:

```json
{"id":"case-1","image":"VQA_RAD/VQA_RAD_Image_Folder/synpic00001.jpg","question":"What abnormality is present?","answer":"pneumonia","entities":["left lung"],"masks":[{"entity":"left lung","path":"processed/masks/vqa_rad/synpic00001-left-lung.png","confidence":91.3}]}
```

The confidence is the normalized complement of mean binary entropy over pixels whose predicted foreground probability exceeds 0.4. An empty foreground receives confidence 0. The canonical filter threshold is 70 percent.

## Build the three evidence views

By default, `build_evidence` creates three rows per answer-bearing VQA example. `evidence_modes` can request a validated subset when reproducing an ablation:

- `global`: original image plus an all-ones mask.
- `mask`: original image plus each retained binary mask.
- `zoom`: original image plus crops around each retained mask, padded by 10 percent.

If no mask reaches 70 percent, a requested mask or zoom row becomes an explicit global row with the all-ones mask. Both the requested mode and effective mode are stored in metadata.

A generated mask row uses the corrected public format below. Unlike the retained archives, its mode token always describes the actual auxiliary evidence:

```json
{"id":"case-1-mask","image":["VQA_RAD/VQA_RAD_Image_Folder/synpic00001.jpg","processed/evidence/case-1/mask-0.png"],"conversations":[{"from":"human","value":"<image>\nClue Mode: <Mask>\n<image> (instance: left lung, confidence: 91.30%)\nQuestion: What abnormality is present?"},{"from":"gpt","value":"pneumonia"}],"metadata":{"source_id":"case-1","evidence_mode":"mask","effective_evidence_mode":"mask"}}
```

Canonical SFT targets are answer-only, matching the retained `*_sft_ans_only.jsonl` target style. Add a `client` block to a build config only if tagged reasoning targets are intentionally being synthesized. DAPO later teaches `<think>` and `<answer>` output using the same method-aligned three-view rows.

The public SFT metadata repeats VQA-RAD twice, matching the original InternVL sampling weight. DAPO reads each of the three per-dataset files once. These consolidated all-view files are a corrected release contract, not byte-identical reconstructions of the six retained mask/zoom files.

## Train and evaluation boundary

OmniMedVQA, SLAKE, and VQA-RAD are the in-domain training datasets. VQA-Med-2019 is out-of-domain evaluation only. Do not add ImageCLEF or VQA-Med-2019 rows to canonical training configs. CARE preserves the supplied source splits, including the audited image overlap, so published-result comparisons remain on the same benchmark protocol.
