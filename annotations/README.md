# Prepared CARE annotations

This directory contains the prepared JSONL annotations used as inputs to CARE,
including the exact VQA train/test splits and OmniMedVQA subsets. The eight files
contain 25,677 records. Images, generated masks/crops, and model weights are not
included. Download images from the original dataset providers and keep their
filenames and subdirectories intact.

The JSONL files preserve the source bytes: IDs, questions, answers, evaluation
methods, image paths, and row order have not been rewritten. Sizes, record counts,
unique-image counts, SHA-256 checksums, and runtime destinations are recorded in
[manifest.json](manifest.json). These are prepared annotation snapshots, not a
claim that newly trained models will reproduce the paper's numbers.

## Files and runtime locations

All runtime paths below are relative to the repository's `data/` directory.

| Released JSONL | Records | Install at `data/` + |
|---|---:|---|
| [vqa_rad/train.jsonl](vqa_rad/train.jsonl) | 1,797 | `VQA_RAD/vqa_rad_train.jsonl` |
| [vqa_rad/test.jsonl](vqa_rad/test.jsonl) | 451 | `VQA_RAD/vqa_rad_test.jsonl` |
| [slake/train.jsonl](slake/train.jsonl) | 4,881 | `SLAKE/slake_train.jsonl` |
| [slake/test.jsonl](slake/test.jsonl) | 1,048 | `SLAKE/slake_test.jsonl` |
| [omnimedvqa/train.jsonl](omnimedvqa/train.jsonl) | 4,000 | `OmniMedVQA/QA_information/Open-access/omnimedvqa_train_4k.jsonl` |
| [omnimedvqa/test.jsonl](omnimedvqa/test.jsonl) | 3,000 | `OmniMedVQA/QA_information/Open-access/omnimedvqa_test_3k.jsonl` |
| [vqamed2019/test.jsonl](vqamed2019/test.jsonl) | 500 | `ImageCLEF-2019/VQAMed2019Test/VQAMed2019_Test_Questions_w_Ref_Answers.jsonl` |
| [entity/train.jsonl](entity/train.jsonl) | 10,000 | `processed/entity_train.jsonl` |

VQA-Med-2019 is evaluation only. The entity file is historical synthetic training
supervision; read the quality notes below before using it.

## Download and link the original images

Use the providers' download instructions and applicable dataset terms:

| Dataset | Original source | Image directory expected by CARE |
|---|---|---|
| VQA-RAD | [Official OSF dataset](https://osf.io/89kps/), documented in the [dataset paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC6244189/) | `data/VQA_RAD/VQA_RAD_Image_Folder/` |
| SLAKE | [Official SLAKE download page](https://www.med-vqa.com/slake/) | `data/SLAKE/imgs/` |
| OmniMedVQA | [Official OmniMedVQA repository and dataset link](https://github.com/OpenGVLab/Multi-Modality-Arena/tree/main/MedicalEval) | `data/OmniMedVQA/Images/` |
| VQA-Med-2019 | [Official dataset repository](https://github.com/abachaa/VQA-Med-2019), linked by [ImageCLEF](https://www.imageclef.org/2019/medical/vqa) | `data/ImageCLEF-2019/VQAMed2019Test/VQAMed2019_Test_Images/` |
| Entity supervision | [SA-Med2D-20M dataset](https://huggingface.co/datasets/OpenGVLab/SA-Med2D-20M) from the [SAM-Med2D project](https://github.com/OpenGVLab/SAM-Med2D) | `data/SA-Med2D/raw/MeCoVQA/SAMed2Dv1/images/` |

For example, after downloading and extracting the datasets, run the following
from the CARE repository root. Replace each `/path/to/...` argument with the
absolute path to the indicated image directory on your machine. Create these
links only when the destination does not already exist; an existing directory
with the correct contents can be used directly.

```bash
mkdir -p data/VQA_RAD data/SLAKE data/OmniMedVQA
mkdir -p data/ImageCLEF-2019/VQAMed2019Test

ln -s "/path/to/VQA_RAD Image Folder" data/VQA_RAD/VQA_RAD_Image_Folder
ln -s "/path/to/SLAKE/imgs" data/SLAKE/imgs
ln -s "/path/to/OmniMedVQA/Images" data/OmniMedVQA/Images
ln -s "/path/to/VQAMed2019_Test_Images" \
  data/ImageCLEF-2019/VQAMed2019Test/VQAMed2019_Test_Images
```

For the optional entity-training annotations, link the SA-Med2D-20M `images/`
directory containing the original modality/dataset/slice filenames:

```bash
mkdir -p data/SA-Med2D/raw/MeCoVQA/SAMed2Dv1
ln -s "/path/to/SA-Med2D-20M/images" \
  data/SA-Med2D/raw/MeCoVQA/SAMed2Dv1/images
```

Copying the image directories to the same destinations also works. Do not flatten
OmniMedVQA or SLAKE directories: different subdirectories can contain the same
basename. Preserve spaces and capitalization. The SA-Med2D slice filenames are
required; unsliced original 3D scans are not interchangeable with these 2D images.

## Validate image links and install annotations

The setup script uses only Python's standard library. It verifies the annotation
checksums and counts, checks that **every referenced image file exists at its
exact relative path**, and copies the JSONL files to the runtime locations above.
It does not download images, call model services, or generate training targets.
It refuses to overwrite differing local annotation files; rerunning with identical
files is safe. Image-file existence is checked, not pixel identity or image hashes.

```bash
# Default: all four VQA datasets, with both available splits.
python scripts/prepare_annotations.py --dry-run
python scripts/prepare_annotations.py

# Alternatively, prepare just the datasets you have downloaded.
python scripts/prepare_annotations.py --dataset vqa_rad slake

# Optional: install the historical entity-training snapshot.
python scripts/prepare_annotations.py --dataset entity
```

A custom `--data-root` is supported by the setup script. The canonical CARE configs
use `data/`, so use that location for the commands in the main README, or update
the relevant input and image-root settings consistently.

The legacy JSONL schema contains `id`, `image`, `conversations`, and
`accu_reward_method`. `image` is a string or one-element list. For VQA-RAD, SLAKE,
VQA-Med-2019, and entity supervision, resolve it relative to `data/`. For the two
OmniMedVQA source files, resolve it relative to `data/OmniMedVQA/`:

```text
VQA_RAD/VQA_RAD_Image_Folder/synpic54610.jpg
  -> data/VQA_RAD/VQA_RAD_Image_Folder/synpic54610.jpg
Images/RadImageNet/soft_tissue_fluid/ankle039210.png
  -> data/OmniMedVQA/Images/RadImageNet/soft_tissue_fluid/ankle039210.png
```

The provided OmniMedVQA preparation configs already apply this root distinction.
Do not match images by row order or basename alone.

## Continue with CARE

Once the setup script succeeds, follow the mask-annotation, evidence-building,
and evaluation-normalization commands in the [main README](../README.md#prepare-data).
The final `*_all_views.jsonl` files and their mask/crop images are generated locally
by those commands; historical mask/zoom archives are not needed.

Mask annotation requires a trained entity proposer and CARE segmenter. Download
these components from the [released CARE checkpoints](../README.md#model-checkpoints)
or train them locally.
Installing `entity/train.jsonl` supplies the existing synthetic entity supervision;
`configs/data/entity_synthesis.yaml` is an alternative for generating new supervision
with GPT-4o and SA-Med2D metadata. Segmenter training also needs the upstream
segmentation masks, metadata, and entity-category mapping described in
[docs/ARTIFACTS.md](../docs/ARTIFACTS.md); these eight JSONL files do not supply them.

## Preserved data-quality findings

- SLAKE's one blank training answer is retained. The canonical SLAKE evidence
  builder explicitly reports and skips it, leaving 4,880 answer-bearing inputs.
- The released entity snapshot has 44 rows with more than five actions and 24
  rows without a usable entity prompt. No rows are silently removed or repaired.
  It is historical supervision, not a fully conforming output of the current
  one-to-five entity synthesizer. For a new run requiring that strict contract,
  generate fresh supervision rather than treating the snapshot as cleaned data.
- The supplied VQA splits retain the image overlap documented in
  [docs/DATA.md](../docs/DATA.md). Their train/test IDs and OmniMedVQA subsets are
  preserved; the setup script does not resample or resplit them.

## Attribution and terms

These prepared annotations retain the underlying datasets' attribution and
applicable terms. CARE's source-code license does not relicense the original
dataset annotations or images. Cite CARE and the source datasets you use, and
obtain images through their original providers. No model-weight distribution is
included in this annotation release.
