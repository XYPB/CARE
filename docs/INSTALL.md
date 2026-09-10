# Installation matrix

| Task | Requirements | Paper hardware |
|---|---|---|
| EG-VQA SFT and segmenter | `envs/sft-segmentation.txt` | 4× A100-80GB for SFT; 1× A100-80GB for segmentation |
| Entity and EG-VQA DAPO | `envs/rl.txt` | 4× A100-80GB |
| CARE inference/evaluation | `envs/inference-evaluation.txt` | GPU allocation depends on 2B/8B selection |

## Conda setup for WSL

Use separate conda environments. The pinned PyTorch/vLLM/training stacks are intentionally not mutually compatible.

If `conda` is not already initialized in the shell, load it first. For the local WSL installation used here, conda is available at `~/miniconda3`:

```bash
source ~/miniconda3/etc/profile.d/conda.sh
```

Install CARE itself in editable mode from this directory so the CLI and vendored trainers are available. The `conda-forge --override-channels` form avoids modifying or accepting Terms of Service for Anaconda's default channels on machines where those terms have not been accepted.

```bash
conda create -y -n care-core -c conda-forge --override-channels python=3.11 pip
conda activate care-core
python -m pip install --upgrade pip
python -m pip install -e ".[test]"
pytest -q -s
care --help
```

## Task-specific environments

The training environments need compilers because `flash-attn` and some trainer dependencies may build locally. Use Linux temp space under WSL; building from the Windows-mounted temp directory is much slower.

Inference and evaluation:

```bash
conda create -y -n care-infer -c conda-forge --override-channels python=3.11 pip gcc_linux-64 gxx_linux-64
conda activate care-infer
python -m pip install --upgrade pip
python -m pip install -e .
python -m pip install -r envs/inference-evaluation.txt
```

SFT and segmentation:

```bash
conda create -y -n care-sft -c conda-forge --override-channels python=3.11 pip gcc_linux-64 gxx_linux-64 cuda-nvcc=12.4
conda activate care-sft
python -m pip install --upgrade pip packaging ninja
python -m pip install -e .
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu124 torch==2.6.0 torchvision==0.21.0
TMPDIR=/tmp CUDA_HOME="$CONDA_PREFIX" MAX_JOBS=1 python -m pip install --no-build-isolation -r envs/sft-segmentation.txt
conda install -y -c conda-forge --override-channels decord=0.6.0
```

RL/DAPO:

```bash
conda create -y -n care-rl -c conda-forge --override-channels python=3.11 pip gcc_linux-64 gxx_linux-64 cuda-nvcc=12.4
conda activate care-rl
python -m pip install --upgrade pip packaging ninja
python -m pip install -e .
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu124 torch==2.5.1 torchvision==0.20.1
grep -v '^flash-attn==' envs/rl.txt > /tmp/care-rl-no-flash.txt
TMPDIR=/tmp CUDA_HOME="$CONDA_PREFIX" MAX_JOBS=1 python -m pip install --no-build-isolation -r /tmp/care-rl-no-flash.txt
TMPDIR=/tmp CUDA_HOME="$CONDA_PREFIX" MAX_JOBS=1 python -m pip install --no-cache-dir --no-build-isolation flash-attn==2.7.4.post1
```

Install the CUDA-specific PyTorch wheels appropriate for the host before installing a training environment file. The examples above use CUDA 12.4 wheels for the paper-pinned A100-era stacks. FlashAttention is optional for dry runs but required by the canonical GPU training commands and must be installed after PyTorch is importable. W&B is installed in training environments but remains disabled unless `logging.wandb: true` is set and `WANDB_API_KEY` is present.

## RTX 50 / Blackwell local override

RTX 50-series GPUs report compute capability `sm_120`. The paper-pinned Torch 2.5/2.6/2.7 default wheels may install but fail at runtime with `no kernel image is available for execution on the device`. On this WSL host, the working local override is CUDA 12.8 PyTorch plus CUDA 12.8 `nvcc` for rebuilt FlashAttention.

Inference override:

```bash
conda activate care-infer
python -m pip install --force-reinstall --index-url https://download.pytorch.org/whl/cu128 torch==2.7.0+cu128 torchvision==0.22.0+cu128 torchaudio==2.7.0+cu128
python -m pip install --no-deps --force-reinstall numpy==2.1.2 Pillow==11.0.0
```

SFT override:

```bash
conda activate care-sft
conda install -y -c conda-forge --override-channels cuda-nvcc=12.8 decord=0.6.0
python -m pip uninstall -y flash-attn
python -m pip install --force-reinstall --index-url https://download.pytorch.org/whl/cu128 torch==2.7.0+cu128 torchvision==0.22.0+cu128
python -m pip install --no-deps --force-reinstall Pillow==10.4.0 packaging==24.2 ninja==1.11.1.3 fsspec==2024.9.0 bitsandbytes==0.49.2
TMPDIR=/tmp CUDA_HOME="$CONDA_PREFIX" MAX_JOBS=1 TORCH_CUDA_ARCH_LIST="12.0" python -m pip install --no-cache-dir --no-build-isolation flash-attn==2.7.4.post1
```

RL override:

```bash
conda activate care-rl
conda install -y -c conda-forge --override-channels cuda-nvcc=12.8
python -m pip uninstall -y flash-attn
python -m pip install --force-reinstall --index-url https://download.pytorch.org/whl/cu128 torch==2.7.0+cu128 torchvision==0.22.0+cu128
python -m pip install --no-deps --force-reinstall numpy==1.26.4 Pillow==11.0.0 packaging==24.2 ninja==1.11.1.3 fsspec==2024.9.0
TMPDIR=/tmp CUDA_HOME="$CONDA_PREFIX" MAX_JOBS=1 TORCH_CUDA_ARCH_LIST="12.0" python -m pip install --no-cache-dir --no-build-isolation flash-attn==2.7.4.post1
```

Verify each environment:

```bash
python -m pip check
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.ones(1, device="cuda").item())'
```

For segmentation training, point `CARE_ENTITY_CATEGORY_PATH` to the released entity-category JSON when it becomes available. Without it, raw SA-Med2D class labels are retained.

