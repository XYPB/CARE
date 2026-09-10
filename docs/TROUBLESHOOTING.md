# Troubleshooting

- **Global batch mismatch:** adjust `per_device_batch_size` and `gradient_accumulation_steps`; do not silently change the global batch of 64.
- **CUDA out of memory:** lower per-device batch and increase accumulation by the same factor.
- **No mask passes 70%:** traces record an explicit fallback and the VQA call uses the original image plus an all-ones global mask.
- **Missing API key:** set the environment variable named by `api_key_env`; do not edit the YAML with a secret.
- **Missing artifacts:** the Git repository does not contain datasets or checkpoints. Consult `ARTIFACTS.md`.
- **InternVL import failure:** install in editable mode and use the task-specific environment.
- **No conda command on WSL:** load the existing installation first, for example `source ~/miniconda3/etc/profile.d/conda.sh`, then rerun the install commands.
- **Conda default-channel Terms of Service error:** use the documented `-c conda-forge --override-channels` commands, or explicitly accept the Anaconda channel terms yourself before using the default channels.
- **Pytest capture `FileNotFoundError` under WSL:** rerun the smoke tests with `pytest -q -s` to disable pytest capture.
- **`flash-attn` build failure:** install the pinned PyTorch wheel first, then install the environment with `python -m pip install --no-build-isolation -r ...`. On memory-constrained WSL hosts, retry with `MAX_JOBS=1`.
- **`gcc` missing while building `stringzilla` or another package:** create task environments with `gcc_linux-64 gxx_linux-64` from conda-forge.
- **Slow or stuck source builds on WSL:** set `TMPDIR=/tmp`; avoid building under the Windows-mounted temp directory.
- **`cosine-annealing-warmup` is unavailable on PyPI:** CARE vendors the required `CosineAnnealingWarmupRestarts` scheduler as `cosine_annealing_warmup`.
- **`decord 0.6.0 is not supported on this platform`:** install `decord=0.6.0` from conda-forge in `care-sft` instead of relying on the pip wheel.
- **RTX 50 / `sm_120` gives `no kernel image is available`:** use the CUDA 12.8 PyTorch override in `INSTALL.md`; the paper-pinned CUDA 12.4/12.6 wheels do not support this GPU generation.
- **bitsandbytes has no `libbitsandbytes_cuda128.so`:** for the RTX 50 local override, use `bitsandbytes==0.49.2` in `care-sft`.
- **vLLM/PyTorch version conflict:** `envs/inference-evaluation.txt` pins `vllm==0.9.1` with the matching PyTorch 2.7 generation. Do not reuse the SFT or RL environment for inference.
- **ImageCLEF appears in training:** stop. ImageCLEF is OOD evaluation-only and must not occur in canonical training data.


- **A long `annotate_masks`, `entity_synthesis`, or `infer` run aborts near the end:** these stages write their JSONL output only after the full loop completes, so a single malformed model response, JSON parse error, or exhausted retry fails the whole operation and discards completed work. Rerun the stage; to bound cost, split the input JSONL into shards and run them separately.
- **Relative image path is missing:** set `image_root` to the directory that contains `VQA_RAD/`, `SLAKE/`, or `OmniMedVQA/`.
- **vLLM cannot load a DAPO output:** DAPO writes a PEFT adapter. Merge it with `scripts/merge_lora.py` and the exact base or SFT checkpoint first.
- **Local endpoint rejects the request:** set the same `CARE_API_KEY` value in the vLLM `--api-key` option and the client environment.
