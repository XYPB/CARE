# Security policy

- Configure credentials only through environment variables such as `OPENAI_API_KEY` and `CARE_API_KEY`.
- Never place W&B, cloud-provider, Hugging Face, or model-service tokens in YAML, shell scripts, notebooks, or logs.
- Run `python scripts/check_release.py` before packaging.
- Load only checkpoints from a trusted source and verify their recorded SHA-256. Pretrained CARE weights are not distributed; see `docs/ARTIFACTS.md` for the expected local layout. Vendored PyTorch loads use `weights_only=True`; do not weaken this restriction to load an untrusted checkpoint.
- `vllm --trust-remote-code` executes model-repository Python code. Pin and review the exact model revision before serving it.
- CARE sends images and questions to an external coordinator only in `coord` mode. Confirm that the selected provider and data-governance policy permit that transfer.

Please report security issues privately to the repository maintainers rather than opening a public issue.
