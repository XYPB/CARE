#!/usr/bin/env python3
from __future__ import annotations

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {".py", ".yaml", ".yml", ".json", ".jsonl", ".toml", ".md", ".txt", ".sh", ".cff"}
FORBIDDEN = {
    "absolute workspace path": re.compile(r"(?<![A-Za-z0-9._-])/(?:home|mnt|data)/[A-Za-z0-9._-]+/"),
    "developer username": re.compile(r"\b(?:xypb|duyx2)\b", re.I),
    "W&B key literal": re.compile(r"WANDB_API_KEY\s*=\s*[^A-Za-z0-9\n]*[A-Za-z0-9_-]{20,}"),
    "OpenAI key literal": re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{16,}"),
    "cloud subscription path": re.compile(r"/subscriptions/[0-9a-f-]{20,}", re.I),
}
UNEXPECTED_SUFFIXES = {".ipynb", ".gif", ".tar", ".gz", ".pth", ".pt", ".ckpt", ".pyc", ".orig", ".rej", ".safetensors", ".bin", ".onnx", ".h5", ".hdf5", ".tgz", ".zip"}
UNEXPECTED_DIRECTORIES = {".git"}
IGNORED_GENERATED_DIRECTORIES = {".pytest_cache", "__pycache__"}


def main() -> int:
    failures: list[str] = []
    for path in ROOT.rglob("*"):
        relative = path.relative_to(ROOT)
        if relative.parts and relative.parts[0] == ".git":
            # A source checkout naturally has root Git metadata. Nested .git
            # directories remain forbidden and are still checked below.
            continue
        if any(part in IGNORED_GENERATED_DIRECTORIES or part.endswith(".egg-info") for part in relative.parts):
            continue
        if path.is_dir() and path.name in UNEXPECTED_DIRECTORIES:
            failures.append(f"unexpected directory: {relative}")
            continue
        if not path.is_file():
            continue
        if path.name.endswith(".review"):
            failures.append(f"unfinished review file: {relative}")
        if path.stat().st_size == 0:
            failures.append(f"empty file: {relative}")
        if path.stat().st_size > 5 * 1024 * 1024:
            failures.append(f"large artifact (>5 MiB): {relative}")
        if path.suffix.lower() in UNEXPECTED_SUFFIXES:
            failures.append(f"unexpected artifact: {relative}")
        if path.suffix.lower() not in TEXT_SUFFIXES and path.name not in {"LICENSE", ".gitignore"}:
            continue
        if path.resolve() == Path(__file__).resolve():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        # The public repository identity is intentional, not a leaked local username.
        text = text.replace("https://github.com/XYPB/CARE", "PUBLIC_REPOSITORY")
        text = text.replace("[XYPB/CARE]", "[PUBLIC_REPOSITORY]")
        for label, pattern in FORBIDDEN.items():
            if pattern.search(text):
                failures.append(f"{label}: {relative}")
    training_text = "\n".join(path.read_text(encoding="utf-8") for path in (ROOT / "configs" / "train").glob("*.yaml"))
    if re.search(r"image.?clef", training_text, re.I):
        failures.append("ImageCLEF leakage in canonical training config")
    if failures:
        print("Release check failed:")
        print("\n".join(f"- {item}" for item in failures))
        return 1
    print("Release check passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
