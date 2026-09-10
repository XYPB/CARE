from pathlib import Path

import pytest

from care.config import ConfigError, load_config
from care.training import build_training_command


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["entity_dapo", "segmenter", "egvqa_sft_2b", "egvqa_sft_8b", "egvqa_dapo_2b", "egvqa_dapo_8b"])
def test_canonical_training_configs_build(name):
    config = load_config(ROOT / "configs" / "train" / f"{name}.yaml")
    command = build_training_command(config)
    assert command
    if "dapo" in name:
        assert "--use_dapo" in command
        assert command[command.index("--beta") + 1] == "0.0"
        assert command[command.index("--epsilon_high") + 1] == "0.28"


def test_global_batch_is_enforced():
    config = load_config(ROOT / "configs" / "train" / "entity_dapo.yaml", ["training.global_batch_size=63"])
    with pytest.raises(ConfigError, match="Global batch mismatch"):
        build_training_command(config)


def test_no_imageclef_in_training_configs():
    text = "\n".join(path.read_text(encoding="utf-8").casefold() for path in (ROOT / "configs" / "train").glob("*.yaml"))
    assert "imageclef" not in text and "image_clef" not in text

