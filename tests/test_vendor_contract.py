from pathlib import Path

from care.config import load_config
from care.training import build_training_command


ROOT = Path(__file__).resolve().parents[1]


def test_entity_reward_alias_is_registered():
    config = load_config(ROOT / "configs" / "train" / "entity_dapo.yaml")
    command = build_training_command(config)
    rewards = command[command.index("--reward_funcs") + 1 : command.index("--lr_scheduler_type")]
    assert rewards == ["sentence_similarity_entity", "format", "length", "repetition"]
    module = (ROOT / "third_party" / "open_r1" / "open_r1" / "vlm_modules" / "internvl_module.py").read_text(encoding="utf-8")
    assert 'elif func == "sentence_similarity_entity"' in module
    assert "sentenceSimilarityReward(segment_wise=False)" in module


def test_vendor_optimal_matching_uses_paper_denominator():
    module = (ROOT / "third_party" / "open_r1" / "open_r1" / "vlm_modules" / "internvl_module.py").read_text(encoding="utf-8")
    assert "total_similarity / min(M, N)" in module
    assert "total_similarity / max(M, N)" not in module


def test_vendor_count_reward_matches_equation_two():
    module = (ROOT / "third_party" / "open_r1" / "open_r1" / "vlm_modules" / "internvl_module.py").read_text(encoding="utf-8")
    assert "Equation 2 gives no count reward above five proposals" in module


def test_long_length_cap_is_wired_to_trainer():
    config = load_config(ROOT / "configs" / "train" / "egvqa_dapo_2b.yaml")
    command = build_training_command(config)
    assert command[command.index("--cot_length_cap") + 1] == "200"
    trainer = (ROOT / "third_party" / "open_r1" / "open_r1" / "grpo_jsonl.py").read_text(encoding="utf-8")
    assert "len(content) / COT_LENGTH_CAP" in trainer


def test_inference_can_locate_vendored_segmenter():
    backend = (ROOT / "src" / "care" / "backends.py").read_text(encoding="utf-8")
    assert '"third_party" / "sa_med2d"' in backend
