import math

from care.parsing import has_required_format, parse_entities, parse_reasoned_answer
from care.rewards import answer_reward, cot_length_reward, count_reward, entity_reward, repetition_reward


def embedding(value: str):
    table = {"lung": (1.0, 0.0), "pulmonary organ": (0.9, 0.1), "heart": (0.0, 1.0)}
    return table[value]


def test_parsing_and_format():
    text = "<think>inspect chest</think><answer>[lung], [heart]</answer>"
    assert parse_reasoned_answer(text) == ("inspect chest", "[lung], [heart]")
    assert parse_entities(text) == ["lung", "heart"]
    assert parse_entities("<think>x</think><answer>[small size, upper left, left lung]</answer>") == ["left lung"]
    assert parse_entities("<think>x</think><answer>[left lung]</answer>") == ["left lung"]
    assert has_required_format(text)
    assert not has_required_format("answer: lung")


def test_entity_reward_components():
    completion = "<think>x</think><answer>[pulmonary organ]</answer>"
    score = entity_reward(completion, ["lung"], embedding)
    assert score > 3.9
    assert count_reward([]) == 0
    assert repetition_reward(["lung", "LUNG"]) == 0.5


def test_answer_and_length_rewards():
    assert answer_reward("<think>x</think><answer>Pneumonia.</answer>", "pneumonia") == 1
    assert answer_reward("malformed", "pneumonia") == 0
    assert math.isclose(cot_length_reward("<think>one two</think><answer>x</answer>", cap=4), 0.25)
