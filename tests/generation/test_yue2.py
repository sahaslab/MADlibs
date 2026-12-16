import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))

# Runs only where yue2-infer is installed (requirements-yue2.txt).
pytest.importorskip("yue2")

import soundfile as sf

from madlibs.generation.yue2 import YuE2

# On sys.path once madlibs.generation.yue2 is imported.
from abc_tools import parse_abc

# A score YuE2-3B planned for a madlibs_pcfg prompt: the melody is in Vocal.
with open(
    os.path.join(os.path.dirname(__file__), "yue2_score.abc"), encoding="utf-8"
) as file_obj:
    SCORE = file_obj.read()


class FakePipeline:
    """Stands in for YuE2Pipeline, recording what plan() and each call get."""

    def __init__(self, plans=None):
        # (abc, truncated) for each plan() call; by default, SCORE every time.
        self.plans = None if plans is None else list(plans)
        self.plan_calls = []
        self.calls = []

    def plan(self, **kwargs):
        self.plan_calls.append(kwargs)
        abc, truncated = (SCORE, False) if self.plans is None else self.plans.pop(0)
        return SimpleNamespace(abc=abc, truncated=truncated)

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        tokens = kwargs["semantic_sampling"]["max_tokens"]
        audio = np.full((tokens * 1920, 2), 0.25, dtype=np.float32)
        # Given no score, YuE2 plans its own.
        abc = SCORE if kwargs["abc"] is None else kwargs["abc"]
        return SimpleNamespace(audio=audio, sample_rate=48000, abc=abc)


def _generator(plans=None, **kwargs):
    generator = YuE2(checkpoint_dir="unused", device="cpu", **kwargs)
    generator._pipeline = FakePipeline(plans)
    return generator


def test_instrumental_clips_move_the_vocal_melody_to_ins(tmp_path):
    generator = _generator(duration=0.4, semantic_sampling={"temperature": 0.9})
    path = generator.generate_one(prompt="disco funk", save_path=str(tmp_path))

    (plan,) = generator._pipeline.plan_calls
    (call,) = generator._pipeline.calls
    assert plan["style"] == call["style"] == "disco funk"
    assert plan["lyrics"] == call["lyrics"] == ""
    assert plan["cot"] == call["cot"] == "full"
    # The song reuses the plan's seed, as in YuE2's instrumental workflow.
    assert plan["seed"] == call["seed"]

    # Every note of the planned score is now in Ins, and the chords stay.
    before, after = parse_abc(SCORE), parse_abc(call["abc"])
    assert before.voices["Vocal"].notes
    assert after.voices["Vocal"].notes == []
    assert len(after.voices["Ins"].notes) == len(before.voices["Vocal"].notes) + len(
        before.voices["Ins"].notes
    )
    assert after.voices["Vocal"].chords
    assert (tmp_path / "score.abc").read_text(encoding="utf-8") == call["abc"]

    assert call["semantic_sampling"] == {
        "temperature": 0.9,
        "min_tokens": 10,
        "max_tokens": 10,
    }
    assert path == os.path.join(tmp_path, "output.wav")
    audio, sample_rate = sf.read(path)
    assert sample_rate == 48000 and audio.shape == (10 * 1920, 2)
    assert np.abs(audio).max() == pytest.approx(10 ** (-1 / 20), abs=1e-3)


def test_unusable_scores_are_planned_again(tmp_path):
    # A truncated score, then one that isn't valid ABC, then a good one.
    generator = _generator(
        plans=[(SCORE, True), ("X:1\nT:\n", False), (SCORE, False)], duration=0.04
    )
    generator.generate_one(prompt="disco funk", save_path=str(tmp_path))
    seeds = [plan["seed"] for plan in generator._pipeline.plan_calls]
    assert len(set(seeds)) == 3
    (call,) = generator._pipeline.calls
    assert call["seed"] == seeds[-1]

    generator = _generator(plans=[(SCORE, True)] * 3, duration=0.04)
    with pytest.raises(RuntimeError, match="in 3 tries"):
        generator.generate_one(prompt="disco funk", save_path=str(tmp_path))
    assert generator._pipeline.calls == []


def test_blank_prompts_leave_the_style_empty_and_get_fresh_seeds(tmp_path):
    # prompt_strategy=blank writes a single space per line.
    generator = _generator(duration=0.04)
    generator.generate_one(prompt=" ", save_path=str(tmp_path / "a"))
    generator.generate_one(prompt=" ", save_path=str(tmp_path / "b"))
    first, second = generator._pipeline.calls
    assert first["style"] == second["style"] == ""
    assert first["seed"] != second["seed"]


def test_singing_clips_let_yue2_plan_its_own_score(tmp_path):
    generator = _generator(instrumental=False, lyrics="[Verse]\nla la", duration=0.04)
    generator.generate_one(prompt="disco funk", save_path=str(tmp_path))
    assert generator._pipeline.plan_calls == []
    (call,) = generator._pipeline.calls
    assert call["abc"] is None
    assert call["lyrics"] == "[Verse]\nla la"
    assert (tmp_path / "score.abc").read_text(encoding="utf-8") == SCORE


def test_rejects_settings_yue2_does_not_take():
    with pytest.raises(ValueError, match="cot must be one of"):
        YuE2(checkpoint_dir="unused", cot="none", device="cpu")
    with pytest.raises(ValueError, match="cot must be full or melody"):
        YuE2(checkpoint_dir="unused", cot="off", device="cpu")
    with pytest.raises(ValueError, match="take no lyrics"):
        YuE2(checkpoint_dir="unused", lyrics="la la", device="cpu")
    with pytest.raises(ValueError, match="duration must be between"):
        YuE2(checkpoint_dir="unused", duration=1000, device="cpu")
    with pytest.raises(ValueError, match="duration sets"):
        YuE2(
            checkpoint_dir="unused",
            semantic_sampling={"max_tokens": 100},
            device="cpu",
        )
    # With duration null, YuE2's own token limits apply.
    YuE2(
        checkpoint_dir="unused",
        duration=None,
        semantic_sampling={"max_tokens": 100},
        device="cpu",
    )
    # Without the instrumental step, YuE2 can skip the score.
    YuE2(checkpoint_dir="unused", instrumental=False, cot="off", device="cpu")
