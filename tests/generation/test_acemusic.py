import os
import sys

import numpy as np
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))

# Runs only where acemusic is installed (requirements-acemusic.txt).
pytest.importorskip("acemusic")

import soundfile as sf

from madlibs.generation.acemusic import ACEMusic


class FakePipeline:
    """Stands in for acemusic's Pipeline, recording each song's options."""

    def __init__(self, fail=False):
        self.fail = fail
        self.options = []

    def run(self, session):
        self.options.append(session.options)
        if self.fail:
            session.emit("error", message="out of memory")
            session.status = "failed"
            return
        session.append(0, np.full((12000, 2), 0.25, dtype=np.float32))
        session.state = {"plan": "<think>\nbpm: 120\n</think>"}
        session.status = "complete"


def _generator(fail=False, **kwargs):
    generator = ACEMusic(checkpoint_dir="unused", device="cpu", **kwargs)
    generator._pipeline = FakePipeline(fail)
    return generator


def test_blank_prompts_get_the_blank_caption_and_fresh_seeds(tmp_path):
    # prompt_strategy=blank writes a single space per line.
    generator = _generator()
    path = generator.generate_one(prompt=" ", save_path=str(tmp_path / "a"))
    generator.generate_one(prompt=" ", save_path=str(tmp_path / "b"))
    first, second = generator._pipeline.options
    assert first["caption"] == second["caption"] == "NO USER INPUT"
    assert first["seed"] != second["seed"]
    assert first["lyrics"] == "" and first["duration"] == 90 and not first["abc"]

    assert path == os.path.join(tmp_path, "a", "output.wav")
    audio, sample_rate = sf.read(path)
    assert sample_rate == 48000 and audio.shape == (12000, 2)
    assert np.abs(audio).max() == pytest.approx(10 ** (-1 / 20), abs=1e-3)
    assert (
        (tmp_path / "a" / "plan.txt").read_text(encoding="utf-8").startswith("<think>")
    )


def test_prompts_are_the_caption(tmp_path):
    generator = _generator(params={"duration": 30, "abc": True})
    generator.generate_one(prompt="disco funk", save_path=str(tmp_path))
    (options,) = generator._pipeline.options
    assert options["caption"] == "disco funk"
    assert options["duration"] == 30 and options["abc"] and options["fixed_window"]


def test_failed_songs_raise(tmp_path):
    with pytest.raises(RuntimeError, match="failed: out of memory"):
        _generator(fail=True).generate_one(prompt="disco funk", save_path=str(tmp_path))
