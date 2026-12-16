import os
import sys

import numpy as np
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))

# Runs only where magenta-rt[jax] is installed (requirements-magentart.txt).
pytest.importorskip("magenta_rt.jax.system")

import jax
from magenta_rt import audio
from magenta_rt.config import MUSICCOCA, ROLE

from madlibs.generation.magentart import MagentaRT


class FakeSystem:
    """Stands in for MagentaRTSystem, recording what generate() is given."""

    _params = None

    def __init__(self):
        self.conditionings = []
        self.states = []

    def embed_style(self, prompt, use_mapper, seed):
        return np.ones(768, dtype=np.float32)

    def tokenize_style(self, embedding):
        return np.arange(12)

    def generate(self, conditioning, frames, state):
        self.conditionings.append(dict(conditioning))
        self.states.append(state)
        samples = np.full((frames * 1920, 2), 0.25, dtype=np.float32)
        return audio.Waveform(samples, sample_rate=48000), state


def _generator(**kwargs):
    generator = MagentaRT(magenta_home="unused", device="cpu", **kwargs)
    generator._system = FakeSystem()
    # The state handed to generate() is just the sampling key.
    generator._init_state = lambda params, key: key
    generator._jax_device = jax.devices("cpu")[0]
    return generator


def test_mrt3_masks_input_audio_and_fine_style_levels(tmp_path):
    generator = _generator(role="bass", duration=0.4)
    path = generator.generate_one(prompt="disco funk", save_path=str(tmp_path))

    # No input-audio tokens, so generate() leaves that input masked.
    assert generator._system.conditionings == [
        {MUSICCOCA.key: [0, 1, 2, 3, 4, 5] + [-1] * 6, ROLE.key: [0]}
    ]
    assert path == os.path.join(tmp_path, "output.wav")
    clip = audio.Waveform.from_file(path)
    assert clip.num_samples == 10 * 1920
    assert clip.peak_amplitude == pytest.approx(10 ** (-1 / 20), abs=1e-3)


def test_blank_prompts_need_use_prompt_false_and_get_fresh_seeds(tmp_path):
    # prompt_strategy=blank writes a single space per line.
    with pytest.raises(ValueError, match="use_prompt=false"):
        _generator().generate_one(prompt=" ", save_path=str(tmp_path))

    generator = _generator(use_prompt=False, duration=0.04)
    generator.generate_one(prompt="", save_path=str(tmp_path / "a"))
    generator.generate_one(prompt="", save_path=str(tmp_path / "b"))
    assert generator._system.conditionings == [{}, {}]
    first, second = generator._system.states
    assert not np.array_equal(first, second)


def test_rejects_settings_the_model_does_not_take():
    mrt2_scales = {"musiccoca": 3.0, "notes": 1.0, "drums": 1.0}
    MagentaRT(
        magenta_home="unused", size="mrt2_base", cfg_scales=mrt2_scales, device="cpu"
    )

    # The default cfg_scales are MRT3's.
    with pytest.raises(ValueError, match="drums"):
        MagentaRT(magenta_home="unused", size="mrt2_base", device="cpu")
    with pytest.raises(ValueError, match="no role input"):
        MagentaRT(
            magenta_home="unused",
            size="mrt2_base",
            cfg_scales=mrt2_scales,
            role="bass",
            device="cpu",
        )
    with pytest.raises(ValueError, match="role must be one of"):
        MagentaRT(magenta_home="unused", role="vocals", device="cpu")


def test_missing_checkpoint_names_the_download_command(tmp_path):
    generator = MagentaRT(magenta_home=str(tmp_path), device="cpu")
    with pytest.raises(FileNotFoundError, match="download mrt3_base --a2a"):
        generator._ensure_model()
