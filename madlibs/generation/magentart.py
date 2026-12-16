import os
import random
import jax
import jax.numpy as jnp
from magenta_rt import paths
from magenta_rt.config import (
    INPUT_SPECTROSTREAM,
    MUSICCOCA,
    ROLE,
    ROLE_NAMES,
    SPECTROSTREAM,
)
from magenta_rt.jax.model import get_model_class
from magenta_rt.jax.system import MagentaRTSystem
from madlibs.generation.base import MusicGenerator
from typing import Any


class MagentaRT(MusicGenerator):
    def __init__(
        self,
        magenta_home: str,
        size: str = "mrt3_base",
        duration: float = 10.0,
        temperature: float = 1.0,
        top_k: int = 30,
        cfg_scales: dict[str, float] | None = None,
        role: str | None = None,
        style_rvq_levels: int | None = 6,
        use_mapper: bool = True,
        mapper_seed: int = 0,
        peak_db: float | None = -1.0,
        use_prompt: bool = True,
        num_workers: int = 1,
        device: str = "cuda",
        **base_kwargs: Any,
    ):
        super().__init__(num_workers=num_workers, device=device, **base_kwargs)
        self.magenta_home = magenta_home
        self.size = size
        self.duration = duration
        self.temperature = temperature
        self.top_k = top_k
        if cfg_scales is None:
            # The MRT3 model card's recommended starting point.
            self.cfg_scales = {"musiccoca": 1.4, "audio": 0.6, "role": 3.6}
        else:
            self.cfg_scales = dict(cfg_scales)
        self.role = role
        self.style_rvq_levels = style_rvq_levels
        self.use_mapper = use_mapper
        self.mapper_seed = mapper_seed
        self.peak_db = peak_db
        self.use_prompt = use_prompt

        # Checked now, so a bad config fails before the model loads. magenta_rt
        # would instead use a CFG scale of 3.0 for any it isn't given, and
        # ignore inputs the model doesn't have, such as a role for MRT2.
        inputs = get_model_class(size)().input_configs
        needed = sorted(key for cfg in inputs for key in cfg.cfg_scale_keys or ())
        if sorted(self.cfg_scales) != needed:
            raise ValueError(
                f"{size} takes cfg_scales for {needed}, got {sorted(self.cfg_scales)}."
            )
        # Only the audio-to-audio model (MRT3) has input-audio and role inputs.
        self._is_a2a = any(cfg.key == INPUT_SPECTROSTREAM.key for cfg in inputs)
        if role is not None and not self._is_a2a:
            raise ValueError(f"{size} has no role input; set role to null.")
        if role is not None and role not in ROLE_NAMES:
            raise ValueError(f"role must be one of {ROLE_NAMES} or null, got {role!r}.")

        if num_workers > 1:
            # JAX preallocates 75% of the GPU per process, so a second worker
            # would OOM. Split it instead; spawned workers inherit this.
            os.environ.setdefault(
                "XLA_PYTHON_CLIENT_MEM_FRACTION", f"{0.9 / num_workers:.2f}"
            )

        self._system = None
        self._init_state = None
        self._jax_device = None

    def _get_init_kwargs(self) -> dict[str, Any]:
        return {
            "magenta_home": self.magenta_home,
            "size": self.size,
            "duration": self.duration,
            "temperature": self.temperature,
            "top_k": self.top_k,
            "cfg_scales": self.cfg_scales,
            "role": self.role,
            "style_rvq_levels": self.style_rvq_levels,
            "use_mapper": self.use_mapper,
            "mapper_seed": self.mapper_seed,
            "peak_db": self.peak_db,
            "use_prompt": self.use_prompt,
            **self._base_init_kwargs(),
        }

    def _generate_audio(self, prompt: str, save_path: str) -> str:
        if self.use_prompt and not prompt.strip():
            raise ValueError(
                "MagentaRT is prompt-conditioned, but no prompt was provided. "
                "Set generator.use_prompt=false to generate without one."
            )
        self._ensure_model()
        assert self._system is not None and self._init_state is not None

        # A fresh seed per clip, so repeated prompts (prompt_strategy=blank)
        # still give different clips.
        seed = random.randrange(2**31)
        with jax.default_device(self._jax_device):
            # Inputs left out of the conditioning stay masked. For MRT3, an
            # accompaniment model, that includes the input track: there is none
            # here, which magenta_rt's A2A wrapper also supports (frames but no
            # input_audio).
            conditioning = {}
            if self.use_prompt:
                # The mapper noise stays fixed, as in magenta_rt's own apps, so
                # a prompt maps to one style embedding and the seed only drives
                # token sampling.
                style = self._system.embed_style(
                    prompt, use_mapper=self.use_mapper, seed=self.mapper_seed
                )
                tokens = self._system.tokenize_style(style).tolist()
                if self.style_rvq_levels is not None:
                    # Masks the finer style levels, as magenta_rt's MRT3
                    # wrapper does by default.
                    tokens[self.style_rvq_levels :] = [-1] * (
                        len(tokens) - self.style_rvq_levels
                    )
                conditioning[MUSICCOCA.key] = tokens
            if self.role is not None:
                conditioning[ROLE.key] = [ROLE_NAMES.index(self.role)]
            state = self._init_state(self._system._params, jax.random.PRNGKey(seed))
            waveform, _ = self._system.generate(
                conditioning=conditioning,
                frames=round(self.duration * SPECTROSTREAM.frame_rate),
                state=state,
            )

        if self.peak_db is not None:
            # The same peak normalization ACE-Step applies by default. It is a
            # pure gain change, but the RMS-std and longest-silence analyses
            # depend on level, so it changes their values.
            peak = waveform.peak_amplitude
            if peak > 1e-6:
                waveform = waveform.apply_gain(10 ** (self.peak_db / 20) / peak)

        audio_path = os.path.join(save_path, "output.wav")
        waveform.write(audio_path)
        return audio_path

    def _ensure_model(self) -> None:
        if self._system is not None:
            return

        checkpoint = os.path.join(
            self.magenta_home, "checkpoints", f"{self.size}.safetensors"
        )
        if not os.path.isfile(checkpoint):
            # MRT3's checkpoints live in a separate Hugging Face repo, which
            # magenta_rt's CLI reaches with --a2a.
            a2a = " --a2a" if self._is_a2a else ""
            raise FileNotFoundError(
                f"No Magenta RT checkpoint at {checkpoint}. Download it with "
                f"`mrt checkpoints download {self.size}{a2a} "
                f"--download-path {self.magenta_home}`."
            )
        # magenta_rt resolves checkpoints/ and resources/ under this directory.
        paths.set_magenta_home(self.magenta_home)

        platform = "gpu" if self.device.type == "cuda" else "cpu"
        self._jax_device = jax.devices(platform)[self.device.index or 0]
        with jax.default_device(self._jax_device):
            system = MagentaRTSystem(
                size=self.size,
                temperature=self.temperature,
                top_k=self.top_k,
                cfg_scales=self.cfg_scales,
            )

        # MagentaRTSystem starts every fresh state from the same PRNGKey(0)
        # (its _compile), so every seed would give the same clip. Rebuild its
        # init-state function with the sampling key as an argument instead.
        sampler = system._sampler
        input_spec = jax.ShapeDtypeStruct([system._num_channels], jnp.int32)

        @jax.jit
        def init_state(params, key):
            return sampler.apply(
                params,
                1,
                input_spec,
                constants={},
                training=False,
                rngs={"params": jax.random.PRNGKey(42), "random": key},
                method=sampler.get_initial_state,
            )

        self._init_state = init_state
        self._system = system
