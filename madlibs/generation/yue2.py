import sys
import os

# YuE2's instrumental workflow, from the yue submodule (YuE2's GitHub repo).
sys.path.append(
    os.path.join(
        os.path.dirname(__file__),
        "../..",
        "yue",
        "skills",
        "yue2-music",
        "instrumental",
        "scripts",
    )
)
import random
import numpy as np
import soundfile as sf
from instrumental import validate_score
from instrumentalize import convert_score
from yue2 import YuE2Pipeline
from yue2.protocol import CONTEXT, INSTRUCTIONS, GenerationConfig
from madlibs.generation.base import MusicGenerator
from typing import Any

# YuE2-Vae decodes one latent frame per semantic token into 1920 samples at
# 48 kHz, so each semantic token is 1/25 s of audio.
TOKENS_PER_SECOND = 25
# Scores planned per instrumental clip before giving up. A score is planned
# again when it is truncated or can't be made instrumental.
PLAN_ATTEMPTS = 3


class YuE2(MusicGenerator):
    def __init__(
        self,
        checkpoint_dir: str,
        model: str = "m-a-p/YuE2-3B",
        vae: str = "m-a-p/YuE2-Vae",
        revision: str | None = None,
        vae_revision: str | None = None,
        instrumental: bool = True,
        lyrics: str = "",
        cot: str = "full",
        cfg_scale: float | None = None,
        duration: float | None = 90.0,
        abc_sampling: dict[str, Any] | None = None,
        semantic_sampling: dict[str, Any] | None = None,
        backend: str = "torch",
        memory_budget_gib: float = 24,
        low_vram: bool = False,
        peak_db: float | None = -1.0,
        num_workers: int = 1,
        device: str = "cuda",
        **base_kwargs: Any,
    ):
        super().__init__(num_workers=num_workers, device=device, **base_kwargs)
        self.checkpoint_dir = checkpoint_dir
        self.model = model
        self.vae = vae
        self.revision = revision
        self.vae_revision = vae_revision
        self.instrumental = instrumental
        self.lyrics = lyrics
        self.cot = cot
        self.cfg_scale = cfg_scale
        self.duration = duration
        self.abc_sampling = None if abc_sampling is None else dict(abc_sampling)
        self.semantic_sampling = (
            None if semantic_sampling is None else dict(semantic_sampling)
        )
        self.backend = backend
        self.memory_budget_gib = memory_budget_gib
        self.low_vram = low_vram
        self.peak_db = peak_db

        # Checked now, so a bad config fails before the model loads.
        if cot not in INSTRUCTIONS:
            raise ValueError(f"cot must be one of {sorted(INSTRUCTIONS)}, got {cot!r}.")
        if instrumental and cot == "off":
            raise ValueError(
                "instrumental moves the melody within YuE2's score, so cot must "
                "be full or melody."
            )
        if instrumental and lyrics.strip():
            raise ValueError(
                "Instrumental clips take no lyrics; set instrumental to false to "
                "sing them."
            )
        if duration is not None:
            # YuE2 has no length input: the song ends when the model emits its
            # end token. A fixed length instead forces exactly that many
            # semantic tokens, so the song is cut off at the duration.
            if self.semantic_sampling and (
                {"min_tokens", "max_tokens"} & self.semantic_sampling.keys()
            ):
                raise ValueError(
                    "duration sets semantic_sampling's min_tokens and max_tokens; "
                    "set duration to null to choose them yourself."
                )
            tokens = round(duration * TOKENS_PER_SECOND)
            # The prompt and the ABC plan share this context with the song.
            abc_tokens = (self.abc_sampling or {}).get(
                "max_tokens", GenerationConfig().abc.max_tokens
            )
            limit = CONTEXT - abc_tokens - 512
            if not 1 <= tokens <= limit:
                raise ValueError(
                    f"duration must be between {1 / TOKENS_PER_SECOND} and "
                    f"{limit // TOKENS_PER_SECOND} seconds, got {duration}."
                )

        self._pipeline = None

    def _get_init_kwargs(self) -> dict[str, Any]:
        return {
            "checkpoint_dir": self.checkpoint_dir,
            "model": self.model,
            "vae": self.vae,
            "revision": self.revision,
            "vae_revision": self.vae_revision,
            "instrumental": self.instrumental,
            "lyrics": self.lyrics,
            "cot": self.cot,
            "cfg_scale": self.cfg_scale,
            "duration": self.duration,
            "abc_sampling": self.abc_sampling,
            "semantic_sampling": self.semantic_sampling,
            "backend": self.backend,
            "memory_budget_gib": self.memory_budget_gib,
            "low_vram": self.low_vram,
            "peak_db": self.peak_db,
            **self._base_init_kwargs(),
        }

    def _generate_audio(self, prompt: str, save_path: str) -> str:
        self._ensure_model()
        assert self._pipeline is not None

        semantic_sampling = self.semantic_sampling
        if self.duration is not None:
            tokens = round(self.duration * TOKENS_PER_SECOND)
            semantic_sampling = {
                **(semantic_sampling or {}),
                "min_tokens": tokens,
                "max_tokens": tokens,
            }

        # The prompt is YuE2's style text. prompt_strategy=blank writes a
        # single space per line, which leaves the style empty.
        style = prompt.strip()
        if self.instrumental:
            seed, score, cot = self._plan_instrumental(style)
        else:
            # A fresh seed per clip, so repeated prompts still give different
            # clips. YuE2 plans its own score in the call below.
            seed, score, cot = random.randrange(2**31), None, self.cot
        result = self._pipeline(
            style=style,
            lyrics=self.lyrics,
            cot=cot,
            cfg_scale=self.cfg_scale,
            seed=seed,
            abc=score,
            abc_sampling=self.abc_sampling,
            semantic_sampling=semantic_sampling,
        )
        waveform = result.audio

        if self.peak_db is not None:
            # The same peak normalization ACE-Step applies by default. It is a
            # pure gain change, but the RMS-std and longest-silence analyses
            # depend on level, so it changes their values.
            peak = float(np.max(np.abs(waveform)))
            if peak > 1e-6:
                waveform = waveform * (10 ** (self.peak_db / 20) / peak)

        if result.abc is not None:
            # The score (ABC notation) the song was generated from.
            with open(
                os.path.join(save_path, "score.abc"), "w", encoding="utf-8"
            ) as file_obj:
                file_obj.write(result.abc)

        audio_path = os.path.join(save_path, "output.wav")
        sf.write(audio_path, waveform, result.sample_rate)
        return audio_path

    def _plan_instrumental(self, style: str) -> tuple[int, str, str]:
        # YuE2's instrumental workflow (yue/skills/yue2-music/instrumental):
        # its scores put the melody in a Vocal part, which YuE2 sings even
        # with empty lyrics. This moves those notes into the Ins part, so the
        # song is generated from a score with no Vocal notes.
        assert self._pipeline is not None
        for _ in range(PLAN_ATTEMPTS):
            # A fresh seed per clip, so repeated prompts (prompt_strategy=blank)
            # still give different clips. The song reuses it, as in the
            # workflow.
            seed = random.randrange(2**31)
            plan = self._pipeline.plan(
                style=style,
                lyrics="",
                cot=self.cot,
                seed=seed,
                abc_sampling=self.abc_sampling,
            )
            if plan.truncated or not plan.abc:
                continue
            try:
                # Where the two parts overlap, the Vocal notes win (the
                # workflow's default), and the chords stay.
                score, _ = convert_score(plan.abc)
                parsed = validate_score(score)
            except (ValueError, KeyError, TypeError):
                continue
            # The workflow's rule: a score with chords is generated with
            # cot=full, one without with cot=melody.
            cot = "full" if parsed.voices["Vocal"].chords else "melody"
            return seed, score, cot
        raise RuntimeError(
            f"YuE2 planned no score it could make instrumental in "
            f"{PLAN_ATTEMPTS} tries."
        )

    def _ensure_model(self) -> None:
        if self._pipeline is not None:
            return

        # Downloads the model and decoder into checkpoint_dir on first use.
        self._pipeline = YuE2Pipeline.from_pretrained(
            self.model,
            vae=self.vae,
            revision=self.revision,
            vae_revision=self.vae_revision,
            cache_dir=self.checkpoint_dir,
            device=str(self.device),
            backend=self.backend,
            memory_budget_gib=self.memory_budget_gib,
            low_vram=self.low_vram,
            # The tqdm bar in MusicGenerator.generate already tracks progress.
            progress=False,
        )
