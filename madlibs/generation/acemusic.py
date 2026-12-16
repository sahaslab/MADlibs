import os
import argparse
import dataclasses
import tempfile
from pathlib import Path
import numpy as np
import soundfile as sf
from acemusic.audio_output import committed_pcm
from acemusic.backend import add_model_arguments, worker_commands
from acemusic.host.logging_setup import configure
from acemusic.options import validate_options
from acemusic.pipeline import Pipeline
from acemusic.session import Session
from acemusic.timeline import SAMPLE_RATE
from madlibs.generation.base import MusicGenerator
from typing import Any


@dataclasses.dataclass
class ACEMusicParams:
    lyrics: str = ""
    duration: float = 90.0
    abc: bool = False
    seed: int = -1


class ACEMusic(MusicGenerator):
    def __init__(
        self,
        checkpoint_dir: str,
        blank_caption: str = "NO USER INPUT",
        peak_db: float | None = -1.0,
        params: dict[str, Any] | ACEMusicParams | None = None,
        num_workers: int = 1,
        device: str = "cuda",
        **base_kwargs: Any,
    ):
        super().__init__(num_workers=num_workers, device=device, **base_kwargs)
        self.checkpoint_dir = checkpoint_dir
        self.blank_caption = blank_caption
        self.peak_db = peak_db

        if params is None:
            self.params = ACEMusicParams()
        elif isinstance(params, ACEMusicParams):
            self.params = params
        else:
            self.params = ACEMusicParams(**params)

        self._pipeline = None

    def _get_init_kwargs(self) -> dict[str, Any]:
        return {
            "checkpoint_dir": self.checkpoint_dir,
            "blank_caption": self.blank_caption,
            "peak_db": self.peak_db,
            "params": dataclasses.asdict(self.params),
            **self._base_init_kwargs(),
        }

    def _generate_audio(self, prompt: str, save_path: str) -> str:
        self._ensure_model()
        assert self._pipeline is not None

        # ACE Music refuses an empty caption, so blank prompts (prompt_strategy=blank
        # writes a single space per line) get blank_caption instead.
        options = validate_options(
            dict(
                **dataclasses.asdict(self.params),
                caption=prompt.strip() or self.blank_caption,
                # The fixed 768-frame windows of ACE Music's service and CLI.
                fixed_window=True,
            )
        )
        with tempfile.TemporaryDirectory(prefix="acemusic_") as session_dir:
            session = Session(Path(session_dir), options)
            self._pipeline.run(session)
            if session.status != "complete":
                errors = [e["message"] for e in session.events if e["event"] == "error"]
                raise RuntimeError(
                    f"ACE Music generation {session.status}: {errors[-1] if errors else ''}"
                )
            waveform = np.array(committed_pcm(session.pcm))

        if self.peak_db is not None:
            # The same peak normalization ACE-Step applies by default, in place of
            # ACE Music's -16 LUFS export. The RMS-std and longest-silence analyses
            # depend on level, so it changes their values.
            peak = float(np.max(np.abs(waveform)))
            if peak > 1e-6:
                waveform = waveform * (10 ** (self.peak_db / 20) / peak)

        # The plan the language model wrote first: its caption, tempo, key, metre
        # and length.
        with open(
            os.path.join(save_path, "plan.txt"), "w", encoding="utf-8"
        ) as file_obj:
            file_obj.write(session.state["plan"])

        audio_path = os.path.join(save_path, "output.wav")
        sf.write(audio_path, waveform, SAMPLE_RATE)
        return audio_path

    def _ensure_model(self) -> None:
        if self._pipeline is not None:
            return

        configure("acemusic")
        parser = argparse.ArgumentParser()
        add_model_arguments(parser)
        # Picks vLLM for the language model and PyTorch for the DiT and decoder.
        args = parser.parse_args(["--models", self.checkpoint_dir])
        # The two model workers stay loaded between clips. Their logs also go to stderr.
        self._logs = tempfile.TemporaryDirectory(prefix="acemusic_logs_")
        self._pipeline = Pipeline(worker_commands(args), Path(self._logs.name))
