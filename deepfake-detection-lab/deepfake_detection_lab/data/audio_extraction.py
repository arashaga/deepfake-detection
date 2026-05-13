from __future__ import annotations

import subprocess
from pathlib import Path


def extract_audio_ffmpeg(
    media_path: str | Path,
    output_wav: str | Path,
    sample_rate: int = 16_000,
    overwrite: bool = True,
) -> Path:
    media_path = Path(media_path)
    output_wav = Path(output_wav)
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-y" if overwrite else "-n",
        "-i",
        str(media_path),
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        str(output_wav),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed for {media_path}: {result.stderr.strip()}")
    return output_wav


def load_audio_tensor(wav_path: str | Path):
    import torchaudio

    waveform, sample_rate = torchaudio.load(str(wav_path))
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    return waveform.squeeze(0), sample_rate
