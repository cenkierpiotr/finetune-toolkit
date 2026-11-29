"""Audio and ASR/TTS training runner (Whisper / ESPnet)."""
from __future__ import annotations
import argparse, json
from pathlib import Path

def describe_audio_job(config_path: Path) -> dict:
    return {"backend": "whisper_torchaudio", "config": str(config_path), "metrics": ["wer", "cer"]}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    args = p.parse_args()
    print(json.dumps(describe_audio_job(Path(args.config))))
