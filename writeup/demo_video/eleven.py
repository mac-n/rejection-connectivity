"""eleven.py: the ElevenLabs client for the demo video voiceover (Bluey, 14 Dec 2026).

The key lives in the project's .env (made by `elevenlabs onboard init`, gitignored).
This loads it into the environment before the SDK is imported. It never prints it.
"""
import os
from pathlib import Path

ENV = Path(__file__).resolve().parents[2] / ".env"


def _load_env(path=ENV):
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_env()
from elevenlabs import ElevenLabs  # noqa: E402  (after the key is in the environment)

client = ElevenLabs()
