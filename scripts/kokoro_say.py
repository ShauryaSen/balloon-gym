"""Speak text with Kokoro (open-source neural voice, runs locally) into a wav file

    uv run --no-project --python 3.12 --with kokoro-onnx --with soundfile python scripts/kokoro_say.py af_heart out.wav "text" [speed]

Model files: ~/.cache/kokoro/{kokoro-v1.0.onnx, voices-v1.0.bin}, from github.com/thewh1teagle/kokoro-onnx releases.
"""
import sys
from pathlib import Path

import soundfile
from kokoro_onnx import Kokoro

voice, out, text = sys.argv[1:4]
speed = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
home = Path.home() / ".cache/kokoro"
samples, rate = Kokoro(str(home / "kokoro-v1.0.onnx"), str(home / "voices-v1.0.bin")).create(text, voice=voice, speed=speed, lang="en-us")
soundfile.write(out, samples, rate)
