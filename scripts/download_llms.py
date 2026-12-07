"""Download the two local language models (about 1.1 GB) into models/llm/.

Needed only for the local AI features (Budget agent rewriting, Orchestrator fallback, voice input).
Requires: pip install -r requirements-ai.txt huggingface_hub
"""
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1] / "models" / "llm"
PATTERNS = ["*.json", "*.txt", "model.safetensors"]

snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", local_dir=ROOT / "qwen2.5-0.5b-instruct", allow_patterns=PATTERNS)
snapshot_download("openai/whisper-tiny", local_dir=ROOT / "whisper-tiny", allow_patterns=PATTERNS)
print("Models saved in", ROOT)
