"""Local language models (no API key): Qwen2.5-0.5B-Instruct for text, Whisper-tiny for speech.

Both run on CPU from models/llm/. If torch/transformers or the model files are missing, available()
returns False and agents fall back to their deterministic versions, so the system always works.
"""
from __future__ import annotations

import functools
import time
from pathlib import Path

LLM_DIR = Path(__file__).resolve().parents[1] / "models" / "llm"
QWEN = LLM_DIR / "qwen2.5-0.5b-instruct"
WHISPER = LLM_DIR / "whisper-tiny"


def available(path: Path = QWEN) -> bool:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except Exception:
        return False
    return (path / "model.safetensors").exists()


@functools.lru_cache(maxsize=1)
def _qwen():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(QWEN)
    model = AutoModelForCausalLM.from_pretrained(QWEN, dtype=torch.float32)
    model.eval()
    return tok, model


def chat(system: str, user: str, max_new_tokens: int = 200) -> tuple[str, float]:
    """Greedy (deterministic) generation. Returns (text, seconds)."""
    import torch
    tok, model = _qwen()
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    n = enc["input_ids"].shape[1]
    return tok.decode(out[0][n:], skip_special_tokens=True).strip(), round(time.time() - t0, 2)


@functools.lru_cache(maxsize=1)
def _whisper():
    from transformers import pipeline
    return pipeline("automatic-speech-recognition", model=str(WHISPER), device="cpu")


def transcribe(audio_bytes: bytes) -> str:
    """Speech → text for the voice input (expects WAV bytes, e.g. from st.audio_input)."""
    import io

    import numpy as np
    import soundfile as sf
    data, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != 16000:  # simple linear resample to Whisper's 16 kHz
        x = np.linspace(0, len(data), int(len(data) * 16000 / sr), endpoint=False)
        data, sr = np.interp(x, np.arange(len(data)), data).astype("float32"), 16000
    return _whisper()({"raw": data, "sampling_rate": sr},
                      generate_kwargs={"language": "en", "task": "transcribe"})["text"].strip()
