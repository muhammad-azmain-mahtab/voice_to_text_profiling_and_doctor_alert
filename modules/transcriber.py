import whisper
import torch
import numpy as np
import threading
import os
from config import WHISPER_MODEL_SIZE, USE_MULTIPROCESSING

# --- GLOBAL SHARED STATE (Singleton Pattern) ---
# For threading: Single shared model with lock
# For multiprocessing: Each process gets its own model (no lock needed)
_MODEL_INSTANCE = None  # In threading: shared across threads. In multiprocessing: one per process
_INFERENCE_LOCK = threading.Lock()  # Serializes GPU access (only used in threading mode)
_LOAD_LOCK = threading.Lock()  # Prevents threads/processes from fighting during model load

class Transcriber:
    def __init__(self):
        global _MODEL_INSTANCE
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Check if model is already loaded (per-thread in threading, per-process in multiprocessing)
        if _MODEL_INSTANCE is None:
            with _LOAD_LOCK:
                # Double-check inside lock to be sure
                if _MODEL_INSTANCE is None:
                    print(f"[AI] Loading Whisper ({WHISPER_MODEL_SIZE}) on {self.device}...")
                    _MODEL_INSTANCE = whisper.load_model(WHISPER_MODEL_SIZE, device=self.device)
        
        # Assign instance to self
        self.model = _MODEL_INSTANCE

    def transcribe(self, audio_data):
        # Whisper expects float32
        if audio_data.dtype != np.float32:
            audio_data = audio_data.astype(np.float32)
        
        use_fp16 = (self.device == "cuda")
        
        # For multiprocessing: each process has its own model, no lock needed
        # For threading: use lock to serialize GPU access
        if USE_MULTIPROCESSING:
            # Direct access - each process has its own model instance
            result = self.model.transcribe(audio_data, fp16=use_fp16, language="en")
            return result['text'].strip()
        else:
            # Threading mode - serialize to prevent GPU contention
            with _INFERENCE_LOCK:
                result = self.model.transcribe(audio_data, fp16=use_fp16, language="en")
                return result['text'].strip()