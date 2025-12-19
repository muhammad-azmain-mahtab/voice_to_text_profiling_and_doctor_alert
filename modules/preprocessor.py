import librosa
import numpy as np
from config import SAMPLE_RATE

class AudioPreprocessor:
    def process(self, audio_data):
        # 1. Convert to Mono if needed
        if len(audio_data.shape) > 1:
            audio_data = np.mean(audio_data, axis=1)

        # 2. Simple Noise Gate (Silence Suppression)
        threshold = 0.000
        # Set values below threshold to 0 to reduce noise
        audio_data[np.abs(audio_data) < threshold] = 0

        return audio_data.astype(np.float32)