import os
import time
import pandas as pd
import whisper
import librosa
import jiwer
import numpy as np
import warnings
import torch
import colorama
from colorama import Fore, Style
from whisper.normalizers import EnglishTextNormalizer

# Initialize color printing
colorama.init(autoreset=True)
warnings.filterwarnings("ignore")

# --- CONFIGURATION ---
AUDIO_FOLDER = os.path.join("data", "recordings", "test")
CSV_PATH = os.path.join("data", "overview-of-recordings.csv")
MODEL_SIZE = "turbo"  # Options: tiny, base, small, medium, large

# THRESHOLDS
MAX_WER = 0.10      # 10%
MAX_LATENCY = 5.0   # 5 Seconds

# Initialize official Whisper normalizer
normalizer = EnglishTextNormalizer()

def main():
    if not os.path.exists(CSV_PATH) or not os.path.exists(AUDIO_FOLDER):
        print("❌ Error: Check your data folder paths.")
        return

    # 1. Setup GPU/Device
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"--- Hardware Detected: {Fore.CYAN}{DEVICE.upper()}{Style.RESET_ALL} ---")
    
    if DEVICE == "cpu":
        print(f"{Fore.YELLOW}Warning: Using CPU. Latency might be higher.{Style.RESET_ALL}")

    print("--- Loading Dataset Map ---")
    df = pd.read_csv(CSV_PATH)
    truth_map = dict(zip(df['file_name'], df['phrase']))
    
    print(f"--- Loading Whisper Model ({MODEL_SIZE}) on {DEVICE} ---")
    model = whisper.load_model(MODEL_SIZE, device=DEVICE)
    print("--- Model Ready ---\n")

    # PRE-FILTER FILES TO GET COUNT
    raw_files = [f for f in os.listdir(AUDIO_FOLDER) if f.endswith(('.wav', '.mp3'))]
    valid_files = [f for f in raw_files if f in truth_map]
    total_files = len(valid_files)

    latencies = []
    wer_scores = []

    # Header (Adjusted for counter column)
    # 8 spaces for "100/100" style counter
    print(f"{'#':<8} | {'FILENAME':<30} | {'LATENCY':<10} | {'WER':<10} | {'STATUS'}")
    print("-" * 85)

    for i, filename in enumerate(valid_files, start=1):
        file_path = os.path.join(AUDIO_FOLDER, filename)
        ground_truth = truth_map[filename]
        
        # Format the counter string (e.g., "1/50")
        counter_str = f"{i}/{total_files}"

        try:
            # A. Measure Latency
            start_time = time.time()
            
            # Load audio
            audio, _ = librosa.load(file_path, sr=16000, mono=True)
            
            # Transcribe
            use_fp16 = (DEVICE == "cuda")
            result = model.transcribe(audio, fp16=use_fp16)
            
            latency = time.time() - start_time
            
            # B. Measure WER
            hyp = normalizer(result['text'])
            ref = normalizer(ground_truth)
            
            if not ref:
                error = 1.0 if hyp else 0.0
            else:
                error = jiwer.wer(ref, hyp)

            latencies.append(latency)
            wer_scores.append(error)

            # C. Determine Status
            if latency <= MAX_LATENCY and error < MAX_WER:
                status = f"{Fore.GREEN}✅ PASS{Style.RESET_ALL}"
            else:
                reasons = []
                if latency > MAX_LATENCY: reasons.append("Slow")
                if error >= MAX_WER: reasons.append(f"High WER")
                status = f"{Fore.RED}❌ FAIL ({', '.join(reasons)}){Style.RESET_ALL}"

            # --- PRINTING ---
            print(f"{Fore.BLUE}{counter_str:<8}{Style.RESET_ALL} | {filename:<30} | {latency:.2f}s      | {error:.2%}    | {status}")

        except Exception as e:
            print(f"{Fore.BLUE}{counter_str:<8}{Style.RESET_ALL} | {filename:<30} | {'Err':<10} | {'Err':<10} | ❌ Error: {str(e)}")

    # Final Average Check
    if latencies:
        avg_wer = np.mean(wer_scores)
        avg_lat = np.mean(latencies)
        
        print("\n" + "="*40)
        print("       FINAL METRICS (GPU OPTIMIZED)       ")
        print("="*40)
        print(f"Avg Latency: {avg_lat:.2f}s  [{'PASS' if avg_lat <= MAX_LATENCY else 'FAIL'}]")
        print(f"Avg WER:     {avg_wer:.2%}  [{'PASS' if avg_wer < MAX_WER else 'FAIL'}]")
        print("="*40)

if __name__ == "__main__":
    main()