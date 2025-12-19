import os
import sys
import time
import threading
import queue
import argparse
import numpy as np
import pandas as pd
import colorama
from colorama import Fore, Style
from multiprocessing import Pool, Manager, cpu_count, Value, Lock

# Import modules
from modules.pipeline import AudioProcessingPipeline
from modules.metrics_reporter import MetricsReporter
import config

colorama.init(autoreset=True)

# STATS COLLECTOR (Thread-Safe for threading, Manager for multiprocessing)
stats_lock = threading.Lock()
metrics = {
    "transcription_times": [],  # Time to convert Audio -> Text
    "alert_times": [],          # Total Time (Capture -> Alert) for High/Med
    "predictions": [],          # List of (filename, predicted_text, predicted_risk, alert_sent)
    "ground_truth": {},         # Dict: filename -> {phrase, risk}
    "processed_count": 0,       # Counter for processed files
    "total_files": 0            # Total files to process
}

# Global counter for multiprocessing (set via initializer)
_progress_counter = None
_task_manager = None

def init_worker(counter):
    """Initialize worker process with shared counter"""
    global _progress_counter
    _progress_counter = counter

def process_single_file(args_tuple):
    """Process a single audio file using the AudioProcessingPipeline"""
    file_path, worker_id, ground_truth_dict, total_files = args_tuple
    
    # Create pipeline (each process gets its own instance)
    pipeline = AudioProcessingPipeline()
    
    # Process through pipeline
    result = pipeline.process_audio_file(
        file_path=file_path,
        worker_id=worker_id,
        total_files=total_files,
        progress_counter=_progress_counter
    )
    
    return result

def worker_thread(worker_id, task_queue, ground_truth_dict):
    """Thread-based worker using AudioProcessingPipeline (fallback for USE_MULTIPROCESSING=False)"""
    # Create pipeline
    pipeline = AudioProcessingPipeline()
    
    print(f"[Worker-{worker_id}] Ready.")

    while True:
        file_path = task_queue.get()
        if file_path is None: 
            task_queue.task_done()
            break
        
        try:
            # Process through pipeline
            result = pipeline.process_audio_file(
                file_path=file_path,
                worker_id=worker_id,
                total_files=metrics["total_files"],
                progress_counter=None  # No shared counter in threading mode
            )
            
            # Update metrics (thread-safe)
            with stats_lock:
                metrics["processed_count"] += 1
                if result["transcription_time"]:
                    metrics["transcription_times"].append(result["transcription_time"])
                if result["alert_time"]:
                    metrics["alert_times"].append(result["alert_time"])
                if result["predicted_text"]:
                    metrics["predictions"].append({
                        "filename": result["filename"],
                        "predicted_text": result["predicted_text"],
                        "predicted_risk": result["predicted_risk"],
                        "alert_sent": result["alert_sent"]
                    })
                
        except Exception as e:
            print(f"[Worker-{worker_id}] Error: {e}")
            
        task_queue.task_done()

def main():
    parser = argparse.ArgumentParser(description="AI Doctor Alert System")
    parser.add_argument('--folder', type=str, required=True, help="Folder with audio files")
    parser.add_argument('--limit', type=int, default=None, help="Limit processing to first X files (default: process all)")
    args = parser.parse_args()

    if not os.path.exists(args.folder):
        print("Folder not found.")
        return

    # Load Ground Truth from CSV
    csv_path = "data/data.csv"
    ground_truth_dict = {}
    try:
        df = pd.read_csv(csv_path)
        for _, row in df.iterrows():
            filename = row['file_name']
            phrase = row['phrase']
            risk = row['risk_text']  # Use risk_text column directly from data.csv
            ground_truth_dict[filename] = {"phrase": phrase, "risk": risk}
        print(f"--- Loaded {len(ground_truth_dict)} ground truth records ---")
        metrics["ground_truth"] = ground_truth_dict
    except Exception as e:
        print(f"Warning: Could not load ground truth CSV: {e}")

    # 3. Load Files
    files = [os.path.join(args.folder, f) for f in os.listdir(args.folder) if f.endswith(('.wav', '.mp3'))]
    
    # Apply limit if specified
    if args.limit and args.limit > 0:
        files = files[:args.limit]
        print(f"--- Limiting to first {args.limit} files ---")
    
    metrics["total_files"] = len(files)
    total_files = len(files)
    print(f"--- Processing {len(files)} files ---")
    
    # Choose processing mode
    if config.USE_MULTIPROCESSING:
        print(f"--- Using {config.NUM_WORKERS} Parallel Processes (True Simultaneous Streams) ---")
        
        # Create shared progress counter for multiprocessing
        progress_counter = Value('i', 0)  # Shared integer counter
        
        # Prepare arguments for multiprocessing (no task_manager in args)
        file_args = [(f, i % config.NUM_WORKERS + 1, ground_truth_dict, total_files) 
                     for i, f in enumerate(files)]
        
        # Use multiprocessing Pool with initializer
        with Pool(processes=config.NUM_WORKERS, initializer=init_worker, initargs=(progress_counter,)) as pool:
            results = pool.map(process_single_file, file_args)
        
        # Aggregate results
        for result in results:
            if result["transcription_time"]:
                metrics["transcription_times"].append(result["transcription_time"])
            if result["alert_time"]:
                metrics["alert_times"].append(result["alert_time"])
            if result["predicted_text"]:
                metrics["predictions"].append({
                    "filename": result["filename"],
                    "predicted_text": result["predicted_text"],
                    "predicted_risk": result["predicted_risk"],
                    "alert_sent": result["alert_sent"]
                })
                
                # Update task_manager post-processing (threading-safe, not multiprocessing)
                if not config.USE_MULTIPROCESSING and task_manager:
                    task_manager.complete_task(
                        result["filename"],
                        transcription=result["predicted_text"],
                        risk_level=result["predicted_risk"],
                        alert_sent=result["alert_sent"],
                        transcription_time=result["transcription_time"],
                        alert_time=result.get("alert_time")
                    )
    else:
        print(f"--- Using {config.NUM_WORKERS} Threads (Sequential GPU Access) ---")
        
        # 1. Setup Queue
        task_queue = queue.Queue()
        
        # 2. Start Workers
        threads = []
        for i in range(config.NUM_WORKERS):
            t = threading.Thread(target=worker_thread, args=(i+1, task_queue, ground_truth_dict))
            t.daemon = True
            t.start()
            threads.append(t)
        
        # 3. Enqueue files
        for f in files:
            task_queue.put(f)

        # 4. Wait for processing to finish
        task_queue.join()
        
        # 5. Stop Workers
        for _ in range(config.NUM_WORKERS):
            task_queue.put(None)
    
    print(f"\n{Fore.GREEN}✅ Processing Complete.{Style.RESET_ALL}")
    
    # Wait for async alerts to complete
    if config.USE_ASYNC_ALERTS:
        print(f"\n{Fore.CYAN}Waiting for async alerts to complete...{Style.RESET_ALL}")
        # Give time for queued alerts to process
        time.sleep(2)
    
    # Display Task Processing Summary (Database-based)
    from modules.database import DatabaseManager
    db = DatabaseManager()
    summary = db.get_all_tasks_summary()
    
    print(f"\n{Fore.CYAN}{'='*70}{Style.RESET_ALL}")
    print(f"{Fore.CYAN}              TASK PROCESSING SUMMARY              {Style.RESET_ALL}")
    print(f"{Fore.CYAN}{'='*70}{Style.RESET_ALL}")
    
    total_tasks = summary['processing'] + summary['completed'] + summary['failed']
    print(f"Total Tasks:      {total_tasks}")
    
    if total_tasks > 0:
        completion_rate = (summary['completed'] / total_tasks * 100)
        print(f"Completed:        {summary['completed']} ({completion_rate:.1f}%)")
    else:
        print(f"Completed:        {summary['completed']} (0.0%)")
    
    print(f"Failed:           {summary['failed']}")
    print(f"Still Processing: {summary['processing']}")
    
    # Show failed tasks if any
    if summary['failed'] > 0:
        failed_tasks = db.get_failed_tasks()
        print(f"\n{Fore.RED}Failed Tasks:{Style.RESET_ALL}")
        for task in failed_tasks[:5]:  # Show first 5
            print(f"  - {task['file_name']}: {task['error_message']}")
        if len(failed_tasks) > 5:
            print(f"  ... and {len(failed_tasks) - 5} more")
    
    print(f"{Fore.CYAN}{'='*70}{Style.RESET_ALL}\n")

    # ---------------------------------------------------------
    # FINAL PERFORMANCE METRICS REPORT
    # ---------------------------------------------------------
    reporter = MetricsReporter()
    reporter.generate_report(metrics, metrics["ground_truth"])

if __name__ == "__main__":
    main()