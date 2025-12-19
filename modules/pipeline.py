"""
Audio Processing Pipeline
Handles the complete workflow: audio loading → transcription → risk profiling → alerting → database logging
Separates business logic from orchestration and provides a clean, testable interface.
"""

import os
import time
import librosa
from typing import Dict, Optional, Tuple
from colorama import Fore, Style

from modules.transcriber import Transcriber
from modules.profiler import RiskProfiler
from modules.alerter import Alerter
from modules.database import DatabaseManager
from modules.preprocessor import AudioPreprocessor


class AudioProcessingPipeline:
    """
    Encapsulates the complete audio processing workflow.
    Separates AI logic from infrastructure concerns.
    """
    
    def __init__(self):
        """Initialize all pipeline components"""
        self.transcriber = Transcriber()
        self.profiler = RiskProfiler()
        self.alerter = Alerter()
        self.db = DatabaseManager()
        self.preprocessor = AudioPreprocessor()
    
    def process_audio_file(
        self, 
        file_path: str, 
        worker_id: int = 1,
        total_files: int = 1,
        progress_counter = None
    ) -> Dict:
        """
        Process a single audio file through the complete pipeline.
        
        Args:
            file_path: Path to the audio file
            worker_id: ID of the worker processing this file
            total_files: Total number of files being processed
            progress_counter: Shared counter for progress tracking (optional)
        
        Returns:
            Dict with processing results including:
                - filename: Name of the file
                - transcription_time: Time taken for transcription
                - alert_time: Time taken for alert (if applicable)
                - predicted_text: Transcribed text
                - predicted_risk: Risk level (HIGH/MEDIUM/LOW)
                - alert_sent: Whether alert was sent
                - error: Error message if processing failed
        """
        filename = os.path.basename(file_path)
        
        # Start task tracking
        import os as _os
        process_id = _os.getpid()
        self.db.start_task(filename, process_id)
        
        result = {
            "filename": filename,
            "transcription_time": None,
            "alert_time": None,
            "predicted_text": None,
            "predicted_risk": None,
            "alert_sent": False,
            "error": None
        }
        
        try:
            # Start timing
            capture_start = time.time()
            
            # Step 1: Load and preprocess audio
            audio_data = self._load_audio(file_path)
            clean_audio = self.preprocessor.process(audio_data)
            
            # Step 2: Transcribe audio to text
            text = self.transcriber.transcribe(clean_audio)
            transcription_end = time.time()
            result["transcription_time"] = transcription_end - capture_start
            
            if not text:
                result["error"] = "Empty transcription"
                self.db.fail_task(filename, "Empty transcription")
                return result
            
            result["predicted_text"] = text
            
            # Step 3: Analyze risk level
            risk, reason = self.profiler.analyze(text)
            result["predicted_risk"] = risk
            
            # Step 4: Display progress
            self._display_progress(
                worker_id=worker_id,
                filename=filename,
                text=text,
                risk=risk,
                reason=reason,
                total_files=total_files,
                progress_counter=progress_counter
            )
            
            # Step 5: Send alerts for high/medium risk
            if risk in ["HIGH", "MEDIUM"]:
                alert_success = self.alerter.alert(risk, text, filename)
                result["alert_sent"] = alert_success
                
                alert_end = time.time()
                result["alert_time"] = alert_end - capture_start
            
            # Step 6: Log to database
            self.db.log_event(text, risk, result["alert_sent"])
            
            # Mark task as completed
            self.db.complete_task(filename)
            
        except Exception as e:
            result["error"] = str(e)
            self.db.fail_task(filename, str(e))
            print(f"{Fore.RED}[Worker-{worker_id}] Error processing {filename}: {e}{Style.RESET_ALL}")
        
        return result
    
    def _load_audio(self, file_path: str):
        """Load audio file with librosa"""
        audio_data, _ = librosa.load(file_path, sr=16000, mono=True)
        return audio_data
    
    def _display_progress(
        self,
        worker_id: int,
        filename: str,
        text: str,
        risk: str,
        reason: str,
        total_files: int,
        progress_counter = None
    ):
        """Display colored progress output"""
        # Determine color based on risk
        color = Fore.GREEN
        if risk == "MEDIUM":
            color = Fore.YELLOW
        elif risk == "HIGH":
            color = Fore.RED
        
        # Build progress message
        if progress_counter is not None:
            # Update and read progress counter
            with progress_counter.get_lock():
                progress_counter.value += 1
                current_count = progress_counter.value
            
            message = f"{color}[Worker-{worker_id}] {risk}: [{current_count}/{total_files}] {filename} -> '{text}' ({reason}){Style.RESET_ALL}"
        else:
            message = f"{color}[Worker-{worker_id}] {risk}: {filename} -> '{text}' ({reason}){Style.RESET_ALL}"
        
        print(message)
    
    def get_components(self) -> Tuple:
        """
        Get references to pipeline components.
        Useful for testing or manual operations.
        
        Returns:
            Tuple of (transcriber, profiler, alerter, db, preprocessor)
        """
        return (
            self.transcriber,
            self.profiler,
            self.alerter,
            self.db,
            self.preprocessor
        )
