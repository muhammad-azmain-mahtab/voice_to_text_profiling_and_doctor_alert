"""
Task Manager for predictable state management in audio processing pipeline.
Tracks task states across multiprocessing workers with thread-safe operations.
"""

from enum import Enum
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Optional, Dict, List
from multiprocessing import Manager
import threading

class TaskState(Enum):
    """Possible states for a processing task"""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"

@dataclass
class TaskStatus:
    """Status information for a single task"""
    file_name: str
    state: TaskState
    worker_id: int
    started_at: str
    completed_at: Optional[str] = None
    error: Optional[str] = None
    transcription: Optional[str] = None
    risk_level: Optional[str] = None
    alert_sent: bool = False
    transcription_time: Optional[float] = None
    alert_time: Optional[float] = None
    
    def to_dict(self) -> dict:
        """Convert to dictionary for serialization"""
        return {
            'file_name': self.file_name,
            'state': self.state.value if isinstance(self.state, TaskState) else self.state,
            'worker_id': self.worker_id,
            'started_at': self.started_at,
            'completed_at': self.completed_at,
            'error': self.error,
            'transcription': self.transcription,
            'risk_level': self.risk_level,
            'alert_sent': self.alert_sent,
            'transcription_time': self.transcription_time,
            'alert_time': self.alert_time
        }

class TaskManager:
    """
    Centralized task state management for multiprocessing environment.
    Thread-safe and process-safe operations using multiprocessing.Manager.
    """
    
    def __init__(self, use_multiprocessing: bool = False):
        self.use_multiprocessing = use_multiprocessing
        
        if use_multiprocessing:
            # Use Manager for cross-process shared state
            manager = Manager()
            self.task_states = manager.dict()
            self.lock = manager.Lock()
        else:
            # Use regular dict and threading lock for single-process
            self.task_states = {}
            self.lock = threading.Lock()
    
    def create_task(self, file_name: str, worker_id: int) -> TaskStatus:
        """Create a new task in PENDING state"""
        status = TaskStatus(
            file_name=file_name,
            state=TaskState.PENDING,
            worker_id=worker_id,
            started_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        )
        
        with self.lock:
            self.task_states[file_name] = status.to_dict()
        
        return status
    
    def start_task(self, file_name: str, worker_id: int):
        """Mark task as PROCESSING"""
        with self.lock:
            if file_name not in self.task_states:
                self.create_task(file_name, worker_id)
            
            task_dict = self.task_states[file_name]
            task_dict['state'] = TaskState.PROCESSING.value
            task_dict['worker_id'] = worker_id
            task_dict['started_at'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            self.task_states[file_name] = task_dict
    
    def complete_task(
        self, 
        file_name: str, 
        transcription: str = None,
        risk_level: str = None,
        alert_sent: bool = False,
        transcription_time: float = None,
        alert_time: float = None
    ):
        """Mark task as COMPLETED with results"""
        with self.lock:
            if file_name in self.task_states:
                task_dict = self.task_states[file_name]
                task_dict['state'] = TaskState.COMPLETED.value
                task_dict['completed_at'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                task_dict['transcription'] = transcription
                task_dict['risk_level'] = risk_level
                task_dict['alert_sent'] = alert_sent
                task_dict['transcription_time'] = transcription_time
                task_dict['alert_time'] = alert_time
                self.task_states[file_name] = task_dict
    
    def fail_task(self, file_name: str, error: str):
        """Mark task as FAILED with error message"""
        with self.lock:
            if file_name in self.task_states:
                task_dict = self.task_states[file_name]
                task_dict['state'] = TaskState.FAILED.value
                task_dict['completed_at'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                task_dict['error'] = error
                self.task_states[file_name] = task_dict
    
    def get_status(self, file_name: str) -> Optional[Dict]:
        """Get status of a specific task"""
        with self.lock:
            return self.task_states.get(file_name)
    
    def get_all_tasks(self) -> List[Dict]:
        """Get all task statuses"""
        with self.lock:
            return list(self.task_states.values())
    
    def get_summary(self) -> Dict:
        """Get overall processing summary"""
        with self.lock:
            tasks = list(self.task_states.values())
            
            summary = {
                "total": len(tasks),
                "pending": sum(1 for t in tasks if t['state'] == TaskState.PENDING.value),
                "processing": sum(1 for t in tasks if t['state'] == TaskState.PROCESSING.value),
                "completed": sum(1 for t in tasks if t['state'] == TaskState.COMPLETED.value),
                "failed": sum(1 for t in tasks if t['state'] == TaskState.FAILED.value),
            }
            
            # Calculate risk distribution
            completed_tasks = [t for t in tasks if t['state'] == TaskState.COMPLETED.value]
            summary["high_risk"] = sum(1 for t in completed_tasks if t.get('risk_level') == 'HIGH')
            summary["medium_risk"] = sum(1 for t in completed_tasks if t.get('risk_level') == 'MEDIUM')
            summary["low_risk"] = sum(1 for t in completed_tasks if t.get('risk_level') == 'LOW')
            summary["alerts_sent"] = sum(1 for t in completed_tasks if t.get('alert_sent'))
            
            return summary
    
    def get_failed_tasks(self) -> List[Dict]:
        """Get all failed tasks"""
        with self.lock:
            tasks = list(self.task_states.values())
            return [t for t in tasks if t['state'] == TaskState.FAILED.value]
    
    def clear(self):
        """Clear all task states"""
        with self.lock:
            self.task_states.clear()
