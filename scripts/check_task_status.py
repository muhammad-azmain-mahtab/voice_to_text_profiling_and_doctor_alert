"""
Check Task Status

This script queries the database to show the current status
of all audio processing tasks.

Usage:
    python scripts/check_task_status.py [--file FILENAME]
"""

import argparse
import sys
import os
from colorama import Fore, Style, init

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.database import DatabaseManager

init(autoreset=True)


def display_summary():
    """Display summary of all tasks"""
    db = DatabaseManager()
    summary = db.get_all_tasks_summary()
    
    total = summary['processing'] + summary['completed'] + summary['failed']
    
    print(f"\n{Fore.CYAN}{'='*70}{Style.RESET_ALL}")
    print(f"{Fore.CYAN}{'Task Processing Summary':^70}{Style.RESET_ALL}")
    print(f"{Fore.CYAN}{'='*70}{Style.RESET_ALL}\n")
    
    print(f"  Total Tasks:      {total}")
    print(f"  {Fore.GREEN}✅ Completed:{Style.RESET_ALL}     {summary['completed']}")
    print(f"  {Fore.RED}❌ Failed:{Style.RESET_ALL}        {summary['failed']}")
    print(f"  {Fore.YELLOW}⏳ Processing:{Style.RESET_ALL}    {summary['processing']}")
    
    if total > 0:
        success_rate = (summary['completed'] / total) * 100
        print(f"\n  Success Rate:     {success_rate:.1f}%")
    
    print(f"\n{Fore.CYAN}{'='*70}{Style.RESET_ALL}\n")
    
    # Show failed tasks if any
    if summary['failed'] > 0:
        failed_tasks = db.get_failed_tasks()
        print(f"{Fore.RED}Failed Tasks:{Style.RESET_ALL}\n")
        
        for task in failed_tasks[:10]:  # Show first 10
            print(f"  📂 {task['file_name']}")
            print(f"     Started: {task['started_at']}")
            print(f"     Failed: {task['completed_at']}")
            print(f"     Error: {Fore.RED}{task['error_message']}{Style.RESET_ALL}")
            print()
        
        if len(failed_tasks) > 10:
            print(f"  ... and {len(failed_tasks) - 10} more failed tasks\n")


def display_file_status(file_name):
    """Display status of a specific file"""
    db = DatabaseManager()
    status = db.get_task_status(file_name)
    
    if not status:
        print(f"{Fore.YELLOW}No task found for file: {file_name}{Style.RESET_ALL}")
        return
    
    print(f"\n{Fore.CYAN}{'='*70}{Style.RESET_ALL}")
    print(f"{Fore.CYAN}{'Task Status':^70}{Style.RESET_ALL}")
    print(f"{Fore.CYAN}{'='*70}{Style.RESET_ALL}\n")
    
    print(f"  File:         {file_name}")
    
    # Status with color
    status_text = status['status'].upper()
    if status_text == 'COMPLETED':
        status_color = Fore.GREEN
        status_icon = "✅"
    elif status_text == 'FAILED':
        status_color = Fore.RED
        status_icon = "❌"
    else:
        status_color = Fore.YELLOW
        status_icon = "⏳"
    
    print(f"  Status:       {status_icon} {status_color}{status_text}{Style.RESET_ALL}")
    print(f"  Started:      {status['started_at']}")
    
    if status['completed_at']:
        print(f"  Completed:    {status['completed_at']}")
        
        # Calculate duration
        duration = status['completed_at'] - status['started_at']
        print(f"  Duration:     {duration.total_seconds():.2f} seconds")
    
    if status['process_id']:
        print(f"  Process ID:   {status['process_id']}")
    
    if status['error_message']:
        print(f"\n  {Fore.RED}Error:{Style.RESET_ALL}")
        print(f"  {status['error_message']}")
    
    print(f"\n{Fore.CYAN}{'='*70}{Style.RESET_ALL}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check audio processing task status")
    parser.add_argument("--file", type=str, help="Check status of specific file")
    
    args = parser.parse_args()
    
    try:
        if args.file:
            display_file_status(args.file)
        else:
            display_summary()
    except Exception as e:
        print(f"{Fore.RED}Error: {e}{Style.RESET_ALL}")
        sys.exit(1)
