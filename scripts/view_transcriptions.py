"""
View Recent Transcriptions from Database

This script queries the PostgreSQL database and displays
the most recent transcription logs with formatting.

Usage:
    python scripts/view_transcriptions.py [--limit N]
"""

import argparse
import psycopg2
from datetime import datetime
from colorama import Fore, Style, init
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import DB_HOST, DB_PORT, DB_NAME, DB_USER, DB_PASSWORD

init(autoreset=True)


def view_transcriptions(limit=10):
    """Query and display recent transcriptions"""
    
    try:
        # Connect to database
        conn = psycopg2.connect(
            host=DB_HOST,
            port=DB_PORT,
            database=DB_NAME,
            user=DB_USER,
            password=DB_PASSWORD
        )
        
        cursor = conn.cursor()
        
        # Query recent logs
        cursor.execute("""
            SELECT timestamp, transcript, risk_level, alert_sent 
            FROM logs 
            ORDER BY timestamp DESC 
            LIMIT %s
        """, (limit,))
        
        results = cursor.fetchall()
        
        # Display results
        print(f"\n{Fore.CYAN}{'='*100}{Style.RESET_ALL}")
        print(f"{Fore.CYAN}{'Recent Transcriptions':^100}{Style.RESET_ALL}")
        print(f"{Fore.CYAN}{'='*100}{Style.RESET_ALL}\n")
        
        if not results:
            print(f"{Fore.YELLOW}No transcriptions found in database.{Style.RESET_ALL}")
            return
        
        for idx, row in enumerate(results, 1):
            timestamp, transcript, risk_level, alert_sent = row
            
            # Color code based on risk level
            if risk_level == "HIGH":
                risk_color = Fore.RED
                risk_symbol = "🔴"
            elif risk_level == "MEDIUM":
                risk_color = Fore.YELLOW
                risk_symbol = "🟡"
            else:
                risk_color = Fore.GREEN
                risk_symbol = "🟢"
            
            alert_status = "✅ Alert Sent" if alert_sent else "❌ No Alert"
            
            print(f"{Fore.CYAN}[{idx}]{Style.RESET_ALL} {timestamp.strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"    {risk_symbol} Risk: {risk_color}{risk_level}{Style.RESET_ALL}")
            print(f"    📧 {alert_status}")
            print(f"    📝 \"{transcript[:80]}{'...' if len(transcript) > 80 else ''}\"")
            print()
        
        # Statistics
        cursor.execute("""
            SELECT 
                COUNT(*) as total,
                SUM(CASE WHEN risk_level = 'HIGH' THEN 1 ELSE 0 END) as high,
                SUM(CASE WHEN risk_level = 'MEDIUM' THEN 1 ELSE 0 END) as medium,
                SUM(CASE WHEN risk_level = 'LOW' THEN 1 ELSE 0 END) as low,
                SUM(CASE WHEN alert_sent = TRUE THEN 1 ELSE 0 END) as alerts
            FROM logs
        """)
        
        stats = cursor.fetchone()
        total, high, medium, low, alerts = stats
        
        print(f"{Fore.CYAN}{'='*100}{Style.RESET_ALL}")
        print(f"{Fore.CYAN}Statistics{Style.RESET_ALL}")
        print(f"  Total Logs: {total}")
        print(f"  🔴 High Risk: {high}")
        print(f"  🟡 Medium Risk: {medium}")
        print(f"  🟢 Low Risk: {low}")
        print(f"  📧 Alerts Sent: {alerts}")
        print(f"{Fore.CYAN}{'='*100}{Style.RESET_ALL}\n")
        
        cursor.close()
        conn.close()
        
    except psycopg2.Error as e:
        print(f"{Fore.RED}Database Error: {e}{Style.RESET_ALL}")
        print(f"\n{Fore.YELLOW}Troubleshooting:{Style.RESET_ALL}")
        print("1. Check if PostgreSQL is running")
        print("2. Verify credentials in .env file")
        print("3. Ensure database 'medical_alerts' exists")
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="View recent transcriptions from database")
    parser.add_argument("--limit", type=int, default=10, help="Number of records to display")
    
    args = parser.parse_args()
    view_transcriptions(args.limit)
