"""
Test Configuration

This script tests all configuration settings and verifies
that the system is properly set up.

Usage:
    python scripts/test_config.py
"""

import sys
import os
from colorama import Fore, Style, init

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

init(autoreset=True)


def test_imports():
    """Test that all required packages are installed"""
    print(f"\n{Fore.CYAN}Testing Package Imports...{Style.RESET_ALL}")
    
    packages = {
        'torch': 'PyTorch',
        'whisper': 'OpenAI Whisper',
        'transformers': 'Hugging Face Transformers',
        'librosa': 'Librosa',
        'psycopg2': 'PostgreSQL Driver',
        'numpy': 'NumPy',
        'pandas': 'Pandas',
        'sklearn': 'Scikit-learn',
        'colorama': 'Colorama',
        'dotenv': 'Python-dotenv',
    }
    
    failed = []
    for package, name in packages.items():
        try:
            __import__(package)
            print(f"  ✅ {name}")
        except ImportError:
            print(f"  ❌ {name} - NOT INSTALLED")
            failed.append(package)
    
    return len(failed) == 0


def test_gpu():
    """Test GPU availability"""
    print(f"\n{Fore.CYAN}Testing GPU...{Style.RESET_ALL}")
    
    try:
        import torch
        
        if torch.cuda.is_available():
            device_count = torch.cuda.device_count()
            device_name = torch.cuda.get_device_name(0)
            print(f"  ✅ CUDA Available")
            print(f"     GPU Count: {device_count}")
            print(f"     Device: {device_name}")
            
            # Memory info
            memory_allocated = torch.cuda.memory_allocated(0) / 1024**3
            memory_reserved = torch.cuda.memory_reserved(0) / 1024**3
            print(f"     Memory Allocated: {memory_allocated:.2f} GB")
            print(f"     Memory Reserved: {memory_reserved:.2f} GB")
            return True
        else:
            print(f"  {Fore.YELLOW}⚠️  CUDA Not Available - Will use CPU{Style.RESET_ALL}")
            print(f"     Install CUDA toolkit and PyTorch with CUDA support")
            return False
    except Exception as e:
        print(f"  ❌ Error: {e}")
        return False


def test_database():
    """Test database connection"""
    print(f"\n{Fore.CYAN}Testing Database Connection...{Style.RESET_ALL}")
    
    try:
        from modules.database import DatabaseManager
        
        db = DatabaseManager()
        print(f"  ✅ PostgreSQL Connection Successful")
        
        # Test query
        import psycopg2
        conn = db._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT version();")
        version = cursor.fetchone()[0]
        print(f"     Version: {version.split(',')[0]}")
        cursor.close()
        db._release_connection(conn)
        
        return True
    except Exception as e:
        print(f"  ❌ Database Connection Failed")
        print(f"     Error: {e}")
        print(f"\n     {Fore.YELLOW}Troubleshooting:{Style.RESET_ALL}")
        print(f"     1. Check if PostgreSQL is running")
        print(f"     2. Verify credentials in .env file")
        print(f"     3. Ensure database exists: CREATE DATABASE medical_alerts;")
        return False


def test_email():
    """Test email configuration"""
    print(f"\n{Fore.CYAN}Testing Email Configuration...{Style.RESET_ALL}")
    
    try:
        import config
        
        if not config.SEND_EMAIL:
            print(f"  {Fore.YELLOW}⚠️  Email alerts disabled in config{Style.RESET_ALL}")
            return True
        
        required = {
            'DOCTOR_EMAIL': config.DOCTOR_EMAIL,
            'SENDER_EMAIL': config.SENDER_EMAIL,
            'SENDER_PASSWORD': config.SENDER_PASSWORD,
        }
        
        missing = [k for k, v in required.items() if not v or v == 'None']
        
        if missing:
            print(f"  ❌ Missing email configuration:")
            for key in missing:
                print(f"     - {key}")
            print(f"\n     {Fore.YELLOW}Set these values in .env file{Style.RESET_ALL}")
            return False
        
        print(f"  ✅ Email Configuration Valid")
        print(f"     Doctor: {config.DOCTOR_EMAIL}")
        print(f"     Sender: {config.SENDER_EMAIL}")
        print(f"     SMTP: {config.SMTP_SERVER}:{config.SMTP_PORT}")
        
        print(f"\n     {Fore.YELLOW}Note:{Style.RESET_ALL} Actual sending not tested (would require SMTP connection)")
        return True
        
    except Exception as e:
        print(f"  ❌ Error: {e}")
        return False


def test_models():
    """Test AI model loading"""
    print(f"\n{Fore.CYAN}Testing AI Models...{Style.RESET_ALL}")
    
    # Test Whisper
    try:
        import whisper
        import config
        
        print(f"  Loading Whisper model ({config.WHISPER_MODEL_SIZE})...")
        model = whisper.load_model(config.WHISPER_MODEL_SIZE)
        print(f"  ✅ Whisper Model Loaded")
        del model
    except Exception as e:
        print(f"  ❌ Whisper Model Failed: {e}")
        return False
    
    # Test BERT
    try:
        from modules.profiler import RiskProfiler
        
        print(f"  Loading Medical BERT...")
        profiler = RiskProfiler()
        print(f"  ✅ Medical BERT Loaded")
        
        # Test classification
        test_text = "Patient has chest pain"
        risk, reason = profiler.analyze(test_text)
        print(f"     Test classification: {risk}")
        
    except Exception as e:
        print(f"  ❌ Medical BERT Failed: {e}")
        print(f"\n     {Fore.YELLOW}Ensure model files exist in:{Style.RESET_ALL}")
        print(f"     models/medical_bert/")
        return False
    
    return True


def test_data():
    """Test data availability"""
    print(f"\n{Fore.CYAN}Testing Data Files...{Style.RESET_ALL}")
    
    import os
    
    # Check ground truth CSV
    csv_path = "data/overview-of-recordings.csv"
    if os.path.exists(csv_path):
        import pandas as pd
        df = pd.read_csv(csv_path)
        print(f"  ✅ Ground truth CSV found ({len(df)} records)")
    else:
        print(f"  {Fore.YELLOW}⚠️  Ground truth CSV not found: {csv_path}{Style.RESET_ALL}")
    
    # Check audio directories
    audio_dirs = ["data/recordings/train", "data/recordings/validate", "data/recordings/test"]
    for dir_path in audio_dirs:
        if os.path.exists(dir_path):
            file_count = len([f for f in os.listdir(dir_path) if f.endswith(('.wav', '.mp3'))])
            print(f"  ✅ {dir_path} ({file_count} audio files)")
        else:
            print(f"  {Fore.YELLOW}⚠️  {dir_path} not found{Style.RESET_ALL}")
    
    return True


def main():
    """Run all tests"""
    print(f"\n{Fore.CYAN}{'='*70}{Style.RESET_ALL}")
    print(f"{Fore.CYAN}{'System Configuration Test':^70}{Style.RESET_ALL}")
    print(f"{Fore.CYAN}{'='*70}{Style.RESET_ALL}")
    
    results = {
        'Imports': test_imports(),
        'GPU': test_gpu(),
        'Database': test_database(),
        'Email': test_email(),
        'Models': test_models(),
        'Data': test_data(),
    }
    
    # Summary
    print(f"\n{Fore.CYAN}{'='*70}{Style.RESET_ALL}")
    print(f"{Fore.CYAN}{'Summary':^70}{Style.RESET_ALL}")
    print(f"{Fore.CYAN}{'='*70}{Style.RESET_ALL}\n")
    
    for test, passed in results.items():
        icon = "✅" if passed else "❌"
        print(f"  {icon} {test}")
    
    all_passed = all(results.values())
    
    if all_passed:
        print(f"\n{Fore.GREEN}{'✅ All tests passed! System ready to run.'}{Style.RESET_ALL}\n")
        print(f"Run: python main.py --folder \"data/recordings/test\"\n")
    else:
        print(f"\n{Fore.RED}{'❌ Some tests failed. Fix issues before running.'}{Style.RESET_ALL}\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
