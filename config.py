import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# --- PATHS ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "medical_bert")

# --- AUDIO ---
SAMPLE_RATE = 16000
CHANNELS = 1

# --- AI MODELS ---
WHISPER_MODEL_SIZE = "small.en"  #base.en small.en turbo 
BERT_MODEL_DIR = MODEL_PATH

# --- DATABASE (PostgreSQL) ---
DB_HOST = os.getenv("DB_HOST")
DB_PORT = int(os.getenv("DB_PORT"))
DB_NAME = os.getenv("DB_NAME")
DB_USER = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")

# --- ALERTS (Email via SMTP) ---
SEND_EMAIL=True
DOCTOR_EMAIL = os.getenv("DOCTOR_EMAIL")
SENDER_EMAIL = os.getenv("SENDER_EMAIL")
SENDER_PASSWORD = os.getenv("SENDER_PASSWORD")
SMTP_SERVER="smtp.gmail.com"
SMTP_PORT=587
SMTP_TIMEOUT=10  # Seconds to wait for SMTP connection
EMAIL_RETRY_ENABLED=False  # Retry failed email alerts
EMAIL_MAX_RETRIES=3  # Maximum retry attempts
EMAIL_RETRY_DELAY=5  # Seconds between retry attempts
USE_ASYNC_ALERTS=True  # Use async queue for non-blocking alerts

# --- SCALABILITY ---
NUM_WORKERS = 2
USE_MULTIPROCESSING = True  # Use processes for true parallel GPU processing

# --- TEXT PROCESSING  ---
USE_NORMALIZED_TEXT_FOR_CLASSIFICATION = True  # Use normalized text for risk profiling