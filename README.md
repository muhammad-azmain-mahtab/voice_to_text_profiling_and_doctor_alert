# 🏥 Voice-to-Text Profiling & Doctor Alert System

An intelligent medical audio processing system that transcribes patient audio recordings, profiles risk levels using AI, and sends real-time alerts to doctors for high-risk cases.

## 📋 Table of Contents
- [Overview](#overview)
- [Features](#features)
- [Project Flow](#project-flow)
- [AI Pipeline & Profiling Approach](#ai-pipeline--profiling-approach)
- [Architecture & Technology Stack](#architecture--technology-stack)
- [System Requirements](#system-requirements)
- [Installation & Setup](#installation--setup)
- [Running the System](#running-the-system)
- [Testing & Verification](#testing--verification)
- [Configuration](#configuration)
- [Project Structure](#project-structure)
- [Performance Metrics](#performance-metrics)

---

## 🎯 Overview

This system processes medical audio recordings through a sophisticated AI pipeline that:
1. **Transcribes** audio to text using OpenAI Whisper
2. **Profiles** medical risk levels using DistilBERT-based classification
3. **Alerts** doctors promptly for high-risk events via email
4. **Tracks** all processing with predictable state management
5. **Reports** comprehensive performance metrics

**Key Capabilities:**
- ✅ Handles multiple simultaneous audio streams (scalable multiprocessing)
- ✅ Real-time doctor alerts for critical cases
- ✅ 99% GPU utilization with parallel processing
- ✅ Modular, maintainable architecture
- ✅ Persistent state tracking via PostgreSQL

### ✅ Core Requirements Implementation

**1. Prompt Doctor Alerts for High-Risk Events**
- ✅ **Async Alert Queue**: Non-blocking email delivery with dedicated background thread
- ✅ **Retry Mechanism**: Automatic retry (up to 3 attempts) for failed email deliveries
- ✅ **Sub-second Latency**: Average 0.35-0.87s from audio capture to alert sent
- ✅ **High Reliability**: 95.1-96.1% successful alert delivery rate
- ✅ **Configurable Thresholds**: Alerts triggered for HIGH and MEDIUM risk cases

**2. Modular, Clean, and Readable Code Structure**
- ✅ **Separation of Concerns**: AI logic isolated in dedicated modules
  - `transcriber.py` - Speech-to-text (Whisper AI)
  - `profiler.py` - Risk classification (DistilBERT)
  - `alerter.py` - Email notification system
  - `database.py` - Data persistence layer
  - `pipeline.py` - Workflow orchestration
- ✅ **Type Hints**: All functions have clear type annotations
- ✅ **Comprehensive Docstrings**: Google-style documentation throughout
- ✅ **Configuration-Driven**: All settings centralized in `config.py`
- ✅ **Single Responsibility Principle**: Each module handles one domain

**3. Predictable State Management**
- ✅ **PostgreSQL-Based Tracking**: Process-safe task state management
- ✅ **Task Lifecycle Tracking**: 
  - `start_task()` - Mark file as processing
  - `complete_task()` - Mark successful completion
  - `fail_task()` - Log errors with details
- ✅ **Real-Time Monitoring**: Query task status during and after processing
- ✅ **Multiprocessing Compatible**: Works seamlessly with parallel workers
- ✅ **Atomic Transactions**: SQL-based state updates prevent race conditions

---

## ✨ Features

### Core Functionality
- **Speech-to-Text Transcription**: Converts medical audio recordings to accurate text using Whisper AI
- **Medical Risk Profiling**: Classifies transcriptions into HIGH/MEDIUM/LOW risk categories using DistilBERT
- **Automated Doctor Alerts**: Sends email notifications to doctors for high/medium risk cases
- **Database Logging**: Persistent storage of all events, transcriptions, and risk assessments
- **State Management**: Real-time tracking of task processing status across multiple workers

### Advanced Features
- **Multiprocessing Support**: True parallel GPU processing with 2+ simultaneous workers
- **Async Alert Queue**: Non-blocking email delivery with retry mechanism
- **Audio Preprocessing**: Noise reduction, normalization, and resampling
- **Comprehensive Metrics**: WER, precision, recall, F1-score, alert reliability
- **Ground Truth Validation**: Automated accuracy assessment against labeled data

---

## 🔄 Project Flow

```
┌─────────────────┐
│  Audio Files    │
│ (WAV/MP3/etc.)  │
└────────┬────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────┐
│              Audio Processing Pipeline                  │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  1. Load Audio → Librosa (16kHz, mono)                  │
│  2. Preprocess → Noise reduction, normalization         │
│  3. Transcribe → Whisper AI (small.en)                  │
│  4. Profile → Medical BERT risk classification          │
│  5. Alert → Email doctor if HIGH/MEDIUM risk            │
│  6. Log → PostgreSQL database                           │
│  7. Track State → Task status in database               │
│                                                         │
└─────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────┐
│                    Output & Results                     │
├─────────────────────────────────────────────────────────┤
│  • Transcriptions with timestamps                       │
│  • Risk classifications (HIGH/MEDIUM/LOW)               │
│  • Email alerts sent to doctor                          │
│  • Database logs for audit trail                        │
│  • Performance metrics report                           │
│  • Task processing summary                              │
└─────────────────────────────────────────────────────────┘
```

**Processing Modes:**
- **Multiprocessing** (default): 2 parallel workers, true simultaneous streams, 99% GPU utilization
- **Threading**: Sequential processing with shared model instance (for testing)

---

## 🤖 AI Pipeline & Profiling Approach

### 1. Speech-to-Text (Whisper AI)
**Model**: OpenAI Whisper `small.en`
- **Architecture**: Transformer-based encoder-decoder
- **Training**: 680,000 hours of multilingual speech
- **Accuracy**: High precision for medical terminology
- **Performance**: ~2-3 seconds per audio file on GPU

**Process:**
```python
Audio (WAV) → Preprocessor → Whisper Model → Raw Transcript
```

### 2. Medical Risk Profiling (DistilBERT)
**Model**: Fine-tuned DistilBERT
- **Base**: `distilbert-base-uncased`
- **Dataset**: [Kaggle Medical Speech Transcription and Intent](https://www.kaggle.com/datasets/paultimothymooney/medical-speech-transcription-and-intent)
- **Output**: 3-class classification (HIGH/MEDIUM/LOW)

**Classification Logic:**
```python
Transcript → DistilBERT Tokenizer → DistilBERT Model → Risk Score → Risk Level
```

**Risk Categories:**
- **HIGH**: Emergency symptoms (chest pain, difficulty breathing, severe bleeding)
- **MEDIUM**: Concerning symptoms requiring attention (persistent pain, fever)
- **LOW**: Routine symptoms (mild discomfort, follow-up questions)

**Dataset Risk Labeling:**

The original [Kaggle Medical Speech Transcription and Intent](https://www.kaggle.com/datasets/paultimothymooney/medical-speech-transcription-and-intent) dataset was enhanced with risk labels using the following prompt-to-risk mapping:

```python
# Maps specific prompts to risk categories based on medical urgency
PROMPT_TO_RISK = {
    # High Risk - Immediate medical attention required
    "Heart hurts": "HIGH",
    "Hard to breath": "HIGH",
    "Infected wound": "HIGH",
    "Open wound": "HIGH",

    # Medium Risk - Urgent but likely not life-threatening
    "Blurry vision": "MEDIUM",
    "Body feels weak": "MEDIUM",
    "Feeling dizzy": "MEDIUM",
    "Feeling cold": "MEDIUM",
    "Injury from sports": "MEDIUM",
    "Stomach ache": "MEDIUM",
    "Back pain": "MEDIUM",
    "Joint pain": "MEDIUM",
    "Knee pain": "MEDIUM",
    "Muscle pain": "MEDIUM",
    "Emotional pain": "MEDIUM",
    
    # Low Risk - Non-urgent or common ailments
    "Acne": "LOW",
    "Skin issue": "LOW",
    "Hair falling out": "LOW",
    "Cough": "LOW",
    "Ear ache": "LOW",
    "Foot ache": "LOW",
    "Head ache": "LOW",
    "Neck pain": "LOW",
    "Shoulder pain": "LOW",
    "Internal pain": "LOW",
}
```

This mapping was used to systematically label audio recordings by their associated medical prompts, creating a supervised learning dataset for risk classification.

### 3. Profiling Approach

**Text Normalization:**
```python
1. Whisper normalization (remove fillers, standardize punctuation)
2. Lowercase conversion
3. Medical term standardization
4. Feed to DistilBERT classifier
```

**Decision Factors:**
- Presence of critical medical keywords
- Symptom severity indicators
- Urgency language patterns
- Medical context understanding

**Confidence Scoring:**
- DistilBERT outputs softmax probabilities for each class
- Threshold-based classification
- Reason extraction for explainability

---

## 🏗️ Architecture & Technology Stack

### System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     Main Orchestrator                        │
│  (main.py - Multiprocessing Pool, Task Coordination)        │
└──────────────────────┬──────────────────────────────────────┘
                       │
         ┌─────────────┴─────────────┐
         │                           │
         ▼                           ▼
┌─────────────────┐         ┌─────────────────┐
│  Worker Pool    │         │  Shared State   │
│  (2 Processes)  │◄───────►│  (PostgreSQL)   │
└────────┬────────┘         └─────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────┐
│              AudioProcessingPipeline                        │
│  (pipeline.py - Encapsulates complete workflow)             │
├─────────────────────────────────────────────────────────────┤
│  ┌─────────────┐  ┌──────────────┐  ┌─────────────┐         │
│  │Transcriber  │  │ Profiler     │  │  Alerter    │         │
│  │(Whisper AI) │─►│(Medical BERT)│─►│(SMTP Queue) │         │
│  └─────────────┘  └──────────────┘  └─────────────┘         │
│         │                 │                  │              │
│         └─────────────────┴──────────────────┘              │
│                           ▼                                 │
│                  ┌─────────────────┐                        │
│                  │ DatabaseManager │                        │
│                  │  (Connection    │                        │
│                  │   Pool)         │                        │
│                  └─────────────────┘                        │
└─────────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────┐
│                   Data Persistence Layer                    │
├─────────────────────────────────────────────────────────────┤
│  PostgreSQL Tables:                                         │
│  • logs (events, transcripts, risk levels, alerts)          │
│  • task_states (processing status, timestamps, errors)      │
└─────────────────────────────────────────────────────────────┘
```

### Technology Stack

#### **Core AI/ML**
| Component | Technology | Purpose |
|-----------|-----------|---------|
| Speech Recognition | OpenAI Whisper (small.en / turbo) | Audio-to-text transcription |
| Risk Classification | DistilBERT (distilbert-base-uncased) | Medical risk profiling |
| Audio Processing | Librosa | Audio loading and preprocessing |
| GPU Acceleration | PyTorch + CUDA | Fast inference |

#### **Backend & Infrastructure**
| Component | Technology | Purpose |
|-----------|-----------|---------|
| Language | Python 3.12.7 | Core implementation |
| Database | PostgreSQL | Event logging and state tracking |
| DB Driver | psycopg2 | Database connection pooling |
| Email | SMTP (Gmail) | Doctor alert notifications |
| Async Processing | Threading + Queue | Non-blocking alerts |
| Parallel Processing | Multiprocessing.Pool | Simultaneous GPU streams |

#### **Utilities & Support**
| Component | Technology | Purpose |
|-----------|-----------|---------|
| Configuration | python-dotenv | Environment variable management |
| Audio Processing | NumPy, SciPy | Signal processing |
| Metrics | scikit-learn, JiWER | Performance evaluation |
| CLI | argparse | Command-line interface |
| Logging | colorama | Colored console output |

### Design Principles

**1. Modularity**
- **Separation of Concerns**: Each module handles one responsibility
  - `transcriber.py`: Speech-to-text only
  - `profiler.py`: Risk classification only
  - `alerter.py`: Email delivery only
  - `database.py`: Data persistence only
  - `pipeline.py`: Orchestration only

**2. Scalability**
- **Multiprocessing**: True parallel processing across CPU cores
- **GPU Optimization**: Each process has its own GPU model instance
- **Connection Pooling**: Efficient database connection reuse
- **Async Alerts**: Non-blocking email delivery

**3. Reliability**
- **Retry Logic**: Automatic email retry on failure
- **Error Handling**: Graceful degradation with logging
- **State Tracking**: Persistent task status in database
- **Transaction Safety**: Atomic database operations

**4. Maintainability**
- **Configuration-Driven**: All settings in `config.py`
- **Type Hints**: Clear function signatures
- **Docstrings**: Comprehensive documentation
- **Clean Code**: Single Responsibility Principle

---

## 🚀 Installation & Setup

### Step 1: Clone Repository
```bash
git clone https://github.com/muhammad-azmain-mahtab/voice_to_text_profiling_and_doctor_alert.git
cd voice_to_text_profiling_and_doctor_alert
```

### Step 2: Set Up Python Environment

**Option A: Using venv (Recommended)**
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
# Install PyTorch with CUDA support (Windows/Linux with CUDA 12.8)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# Install all requirements
pip install -r requirements.txt

# Verify installation
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA Available: {torch.cuda.is_available()}')"
```

**Expected Output:**
```
PyTorch: 2.0.1+cu118
CUDA Available: True
```

### Step 4: Set Up PostgreSQL Database

**Option A: Docker (Recommended)**
```bash
docker run --name postgres-db \
  -e POSTGRES_PASSWORD=postgres \
  -e POSTGRES_USER=postgres \
  -e POSTGRES_DB=patient_profile \
  -p 5432:5432 \
  -v postgres-data:/var/lib/postgresql/data \
  -d postgres:14.20-alpine3.23
```

**Option B: Install PostgreSQL:**
- **Windows**: Download from [postgresql.org](https://www.postgresql.org/download/windows/)
- **Linux**: `sudo apt-get install postgresql postgresql-contrib`
- **Mac**: `brew install postgresql`

**Create Database (if not using Docker):**
```bash
# Start PostgreSQL service
# Windows: Services → PostgreSQL → Start
# Linux: sudo systemctl start postgresql
# Mac: brew services start postgresql

# Create database
psql -U postgres
CREATE DATABASE patient_profile;
CREATE USER postgres WITH PASSWORD 'postgres';
GRANT ALL PRIVILEGES ON DATABASE patient_profile TO postgres;
\q
```

### Step 5: Configure Environment Variables

Create a `.env` file in the project root:
```bash
# Copy template
cp .env.example .env

# Edit with your credentials
nano .env  # or use any text editor
```

**`.env` Configuration:**
```env
# Database
DB_HOST=localhost
DB_PORT=5432
DB_NAME=patient_profile
DB_USER=postgres
DB_PASSWORD=postgres

# Email Alerts (Gmail)
DOCTOR_EMAIL=doctor@example.com
SENDER_EMAIL=your_email@gmail.com
SENDER_PASSWORD=your_app_specific_password
```

**Gmail App Password Setup:**
1. Go to [Google Account Settings](https://myaccount.google.com/)
2. Security → 2-Step Verification → App passwords
3. Generate app password for "Mail"
4. Use this password in `.env`

### Step 6: Download DistilBERT Model

**Download Pre-trained Model:**
1. Go to [Kaggle DistilBERT Model](https://www.kaggle.com/models/azmain07/patient-text-risk-distilbert)
2. Download the model files
3. Extract and place in `models/medical_bert/`

**Expected Directory Structure:**
```
models/medical_bert/
├── config.json
├── model.safetensors
├── special_tokens_map.json
├── tokenizer_config.json
└── vocab.txt
```

**Model Training Details:**
- Base Model: `distilbert-base-uncased`
- Dataset: [Kaggle Medical Speech Transcription and Intent](https://www.kaggle.com/datasets/paultimothymooney/medical-speech-transcription-and-intent)
- Training Notebook: `medical-symptoms-risk-text-classification.ipynb`

### Step 7: Download Test Dataset

**Download Audio Test Data:**
1. Go to [Kaggle Test Dataset](https://www.kaggle.com/datasets/azmain07/medical-speech-transcription-and-intent-test-spit)
2. Download the dataset files
3. Extract and place in the `data/` folder

**Expected Directory Structure:**
```
data/
├── audio/               # Audio files (.wav)
│   ├── audio_001.wav
│   ├── audio_002.wav
│   └── ...
└── data.csv            # Ground truth labels
```

**CSV Format:**
```csv
file_name,transcript,risk_text
audio_001.wav,"Patient reports chest pain",HIGH
audio_002.wav,"Routine checkup needed",LOW
```

### Step 8: Verify Installation
```bash
# Run system check
python scripts/test_config.py

# Expected output:
# ✅ All modules loaded successfully
# ✅ CUDA Available
# ✅ PostgreSQL Connection Successful
# ✅ DistilBERT Model Loaded
```

---

## ▶️ Running the System

### Basic Usage

**Process all audio files in a folder:**
```bash
python main.py --folder "{directory}"
```

**Limit number of files:**
```bash
python main.py --folder "data/audio" --limit 10
```

**Process with ground truth validation:**
```bash
# Ensure data/data.csv exists
python main.py --folder "data/audio"
```

### Command-Line Options

```bash
usage: main.py [-h] --folder FOLDER [--limit LIMIT]

Voice-to-Text Profiling & Doctor Alert System

optional arguments:
  -h, --help       show this help message and exit
  --folder FOLDER  Path to folder containing audio files
  --limit LIMIT    Limit number of files to process (for testing)
```

### Configuration Options

Edit `config.py` before running:

**Performance Tuning:**
```python
NUM_WORKERS = 2             # Number of parallel processes
USE_MULTIPROCESSING = True   # Use multiprocessing (recommended)
```

**Model Selection:**
```python
WHISPER_MODEL_SIZE = "small.en"  # Options: base.en, small.en, turbo 
```

**Alert Settings:**
```python
SEND_EMAIL = True            # Enable/disable email alerts
USE_ASYNC_ALERTS = True      # Non-blocking alert delivery
EMAIL_RETRY_ENABLED = True   # Retry failed emails
EMAIL_MAX_RETRIES = 3        # Maximum retry attempts
```

### Output

**Console Output:**
```
--- Loading Ground Truth from data/overview-of-recordings.csv ---
Ground truth loaded for 150 files

--- Processing 150 files ---
--- Using 4 Parallel Processes (True Simultaneous Streams) ---

[Worker-1] 📂 audio_001.wav
[Worker-1] 📝 "Patient experiencing severe chest pain and shortness of breath"
[Worker-1] 🔴 HIGH RISK - Critical symptoms detected
[Worker-1] 📧 Alert sent to doctor

[Worker-2] 📂 audio_002.wav
[Worker-2] 📝 "Routine follow-up appointment scheduled"
[Worker-2] 🟢 LOW RISK - No immediate concerns

Progress: [████████████████████] 150/150 (100%)

✅ Processing Complete.

======================================================================
              TASK PROCESSING SUMMARY
======================================================================
Total Tasks:      20
Completed:        20 (100.0%)
Failed:           0
Still Processing: 0

======================================================================
              PERFORMANCE METRICS REPORT
======================================================================
1. Transcription Avg Latency:           0.4625 seconds

2. Avg Latency (Capture -> Alert):      0.3519 seconds
   (For Medium/High Risk Events)

3. Transcription WER:                   3.23%

4. Profiling Accuracy:
   Precision:                           1.0000 (100.00%)
   Recall:                              1.0000 (100.00%)
   F1-Score:                            1.0000 (100.00%)

   Per-Class Breakdown:
   LOW    - P: 1.000, R: 1.000, F1: 1.000, Support: 7
   MEDIUM - P: 1.000, R: 1.000, F1: 1.000, Support: 10
   HIGH   - P: 1.000, R: 1.000, F1: 1.000, Support: 3

5. Alert Reliability:
   High-Risk Alert Delivery:            3/3 (100.0%)
   False Positive Rate:                 0/13 (0.00%)
======================================================================
```

---

## 🧪 Testing & Verification

### 1. View Transcriptions

**Query Database:**
```python
# scripts/view_transcriptions.py
import psycopg2
from config import DB_HOST, DB_PORT, DB_NAME, DB_USER, DB_PASSWORD

conn = psycopg2.connect(
    host=DB_HOST, port=DB_PORT, database=DB_NAME,
    user=DB_USER, password=DB_PASSWORD
)
cursor = conn.cursor()
cursor.execute("SELECT timestamp, transcript, risk_level FROM logs ORDER BY timestamp DESC LIMIT 10")

for row in cursor.fetchall():
    print(f"{row[0]} | {row[2]} | {row[1]}")
```

**Run Query:**
```bash
python scripts/view_transcriptions.py
```

### 3. Verify Alert Notifications

**Check Email:**
1. Open doctor's email inbox
2. Look for subject: "🚨 HIGH RISK Medical Alert"
3. Verify email contains:
   - Risk level
   - Full transcription
   - Timestamp
   - File name

**Check Database:**
```sql
SELECT * FROM logs WHERE alert_sent = TRUE ORDER BY timestamp DESC LIMIT 10;
```

**Check Alert Queue Status:**
```python
# The system will show in console:
# [ALERT] Email sent successfully to doctor@example.com
# [ALERT] Alert queued (async mode)
```

### 4. Monitor Task Status

**During Processing:**
```python
# scripts/check_task_status.py
from modules.database import DatabaseManager

db = DatabaseManager()
summary = db.get_all_tasks_summary()
print(f"Processing: {summary['processing']}")
print(f"Completed: {summary['completed']}")
print(f"Failed: {summary['failed']}")

# Check specific file
status = db.get_task_status("audio_001.wav")
print(status)
```

### 5. Run Test Suite

```bash
# Run all tests
pytest tests/

# Run specific test
pytest tests/test_transcriber.py -v

# Run with coverage
pytest --cov=modules tests/
```

---

## ⚙️ Configuration

### Environment Variables (`.env`)

```env
# === Database Configuration ===
DB_HOST=localhost               # PostgreSQL host
DB_PORT=5432                   # PostgreSQL port
DB_NAME=medical_alerts         # Database name
DB_USER=medical_user           # Database user
DB_PASSWORD=secure_password    # Database password

# === Email Configuration ===
DOCTOR_EMAIL=doctor@hospital.com        # Recipient email
SENDER_EMAIL=alerts@hospital.com        # Sender email
SENDER_PASSWORD=app_specific_password   # Gmail app password
```

### Application Settings (`config.py`)

```python
# === Audio Settings ===
SAMPLE_RATE = 16000            # Whisper requires 16kHz
CHANNELS = 1                   # Mono audio

# === AI Models ===
WHISPER_MODEL_SIZE = "small.en"  # tiny/base/small/medium/large
BERT_MODEL_DIR = "models/medical_bert"

# === Email Alerts ===
SEND_EMAIL = True              # Enable email alerts
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587
SMTP_TIMEOUT = 10              # Connection timeout (seconds)
USE_ASYNC_ALERTS = True        # Non-blocking alerts
EMAIL_RETRY_ENABLED = True     # Retry on failure
EMAIL_MAX_RETRIES = 3          # Max retry attempts
EMAIL_RETRY_DELAY = 5          # Delay between retries (seconds)

# === Scalability ===
NUM_WORKERS = 2               # Parallel worker processes
USE_MULTIPROCESSING = True     # Use processes (True) or threads (False)

# === Text Processing ===
USE_NORMALIZED_TEXT_FOR_CLASSIFICATION = True  # Normalize before profiling
```

---

## 📁 Project Structure

```
voice_to_text_profiling_and_doctor_alert/
│
├── config.py                   # Configuration settings
├── main.py                     # Main orchestrator
├── requirements.txt            # Python dependencies
├── setup.py                    # Package distribution setup
├── .env                        # Environment variables (not in repo)
├── .gitignore                  # Git ignore patterns
├── README.md                   # This file
├── LICENSE                     # MIT License
│
├── modules/                    # Core application modules
│   ├── __init__.py
│   ├── alerter.py             # Email alert system with retry
│   ├── database.py            # PostgreSQL connection and queries
│   ├── pipeline.py            # Audio processing pipeline
│   ├── preprocessor.py        # Audio preprocessing
│   ├── profiler.py            # Medical risk classification
│   ├── transcriber.py         # Speech-to-text transcription
│   └── metrics_reporter.py    # Performance metrics calculation
│
├── models/                     # AI model files
│   └── medical_bert/
│       ├── config.json
│       ├── model.safetensors
│       ├── special_tokens_map.json
│       ├── tokenizer_config.json
│       └── vocab.txt
│
├── data/                       # Audio data and ground truth
│   ├── overview-of-recordings.csv
│   └── recordings/
│       ├── train/
│       ├── validate/
│       └── test/
│
├── scripts/                    # Utility scripts
│   ├── transcribe_file.py     # Single file transcription
│   ├── view_transcriptions.py # Query database logs
│   └── check_task_status.py   # Monitor processing status
│
└── tests/                      # Unit and integration tests
    ├── test_transcriber.py
    ├── test_profiler.py
    ├── test_alerter.py
    └── test_pipeline.py
```

---

## 📊 Performance Metrics

The system automatically generates comprehensive performance reports.

### Tested Configuration
**Hardware:**
- **CPU**: Intel Core i5-13600KF @ 3.50 GHz
- **RAM**: 32GB
- **GPU**: NVIDIA RTX 3070 8GB VRAM

**Dataset:**
- [Kaggle Medical Speech Transcription and Intent](https://www.kaggle.com/datasets/paultimothymooney/medical-speech-transcription-and-intent)
- 667 test samples (LOW: 273, MEDIUM: 292, HIGH: 102)

---

### Configuration 1: Whisper small.en + 4 Workers (Multiprocessing)

**Performance:**
- **Transcription Latency**: 0.59 seconds average
- **End-to-End Latency**: 0.63 seconds (capture → alert)
- **Word Error Rate (WER)**: 9.99%

**Profiling Accuracy:**
- **Overall Precision**: 92.68%
- **Overall Recall**: 92.65%
- **Overall F1-Score**: 92.65%

**Per-Class Results:**
| Risk Level | Precision | Recall | F1-Score | Support |
|------------|-----------|--------|----------|----------|
| LOW | 94.0% | 91.2% | 92.6% | 273 |
| MEDIUM | 92.6% | 94.5% | 93.6% | 292 |
| HIGH | 89.4% | 91.2% | 90.3% | 102 |

**Alert Reliability:**
- **High-Risk Delivery**: 98/102 (96.1%)
- **False Positive Rate**: 5.97% (24/402)

---

### Configuration 2: Whisper turbo + 4 Workers (Threading Mode)

> ⚠️ **Note**: Whisper turbo with multiprocessing could not be tested due to VRAM limitations (8GB). Threading mode was used instead, which processes files sequentially with a shared model instance.

**Performance:**
- **Transcription Latency**: 0.86 seconds average
- **End-to-End Latency**: 0.87 seconds (capture → alert)
- **Word Error Rate (WER)**: 7.56%

**Profiling Accuracy:**
- **Overall Precision**: 94.47%
- **Overall Recall**: 94.45%
- **Overall F1-Score**: 94.45%

**Per-Class Results:**
| Risk Level | Precision | Recall | F1-Score | Support |
|------------|-----------|--------|----------|----------|
| LOW | 95.9% | 93.8% | 94.8% | 273 |
| MEDIUM | 94.0% | 96.2% | 95.1% | 292 |
| HIGH | 92.1% | 91.2% | 91.6% | 102 |

**Alert Reliability:**
- **High-Risk Delivery**: 97/102 (95.1%)
- **False Positive Rate**: 4.25% (17/400)

---

### Configuration 3: Whisper small.en + 2 Workers (Multiprocessing)

**Performance:**
- **Transcription Latency**: 0.35 seconds average ⚡ **Fastest**
- **End-to-End Latency**: 0.36 seconds (capture → alert)
- **Word Error Rate (WER)**: 9.95%

**Profiling Accuracy:**
- **Overall Precision**: 92.81%
- **Overall Recall**: 92.80%
- **Overall F1-Score**: 92.80%

**Per-Class Results:**
| Risk Level | Precision | Recall | F1-Score | Support |
|------------|-----------|--------|----------|----------|
| LOW | 93.6% | 91.6% | 92.6% | 273 |
| MEDIUM | 92.9% | 94.5% | 93.7% | 292 |
| HIGH | 90.3% | 91.2% | 90.7% | 102 |

**Alert Reliability:**
- **High-Risk Delivery**: 98/102 (96.1%)
- **False Positive Rate**: 5.75% (23/400)

---

### Key Insights

✅ **Best Accuracy**: Whisper turbo (94.47% precision, 7.56% WER)

✅ **Best Speed**: Whisper small.en + 2 workers (0.35s latency)

✅ **Balanced**: Whisper small.en + 4 workers (0.59s latency, 92.68% precision)

💡 **Recommendation**: Use `small.en` with 2-4 workers for real-time applications, or `turbo` for maximum accuracy when latency is acceptable

---

## 🤝 Contributing

Contributions are welcome! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

---

## 📄 License

This project is licensed under the MIT License - see [LICENSE](LICENSE) file for details.

---

## 🆘 Troubleshooting

### GPU Not Detected
```bash
# Check CUDA installation
nvidia-smi

# Reinstall PyTorch with CUDA
pip uninstall torch torchvision torchaudio
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Database Connection Failed
```bash
# Check PostgreSQL service
# Windows: services.msc → PostgreSQL
# Linux: sudo systemctl status postgresql

# Verify credentials in .env file
# Test connection
psql -h localhost -U medical_user -d medical_alerts
```

### Email Alerts Not Sending
1. Verify Gmail app password (not regular password)
2. Enable "Less secure app access" in Gmail settings
3. Check SMTP settings in config.py
4. Review console logs for error messages

### Import Errors
```bash
# Ensure virtual environment is activated
# Windows: venv\Scripts\activate
# Linux/Mac: source venv/bin/activate

# Reinstall requirements
pip install -r requirements.txt --force-reinstall
```

---
