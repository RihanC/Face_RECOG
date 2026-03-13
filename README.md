# Face Recognition Patient History System

A computer-vision powered healthcare system that identifies patients via webcam and instantly retrieves their medical history and prescriptions.

## Features
- 🔬 Live face detection + encoding via OpenCV & face_recognition
- 🗄️ SQLite database for patients and prescriptions
- 📝 Patient registration with face capture
- ✅ Automatic returning-patient recognition
- 💊 Full prescription history viewer
- 🏥 Premium dark-mode Streamlit UI

## Requirements
- Python 3.8+
- Webcam (built-in or external)
- macOS / Linux (dlib compiles best on these platforms)

## Installation

### 1. Install system dependencies (macOS)
```bash
brew install cmake dlib
```

### 2. Create and activate a virtual environment
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Python packages
```bash
pip install -r requirements.txt
```

> **Note:** `face_recognition` installs `dlib` which requires compilation. This may take 5–10 minutes.

## Running the App
```bash
cd "/Users/rihanchougule/Documents/Face Recog"
source venv/bin/activate
streamlit run app.py
```

The app opens at **http://localhost:8501**

## Workflow
1. **Scan Patient** — Click *Refresh Preview* to see webcam, then *Capture & Identify*
2. **Match found** → Patient details + full prescription history displayed
3. **No match** → Registration form opens; fill details and submit
4. **Add Prescription** — From the Patient Found page, click *Add Prescription*

## Project Structure
```
Face Recog/
├── app.py          # Streamlit UI (4 pages)
├── database.py     # SQLite helpers
├── face_utils.py   # Face encoding & comparison
├── requirements.txt
├── README.md
└── patients.db     # Created automatically on first run
```

## Database Schema
```sql
-- Patients
patient_id | name | age | gender | face_encoding (BLOB)

-- Prescriptions
prescription_id | patient_id | disease | medicines | doctor_notes | visit_date
```
