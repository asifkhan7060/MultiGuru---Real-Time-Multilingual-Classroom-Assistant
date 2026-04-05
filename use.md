# 🌐 VidyaSetu MultiGuru — Real-Time Classroom Translator

> **Translate spoken English into 13+ languages in real time** — powered by Whisper, NLLB-200, and Edge-TTS.

MultiGuru captures the teacher's voice through the browser microphone, transcribes it, translates the text, and speaks the translation back — all in near real-time. Built for Indian classrooms, it supports Hindi, Tamil, Telugu, Bengali, Marathi, Gujarati, Kannada, Malayalam, Punjabi, Urdu, French, Spanish, and German.

---

## 📋 Table of Contents

- [Architecture](#-architecture)
- [Prerequisites](#-prerequisites)
- [Project Structure](#-project-structure)
- [Step-by-Step Setup Guide](#-step-by-step-setup-guide)
  - [Step 1 — Clone the Repository](#step-1--clone-the-repository)
  - [Step 2 — Set Up the Python AI Service](#step-2--set-up-the-python-ai-service)
  - [Step 3 — Set Up the Node.js Backend](#step-3--set-up-the-nodejs-backend)
  - [Step 4 — Set Up the React Frontend](#step-4--set-up-the-react-frontend)
- [Running the Project](#-running-the-project)
- [How It Works](#-how-it-works)
- [Supported Languages](#-supported-languages)
- [Configuration](#%EF%B8%8F-configuration)
- [Troubleshooting](#-troubleshooting)
- [Tech Stack](#-tech-stack)

---

## 🏗 Architecture

```
┌─────────────────┐      WebSocket       ┌─────────────────┐      HTTP/REST     ┌─────────────────┐
│  React Frontend │  ◄──────────────────► │  Node.js Backend│  ◄───────────────► │ Python AI Service│
│  (Port 3000)    │   Socket.IO           │  (Port 5000)    │   Axios            │  (Port 8000)     │
│                 │                       │                 │                    │                  │
│ • Mic capture   │                       │ • WS proxy      │                    │ • Whisper STT    │
│ • Audio playback│                       │ • Health check   │                    │ • NLLB-200 Trans │
│ • Live subtitles│                       │ • Error handling │                    │ • Edge-TTS       │
└─────────────────┘                       └─────────────────┘                    └──────────────────┘
```

---

## ✅ Prerequisites

Make sure you have the following installed on your system before starting:

| Requirement | Version | Check Command      |
| ----------- | ------- | ------------------ |
| **Python**  | 3.9+    | `python --version` |
| **Node.js** | 18+     | `node --version`   |
| **npm**     | 9+      | `npm --version`    |
| **FFmpeg**  | Latest  | `ffmpeg -version`  |
| **Git**     | Latest  | `git --version`    |

### Additional Requirements

- **FFmpeg** is required by `pydub` for audio format conversion. Install it:
  - **Windows**: Download from [ffmpeg.org](https://ffmpeg.org/download.html) and add to PATH, or use `choco install ffmpeg`
  - **macOS**: `brew install ffmpeg`
  - **Linux**: `sudo apt install ffmpeg`
- **CUDA (Optional)**: For GPU-accelerated inference, install [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) and the matching `torch` with CUDA support. The service will fall back to CPU if CUDA is unavailable.

---

## 📁 Project Structure

```
MultiGuru/
├── frontend/          # React app (mic capture, UI, audio playback)
│   ├── public/
│   ├── src/
│   │   ├── App.js     # Main application component
│   │   ├── App.css    # Styling
│   │   └── index.js   # Entry point
│   └── package.json
│
├── backend/           # Node.js WebSocket proxy server
│   ├── server.js      # Express + Socket.IO server
│   └── package.json
│
├── ai-service/        # Python FastAPI AI pipeline
│   ├── main.py        # Whisper + NLLB-200 + Edge-TTS pipeline
│   └── requirements.txt
│
└── README.md          # This file
```

---

## 🚀 Step-by-Step Setup Guide

> **Important**: You need to run **three separate terminals** — one for each service. Start them in the order below.

---

### Step 1 — Clone the Repository

```bash
git clone https://github.com/your-username/MultiGuru.git
cd MultiGuru
```

---

### Step 2 — Set Up the Python AI Service

> This service loads the AI models (Whisper, NLLB-200) and handles speech-to-text, translation, and text-to-speech.

**Open Terminal 1** and run:

```bash
# Navigate to the AI service directory
cd ai-service

# Create a Python virtual environment
python -m venv venv

# Activate the virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install Python dependencies
pip install -r requirements.txt

# Install edge-tts (for text-to-speech)
pip install edge-tts
```

> **Note**: The first run will download the AI models automatically:
>
> - `faster-whisper small` (~500 MB)
> - `facebook/nllb-200-distilled-600M` (~1.2 GB)
>
> Make sure you have a stable internet connection and sufficient disk space (~3 GB total).

#### GPU Support (Optional but Recommended)

If you have an NVIDIA GPU with CUDA, install GPU-enabled PyTorch for significantly faster inference:

```bash
# Uninstall CPU-only torch first
pip uninstall torch

# Install CUDA-enabled torch (adjust CUDA version as needed)
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

---

### Step 3 — Set Up the Node.js Backend

> This server bridges the React frontend and the Python AI service via WebSocket.

**Open Terminal 2** and run:

```bash
# Navigate to the backend directory
cd backend

# Install Node.js dependencies
npm install
```

---

### Step 4 — Set Up the React Frontend

> The frontend captures mic input, displays live subtitles, and plays translated audio.

**Open Terminal 3** and run:

```bash
# Navigate to the frontend directory
cd frontend

# Install React dependencies
npm install
```

---

## ▶ Running the Project

> **Start all three services in this exact order**. Each must run in its own terminal.

### 1️⃣ Start the Python AI Service (Terminal 1)

```bash
cd ai-service
# Activate virtual environment first (if not already active)
# Windows: venv\Scripts\activate
# macOS/Linux: source venv/bin/activate

uvicorn main:app --host 0.0.0.0 --port 8000
OR
python -m uvicorn main:app --host 0.0.0.0 --port 8000
```

Wait until you see:

```
🚀 All models ready on CUDA!     (or CPU)
INFO:     Uvicorn running on http://0.0.0.0:8000
```

### 2️⃣ Start the Node.js Backend (Terminal 2)

```bash
cd backend
npm start
```

Wait until you see:

```
╔══════════════════════════════════════════════╗
║   VidyaSetu MultiGuru — Backend Server       ║
║   Port: 5000                                 ║
║   AI Service: http://localhost:8000           ║
╚══════════════════════════════════════════════╝
```

### 3️⃣ Start the React Frontend (Terminal 3)

```bash
cd frontend
npm start
```

The app will automatically open in your browser at:

```
http://localhost:3000
```

### ✅ Verify Everything is Connected

1. Open `http://localhost:3000` in your browser
2. You should see a green **"Connected"** badge in the top-right corner
3. Check all services health: visit `http://localhost:5000/health` — it should return:
   ```json
   {
     "status": "ok",
     "backend": "running",
     "aiService": {
       "status": "ready",
       "models": { "whisper": true, "nllb": true, "tts": "edge-tts (neural)" }
     }
   }
   ```

---

## 🔄 How It Works

```
1. 🎤 Browser captures mic audio in 3-second chunks
2. 📡 Audio (base64-encoded WebM) sent via Socket.IO to Backend
3. 🔄 Backend proxies to Python AI Service via HTTP POST
4. 🗣 Whisper STT: audio → English text
5. 🌍 NLLB-200: English text → Target language text
6. 🔊 Edge-TTS: Translated text → Speech audio (MP3)
7. 📦 Audio + text sent back to Frontend via Socket.IO
8. 🎧 Browser plays translated audio & shows subtitles
```

---

## 🌍 Supported Languages

| Language  | Script   | Code        |
| --------- | -------- | ----------- |
| Hindi     | हिन्दी   | `hindi`     |
| Tamil     | தமிழ்    | `tamil`     |
| Telugu    | తెలుగు   | `telugu`    |
| Bengali   | বাংলা    | `bengali`   |
| Marathi   | मराठी    | `marathi`   |
| Gujarati  | ગુજરાતી  | `gujarati`  |
| Kannada   | ಕನ್ನಡ    | `kannada`   |
| Malayalam | മലയാളം   | `malayalam` |
| Punjabi   | ਪੰਜਾਬੀ   | `punjabi`   |
| Urdu      | اردو     | `urdu`      |
| French    | Français | `french`    |
| Spanish   | Español  | `spanish`   |
| German    | Deutsch  | `german`    |

> **Source language**: English (automatic speech detection via Whisper)

---

## ⚙️ Configuration

### Environment Variables

| Variable         | Default                 | Description           |
| ---------------- | ----------------------- | --------------------- |
| `PORT`           | `5000`                  | Node.js backend port  |
| `AI_SERVICE_URL` | `http://localhost:8000` | Python AI service URL |

### Frontend Settings (In-App UI)

| Setting           | Default | Description                                            |
| ----------------- | ------- | ------------------------------------------------------ |
| Target Language   | Hindi   | Language to translate into                             |
| Output Mode       | Both    | Audio + Subtitles, Audio Only, or Subtitles Only       |
| Voice Sensitivity | 65%     | Voice Activity Detection threshold (adjustable slider) |

---

## 🔧 Troubleshooting

### ❌ "AI service unreachable"

- Make sure the Python AI service is running on port `8000`
- Check the Terminal 1 output for any errors during model loading
- Verify with: `curl http://localhost:8000/health`

### ❌ Microphone not working

- Make sure your browser has microphone permission enabled
- Use Chrome or Edge for best MediaRecorder support
- Check that no other application is using the microphone

### ❌ Models failing to download

- Ensure you have a stable internet connection
- Check you have sufficient disk space (~3 GB for all models)
- If behind a proxy, set `HTTP_PROXY` and `HTTPS_PROXY` environment variables

### ❌ "CUDA not available" warning

- This is informational — the service works on CPU, just slower
- For GPU support: install CUDA Toolkit + GPU-enabled PyTorch

### ❌ Audio conversion failed

- Ensure **FFmpeg** is installed and available in your system PATH
- Test with: `ffmpeg -version`

### ❌ Slow performance on CPU

- Use GPU if available (5–10× faster)
- Increase chunk duration for better batching
- Reduce Whisper model size in `main.py` (change `"small"` to `"tiny"`)

---

## 🛠 Tech Stack

| Layer       | Technology                  | Purpose                                 |
| ----------- | --------------------------- | --------------------------------------- |
| Frontend    | React 19, Socket.IO Client  | UI, mic capture, audio playback         |
| Backend     | Node.js, Express, Socket.IO | WebSocket proxy, health monitoring      |
| STT         | Faster-Whisper (small)      | Speech-to-Text (GPU/CPU)                |
| Translation | NLLB-200 (600M distilled)   | Multilingual neural machine translation |
| TTS         | Edge-TTS                    | Neural text-to-speech (13+ voices)      |
| Audio       | FFmpeg, pydub               | Audio format conversion                 |

---

## 📄 License

ISC

---

<p align="center">
  <b>VidyaSetu MultiGuru</b> — Breaking language barriers in real-time 🚀
</p>
