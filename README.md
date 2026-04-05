# 🌐 VidyaSetu MultiGuru

## ❗ Problem
Language barriers remain a critical challenge in classrooms, where teachers and students may not speak or understand the same native languages. English instructions often leave out students who are more comfortable with their regional languages, reducing their engagement and comprehension. There is an urgent need for a real-time translation tool that can instantly convert a teacher's spoken language into multiple regional languages without causing delays or disruptions in the class.

## 💡 Our Solution
**VidyaSetu MultiGuru** is a real-time classroom translation platform. It captures the teacher's voice through a browser microphone, transcribes it, translates the text into over 13 supported target languages (including Hindi, Tamil, Telugu, Bengali, French, Spanish, German, etc.), and speaks the translation back to the students — all in near real-time. It leverages advanced AI models to break down language barriers instantly, ensuring seamless and inclusive education.

## 🛠 TechStack
- **Frontend**: React 19, Socket.IO Client (UI, mic capture, audio playback)
- **Backend**: Node.js, Express, Socket.IO (WebSocket proxy, health monitoring)
- **AI Service**: 
  - **Faster-Whisper (small)** for Speech-to-Text (GPU/CPU)
  - **NLLB-200 (600M distilled)** for Multilingual Neural Machine Translation
  - **Edge-TTS** for Neural Text-to-Speech (13+ voices)
- **Audio Processing**: FFmpeg, pydub for audio format conversion
- **Languages**: JavaScript (Node.js/React), Python 3.9+

## 📥 Initial Installation Requirements

Before starting the project, ensure your system has the following installed:
- **Python**: 3.9 or higher
- **Node.js**: v18 or higher
- **npm**: v9 or higher
- **FFmpeg**: Must be installed and available in your system's PATH.
  - Windows: Download from ffmpeg.org and add to PATH.
  - macOS: `brew install ffmpeg`
  - Linux: `sudo apt install ffmpeg`

*(Optional but recommended)*: NVIDIA GPU with CUDA toolkit and CUDA-enabled PyTorch for significantly faster AI inference.

## 🚀 How to Run this Project After Unzipping

This project is composed of three services that must be run simultaneously in **three separate terminal windows**. Ensure you start them in the exact order below.

### 1️⃣ Start the Python AI Service (Terminal 1)
This service handles speech transcription, translation, and text-to-speech.
```bash
cd ai-service

# Create and activate a Python virtual environment
python -m venv venv

# Activate the virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
# source venv/bin/activate

# Install required Python dependencies
pip install -r requirements.txt
pip install edge-tts

# Run the AI server
uvicorn main:app --host 0.0.0.0 --port 8000
# OR
# python -m uvicorn main:app --host 0.0.0.0 --port 8000
```
*(Note: The first run will download the AI models automatically (~1.7 GB total). Wait until you see the `🚀 All models ready` message before proceeding to step 2.)*

### 2️⃣ Start the Node.js Backend (Terminal 2)
This server acts as a WebSocket proxy bridging the frontend and the AI service.
```bash
cd backend

# Install Node.js dependencies
npm install

# Start the proxy server
npm start
```
*(Wait until the server starts on Port 5000)*

### 3️⃣ Start the React Frontend (Terminal 3)
The frontend UI processes mic capture and plays the translated audio.
```bash
cd frontend

# Install React dependencies
npm install

# Start the React app
npm start
```
The application will automatically open in your browser at `http://localhost:3000`. You should see a green **"Connected"** badge in the top-right corner if everything is working.
