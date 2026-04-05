/**
 * VidyaSetu MultiGuru — Node.js Backend
 * Socket.IO server that bridges React frontend ↔ Python AI Service
 */

const express = require("express");
const http = require("http");
const { Server } = require("socket.io");
const axios = require("axios");
const cors = require("cors");
const multer = require("multer");
const path = require("path");
const fs = require("fs");

// ─────────────────────────────────────────────
// Configuration
// ─────────────────────────────────────────────
const PORT = process.env.PORT || 5000;
const AI_SERVICE_URL = process.env.AI_SERVICE_URL || "http://localhost:8000";

// ─────────────────────────────────────────────
// Express + Socket.IO Setup
// ─────────────────────────────────────────────
const app = express();
app.use(cors());
app.use(express.json({ limit: "10mb" }));

// ─── Voice sample storage setup ───
const VOICE_SAMPLES_DIR = path.join(__dirname, "voice_samples");
if (!fs.existsSync(VOICE_SAMPLES_DIR)) {
  fs.mkdirSync(VOICE_SAMPLES_DIR, { recursive: true });
}

const voiceStorage = multer.diskStorage({
  destination: (req, file, cb) => cb(null, VOICE_SAMPLES_DIR),
  filename: (req, file, cb) => {
    const ext = path.extname(file.originalname) || ".wav";
    cb(null, `voice_sample${ext}`);
  },
});
const voiceUpload = multer({
  storage: voiceStorage,
  limits: { fileSize: 20 * 1024 * 1024 }, // 20MB max
  fileFilter: (req, file, cb) => {
    const allowed = /audio\//;
    if (allowed.test(file.mimetype)) {
      cb(null, true);
    } else {
      cb(new Error("Only audio files are allowed"), false);
    }
  },
});

const server = http.createServer(app);
const io = new Server(server, {
  cors: {
    origin: "*",
    methods: ["GET", "POST"],
  },
  maxHttpBufferSize: 10e6, // 10MB max per message (larger for 7s buffered chunks)
});

// ─────────────────────────────────────────────
// REST Endpoints (health check & proxy)
// ─────────────────────────────────────────────
app.get("/health", async (req, res) => {
  try {
    const aiHealth = await axios.get(`${AI_SERVICE_URL}/health`, {
      timeout: 5000,
    });
    res.json({
      status: "ok",
      backend: "running",
      aiService: aiHealth.data,
      connectedClients: io.engine.clientsCount,
    });
  } catch (err) {
    res.json({
      status: "degraded",
      backend: "running",
      aiService: "unreachable",
      error: err.message,
      connectedClients: io.engine.clientsCount,
    });
  }
});

app.get("/languages", async (req, res) => {
  try {
    const response = await axios.get(`${AI_SERVICE_URL}/languages`, {
      timeout: 5000,
    });
    res.json(response.data);
  } catch (err) {
    res.status(502).json({ error: "AI service unreachable" });
  }
});

// ─── Voice Sample Upload ───
app.post("/upload-voice", voiceUpload.single("voice_sample"), (req, res) => {
  try {
    if (!req.file) {
      return res.status(400).json({ success: false, error: "No audio file provided" });
    }
    console.log(`🎙️ Voice sample uploaded: ${req.file.filename} (${(req.file.size / 1024).toFixed(1)}KB)`);
    res.json({
      success: true,
      filename: req.file.filename,
      size: req.file.size,
    });
  } catch (err) {
    console.error("❌ Voice upload error:", err);
    res.status(500).json({ success: false, error: err.message });
  }
});

// ─── Voice Clone Status ───
app.get("/voice-clone-status", (req, res) => {
  try {
    const files = fs.readdirSync(VOICE_SAMPLES_DIR);
    const hasVoiceSample = files.some((f) => f.startsWith("voice_sample"));
    res.json({ voice_sample_uploaded: hasVoiceSample });
  } catch (err) {
    res.json({ voice_sample_uploaded: false });
  }
});

// ─────────────────────────────────────────────
// Socket.IO Connection Handler
// ─────────────────────────────────────────────
io.on("connection", (socket) => {
  console.log(`✅ Client connected: ${socket.id}`);

  // Track active processing for this client
  let chunkCounter = 0;

  // ─── Sequential Processing Queue (prevents backend overload) ───
  const chunkQueue = [];
  let isProcessing = false;

  async function processQueue() {
    if (isProcessing || chunkQueue.length === 0) return;

    isProcessing = true;
    const { chunkId, data } = chunkQueue.shift();
    const startTime = Date.now();

    try {
      console.log(
        `🎤 [${socket.id}] Processing chunk #${chunkId} (${(data.audio_base64.length / 1024).toFixed(1)}KB) [queue: ${chunkQueue.length} remaining]`
      );

      // Forward to Python AI service (sequential — one at a time)
      const response = await axios.post(
        `${AI_SERVICE_URL}/process-audio`,
        {
          audio_base64: data.audio_base64,
          source_language: data.source_language || "en",
          target_language: data.target_language || "hindi",
          vad_threshold: data.vad_threshold || 0.35,
          voice_mode: data.voice_mode || "fast",
        },
        {
          timeout: 60000, // 60s timeout for medium Whisper model
          maxContentLength: 10 * 1024 * 1024, // 10MB response limit
        }
      );

      const elapsed = Date.now() - startTime;
      const result = response.data;

      // Only emit if there's actual content
      if (result.translated_text || result.audio_base64) {
        console.log(
          `✅ [${socket.id}] Chunk #${chunkId} done in ${elapsed}ms — "${result.translated_text?.substring(0, 50)}..."`
        );

        socket.emit("translated-audio", {
          chunkId,
          originalText: result.original_text || "",
          translatedText: result.translated_text || "",
          audio: result.audio_base64 || "",
          processingTime: elapsed,
        });
      } else {
        console.log(
          `⚠️ [${socket.id}] Chunk #${chunkId} — no speech detected (${elapsed}ms)`
        );
        socket.emit("no-speech", { chunkId, processingTime: elapsed });
      }
    } catch (err) {
      const elapsed = Date.now() - startTime;
      console.error(
        `❌ [${socket.id}] Chunk #${chunkId} failed (${elapsed}ms):`,
        err.message
      );

      socket.emit("processing-error", {
        chunkId,
        message: "Audio unclear, retrying next chunk...",
        processingTime: elapsed,
      });
    } finally {
      isProcessing = false;
      // Process next chunk in queue
      processQueue();
    }
  }

  /**
   * Handle incoming audio chunk from frontend
   * Expects: { audio_base64: string, source_language?: string, target_language?: string }
   */
  socket.on("audio-chunk", async (data) => {
    const chunkId = ++chunkCounter;

    // Validate input
    if (!data || !data.audio_base64) {
      socket.emit("error", { message: "Invalid audio data received" });
      return;
    }

    // Skip very small chunks (likely silence)
    if (data.audio_base64.length < 1000) {
      return; // Silently skip — don't spam logs
    }

    // Add to sequential queue (NOT processed in parallel)
    chunkQueue.push({ chunkId, data });
    processQueue();
  });

  // Client requests language list
  socket.on("get-languages", async () => {
    try {
      const response = await axios.get(`${AI_SERVICE_URL}/languages`, {
        timeout: 5000,
      });
      socket.emit("languages", response.data);
    } catch (err) {
      socket.emit("error", { message: "Could not fetch languages" });
    }
  });

  socket.on("disconnect", (reason) => {
    console.log(`❎ Client disconnected: ${socket.id} (${reason})`);
  });
});

// ─────────────────────────────────────────────
// Start Server
// ─────────────────────────────────────────────
server.listen(PORT, () => {
  console.log(`
╔══════════════════════════════════════════════╗
║   VidyaSetu MultiGuru — Backend Server       ║
║   Port: ${PORT}                                  ║
║   AI Service: ${AI_SERVICE_URL}       ║
╚══════════════════════════════════════════════╝
  `);
});
