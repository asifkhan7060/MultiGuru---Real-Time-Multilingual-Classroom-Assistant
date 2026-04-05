/**
 * VidyaSetu MultiGuru — React Frontend
 * Real-time classroom translator with mic capture, WebSocket, and audio queue playback
 */

import React, { useState, useEffect, useRef, useCallback } from "react";
import { io } from "socket.io-client";
import "./App.css";

// ─────────────────────────────────────────────
// Constants
// ─────────────────────────────────────────────
const BACKEND_URL = "http://localhost:5000";
const CHUNK_DURATION_MS = 7000; // 7-second chunks for better Whisper accuracy (buffered pipeline)
const MIN_CHUNK_SIZE_BYTES = 2000; // Skip chunks smaller than 2KB (likely silence)

// Display modes
const MODES = {
  BOTH: "both",
  AUDIO_ONLY: "audio",
  SUBTITLES_ONLY: "subtitles",
};

// Status states
const STATUS = {
  IDLE: "idle",
  CONNECTING: "connecting",
  LISTENING: "listening",
  PROCESSING: "processing",
  ERROR: "error",
};

// Supported target languages
const LANGUAGES = [
  { code: "hindi", label: "हिन्दी (Hindi)" },
  { code: "tamil", label: "தமிழ் (Tamil)" },
  { code: "telugu", label: "తెలుగు (Telugu)" },
  { code: "bengali", label: "বাংলা (Bengali)" },
  { code: "marathi", label: "मराठी (Marathi)" },
  { code: "gujarati", label: "ગુજરાતી (Gujarati)" },
  { code: "kannada", label: "ಕನ್ನಡ (Kannada)" },
  { code: "malayalam", label: "മലയാളം (Malayalam)" },
  { code: "punjabi", label: "ਪੰਜਾਬੀ (Punjabi)" },
  { code: "urdu", label: "اردو (Urdu)" },
  { code: "french", label: "Français (French)" },
  { code: "spanish", label: "Español (Spanish)" },
  { code: "german", label: "Deutsch (German)" },
];

function App() {
  // ─── State ───────────────────────────────
  const [status, setStatus] = useState(STATUS.IDLE);
  const [isRecording, setIsRecording] = useState(false);
  const [mode, setMode] = useState(MODES.BOTH);
  const [targetLang, setTargetLang] = useState("hindi");
  const [transcripts, setTranscripts] = useState([]);
  const [chunksSent, setChunksSent] = useState(0);
  const [chunksReceived, setChunksReceived] = useState(0);
  const [isConnected, setIsConnected] = useState(false);
  const [avgLatency, setAvgLatency] = useState(0);
  const [vadSensitivity, setVadSensitivity] = useState(0.35); // Lower = more sensitive to voice
  const [voiceMode, setVoiceMode] = useState("fast"); // "fast" = Edge-TTS, "clone" = XTTS voice cloning
  const [voiceSampleUploaded, setVoiceSampleUploaded] = useState(false);
  const [voiceUploadStatus, setVoiceUploadStatus] = useState(""); // "", "uploading", "success", "error"

  // ─── Refs ────────────────────────────────
  const socketRef = useRef(null);
  const mediaRecorderRef = useRef(null);
  const streamRef = useRef(null);
  const audioQueueRef = useRef([]);
  const isPlayingRef = useRef(false);
  const transcriptEndRef = useRef(null);
  const latenciesRef = useRef([]);
  const recordingIntervalRef = useRef(null);
  const processingQueueRef = useRef([]);
  const isProcessingRef = useRef(false);
  const modeRef = useRef(mode); // Track current mode for socket handler (avoids stale closure)
  const targetLangRef = useRef(targetLang);
  const vadSensitivityRef = useRef(vadSensitivity);
  const voiceModeRef = useRef(voiceMode);

  // ─── Force top scroll on load ────────────
  useEffect(() => {
    window.scrollTo(0, 0);
  }, []);

  // ─── Auto-scroll transcripts ─────────────
  useEffect(() => {
    if (transcripts.length > 0) {
      transcriptEndRef.current?.scrollIntoView({ behavior: "smooth" });
    }
  }, [transcripts]);

  // ─── Keep refs in sync with state (avoids stale closures) ───
  useEffect(() => {
    modeRef.current = mode;
  }, [mode]);
  useEffect(() => { targetLangRef.current = targetLang; }, [targetLang]);
  useEffect(() => { vadSensitivityRef.current = vadSensitivity; }, [vadSensitivity]);
  useEffect(() => { voiceModeRef.current = voiceMode; }, [voiceMode]);

  // ─── Socket.IO Connection ────────────────
  useEffect(() => {
    const socket = io(BACKEND_URL, {
      transports: ["websocket"],
      reconnectionAttempts: 5,
      reconnectionDelay: 2000,
    });

    socketRef.current = socket;

    socket.on("connect", () => {
      console.log("✅ Connected to backend:", socket.id);
      setIsConnected(true);
      setStatus(STATUS.IDLE);
    });

    socket.on("disconnect", () => {
      console.log("❎ Disconnected from backend");
      setIsConnected(false);
      setStatus(STATUS.ERROR);
    });

    socket.on("connect_error", (err) => {
      console.error("❌ Connection error:", err.message);
      setIsConnected(false);
      setStatus(STATUS.ERROR);
    });

    // Fetch initial voice clone status
    fetch(`${BACKEND_URL}/voice-clone-status`)
      .then((res) => res.json())
      .then((data) => {
        if (data.voice_sample_uploaded) {
          setVoiceSampleUploaded(true);
        }
      })
      .catch((err) => console.error("Could not fetch voice clone status:", err));

    // Receive translated audio + text
    socket.on("translated-audio", (data) => {
      console.log(`📦 Received translation (chunk #${data.chunkId})`);
      setChunksReceived((c) => c + 1);

      // Track latency
      if (data.processingTime) {
        latenciesRef.current.push(data.processingTime);
        if (latenciesRef.current.length > 20) latenciesRef.current.shift();
        const avg = Math.round(
          latenciesRef.current.reduce((a, b) => a + b, 0) /
            latenciesRef.current.length
        );
        setAvgLatency(avg);
      }

      // Add to transcripts
      if (data.translatedText) {
        const cleanedTranslation = cleanTranslationText(data.translatedText);
        const cleanedOriginal = data.originalText || "";
        setTranscripts((prev) => [
          ...prev,
          {
            id: data.chunkId,
            original: cleanedOriginal,
            translated: cleanedTranslation,
            time: new Date().toLocaleTimeString(),
          },
        ]);
      }

      // Queue audio for playback
      if (data.audio && modeRef.current !== MODES.SUBTITLES_ONLY) {
        console.log(`🔊 Queueing audio playback (mode: ${modeRef.current}, audio size: ${(data.audio.length / 1024).toFixed(1)}KB)`);
        queueAudio(data.audio);
      } else if (!data.audio) {
        console.log(`⚠️ No audio data in response for chunk #${data.chunkId}`);
      }

      isProcessingRef.current = false;
      if (streamRef.current) setStatus(STATUS.LISTENING);
      processNextChunk();
    });

    socket.on("no-speech", (data) => {
      setChunksReceived((c) => c + 1);
      
      isProcessingRef.current = false;
      if (streamRef.current) setStatus(STATUS.LISTENING);
      processNextChunk();
    });

    socket.on("processing-error", (data) => {
      console.error(`❌ Processing error: ${data.message}`);
      setChunksReceived((c) => c + 1);
      // Show user-friendly message instead of raw errors
      setTranscripts((prev) => [
        ...prev,
        {
          id: data.chunkId,
          original: "",
          translated: "🔄 Audio unclear, retrying...",
          time: new Date().toLocaleTimeString(),
          isError: true,
        },
      ]);
      
      isProcessingRef.current = false;
      if (streamRef.current) setStatus(STATUS.LISTENING);
      processNextChunk();
    });

    return () => {
      socket.disconnect();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // ─── Voice Sample Upload Handler ────────
  const uploadVoiceSample = async (file) => {
    if (!file) return;

    setVoiceUploadStatus("uploading");
    const formData = new FormData();
    formData.append("voice_sample", file);

    try {
      const response = await fetch(`${BACKEND_URL}/upload-voice`, {
        method: "POST",
        body: formData,
      });
      const data = await response.json();

      if (response.ok && data.success) {
        setVoiceSampleUploaded(true);
        setVoiceUploadStatus("success");
        console.log("🎙️ Voice sample uploaded:", data.filename);
        // Auto-clear success message after 3s
        setTimeout(() => setVoiceUploadStatus(""), 3000);
      } else {
        setVoiceUploadStatus("error");
        console.error("❌ Upload failed:", data.error);
        setTimeout(() => setVoiceUploadStatus(""), 4000);
      }
    } catch (err) {
      setVoiceUploadStatus("error");
      console.error("❌ Upload error:", err);
      setTimeout(() => setVoiceUploadStatus(""), 4000);
    }
  };

  // ─── Audio Queue Playback System ─────────
  const queueAudio = useCallback((base64Audio) => {
    audioQueueRef.current.push(base64Audio);
    playNextInQueue();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const playNextInQueue = useCallback(() => {
    if (isPlayingRef.current || audioQueueRef.current.length === 0) return;

    isPlayingRef.current = true;
    const audioData = audioQueueRef.current.shift();

    try {
      // Decode base64 → binary → blob → URL
      const binaryString = atob(audioData);
      const bytes = new Uint8Array(binaryString.length);
      for (let i = 0; i < binaryString.length; i++) {
        bytes[i] = binaryString.charCodeAt(i);
      }
      // Auto-detect MIME type: WAV starts with "RIFF", MP3 with 0xFF or "ID3"
      let mimeType = "audio/mpeg";
      if (bytes.length > 4 && bytes[0] === 0x52 && bytes[1] === 0x49 && bytes[2] === 0x46 && bytes[3] === 0x46) {
        mimeType = "audio/wav";
      }
      const blob = new Blob([bytes], { type: mimeType });
      const url = URL.createObjectURL(blob);

      const audio = new Audio(url);
      audio.onended = () => {
        URL.revokeObjectURL(url);
        isPlayingRef.current = false;
        playNextInQueue(); // Play next in queue
      };
      audio.onerror = () => {
        URL.revokeObjectURL(url);
        isPlayingRef.current = false;
        playNextInQueue();
      };
      audio.play().catch(() => {
        isPlayingRef.current = false;
        playNextInQueue();
      });
    } catch (e) {
      console.error("Audio playback error:", e);
      isPlayingRef.current = false;
      playNextInQueue();
    }
  }, []);

  // ─── Clean Translation Text ───────────────────
  const cleanTranslationText = (text) => {
    if (!text) return text;
    let cleaned = text.trim();
    // Remove stray "done" tokens from NLLB output
    cleaned = cleaned.replace(/\bdone\b/gi, "").trim();
    // Remove repeated punctuation
    cleaned = cleaned.replace(/([,\.!?;:]){2,}/g, "$1");
    // Collapse multiple spaces
    cleaned = cleaned.replace(/\s{2,}/g, " ").trim();
    return cleaned || text;
  };

  // ─── Processing Queue (sends chunks sequentially) ───
  const addToProcessingQueue = useCallback((base64Data) => {
    processingQueueRef.current.push(base64Data);
    processNextChunk();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const processNextChunk = useCallback(() => {
    if (isProcessingRef.current || processingQueueRef.current.length === 0) return;

    isProcessingRef.current = true;
    const base64 = processingQueueRef.current.shift();

    if (base64 && socketRef.current?.connected) {
      socketRef.current.emit("audio-chunk", {
        audio_base64: base64,
        source_language: "en",
        target_language: targetLangRef.current,
        vad_threshold: vadSensitivityRef.current,
        voice_mode: voiceModeRef.current,
      });
      setChunksSent((c) => c + 1);
      setStatus(STATUS.PROCESSING);

      // We no longer blindly unlock after 500ms. We wait for socket events.
    } else {
      isProcessingRef.current = false;
    }
  }, []); // eslint-disable-next-line react-hooks/exhaustive-deps

  // ─── Microphone Recording ────────────────
  const startRecording = async () => {
    try {
      setStatus(STATUS.CONNECTING);

      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          sampleRate: 16000,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });

      streamRef.current = stream;

      // Start chunk-based recording loop
      setIsRecording(true);
      setStatus(STATUS.LISTENING);
      setChunksSent(0);
      setChunksReceived(0);
      setTranscripts([]);
      latenciesRef.current = [];
      setAvgLatency(0);

      startChunkLoop(stream);
    } catch (err) {
      console.error("❌ Mic access denied:", err);
      setStatus(STATUS.ERROR);
      alert(
        "Microphone access denied. Please allow mic access and try again."
      );
    }
  };

  const startChunkLoop = (stream) => {
    const recordChunk = () => {
      if (!streamRef.current) return;

      // Determine supported MIME type
      let mimeType = "audio/webm;codecs=opus";
      if (!MediaRecorder.isTypeSupported(mimeType)) {
        mimeType = "audio/webm";
        if (!MediaRecorder.isTypeSupported(mimeType)) {
          mimeType = ""; // Let browser decide
        }
      }

      const options = mimeType ? { mimeType } : {};
      const recorder = new MediaRecorder(stream, options);
      const chunks = [];

      recorder.ondataavailable = (e) => {
        if (e.data.size > 0) {
          chunks.push(e.data);
        }
      };

      recorder.onstop = () => {
        if (chunks.length === 0) return;

        const blob = new Blob(chunks, { type: mimeType || "audio/webm" });

        // Skip silent/tiny chunks (silence detection)
        if (blob.size < MIN_CHUNK_SIZE_BYTES) {
          return; // Silently skip — don't send empty audio
        }

        // Convert blob to base64 and send via queue
        const reader = new FileReader();
        reader.onloadend = () => {
          const base64 = reader.result.split(",")[1]; // Remove data:audio/... prefix
          if (base64) {
            addToProcessingQueue(base64);
          }
        };
        reader.readAsDataURL(blob);
      };

      mediaRecorderRef.current = recorder;
      recorder.start();

      // Stop after 6 seconds
      setTimeout(() => {
        if (recorder.state === "recording") {
          recorder.stop();
        }
      }, 6000); // 6 second chunk strictly per strategy
    };

    // Record first chunk immediately
    recordChunk();

    // Repeat at chunk intervals (6 seconds)
    recordingIntervalRef.current = setInterval(recordChunk, 6000);
  };

  const stopRecording = () => {
    // Stop interval
    if (recordingIntervalRef.current) {
      clearInterval(recordingIntervalRef.current);
      recordingIntervalRef.current = null;
    }

    // Stop current recorder
    if (
      mediaRecorderRef.current &&
      mediaRecorderRef.current.state === "recording"
    ) {
      mediaRecorderRef.current.stop();
    }

    // Stop media stream
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }

    setIsRecording(false);
    setStatus(STATUS.IDLE);
  };

  // ─── Clear transcripts ──────────────────
  const clearTranscripts = () => {
    setTranscripts([]);
  };

  // ─── Status Display Config ──────────────
  const statusConfig = {
    [STATUS.IDLE]: { label: "Ready", color: "#888", icon: "⏸" },
    [STATUS.CONNECTING]: { label: "Connecting...", color: "#f59e0b", icon: "⏳" },
    [STATUS.LISTENING]: { label: "Listening", color: "#22c55e", icon: "🎤" },
    [STATUS.PROCESSING]: { label: "Processing", color: "#6366f1", icon: "⚙️" },
    [STATUS.ERROR]: { label: "Error", color: "#ef4444", icon: "⚠️" },
  };

  const currentStatus = statusConfig[status];

  // ─── Render ──────────────────────────────
  return (
    <div className="app">
      {/* Header */}
      <header className="header">
        <div className="header-content">
          <div className="logo-section">
            <div className="logo-icon">🌐</div>
            <div>
              <h1 className="title">VidyaSetu</h1>
              <p className="subtitle">MultiGuru — Real-Time Translator</p>
            </div>
          </div>
          <div className="connection-badge" data-connected={isConnected}>
            <span className="connection-dot"></span>
            {isConnected ? "Connected" : "Disconnected"}
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="main">
        {/* Controls Panel */}
        <section className="controls-panel">
          {/* Language Selector */}
          <div className="control-group">
            <label className="control-label" htmlFor="lang-select">
              🌍 Translate To
            </label>
            <select
              id="lang-select"
              className="select"
              value={targetLang}
              onChange={(e) => setTargetLang(e.target.value)}
              disabled={isRecording}
            >
              {LANGUAGES.map((lang) => (
                <option key={lang.code} value={lang.code}>
                  {lang.label}
                </option>
              ))}
            </select>
          </div>

          {/* Mode Toggle */}
          <div className="control-group">
            <label className="control-label">📺 Output Mode</label>
            <div className="mode-toggles">
              {[
                { key: MODES.BOTH, label: "Both", icon: "🔊📝" },
                { key: MODES.AUDIO_ONLY, label: "Audio", icon: "🔊" },
                { key: MODES.SUBTITLES_ONLY, label: "Text", icon: "📝" },
              ].map((m) => (
                <button
                  key={m.key}
                  className={`mode-btn ${mode === m.key ? "active" : ""}`}
                  onClick={() => setMode(m.key)}
                >
                  <span className="mode-icon">{m.icon}</span>
                  <span>{m.label}</span>
                </button>
              ))}
            </div>
          </div>

          {/* Voice Sensitivity Slider */}
          <div className="control-group">
            <label className="control-label" htmlFor="vad-slider">
              🎚️ Voice Sensitivity
            </label>
            <div className="slider-container">
              <div className="slider-labels">
                <span className="slider-label-end">More Sensitive</span>
                <span className="slider-value">{Math.round((1 - vadSensitivity) * 100)}%</span>
                <span className="slider-label-end">Less Sensitive</span>
              </div>
              <input
                id="vad-slider"
                type="range"
                min="0.1"
                max="0.9"
                step="0.05"
                value={vadSensitivity}
                onChange={(e) => setVadSensitivity(parseFloat(e.target.value))}
                className="vad-slider"
                disabled={isRecording}
              />
              <div className="slider-hint">
                {vadSensitivity <= 0.25
                  ? "🟢 Picks up soft speech & whispers"
                  : vadSensitivity <= 0.45
                  ? "🔵 Balanced — good for normal speech"
                  : vadSensitivity <= 0.65
                  ? "🟡 Filters background noise well"
                  : "🔴 Very strict — only loud/clear speech"}
              </div>
            </div>
          </div>

          {/* ─── Voice Cloning Section ─── */}
          <div className="control-group">
            <label className="control-label">🎙️ Voice Mode</label>
            <div className="mode-toggles">
              <button
                className={`mode-btn ${voiceMode === "fast" ? "active" : ""}`}
                onClick={() => setVoiceMode("fast")}
                disabled={isRecording}
              >
                <span className="mode-icon">⚡</span>
                <span>Fast Mode</span>
              </button>
              <button
                className={`mode-btn ${voiceMode === "clone" ? "active" : ""}`}
                onClick={() => {
                  if (!voiceSampleUploaded) {
                    alert("Please upload a voice sample first using the 'Upload Voice Sample' area below.");
                    return;
                  }
                  setVoiceMode("clone");
                }}
                disabled={isRecording}
                title={!voiceSampleUploaded ? "Upload a voice sample first" : "Use your cloned voice"}
              >
                <span className="mode-icon">🧑‍🎤</span>
                <span>Clone Mode</span>
              </button>
            </div>
            {voiceMode === "fast" && (
              <div className="voice-hint">⚡ Standard neural voice — lowest latency (~1–2s)</div>
            )}
            {voiceMode === "clone" && (
              <div className="voice-hint clone">🎙️ Personalized voice — higher latency (~3–6s)</div>
            )}
          </div>

          {/* Voice Sample Upload */}
          <div className="control-group">
            <label className="control-label" htmlFor="voice-upload">
              📤 Upload Voice Sample
            </label>
            <div className="voice-upload-container">
              <label className="voice-upload-btn" htmlFor="voice-upload">
                <span className="upload-icon">🎙️</span>
                <span>{voiceSampleUploaded ? "Replace Voice Sample" : "Choose Audio File"}</span>
                <span className="upload-hint">WAV, 5–10 seconds recommended</span>
              </label>
              <input
                id="voice-upload"
                type="file"
                accept="audio/*,.wav,.mp3,.webm,.ogg,.m4a"
                className="voice-upload-input"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) uploadVoiceSample(file);
                  e.target.value = ""; // Reset so same file can be re-uploaded
                }}
                disabled={isRecording}
              />
              {/* Upload status feedback */}
              {voiceUploadStatus === "uploading" && (
                <div className="upload-status uploading">
                  <span className="status-dot-spin"></span> Uploading...
                </div>
              )}
              {voiceUploadStatus === "success" && (
                <div className="upload-status success">✅ Voice sample ready!</div>
              )}
              {voiceUploadStatus === "error" && (
                <div className="upload-status error">❌ Upload failed. Try again.</div>
              )}
              {voiceSampleUploaded && voiceUploadStatus === "" && (
                <div className="upload-status ready">🎙️ Voice sample loaded — Clone Mode available</div>
              )}
            </div>
          </div>

          {/* Status Bar */}
          <div className="status-bar">
            <div className="status-indicator" style={{ color: currentStatus.color }}>
              <span className="status-icon">{currentStatus.icon}</span>
              <span className="status-label">{currentStatus.label}</span>
            </div>
            <div className="stats">
              <span className="stat">Sent: {chunksSent}</span>
              <span className="stat">Received: {chunksReceived}</span>
              {avgLatency > 0 && (
                <span className="stat">Latency: {avgLatency}ms</span>
              )}
            </div>
          </div>
        </section>

        {/* Mic Button */}
        <section className="mic-section">
          <button
            id="mic-button"
            className={`mic-btn ${isRecording ? "recording" : ""}`}
            onClick={isRecording ? stopRecording : startRecording}
            disabled={!isConnected}
            title={isRecording ? "Stop Recording" : "Start Recording"}
          >
            <div className="mic-btn-inner">
              {isRecording ? (
                <svg viewBox="0 0 24 24" className="mic-icon">
                  <rect x="6" y="6" width="12" height="12" rx="2" fill="currentColor" />
                </svg>
              ) : (
                <svg viewBox="0 0 24 24" className="mic-icon">
                  <path
                    d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z"
                    fill="currentColor"
                  />
                  <path
                    d="M19 10v2a7 7 0 0 1-14 0v-2M12 19v4M8 23h8"
                    stroke="currentColor"
                    strokeWidth="2"
                    strokeLinecap="round"
                    fill="none"
                  />
                </svg>
              )}
            </div>
            {isRecording && <div className="mic-pulse"></div>}
            {isRecording && <div className="mic-pulse delay"></div>}
          </button>
          <p className="mic-hint">
            {!isConnected
              ? "Connect to backend first"
              : isRecording
              ? "Tap to stop"
              : "Tap to start translating"}
          </p>
        </section>

        {/* Transcripts Panel */}
        {mode !== MODES.AUDIO_ONLY && (
          <section className="transcripts-panel">
            <div className="transcripts-header">
              <h2 className="transcripts-title">📝 Live Translations</h2>
              {transcripts.length > 0 && (
                <button className="clear-btn" onClick={clearTranscripts}>
                  Clear
                </button>
              )}
            </div>
            <div className="transcripts-list">
              {transcripts.length === 0 ? (
                <div className="empty-state">
                  <div className="empty-icon">💬</div>
                  <p>Translations will appear here...</p>
                  <p className="empty-hint">
                    Start recording to see real-time translations
                  </p>
                </div>
              ) : (
                transcripts.map((t) => (
                  <div
                    key={t.id}
                    className={`transcript-item ${t.isError ? "error" : ""}`}
                  >
                    <div className="transcript-time">{t.time}</div>
                    {t.original && (
                      <div className="transcript-original">
                        <span className="lang-tag">EN</span>
                        {t.original}
                      </div>
                    )}
                    <div className="transcript-translated">
                      <span className="lang-tag target">
                        {targetLang.substring(0, 2).toUpperCase()}
                      </span>
                      {t.translated}
                    </div>
                  </div>
                ))
              )}
              <div ref={transcriptEndRef} />
            </div>
          </section>
        )}
      </main>

      {/* Footer */}
      <footer className="footer">
        <p>
        VidyaSetu MultiGuru — Powered by Whisper + NLLB-200 + Edge-TTS + XTTS Voice Cloning
        </p>
      </footer>
    </div>
  );
}

export default App;
