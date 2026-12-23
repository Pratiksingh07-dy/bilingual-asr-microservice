import { useRef, useState } from "react";
import "./App.css";

const API_BASE = "http://127.0.0.1:8000";
const WS_URL = "ws://127.0.0.1:8000/v1/stream";
const TARGET_SR = 16000;

function downsampleToInt16(float32Buffer, inputSampleRate, targetSampleRate) {
  if (inputSampleRate === targetSampleRate) {
    const out = new Int16Array(float32Buffer.length);
    for (let i = 0; i < float32Buffer.length; i++) {
      const s = Math.max(-1, Math.min(1, float32Buffer[i]));
      out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
    }
    return out;
  }

  const ratio = inputSampleRate / targetSampleRate;
  const newLength = Math.round(float32Buffer.length / ratio);
  const out = new Int16Array(newLength);

  for (let i = 0; i < newLength; i++) {
    const start = Math.round(i * ratio);
    const end = Math.min(Math.round((i + 1) * ratio), float32Buffer.length);
    let sum = 0;
    let count = 0;
    for (let j = start; j < end; j++) {
      sum += float32Buffer[j];
      count++;
    }
    const avg = count > 0 ? sum / count : 0;
    const s = Math.max(-1, Math.min(1, avg));
    out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
  }
  return out;
}

export default function App() {
  const [isRecording, setIsRecording] = useState(false);
  const [isProcessing, setIsProcessing] = useState(false);
  const [transcript, setTranscript] = useState("");
  const [metrics, setMetrics] = useState(null);
  const [error, setError] = useState("");

  const wsRef = useRef(null);
  const audioCtxRef = useRef(null);
  const processorRef = useRef(null);
  const streamRef = useRef(null);
  const sourceRef = useRef(null);
  const fileInputRef = useRef(null);
  const isStoppingRef = useRef(false);

  const cleanupAudio = () => {
    isStoppingRef.current = true;

    if (processorRef.current) {
      processorRef.current.onaudioprocess = null;
      try {
        processorRef.current.disconnect();
      } catch (_) {}
      processorRef.current = null;
    }
    if (sourceRef.current) {
      try {
        sourceRef.current.disconnect();
      } catch (_) {}
      sourceRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => {
        t.enabled = false;
        t.stop();
      });
      streamRef.current = null;
    }
    if (audioCtxRef.current) {
      const ctx = audioCtxRef.current;
      audioCtxRef.current = null;
      if (ctx.state !== "closed") {
        ctx.close().catch(() => {});
      }
    }
  };

  const startRecording = async () => {
    setError("");
    setTranscript("");
    setMetrics(null);
    isStoppingRef.current = false;

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: false, // Prevents mic from boosting quiet, distant voices
        },
      });
      if (isStoppingRef.current) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }
      streamRef.current = stream;

      const ws = new WebSocket(WS_URL);
      ws.binaryType = "arraybuffer";
      wsRef.current = ws;

      ws.onopen = () => {
        if (isStoppingRef.current) {
          cleanupAudio();
          ws.close();
          return;
        }
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        const audioCtx = new AudioCtx();
        audioCtxRef.current = audioCtx;

        const source = audioCtx.createMediaStreamSource(stream);
        sourceRef.current = source;

        const processor = audioCtx.createScriptProcessor(4096, 1, 1);
        processorRef.current = processor;

        processor.onaudioprocess = (event) => {
          if (isStoppingRef.current) return;
          if (!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) return;
          const inputData = event.inputBuffer.getChannelData(0);
          const pcm16 = downsampleToInt16(inputData, audioCtx.sampleRate, TARGET_SR);
          wsRef.current.send(pcm16.buffer);
        };

        source.connect(processor);
        processor.connect(audioCtx.destination);
        setIsRecording(true);
      };

      ws.onmessage = (event) => {
        const data = JSON.parse(event.data);
        if (data.type === "error") {
          setError(data.message || "Streaming error occurred.");
          setIsProcessing(false);
          return;
        }
        if (data.type === "partial" || data.type === "final") {
          if (data.transcript) setTranscript(data.transcript);
          setMetrics({
            language: data.language || "-",
            rtf: data.rtf ?? "-",
            audio_duration: data.audio_duration ?? 0,
          });
        }
        if (data.type === "done") {
          setIsProcessing(false);
          if (wsRef.current) {
            wsRef.current.close();
            wsRef.current = null;
          }
        }
      };

      ws.onerror = () => {
        setError("WebSocket connection failed. Make sure the backend is running on port 8000.");
        cleanupAudio();
        setIsRecording(false);
        setIsProcessing(false);
      };

      ws.onclose = () => {
        cleanupAudio();
        setIsRecording(false);
        setIsProcessing(false);
        wsRef.current = null;
      };
    } catch (err) {
      setError(`Microphone error: ${err.message}`);
      cleanupAudio();
      setIsRecording(false);
    }
  };

  const stopRecording = () => {
    setIsRecording(false);
    setIsProcessing(true);
    cleanupAudio(); // Immediately cuts off mic & hardware indicator

    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send("END");
    } else {
      setIsProcessing(false);
    }
  };

  const handleFileUpload = async (event) => {
    const file = event.target.files?.[0];
    if (!file) return;

    setError("");
    setTranscript("");
    setMetrics(null);
    setIsProcessing(true);

    try {
      const formData = new FormData();
      formData.append("file", file);

      const res = await fetch(`${API_BASE}/v1/transcribe`, {
        method: "POST",
        body: formData,
      });
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || `Server error (${res.status})`);
      }
      const data = await res.json();
      setTranscript(data.transcript || "");
      setMetrics({
        language: data.language || "-",
        rtf: data.rtf ?? "-",
        audio_duration: data.audio_duration ?? 0,
      });
    } catch (err) {
      setError(err.message);
    } finally {
      setIsProcessing(false);
      event.target.value = "";
    }
  };

  return (
    <div className="container">
      <div className="card">
        <h1>Bilingual ASR Microservice</h1>
        <p className="subtitle">
          Auto English + Hindi Code-Mixed Speech-to-Text (Zero Toggle)
        </p>

        <div className="badges">
          <span className="badge">1. Silero VAD</span>
          <span className="badge">2. IndicConformer + Parakeet TDT</span>
          <span className="badge">3. Qwen2.5-1.5B SLM</span>
        </div>

        <div className="controls">
          {!isRecording ? (
            <button
              className="btn btn-primary"
              onClick={startRecording}
              disabled={isProcessing}
            >
              {isProcessing ? "Finalizing..." : "Start Recording"}
            </button>
          ) : (
            <button className="btn btn-stop" onClick={stopRecording}>
              Stop Recording
            </button>
          )}

          <button
            className="btn btn-secondary"
            onClick={() => fileInputRef.current?.click()}
            disabled={isRecording || isProcessing}
          >
            Upload Audio
          </button>
          <input
            ref={fileInputRef}
            type="file"
            accept="audio/*"
            hidden
            onChange={handleFileUpload}
          />
        </div>

        {error && <div className="error-box">{error}</div>}

        <div className="transcript-box">
          <div className="transcript-header">
            <span className="transcript-title">
              {isRecording ? "LIVE TRANSCRIPT..." : "TRANSCRIPT"}
            </span>
            {metrics && (
              <div className="metrics">
                <span className="metric-pill">Lang: {metrics.language}</span>
                <span className="metric-pill">RTF: {metrics.rtf}</span>
                <span className="metric-pill">
                  Audio: {Number(metrics.audio_duration).toFixed(3)}s
                </span>
              </div>
            )}
          </div>

          <div className="transcript-content">
            {transcript ? (
              <p className="transcript-text">{transcript}</p>
            ) : (
              <p className="placeholder">
                {isRecording
                  ? "Listening... speak English, Hindi, or Hinglish."
                  : isProcessing
                  ? "Transcribing audio..."
                  : "Click Start Recording for live transcription or Upload Audio."}
              </p>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}