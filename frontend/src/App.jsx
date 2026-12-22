import { useRef, useState } from "react";
import { transcribeAudio } from "./services/api";
import "./App.css";

// Helper: decode any browser audio Blob and encode as 16kHz mono PCM WAV
async function blobToWavFile(blob, targetRate = 16000) {
  const arrayBuffer = await blob.arrayBuffer();
  const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  const audioBuffer = await audioCtx.decodeAudioData(arrayBuffer);

  const offlineCtx = new OfflineAudioContext(
    1,
    Math.ceil(audioBuffer.duration * targetRate),
    targetRate
  );
  const source = offlineCtx.createBufferSource();
  source.buffer = audioBuffer;
  source.connect(offlineCtx.destination);
  source.start();
  const rendered = await offlineCtx.startRendering();
  await audioCtx.close();

  const samples = rendered.getChannelData(0);
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);

  const writeStr = (offset, str) => {
    for (let i = 0; i < str.length; i++) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // Mono
  view.setUint32(24, targetRate, true);
  view.setUint32(28, targetRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, samples.length * 2, true);

  let offset = 44;
  for (let i = 0; i < samples.length; i++, offset += 2) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }

  return new File([buffer], "recording.wav", { type: "audio/wav" });
}

export default function App() {
  const [recording, setRecording] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  const mediaRecorderRef = useRef(null);
  const chunksRef = useRef([]);
  const fileInputRef = useRef(null);

  const handleTranscribe = async (file) => {
    setError("");
    setLoading(true);
    try {
      const data = await transcribeAudio(file);
      setResult(data);
    } catch (err) {
      setError(err.message || "Transcription failed.");
    } finally {
      setLoading(false);
    }
  };

  const startRecording = async () => {
    setError("");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const recorder = new MediaRecorder(stream);
      chunksRef.current = [];

      recorder.ondataavailable = (e) => {
        if (e.data.size > 0) chunksRef.current.push(e.data);
      };

      recorder.onstop = async () => {
        const blob = new Blob(chunksRef.current, { type: "audio/webm" });
        stream.getTracks().forEach((track) => track.stop());
        try {
          const wavFile = await blobToWavFile(blob, 16000);
          handleTranscribe(wavFile);
        } catch (err) {
          setError("Failed to convert recording to WAV: " + err.message);
        }
      };

      mediaRecorderRef.current = recorder;
      recorder.start();
      setRecording(true);
    } catch (err) {
      setError("Microphone access denied: " + err.message);
    }
  };

  const stopRecording = () => {
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
      mediaRecorderRef.current.stop();
      setRecording(false);
    }
  };

  const handleFileChange = (e) => {
    const file = e.target.files?.[0];
    if (file) {
      handleTranscribe(file);
      e.target.value = "";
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
          <button
            className={recording ? "btn btn-stop" : "btn btn-primary"}
            onClick={recording ? stopRecording : startRecording}
            disabled={loading}
          >
            {recording ? "Stop Recording" : "Start Recording"}
          </button>

          <button
            className="btn btn-secondary"
            onClick={() => fileInputRef.current?.click()}
            disabled={loading || recording}
          >
            Upload Audio
          </button>

          <input
            ref={fileInputRef}
            type="file"
            accept="audio/*"
            hidden
            onChange={handleFileChange}
          />
        </div>

        {error && <div className="error-box">{error}</div>}

        <div className="transcript-box">
          <div className="transcript-header">
            <span className="transcript-title">TRANSCRIPT</span>
            <div className="metrics">
              <span className="metric-pill">
                Lang: {result?.detected_languages?.length ? result.detected_languages.join(", ") : "—"}
              </span>
              <span className="metric-pill">
                RTF: {result ? result.rtf.toFixed(2) : 0}
              </span>
              <span className="metric-pill">
                Audio: {result ? `${result.audio_duration_sec.toFixed(3)}s` : "0s"}
              </span>
            </div>
          </div>

          <div className="transcript-content">
            {loading ? (
              <p className="placeholder">Transcribing...</p>
            ) : result?.transcript ? (
              <p className="transcript-text">{result.transcript}</p>
            ) : (
              <p className="placeholder">
                Speak or upload an audio clip to see the transcript here.
              </p>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}