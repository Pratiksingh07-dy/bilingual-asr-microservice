const API_BASE_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";

export async function transcribeAudio(audioFile) {
  const formData = new FormData();
  formData.append("file", audioFile);

  const response = await fetch(`${API_BASE_URL}/v1/transcribe`, {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    let errorMsg = `Request failed (${response.status})`;
    try {
      const errData = await response.json();
      if (errData.detail) errorMsg = errData.detail;
    } catch {
      // keep default message
    }
    throw new Error(errorMsg);
  }

  return response.json();
}