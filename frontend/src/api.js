import axios from "axios";

// Set VITE_API_URL in a .env file when the backend runs somewhere other
// than localhost (e.g. an ngrok URL during a live demo).
const API_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

export function fileUrl(relativePath) {
  if (!relativePath) return null;
  const clean = relativePath.replace(/^\.?\//, "");
  return `${API_URL}/outputs/${clean}`;
}

export async function analyzeImage({ file, age, gender, village }) {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("age", age);
  formData.append("gender", gender);
  if (village) formData.append("village", village);

  const res = await axios.post(`${API_URL}/analyze`, formData, {
    headers: { "Content-Type": "multipart/form-data" },
  });
  return res.data;
}

export async function getAnalytics() {
  const res = await axios.get(`${API_URL}/analytics`);
  return res.data;
}

export async function getRecords() {
  const res = await axios.get(`${API_URL}/records`);
  return res.data;
}

export async function getVillages() {
  const res = await axios.get(`${API_URL}/network/villages`);
  return res.data.villages;
}

export async function getNetwork() {
  const res = await axios.get(`${API_URL}/network`);
  return res.data;
}

export async function getReferral(village, severity) {
  const res = await axios.get(`${API_URL}/referral/${encodeURIComponent(village)}`, {
    params: severity ? { severity } : {},
  });
  return res.data;
}
