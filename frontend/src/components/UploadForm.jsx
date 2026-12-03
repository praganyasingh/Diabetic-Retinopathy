import { useState, useRef, useEffect } from "react";
import { getVillages } from "../api";

export default function UploadForm({ onSubmit, loading, error }) {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [age, setAge] = useState("");
  const [gender, setGender] = useState("Female");
  const [village, setVillage] = useState("");
  const [villages, setVillages] = useState([]);
  const inputRef = useRef(null);

  useEffect(() => {
    getVillages().then(setVillages).catch(() => setVillages([]));
  }, []);

  function handleFile(f) {
    if (!f) return;
    setFile(f);
    setPreview(URL.createObjectURL(f));
  }

  function handleSubmit(e) {
    e.preventDefault();
    if (!file || !age) return;
    onSubmit({ file, age: Number(age), gender, village: village || undefined });
  }

  return (
    <form onSubmit={handleSubmit}>
      <h2 className="panel-label">Patient and image</h2>
      <div
        className="dropzone"
        onClick={() => inputRef.current?.click()}
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => {
          e.preventDefault();
          handleFile(e.dataTransfer.files?.[0]);
        }}
      >
        {preview ? (
          <img src={preview} alt="Selected fundus" />
        ) : (
          <div>Click or drop a retinal (fundus) image here</div>
        )}
        <input
          ref={inputRef}
          type="file"
          accept="image/*"
          hidden
          onChange={(e) => handleFile(e.target.files?.[0])}
        />
      </div>

      <div className="field-row">
        <div className="field">
          <label htmlFor="age">Patient age</label>
          <input
            id="age"
            type="number"
            min="1"
            max="120"
            placeholder="e.g. 54"
            value={age}
            onChange={(e) => setAge(e.target.value)}
            required
          />
        </div>
        <div className="field">
          <label htmlFor="gender">Gender</label>
          <select id="gender" value={gender} onChange={(e) => setGender(e.target.value)}>
            <option>Female</option>
            <option>Male</option>
            <option>Other</option>
            <option>Prefer not to say</option>
          </select>
        </div>
      </div>

      <div className="field-row">
        <div className="field">
          <label htmlFor="village">Patient's village (optional — for referral routing)</label>
          <select id="village" value={village} onChange={(e) => setVillage(e.target.value)}>
            <option value="">— Not specified —</option>
            {villages.map((v) => (
              <option key={v} value={v}>{v}</option>
            ))}
          </select>
        </div>
      </div>

      <button className="btn-primary" type="submit" disabled={!file || !age || loading}>
        {loading ? "Analyzing…" : "Run analysis"}
      </button>

      {error && <div className="error-text">{error}</div>}
    </form>
  );
}
