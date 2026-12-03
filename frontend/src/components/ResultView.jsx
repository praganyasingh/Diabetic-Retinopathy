import { fileUrl } from "../api";
import { severityColor } from "../severity";
import ClinicalInfo from "./ClinicalInfo";

export default function ResultView({ result }) {
  if (!result) return null;

  // Case 1: image failed the quality gate — no prediction was made.
  if (!result.passed_quality_check) {
    return (
      <div className="panel">
        <div className="quality-warning">
          <strong>This image didn't pass the quality check, so no prediction was made.</strong>
          <ul>
            {result.quality?.reasons?.map((r, i) => <li key={i}>{r}</li>)}
          </ul>
          Please retake the photo and try again.
        </div>
      </div>
    );
  }

  // Case 2: quality passed but the model itself couldn't load (no weights yet).
  if (result.error) {
    return (
      <div className="panel">
        <div className="error-text">{result.error}</div>
      </div>
    );
  }

  // Case 3: success.
  const color = severityColor(result.prediction);
  const confidencePct = result.confidence !== undefined ? result.confidence * 100 : null;

  return (
    <div className="panel">
      <div className="result-header">
        <div>
          <div style={{ fontSize: "0.82rem", color: "var(--ink-soft)", fontFamily: "var(--mono)" }}>
            Patient: {result.patient?.age} yrs, {result.patient?.gender}
          </div>
          <h2 style={{ margin: "4px 0 0", fontSize: "1.25rem", fontFamily: "var(--serif)", fontWeight: 600 }}>
            Prediction
          </h2>
        </div>
        <span className="severity-badge" style={{ background: color }}>
          {result.prediction}
          {confidencePct !== null && ` · ${confidencePct.toFixed(1)}% confidence`}
        </span>
      </div>

      <ClinicalInfo info={result.clinical_info} isReferable={result.is_referable} />

      {result.referral && (
        <div
          className="referral-note"
          style={{ background: "var(--accent-soft)", color: "var(--accent)", marginTop: 12 }}
        >
          <strong>Referral route:</strong> {result.referral.route.join(" → ")}
          {" "}({result.referral.total_distance_km} km to {result.referral.recommended_facility})
          <div style={{ fontWeight: 400, marginTop: 4, fontSize: "0.85rem" }}>
            {result.referral.reason}
          </div>
        </div>
      )}

      <h3 className="panel-label" style={{ marginTop: 26 }}>Explainability views</h3>
      <div className="image-grid">
        {result.heatmap_path && (
          <figure className="image-card">
            <img src={fileUrl(result.heatmap_path)} alt="Grad-CAM heatmap" />
            <figcaption>Grad-CAM heatmap — where the model looked</figcaption>
          </figure>
        )}
        {result.lesion_candidate_overlay_path && (
          <figure className="image-card">
            <img src={fileUrl(result.lesion_candidate_overlay_path)} alt="Lesion candidate overlay" />
            <figcaption>Possible bright regions (heuristic)</figcaption>
            <div className="disclaimer">{result.lesion_overlay_disclaimer}</div>
          </figure>
        )}
      </div>

      {result.report_pdf && (
        <a
          href={fileUrl(result.report_pdf)}
          target="_blank"
          rel="noreferrer"
          className="btn-primary"
          style={{ display: "inline-block", marginTop: 20, textDecoration: "none" }}
        >
          Download PDF report
        </a>
      )}
    </div>
  );
}
