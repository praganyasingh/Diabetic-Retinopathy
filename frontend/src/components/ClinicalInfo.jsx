export default function ClinicalInfo({ info, isReferable }) {
  if (!info) return null;

  return (
    <div className="clinical-section">
      <p style={{ color: "var(--ink-soft)", fontSize: "0.92rem" }}>{info.summary}</p>

      <div
        className="referral-note"
        style={{
          background: isReferable ? "var(--status-alert-bg)" : "var(--status-ok-bg)",
          color: isReferable ? "var(--status-alert)" : "var(--status-ok)",
        }}
      >
        {isReferable ? "⚠ " : "✓ "}
        {info.referral_urgency} — {info.recommended_follow_up}
      </div>

      <h3>Symptoms</h3>
      <ul>
        {info.symptoms.map((s, i) => <li key={i}>{s}</li>)}
      </ul>

      <h3>Treatment</h3>
      <ul>
        {info.treatment.map((s, i) => <li key={i}>{s}</li>)}
      </ul>

      <h3>Complications if left untreated</h3>
      <ul>
        {info.complications_if_untreated.map((s, i) => <li key={i}>{s}</li>)}
      </ul>

      <p style={{ fontSize: "0.78rem", color: "var(--ink-soft)", marginTop: 14 }}>
        This is AI-assisted screening support, not a diagnosis. Please confirm with an
        ophthalmologist, especially for any referable result.
      </p>
    </div>
  );
}
