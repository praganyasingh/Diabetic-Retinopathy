import { useState } from "react";
import UploadForm from "./components/UploadForm";
import ResultView from "./components/ResultView";
import AnalyticsDashboard from "./components/AnalyticsDashboard";
import ReferralNetworkView from "./components/ReferralNetworkView";
import { analyzeImage } from "./api";

export default function App() {
  const [tab, setTab] = useState("analyze");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [refreshKey, setRefreshKey] = useState(0);

  async function handleSubmit(payload) {
    setLoading(true);
    setError(null);
    try {
      const data = await analyzeImage(payload);
      setResult(data);
      setRefreshKey((k) => k + 1);
    } catch (err) {
      setError(
        err?.response?.data?.detail ||
          "Analysis failed. Check that the backend server is running."
      );
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="app-shell">
      <header className="masthead">
        <div className="masthead-brand">
          DR Screening
          <span>Explainable AI referral support</span>
        </div>
        <nav className="masthead-nav">
          <button className={tab === "analyze" ? "active" : ""} onClick={() => setTab("analyze")}>
            Analyze
          </button>
          <button className={tab === "analytics" ? "active" : ""} onClick={() => setTab("analytics")}>
            Analytics
          </button>
          <button className={tab === "network" ? "active" : ""} onClick={() => setTab("network")}>
            Referral network
          </button>
        </nav>
        <div className="masthead-note">
          A screening aid, not a diagnosis. Findings require confirmation by an ophthalmologist.
        </div>
      </header>

      <main className="main">
        {tab === "analyze" && (
          <>
            <h1 className="page-title">Analyze a retinal image</h1>
            <p className="page-subtitle">
              Upload a fundus photo with the patient's age and gender to get a DR
              severity grade, explainability views, and treatment guidance.
            </p>

            <div className="panel">
              <UploadForm onSubmit={handleSubmit} loading={loading} error={error} />
            </div>

            {result && (
              <div style={{ marginTop: 18 }}>
                <ResultView result={result} />
              </div>
            )}
          </>
        )}

        {tab === "analytics" && (
          <>
            <h1 className="page-title">Screening analytics</h1>
            <p className="page-subtitle">
              Aggregated across every screening logged by this app — which age
              groups and genders are most affected, and how severity trends by age.
            </p>
            <AnalyticsDashboard refreshKey={refreshKey} />
          </>
        )}

        {tab === "network" && (
          <>
            <h1 className="page-title">Referral network</h1>
            <p className="page-subtitle">
              Villages, PHCs, and hospitals modeled as a graph — used to route referable
              patients to the right facility and spot overloaded PHCs.
            </p>
            <ReferralNetworkView />
          </>
        )}
      </main>
    </div>
  );
}
