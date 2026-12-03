import { useEffect, useState } from "react";
import { getNetwork, getReferral } from "../api";
import NetworkGraph from "./NetworkGraph";

export default function ReferralNetworkView() {
  const [network, setNetwork] = useState(null);
  const [loading, setLoading] = useState(true);
  const [selectedVillage, setSelectedVillage] = useState("");
  const [route, setRoute] = useState(null);

  useEffect(() => {
    getNetwork().then(setNetwork).finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    if (!selectedVillage) {
      setRoute(null);
      return;
    }
    getReferral(selectedVillage).then(setRoute).catch(() => setRoute(null));
  }, [selectedVillage]);

  if (loading) return <div className="panel empty-state">Loading referral network…</div>;
  if (!network) return <div className="panel empty-state">Could not load the referral network.</div>;

  return (
    <>
      <div className="panel">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 12 }}>
          <h3 className="chart-title" style={{ margin: 0 }}>
            Village → PHC → Hospital network
          </h3>
          <select
            value={selectedVillage}
            onChange={(e) => setSelectedVillage(e.target.value)}
            style={{
              fontFamily: "inherit", fontSize: "0.88rem", padding: "8px 10px",
              border: "1px solid var(--line)", borderRadius: 4, background: "var(--paper)",
            }}
          >
            <option value="">Trace a route from a village…</option>
            {network.villages.map((v) => (
              <option key={v} value={v}>{v}</option>
            ))}
          </select>
        </div>

        <p style={{ fontSize: "0.82rem", color: "var(--ink-soft)", margin: "8px 0 4px" }}>
          Synthetic network (invented distances) demonstrating the referral-routing analysis.
          Slate dots are villages, brown are PHCs, navy are hospitals. {network.data_mode === "real" ? "Real facility and village locations; distances are estimated road km and links follow the referral hierarchy (not observed patient flows)." : "Synthetic demo data."}
        </p>

        <NetworkGraph
          nodes={network.graph.nodes}
          edges={network.graph.edges}
          highlightPath={route?.route || []}
        />

        {route && (
          <div className="referral-note" style={{ background: "var(--accent-soft)", color: "var(--accent)" }}>
            <strong>{route.village}</strong> → {route.route.slice(1).join(" → ")} —{" "}
            {route.total_distance_km} km to {route.recommended_facility}
          </div>
        )}
      </div>

      <div className="grid-2">
        <div className="panel">
          <h3 className="chart-title">PHC referral load (betweenness centrality)</h3>
          <p style={{ fontSize: "0.82rem", color: "var(--ink-soft)", marginTop: -6 }}>
            Higher means more referral paths pass through that PHC — a useful signal for where
            to prioritize staff or equipment.
          </p>
          <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "0.88rem", marginTop: 10 }}>
            <thead>
              <tr style={{ textAlign: "left", color: "var(--ink-soft)", fontSize: "0.78rem" }}>
                <th style={{ padding: "6px 0" }}>PHC</th>
                <th>Villages served</th>
                <th>Centrality</th>
              </tr>
            </thead>
            <tbody>
              {network.phc_centrality.map((row, i) => (
                <tr key={row.phc} style={{ borderTop: "1px solid var(--line)" }}>
                  <td style={{ padding: "8px 0", fontWeight: i === 0 ? 700 : 400 }}>
                    {row.phc}{i === 0 && " ⚠"}
                  </td>
                  <td style={{ fontFamily: "var(--mono)" }}>{row.villages_served}</td>
                  <td style={{ fontFamily: "var(--mono)" }}>{row.betweenness_centrality}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="panel">
          <h3 className="chart-title">Catchment communities</h3>
          <p style={{ fontSize: "0.82rem", color: "var(--ink-soft)", marginTop: -6 }}>
            Villages that naturally cluster together — useful for planning where to run a
            screening camp.
          </p>
          {network.catchment_communities.map((c) => (
            <div key={c.community_id} style={{ marginTop: 12 }}>
              <div style={{ fontSize: "0.85rem", fontWeight: 700 }}>
                Catchment {c.community_id + 1} ({c.size} nodes)
              </div>
              <div style={{ fontSize: "0.82rem", color: "var(--ink-soft)" }}>
                {c.members.join(", ")}
              </div>
            </div>
          ))}
        </div>
      </div>
    </>
  );
}
