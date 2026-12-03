import { useEffect, useState } from "react";
import {
  BarChart, Bar, XAxis, YAxis, Tooltip, Legend, CartesianGrid,
  ResponsiveContainer, PieChart, Pie, Cell,
} from "recharts";
import { getAnalytics } from "../api";
import { CLASS_ORDER, SEVERITY_HEX } from "../severity";

export default function AnalyticsDashboard({ refreshKey }) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    setLoading(true);
    getAnalytics().then(setData).finally(() => setLoading(false));
  }, [refreshKey]);

  if (loading) return <div className="panel empty-state">Loading analytics…</div>;
  if (!data || data.total_records === 0) {
    return (
      <div className="panel empty-state">
        No screenings logged yet. Run an analysis to start populating this dashboard.
      </div>
    );
  }

  const ageGroupOrder = ["0-17", "18-30", "31-45", "46-60", "61-75", "76+"];
  const ageChartData = ageGroupOrder
    .filter((ag) => data.by_age_group[ag])
    .map((ag) => ({ age_group: ag, ...data.by_age_group[ag] }));

  const genderChartData = Object.entries(data.by_gender).map(([gender, dist]) => ({
    gender, ...dist,
  }));

  const severityPieData = CLASS_ORDER.map((c) => ({
    name: c, value: data.severity_distribution[c] || 0,
  })).filter((d) => d.value > 0);

  const avgAgeData = CLASS_ORDER.filter(
    (c) => data.average_age_by_severity[c] !== null
  ).map((c) => ({ severity: c, avg_age: data.average_age_by_severity[c] }));

  return (
    <>
      <div className="stat-row">
        <StatCard value={data.total_records} label="Total screenings" />
        <StatCard value={data.most_affected_age_group || "—"} label="Most affected age group" />
        <StatCard
          value={data.most_affected_age_group_referable_rate !== null
            ? `${data.most_affected_age_group_referable_rate}%` : "—"}
          label="Referable rate in that group"
        />
        <StatCard value={data.severity_distribution["Referable DR"] || 0} label="Referable DR cases" />
      </div>

      <div className="grid-2">
        <div className="panel">
          <h3 className="chart-title">DR severity by age group</h3>
          <ResponsiveContainer width="100%" height={280}>
            <BarChart data={ageChartData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#DBD7CC" />
              <XAxis dataKey="age_group" tick={{ fontSize: 12, fontFamily: "IBM Plex Sans" }} />
              <YAxis allowDecimals={false} tick={{ fontSize: 12, fontFamily: "IBM Plex Sans" }} />
              <Tooltip />
              <Legend wrapperStyle={{ fontSize: 12 }} />
              {CLASS_ORDER.map((c) => (
                <Bar key={c} dataKey={c} stackId="a" fill={SEVERITY_HEX[c]} name={c} />
              ))}
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="panel">
          <h3 className="chart-title">Overall severity distribution</h3>
          <ResponsiveContainer width="100%" height={280}>
            <PieChart>
              <Pie
                data={severityPieData}
                dataKey="value"
                nameKey="name"
                cx="50%"
                cy="50%"
                outerRadius={95}
                label={(d) => `${d.name}: ${d.value}`}
              >
                {severityPieData.map((d) => <Cell key={d.name} fill={SEVERITY_HEX[d.name]} />)}
              </Pie>
              <Tooltip />
            </PieChart>
          </ResponsiveContainer>
        </div>

        <div className="panel">
          <h3 className="chart-title">DR severity by gender</h3>
          <ResponsiveContainer width="100%" height={280}>
            <BarChart data={genderChartData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#DBD7CC" />
              <XAxis dataKey="gender" tick={{ fontSize: 12, fontFamily: "IBM Plex Sans" }} />
              <YAxis allowDecimals={false} tick={{ fontSize: 12, fontFamily: "IBM Plex Sans" }} />
              <Tooltip />
              <Legend wrapperStyle={{ fontSize: 12 }} />
              {CLASS_ORDER.map((c) => (
                <Bar key={c} dataKey={c} stackId="a" fill={SEVERITY_HEX[c]} name={c} />
              ))}
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="panel">
          <h3 className="chart-title">Average patient age by severity grade</h3>
          <ResponsiveContainer width="100%" height={280}>
            <BarChart data={avgAgeData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#DBD7CC" />
              <XAxis dataKey="severity" tick={{ fontSize: 12, fontFamily: "IBM Plex Sans" }} />
              <YAxis tick={{ fontSize: 12, fontFamily: "IBM Plex Sans" }} />
              <Tooltip />
              <Bar dataKey="avg_age" name="Average age">
                {avgAgeData.map((d) => <Cell key={d.severity} fill={SEVERITY_HEX[d.severity]} />)}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </>
  );
}

function StatCard({ value, label }) {
  return (
    <div className="stat-card">
      <div className="value">{value}</div>
      <div className="label">{label}</div>
    </div>
  );
}
