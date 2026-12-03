export const CLASS_ORDER = ["Not Referable", "Referable DR"];

export const SEVERITY_HEX = {
  "Not Referable": "#3F6B4A",
  "Referable DR": "#8C2F2F",
};

export function severityColor(label) {
  return SEVERITY_HEX[label] || "#7A7A7A";
}
