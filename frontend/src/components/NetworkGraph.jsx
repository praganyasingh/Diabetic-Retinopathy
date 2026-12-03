const WIDTH = 640;
const HEIGHT = 460;
const PADDING = 40;

const NODE_STYLE = {
  village: { r: 5, fill: "#8B96A0" },
  phc: { r: 10, fill: "#93551B" },
  hospital: { r: 13, fill: "#223A52" },
};

export default function NetworkGraph({ nodes, edges, highlightPath = [] }) {
  if (!nodes || nodes.length === 0) return null;

  const xs = nodes.map((n) => n.x);
  const ys = nodes.map((n) => n.y);
  const minX = Math.min(...xs), maxX = Math.max(...xs);
  const minY = Math.min(...ys), maxY = Math.max(...ys);

  function scaleX(x) {
    if (maxX === minX) return WIDTH / 2;
    return PADDING + ((x - minX) / (maxX - minX)) * (WIDTH - 2 * PADDING);
  }
  function scaleY(y) {
    if (maxY === minY) return HEIGHT / 2;
    return PADDING + ((y - minY) / (maxY - minY)) * (HEIGHT - 2 * PADDING);
  }

  const positioned = Object.fromEntries(
    nodes.map((n) => [n.id, { ...n, sx: scaleX(n.x), sy: scaleY(n.y) }])
  );

  const highlightEdgeSet = new Set();
  for (let i = 0; i < highlightPath.length - 1; i++) {
    highlightEdgeSet.add(`${highlightPath[i]}|${highlightPath[i + 1]}`);
    highlightEdgeSet.add(`${highlightPath[i + 1]}|${highlightPath[i]}`);
  }
  const highlightNodeSet = new Set(highlightPath);

  return (
    <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} width="100%" height={HEIGHT}>
      {edges.map((e, i) => {
        const a = positioned[e.source];
        const b = positioned[e.target];
        if (!a || !b) return null;
        const isHighlighted = highlightEdgeSet.has(`${e.source}|${e.target}`);
        return (
          <line
            key={i}
            x1={a.sx} y1={a.sy} x2={b.sx} y2={b.sy}
            stroke={isHighlighted ? "#223A52" : "#DBD7CC"}
            strokeWidth={isHighlighted ? 3 : 1}
          />
        );
      })}

      {Object.values(positioned).map((n) => {
        const style = NODE_STYLE[n.type] || NODE_STYLE.village;
        const isHighlighted = highlightNodeSet.has(n.id);
        return (
          <g key={n.id}>
            <circle
              cx={n.sx}
              cy={n.sy}
              r={isHighlighted ? style.r + 3 : style.r}
              fill={style.fill}
              stroke={isHighlighted ? "#1C2330" : "none"}
              strokeWidth={isHighlighted ? 2 : 0}
            >
              <title>{n.id}</title>
            </circle>
            {(n.type === "phc" || n.type === "hospital") && (
              <text
                x={n.sx}
                y={n.sy - style.r - 6}
                fontSize="11"
                fontFamily="IBM Plex Sans, sans-serif"
                textAnchor="middle"
                fill="#1C2330"
                fontWeight={600}
              >
                {n.id}
              </text>
            )}
          </g>
        );
      })}
    </svg>
  );
}
