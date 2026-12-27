const LANES = [
  { x: 110, title: "Server A", about: "has the run" },
  { x: 350, title: "Checkpointer", about: "shared by all" },
  { x: 590, title: "Server B", about: "gets the stop request" },
];

/** How a stop gets from one server to another. The list below it in the page says the same in words. */
export function StopPath() {
  const [run, saver, request] = LANES.map(({ x }) => x);
  const accent = "var(--ifm-color-primary)";
  const arrow = (from: number, to: number, y: number, label: string, color = "currentColor", dashed = false) => {
    const way = Math.sign(to - from);
    return (
      <g stroke={color} fill={color}>
        <line x1={from + way * 8} x2={to - way * 16} y1={y} y2={y} strokeWidth="2" strokeDasharray={dashed ? "5 5" : undefined} />
        <path d={`M${to - way * 8} ${y} l${-way * 11} -6 v12 z`} stroke="none" />
        <text x={(from + to) / 2} y={y - 9} textAnchor="middle" stroke="none">
          {label}
        </text>
      </g>
    );
  };
  return (
    <svg viewBox="0 0 700 350" role="img" className="stop-path" aria-label="A stop goes from server B through the checkpointer to server A">
      {LANES.map(({ x, title, about }) => (
        <g key={title} fill="currentColor">
          <line x1={x} x2={x} y1="58" y2="340" stroke="currentColor" opacity="0.3" />
          <text x={x} y="20" textAnchor="middle" fontWeight="700">
            {title}
          </text>
          <text x={x} y="42" textAnchor="middle" opacity="0.7">
            {about}
          </text>
        </g>
      ))}
      <rect x={run - 7} y="66" width="14" height="208" rx="4" fill={accent} opacity="0.55" />
      {arrow(run, saver, 100, "a stop? no", undefined, true)}
      {arrow(run, saver, 150, "a stop? no", undefined, true)}
      {arrow(request, saver, 188, "saves a stop", accent)}
      {arrow(run, saver, 226, "a stop? yes", accent)}
      <text x={run + 18} y="272" fill={accent} fontWeight="700">
        ends the model or tool
      </text>
      <circle cx={run} cy="312" r="5" fill="currentColor" />
      <text x={run + 18} y="317" fill="currentColor">
        the stream ends normally
      </text>
    </svg>
  );
}
