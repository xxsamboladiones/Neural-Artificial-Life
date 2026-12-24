import React from "react";

interface LossPoint {
  loss: number;
  label?: string;
}

export function LossChart({
  points,
  title = "Histórico da Função de Perda",
}: {
  points: LossPoint[];
  title?: string;
}) {
  if (!points.length) {
    return (
      <div className="chart-empty">
        <span>{title}</span>
        <p className="muted">
          Nenhum registro de perda ainda. Converse no chat ou execute um
          experimento para registrar perdas reais.
        </p>
      </div>
    );
  }

  const ordered = [...points].reverse().slice(-60);
  const w = 360;
  const h = 110;
  const pad = 12;

  const losses = ordered.map((p) => p.loss);
  const minL = Math.min(...losses);
  const maxL = Math.max(...losses);
  const span = maxL - minL || 1;

  const coords = ordered.map((p, i) => {
    const x =
      ordered.length === 1
        ? w / 2
        : pad + (i / (ordered.length - 1)) * (w - pad * 2);
    const y = h - pad - ((p.loss - minL) / span) * (h - pad * 2);
    return { x, y, loss: p.loss };
  });

  const pathD = coords
    .map((c, i) => `${i === 0 ? "M" : "L"} ${c.x.toFixed(1)} ${c.y.toFixed(1)}`)
    .join(" ");

  const latest = ordered[ordered.length - 1].loss;
  const first = ordered[0].loss;
  const trend = latest <= first ? "Convergindo" : "Oscilando";

  return (
    <div className="loss-chart">
      <div className="chart-head">
        <span>{title}</span>
        <small>
          Atual: <strong>{latest.toFixed(5)}</strong> · {trend}
        </small>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} role="img" aria-label={title}>
        <line
          x1={pad}
          y1={h - pad}
          x2={w - pad}
          y2={h - pad}
          stroke="#23344d"
          strokeWidth="1"
        />
        <line
          x1={pad}
          y1={pad}
          x2={pad}
          y2={h - pad}
          stroke="#23344d"
          strokeWidth="1"
        />
        <path d={pathD} fill="none" stroke="#4fe0af" strokeWidth="2" />
        {coords.map((c, i) => (
          <circle key={i} cx={c.x} cy={c.y} r="2.2" fill="#7ff0c9">
            <title>Perda: {c.loss.toFixed(6)}</title>
          </circle>
        ))}
      </svg>
    </div>
  );
}
