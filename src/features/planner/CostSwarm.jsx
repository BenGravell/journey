import { useLayoutEffect, useRef } from 'react';
import { Card } from '@astryxdesign/core/Card';
import { plannerCostTerms } from './costTerms.js';

const chartWidth = 210;
const slotWidth = chartWidth / plannerCostTerms.length;
const plotTop = 5;
const plotHeight = 100;
const trackWidth = slotWidth - 16;
const trackLeft = -trackWidth / 2;
const trackRight = trackWidth / 2;
const dotRadius = 2.2;
const caretDepth = 6;
const caretOuterHalfHeight = dotRadius + caretDepth / Math.tan(Math.PI / 3);
const caretPoints = [trackLeft, trackRight].map((inner) => {
  const outer = inner + Math.sign(inner) * caretDepth;
  return `${inner},${-dotRadius} ${outer},${-caretOuterHalfHeight} ${outer},${caretOuterHalfHeight} ${inner},${dotRadius}`;
});
const swarmLanes = [0, -5, 5, -10, 10, -15, 15];
const iconSize = 32;
const contribution = (path, term) => path.costTerms[term] * (term === 'progress' ? 1 : -1);
const format = new Intl.NumberFormat(undefined, {
  maximumFractionDigits: 2,
  signDisplay: 'exceptZero',
});

const columns = plannerCostTerms.map(({ term, limit, Icon }, index) => {
  const position = (value) => {
    const magnitude = Math.max(0, Math.min(limit, term === 'progress' ? value : -value));
    const fraction =
      term === 'progress' ? 1 - magnitude / limit : Math.log1p(magnitude) / Math.log1p(limit);
    return plotTop + 5 + fraction * (plotHeight - 10);
  };

  return { term, Icon, position, center: (index + 0.5) * slotWidth };
});

// Bins only assign horizontal lanes. Keep every candidate at its exact cost.
function drawCandidates(ctx, paths, costColors, ink, palette) {
  const lanes = columns.map(() => new Uint32Array(Math.ceil(plotHeight / 5) + 1));
  for (const path of paths) {
    const color = costColors.get(path);
    if (!palette.has(color)) {
      ctx.fillStyle = `color-mix(in srgb, ${color} 84%, ${ink})`;
      palette.set(color, ctx.fillStyle);
    } else {
      ctx.fillStyle = palette.get(color);
    }
    for (let i = 0; i < columns.length; i++) {
      const { term, position, center } = columns[i];
      const y = position(contribution(path, term));
      const lane = lanes[i][Math.round(y / 5)]++;
      const x = center + swarmLanes[lane % swarmLanes.length];
      ctx.beginPath();
      ctx.arc(x, y, dotRadius, 0, 2 * Math.PI);
      ctx.fill();
    }
  }
}

// Share the SVG coordinate system so resizing and letterboxing keep the marks aligned.
function CandidateDots({ paths, costColors }) {
  const ref = useRef(null);
  const ink = useRef(null);
  const palette = useRef(new Map());
  const height = plotHeight + 2 * plotTop;
  const scale = Math.max(2, Math.ceil(window.devicePixelRatio));
  useLayoutEffect(() => {
    const canvas = ref.current;
    ink.current ??= getComputedStyle(canvas).color;
    const ctx = canvas.getContext('2d');
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    ctx.clearRect(0, 0, chartWidth, height);
    drawCandidates(ctx, paths, costColors, ink.current, palette.current);
  }, [paths, costColors, height, scale]);
  return (
    <foreignObject width={chartWidth} height={height} pointerEvents="none" aria-hidden="true">
      <canvas
        ref={ref}
        className="highway-cost-dots"
        data-count={paths.length}
        width={chartWidth * scale}
        height={height * scale}
        style={{
          display: 'block',
          width: '100%',
          height: '100%',
          color: 'var(--color-text-primary)',
        }}
      />
    </foreignObject>
  );
}

export default function CostSwarm({ selected, candidates, costColors }) {
  const paths = candidates.filter((path) => path !== selected);

  return (
    <Card className="highway-chart-card" variant="muted" padding={2}>
      <span className="highway-metric-label">Costs</span>
      <svg
        className="highway-cost-chart"
        viewBox={`0 0 ${chartWidth} 140`}
        role="img"
        aria-label={
          selected
            ? `Trajectory score contributions. Selected trajectory: ${plannerCostTerms.map(({ term, label }) => `${label} ${format.format(contribution(selected, term))}`).join(', ')}.`
            : 'Trajectory score contributions. Play the simulation to see candidates.'
        }
      >
        {columns.map(({ term, Icon, center, position }) => {
          const value = selected ? contribution(selected, term) : null;
          const primaryY = value === null ? null : position(value);
          return (
            <g key={term} data-cost-term={term} transform={`translate(${center} 0)`}>
              <rect
                className="highway-cost-track"
                x={trackLeft}
                y={plotTop}
                width={trackWidth}
                height={plotHeight}
              />
              {primaryY !== null && (
                <g className="highway-cost-primary" transform={`translate(0 ${primaryY})`}>
                  {caretPoints.map((points) => (
                    <polygon key={points} className="highway-cost-caret" points={points} />
                  ))}
                </g>
              )}
              <Icon
                x={-iconSize / 2}
                y={plotTop + plotHeight + 3}
                size={iconSize}
                aria-hidden="true"
              />
            </g>
          );
        })}
        <CandidateDots paths={paths} costColors={costColors} />
      </svg>
    </Card>
  );
}
