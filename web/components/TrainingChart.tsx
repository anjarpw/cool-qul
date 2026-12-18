"use client";

import type { EpochInfo } from "@/lib/api";

/**
 * Loss (left scale) and held-out error (right scale, %) per epoch, as two lines.
 * The x axis always spans all planned epochs, so you can see how far training has come.
 */

const W = 640, H = 220, L = 44, R = 44, T = 14, B = 28;

function niceMax(x: number) {
  if (!(x > 0)) return 1;
  const p = 10 ** Math.floor(Math.log10(x));
  return [1, 2, 2.5, 5, 10].map((m) => m * p).find((m) => m >= x) ?? 10 * p;
}

export default function TrainingChart({ history, epochs, bestEpoch }: {
  history: EpochInfo[]; epochs: number; bestEpoch: number | null;
}) {
  const lossMax = niceMax(Math.max(...history.map((h) => h.loss), 0));
  const errs = history.map((h) => h.val_error).filter((v): v is number => v !== null);
  const errMax = Math.max(1, niceMax(Math.max(...errs, 0)));
  const x = (e: number) => L + ((e - 1) / Math.max(epochs - 1, 1)) * (W - L - R);
  const yLoss = (v: number) => T + (1 - v / lossMax) * (H - T - B);
  const yErr = (v: number) => T + (1 - v / errMax) * (H - T - B);
  const path = (pts: [number, number][]) => pts.map(([a, b], i) => `${i ? "L" : "M"}${a.toFixed(1)},${b.toFixed(1)}`).join("");
  const lossPts = history.map((h) => [x(h.epoch), yLoss(h.loss)] as [number, number]);
  const errPts = history.filter((h) => h.val_error !== null).map((h) => [x(h.epoch), yErr(h.val_error!)] as [number, number]);
  const ticks = [0, 0.25, 0.5, 0.75, 1];
  const xTicks = [...new Set([1, Math.round(epochs / 4), Math.round(epochs / 2), Math.round((3 * epochs) / 4), epochs])].filter((e) => e >= 1);

  return (
    <figure className="chart">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Loss and held-out error per epoch">
        {ticks.map((t) => (
          <g key={t}>
            <line x1={L} x2={W - R} y1={T + (1 - t) * (H - T - B)} y2={T + (1 - t) * (H - T - B)} className="grid" />
            <text x={L - 6} y={T + (1 - t) * (H - T - B) + 4} textAnchor="end" className="tick">{+(t * lossMax).toFixed(2)}</text>
            <text x={W - R + 6} y={T + (1 - t) * (H - T - B) + 4} className="tick">{Math.round(t * errMax * 100)}%</text>
          </g>
        ))}
        {xTicks.map((e) => (
          <text key={e} x={x(e)} y={H - 8} textAnchor="middle" className="tick">{e}</text>
        ))}
        {bestEpoch !== null && <line x1={x(bestEpoch)} x2={x(bestEpoch)} y1={T} y2={H - B} className="best-line" />}
        <path d={path(lossPts)} className="line loss" />
        <path d={path(errPts)} className="line err" />
        {lossPts.length > 0 && <circle cx={lossPts.at(-1)![0]} cy={lossPts.at(-1)![1]} r={3} className="dot loss" />}
        {errPts.length > 0 && <circle cx={errPts.at(-1)![0]} cy={errPts.at(-1)![1]} r={3} className="dot err" />}
      </svg>
      <figcaption>
        <span className="key loss" /> loss (left) <span className="key err" /> held-out error (right)
        {bestEpoch !== null && <> · <span className="key best" /> best, kept</>} · epoch across
      </figcaption>
    </figure>
  );
}
