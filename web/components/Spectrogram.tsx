"use client";

import { useEffect, useRef, useState } from "react";
import type { Matrix } from "@/lib/npy";

/**
 * Draws a spectrogram [frames x 40] on a canvas: time across, mel bands up (low at the bottom),
 * a faint line every 40 ms (one model slice). Hover shows the time, band and value.
 */

const CELL_W = 5; // px per 10 ms frame
const CELL_H = 6; // px per mel band

// dark -> bright, a short "magma"-like ramp
const RAMP: [number, number, number][] = [
  [0, 0, 4], [40, 11, 84], [101, 21, 110], [159, 42, 99], [212, 72, 66], [245, 125, 21], [250, 193, 39], [252, 255, 164],
];

function colour(t: number): [number, number, number] {
  const x = Math.min(1, Math.max(0, t)) * (RAMP.length - 1);
  const i = Math.min(RAMP.length - 2, Math.floor(x));
  const f = x - i;
  const [a, b] = [RAMP[i], RAMP[i + 1]];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}

export default function Spectrogram({ spec }: { spec: Matrix }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [hover, setHover] = useState<string | null>(null);

  useEffect(() => {
    const el = canvas.current;
    if (!el) return;
    const { rows, cols, data } = spec;
    el.width = rows * CELL_W;
    el.height = cols * CELL_H;
    const ctx = el.getContext("2d")!;

    // colour scale: 2nd to 98th percentile, so one loud click does not wash everything out
    const sorted = Float32Array.from(data).sort();
    const lo = sorted[Math.floor(sorted.length * 0.02)];
    const hi = sorted[Math.floor(sorted.length * 0.98)];

    const img = ctx.createImageData(el.width, el.height);
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const [R, G, B] = colour((data[r * cols + c] - lo) / (hi - lo || 1));
        for (let dy = 0; dy < CELL_H; dy++) {
          const y = (cols - 1 - c) * CELL_H + dy; // low bands at the bottom
          for (let dx = 0; dx < CELL_W; dx++) {
            const p = (y * el.width + r * CELL_W + dx) * 4;
            img.data[p] = R; img.data[p + 1] = G; img.data[p + 2] = B; img.data[p + 3] = 255;
          }
        }
      }
    }
    ctx.putImageData(img, 0, 0);

    ctx.strokeStyle = "rgba(255,255,255,0.25)";
    for (let r = 0; r <= rows; r += 4) {
      ctx.beginPath();
      ctx.moveTo(r * CELL_W + 0.5, 0);
      ctx.lineTo(r * CELL_W + 0.5, el.height);
      ctx.stroke();
    }
  }, [spec]);

  function onMove(e: React.MouseEvent<HTMLCanvasElement>) {
    const box = e.currentTarget.getBoundingClientRect();
    const r = Math.floor(((e.clientX - box.left) / box.width) * spec.rows);
    const c = spec.cols - 1 - Math.floor(((e.clientY - box.top) / box.height) * spec.cols);
    if (r < 0 || r >= spec.rows || c < 0 || c >= spec.cols) return;
    const v = spec.data[r * spec.cols + c];
    setHover(`${r * 10} ms · slice ${Math.floor(r / 4) + 1} · band ${c + 1} · ${v.toFixed(2)}`);
  }

  const slices = Math.floor(spec.rows / 4);
  return (
    <figure className="spectrogram">
      <div className="scroll">
        <canvas ref={canvas} onMouseMove={onMove} onMouseLeave={() => setHover(null)} />
      </div>
      <figcaption>
        {hover ?? `${spec.rows} × ${spec.cols} · ${spec.rows * 10} ms · ${slices} slices of 40 ms · low bands at the bottom`}
      </figcaption>
    </figure>
  );
}
