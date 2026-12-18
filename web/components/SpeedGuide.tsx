"use client";

import type { Speed, SyllablePart } from "@/lib/api";
import { BREATH, ONE_SYLLABLE, SECONDS_PER_SYLLABLE, barSeconds } from "@/lib/session";

/**
 * The speed standard: how long a word should take, by length and speed, plus how the current
 * word's target is worked out from its syllables.
 */
const SPEEDS: Speed[] = ["slow", "normal", "fast"];
const WEIGHTS: [string, string, number][] = [
  ["CV", "ba", 1.0], ["CVC", "him", 1.3], ["CVCC", "rabb", 1.6], ["CVV", "mā", 1.8], ["CVVC", "qāl", 2.1],
];

export default function SpeedGuide({
  parts, units, speed,
}: { parts: SyllablePart[]; units: number; speed: Speed | null }) {
  const target = barSeconds(units, speed);
  const per = speed ? SECONDS_PER_SYLLABLE[speed] : ONE_SYLLABLE;
  return (
    <details className="speed-guide">
      <summary>
        Target for this word: <b>about {target.toFixed(1)} s</b>
        {speed ? ` (${speed})` : " (said once, clearly)"} · how long should a word take?
      </summary>

      <p className="formula">
        {parts.map((p, i) => (
          <span key={i}>{i > 0 && " + "}<b>{p.text}</b> <span className="meta">{p.shape} ×{p.weight}</span></span>
        ))}
        {" "}= {units} short syllables × {per} s + {BREATH} s = <b>{target.toFixed(1)} s</b>
      </p>

      <table>
        <thead>
          <tr>
            <th>Short syllables</th>
            {SPEEDS.map((s) => (
              <th key={s} className={s === speed ? "here-col" : ""}>{s}<br /><span className="meta">{SECONDS_PER_SYLLABLE[s]} s each</span></th>
            ))}
          </tr>
        </thead>
        <tbody>
          {[1, 2, 3, 4].map((n) => (
            <tr key={n}>
              <td>{n}</td>
              {SPEEDS.map((s) => (
                <td key={s} className={s === speed ? "here-col" : ""}>{barSeconds(n, s).toFixed(1)} s</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>

      <p className="meta">
        A syllable counts by its shape:{" "}
        {WEIGHTS.map(([shape, ex, w], i) => (
          <span key={shape}>{i > 0 && " · "}{shape} ({ex}) ×{w}</span>
        ))}
        . Plus {BREATH} s to start and finish. Said on its own with no speed: {ONE_SYLLABLE} s per short syllable.
        In a session, each bar is exactly this long and split into its syllables.
      </p>
    </details>
  );
}
