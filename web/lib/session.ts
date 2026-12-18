/**
 * Karaoke session: one continuous recording with n cues, cut into n takes afterwards.
 *
 *   time 0          lead-in        cue 1                cue 2
 *   |----------------|=====bar=====|-------gap-------|=====bar=====| ...
 *                    ^ the reader starts the word when the bar's front reaches the marker
 *
 * Take i is the audio from (cue_i - PAD_BEFORE) to (cue_i + bar + padAfter). The padding is
 * for timing mistakes, not for the word itself (the bar already scales with syllables and speed):
 *   before: readers react to the marker, so they start late if anything; 0.5 s is enough.
 *   after:  long or slow words drift and final vowels fade out, so it grows with the bar,
 *           capped so a take never reaches into the next one.
 */

import type { Speed, SyllablePart } from "./api";

export const MIN_GAP = 2; // seconds
export const PAD_BEFORE = 0.5; // seconds kept before each bar
const AFTER_SHARE = 0.4; // seconds kept after a bar = 40% of the bar, at least 0.5 s
export const LEAD_IN = 3; // seconds before the first cue, to get ready

export interface SessionPlan {
  count: number;
  gap: number;
  bar: number; // seconds the reader has for the word
  padAfter: number; // seconds kept after each bar
  cues: number[]; // start of each bar, in seconds from the start of the recording
  total: number; // how long to record
}

/**
 * The speed standard: seconds per SHORT syllable (CV). Other shapes count more: a long vowel
 * about 1.8, a closed syllable 1.3 (SHAPE_WEIGHT in ml/src/cool_qul/labels.py; the server sends
 * each syllable's weight and the word's total as "units"). The reader sees it as a table and as
 * the bar; Python judges "asked normal, sounded fast" against the same numbers.
 */
export const SECONDS_PER_SYLLABLE: Record<Speed, number> = { slow: 0.6, normal: 0.35, fast: 0.22 };
export const ONE_SYLLABLE = 0.5; // a single syllable, said once clearly (no speed asked)
export const BREATH = 0.3; // room to start and end the word, half before and half after

/** How long one reading should take. units = the word's length in short syllables. */
export function barSeconds(units: number, speed: Speed | null): number {
  const n = Math.max(1, units);
  const speech = speed ? n * SECONDS_PER_SYLLABLE[speed] : n * ONE_SYLLABLE;
  return Math.round(Math.min(3, speech + BREATH) * 10) / 10;
}

export interface Segment extends SyllablePart {
  start: number; // seconds from the start of the bar
  end: number;
}

/** Split a bar into syllables, each as long as its weight. */
export function syllableSegments(parts: SyllablePart[], bar: number): Segment[] {
  const total = parts.reduce((a, p) => a + p.weight, 0) || 1;
  const speech = Math.max(0.1, bar - BREATH);
  let at = BREATH / 2;
  return parts.map((p) => {
    const len = (p.weight / total) * speech;
    const seg = { ...p, start: at, end: at + len };
    at += len;
    return seg;
  });
}

export function planSession(count: number, gap: number, bar: number): SessionPlan {
  const n = Math.max(1, Math.round(count));
  const g = Math.max(MIN_GAP, gap);
  const cues = Array.from({ length: n }, (_, i) => LEAD_IN + i * (bar + g));
  const padAfter = Math.min(Math.max(0.5, AFTER_SHARE * bar), g - PAD_BEFORE - 0.1);
  return { count: n, gap: g, bar, padAfter, cues, total: cues[n - 1] + bar + padAfter + 0.3 };
}

/** Cut the continuous recording into one take per cue: PAD_BEFORE before the bar, padAfter after. */
export function sliceTakes(samples: Float32Array, rate: number, plan: SessionPlan): Float32Array[] {
  return plan.cues.map((cue) => {
    const from = Math.max(0, Math.floor((cue - PAD_BEFORE) * rate));
    const to = Math.min(samples.length, Math.ceil((cue + plan.bar + plan.padAfter) * rate));
    return samples.slice(from, to);
  });
}
