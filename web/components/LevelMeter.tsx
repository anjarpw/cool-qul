"use client";

import { useEffect, useRef, useState } from "react";

/**
 * Live microphone level while recording, plus a comment on the voice.
 *
 * Every animation frame it reads the input (Web Audio AnalyserNode on the same stream that is
 * being recorded) and measures the peak and RMS of the last ~40 ms.
 *   - background level = the quietest RMS seen, rising slowly
 *   - voice = RMS clearly above the background
 *   - comment, from the loudest voice peak of the last 1.5 s:
 *       under 10% of full scale -> too quiet (same threshold as the saved-take warning)
 *       98% or more             -> too loud, clipping
 *       otherwise               -> good
 * onPeak gets the peak of every frame, so a caller can judge each take (session mode).
 */

export const QUIET_PEAK = 0.1;
const CLIP_PEAK = 0.98;
const WINDOW_MS = 1500;

type Verdict = "listening" | "quiet" | "good" | "loud";

const TEXT: Record<Verdict, string> = {
  listening: "Listening… say the word",
  quiet: "Too quiet: move closer to the microphone or raise its input level",
  good: "Good level",
  loud: "Too loud: it is clipping, move back a little",
};

/** 0..1 sample peak -> 0..100% of the meter, on a decibel scale from -60 dB to 0 dB. */
const toMeter = (peak: number) => Math.max(0, Math.min(100, ((20 * Math.log10(peak + 1e-9)) + 60) / 60 * 100));

export default function LevelMeter({
  stream, onPeak,
}: { stream: MediaStream | null; onPeak?: (peak: number, voice: boolean) => void }) {
  const [level, setLevel] = useState(0); // current peak, 0..1
  const [verdict, setVerdict] = useState<Verdict>("listening");
  const onPeakRef = useRef(onPeak);
  onPeakRef.current = onPeak;

  useEffect(() => {
    if (!stream) return;
    const ctx = new AudioContext();
    const source = ctx.createMediaStreamSource(stream);
    const analyser = ctx.createAnalyser();
    analyser.fftSize = 2048; // about 40 ms at 48 kHz
    source.connect(analyser);
    const buf = new Float32Array(analyser.fftSize);

    let background = Infinity;
    const voicePeaks: { at: number; peak: number }[] = [];
    let frame = 0;

    const tick = () => {
      analyser.getFloatTimeDomainData(buf);
      let peak = 0;
      let sum = 0;
      for (let i = 0; i < buf.length; i++) {
        const v = Math.abs(buf[i]);
        if (v > peak) peak = v;
        sum += buf[i] * buf[i];
      }
      const rms = Math.sqrt(sum / buf.length);
      background = Math.min(background * 1.002, Math.max(rms, 1e-5)); // follows the quietest level
      const voice = rms > Math.max(background * 4, 0.002);

      const now = performance.now();
      if (voice) voicePeaks.push({ at: now, peak });
      while (voicePeaks.length && now - voicePeaks[0].at > WINDOW_MS) voicePeaks.shift();
      const recent = voicePeaks.reduce((m, p) => Math.max(m, p.peak), 0);

      setLevel(peak);
      setVerdict(voicePeaks.length === 0 ? "listening" : recent >= CLIP_PEAK ? "loud" : recent < QUIET_PEAK ? "quiet" : "good");
      onPeakRef.current?.(peak, voice);
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => {
      cancelAnimationFrame(frame);
      source.disconnect();
      ctx.close();
    };
  }, [stream]);

  if (!stream) return null;
  const pct = toMeter(level);
  const zone = level >= CLIP_PEAK ? "loud" : level < QUIET_PEAK ? "quiet" : "good";
  return (
    <div className="level">
      <div className="meter" role="meter" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(level * 100)}
        aria-label="microphone level">
        <div className={`fill ${zone}`} style={{ width: `${pct}%` }} />
        <div className="tick" style={{ left: `${toMeter(QUIET_PEAK)}%` }} title="10%: below this is too quiet" />
        <span className="value">{Math.round(level * 100)}%</span>
      </div>
      <p className={`level-comment ${verdict}`}>{TEXT[verdict]}</p>
    </div>
  );
}
