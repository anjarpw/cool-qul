"use client";

import { useEffect, useRef, useState } from "react";
import Spectrogram from "@/components/Spectrogram";
import type { Matrix } from "@/lib/npy";

/**
 * An audio player and its spectrogram, linked: while playing, a vertical line moves across
 * the spectrogram; clicking the spectrogram plays from that point.
 *
 * The .wav and the .npy describe the same trimmed audio, so second t of playback is
 * frame t / 10 ms of the spectrogram.
 */
export default function PlayableSpectrogram({
  src, spec, autoPlay = false,
}: { src: string; spec: Matrix; autoPlay?: boolean }) {
  const audio = useRef<HTMLAudioElement>(null);
  const [time, setTime] = useState<number | null>(null);

  useEffect(() => {
    const el = audio.current;
    if (!el) return;
    let frame = 0;
    const tick = () => {
      setTime(el.currentTime);
      if (!el.paused && !el.ended) frame = requestAnimationFrame(tick);
    };
    const onPlay = () => { cancelAnimationFrame(frame); frame = requestAnimationFrame(tick); };
    const onStop = () => { cancelAnimationFrame(frame); setTime(el.currentTime); };
    const onEnded = () => { cancelAnimationFrame(frame); setTime(null); };
    el.addEventListener("play", onPlay);
    el.addEventListener("pause", onStop);
    el.addEventListener("seeked", onStop);
    el.addEventListener("ended", onEnded);
    if (autoPlay) el.play().catch(() => {});
    return () => {
      cancelAnimationFrame(frame);
      el.removeEventListener("play", onPlay);
      el.removeEventListener("pause", onStop);
      el.removeEventListener("seeked", onStop);
      el.removeEventListener("ended", onEnded);
    };
  }, [src, autoPlay]);

  function seek(seconds: number) {
    const el = audio.current;
    if (!el) return;
    el.currentTime = seconds;
    el.play();
  }

  return (
    <div>
      <Spectrogram spec={spec} cursor={time} onSeek={seek} />
      <audio ref={audio} src={src} controls style={{ width: "100%", marginTop: 8 }} />
    </div>
  );
}
