"use client";

import { useEffect, useRef, useState } from "react";
import LevelMeter, { QUIET_PEAK as METER_QUIET } from "@/components/LevelMeter";
import { saveTake, type Prompt, type Speed } from "@/lib/api";
import {
  LEAD_IN, MIN_GAP, PAD_BEFORE, barSeconds, planSession, sliceTakes, syllableSegments, type SessionPlan,
} from "@/lib/session";
import { SAMPLE_RATE, encodeWav, peak, toMono16k } from "@/lib/wav";

/**
 * Karaoke-style session: the same word n times in one continuous recording.
 * Bars move from right to left; say the word when a bar's front reaches the marker line.
 * Afterwards the recording is cut into n takes (bar +- 0.5 s), reviewed, and saved together
 * under one recording_session id.
 */

const VISIBLE_SECONDS = 6; // how much time the lane shows

/**
 * Two lane styles:
 *   roman:  romanized syllables, bars move right to left, marker on the left
 *   arabic: Arabic syllables, bars move left to right, marker on the right, so the word's
 *           first syllable is at the bar's leading (right) edge, the way Arabic is read
 */
type Lane = "arabic" | "roman";
const MARKER: Record<Lane, number> = { roman: 25, arabic: 75 }; // % from the left
const QUIET_PEAK = 0.1;

type Phase = "setup" | "recording" | "review" | "saving" | "done";

interface Take {
  samples: Float32Array;
  url: string;
  peak: number;
  keep: boolean;
  result?: string; // after saving: "saved" or the reason it was refused
  ok?: boolean;
}

function useStoredNumber(key: string, initial: number) {
  const [value, setValue] = useState(initial);
  useEffect(() => {
    const saved = Number(localStorage.getItem(key));
    if (saved) setValue(saved);
  }, [key]);
  return [value, (v: number) => { setValue(v); localStorage.setItem(key, String(v)); }] as const;
}

export default function SessionRecorder({
  prompt, label, onSaved, onNext,
}: { prompt: Prompt; label: string; onSaved: () => void; onNext: () => void }) {
  const [count, setCount] = useStoredNumber("coolqul.session.count", 10);
  const [gap, setGap] = useStoredNumber("coolqul.session.gap", 2);
  const [lane, setLaneState] = useState<Lane>("arabic");
  useEffect(() => {
    if (localStorage.getItem("coolqul.session.lane") === "roman") setLaneState("roman");
  }, []);
  const setLane = (l: Lane) => { setLaneState(l); localStorage.setItem("coolqul.session.lane", l); };
  const [phase, setPhase] = useState<Phase>("setup");
  const [t, setT] = useState(0);
  const [takes, setTakes] = useState<Take[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [stream, setStream] = useState<MediaStream | null>(null);
  const [notes, setNotes] = useState<{ take: number; text: string; kind: string }[]>([]);

  const bar = barSeconds(prompt.units, prompt.speed_asked);
  const plan: SessionPlan = planSession(count, gap, bar);
  const segments = syllableSegments(prompt.syllable_parts, bar);

  const recorder = useRef<MediaRecorder | null>(null);
  const frame = useRef(0);
  const stopTimer = useRef<number | null>(null);
  const cancelled = useRef(false);
  const t0 = useRef(0);
  const takePeak = useRef<number[]>([]); // loudest voice in each bar, while recording

  // a new word starts a new session
  useEffect(() => reset(), [prompt.prompt_bw]); // eslint-disable-line react-hooks/exhaustive-deps

  function reset() {
    takes.forEach((tk) => URL.revokeObjectURL(tk.url));
    setTakes([]);
    setError(null);
    setT(0);
    setPhase("setup");
  }

  async function start() {
    setError(null);
    cancelled.current = false;
    const run = plan; // freeze the plan for this run
    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      });
    } catch (e) {
      setError(`Microphone not available: ${(e as Error).message}`);
      return;
    }
    const rec = new MediaRecorder(stream);
    const chunks: Blob[] = [];
    rec.ondataavailable = (e) => chunks.push(e.data);
    rec.onstart = () => {
      // time 0 of the recording = time 0 of the moving bars
      t0.current = performance.now();
      takePeak.current = run.cues.map(() => 0);
      setNotes([]);
      let noted = 0;
      const tick = () => {
        const now = (performance.now() - t0.current) / 1000;
        setT(now);
        // a bar (plus its tail) is over: comment on how that take sounded
        while (noted < run.cues.length && now > run.cues[noted] + run.bar + run.padAfter) {
          const pk = takePeak.current[noted];
          const n = noted + 1;
          const note = pk === 0 ? { text: `Take ${n}: no voice heard`, kind: "bad" }
            : pk < METER_QUIET ? { text: `Take ${n}: quiet (${Math.round(pk * 100)}%)`, kind: "warn" }
            : pk >= 0.98 ? { text: `Take ${n}: clipped`, kind: "warn" }
            : { text: `Take ${n}: good (${Math.round(pk * 100)}%)`, kind: "ok" };
          setNotes((ns) => [...ns, { take: n, ...note }]);
          noted++;
        }
        if (rec.state === "recording") frame.current = requestAnimationFrame(tick);
      };
      frame.current = requestAnimationFrame(tick);
      stopTimer.current = window.setTimeout(() => rec.state === "recording" && rec.stop(), run.total * 1000);
    };
    rec.onstop = async () => {
      cancelAnimationFrame(frame.current);
      stream.getTracks().forEach((tr) => tr.stop());
      setStream(null);
      if (cancelled.current) {
        setPhase("setup");
        return;
      }
      try {
        const samples = await toMono16k(new Blob(chunks, { type: rec.mimeType }));
        const pieces = sliceTakes(samples, SAMPLE_RATE, run);
        setTakes(pieces.map((p) => {
          const level = peak(p);
          return { samples: p, url: URL.createObjectURL(encodeWav(p)), peak: level, keep: level >= 0.01 };
        }));
        setPhase("review");
      } catch (e) {
        setError(`Could not read the recording: ${(e as Error).message}`);
        setPhase("setup");
      }
    };
    recorder.current = rec;
    setT(0);
    setStream(stream);
    setPhase("recording");
    rec.start();
  }

  function cancel() {
    cancelled.current = true;
    if (stopTimer.current) window.clearTimeout(stopTimer.current);
    if (recorder.current?.state === "recording") recorder.current.stop();
  }

  async function saveAll() {
    const session = crypto.randomUUID();
    setPhase("saving");
    const next = [...takes];
    for (let i = 0; i < next.length; i++) {
      if (!next[i].keep) continue;
      try {
        await saveTake(encodeWav(next[i].samples), label, prompt.speed_asked as Speed | null, session);
        next[i] = { ...next[i], ok: true, result: "saved" };
      } catch (e) {
        next[i] = { ...next[i], ok: false, result: (e as Error).message };
      }
      setTakes([...next]);
    }
    setPhase("done");
    onSaved();
  }

  const kept = takes.filter((tk) => tk.keep).length;
  const saved = takes.filter((tk) => tk.ok).length;
  const pct = 100 / VISIBLE_SECONDS; // % of the lane per second
  const active = plan.cues.findIndex((c) => t >= c && t <= c + plan.bar);
  const nextCue = plan.cues.findIndex((c) => c > t);
  // which syllable the marker is on, inside the active bar
  const inBar = active >= 0 ? t - plan.cues[active] : -1;
  const nowSyllable = segments.findIndex((sg) => inBar >= sg.start && inBar < sg.end);

  return (
    <div className="session">
      {phase === "setup" && (
        <>
          <div className="session-settings">
            <label>
              Record
              <input type="number" min={1} max={50} value={count}
                onChange={(e) => setCount(Math.max(1, Math.min(50, Number(e.target.value) || 1)))} />
              times
            </label>
            <label>
              Gap
              <input type="number" min={MIN_GAP} max={10} step={0.5} value={gap}
                onChange={(e) => setGap(Math.max(MIN_GAP, Math.min(10, Number(e.target.value) || MIN_GAP)))} />
              s (min {MIN_GAP})
            </label>
            <label>
              Lane
              <select value={lane} onChange={(e) => setLane(e.target.value as Lane)}>
                <option value="arabic">Arabic, moving right →</option>
                <option value="roman">Romanized, moving left ←</option>
              </select>
            </label>
            <span className="meta">
              each bar {plan.bar.toFixed(1)} s · kept per take: {PAD_BEFORE} s before, {plan.padAfter.toFixed(2)} s after ·
              takes about {Math.ceil(plan.total)} s
            </span>
          </div>
          <div className="controls">
            <button className="record" onClick={start}>● Start session</button>
            <button onClick={onNext}>Skip word</button>
          </div>
          <p className="hint">
            Say the word when a bar reaches the line, then stay quiet until the next one.
            The first bar arrives after {LEAD_IN} s.
          </p>
        </>
      )}

      {phase === "recording" && (
        <>
          <div className={`lane ${lane}`}>
            <div className="marker" style={{ left: `${MARKER[lane]}%` }} />
            {plan.cues.map((c, i) => {
              const width = plan.bar * pct;
              // the bar's front edge reaches the marker at time c
              const left = lane === "roman"
                ? MARKER.roman + (c - t) * pct
                : MARKER.arabic - (c - t) * pct - width;
              if (left > 100 || left + width < 0) return null;
              const state = t > c + plan.bar ? "past" : i === active ? "now" : "";
              return (
                <div key={i} className={`cue ${state}`} style={{ left: `${left}%`, width: `${width}%` }}>
                  {segments.map((sg, k) => {
                    const sung = i === active && inBar >= sg.end;
                    const singing = i === active && k === nowSyllable;
                    const from = `${(sg.start / plan.bar) * 100}%`;
                    return (
                      <div key={k} className={`syl ${sung ? "sung" : ""} ${singing ? "singing" : ""}`}
                        style={{ [lane === "roman" ? "left" : "right"]: from,
                                 width: `${((sg.end - sg.start) / plan.bar) * 100}%` }}>
                        {lane === "roman" ? sg.text : <span dir="rtl" lang="ar">{sg.arabic}</span>}
                      </div>
                    );
                  })}
                </div>
              );
            })}
          </div>
          <p className="cue-status">
            {active >= 0
              ? <>
                  <b className={`syl-now ${lane}`} dir={lane === "arabic" ? "rtl" : undefined}>
                    {nowSyllable < 0 ? "…" : lane === "arabic" ? segments[nowSyllable].arabic : segments[nowSyllable].text}
                  </b>{" "}· {active + 1} / {plan.count}
                </>
              : nextCue >= 0
                ? <>Next: {nextCue + 1} / {plan.count} in {(plan.cues[nextCue] - t).toFixed(1)} s</>
                : <>Finishing…</>}
          </p>
          <LevelMeter
            stream={stream}
            onPeak={(pk, voice) => {
              if (!voice) return;
              const now = (performance.now() - t0.current) / 1000;
              plan.cues.forEach((c, i) => {
                if (now >= c - PAD_BEFORE && now <= c + plan.bar + plan.padAfter) {
                  takePeak.current[i] = Math.max(takePeak.current[i] ?? 0, pk);
                }
              });
            }}
          />
          {notes.length > 0 && (
            <p className="take-notes">
              {notes.slice(-3).map((n) => <span key={n.take} className={`${n.kind}-text`}>{n.text}</span>)}
            </p>
          )}
          <div className="controls">
            <button onClick={cancel}>Cancel</button>
          </div>
        </>
      )}

      {(phase === "review" || phase === "saving" || phase === "done") && (
        <>
          <p className="meta">
            {takes.length} takes cut from the session: each bar plus {PAD_BEFORE} s before and {plan.padAfter.toFixed(2)} s after.
            {phase === "review" && " Untick any take that went wrong, then save."}
          </p>
          <table className="takes">
            <tbody>
              {takes.map((tk, i) => (
                <tr key={tk.url} className={tk.keep ? "" : "dropped"}>
                  <td>
                    <input type="checkbox" checked={tk.keep} disabled={phase !== "review"}
                      onChange={(e) => setTakes(takes.map((x, j) => (j === i ? { ...x, keep: e.target.checked } : x)))} />
                  </td>
                  <td>{i + 1}</td>
                  <td><audio src={tk.url} controls preload="none" style={{ height: 28 }} /></td>
                  <td className={tk.peak < QUIET_PEAK ? "warn-text" : ""}>
                    {Math.round(tk.peak * 100)}%{tk.peak < 0.01 ? " silent" : tk.peak < QUIET_PEAK ? " quiet" : ""}
                  </td>
                  <td className={tk.ok === false ? "bad-text" : "ok-text"}>{tk.result ?? ""}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="controls">
            {phase === "review" && (
              <>
                <button className="primary" onClick={saveAll} disabled={kept === 0}>Save {kept} takes</button>
                <button onClick={reset}>Discard and record again</button>
              </>
            )}
            {phase === "saving" && <button disabled>Saving…</button>}
            {phase === "done" && (
              <>
                <span className="meta">{saved} of {kept} saved</span>
                <button className="primary" onClick={onNext}>Next word →</button>
                <button onClick={reset}>Record this word again</button>
              </>
            )}
          </div>
        </>
      )}

      {error && <div className="msg bad">{error}</div>}
    </div>
  );
}
