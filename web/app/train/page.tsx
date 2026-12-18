"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import LevelMeter from "@/components/LevelMeter";
import Spectrogram from "@/components/Spectrogram";
import TrainingChart from "@/components/TrainingChart";
import {
  hear, listRuns, listWords, startTraining, stopTraining, trainingStatus,
  type Heard, type Run, type TrainingStatus, type WordInfo,
} from "@/lib/api";
import { encodeWav, peak, toMono16k } from "@/lib/wav";

/**
 * Train and test.
 * Train: the Python server trains in the background on every saved take; about 15% of the takes
 * are held out (never trained on) to measure the error. Each run is kept with its best model.
 * Test: say a word into the microphone and see what the chosen run's model hears. Nothing is saved.
 */

const MAX_SECONDS = 4.25;
const LIVE = ["running", "stopping"];

const pct = (v: number | null | undefined) => (v === null || v === undefined ? "—" : `${Math.round(v * 100)}%`);
const when = (iso: string) => iso.replace("T", " ").slice(0, 16);
const sure = (p: number) => (p >= 0.8 ? "sure" : p >= 0.5 ? "unsure" : "doubt");

export default function TrainPage() {
  const [status, setStatus] = useState<TrainingStatus | null>(null);
  const [runs, setRuns] = useState<Run[]>([]);
  const [runId, setRunId] = useState<string | null>(null);
  const [epochs, setEpochs] = useState(150);
  const [lr, setLr] = useState(0.001);
  const [batchSize, setBatchSize] = useState(8);
  const [error, setError] = useState<string | null>(null);

  const current = status?.current && "run_id" in status.current ? status.current : null;
  const live = current !== null && LIVE.includes(current.status);

  const refresh = useCallback(async () => {
    try {
      const [s, r] = await Promise.all([trainingStatus(), listRuns()]);
      setStatus(s);
      setRuns(r);
      setRunId((id) => (id && r.some((x) => x.run_id === id && x.has_model) ? id : r.find((x) => x.has_model)?.run_id ?? null));
      setError(null);
    } catch (e) {
      setError(`Cannot reach the Python server: ${(e as Error).message}`);
    }
  }, []);

  useEffect(() => { refresh(); }, [refresh]);
  useEffect(() => {                                 // follow a training while it runs
    if (!live) return;
    const t = window.setInterval(refresh, 1000);
    return () => window.clearInterval(t);
  }, [live, refresh]);

  async function start() {
    try {
      await startTraining(epochs, lr, batchSize);
      await refresh();
    } catch (e) {
      setError((e as Error).message);
    }
  }

  async function stop() {
    await stopTraining().catch(() => {});
    await refresh();
  }

  const last = current?.history?.at(-1);

  return (
    <main>
      <header><h1>Train &amp; test</h1></header>
      {error && <div className="msg bad">{error}</div>}

      <section className="card">
        <h2 style={{ marginTop: 0 }}>Train</h2>
        {status && (
          <p className="meta">
            {status.data.takes} takes of {status.data.words} words: {status.data.train_takes} to train on,{" "}
            {status.data.val_takes} held out to measure the error (the same takes every run).
          </p>
        )}
        <div className="train-form">
          <label>Epochs <input type="number" min={1} max={1000} value={epochs} disabled={live}
            onChange={(e) => setEpochs(Number(e.target.value))} /></label>
          <label>Learning rate <input type="number" min={0.00001} max={0.1} step={0.0001} value={lr} disabled={live}
            onChange={(e) => setLr(Number(e.target.value))} /></label>
          <label>Batch size <input type="number" min={1} max={64} value={batchSize} disabled={live}
            onChange={(e) => setBatchSize(Number(e.target.value))} /></label>
          {live
            ? <button onClick={stop} disabled={current?.status === "stopping"}>
                {current?.status === "stopping" ? "Stopping…" : "Stop"}
              </button>
            : <button className="primary" onClick={start} disabled={!status?.data.takes}>Start training</button>}
        </div>

        {current && (
          <>
            <p className="train-line">
              <b>{current.run_id}</b> · <span className={`status ${current.status}`}>{current.status}</span> ·
              epoch {current.epoch}/{current.epochs}
              {last && <> · loss {last.loss.toFixed(3)} · held-out error {pct(last.val_error)}</>}
              {current.best_epoch !== null && <> · best {pct(current.best_val_error)} at epoch {current.best_epoch}</>}
            </p>
            {current.message && <div className="msg bad">{current.message}</div>}
            {live && <div className="rec-bar"><div style={{ width: `${(current.epoch / current.epochs) * 100}%` }} /></div>}
            {(current.history?.length ?? 0) > 0 &&
              <TrainingChart history={current.history!} epochs={current.epochs} bestEpoch={current.best_epoch} />}
            <p className="meta">
              The first 10–20 epochs often sit at 85–100% error: the model is still outputting
              &ldquo;nothing&rdquo; (blank) everywhere. That is normal; it drops once it starts hearing sounds.
              Loss is what training pushes down. Held-out error is (wrong + missing + extra sounds) ÷ sounds, on takes
              the model never trained on: that is the number that matters. The model from the best epoch is kept.
            </p>
          </>
        )}
      </section>

      <section className="card">
        <h2 style={{ marginTop: 0 }}>Runs</h2>
        {runs.length === 0 ? <p className="meta">No runs yet.</p> : (
          <table className="runs">
            <thead>
              <tr><th>Test with</th><th>Run</th><th>Status</th><th>Takes</th><th>Words</th><th>Epochs</th><th>Batch</th><th>Best error</th></tr>
            </thead>
            <tbody>
              {runs.map((r) => (
                <tr key={r.run_id} className={r.run_id === runId ? "chosen" : ""}>
                  <td>
                    <input type="radio" name="run" checked={r.run_id === runId} disabled={!r.has_model}
                      onChange={() => setRunId(r.run_id)} aria-label={`test with ${r.run_id}`} />
                  </td>
                  <td>{when(r.created_at)}</td>
                  <td><span className={`status ${r.status}`}>{r.status}</span></td>
                  <td>{r.takes}</td>
                  <td>{r.words}</td>
                  <td>{r.epoch}/{r.epochs}</td>
                  <td>{r.batch_size}</td>
                  <td>{pct(r.best_val_error)}{r.best_epoch !== null && <span className="meta"> @{r.best_epoch}</span>}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
        <p className="meta">Runs are kept in <code>ml/outputs/runs/</code>; delete a folder there to remove one.</p>
      </section>

      <TestCard runId={runId} />
    </main>
  );
}

// ---- test: say a word, see what the model hears ---------------------------

function TestCard({ runId }: { runId: string | null }) {
  const [words, setWords] = useState<WordInfo[]>([]);
  const [expected, setExpected] = useState("");
  const [phase, setPhase] = useState<"idle" | "recording" | "hearing">("idle");
  const [stream, setStream] = useState<MediaStream | null>(null);
  const [result, setResult] = useState<Heard | null>(null);
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [elapsed, setElapsed] = useState(0);
  const [cursor, setCursor] = useState<number | null>(null);
  const recorder = useRef<MediaRecorder | null>(null);
  const timer = useRef<number | undefined>(undefined);
  const player = useRef<HTMLAudioElement>(null);

  useEffect(() => { listWords().then(setWords).catch(() => {}); }, []);

  async function record() {
    if (!runId) return;
    setError(null);
    try {
      const s = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      });
      const rec = new MediaRecorder(s);
      const chunks: Blob[] = [];
      rec.ondataavailable = (e) => chunks.push(e.data);
      rec.onstop = async () => {
        s.getTracks().forEach((t) => t.stop());
        setStream(null);
        window.clearTimeout(timer.current);
        try {
          const samples = await toMono16k(new Blob(chunks, { type: rec.mimeType }));
          if (peak(samples) < 0.01) {
            setError("Nothing was heard. Check the microphone and try again.");
            setPhase("idle");
            return;
          }
          const wav = encodeWav(samples);
          setAudioUrl((old) => { if (old) URL.revokeObjectURL(old); return URL.createObjectURL(wav); });
          setPhase("hearing");
          setResult(await hear(runId, wav, expected));
        } catch (e) {
          setError((e as Error).message);
        }
        setPhase("idle");
      };
      recorder.current = rec;
      rec.start();
      setStream(s);
      setPhase("recording");
      const started = performance.now();
      const tick = () => {
        const t = (performance.now() - started) / 1000;
        setElapsed(Math.min(t, MAX_SECONDS));
        if (rec.state === "recording") requestAnimationFrame(tick);
      };
      requestAnimationFrame(tick);
      timer.current = window.setTimeout(() => rec.state === "recording" && rec.stop(), MAX_SECONDS * 1000);
    } catch (e) {
      setError(`Microphone not available: ${(e as Error).message}`);
    }
  }

  const spec = useMemo(() => result && {
    rows: result.spectrogram.rows, cols: result.spectrogram.cols, data: Float32Array.from(result.spectrogram.data),
  }, [result]);

  function play() {
    const a = player.current;
    if (!a) return;
    a.currentTime = 0;
    a.play();
    const tick = () => { setCursor(a.currentTime); if (!a.paused) requestAnimationFrame(tick); else setCursor(null); };
    requestAnimationFrame(tick);
  }

  const exp = result?.expected;

  return (
    <section className="card">
      <h2 style={{ marginTop: 0 }}>Test</h2>
      {!runId ? <p className="meta">Train a run first: the test needs a model.</p> : (
        <>
          <p className="meta">Testing with run <b>{runId}</b>. Say one word; nothing is saved.</p>
          <div className="train-form">
            <label>I will say
              <select value={expected} onChange={(e) => setExpected(e.target.value)} disabled={phase !== "idle"}>
                <option value="">(anything, no check)</option>
                {words.map((w) => <option key={w.prompt_bw} value={w.prompt_bw}>{w.prompt_ar}  {w.prompt_bw}</option>)}
              </select>
            </label>
            {phase === "recording"
              ? <button onClick={() => recorder.current?.stop()}>Stop</button>
              : <button className="primary" onClick={record} disabled={phase !== "idle"}>
                  {phase === "hearing" ? "Listening…" : "● Record"}
                </button>}
          </div>
          {phase === "recording" && (
            <>
              <div className="rec-bar"><div style={{ width: `${(elapsed / MAX_SECONDS) * 100}%` }} /></div>
              <LevelMeter stream={stream} />
            </>
          )}
          {error && <div className="msg bad">{error}</div>}

          {result && spec && (
            <div className="heard">
              <div className="heard-main">
                <div>
                  <div className="meta">Heard</div>
                  <div className="heard-ar">{result.arabic || "—"}</div>
                  <code>{result.buckwalter || "(nothing)"}</code>
                </div>
                {exp && (
                  <div className={`verdict ${exp.match ? "ok" : "bad"}`}>
                    {exp.match ? "✓ matches" : `✗ ${exp.errors} sound${exp.errors === 1 ? "" : "s"} off`}
                    <div className="meta">expected <span className="ar-inline">{exp.arabic}</span> {exp.syllables.join(" · ")}</div>
                  </div>
                )}
              </div>
              <div className="syl-row">
                {result.syllables.map((s, i) => <span key={i} className="syl-chip">{s}</span>)}
              </div>
              <div className="sound-row" title="each sound with how sure the model is">
                {result.sounds.map((s, i) => (
                  <span key={i} className={`sound-chip ${sure(s.p)}`}>{s.sound}<small>{Math.round(s.p * 100)}%</small></span>
                ))}
              </div>

              <Spectrogram spec={spec} cursor={cursor} />
              <div className="meta">What the model picked in each 40 ms slice, lined up with the spectrogram:</div>
              <div className="slice-strip" title="what the model picked in each 40 ms slice (· = blank)">
                {result.slices.map((s, i) => (
                  <span key={i} className={s.label === "_" ? "blank" : sure(s.p)}
                    style={{ width: `${(4 / spec.rows) * 100}%` }}>
                    {s.label === "_" ? "·" : s.label}
                  </span>
                ))}
              </div>
              <p className="meta">
                · = blank (nothing new in that slice). Repeats merge into one sound. Consonant head: {result.consonants.join(" ") || "—"} · vowel head:{" "}
                {result.vowels.join(" ") || "—"} · {result.duration_ms} ms
              </p>
              {result.problems.map((p) => <div key={p} className="msg warn">{p}</div>)}
              {audioUrl && (
                <>
                  <button onClick={play} style={{ alignSelf: "flex-start" }}>▶ Play the take</button>
                  <audio ref={player} src={audioUrl} preload="auto" />
                </>
              )}
            </div>
          )}
        </>
      )}
    </section>
  );
}
