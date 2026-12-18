"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import Spectrogram from "@/components/Spectrogram";
import {
  deleteRecording, loadSpectrogram, nextPrompt, recentRecordings, saveTake, wavFileUrl,
  type Prompt, type Recording, type SavedRecording, type Speed,
} from "@/lib/api";
import { fromBuckwalter, isBuckwalter } from "@/lib/buckwalter";
import type { Matrix } from "@/lib/npy";
import { encodeWav, peak, toMono16k } from "@/lib/wav";

type Phase = "idle" | "recording" | "review" | "saving" | "saved";

const MAX_SECONDS = 4;
const SPEED_TEXT: Record<Speed, string> = {
  slow: "Read it slowly",
  normal: "Read it at normal speed",
  fast: "Read it quickly",
};

export default function RecordPage() {
  const [prompt, setPrompt] = useState<Prompt | null>(null);
  const [phase, setPhase] = useState<Phase>("idle");
  const [wav, setWav] = useState<Blob | null>(null);
  const [wavUrl, setWavUrl] = useState<string | null>(null);
  const [different, setDifferent] = useState(false);
  const [label, setLabel] = useState("");
  const [saved, setSaved] = useState<SavedRecording | null>(null);
  const [spec, setSpec] = useState<Matrix | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [recent, setRecent] = useState<Recording[]>([]);
  const [viewing, setViewing] = useState<{ rec: Recording; spec: Matrix } | null>(null);

  const recorder = useRef<MediaRecorder | null>(null);
  const stopTimer = useRef<number | null>(null);

  const loadPrompt = useCallback(async () => {
    setError(null);
    setSaved(null);
    setSpec(null);
    setWav(null);
    setWavUrl(null);
    setDifferent(false);
    setPhase("idle");
    try {
      const p = await nextPrompt();
      setPrompt(p);
      setLabel(p.prompt_bw);
    } catch (e) {
      setError(`Cannot reach the recording server: ${(e as Error).message}`);
    }
  }, []);

  const loadRecent = useCallback(async () => {
    try {
      setRecent(await recentRecordings(10));
    } catch {
      /* the prompt error already explains it */
    }
  }, []);

  useEffect(() => {
    loadPrompt();
    loadRecent();
  }, [loadPrompt, loadRecent]);

  async function startRecording() {
    setError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        // keep the raw sound: browser clean-up changes exactly what the model should learn
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      });
      const rec = new MediaRecorder(stream);
      const chunks: Blob[] = [];
      rec.ondataavailable = (e) => chunks.push(e.data);
      rec.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        try {
          const samples = await toMono16k(new Blob(chunks, { type: rec.mimeType }));
          if (peak(samples) < 0.01) {
            setError("Nothing was heard. Check the microphone and try again.");
            setPhase("idle");
            return;
          }
          const blob = encodeWav(samples);
          setWav(blob);
          setWavUrl(URL.createObjectURL(blob));
          setPhase("review");
        } catch (e) {
          setError(`Could not read the recording: ${(e as Error).message}`);
          setPhase("idle");
        }
      };
      recorder.current = rec;
      rec.start();
      setPhase("recording");
      stopTimer.current = window.setTimeout(stopRecording, MAX_SECONDS * 1000);
    } catch (e) {
      setError(`Microphone not available: ${(e as Error).message}`);
    }
  }

  function stopRecording() {
    if (stopTimer.current) window.clearTimeout(stopTimer.current);
    if (recorder.current?.state === "recording") recorder.current.stop();
  }

  async function save() {
    if (!wav || !prompt) return;
    const said = different ? label.trim() : prompt.prompt_bw;
    if (!said || !isBuckwalter(said)) {
      setError("The corrected text must be Buckwalter, e.g. katabo");
      return;
    }
    setPhase("saving");
    setError(null);
    try {
      const row = await saveTake(wav, said, prompt.speed_asked);
      setSaved(row);
      setSpec(await loadSpectrogram(row));
      setPhase("saved");
      loadRecent();
    } catch (e) {
      setError(`Not saved: ${(e as Error).message}`);
      setPhase("review");
    }
  }

  async function discardSaved() {
    if (!saved) return;
    await deleteRecording(saved.record_id);
    loadRecent();
    setSaved(null);
    setSpec(null);
    setPhase(wav ? "review" : "idle");
  }

  async function view(rec: Recording) {
    try {
      setViewing({ rec, spec: await loadSpectrogram(rec) });
    } catch (e) {
      setError((e as Error).message);
    }
  }

  // Keyboard: Space = record / stop, Enter = save, then next
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement).tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "BUTTON") return;
      if (e.code === "Space") {
        e.preventDefault();
        if (phase === "recording") stopRecording();
        else if (phase === "idle" || phase === "review") startRecording();
      } else if (e.code === "Enter") {
        if (phase === "review") save();
        else if (phase === "saved") loadPrompt();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  return (
    <main>
      <header>
        <h1>cool-qul · recording</h1>
      </header>

      {prompt && (
        <section className="card">
          <div className="progress">
            <span>{prompt.total_recorded} saved so far · this one {prompt.recorded}×</span>
            <span className="speed">
              {prompt.speed_asked ? SPEED_TEXT[prompt.speed_asked] : "Say it once, clearly"}
            </span>
          </div>

          <p className="arabic">{prompt.prompt_ar}</p>
          <p className="bw">{prompt.prompt_bw}</p>
          <p className="sounds">
            {prompt.sounds.join(" ")} · {prompt.syllables} syllable{prompt.syllables === 1 ? "" : "s"}
          </p>

          <div className="controls">
            {phase === "recording" ? (
              <button className="record on" onClick={stopRecording}>■ Stop</button>
            ) : (
              <button className="record" onClick={startRecording} disabled={phase === "saving" || phase === "saved"}>
                ● {phase === "review" ? "Record again" : "Record"}
              </button>
            )}
            {phase === "review" && <button className="primary" onClick={save}>Save</button>}
            {phase === "saved" && (
              <>
                <button className="primary" onClick={loadPrompt}>Next →</button>
                <button onClick={discardSaved}>Delete this take</button>
              </>
            )}
            <button onClick={loadPrompt} disabled={phase === "recording" || phase === "saving"}>Skip</button>
          </div>
          <p className="hint">Space: record / stop · Enter: save, then next · stops by itself after {MAX_SECONDS} s</p>

          {wavUrl && phase !== "saved" && (
            <div className="controls">
              <audio src={wavUrl} controls />
            </div>
          )}

          {phase === "review" && (
            <div className="different">
              <label>
                <input type="checkbox" checked={different} onChange={(e) => setDifferent(e.target.checked)} />{" "}
                I said it differently (e.g. stopped on the last letter)
              </label>
              {different && (
                <>
                  <input type="text" value={label} onChange={(e) => setLabel(e.target.value)} />
                  <span className="preview">{isBuckwalter(label) ? fromBuckwalter(label) : "not Buckwalter"}</span>
                </>
              )}
            </div>
          )}

          {saved && (
            <div className="result">
              <div className="msg ok">
                Saved <b>{saved.label}</b> · {saved.duration_ms} ms after trimming · {saved.frames} × 40
                {saved.speed ? ` · asked ${saved.speed}` : ""}
              </div>
              {saved.warnings.map((w) => (
                <div key={w} className="msg warn">⚠ {w}</div>
              ))}
              {spec && <Spectrogram spec={spec} />}
              <audio src={wavFileUrl(saved)} controls style={{ width: "100%", marginTop: 8 }} />
            </div>
          )}

          {error && <div className="msg bad">{error}</div>}
        </section>
      )}

      {!prompt && error && <div className="msg bad">{error}</div>}

      <h2>Latest takes</h2>
      <table>
        <thead>
          <tr><th>Label</th><th>Buckwalter</th><th>Speed</th><th>Saved</th><th /><th /></tr>
        </thead>
        <tbody>
          {recent.map((r) => (
            <tr key={r.record_id} className={viewing?.rec.record_id === r.record_id ? "selected" : ""}>
              <td className="ar">{r.label_ar}</td>
              <td>{r.label}</td>
              <td>{r.speed ?? "–"}</td>
              <td>{r.created_at.replace("T", " ")}</td>
              <td><audio src={wavFileUrl(r)} controls preload="none" style={{ height: 28 }} /></td>
              <td><button onClick={() => view(r)}>Spectrogram</button></td>
            </tr>
          ))}
        </tbody>
      </table>

      {viewing && (
        <section className="card">
          <div className="progress">
            <span><b>{viewing.rec.label}</b> · {viewing.rec.label_ar}</span>
            <span>{viewing.rec.path_to_wav}</span>
          </div>
          <Spectrogram spec={viewing.spec} />
        </section>
      )}
    </main>
  );
}
