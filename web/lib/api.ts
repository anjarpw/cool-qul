/**
 * Browser-side calls. Everything goes to this Next.js app's own /api routes:
 *   /api/takes            save a take (Next.js writes the .wav, Python does the rest)
 *   /api/files/<path>     read a .wav or .npy from the records folder
 *   /api/recordings, /api/prompts/next   passed through to the Python server
 */

import { parseNpy, type Matrix } from "./npy";

export type Speed = "slow" | "normal" | "fast";

export interface SyllablePart {
  text: string; // readable Latin, e.g. "yaf"
  arabic: string; // the same syllable in Arabic, e.g. "يَفْ" (with joiners to keep letter forms)
  shape: string; // CV, CVC, CVV, ...
  weight: number; // length in short syllables
}

export interface Prompt {
  prompt_bw: string;
  prompt_ar: string;
  sounds: string[];
  syllables: number;
  syllable_parts: SyllablePart[];
  units: number; // the word's length in short syllables
  speed_asked: Speed | null;
  recorded: number;
  total_recorded: number;
}

/** One row of the recordings table, plus the label in Arabic. */
export interface Recording {
  record_id: string;
  label: string; // Buckwalter
  path_to_wav: string; // relative to RECORDS_DIR
  speed: Speed | null;
  recording_session: string | null;
  created_at: string;
  label_ar: string;
}

/** What a save returns: the row plus details about the take. */
export interface SavedRecording extends Recording {
  sounds: string[];
  frames: number;
  duration_ms: number;
  warnings: string[];
}

async function check<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (body?.detail) detail = String(body.detail);
    } catch {
      /* not JSON */
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const wavFileUrl = (rec: Pick<Recording, "path_to_wav">) => `/api/files/${rec.path_to_wav}`;
export const npyUrl = (rec: Pick<Recording, "path_to_wav">) =>
  `/api/files/${rec.path_to_wav.replace(/\.wav$/, ".npy")}`;

export async function nextPrompt(): Promise<Prompt> {
  return check(await fetch("/api/prompts/next", { cache: "no-store" }));
}

export async function saveTake(
  wav: Blob, label: string, speed: Speed | null, session: string | null = null,
): Promise<SavedRecording> {
  const body = new FormData();
  body.append("audio", wav, "take.wav");
  body.append("label", label);
  body.append("speed", speed ?? "");
  body.append("recording_session", session ?? "");
  return check(await fetch("/api/takes", { method: "POST", body }));
}

export async function recentRecordings(limit = 10): Promise<Recording[]> {
  return check(await fetch(`/api/recordings?limit=${limit}`, { cache: "no-store" }));
}

export async function loadSpectrogram(rec: Pick<Recording, "path_to_wav">): Promise<Matrix> {
  const res = await fetch(npyUrl(rec), { cache: "no-store" });
  if (!res.ok) throw new Error(`spectrogram: ${res.status}`);
  return parseNpy(await res.arrayBuffer());
}

export async function deleteRecording(recordId: string): Promise<void> {
  await check(await fetch(`/api/recordings/${recordId}`, { method: "DELETE" }));
}


// ---- the word list (settings page) ----------------------------------------

export interface WordInfo extends Omit<Prompt, "speed_asked" | "total_recorded"> {
  section: string;
  /** preset: from the prompts file, can only be turned off. added: from Settings, can be removed. */
  source: "preset" | "added";
  /** turned-off words are kept but not offered for recording */
  active: boolean;
}

export interface WordCheck extends Omit<Prompt, "speed_asked" | "recorded" | "total_recorded"> {
  exists: boolean;
  /** e.g. "preset", "added, turned off"; null when not in the list */
  exists_as: string | null;
}

export async function listWords(): Promise<WordInfo[]> {
  return check(await fetch("/api/prompts", { cache: "no-store" }));
}

/** Returns the word's details, or throws with the reason it would be refused. */
export async function checkWord(text: string): Promise<WordCheck> {
  return check(await fetch(`/api/prompts/check?text=${encodeURIComponent(text)}`, { cache: "no-store" }));
}

export async function addWords(words: string[]): Promise<{
  added: WordCheck[];
  refused: { text: string; reason: string }[];
}> {
  return check(await fetch("/api/prompts", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ words }),
  }));
}

export async function removeWord(promptBw: string): Promise<void> {
  await check(await fetch("/api/prompts", {
    method: "DELETE", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ prompt_bw: promptBw }),
  }));
}

export async function setWordActive(promptBw: string, active: boolean): Promise<void> {
  await check(await fetch("/api/prompts", {
    method: "PATCH", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prompt_bw: promptBw, active }),
  }));
}

// ---- training and testing ---------------------------------------------------

export interface EpochInfo { epoch: number; loss: number; val_error: number | null }

export interface Run {
  run_id: string;
  created_at: string;
  status: "running" | "stopping" | "done" | "stopped" | "failed" | "interrupted";
  message: string;
  epochs: number;
  lr: number;
  batch_size: number;
  takes: number;
  train_takes: number;
  val_takes: number;
  words: number;
  epoch: number;
  best_val_error: number | null;
  best_epoch: number | null;
  has_model: boolean;
  history?: EpochInfo[];
}

export interface TrainingStatus {
  current: Run | { status: "idle" };
  data: { takes: number; train_takes: number; val_takes: number; words: number };
}

export interface Heard {
  run_id: string;
  sounds: { sound: string; p: number }[];
  syllables: string[];
  arabic: string;
  buckwalter: string;
  consonants: string[];
  vowels: string[];
  slices: { label: string; p: number }[];
  spectrogram: { rows: number; cols: number; data: number[] };
  duration_ms: number;
  problems: string[];
  peak: number;
  expected?: { buckwalter: string; arabic: string; sounds: string[]; syllables: string[]; errors: number; match: boolean };
}

export async function trainingStatus(): Promise<TrainingStatus> {
  return check(await fetch("/api/training", { cache: "no-store" }));
}

export async function startTraining(epochs: number, lr: number, batchSize = 8): Promise<Run> {
  return check(await fetch("/api/training", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ epochs, lr, batch_size: batchSize }),
  }));
}

export async function stopTraining(): Promise<Run> {
  return check(await fetch("/api/training/stop", { method: "POST" }));
}

export async function listRuns(): Promise<Run[]> {
  return check(await fetch("/api/runs", { cache: "no-store" }));
}

export async function getRun(runId: string): Promise<Run> {
  return check(await fetch(`/api/runs/${encodeURIComponent(runId)}`, { cache: "no-store" }));
}

export async function hear(runId: string, wav: Blob, expected: string): Promise<Heard> {
  const form = new FormData();
  form.append("file", wav, "take.wav");
  form.append("expected", expected);
  return check(await fetch(`/api/runs/${encodeURIComponent(runId)}/hear`, { method: "POST", body: form }));
}
