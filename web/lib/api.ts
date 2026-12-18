/**
 * Browser-side calls. Everything goes to this Next.js app's own /api routes:
 *   /api/takes            save a take (Next.js writes the .wav, Python does the rest)
 *   /api/files/<path>     read a .wav or .npy from the records folder
 *   /api/recordings, /api/prompts/next   passed through to the Python server
 */

import { parseNpy, type Matrix } from "./npy";

export type Speed = "slow" | "normal" | "fast";

export interface Prompt {
  prompt_bw: string;
  prompt_ar: string;
  sounds: string[];
  syllables: number;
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

export async function saveTake(wav: Blob, label: string, speed: Speed | null): Promise<SavedRecording> {
  const body = new FormData();
  body.append("audio", wav, "take.wav");
  body.append("label", label);
  body.append("speed", speed ?? "");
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
