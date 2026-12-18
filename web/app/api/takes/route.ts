import { randomUUID } from "node:crypto";
import { mkdir, unlink, writeFile } from "node:fs/promises";
import path from "node:path";
import { NextResponse } from "next/server";
import { isBuckwalter } from "@/lib/buckwalter";
import { RECORDS_DIR, python } from "@/lib/server/config";

/**
 * POST /api/takes  (multipart: audio = 16 kHz mono WAV, label = Buckwalter, speed,
 *                   recording_session = UUID shared by the takes of one karaoke session)
 *
 * 1. write RECORDS_DIR/<yyyy-mm>/<uuid>.wav
 * 2. ask Python to register it: trim in place, write the .npy, store the row
 * 3. if Python refuses (or is down), delete the .wav again
 */

export const runtime = "nodejs";

const MAX_BYTES = 5 * 1024 * 1024; // about 2.5 minutes of 16 kHz audio, far above a take

export async function POST(req: Request) {
  const form = await req.formData();
  const audio = form.get("audio");
  const label = String(form.get("label") ?? "").trim();
  const speed = String(form.get("speed") ?? "") || null;
  const session = String(form.get("recording_session") ?? "") || null;

  if (!(audio instanceof Blob) || audio.size === 0) return error(400, "no audio");
  if (audio.size > MAX_BYTES) return error(413, "audio too large");
  if (!label || !isBuckwalter(label)) return error(422, `label is not valid Buckwalter: ${label}`);
  if (session && !/^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/.test(session)) {
    return error(422, "recording_session must be a UUID");
  }

  const bytes = Buffer.from(await audio.arrayBuffer());
  if (bytes.subarray(0, 4).toString() !== "RIFF" || bytes.subarray(8, 12).toString() !== "WAVE") {
    return error(422, "audio is not a WAV file");
  }

  const recordId = randomUUID();
  const rel = `${new Date().toISOString().slice(0, 7)}/${recordId}.wav`;
  const full = path.join(RECORDS_DIR, rel);
  await mkdir(path.dirname(full), { recursive: true });
  await writeFile(full, bytes);

  const removeFiles = async () => {
    await unlink(full).catch(() => {});
    await unlink(full.replace(/\.wav$/, ".npy")).catch(() => {});
  };

  let res: Response;
  try {
    res = await python("/api/recordings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ record_id: recordId, path_to_wav: rel, label, speed, recording_session: session }),
    });
  } catch {
    await removeFiles();
    return error(502, "the Python server is not reachable");
  }

  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    await removeFiles();
    return error(res.status, body?.detail ?? `Python answered ${res.status}`);
  }
  return NextResponse.json(body);
}

function error(status: number, detail: string) {
  return NextResponse.json({ detail }, { status });
}
