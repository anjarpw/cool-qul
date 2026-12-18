import { unlink } from "node:fs/promises";
import { NextResponse } from "next/server";
import { python, recordFile } from "@/lib/server/config";

/** DELETE /api/recordings/<id>: Python removes the row and returns it, then the files go. */

export const runtime = "nodejs";

export async function DELETE(_req: Request, { params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  let res: Response;
  try {
    res = await python(`/api/recordings/${encodeURIComponent(id)}`, { method: "DELETE" });
  } catch {
    return NextResponse.json({ detail: "the Python server is not reachable" }, { status: 502 });
  }
  const row = await res.json().catch(() => ({}));
  if (!res.ok) return NextResponse.json(row, { status: res.status });

  for (const rel of [row.path_to_wav, String(row.path_to_wav).replace(/\.wav$/, ".npy")]) {
    const full = recordFile(rel);
    if (full) await unlink(full).catch(() => {});
  }
  return NextResponse.json({ record_id: id, deleted: true });
}
