import { readFile } from "node:fs/promises";
import { recordFile } from "@/lib/server/config";

/** GET /api/files/<yyyy-mm>/<uuid>.wav or .npy, straight from RECORDS_DIR. */

export const runtime = "nodejs";

const TYPES: Record<string, string> = { wav: "audio/wav", npy: "application/octet-stream" };

export async function GET(_req: Request, { params }: { params: Promise<{ path: string[] }> }) {
  const rel = (await params).path.join("/");
  const full = recordFile(rel);
  if (!full) return new Response("not found", { status: 404 });
  try {
    const data = await readFile(full);
    return new Response(new Uint8Array(data), {
      headers: { "Content-Type": TYPES[rel.split(".").pop()!], "Cache-Control": "no-store" },
    });
  } catch {
    return new Response("not found", { status: 404 });
  }
}
