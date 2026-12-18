import { pass } from "@/lib/server/pass";

/** GET: one run with its per-epoch history. */
export async function GET(_req: Request, { params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  return pass(`/api/runs/${encodeURIComponent(id)}`);
}
