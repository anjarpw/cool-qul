import { pass } from "@/lib/server/pass";

/** POST multipart {file: .wav, expected?: Buckwalter}: what this run's model hears. Nothing is saved. */
export async function POST(req: Request, { params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const form = await req.formData();
  return pass(`/api/runs/${encodeURIComponent(id)}/hear`, { method: "POST", body: form });
}
