import { pass } from "@/lib/server/pass";

/** GET: every training run, newest first. */
export async function GET() {
  return pass("/api/runs");
}
