import { pass } from "@/lib/server/pass";

/** POST: stop after the current batch; the best model so far is kept. */
export async function POST() {
  return pass("/api/training/stop", { method: "POST" });
}
