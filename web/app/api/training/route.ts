import { jsonBody, pass } from "@/lib/server/pass";

/** GET: the training now (or last) and what there is to train on. POST {epochs, lr}: start. */
export async function GET() {
  return pass("/api/training");
}

export async function POST(req: Request) {
  return pass("/api/training", jsonBody("POST", await req.text()));
}
