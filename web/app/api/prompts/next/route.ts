import { NextResponse } from "next/server";
import { python } from "@/lib/server/config";

/** GET /api/prompts/next: the next word to record, chosen by the Python server. */

export async function GET() {
  try {
    const res = await python("/api/prompts/next");
    return NextResponse.json(await res.json(), { status: res.status });
  } catch {
    return NextResponse.json({ detail: "the Python server is not reachable" }, { status: 502 });
  }
}
