import { NextResponse } from "next/server";
import { python } from "@/lib/server/config";

/** GET /api/prompts/check?text=...: would this word be accepted? (Buckwalter or Arabic) */
export async function GET(req: Request) {
  const text = new URL(req.url).searchParams.get("text") ?? "";
  try {
    const res = await python(`/api/prompts/check?text=${encodeURIComponent(text)}`);
    return NextResponse.json(await res.json(), { status: res.status });
  } catch {
    return NextResponse.json({ detail: "the Python server is not reachable" }, { status: 502 });
  }
}
