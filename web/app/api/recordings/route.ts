import { NextResponse } from "next/server";
import { python } from "@/lib/server/config";

/** GET /api/recordings?limit=10: the latest rows, from the Python server (the only DB client). */

export async function GET(req: Request) {
  const limit = new URL(req.url).searchParams.get("limit") ?? "20";
  try {
    const res = await python(`/api/recordings?limit=${encodeURIComponent(limit)}`);
    return NextResponse.json(await res.json(), { status: res.status });
  } catch {
    return NextResponse.json({ detail: "the Python server is not reachable" }, { status: 502 });
  }
}
