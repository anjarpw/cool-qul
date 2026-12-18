import { NextResponse } from "next/server";
import { python } from "@/lib/server/config";

/**
 * The word list, kept by the Python server (MySQL table `prompts`, or the prompts file).
 *   GET     list, with sections and take counts
 *   POST    {words: [...]}: add (Buckwalter or Arabic); returns added and refused with reasons
 *   PATCH   {prompt_bw, active}: turn a word on or off
 *   DELETE  {prompt_bw}: remove an added word (recordings are kept); presets can only be turned off
 */

async function pass(path: string, init?: RequestInit) {
  try {
    const res = await python(path, init);
    return NextResponse.json(await res.json(), { status: res.status });
  } catch {
    return NextResponse.json({ detail: "the Python server is not reachable" }, { status: 502 });
  }
}

const json = (method: string, body: string): RequestInit => ({
  method, body, headers: { "Content-Type": "application/json" },
});

export async function GET() {
  return pass("/api/prompts");
}

export async function POST(req: Request) {
  return pass("/api/prompts", json("POST", await req.text()));
}

export async function DELETE(req: Request) {
  return pass("/api/prompts", json("DELETE", await req.text()));
}

export async function PATCH(req: Request) {
  return pass("/api/prompts", json("PATCH", await req.text()));
}
