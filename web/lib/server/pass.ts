import "server-only";
import { NextResponse } from "next/server";
import { python } from "./config";

/** Forward a request to the Python server and return its JSON answer as is. */
export async function pass(pathname: string, init?: RequestInit) {
  try {
    const res = await python(pathname, init);
    return NextResponse.json(await res.json(), { status: res.status });
  } catch {
    return NextResponse.json({ detail: "the Python server is not reachable" }, { status: 502 });
  }
}

export const jsonBody = (method: string, body: string): RequestInit => ({
  method, body, headers: { "Content-Type": "application/json" },
});
