import "server-only";
import fs from "node:fs";
import path from "node:path";

/**
 * Settings shared with the Python server, from the repo-root .env (see ../.env.example).
 * Values already in the environment win. Relative RECORDS_DIR is resolved against the repo
 * root, so Next.js and Python always mean the same folder.
 */

export const REPO_ROOT = path.resolve(process.cwd(), "..");

function loadEnv() {
  const file = path.join(REPO_ROOT, ".env");
  if (!fs.existsSync(file)) return;
  for (const raw of fs.readFileSync(file, "utf8").split(/\r?\n/)) {
    const line = raw.trim();
    if (!line || line.startsWith("#") || !line.includes("=")) continue;
    const i = line.indexOf("=");
    const key = line.slice(0, i).trim();
    const value = line.slice(i + 1).trim().replace(/^["']|["']$/g, "");
    if (process.env[key] === undefined) process.env[key] = value;
  }
}
loadEnv();

const dir = process.env.RECORDS_DIR || "ml/data/records";
export const RECORDS_DIR = path.isAbsolute(dir) ? dir : path.join(REPO_ROOT, dir);
export const PYTHON_API_URL = process.env.PYTHON_API_URL || "http://localhost:8000";

/** Only files this app writes: <yyyy-mm>/<uuid>.wav and the .npy Python puts next to it. */
const FILE = /^\d{4}-\d{2}\/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\.(wav|npy)$/;

export function recordFile(rel: string): string | null {
  if (!FILE.test(rel)) return null;
  const full = path.resolve(RECORDS_DIR, rel);
  return full.startsWith(path.resolve(RECORDS_DIR) + path.sep) ? full : null;
}

export async function python(pathname: string, init?: RequestInit): Promise<Response> {
  return fetch(`${PYTHON_API_URL}${pathname}`, { cache: "no-store", ...init });
}
