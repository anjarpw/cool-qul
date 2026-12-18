"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { addWords, checkWord, listWords, removeWord, setWordActive, type WordCheck, type WordInfo } from "@/lib/api";
import { barSeconds } from "@/lib/session";
import BuckwalterTable from "@/components/BuckwalterTable";

/**
 * Settings: the list of words to record, in tabs by number of syllables.
 * Preset words (from the prompts file) can be turned off and on. Added words can also be removed.
 * Turned-off words are not offered for recording. Removing keeps the word's recordings.
 */

const syllableTab = (n: number) => `${n} syllable${n === 1 ? "" : "s"}`;

type Check = { text: string; ok: true; info: WordCheck } | { text: string; ok: false; reason: string };

export default function SettingsPage() {
  const [words, setWords] = useState<WordInfo[] | null>(null);
  const [draft, setDraft] = useState("");
  const [checks, setChecks] = useState<Check[]>([]);
  const [message, setMessage] = useState<{ kind: string; text: string }[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [tab, setTab] = useState<number | null>(null);
  const box = useRef<HTMLTextAreaElement>(null);

  // type a Buckwalter character at the cursor
  function typeChar(ch: string) {
    const el = box.current;
    const start = el?.selectionStart ?? draft.length;
    const end = el?.selectionEnd ?? draft.length;
    setDraft(draft.slice(0, start) + ch + draft.slice(end));
    requestAnimationFrame(() => {
      el?.focus();
      el?.setSelectionRange(start + ch.length, start + ch.length);
    });
  }

  async function reload() {
    try {
      setWords(await listWords());
      setError(null);
    } catch (e) {
      setError(`Cannot load the word list: ${(e as Error).message}`);
    }
  }
  useEffect(() => { reload(); }, []);

  // check each typed line, 300 ms after typing stops
  const lines = useMemo(() => draft.split("\n").map((l) => l.trim()).filter(Boolean), [draft]);
  useEffect(() => {
    if (lines.length === 0) { setChecks([]); return; }
    const timer = window.setTimeout(async () => {
      setChecks(await Promise.all(lines.map(async (text): Promise<Check> => {
        try {
          return { text, ok: true, info: await checkWord(text) };
        } catch (e) {
          return { text, ok: false, reason: (e as Error).message };
        }
      })));
    }, 300);
    return () => window.clearTimeout(timer);
  }, [lines]);

  const addable = checks.filter((c) => c.ok && !c.info.exists);

  async function add() {
    setBusy(true);
    try {
      const r = await addWords(lines);
      setMessage([
        ...(r.added.length ? [{ kind: "ok", text: `Added ${r.added.map((w) => w.prompt_bw).join(", ")}` }] : []),
        ...r.refused.map((x) => ({ kind: "warn", text: `Not added: ${x.text} (${x.reason})` })),
      ]);
      setDraft("");
      await reload();
      if (r.added.length) setTab(r.added[r.added.length - 1].syllables);   // show where they went
    } catch (e) {
      setMessage([{ kind: "bad", text: (e as Error).message }]);
    } finally {
      setBusy(false);
    }
  }

  async function toggle(w: WordInfo) {
    try {
      await setWordActive(w.prompt_bw, !w.active);
      setWords((ws) => ws?.map((x) => (x.prompt_bw === w.prompt_bw ? { ...x, active: !w.active } : x)) ?? ws);
    } catch (e) {
      setMessage([{ kind: "bad", text: (e as Error).message }]);
    }
  }

  async function remove(w: WordInfo) {
    const takes = w.recorded ? ` Its ${w.recorded} recordings are kept.` : "";
    if (!window.confirm(`Take ${w.prompt_bw} (${w.prompt_ar}) off the list?${takes}`)) return;
    try {
      await removeWord(w.prompt_bw);
      setMessage([{ kind: "ok", text: `Removed ${w.prompt_bw}` }]);
      await reload();
    } catch (e) {
      setMessage([{ kind: "bad", text: (e as Error).message }]);
    }
  }

  const tabs = useMemo(() => {
    const by = new Map<number, WordInfo[]>();
    for (const w of words ?? []) by.set(w.syllables, [...(by.get(w.syllables) ?? []), w]);
    return [...by.entries()].sort((a, b) => a[0] - b[0]).map(([n, ws]) => ({ n, words: ws }));
  }, [words]);
  const current = tabs.find((t) => t.n === tab) ?? tabs[0];

  const target = (w: { units: number; syllables: number }) =>
    barSeconds(w.units, w.syllables > 1 ? "normal" : null).toFixed(1);

  return (
    <main>
      <header>
        <h1>Settings · words to record</h1>
      </header>

      <section className="card">
        <h2 style={{ marginTop: 0 }}>Add words</h2>
        <p className="meta">
          One word per line, in Buckwalter (<code>yafoEalu</code>) or Arabic (<code>يَفْعَلُ</code>). Every
          letter needs its haraka, sukun or shaddah, except the last one.
        </p>
        <textarea ref={box} value={draft} onChange={(e) => setDraft(e.target.value)} rows={4}
          placeholder={"yafoEalu\nقَالَ"} className="word-input" />

        {checks.length > 0 && (
          <table className="checks">
            <tbody>
              {checks.map((c) => (
                <tr key={c.text}>
                  <td className="bw-cell">{c.text}</td>
                  {c.ok ? (
                    <>
                      <td className="ar">{c.info.prompt_ar}</td>
                      <td>{c.info.syllable_parts.map((p) => p.text).join(" · ")}</td>
                      <td className="meta">{target(c.info)} s</td>
                      <td className={c.info.exists ? "warn-text" : "ok-text"}>
                        {c.info.exists ? `already in the list (${c.info.exists_as})` : `ok → ${c.info.prompt_bw}`}
                      </td>
                    </>
                  ) : (
                    <td colSpan={4} className="bad-text">{c.reason}</td>
                  )}
                </tr>
              ))}
            </tbody>
          </table>
        )}

        <div className="controls" style={{ justifyContent: "flex-start" }}>
          <button className="primary" onClick={add} disabled={busy || addable.length === 0}>
            Add {addable.length || ""} word{addable.length === 1 ? "" : "s"}
          </button>
        </div>
        {message.map((m) => <div key={m.text} className={`msg ${m.kind}`}>{m.text}</div>)}

        <BuckwalterTable onPick={typeChar} />
      </section>

      {error && <div className="msg bad">{error}</div>}

      {words && current && (
        <>
          <h2>
            The list · {words.length} words · {words.filter((w) => w.active).length} on ·{" "}
            {words.reduce((a, w) => a + w.recorded, 0)} takes
          </h2>
          <div className="tabs" role="tablist">
            {tabs.map((t) => {
              const off = t.words.filter((w) => !w.active).length;
              return (
                <button key={t.n} role="tab" aria-selected={t.n === current.n}
                  className={t.n === current.n ? "tab active" : "tab"} onClick={() => setTab(t.n)}>
                  {syllableTab(t.n)} <span className="tab-count">{t.words.length}{off ? ` · ${off} off` : ""}</span>
                </button>
              );
            })}
          </div>
          <table className="word-list">
            <thead>
              <tr>
                <th>Word</th><th>Buckwalter</th><th>Syllables</th><th>Shapes</th>
                <th title="target at normal speed">Target</th><th>Takes</th><th>Type</th><th>On</th><th />
              </tr>
            </thead>
            <tbody>
              {current.words.map((w) => (
                <tr key={w.prompt_bw} className={w.active ? "" : "word-off"}>
                  <td className="ar">{w.prompt_ar}</td>
                  <td><code>{w.prompt_bw}</code></td>
                  <td>{w.syllable_parts.map((p) => p.text).join(" · ")}</td>
                  <td className="meta">{w.syllable_parts.map((p) => p.shape).join(" ")}</td>
                  <td>{target(w)} s</td>
                  <td className={w.recorded === 0 && w.active ? "warn-text" : ""}>{w.recorded}</td>
                  <td><span className={`badge ${w.source}`}>{w.source === "preset" ? "Preset" : "Added"}</span></td>
                  <td>
                    <label className="switch" title={w.active ? "On: offered for recording" : "Off: not offered for recording"}>
                      <input type="checkbox" checked={w.active} onChange={() => toggle(w)}
                        aria-label={`${w.prompt_bw} on`} />
                      <span />
                    </label>
                  </td>
                  <td>
                    {w.source === "added"
                      ? <button onClick={() => remove(w)}>Remove</button>
                      : <span className="meta" title="Preset words can be turned off, not removed">—</span>}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="meta">
            Turned-off words keep their recordings but are not offered on the Recording page. Preset
            words come from <code>iqro.txt</code> and can only be turned off; added words can be removed.
          </p>
        </>
      )}
    </main>
  );
}
