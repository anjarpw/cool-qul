"use client";

/**
 * Reference: which Buckwalter character to type for each Arabic letter and mark.
 * Clicking a cell types its Buckwalter character into the word box.
 */

type Row = [bw: string, ar: string, name: string, sound: string];

const LETTERS: Row[] = [
  ["A", "ا", "alif", "long ā (after a)"],
  ["b", "ب", "ba", "b"],
  ["t", "ت", "ta", "t"],
  ["v", "ث", "tsa", "th as in think"],
  ["j", "ج", "jim", "j"],
  ["H", "ح", "ha (heavy)", "breathy h, from the throat"],
  ["x", "خ", "kha", "kh, scraped"],
  ["d", "د", "dal", "d"],
  ["*", "ذ", "dzal", "th as in this"],
  ["r", "ر", "ra", "rolled r"],
  ["z", "ز", "zai", "z"],
  ["s", "س", "sin", "s"],
  ["$", "ش", "syin", "sy / sh"],
  ["S", "ص", "shad", "heavy s"],
  ["D", "ض", "dhad", "heavy d"],
  ["T", "ط", "tha", "heavy t"],
  ["Z", "ظ", "zha", "heavy th as in this"],
  ["E", "ع", "ʿain", "throat squeeze"],
  ["g", "غ", "ghain", "gh, gargled"],
  ["f", "ف", "fa", "f"],
  ["q", "ق", "qaf", "deep k"],
  ["k", "ك", "kaf", "k"],
  ["l", "ل", "lam", "l"],
  ["m", "م", "mim", "m"],
  ["n", "ن", "nun", "n"],
  ["h", "ه", "ha (light)", "h"],
  ["w", "و", "wau", "w, or long ū after u"],
  ["y", "ي", "ya", "y, or long ī after i"],
];

const HAMZA: Row[] = [
  ["'", "ء", "hamza alone", "glottal stop"],
  [">", "أ", "hamza on alif, above", "ʾa, ʾu"],
  ["<", "إ", "hamza on alif, below", "ʾi"],
  ["&", "ؤ", "hamza on wau", ""],
  ["}", "ئ", "hamza on ya", ""],
  ["|", "آ", "alif madda", "ʾā"],
  ["{", "ٱ", "alif wasla", "silent joining alif"],
  ["p", "ة", "ta marbuta", "t / h at the end"],
  ["Y", "ى", "alif maqsura", "long ā at the end"],
];

const MARKS: Row[] = [
  ["a", "\u25CC\u064E", "fatha", "a"],
  ["i", "\u25CC\u0650", "kasra", "i"],
  ["u", "\u25CC\u064F", "damma", "u"],
  ["o", "\u25CC\u0652", "sukun", "no vowel"],
  ["~", "\u25CC\u0651", "shaddah", "doubled letter"],
  ["F", "\u25CC\u064B", "tanwin fath", "-an"],
  ["K", "\u25CC\u064D", "tanwin kasr", "-in"],
  ["N", "\u25CC\u064C", "tanwin damm", "-un"],
  ["`", "\u25CC\u0670", "dagger alif", "long ā"],
];

const EXAMPLES: [bw: string, ar: string, note: string][] = [
  ["kataba", "كَتَبَ", "letter, vowel, letter, vowel…"],
  ["yakotubu", "يَكْتُبُ", "o = sukun on k"],
  ["maA", "مَا", "a + A = long ā"],
  ["fiy", "فِي", "i + y = long ī"],
  ["huwa", "هُوَ", "w with its own vowel = consonant"],
  ["rab~", "رَبّ", "~ = shaddah, typed after the letter"],
  ["<in~a", "إِنَّ", "shaddah, then its vowel"],
  ["Da", "ضَ", "D is ض on its own: not Dh"],
];

function Grid({ title, rows, onPick }: { title: string; rows: Row[]; onPick: (bw: string) => void }) {
  return (
    <>
      <div className="bw-title">{title}</div>
      <div className="bw-grid">
        {rows.map(([bw, ar, name, sound]) => (
          <button key={bw} type="button" className="bw-cell-btn" onClick={() => onPick(bw)}
            title={`${name}${sound ? ` · ${sound}` : ""} · click to type ${bw}`}>
            <span className="bw-ar">{ar}</span>
            <code className="bw-key">{bw}</code>
            <span className="bw-name">{name}</span>
          </button>
        ))}
      </div>
    </>
  );
}

export default function BuckwalterTable({ onPick }: { onPick: (bw: string) => void }) {
  return (
    <details className="bw-help" open>
      <summary>Buckwalter table · click a letter to type it</summary>
      <p className="meta">
        Type each letter, then its mark: <code>k</code>+<code>a</code> = كَ. Upper and lower case are
        different letters (<code>s</code> س, <code>S</code> ص). Hover a cell for how it sounds.
      </p>
      <Grid title="Letters" rows={LETTERS} onPick={onPick} />
      <Grid title="Harakat and other marks (typed after the letter)" rows={MARKS} onPick={onPick} />
      <Grid title="Hamza and special letters" rows={HAMZA} onPick={onPick} />
      <div className="bw-title">Examples</div>
      <table className="bw-examples">
        <tbody>
          {EXAMPLES.map(([bw, ar, note]) => (
            <tr key={bw}>
              <td className="ar">{ar}</td>
              <td><code>{bw}</code></td>
              <td className="meta">{note}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </details>
  );
}
