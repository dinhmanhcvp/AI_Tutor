export interface Segment {
  kind: "text" | "math";
  value: string;
}

const SUPERSCRIPT: Record<string, string> = { "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹", n: "ⁿ" };
const SUBSCRIPT: Record<string, string> = { "0": "₀", "1": "₁", "2": "₂", "3": "₃", "4": "₄", "5": "₅", "6": "₆", "7": "₇", "8": "₈", "9": "₉" };

/** Options and notes are typed like "x >= 2" or "x^2"; show them the way a textbook does. */
export function prettyPlain(text: string): string {
  return text
    .replace(/\\infty(?![a-zA-Z])/g, "∞")
    .replace(/<=/g, "≤")
    .replace(/>=/g, "≥")
    .replace(/!=/g, "≠")
    .replace(/\^([0-9n])(?![0-9a-zA-Z])/g, (_, c: string) => SUPERSCRIPT[c] ?? c)
    .replace(/(?<=[a-zA-Z])_([0-9])(?![0-9])/g, (_, c: string) => SUBSCRIPT[c] ?? c)
    .replace(/(^|[\s(=;{])-(?=[\d∞a-zA-Z])/g, "$1−")
    // Keep "x = 5" on one line.
    .replace(/(?<=[\w)\]}²³₀-₉]) ([-+=≤≥≠<>]) (?=[−\w(|{[])/g, "\u00a0$1\u00a0");
}

function closingBrace(s: string, open: number): number {
  let depth = 0;
  for (let i = open; i < s.length; i++) {
    if (s[i] === "\\") i++;
    else if (s[i] === "{") depth++;
    else if (s[i] === "}" && --depth === 0) return i;
  }
  return -1;
}

/**
 * Takes the top-level \text{...} parts out of a formula, so Vietnamese words wrap and use the page
 * font (KaTeX fonts have no Vietnamese letters). Parts that cannot stand alone stay in the formula.
 */
export function splitLatex(latex: string): Segment[] {
  const out: Segment[] = [];
  let start = 0;
  let depth = 0;
  const pushMath = (end: number) => {
    const value = latex.slice(start, end).trim();
    if (value) out.push({ kind: "math", value });
  };
  for (let i = 0; i < latex.length; i++) {
    const c = latex[i];
    if (c === "{") depth++;
    else if (c === "}") depth--;
    else if (c === "\\") {
      const command = /^\\([a-zA-Z]+|.)/.exec(latex.slice(i))?.[1] ?? "";
      if (command === "left" || command === "begin") depth++;
      else if (command === "right" || command === "end") depth--;
      else if (command === "text" && depth === 0 && !/[\^_]\s*$/.test(latex.slice(start, i))) {
        const open = latex.indexOf("{", i);
        const close = open === i + 5 ? closingBrace(latex, open) : -1;
        if (close > 0) {
          pushMath(i);
          const value = latex.slice(open + 1, close);
          if (value && !/[\\$]/.test(value)) {
            // KaTeX would have put this space after an arrow itself.
            const arrow = /\\(?:Rightarrow|Leftrightarrow|implies|iff)$/.test(out.at(-1)?.value ?? "");
            out.push({ kind: "text", value: arrow && !/^\s/.test(value) ? ` ${value}` : value });
            start = close + 1;
          } else {
            start = i;
          }
          i = close;
          continue;
        }
      }
      i += command.length;
    }
  }
  pushMath(latex.length);
  return out;
}

/** "Câu 1: $x^2$ nhé" into words and formulas. An unpaired $ is just a character. */
export function splitDollars(text: string): Segment[] {
  const out: Segment[] = [];
  let last = 0;
  for (const m of text.matchAll(/\$([^$]+)\$/g)) {
    if (m.index > last) out.push({ kind: "text", value: text.slice(last, m.index) });
    out.push(...splitLatex(m[1] ?? ""));
    last = m.index + m[0].length;
  }
  if (last < text.length) out.push({ kind: "text", value: text.slice(last) });
  return out;
}

/** An option is either plain text or, in some banks, a bare LaTeX formula. */
export function optionSegments(text: string): Segment[] {
  const pretty = prettyPlain(text);
  if (!text.includes("$") && /\\[a-zA-Z]+/.test(pretty)) return splitLatex(text);
  return splitDollars(text);
}

/** Cuts speech into subtitle-sized pieces at sentence ends, then commas, then spaces; never inside $...$. */
export function captionChunks(text: string, max = 90): string[] {
  const pretty = text.split(/(\$[^$]+\$)/).map((part, i) => (i % 2 ? part : prettyPlain(part))).join("");
  const words = pretty.match(/(?:\$[^$]+\$|[^ \t\r\n])+/g) ?? []; // not \S: prettyPlain glues "x = 5" with hard spaces
  const chunks: string[] = [];
  let line = "";
  for (const word of words) {
    const next = line ? `${line} ${word}` : word;
    if (line && next.length > max) {
      chunks.push(line);
      line = word;
    } else line = next;
    const sentenceEnd = /[.!?…]$/.test(line) && line.length > 12;
    const clauseEnd = /[,;:]$/.test(line) && line.length > max * 0.6;
    if (sentenceEnd || clauseEnd) {
      chunks.push(line);
      line = "";
    }
  }
  if (line) chunks.push(line);
  return chunks;
}

/** The piece being spoken at `progress` (0..1), assuming speech time follows text length. */
export function captionAt(chunks: string[], progress: number): string {
  const total = chunks.reduce((n, c) => n + c.length, 0);
  let seen = 0;
  for (const chunk of chunks) {
    seen += chunk.length;
    if (progress * total < seen) return chunk;
  }
  return chunks.at(-1) ?? "";
}

export function askedBy(names: string[], count: number): string {
  const others = count - names.length;
  if (names.length === 0) return count > 1 ? `${count} bạn cùng hỏi` : "Một bạn hỏi";
  const who = names.join(", ");
  return others > 0 ? `${who} và ${others} bạn nữa hỏi` : `${who} hỏi`;
}
