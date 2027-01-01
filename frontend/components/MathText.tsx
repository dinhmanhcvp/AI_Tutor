import katex from "katex";
import { memo } from "react";
import { optionSegments, prettyPlain, splitDollars, splitLatex } from "../lib/text.ts";
import type { Segment } from "../lib/text.ts";

const Formula = memo(function Formula({ tex }: { tex: string }) {
  const html = katex.renderToString(tex, { trust: false, throwOnError: false, strict: false });
  return <span className="formula" dangerouslySetInnerHTML={{ __html: html }} />;
});

function Segments({ items }: { items: Segment[] }) {
  return items.map((s, i) => (s.kind === "math" ? <Formula key={i} tex={s.value} /> : <span key={i}>{prettyPlain(s.value)}</span>));
}

/** A LaTeX string, with its Vietnamese words set as normal text. */
export const Latex = ({ tex }: { tex: string }) => <Segments items={splitLatex(tex)} />;
/** Prose that may hold $formulas$. */
export const Prose = ({ text }: { text: string }) => <Segments items={splitDollars(text)} />;
export const OptionText = ({ text }: { text: string }) => <Segments items={optionSegments(text)} />;
