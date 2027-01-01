import assert from "node:assert/strict";
import { test } from "node:test";
import katex from "katex";
import { askedBy, captionAt, captionChunks, optionSegments, prettyPlain, splitDollars, splitLatex } from "./text.ts";

test("Vietnamese words leave the formula, the rest still renders", () => {
  const s = splitLatex("x = 5 \\text{ (thỏa mãn } x \\ge 2\\text{) hoặc } x = 1 \\text{ (loại)}");
  assert.deepEqual(s.map((p) => p.kind), ["math", "text", "math", "text", "math", "text"]);
  for (const p of s) if (p.kind === "math") katex.renderToString(p.value, { throwOnError: true });
});

test("an arrow before a word keeps its space", () => {
  assert.deepEqual(splitLatex("x = 1 \\Rightarrow \\text{nhận}").at(-1), { kind: "text", value: " nhận" });
});

test("text that cannot stand alone stays in the formula", () => {
  for (const tex of ["x_\\text{max} = 3", "\\frac{\\text{quãng đường}}{t}", "\\left( \\text{loại} \\right)", "\\begin{cases} x \\\\ \\text{hoặc} y \\end{cases}", "\\text{a $b$ c}"]) {
    assert.deepEqual(splitLatex(tex), [{ kind: "math", value: tex }]);
  }
});

test("plain notation reads like a textbook", () => {
  const shown = (s: string) => prettyPlain(s).replaceAll("\u00a0", "~");
  assert.equal(shown("S = (-\\infty; 3] (mọi x <= 3)"), "S~=~(−∞; 3] (mọi x~≤~3)");
  assert.equal(shown("(x - 1)^2 >= x_1"), "(x~-~1)²~≥~x₁");
  assert.equal(prettyPlain("x^10"), "x^10");
  assert.deepEqual(optionSegments("\\frac{1}{2}"), [{ kind: "math", value: "\\frac{1}{2}" }]);
});

test("dollar signs: pairs are formulas, a lone one is text", () => {
  assert.deepEqual(splitDollars("giá 5$ thôi"), [{ kind: "text", value: "giá 5$ thôi" }]);
  assert.deepEqual(splitDollars("Xét $x^2$ nhé").map((p) => p.kind), ["text", "math", "text"]);
});

test("captions keep every word, never cut a formula, and move with the voice", () => {
  const text = "Chào các em nhé! Ta có $x + 1 = 2$ nên suy ra ngay, không cần làm gì thêm cả, rằng x bằng một. Xong.";
  const chunks = captionChunks(text, 40);
  assert.equal(chunks.join(" "), text);
  for (const c of chunks) assert.equal((c.match(/\$/g) ?? []).length % 2, 0);
  assert.equal(captionAt(chunks, 0), chunks[0]);
  assert.equal(captionAt(chunks, 5), chunks.at(-1));
  assert.equal(captionAt([], 0), "");
  assert.ok(captionChunks("Phải xét riêng trường hợp suy biến m = 0 trước nhé", 44).some((c) => c.includes("m\u00a0=\u00a00")));
});

test("who asked", () => {
  assert.equal(askedBy([], 12), "12 bạn cùng hỏi");
  assert.equal(askedBy(["Minh"], 1), "Minh hỏi");
  assert.equal(askedBy(["Minh", "Lan"], 7), "Minh, Lan và 5 bạn nữa hỏi");
});
