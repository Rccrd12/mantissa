// Lumo's tests of its TeX (windows/tests/math.test.mjs), run as they are on
// Mantissa's build of it (serve/web/text.js).
//
// TeX math in the chat (src/views/math.ts, src/views/markdown.ts): found in
// the text, drawn as readable math, never shown as raw markup.

import { test } from "node:test";
import assert from "node:assert/strict";
import { installFakeDom } from "./fakedom.mjs";

installFakeDom();
const { renderMath } = await import("../../web/text.js");

/** The text a formula reads as, without its layout. */
const mathText = (tex, display = false) => (renderMath(tex, display).textContent ?? "").replace(/\u00a0/g, " ");
const { parseInline, parseMarkdown } = await import("../../web/text.js");

test("formulas are found among the text, and money is not one", () => {
  const nodes = parseInline("se $\\vec{x}_0$ è un punto di **minimo** e $f:\\Omega\\to\\mathbb{R}$");
  assert.deepEqual(nodes.map((n) => n.kind), ["text", "math", "text", "strong", "text", "math"]);
  assert.equal(nodes[1].tex, "\\vec{x}_0");
  assert.deepEqual(parseInline("costa $5 e poi $10").map((n) => n.kind), ["text"]);
  // A dollar after the amount, as Italian writes prices: still money.
  for (const t of ["il biglietto costa 25$, il pranzo 12$.", "3$/kg oppure 5$/kg", "5$-10$", "1.000$; 2.500$"]) {
    assert.deepEqual(parseInline(t), [{ kind: "text", text: t }], t);
  }
  assert.equal(parseInline("e quindi $E_k=\\frac12mv^2$, con")[1].kind, "math");
  assert.deepEqual(parseInline("`$x$` is code").map((n) => n.kind), ["code", "text"]);
  assert.equal(parseInline("inline \\(a+b\\) too")[1].kind, "math");
  assert.equal(parseInline("**sia $x$ reale**")[0].children[1].kind, "math");
});

test("an escaped dollar is a dollar sign, and prices around bold stay text", () => {
  // As an answer wrote them: \$ opened a formula that \$ closed, eating the bold.
  const nodes = parseInline("**Cache Read** (~650M token a \\$0,20/MTok): **\\$ 130**");
  assert.deepEqual(nodes, [
    { kind: "strong", children: [{ kind: "text", text: "Cache Read" }] },
    { kind: "text", text: " (~650M token a $0,20/MTok): " },
    { kind: "strong", children: [{ kind: "text", text: "$ 130" }] },
  ]);
  assert.deepEqual(parseInline("Input standard: ~1 \\$"), [{ kind: "text", text: "Input standard: ~1 $" }]);
  // Unescaped, a $…$ still never runs across bold's **.
  assert.deepEqual(parseInline("a $0,20/MTok): **$ 130**").map((n) => n.kind), ["text", "strong"]);
  // Inside a formula \$ stays TeX's dollar, and formulas next to prices still are formulas.
  const mixed = parseInline("costa \\$25 e $R = p \\cdot q$, cioè $\\$5 + x$");
  assert.deepEqual(mixed.map((n) => n.kind), ["text", "math", "text", "math"]);
  assert.equal(mixed[0].text, "costa $25 e ");
  assert.equal(mixed[3].tex, "\\$5 + x");
});

test("a formula on lines of its own is a block", () => {
  const blocks = parseMarkdown("Ecco:\n$$\nH = \\begin{pmatrix} a & b \\\\ c & d \\end{pmatrix}\n$$\nfine");
  assert.deepEqual(blocks.map((b) => b.kind), ["paragraph", "math", "paragraph"]);
  assert.deepEqual(parseMarkdown("$$ x^2 $$").map((b) => b.kind), ["math"]);
  assert.deepEqual(parseMarkdown("\\[ \\int_0^1 f \\]").map((b) => b.kind), ["math"]);
});

test("the notation reads as math", () => {
  assert.equal(mathText("f:\\Omega\\subseteq\\mathbb{R}^n\\to\\mathbb{R}"), "f:Ω⊆ℝn→ℝ");
  assert.equal(mathText("\\nabla f(\\vec{x}_0)=\\vec{0}"), "∇f(x→0)=0→");
  assert.equal(mathText("\\alpha \\leq \\beta \\cdot \\gamma"), "α≤β⋅γ");
  assert.equal(mathText("\\frac{a}{b}"), "ab");
  assert.equal(mathText("\\sqrt{2}"), "2");
  assert.equal(renderMath("\\sqrt[3]{2}").find(".mx-sqrt").length, 1);
  assert.equal(mathText("M_1, \\dots, M_n"), "M1,…,Mn");
  assert.equal(mathText("\\text{se } x>0"), "se x>0");
  assert.equal(mathText("\\sin x + \\lim_{n\\to\\infty} a_n"), "sinx+limn→∞an");
  assert.equal(mathText("Hf(\\vec{x}_0)"), "Hf(x→0)");
  assert.equal(mathText("\\unknowncommand"), "unknowncommand");
  assert.equal(mathText("\\begin{pmatrix} 1 & 2 \\\\ 3 & 4 \\end{pmatrix}"), "(1234)");
  assert.equal(mathText("C^2"), "C2");
});

test("the physics package's notation reads as math, not as its name", () => {
  assert.equal(mathText("\\dd W = v \\dd q"), "dW=vdq");
  assert.equal(mathText("\\dv{W}{t}"), "dWdt");
  assert.equal(mathText("\\dv{x}"), "ddx");
  assert.equal(mathText("\\dv[2]{x}{t}"), "d2xdt2");
  assert.equal(mathText("\\pdv{f}{x}"), "∂f∂x");
  assert.equal(mathText("\\abs{z}+\\norm{v}"), "|z|+‖v‖");
  assert.equal(mathText("\\braket{a}{b}"), "⟨a|b⟩");
  assert.equal(mathText("\\ket{\\psi}"), "|ψ⟩");
  assert.equal(mathText("\\grad \\phi"), "∇ϕ");
  assert.equal(mathText("\\qty(a+b)"), "(a+b)");
  assert.equal(mathText("\\int f(x) \\dd{x}"), "∫f(x)dx");
});

test("a one-argument bra-ket is drawn twice, but nested ones never double", () => {
  assert.equal(mathText("\\braket{a}"), "⟨a|a⟩");
  // Thirty levels drew 2^30 elements: the page hung, then ran out of memory.
  const nested = "\\braket{".repeat(30) + "x" + "}".repeat(30);
  const started = performance.now();
  const text = mathText(nested);
  assert.ok(performance.now() - started < 1000);
  assert.equal((text.match(/x/g) ?? []).length, 2, "only the innermost is drawn twice");
});

test("vectors written with the notes' own macros keep their arrow", () => {
  // \vect is not LaTeX's own: it showed as "vecti" before.
  const kcl = renderMath("\\mathbf{A}\\vect{i}=\\vect{0}");
  assert.equal(kcl.textContent, "𝐀i→=0→");
  assert.equal(kcl.find(".mx-vecover").length, 2);
  assert.equal(renderMath("\\vv{F} + \\overrightarrow{AB}").find(".mx-vecover").length, 2);
  // A macro it does not know shows what it is given, not its name.
  assert.equal(mathText("\\myvector{x} + \\R"), "x+ℝ");
  assert.equal(mathText("\\color{red}{x} + \\textcolor{blue}{y}"), "x+y");
  assert.equal(mathText("\\operatorname*{argmax}_x f"), "argmaxxf");
});

test("an accent sits over a slanted letter's top, as high as TeX sets it", () => {
  // The WebView centres the mark on the letter's box: \bar{A}'s bar sat over A's left leg,
  // and right on the letter, where TeX leaves the font's room under it.
  const mark = (tex) => renderMath(tex).find("mover")[0].children[1].getAttribute("style");
  assert.equal(mark("\\bar{A} = A \\cup \\partial A"), "padding-bottom: 0.125em; transform: translateX(0.175em)");
  assert.equal(mark("\\hat{\\theta}"), "padding-bottom: 0.065em; transform: translateX(0.076em)");
  assert.equal(mark("\\bar{\\mathit{A}}"), "padding-bottom: 0.125em; transform: translateX(0.175em)");
  // Both marks of \hat{\bar{x}} over the letter's top; \vec's smaller arrow by its own em.
  assert.equal(mark("\\hat{\\bar{x}}"), "padding-bottom: 0.065em; transform: translateX(0.043em)");
  assert.equal(mark("\\vec{v}"), "padding-bottom: 0.09em; transform: translateX(0.072em)");
  // Upright letters and several letters: in the middle, only higher.
  for (const t of ["\\bar{\\mathrm{A}}", "\\bar{\\Omega}", "\\bar{AB}", "\\bar{1}", "\\mathbf{\\bar{A}}"]) {
    assert.equal(mark(t), "padding-bottom: 0.125em", t);
  }
  // The wide accents keep the font's own placing.
  assert.equal(mark("\\widehat{A}"), null);
});

test("\\left and \\right make one pair of brackets as tall as what they hold", () => {
  const a = renderMath("A=\\left( \\begin{matrix} a_{11} & a_{12} & a_{13} \\\\ a_{21} & a_{22} & a_{23} \\\\ a_{31} & a_{32} & a_{33} \\end{matrix} \\right)", true);
  assert.equal(a.textContent, "A=(a11a12a13a21a22a23a31a32a33)");
  const fences = a.find(".mx-fence");
  assert.equal(fences.length, 1);
  assert.equal(fences[0].find(".mx-delim").length, 2);
  assert.equal(fences[0].find(".mx-cell").length, 9);
  // A space before \right, a \left. with nothing, \middle, and \left\{.
  assert.equal(renderMath("\\left[ \\frac{a}{b} \\right]").find(".mx-fence").length, 1);
  assert.equal(mathText("\\left. \\frac{df}{dx} \\right|_{x=0}"), "dfdx|x=0");
  assert.equal(mathText("\\left\\{ x \\middle| x>0 \\right\\}"), "{x|x>0}");
  assert.equal(mathText("\\left\\langle u, v \\right\\rangle"), "⟨u,v⟩");
  assert.equal(mathText("\\big( x \\Big)"), "(x)");
});

test("a \\big bracket that carries scripts keeps its size", () => {
  // \Big]_0^{2π} as an answer wrote it: as the scripts' base the WebView drew
  // the bracket at the text's size, smaller and lower than its \Big[.
  const f = renderMath("\\Big[ \\frac{a}{b} \\Big]_0^{2\\pi}", true);
  assert.equal(f.textContent, "[ab]02π");
  const scripts = f.find(".mx-script");
  assert.equal(scripts.length, 1);
  const base = scripts[0].children[0];
  assert.equal(base.tagName, "MROW");
  assert.equal(base.children[0].getAttribute("minsize"), "1.6em");
  for (const tex of ["\\Big( x \\Big)^2", "\\bigg\\rangle_n", "\\big]^b_a"]) {
    assert.equal(renderMath(tex).find(".mx-script")[0].children[0].tagName, "MROW", tex);
  }
  // F(x) \big|_a^b: no space between F(x) and the bar, as in TeX.
  const bar = renderMath("F(x)\\big|_a^b").find(".mx-script")[0].children[0].children[0];
  assert.equal(bar.getAttribute("lspace"), "0");
  assert.equal(bar.getAttribute("rspace"), "0");
  // A bracket as written, with no \big, stays as it was.
  assert.equal(renderMath("[x]_0^1").find(".mx-script")[0].children[0].tagName, "MO");
});

test("matrices, arrays, cases and aligned rows keep their cells and columns", () => {
  const b = renderMath("\\begin{bmatrix} 1 & -1 \\\\ 0 & 1 \\end{bmatrix}");
  assert.equal(b.textContent, "[1−101]");
  assert.equal(b.find(".mx-cell").length, 4);
  assert.equal(mathText("\\begin{vmatrix} a & b \\\\ c & d \\end{vmatrix}"), "|abcd|");
  assert.equal(mathText("\\begin{Bmatrix} x \\end{Bmatrix}"), "{x}");
  // A matrix inside a case, \& and braces are not this level's columns, \\[4pt] is a row.
  const cases = renderMath("f = \\begin{cases} \\begin{pmatrix} 1 & 2 \\end{pmatrix} & \\text{if } {a \\& b} \\\\[4pt] 0 & \\text{else} \\end{cases}");
  const cells = cases.find(".mx-cell").filter((c) => c.parentNode.parentNode.classList.contains("mx-grid-cases"));
  assert.equal(cells.length, 4);
  assert.equal(cells[1].textContent.replace(/\u00a0/g, " "), "if a&b");
  assert.equal(cells[0].find(".mx-cell").length, 2);
  assert.equal(cells[1].style.textAlign, "left");
  // aligned: right, then left, around the &.
  const al = renderMath("\\begin{aligned} a &= b + c \\\\ d &= e \\end{aligned}", true);
  const row = al.find(".mx-cell");
  assert.equal(row.length, 4);
  assert.deepEqual(row.slice(0, 2).map((c) => c.style.textAlign), ["right", "left"]);
  assert.equal(al.textContent, "a=b+cd=e");
  // array: its column spec is not a cell, \hline is no text.
  const arr = renderMath("\\begin{array}{c|l} a & b \\\\ \\hline c & d \\end{array}");
  assert.equal(arr.textContent, "abcd");
  assert.equal(arr.find(".mx-cell")[1].style.textAlign, "left");
  assert.equal(mathText("\\binom{n}{k}"), "(nk)");
  assert.equal(mathText("\\begin{align*} x &= 1 \\end{align*}"), "x=1");
});

test("relations and operations get their room, a sign in front does not", () => {
  const f = renderMath("-a + b = c");
  assert.equal(f.textContent, "−a+b=c");
  assert.equal(f.find(".mx-rel").length, 1);
  assert.equal(f.find(".mx-bin").length, 1);
});

test("a minus beside a fraction is drawn with the fraction's rule, its text kept", () => {
  const f = renderMath("-\\frac{1}{2} - \\frac{1}{3}", true);
  assert.equal(f.textContent, "−12−13");
  assert.equal(f.find(".mx-minus").length, 2);
  assert.equal(f.find(".mx-bin").length, 1);
  assert.equal(renderMath("-a + b").find(".mx-minus").length, 0);
});

test("on a line of its own, sums take their limits above and below", () => {
  const display = renderMath("\\sum_{k=1}^{n} k = \\lim_{x\\to 0} f", true);
  assert.equal(display.find(".mx-limits").length, 2);
  assert.equal(display.textContent, "∑k=1nk=limx→0f");
  // In the text, the same limits move beside the sum: MathML's movablelimits.
  assert.equal(renderMath("\\sum_{k=1}^{n} k").find(".mx-bigop")[0].getAttribute("movablelimits"), "true");
  assert.equal(renderMath("\\int_0^1 x\\,dx", true).find(".mx-int").length, 1);
  assert.equal(mathText("\\underbrace{a+b}_{n}"), "a+bn");
  assert.equal(renderMath("\\overbrace{a+b}^{n}").find(".mx-overbrace").length, 1);
  assert.equal(mathText("\\overset{!}{=} \\xrightarrow{f}"), "=!⟶f");
  assert.equal(mathText("\\boxed{E=mc^2} \\tag{1}"), "E=mc2  (1)");
});

test("the whole catalogue of symbols, and the constructs around them", () => {
  // AMS relations, arrows, Hebrew, suits: each its own sign, none its name.
  assert.equal(mathText("a \\lessgtr b \\twoheadrightarrow c \\nRightarrow d"), "a≶b↠c⇏d");
  assert.equal(mathText("\\beth \\clubsuit \\varDelta \\llbracket x \\rrbracket"), "ℶ♣𝛥⟦x⟧");
  assert.equal(mathText("\\limsup_n a_n"), "lim supnan");
  // \dfrac, \binom, \cancel, \pmod, \substack, \displaystyle.
  const f = renderMath("\\dfrac{1}{2} \\binom{n}{k} \\cancel{x} a \\equiv b \\pmod{n}");
  assert.equal(f.find(".mx-frac").length, 2);
  assert.equal(f.find(".mx-cancel").length, 1);
  assert.equal(f.textContent.replace(/\s/g, ""), "12(nk)xa≡b(modn)");
  assert.equal(renderMath("\\sum_{\\substack{i<n \\\\ i \\ne j}} a_i").find(".mx-grid-small").length, 1);
  assert.equal(renderMath("\\displaystyle \\int_0^1 f").find("mrow")[1].getAttribute("displaystyle"), "true");
  // Numbers stay whole, brackets as written keep their size.
  const n = renderMath("3.14 (x)");
  assert.equal(n.find("mn")[0].textContent, "3.14");
  assert.equal(n.find("mo")[0].getAttribute("stretchy"), "false");
});

test("TeX's decimal comma keeps its number whole", () => {
  // 9{,}81 is how TeX writes 9,81 with no room after the comma; a bare 9,81 is a list.
  const n = renderMath("g = 9{,}81\\,\\mathrm{m/s^2}");
  assert.equal(n.find("mn")[0].textContent, "9,81");
  assert.equal(renderMath("(12{,}5)^2").find("mn")[0].textContent, "12,5");
  assert.equal(renderMath("x{,}y").find("mn").length, 0);
});

test("an escaped dollar in \\text is a dollar sign, not the edge of a formula", () => {
  assert.equal(mathText("\\text{costs \\$5 and \\$6}"), "costs $5 and $6");
  assert.equal(mathText("\\text{if $x$ is \\$1}"), "if x is $1");
});

test("\\nleqslant and \\ngeqslant are the slanted signs struck through, not \\lneq and \\gneq", () => {
  assert.equal(mathText("a \\nleqslant b").replace(/\s/g, ""), "a⩽\u0338b");
  assert.equal(mathText("a \\ngeqslant b").replace(/\s/g, ""), "a⩾\u0338b");
  assert.notEqual(mathText("\\nleqslant"), mathText("\\lneq"));
});

test("\\overline and \\underline: a rule over all they cover, clear of its scripts", () => {
  // The case that came in: the conjugate of e^z drew a short bar through the z.
  const conj = renderMath("\\overline{e^z} = e^{\\bar z}");
  const over = conj.find(".mx-overline");
  assert.equal(over.length, 1);
  assert.equal(over[0].find("msup").length, 1);
  // No font glyph that does not stretch.
  assert.ok(!conj.textContent.includes("‾"));
  assert.equal(mathText("\\overline{e^z}"), "ez");
  assert.equal(renderMath("\\overline{\\frac{a}{b}}").find(".mx-overline")[0].find("mfrac").length, 1);
  assert.equal(renderMath("\\overline{\\overline{z}}").find(".mx-overline").length, 2);
  const under = renderMath("\\underline{a+b}");
  assert.equal(under.find(".mx-underline").length, 1);
  assert.ok(!under.textContent.includes("_"));
  // \bar on one letter stays the accent it was.
  assert.equal(renderMath("\\bar z").find("mover").length, 1);
});

test("\\widetilde and \\widecheck span what they cover; \\widehat keeps the font's", () => {
  assert.equal(renderMath("\\widetilde{f(x)}").find(".mx-widetilde").length, 1);
  assert.equal(renderMath("\\widecheck{AB}").find(".mx-widecheck").length, 1);
  assert.equal(mathText("\\widetilde{xyz}"), "xyz");
  const hat = renderMath("\\widehat{ABC}");
  assert.equal(hat.find("mover").length, 1);
  assert.ok(hat.textContent.includes("̂"));
  // \tilde on one letter stays the accent it was.
  assert.equal(renderMath("\\tilde f").find("mover").length, 1);
});

test("x^{\\prime} sets its primes as x' does, not raised once more", () => {
  for (const tex of ["x^{\\prime}", "x^\\prime", "f^{\\prime\\prime}(x)"]) {
    const f = renderMath(tex);
    assert.equal(f.find("msup").length, 0, tex);
    assert.ok(f.find(".mx-prime").length >= 1, tex);
  }
  assert.equal(renderMath("f^{\\prime\\prime}").find(".mx-prime").length, 2);
  assert.equal(mathText("x^{\\prime}"), mathText("x'"));
  // A prime with more in its superscript is still a superscript.
  assert.equal(renderMath("x^{\\prime 2}").find("msup").length, 1);
  assert.equal(renderMath("x'^2").find("msup").length, 1);
  assert.equal(renderMath("x_1^{\\prime}").find("msubsup").length, 1);
});

test("a long formula among the words may go on to the next line, after = or between terms", () => {
  // As an answer wrote it: one box wider than the chat, which then scrolled sideways.
  const tex = "P(\\max = 5) = P(\\max \\le 5) - P(\\max \\le 4) = (5/6)^4 - (4/6)^4 = 369/1296";
  const wrap = renderMath(tex, false, true);
  assert.equal(wrap.className, "mx-wrap");
  assert.equal(wrap.getAttribute("aria-label"), tex);
  const pieces = wrap.find("MATH").map((p) => p.textContent.replace(/ /g, " "));
  // After each = and each − between terms; never inside the brackets.
  assert.deepEqual(pieces, ["P(max=5)=", "P(max≤5)−", "P(max≤4)=", "(5/6)4−", "(4/6)4=", "369/1296"]);
  assert.equal(wrap.find("WBR").length, pieces.length - 1);
  // A sign in front, two relations side by side, the end: no break there.
  assert.deepEqual(renderMath("-x \\le\\, = y", false, true).find("MATH").map((p) => p.textContent.replace(/ /g, " ")).length, 2);
  // One formula when it cannot break, on a line of its own, or in a card's one line.
  assert.equal(renderMath("x^2", false, true).tagName, "MATH");
  assert.equal(renderMath(tex, true, true).tagName, "MATH");
  assert.equal(renderMath(tex).tagName, "MATH");
});
