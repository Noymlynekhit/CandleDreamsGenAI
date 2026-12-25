// Final presentation deck: slides/final.pptx (+ slides/final_speaker_notes.md).
//
//   cd slides/build && npm install && node build_deck.js
//
// Every number comes from slide_data.json (written by slide_data.py from results/) or assets/assets_info.json
// (written by make_assets.py). Literature numbers are quoted with their source in LIT below.
// Design rule from the midterm feedback: one message per slide, the title states it, few words on the slide,
// the full explanation in the speaker notes, all detail in the backup section.
"use strict";
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require("./apply_theme.js");

const D = JSON.parse(fs.readFileSync(path.join(__dirname, "slide_data.json"), "utf8"));
const AI = JSON.parse(fs.readFileSync(path.join(__dirname, "assets/assets_info.json"), "utf8"));
const ASSET = (f) => path.join(__dirname, "assets", f);
const OUT = path.join(__dirname, "..", "final.pptx");
const NOTES_MD = path.join(__dirname, "..", "final_speaker_notes.md");

// Literature numbers (not ours), with the table they come from.
const LIT = {
  dtd_aiforge: 0.563,     // DocTamper's DTD on AIForge-Doc v1, image AUC (AIForge-Doc Tab. 2)
  trufor_aiforge: 0.751,  // TruFor on AIForge-Doc v1, image AUC (AIForge-Doc Tab. 2)
};
// Pilot evidence (results/metrics/pilot_phase2_gate.txt and docs/interim_handoff.md section 2).
const PILOT = { plain_sdxl_readable: "2 of 19", anytext_readable: "34%", interim_train_receipts: 372 };

// ---------------------------------------------------------------- theme
const THEME = {
  name: "FinShield",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1C2B3A", lt1: "FFFFFF", dk2: "4A5A6A", lt2: "F1F4F7",
    accent1: "0E8C7F",  // B, ours (teal)
    accent2: "8E9AA8",  // A, traditional (slate grey)
    accent3: "E8A33D",  // the edited box (amber)
    accent4: "C8553D",  // model heat, failures (red)
    accent5: "7B6FA8",  // TruFor (violet)
    accent6: "2F6690",  // info (blue)
    hlink: "2F6690", folHlink: "7B6FA8",
  },
};
const HEX = THEME.colors;
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "FinShield: catching AI-edited receipts (final presentation)";
pres.author = "Sean Egorov, Noy Mlynek";
const C = pres.SchemeColor;
const COL = { B: C.accent1, A: C.accent2, TruFor: C.accent5, edit: C.accent3, heat: C.accent4, info: C.accent6 };
const W = 13.333, MX = 0.6, CW = W - 2 * MX;
const LINE = "D5DCE3", GRID = "E3E8ED";

// ---------------------------------------------------------------- helpers
const mean = (a) => a.reduce((s, x) => s + x, 0) / a.length;
const f2 = (x) => x.toFixed(2);
const sgn = (x, d = 2) => (x >= 0 ? "+" : "\u2212") + Math.abs(x).toFixed(d);
const pct = (x) => Math.round(x * 100);
const arr = (t) => t.replace(/->/g, "\u2192");
const fmtInt = (n) => n.toLocaleString("en-US");
const m = (set, c, key) => mean(D.models[set][c].map((r) => r[key]));
const shadow = () => ({ type: "outer", color: "000000", opacity: 0.14, blur: 6, offset: 2, angle: 90 });

function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}
// place an image inside a box, keeping its aspect ratio; returns the placed rectangle
function img(slide, file, x, y, w, h, opts = {}) {
  const s = pngSize(ASSET(file));
  const r = Math.min(w / s.w, h / s.h);
  const iw = s.w * r, ih = s.h * r;
  const ix = opts.align === "left" ? x : x + (w - iw) / 2;
  const iy = opts.valign === "top" ? y : y + (h - ih) / 2;
  slide.addImage({ path: ASSET(file), x: ix, y: iy, w: iw, h: ih, altText: opts.alt || file, objectName: opts.name || file });
  return { x: ix, y: iy, w: iw, h: ih };
}
function text(slide, t, o) {
  slide.addText(t, { isTextBox: true, margin: 0, color: C.text1, fontSize: 14, valign: "top", ...o });
}
function card(slide, x, y, w, h, o = {}) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    x, y, w, h, rectRadius: 0.08, fill: { color: o.fill || C.background1 },
    line: { color: o.line || LINE, width: o.lineW || 0.75 }, shadow: o.shadow === false ? undefined : shadow(),
    objectName: o.name || "card",
  });
}
function chip(slide, t, x, y, w, h, fill, o = {}) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: h / 2, fill: { color: fill }, line: { color: fill } });
  text(slide, t, { x, y, w, h, align: "center", valign: "middle", fontSize: o.fontSize || 12, bold: true, color: o.color || C.background1 });
}
function numCircle(slide, n, x, y, d = 0.42, fill = C.text1) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill } });
  text(slide, String(n), { x, y, w: d, h: d, align: "center", valign: "middle", fontSize: 14, bold: true, color: C.background1 });
}
function hline(slide, x, y, w, color, width = 1, dash) {
  slide.addShape(pres.shapes.LINE, { x, y, w, h: 0, line: { color, width, ...(dash ? { dashType: dash } : {}) } });
}
function vline(slide, x, y, h, color, width = 1, dash) {
  slide.addShape(pres.shapes.LINE, { x, y, w: 0, h, line: { color, width, ...(dash ? { dashType: dash } : {}) } });
}
function arrow(slide, x, y, w, color = C.text2) {
  slide.addShape(pres.shapes.LINE, { x, y, w, h: 0, line: { color, width: 2, endArrowType: "triangle" } });
}
function caption(slide, t) {
  text(slide, t, { x: MX, y: 6.6, w: CW, h: 0.36, fontSize: 10.5, color: C.text2, valign: "bottom" });
}
const NOTES = [];
function notes(slide, title, lines) {
  const body = Array.isArray(lines) ? lines.join(" ") : lines;
  slide.addNotes(body);
  NOTES.push({ title, body });
}

// ---------------------------------------------------------------- layouts (slide frames)
const FOOT = "FinShield  \u00b7  Final presentation  \u00b7  Generative AI course, HIT  \u00b7  Dec 2026";
pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: HEX.dk1 },
  objects: [{ placeholder: { options: { name: "title", type: "title", x: MX, y: 0.95, w: 6.4, h: 1.5, fontSize: 40, bold: true, color: C.background1, align: "left", valign: "top", margin: 0 }, text: "" } }],
});
pres.defineSlideMaster({
  title: "DARK",
  background: { color: HEX.dk1 },
  objects: [{ placeholder: { options: { name: "title", type: "title", x: MX, y: 0.45, w: CW, h: 0.75, fontSize: 34, bold: true, color: C.background1, align: "left", valign: "top", margin: 0 }, text: "" } }],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: HEX.lt1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 0.38, w: CW, h: 0.85, fontSize: 30, bold: true, color: C.text1, align: "left", valign: "top", margin: 0 }, text: "" } },
    { text: { text: FOOT, options: { x: MX, y: 7.05, w: 9, h: 0.3, fontSize: 10, color: C.text2, margin: 0 } } },
  ],
  slideNumber: { x: 12.13, y: 7.05, w: 0.6, h: 0.3, fontSize: 10, color: C.text2, align: "right" },
});
pres.defineSlideMaster({
  title: "BACKUP",
  background: { color: HEX.lt1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 0.38, w: 10.4, h: 0.85, fontSize: 26, bold: true, color: C.text1, align: "left", valign: "top", margin: 0 }, text: "" } },
    { text: { text: "BACKUP  \u00b7  FOR QUESTIONS", options: { x: 10.73, y: 0.42, w: 2.0, h: 0.3, fontSize: 10, bold: true, color: C.text2, align: "right", margin: 0 } } },
    { text: { text: FOOT, options: { x: MX, y: 7.05, w: 9, h: 0.3, fontSize: 10, color: C.text2, margin: 0 } } },
  ],
  slideNumber: { x: 12.13, y: 7.05, w: 0.6, h: 0.3, fontSize: 10, color: C.text2, align: "right" },
});

// ---------------------------------------------------------------- derived numbers
const SETS = [
  { k: "t1", name: "T1 \u00b7 AnyText", sub: `our receipts, ${D.data.t1.edits} edits` },
  { k: "t2", name: "T2 \u00b7 AIForge-Doc v1", sub: `Gemini-Nano, Qwen, ${fmtInt(D.data.t2["tampered/gemini-nano"] + D.data.t2["tampered/qwen-inpaint"])} edits` },
  { k: "t3", name: "T3 \u00b7 AIForge-Doc v2", sub: `GPT-image-2, ${fmtInt(D.data.t3["tampered/openai-gpt-image-2"])} edits` },
];
const nTestEdits = D.data.t1.edits + D.data.t2["tampered/gemini-nano"] + D.data.t2["tampered/qwen-inpaint"] + D.data.t3["tampered/openai-gpt-image-2"];
const gap = Object.fromEntries(SETS.map((s) => [s.k, D.verdict.H2[s.k].mean]));
const banTD = D.data.banned_in_data.train + D.data.banned_in_data.dev;
const tp = D.data.train_pages_per_condition;
const catchB = Object.fromEntries(SETS.map((s) => [s.k, m(s.k, "B", "tpr")]));
const catchA = Object.fromEntries(SETS.map((s) => [s.k, m(s.k, "A", "tpr")]));
const faB = { t1: m("t1", "B", "fpr"), af: mean([m("t2", "B", "fpr"), m("t3", "B", "fpr")]) }; // T2 and T3 share authentic pages
const faA = { t1: m("t1", "A", "fpr"), af: mean([m("t2", "A", "fpr"), m("t3", "A", "fpr")]) };
const thrB = AI.pipeline.B.threshold;
const nSealed = nTestEdits - D.data.t1.edits; // T2 + T3
const RD = D.t1_readable;                      // T1, OCR-readable edits only (named as primary at the midterm)
const nRD = RD.runs[0].n_edits;
const interimB = mean(D.interim_t1.B);         // the midterm's models on the same T1 pages
const LAT = D.latency.models.segformer;        // scripts/measure_latency.py, dev pages

// ================================================================= MAIN SLIDES
// ---- 1. Title
pres.addSection({ title: "Introduction" });
{
  const s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Introduction" });
  text(s, "GENERATIVE AI COURSE  \u00b7  FINAL PRESENTATION", { x: MX, y: 0.55, w: 7, h: 0.3, fontSize: 12, bold: true, color: C.accent3, charSpacing: 2 });
  s.addText("Catching AI-edited receipts", { placeholder: "title" });
  text(s, "FinShield", { x: MX, y: 2.6, w: 6.4, h: 0.5, fontSize: 22, color: C.background2, fontFace: THEME.headFontFace, italic: true });
  text(s, "Does a detector trained on AI-made edits catch AI edits from generators it has never seen?",
    { x: MX, y: 3.35, w: 6.2, h: 1.2, fontSize: 20, color: C.background1 });
  text(s, "Sean Egorov  \u00b7  Noy Mlynek\nHIT  \u00b7  December 2026", { x: MX, y: 5.6, w: 6, h: 0.8, fontSize: 14, color: C.background2 });
  // right: real vs edited, same box
  card(s, 7.35, 1.0, 5.38, 5.4, { fill: C.background1, shadow: false, line: HEX.lt1 });
  text(s, "REAL RECEIPT", { x: 7.65, y: 1.25, w: 4.8, h: 0.3, fontSize: 12, bold: true, color: C.text2 });
  img(s, "field_amount_none.png", 7.65, 1.6, 4.78, 1.75, { alt: "Real CORD receipt: TOTAL 63.000" });
  text(s, "SAME BOX, EDITED BY OUR AI EDITOR", { x: 7.65, y: 3.65, w: 4.8, h: 0.3, fontSize: 12, bold: true, color: C.accent1 });
  img(s, "field_amount_glyph_sdxl_inpaint.png", 7.65, 4.0, 4.78, 1.75, { alt: "Same receipt after our generative edit: TOTAL 65.000" });
  text(s, `${AI.field_amount.original}  \u2192  ${AI.field_amount.target}`, { x: 7.65, y: 5.85, w: 4.8, h: 0.35, fontSize: 12, color: C.text2 });
  notes(s, "1. Title", [
    "About 40 seconds. Hi, we are Sean and Noy.",
    "Look at the two pictures on the right. The top one is a real receipt that says the total is 63,000. The bottom one is the same receipt after an AI image editor changed one number: now it says 65,000, and it still looks printed.",
    "Our project asks one question: if we train a detector on edits like this one, made by an AI editor, will it also catch AI edits made by other generators that it has never seen?",
    "We will show the problem, how we built and tested the detector, the results, where it fails, and what we learned.",
  ]);
}

// ---- 2. Problem
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Introduction" });
  s.addText("AI editors can rewrite one field on a real receipt", { placeholder: "title" });
  text(s, "REAL", { x: MX, y: 1.5, w: 3, h: 0.3, fontSize: 12, bold: true, color: C.text2 });
  img(s, "field_item_none.png", MX, 1.85, 6.3, 1.45, { align: "left", alt: "Real item line" });
  text(s, "AI-EDITED (THE ITEM NAME WAS REPLACED)", { x: MX, y: 3.55, w: 6.3, h: 0.3, fontSize: 12, bold: true, color: C.accent1 });
  img(s, "field_item_glyph_sdxl_inpaint.png", MX, 3.9, 6.3, 1.45, { align: "left", alt: "Same line after a generative edit" });
  text(s, "Who needs a detector: analysts who approve expense claims, refunds and loans from receipt photos.",
    { x: MX, y: 5.65, w: 6.3, h: 0.7, fontSize: 15 });
  // right: published detectors on AI-edited receipts
  text(s, "Published detectors on AI-edited receipts and forms", { x: 7.45, y: 1.5, w: 5.28, h: 0.35, fontSize: 16, bold: true });
  const stats = [
    [f2(LIT.dtd_aiforge), "DocTamper's detector (built for traditional edits)"],
    [f2(LIT.trufor_aiforge), "TruFor, a strong general forensic detector"],
  ];
  stats.forEach(([v, l], i) => {
    const y = 2.0 + i * 1.75;
    card(s, 7.45, y, 5.28, 1.5);
    text(s, v, { x: 7.7, y: y + 0.2, w: 1.9, h: 1.1, fontSize: 44, bold: true, color: C.accent4, valign: "middle", fontFace: THEME.headFontFace });
    text(s, [{ text: "AUC on AIForge-Doc v1", options: { bold: true, breakLine: true } }, { text: l }],
      { x: 9.65, y: y + 0.25, w: 2.9, h: 1.0, fontSize: 14, valign: "middle" });
  });
  card(s, 7.45, 5.55, 5.28, 0.8, { fill: C.background2, shadow: false });
  text(s, "AUC 0.5 = a coin flip, 1.0 = always right. The benchmark trained no detector on AI edits.",
    { x: 7.65, y: 5.6, w: 4.95, h: 0.7, fontSize: 13, valign: "middle" });
  caption(s, "Images: CORD v2 test receipt cord_test_0022 (real) and our glyph-guided SDXL edit of it. Numbers: AIForge-Doc v1 [3] (arXiv 2602.20569), Table 2, image-level AUC.");
  notes(s, "2. The problem", [
    "About one minute. Image editors can now rewrite a single field on a real receipt, an item name or a price, and keep the font, the ink and the paper. On the left, the second line of a real receipt was replaced by our own AI editor.",
    "Why it matters: expense claims, refunds and small loans are approved from receipt photos.",
    `On the right is the gap. AIForge-Doc, a 2026 benchmark of AI-edited receipts and forms, tested published detectors without training them on such edits. DocTamper's detector, built for traditional edits, gets ${f2(LIT.dtd_aiforge)}, which is close to a coin flip. TruFor, a strong general detector, gets ${f2(LIT.trufor_aiforge)}.`,
    "AUC, the number on these cards, is the same measure we use later: 0.5 means guessing, 1.0 means always right. The paper leaves open whether training a detector on AI edits helps. That is our question.",
  ]);
}

// ---- 3. System
pres.addSection({ title: "Method" });
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method" });
  s.addText("Our system: a receipt photo in, a \u201cplease review\u201d flag out", { placeholder: "title" });
  const xs = [0.6, 3.08, 5.56, 8.04, 10.52], bw = 2.2, y0 = 1.5, bh = 3.85;
  const steps = [
    ["Receipt photo", "Any phone photo or scan of one receipt"],
    ["SegFormer-B2", "Segmentation network, fine-tuned by us"],
    ["Heatmap", "How likely each pixel was edited (red)"],
    ["Page score", "Mean of the 500 most suspicious pixels"],
    ["Review flag", "Above the threshold \u2192 a person checks it"],
  ];
  steps.forEach(([h, d], i) => {
    card(s, xs[i], y0, bw, bh);
    numCircle(s, i + 1, xs[i] + 0.15, y0 + 0.15, 0.4, C.text1);
    text(s, h, { x: xs[i] + 0.65, y: y0 + 0.17, w: bw - 0.75, h: 0.4, fontSize: 15, bold: true, valign: "middle" });
    text(s, d, { x: xs[i] + 0.15, y: y0 + 2.95, w: bw - 0.3, h: 0.8, fontSize: 13, color: C.text2 });
    if (i < 4) arrow(s, xs[i] + bw + 0.02, y0 + 1.7, 0.24);
  });
  img(s, "pipe_page.png", xs[0] + 0.15, y0 + 0.7, bw - 0.3, 2.15, { alt: "Test receipt cord_test_0070 with an AnyText edit" });
  // model box
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: xs[1] + 0.3, y: y0 + 0.85, w: bw - 0.6, h: 1.85, rectRadius: 0.08, fill: { color: C.text1 }, line: { color: C.text1 } });
  text(s, `SegFormer-B2\n27M parameters\n512 px tiles\n${LAT.median_s.toFixed(1)} s per receipt`, { x: xs[1] + 0.3, y: y0 + 0.85, w: bw - 0.6, h: 1.85, align: "center", valign: "middle", fontSize: 14, color: C.background1, bold: true });
  img(s, "pipe_heat_B.png", xs[2] + 0.15, y0 + 0.7, bw - 0.3, 2.15, { alt: "Model B heatmap over the edited amount" });
  text(s, f2(AI.pipeline.B.score), { x: xs[3] + 0.15, y: y0 + 0.75, w: bw - 0.3, h: 1.1, fontSize: 48, bold: true, align: "center", valign: "middle", color: C.accent1, fontFace: THEME.headFontFace });
  text(s, `threshold ${f2(thrB)}\n(set on dev data)`, { x: xs[3] + 0.15, y: y0 + 1.9, w: bw - 0.3, h: 0.8, fontSize: 13, align: "center", color: C.text2 });
  chip(s, "FLAG FOR REVIEW", xs[4] + 0.2, y0 + 1.4, bw - 0.4, 0.55, C.accent3, { fontSize: 13, color: C.text1 });
  // scope chips
  const scope = [["Input", "one receipt photo"], ["Output", "heatmap + review flag"], ["User", "claims analyst, who decides"], ["Scope", "pixels only, not whether a price is true"]];
  scope.forEach(([k, v], i) => {
    const x = 0.6 + i * 3.08;
    card(s, x, 5.55, 2.9, 0.85, { fill: C.background2, shadow: false });
    text(s, [{ text: k + "  ", options: { bold: true, color: C.accent1 } }, { text: v }], { x: x + 0.15, y: 5.55, w: 2.65, h: 0.85, fontSize: 13, valign: "middle" });
  });
  caption(s, `Real run of our model B (seed 0) on test receipt cord_test_0070, AnyText edit ${arr(AI.pipeline.edit)}: score ${f2(AI.pipeline.B.score)} \u2265 threshold ${f2(thrB)}, flagged. Model A scores the same page ${f2(AI.pipeline.A.score)} (threshold ${f2(AI.pipeline.A.threshold)}): not flagged.`);
  notes(s, "3. Our system", [
    "About one minute. This is the system, with a real input and output.",
    "One: a photo of a receipt. Two: SegFormer-B2, a segmentation network with a pretrained encoder that we fine-tuned; it reads the page in 512-pixel tiles. Three: it outputs a heatmap, the probability that each pixel was edited. Here the red covers exactly the number that was changed, 222,000 to 228,000. Four: one page score, the average of the 500 most suspicious pixels. Five: if the score is above a threshold, a person reviews the receipt.",
    `It takes about ${LAT.median_s.toFixed(1)} seconds per receipt on one desktop graphics card.`,
    `This receipt is from our test set and was edited by AnyText, a generator our model never saw. Model B gives ${f2(AI.pipeline.B.score)} and flags it. Model A, trained on traditional edits, gives ${f2(AI.pipeline.A.score)} and lets it through.`,
    "The user is an analyst, and the system only decides who looks at a receipt. It checks pixels; it cannot know whether a price is true.",
  ]);
}

// ---- 4. Experiment design
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method" });
  s.addText("The experiment: one detector, two kinds of training edits", { placeholder: "title" });
  // source
  card(s, MX, 2.35, 2.35, 2.2, { fill: C.background2, shadow: false });
  text(s, [{ text: fmtInt(D.data.receipts_total), options: { fontSize: 32, bold: true, breakLine: true, fontFace: THEME.headFontFace } },
    { text: "real receipts", options: { breakLine: true } }, { text: "CORD, WildReceipt, SROIE", options: { fontSize: 12, color: C.text2 } }],
  { x: MX + 0.2, y: 2.45, w: 2.0, h: 2.0, fontSize: 15, valign: "middle" });
  arrow(s, 3.0, 2.85, 0.45); arrow(s, 3.0, 4.05, 0.45);
  // lanes
  const lanes = [
    ["A", "Traditional edit", "erase the text, type the new value", "field_item_text_rerender.png", COL.A, 1.5],
    ["B", "Generative edit (AI)", "type it, then SDXL repaints the box", "field_item_glyph_sdxl_inpaint.png", COL.B, 3.95],
  ];
  lanes.forEach(([k, h, d, f, col, y]) => {
    card(s, 3.5, y, 4.35, 2.2);
    numCircle(s, k, 3.68, y + 0.17, 0.45, col);
    text(s, [{ text: h, options: { bold: true, breakLine: true } }, { text: d, options: { color: C.text2, fontSize: 13 } }], { x: 4.25, y: y + 0.12, w: 3.5, h: 0.8, fontSize: 15 });
    img(s, f, 3.68, y + 1.0, 4.0, 1.05, { alt: `Training edit, condition ${k}` });
  });
  arrow(s, 7.9, 2.6, 0.45); arrow(s, 7.9, 5.05, 0.45);
  card(s, 8.4, 1.5, 1.85, 4.65, { fill: C.text1, line: HEX.dk1 });
  text(s, "Same model\nsame settings\n\n3 training runs each", { x: 8.5, y: 1.5, w: 1.65, h: 4.65, fontSize: 15, bold: true, color: C.background1, align: "center", valign: "middle" });
  arrow(s, 10.3, 3.82, 0.3);
  card(s, 10.65, 1.5, 2.08, 4.65);
  text(s, "Tested on generators neither model saw", { x: 10.78, y: 1.62, w: 1.85, h: 0.85, fontSize: 13, bold: true });
  SETS.forEach((t, i) => {
    const y = 2.55 + i * 1.2;
    text(s, [{ text: t.name.split(" \u00b7 ")[0], options: { bold: true, color: C.accent3, breakLine: true } }, { text: t.name.split(" \u00b7 ")[1], options: { bold: true, breakLine: true } }, { text: t.sub, options: { fontSize: 11, color: C.text2 } }],
      { x: 10.78, y, w: 1.85, h: 1.1, fontSize: 13 });
  });
  text(s, [{ text: "H2  ", options: { bold: true, color: C.accent1 } }, { text: "B beats A on the unseen generators (main question)" },
    { text: "        H1  ", options: { bold: true, color: C.accent5 } }, { text: "B beats TruFor, used without training" }],
  { x: MX, y: 6.25, w: CW, h: 0.35, fontSize: 14 });
  caption(s, "A and B use the same receipts, the same field, the same new text and the same box. Only the edit method differs, so a difference in results comes from the training edits.");
  notes(s, "4. The experiment", [
    "About one minute and fifteen seconds. This is the core of the project.",
    `We start from ${fmtInt(D.data.receipts_total)} real receipts from three public datasets. On the receipts we edit, we pick one field and one new value, and edit that field in two ways. A is a traditional edit: erase the old text and type the new value in a similar font. B is a generative edit: the same start, then the SDXL image generator repaints the whole box, so the pixels come from an AI model.`,
    "We train the same network twice, once on A edits and once on B edits, with identical settings, three times each, to see how much results vary between runs.",
    "Then we test both on edits from generators neither model ever saw: AnyText on our own test receipts, and two versions of the AIForge-Doc benchmark, edited by Gemini-Nano, Qwen and GPT-image-2.",
    "Our main hypothesis, H2: B beats A on these unseen generators. H1: B also beats TruFor, a ready-made detector we use without training.",
  ]);
}

// ---- 5. Data
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method" });
  s.addText("The data: real receipts, one field edited in matched ways", { placeholder: "title" });
  const cols = [["none", "Real", C.text2], ["text_rerender", "A: traditional", COL.A], ["glyph_sdxl_inpaint", "B: generative (AI)", COL.B], ["anytext", "AnyText (test only)", C.accent3]];
  const cx = (i) => MX + i * 3.1, cw = 2.85;
  cols.forEach(([, h, col], i) => {
    s.addShape(pres.shapes.RECTANGLE, { x: cx(i), y: 1.45, w: 0.2, h: 0.2, fill: { color: col }, line: { color: col } });
    text(s, h, { x: cx(i) + 0.3, y: 1.4, w: cw - 0.3, h: 0.3, fontSize: 13, bold: true, valign: "middle" });
  });
  [["amount", 1.75], ["item", 2.95]].forEach(([tag, y]) => {
    cols.forEach(([ed], i) => img(s, `field_${tag}_${ed}.png`, cx(i), y, cw, 1.05, { align: "left", alt: `${tag} field, ${ed}` }));
  });
  text(s, `Row 1: ${AI.field_amount.original} \u2192 ${AI.field_amount.target}.   Row 2: ${AI.field_item.original} \u2192 ${AI.field_item.target}.   Amber box = the edited field (the label the model learns).`,
    { x: MX, y: 4.1, w: CW, h: 0.35, fontSize: 12, color: C.text2 });
  const stats = [
    [fmtInt(D.data.receipts_total), "real receipts from 3 public datasets"],
    [fmtInt(tp.edits), `edited training receipts per condition, plus ${fmtInt(tp.authentic)} real pages`],
    [fmtInt(nTestEdits), "test edits from 4 generators never used in training"],
    [fmtInt(banTD), "receipts removed: they are sources of the AIForge test images"],
  ];
  stats.forEach(([v, l], i) => {
    card(s, cx(i), 4.65, cw, 1.75);
    text(s, v, { x: cx(i) + 0.2, y: 4.75, w: cw - 0.4, h: 0.75, fontSize: 32, bold: true, color: C.accent1, fontFace: THEME.headFontFace, valign: "middle" });
    text(s, l, { x: cx(i) + 0.2, y: 5.5, w: cw - 0.4, h: 0.8, fontSize: 13 });
  });
  caption(s, `Quality filter (decided before training): a training edit whose new text OCR cannot read (character error rate > 0.2) is dropped for A and B together. Counts: data/processed/final_v1/build_info.json; images: test receipts cord_test_0015, cord_test_0022.`);
  notes(s, "5. The data", [
    "About one minute. Here is what the edits look like. Each row is one field on one real test receipt. The first column is the real field, then our traditional edit A, our generative edit B, and AnyText, a third generator we only use for testing. The amber box is the edited area, which is also the label the model learns.",
    "Notice that A looks typed on top, while B blends into the paper. That is exactly why we expect B to be the better teacher.",
    `In numbers: ${fmtInt(D.data.receipts_total)} real receipts. Each condition trains on ${fmtInt(tp.edits)} edited receipts plus ${fmtInt(tp.authentic)} real pages. The tests have ${fmtInt(nTestEdits)} edits from four generators.`,
    `Two cleaning steps. First, ${fmtInt(banTD)} of our receipts turned out to be the source images of AIForge's test set, found by image hashing, so we removed them from training and development; otherwise the test would leak. Second, we dropped training edits whose new text OCR could not read, always A and B together, so the conditions stay matched.`,
  ]);
}

// ---- 6. Fair testing
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method" });
  s.addText("Fair by design: T2 and T3 stayed sealed until the end", { placeholder: "title" });
  const stages = [
    ["TRAIN", "fit the weights", `${fmtInt(tp.authentic + tp.edits)} pages per condition`, C.text2],
    ["DEV", "pick the checkpoint and the threshold", `${fmtInt(D.data.dev_pages.authentic + D.data.dev_pages.A + D.data.dev_pages.B)} pages, both edit types`, C.accent6],
    ["CHECK (T1)", "look at errors, plan fixes; not a sealed test", `${D.data.t1.edits} AnyText edits, first run 30 Nov`, C.accent5],
    ["FREEZE", "write the test rules down; both of us agree", "docs/freeze.md, 22 Dec", C.accent3],
    ["TEST (T2, T3)", "open once; change nothing after", `${fmtInt(nSealed)} AIForge-Doc edits`, C.accent1],
  ];
  stages.forEach(([h, d, n, col], i) => {
    const x = MX + i * 2.483, w = 2.2;
    card(s, x, 1.5, w, 1.95);
    chip(s, h, x + 0.15, 1.65, 1.5, 0.38, col, { fontSize: 12, color: h === "FREEZE" ? C.text1 : C.background1 });
    text(s, d, { x: x + 0.15, y: 2.15, w: w - 0.25, h: 0.72, fontSize: 13, bold: true });
    text(s, n, { x: x + 0.15, y: 2.92, w: w - 0.25, h: 0.45, fontSize: 11.5, color: C.text2 });
    if (i < 4) arrow(s, x + w + 0.02, 2.47, 0.24);
  });
  const guards = [
    ["No leakage", `Receipts are split by near-duplicate groups. The ${fmtInt(banTD)} receipts behind AIForge's test images are not in training or dev.`],
    ["No shortcuts", "Real and edited copies of a receipt get the same JPEG, resize and noise, which removes the easiest file clues."],
    ["No lucky run", "Each model is trained 3 times. We report all runs. The rule for a \u201creal gap\u201d was written before the final training."],
  ];
  guards.forEach(([h, d], i) => {
    const x = MX + i * 4.12;
    card(s, x, 3.75, 3.85, 2.2, { fill: C.background2, shadow: false });
    s.addShape(pres.shapes.OVAL, { x: x + 0.2, y: 3.95, w: 0.5, h: 0.5, fill: { color: C.accent1 }, line: { color: C.accent1 } });
    text(s, "\u2713", { x: x + 0.2, y: 3.95, w: 0.5, h: 0.5, fontSize: 18, bold: true, color: C.background1, align: "center", valign: "middle" });
    text(s, h, { x: x + 0.85, y: 3.97, w: 2.8, h: 0.45, fontSize: 17, bold: true, valign: "middle" });
    text(s, d, { x: x + 0.2, y: 4.65, w: 3.45, h: 1.55, fontSize: 14 });
  });
  caption(s, "The threshold is set on dev so that about 5 of 100 real receipts are flagged, then reused unchanged on every test set. The final models were scored on T1 just before the freeze; AIForge-Doc (T2, T3) stayed sealed until the protocol was agreed (commit f88dec3).");
  notes(s, "6. Fair by design", [
    "About one minute. Why you can trust the comparison.",
    "Training data fits the weights. The development set, dev, chooses which checkpoint to keep and the alarm threshold. Dev contains both kinds of edits. T1, the AnyText test, is different: as we said at the midterm, we had already seen its results and used its errors to plan changes, so treat it as a development check. The real exam is T2 and T3. We wrote the test rules in a file, both agreed, and only then opened them, once. Nothing was changed afterwards.",
    `Three guards. No leakage: we split near-duplicate receipts together, and the ${fmtInt(banTD)} receipts that AIForge used to build its test images are not in our training data. No shortcuts: a real receipt and its edited copies share the same compression and noise, so the model cannot win just by spotting those. No lucky run: three trainings per model, all reported.`,
  ]);
}

// ---- 7. How to read the numbers
pres.addSection({ title: "Results" });
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("How to read our numbers", { placeholder: "title" });
  const x = (i) => MX + i * 4.12, w = 3.85, y = 1.5, h = 4.9;
  const heads = [["1", "AUROC: ranking quality"], ["2", "Catch rate and false alarms"], ["3", "Is a gap real or luck?"]];
  heads.forEach(([n, t], i) => {
    card(s, x(i), y, w, h);
    numCircle(s, n, x(i) + 0.2, y + 0.2, 0.42, C.accent1);
    text(s, t, { x: x(i) + 0.75, y: y + 0.2, w: w - 0.9, h: 0.42, fontSize: 17, bold: true, valign: "middle" });
  });
  text(s, "Take one edited and one real receipt at random. How often does the edited one get the higher score?", { x: x(0) + 0.2, y: y + 0.85, w: w - 0.4, h: 1.2, fontSize: 14 });
  // scale 0.5..1.0
  const sx0 = x(0) + 0.35, sx1 = x(0) + w - 0.35, sy = y + 2.75, sv = (v) => sx0 + (v - 0.5) / 0.5 * (sx1 - sx0);
  hline(s, sx0, sy, sx1 - sx0, C.text1, 2);
  [[0.5, "0.5\ncoin flip"], [0.75, "0.75"], [1.0, "1.0\nperfect"]].forEach(([v, l]) => {
    vline(s, sv(v), sy - 0.08, 0.16, C.text1, 1.5);
    text(s, l, { x: sv(v) - 0.6, y: sy + 0.15, w: 1.2, h: 0.55, fontSize: 12, align: "center", color: C.text2 });
  });
  [[D.models.t1.TruFor.auroc, "TruFor", COL.TruFor, "left"], [m("t1", "B", "auroc"), "our B", COL.B, "right"]].forEach(([v, l, col, al]) => {
    const xv = sv(Math.max(0.5, v));
    s.addShape(pres.shapes.OVAL, { x: xv - 0.09, y: sy - 0.09, w: 0.18, h: 0.18, fill: { color: col }, line: { color: C.background1, width: 1 } });
    text(s, `${l} ${f2(v)}`, { x: al === "left" ? x(0) + 0.2 : x(0) + w - 1.8, y: sy - 0.55, w: 1.6, h: 0.3, fontSize: 12, bold: true, color: col, align: al });
  });
  text(s, "Example on T1 (AnyText): TruFor is guessing, our B is almost always right.", { x: x(0) + 0.2, y: y + 3.85, w: w - 0.4, h: 0.8, fontSize: 13, color: C.text2 });
  // 2: catch rate
  text(s, "We fix one alarm threshold on dev, so that about 5 of every 100 real receipts are flagged. On a test set we then count:",
    { x: x(1) + 0.2, y: y + 0.85, w: w - 0.4, h: 1.2, fontSize: 14 });
  [["Catch rate", "edited receipts flagged, out of 100", COL.B], ["False alarms", "real receipts flagged, out of 100", C.accent4]].forEach(([k, v, col], i) => {
    const yy = y + 2.25 + i * 1.05;
    s.addShape(pres.shapes.OVAL, { x: x(1) + 0.25, y: yy + 0.08, w: 0.32, h: 0.32, fill: { color: col }, line: { color: col } });
    text(s, [{ text: k, options: { bold: true, breakLine: true } }, { text: v, options: { color: C.text2 } }], { x: x(1) + 0.7, y: yy, w: w - 0.9, h: 0.9, fontSize: 14 });
  });
  text(s, "These depend on the threshold; AUROC does not.", { x: x(1) + 0.2, y: y + 4.3, w: w - 0.4, h: 0.4, fontSize: 13, color: C.text2 });
  // 3: CI
  text(s, "We resample the test receipts 2,000 times to get a 95% range for the gap between two models.",
    { x: x(2) + 0.2, y: y + 0.85, w: w - 0.4, h: 0.9, fontSize: 14 });
  const fx0 = x(2) + 0.45, fx1 = x(2) + w - 0.45, fz = fx0 + (fx1 - fx0) * 0.3;
  vline(s, fz, y + 1.9, 1.35, C.text1, 1.25, "dash");
  text(s, "0", { x: fz - 0.2, y: y + 3.28, w: 0.4, h: 0.25, fontSize: 12, align: "center", color: C.text2 });
  [[fz - 0.45, fz + 0.75, fz + 0.15, y + 2.2, C.accent2, "range crosses 0: could be luck"], [fz + 0.35, fx1, fz + 1.35, y + 2.85, C.accent1, "range above 0: a real gap"]].forEach(([a, b, d, yy, col, l]) => {
    hline(s, a, yy, b - a, col, 3);
    s.addShape(pres.shapes.OVAL, { x: d - 0.1, y: yy - 0.1, w: 0.2, h: 0.2, fill: { color: col }, line: { color: col } });
    text(s, l, { x: x(2) + 0.2, y: yy - 0.42, w: w - 0.4, h: 0.3, fontSize: 12, color: col, bold: true, align: "right" });
  });
  text(s, "Our rule, written before the final training: the average gap is above 0, and the range is above 0 in at least 2 of the 3 runs.",
    { x: x(2) + 0.2, y: y + 3.65, w: w - 0.4, h: 1.1, fontSize: 13, bold: true });
  caption(s, "AUROC = area under the ROC curve. Ranges are 95% intervals from a paired bootstrap that resamples whole receipts (src/evaluation/compare.py). Definitions and details: backup.");
  notes(s, "7. How to read our numbers", [
    "About one minute and fifteen seconds. At the midterm we showed numbers without explaining them, so here are the only three you need.",
    `One, AUROC, our main measure. Take one edited receipt and one real receipt at random: AUROC is how often the edited one gets the higher score. 0.5 is a coin flip, 1.0 is perfect. For example on T1, TruFor gets ${f2(D.models.t1.TruFor.auroc)}, which is guessing, and our model B gets ${f2(m("t1", "B", "auroc"))}. AUROC does not depend on any threshold.`,
    "Two, catch rate and false alarms. We choose one alarm threshold on dev, where about 5 in 100 real receipts get flagged, and never change it. Then we count, out of 100, how many edited receipts are caught and how many real ones are wrongly flagged.",
    "Three, is a difference between two models real? Resampling the test receipts 2,000 times gives a 95 percent range. If it crosses zero, the difference could be luck. If it is entirely above zero, we call it a real gap. Before training the final models we wrote down the rule: the average gap must be above zero, and the range must be above zero in at least two of our three training runs.",
  ]);
}

// ---- 8. Main result chart
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("B beats A on all three test sets", { placeholder: "title" });
  const x0 = 1.35, x1 = 9.0, yT = 1.95, yB = 5.7, vmin = 0.4, vmax = 1.0;
  const Y = (v) => yB - (v - vmin) / (vmax - vmin) * (yB - yT);
  // legend
  [["TruFor (baseline)", COL.TruFor], ["A: traditional (control)", COL.A], ["B: AI edits (ours)", COL.B]].forEach(([l, col], i) => {
    const lx = [1.35, 3.2, 5.4][i];
    s.addShape(pres.shapes.RECTANGLE, { x: lx, y: 1.42, w: 0.22, h: 0.22, fill: { color: col }, line: { color: col } });
    text(s, l, { x: lx + 0.3, y: 1.36, w: 2.0, h: 0.34, fontSize: 13, valign: "middle" });
  });
  hline(s, 7.3, 1.53, 0.4, C.text1, 1.25, "dash");
  text(s, "0.5 = coin flip", { x: 7.8, y: 1.36, w: 1.3, h: 0.34, fontSize: 13, valign: "middle" });
  // grid + axis
  for (let v = 0.4; v <= 1.0001; v += 0.1) {
    hline(s, x0, Y(v), x1 - x0, GRID, 0.75);
    text(s, v.toFixed(1), { x: x0 - 0.5, y: Y(v) - 0.13, w: 0.4, h: 0.26, fontSize: 12, align: "right", color: C.text2 });
  }
  hline(s, x0, Y(0.5), x1 - x0, C.text1, 1.25, "dash");
  text(s, "Page AUROC", { x: 0.15, y: yT + 1.3, w: 1.6, h: 0.3, fontSize: 12, color: C.text2, rotate: 270, align: "center" });
  const gw = (x1 - x0) / 3, bw = 0.55, gapb = 0.1;
  SETS.forEach((t, gi) => {
    const gx = x0 + gi * gw, start = gx + (gw - (3 * bw + 2 * gapb)) / 2;
    [["TruFor", [D.models[t.k].TruFor.auroc]], ["A", D.models[t.k].A.map((r) => r.auroc)], ["B", D.models[t.k].B.map((r) => r.auroc)]].forEach(([c, vals], bi) => {
      const bx = start + bi * (bw + gapb), mv = mean(vals);
      s.addShape(pres.shapes.RECTANGLE, { x: bx, y: Y(mv), w: bw, h: yB - Y(mv), fill: { color: COL[c] }, line: { color: COL[c] }, objectName: `bar ${t.k} ${c}` });
      text(s, f2(mv), { x: bx - 0.15, y: Y(Math.max(mv, ...vals)) - 0.36, w: bw + 0.3, h: 0.28, fontSize: 13, bold: true, align: "center" });
      if (vals.length > 1) vals.forEach((v, j) => {
        const dx = bx + bw / 2 + (j - 1) * 0.14 - 0.05;
        s.addShape(pres.shapes.OVAL, { x: dx, y: Y(v) - 0.05, w: 0.1, h: 0.1, fill: { color: C.text1 }, line: { color: C.background1, width: 0.75 } });
      });
    });
    text(s, [{ text: t.name, options: { bold: true, breakLine: true } }, { text: t.sub, options: { fontSize: 11, color: C.text2 } }],
      { x: gx, y: yB + 0.1, w: gw, h: 0.6, fontSize: 13, align: "center" });
  });
  // right panel
  card(s, 9.45, 1.4, 3.28, 4.95, { fill: C.background2, shadow: false });
  text(s, "Gap B \u2212 A\n(average of 3 runs)", { x: 9.65, y: 1.55, w: 2.9, h: 0.65, fontSize: 14, bold: true });
  SETS.forEach((t, i) => {
    const y = 2.35 + i * 1.05;
    text(s, sgn(gap[t.k]), { x: 9.65, y, w: 1.45, h: 0.8, fontSize: 30, bold: true, color: C.accent1, valign: "middle", fontFace: THEME.headFontFace });
    text(s, t.name.split(" \u00b7 ")[0] + "\n" + t.name.split(" \u00b7 ")[1], { x: 11.15, y, w: 1.5, h: 0.8, fontSize: 12, valign: "middle", color: C.text2 });
  });
  text(s, "Largest on the newest generator. T1 was a development check; T2 and T3 were sealed.", { x: 9.65, y: 5.45, w: 2.9, h: 0.8, fontSize: 13, bold: true });
  caption(s, "Bars = average of 3 training runs; black dots = each run. TruFor has no training, so one run. Axis starts at 0.4. Files: results/metrics/fin{A,B}_s{0,1,2}_{t1_anytext,t2,t3}.json, trufor_*.json.");
  notes(s, "8. Main result", [
    "About one minute and fifteen seconds. This is the main result. Three test sets, with generators neither model was trained on. Violet is TruFor, the ready-made detector. Grey is A, trained on traditional edits. Teal is B, trained on AI edits. Each bar is the average of three training runs; the black dots are the single runs.",
    `On T1, AnyText on our own receipts, both trained models are very good, B ${f2(m("t1", "B", "auroc"))} and A ${f2(m("t1", "A", "auroc"))}, while TruFor is at chance.`,
    `On AIForge-Doc, everything drops. That benchmark was made by other people, with other generators and their own pipeline. But B stays ahead: ${f2(m("t2", "B", "auroc"))} against ${f2(m("t2", "A", "auroc"))} on version 1, and ${f2(m("t3", "B", "auroc"))} against ${f2(m("t3", "A", "auroc"))} on version 2.`,
    `On the right, the gap between B and A: ${sgn(gap.t1)}, ${sgn(gap.t2)} and ${sgn(gap.t3)}. It is largest on GPT-image-2, the newest generator. One detail: on the small Qwen part of version 1, 47 edits, A and B are about equal. Next slide: are these gaps real or luck?`,
  ]);
}

// ---- 9. Statistics (forest plots)
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("The gaps are real, except B vs TruFor on T2", { placeholder: "title" });
  const panels = [
    { key: "compare", ver: "H2", title: "H2  \u00b7  B \u2212 A", sub: "does training on AI edits help?", x: MX, w: 5.95, lo: -0.05, hi: 0.2, ticks: [0, 0.1, 0.2] },
    { key: "h1", ver: "H1", title: "H1  \u00b7  B \u2212 TruFor", sub: "does our trained model beat a ready-made one?", x: 6.78, w: 5.95, lo: -0.1, hi: 0.6, ticks: [0, 0.2, 0.4, 0.6] },
  ];
  panels.forEach((p) => {
    card(s, p.x, 1.4, p.w, 5.0, { shadow: false, fill: C.background2 });
    text(s, [{ text: p.title, options: { bold: true, breakLine: true } }, { text: p.sub, options: { fontSize: 13, color: C.text2 } }], { x: p.x + 0.2, y: 1.5, w: p.w - 0.4, h: 0.7, fontSize: 17 });
    const px0 = p.x + 1.25, px1 = p.x + p.w - 1.45, X = (v) => px0 + (v - p.lo) / (p.hi - p.lo) * (px1 - px0);
    const top = 2.45, rowH = 0.3, blockH = 1.15;
    p.ticks.forEach((t) => {
      vline(s, X(t), top - 0.1, 3 * blockH, t === 0 ? C.text1 : GRID, t === 0 ? 1.25 : 0.75, t === 0 ? "dash" : undefined);
      text(s, (t === 0 ? "0" : "+" + t.toFixed(1)), { x: X(t) - 0.3, y: top + 3 * blockH - 0.05, w: 0.6, h: 0.25, fontSize: 11, align: "center", color: C.text2 });
    });
    text(s, "difference in AUROC (right of 0 = B better)", { x: px0 - 0.3, y: top + 3 * blockH + 0.2, w: px1 - px0 + 0.6, h: 0.28, fontSize: 11, align: "center", color: C.text2 });
    SETS.forEach((t, si) => {
      const by = top + si * blockH;
      text(s, t.name.split(" \u00b7 ")[0], { x: p.x + 0.2, y: by + 0.25, w: 0.95, h: 0.4, fontSize: 15, bold: true, valign: "middle" });
      D[p.key][t.k].forEach((r, j) => {
        const yy = by + 0.15 + j * rowH, sig = r.lo > 0, col = sig ? C.accent1 : C.accent2;
        hline(s, X(Math.max(p.lo, r.lo)), yy, X(Math.min(p.hi, r.hi)) - X(Math.max(p.lo, r.lo)), col, 2.5);
        s.addShape(pres.shapes.OVAL, { x: X(r.d) - 0.08, y: yy - 0.08, w: 0.16, h: 0.16, fill: { color: col }, line: { color: col } });
      });
      const v = D.verdict[p.ver][t.k];
      chip(s, `${v.met ? "\u2713 met" : "\u2717 not met"}  ${v.seeds_sig}/3`, p.x + p.w - 1.35, by + 0.27, 1.2, 0.42, v.met ? C.accent1 : C.accent4, { fontSize: 12 });
    });
  });
  caption(s, `Each line = one training run: dot = difference, line = 95% range (2,000 receipt resamples). Teal = range above 0. `
    + `T2 and T3 verdicts are the same without the receipts shared with T1. On only the ${nRD} OCR-readable T1 edits (our main T1 set at the midterm), H2 is ${sgn(RD.mean)} on average but ${RD.met ? "met" : "not met"} (${RD.seeds_sig}/3).`);
  notes(s, "9. Are the gaps real?", [
    "About one minute and fifteen seconds. Each horizontal line is one training run. The dot is the difference in AUROC, the line its 95 percent range. Teal lines are entirely above zero, grey lines cross it.",
    `Left, H2, B minus A. On T1 and T2, two of the three runs are clearly above zero, and on T3 all three are. So by our rule H2 holds on every test set. The strongest evidence is T2 and T3, which were sealed. On T1 there is a caveat: at the midterm our main T1 set was the ${nRD} edits whose text is readable. There the gap has the same direction, ${sgn(RD.mean)}, but with so few edits no range is above zero.`,
    `Right, H1, B minus TruFor. On T1 the gap is huge, about ${f2(D.verdict.H1.t1.mean)}, and on T3 about ${f2(D.verdict.H1.t3.mean)}. But on T2 all three ranges cross zero: on AIForge version 1, our model is not significantly better than TruFor.`,
    "We also declared, before opening T2 and T3, a check without the receipts they share with T1. The verdicts do not change.",
  ]);
}

// ---- 10. Practical view (waffles)
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("In practice: B catches most of our edits, few of AIForge's", { placeholder: "title" });
  SETS.forEach((t, i) => {
    const x = MX + i * 4.12, cell = 0.205, gx = x + (3.85 - 10 * cell) / 2, gy = 2.1, n = pct(catchB[t.k]);
    text(s, [{ text: t.name, options: { bold: true, breakLine: true } }, { text: t.sub, options: { fontSize: 11, color: C.text2 } }],
      { x, y: 1.4, w: 3.85, h: 0.62, fontSize: 15, align: "center" });
    for (let k = 0; k < 100; k++) {
      const r = Math.floor(k / 10), c = k % 10, on = k < n;
      s.addShape(pres.shapes.OVAL, { x: gx + c * cell + 0.025, y: gy + r * cell + 0.025, w: cell - 0.05, h: cell - 0.05, fill: { color: on ? C.accent1 : "DDE3EA" }, line: { color: on ? C.accent1 : "DDE3EA", width: 0.5 } });
    }
    text(s, [{ text: `${n} of 100`, options: { bold: true, color: C.accent1, fontSize: 24, breakLine: true } }, { text: "edited receipts caught by B", options: { fontSize: 13 } }],
      { x, y: 4.25, w: 3.85, h: 0.85, align: "center" });
    text(s, `A: ${pct(catchA[t.k])} of 100`, { x, y: 5.1, w: 3.85, h: 0.35, fontSize: 14, align: "center", color: C.text2, bold: true });
  });
  card(s, MX, 5.6, CW, 0.82, { fill: C.background2, shadow: false });
  text(s, [{ text: "False alarms stayed low: ", options: { bold: true } },
    { text: `B flags ${pct(faB.t1)} of 100 real receipts on T1 and ${pct(faB.af)} of 100 on AIForge (A: ${pct(faA.t1)} and ${pct(faA.af)}). The threshold from dev still works; what drops is the catch rate.` }],
  { x: MX + 0.25, y: 5.6, w: CW - 0.5, h: 0.82, fontSize: 14, valign: "middle" });
  caption(s, "At the threshold fixed on dev (about 5 false alarms per 100 real dev receipts). Average of 3 training runs, rounded. AIForge false alarms: its 550 real receipts, shared by T2 and T3.");
  notes(s, "10. What it means in practice", [
    "About one minute. AUROC is abstract, so here is the same result in plain counts, at the alarm threshold we fixed on dev.",
    `Out of 100 AnyText-edited receipts, B catches ${pct(catchB.t1)}, A catches ${pct(catchA.t1)}. Out of 100 AIForge edits, B catches only ${pct(catchB.t2)} on version 1 and ${pct(catchB.t3)} on version 2, and A catches even fewer, ${pct(catchA.t2)} and ${pct(catchA.t3)}.`,
    `False alarms stayed low: about ${pct(faB.t1)} in 100 real receipts on T1 and ${pct(faB.af)} in 100 on AIForge's real receipts. So the threshold transferred. What fails is detection, probably because AIForge's edits look different from what the model learned.`,
    "So B is better than A on every test set, but on edits made by other people's pipelines it still misses most of them. It is not ready for real use as is.",
  ]);
}

// ---- 11. Error analysis
pres.addSection({ title: "Analysis" });
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Analysis" });
  s.addText("Where B fails: tiny edits, small photos, and blur", { placeholder: "title" });
  const E = AI.errors;
  const cards = [
    ["MISSED EDIT", C.accent4, "err_miss_digit.png", `Quantity ${arr(E.miss_digit.edit)}: a ${E.miss_digit.box_px} px\u00b2 box. Likely cause: too few pixels changed.`, E.miss_digit.score],
    ["MISSED EDIT", C.accent4, "err_miss_small_photo.png", "Likely cause: the receipt is small in the photo, so the edited text is tiny.", E.miss_small_photo.score],
    ["FALSE ALARM", C.accent3, "err_fa_print.png", "Ordinary printed \u201c[REG]\u201d. We have no clear cause for this one.", E.fa_print.score],
    ["FALSE ALARM", C.accent3, "err_fa_stamp.png", "Likely cause: the dataset's own privacy blur looks like an edit.", E.fa_stamp.score],
  ];
  cards.forEach(([tag, col, f, cause, score], i) => {
    const x = MX + i * 3.1, w = 2.8;
    card(s, x, 1.4, w, 4.25);
    chip(s, tag, x + 0.2, 1.55, 1.55, 0.36, col, { fontSize: 11, color: tag === "FALSE ALARM" ? C.text1 : C.background1 });
    img(s, f, x + 0.15, 2.05, w - 0.3, 1.95, { alt: cause });
    text(s, cause, { x: x + 0.2, y: 4.15, w: w - 0.4, h: 0.95, fontSize: 13, bold: true });
    text(s, `score ${f2(score)} (flag at \u2265 ${f2(thrB)})`, { x: x + 0.2, y: 5.15, w: w - 0.4, h: 0.35, fontSize: 12, color: C.text2 });
  });
  const sz = D.ablation.final;
  card(s, MX, 5.85, CW, 0.62, { fill: C.background2, shadow: false });
  text(s, [{ text: "The pattern: ", options: { bold: true } },
    { text: `small boxes are the weak spot. Dev AUROC on small boxes: A ${f2(sz.A.by_size.small)}, B ${f2(sz.B.by_size.small)}; on large boxes: A ${f2(sz.A.by_size.large)}, B ${f2(sz.B.by_size.large)}.` }],
  { x: MX + 0.25, y: 5.85, w: CW - 0.5, h: 0.62, fontSize: 14, valign: "middle" });
  caption(s, "Real outputs of model B (seed 0) on T1 test receipts cord_test_0014, 0017, 0008, 0095. Amber box = true edit, red = model heat. The causes are our reading of the images; we did not test them separately.");
  notes(s, "11. Where it fails", [
    "About one minute and fifteen seconds. Four real errors of model B on T1. The causes are our reading of the images, not a separate experiment.",
    `First, a missed edit: a quantity changed from 1 to 7. The box is ${E.miss_digit.box_px} square pixels, one digit, so very few pixels change and the score is ${f2(E.miss_digit.score)}.`,
    "Second, also missed: the receipt fills only a small part of the photo, so after resizing the edited text is tiny. Again, few edited pixels.",
    "Third and fourth are false alarms on real receipts. The third is ordinary print, and we do not have a good explanation for it. The last one is interesting: the dataset itself blurs private information, and the model seems to read that blur as an edit.",
    `The common pattern is size. On dev, small boxes get AUROC ${f2(sz.B.by_size.small)} for B, against ${f2(sz.B.by_size.large)} for large boxes. On AIForge size is not the explanation, because its boxes are all medium or large. The likely reason is a domain gap: its generators and pipeline differ from ours.`,
  ]);
}

// ---- 12. Iterations / effort
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Analysis" });
  s.addText("What failed along the way, and what we changed", { placeholder: "title" });
  const abl = D.ablation_vs_final;
  const rows = [
    ["Plain SDXL erased the field", `only ${PILOT.plain_sdxl_readable} pilot edits readable`, "Glyph-guided SDXL: type the text, then let AI repaint it (B)"],
    ["AnyText wrote unreadable text", `${PILOT.anytext_readable} readable in the pilot`, "Kept it as an unseen test generator (T1) instead"],
    ["Test leakage risk", `${fmtInt(banTD)} receipts were sources of AIForge test images`, "Removed them from training and dev"],
    ["Too little training data", `${PILOT.interim_train_receipts} receipts left after the ban`, `Added WildReceipt + SROIE: ${fmtInt(tp.edits)} edited training receipts`],
    ["Manual quality audit was not usable", "the rating labels were read differently", "Switched to an automatic OCR filter, fixed before training"],
    ["Small boxes were weak", "found in error analysis", `Dev ablation: longer training lifts B on small boxes by ${sgn(abl.fixedlen_B.by_size.small.point)} (one run, not adopted)`],
  ];
  rows.forEach(([p, ev, fix], i) => {
    const y = 1.4 + i * 0.85, h = 0.72;
    numCircle(s, i + 1, MX, y + 0.15, 0.42, C.text1);
    card(s, 1.2, y, 5.35, h, { fill: C.background2, shadow: false });
    text(s, [{ text: p, options: { bold: true, breakLine: true } }, { text: ev, options: { fontSize: 12, color: C.text2 } }], { x: 1.38, y, w: 5.0, h, fontSize: 14, valign: "middle" });
    arrow(s, 6.62, y + h / 2, 0.42, C.accent1);
    card(s, 7.15, y, 5.58, h);
    text(s, fix, { x: 7.33, y, w: 5.25, h, fontSize: 14, valign: "middle" });
  });
  caption(s, `Re-check after the rebuild (steps 3\u20135): B scores ${f2(m("t1", "B", "auroc"))} AUROC on T1, against ${f2(interimB)} for the midterm models, so the extra data did not raise T1. T1 errors helped plan these changes. Details: docs/interim_handoff.md sections 2, 9, 10; docs/filter_rule.md.`);
  notes(s, "12. What failed and what we changed", [
    "About one minute and fifteen seconds. Six build, test and fix cycles.",
    `One: plain SDXL mostly erased the field; only ${PILOT.plain_sdxl_readable} pilot edits were readable. So B types the new text first and lets SDXL repaint it. Two: AnyText wrote readable text in only ${PILOT.anytext_readable} of pilot edits, so we could not train on it, and it became our first unseen test generator.`,
    `Three: we found by image hashing that ${fmtInt(banTD)} of our receipts were the source images of AIForge's test set, and removed them. Four: that left only ${PILOT.interim_train_receipts} training receipts at the midterm, so we added two more receipt datasets and reached ${fmtInt(tp.edits)} edited training receipts per condition.`,
    "Five: in our manual quality audit the rating labels were misread, so we used an automatic OCR filter instead, fixed before training. Six: error analysis showed small boxes are weak; a dev-only experiment with one run suggests longer training helps B there; we did not adopt it.",
    `After the rebuild we measured again: on T1, B scores ${f2(m("t1", "B", "auroc"))}, against ${f2(interimB)} at the midterm. So the extra data did not improve T1.`,
    "",
  ]);
}

// ---- 13. Conclusion
pres.addSection({ title: "Conclusion" });
{
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: "Conclusion" });
  s.addText("Conclusion", { placeholder: "title" });
  text(s, "Yes: training on AI-made edits transfers better to unseen generators.", { x: MX, y: 1.25, w: CW, h: 0.55, fontSize: 24, bold: true, color: C.background1, fontFace: THEME.headFontFace });
  text(s, `B \u2212 A in AUROC: ${sgn(gap.t1)} on AnyText, ${sgn(gap.t2)} on AIForge v1, ${sgn(gap.t3)} on AIForge v2. But on AIForge, B still catches only about ${pct(mean([catchB.t2, catchB.t3]))} of 100 edits.`,
    { x: MX, y: 1.85, w: CW, h: 0.7, fontSize: 16, color: C.background2 });
  const cols = [
    ["What we delivered", [
      `A matched dataset: ${fmtInt(D.data.receipts_total)} real receipts, ${fmtInt(D.data.receipts_with_both_edits)} of them also with matched A and B edits`,
      "A trained detector with heatmaps and a review flag",
      "A fair protocol: thresholds from dev only; T2 and T3 opened once, after a written freeze",
      "A repository that regenerates our result numbers from saved files",
    ]],
    ["Limits", [
      "One generative editor (SDXL) for training",
      "Small boxes and small photos are missed",
      "TruFor is not beaten on AIForge v1",
      `On T1's ${nRD} readable edits, B \u2212 A is not significant`,
    ]],
    ["Next steps", [
      "Train on several generators; test leave-one-generator-out",
      "Fine-tune on AIForge-Doc's training split, re-test on v2",
      "Higher-resolution tiles and longer training for small fields",
      "Calibrate the score so it reads as a probability",
    ]],
  ];
  cols.forEach(([h, items], i) => {
    const x = MX + i * 4.12, w = 3.85;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 2.8, w, h: 3.6, rectRadius: 0.08, fill: { color: "2A3B4D" }, line: { color: "3A4D61" } });
    text(s, h, { x: x + 0.25, y: 2.95, w: w - 0.5, h: 0.45, fontSize: 17, bold: true, color: i === 0 ? "5CD0C2" : i === 1 ? C.accent3 : C.background1 });
    text(s, items.map((t, j) => ({ text: t, options: { bullet: true, breakLine: j < items.length - 1 } })),
      { x: x + 0.25, y: 3.5, w: w - 0.45, h: 2.8, fontSize: 14, color: C.background1, paraSpaceAfter: 6 });
  });
  text(s, "github.com/Noymlynekhit/CandleDreamsGenAI   \u00b7   Thank you. Questions?", { x: MX, y: 6.75, w: CW, h: 0.4, fontSize: 14, color: C.background2 });
  notes(s, "13. Conclusion", [
    "About one minute. Back to our question.",
    `Yes. On three test sets with generators neither model saw, the detector trained on AI-made edits beats the same detector trained on traditional edits: ${sgn(gap.t1)}, ${sgn(gap.t2)} and ${sgn(gap.t3)} AUROC. The two sealed tests, T2 and T3, both support this. But the absolute level on AIForge is low: B catches only about ${pct(mean([catchB.t2, catchB.t3]))} of every 100 edits there.`,
    "What we delivered: a matched dataset, a trained detector with heatmaps, a fair test protocol, and a repository that regenerates our results from saved files.",
    "Limits: we trained with one generative editor, small fields are missed, and on AIForge version 1 we did not beat TruFor. We expected that a trained model would beat TruFor everywhere; that was wrong. If we started again, we would train on several generators from the beginning.",
    "Next steps: always test on one generator left out of training; fine-tune on AIForge's own training split and test again on version 2; and use higher-resolution tiles for small fields. Thank you, we are happy to take questions.",
  ]);
}

// ---- References
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Conclusion" });
  s.addText("References", { placeholder: "title" });
  const refs = [
    "[1] C. Qu et al. Towards Robust Tampered Text Detection in Document Image: New Dataset and New Solution (DocTamper). CVPR 2023, pp. 5937-5946.",
    "[2] F. Guillaro, D. Cozzolino, A. Sud, N. Dufour, L. Verdoliva. TruFor: Leveraging All-Round Clues for Trustworthy Image Forgery Detection and Localization. CVPR 2023.",
    "[3] J. Wu, Y. Zhou, M. Xu, Z. Liang, S. Ren et al. AIForge-Doc: A Benchmark for Detecting AI-Forged Tampering in Financial and Form Documents. arXiv:2602.20569, 2026.",
    "[4] J. Wu, Y. Zhou, D. T. Ng et al. When the Forger Is the Judge: GPT-Image-2 Cannot Recognize Its Own Faked Documents (AIForge-Doc v2). arXiv:2604.25213, 2026.",
    "[5] Z. Yu et al. Toward Real-world Text Image Forgery Localization: Structured and Interpretable Data Synthesis (FSTS). NeurIPS 2025 Datasets and Benchmarks.",
    "[6] H. Mareen et al. TGIF2: Extended Text-Guided Inpainting Forgery Dataset & Benchmark. EURASIP J. on Information Security, 2026.",
    "[7] E. Xie et al. SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers. NeurIPS 2021.",
    "[8] D. Podell et al. SDXL: Improving Latent Diffusion Models for High-Resolution Image Synthesis. ICLR 2024.",
    "[9] Y. Tuo et al. AnyText: Multilingual Visual Text Generation and Editing. ICLR 2024.",
    "[10] S. Park et al. CORD: A Consolidated Receipt Dataset for Post-OCR Parsing. Document Intelligence Workshop, NeurIPS 2019.",
    "[11] H. Sun, Z. Kuang, X. Yue, C. Lin, W. Zhang. Spatial Dual-Modality Graph Reasoning for Key Information Extraction (WildReceipt). arXiv:2103.14470, 2021.",
    "[12] Z. Huang et al. ICDAR2019 Competition on Scanned Receipt OCR and Information Extraction (SROIE). ICDAR 2019, pp. 1516-1520.",
    "[13] N. Krawetz. A Picture's Worth: Digital Image Analysis and Forensics (error level analysis). Black Hat 2007.",
    "[14] Course guide: Final Presentation. apartsin.com/teaching/guides/final-presentation.html.",
  ];
  text(s, refs.map((r, i) => ({ text: r, options: { breakLine: i < refs.length - 1 } })), { x: MX, y: 1.35, w: CW, h: 5.2, fontSize: 12, paraSpaceAfter: 5 });
  caption(s, "AIForge-Doc is CC BY-NC-SA and gated: no AIForge image is shown in this deck. Our own result numbers come from files in results/.");
  notes(s, "References", "Reference list. Not presented; shown if asked.");
}

// ================================================================= BACKUP
pres.addSection({ title: "Backup" });
const TBL = { fontSize: 12, color: HEX.dk1, border: { type: "solid", color: LINE, pt: 0.75 }, valign: "middle", margin: [3, 6, 3, 6] };
const hdr = (cells) => cells.map((t) => ({ text: t, options: { bold: true, fill: { color: HEX.lt2 } } }));

// B1 prior work
{
  const s = pres.addSlide({ masterName: "BACKUP", sectionTitle: "Backup" });
  s.addText("Prior work: what we built on", { placeholder: "title" });
  const rows = [hdr(["Work", "What it shows", "What we took"]),
    ["DocTamper (CVPR 2023) [1]", `Document tamper detector; AUC ${f2(LIT.dtd_aiforge)} on AI-edited fields (AIForge-Doc v1)`, "Traditional-edit training may not carry over: our control A"],
    ["TruFor (CVPR 2023) [2]", `Strong general forensic detector; AUC ${f2(LIT.trufor_aiforge)} on AIForge-Doc v1`, "Our zero-shot baseline (H1)"],
    ["AIForge-Doc v1/v2 (2026) [3, 4]", "AI-edited receipt and form fields; detectors tested without training", "Unseen-generator tests T2/T3; whole-field labels"],
    ["FSTS (NeurIPS 2025) [5]", "How synthetic training edits are made changes real-world transfer", "Training data design is the variable we test"],
    ["TGIF2 (EURASIP JIS 2026) [6]", "Fine-tuning on inpainting helps in-domain, transfers poorly to new generators", "Why we test only on unseen generators"],
    ["SegFormer (NeurIPS 2021) [7]", "Efficient transformer for segmentation", "Our model (MiT-B2 encoder)"]];
  s.addTable(rows, { x: MX, y: 1.4, w: CW, colW: [2.7, 5.2, 4.23], ...TBL, fontSize: 13 });
  caption(s, "Numbers come from different benchmarks; compare trends, not values. Full table with methods, data and limitations: midterm deck slide 5.");
  notes(s, "B1. Prior work", "Prior work table. Use if asked how the project relates to published work. The gap: among the works we reviewed, no matched comparison of traditional versus generative receipt edits as training data, evaluated on an unseen generator.");
}

// B2 all AUROCs per run
{
  const s = pres.addSlide({ masterName: "BACKUP", sectionTitle: "Backup" });
  s.addText("All page AUROCs, every run, with 95% intervals", { placeholder: "title" });
  const ci = (r) => `${r.auroc.toFixed(3)}  [${r.lo.toFixed(3)}, ${r.hi.toFixed(3)}]`;
  const rows = [hdr(["Test set", "Run", "A (traditional)", "B (generative)", "TruFor (zero-shot)"])];
  [["dev", "Dev (our edits)"], ["t1", "T1 AnyText"], ["t2", "T2 AIForge v1"], ["t3", "T3 AIForge v2"]].forEach(([k, name]) => {
    [0, 1, 2].forEach((j) => rows.push([j === 0 ? name : "", `seed ${j}`, ci(D.models[k].A[j]), ci(D.models[k].B[j]), j === 0 && D.models[k].TruFor ? ci(D.models[k].TruFor) : ""]));
  });
  s.addTable(rows, { x: MX, y: 1.35, w: CW, colW: [2.3, 1.0, 2.95, 2.95, 2.93], ...TBL, fontSize: 11.5 });
  caption(s, `T1, only the ${nRD} OCR-readable edits: A ${RD.runs.map((x) => x.A.toFixed(3)).join(" / ")}, B ${RD.runs.map((x) => x.B.toFixed(3)).join(" / ")}. Interim dev set (153 pages, CORD only): ELA ${D.interim_dev.ELA.auroc.toFixed(3)}, TruFor ${D.interim_dev.TruFor.auroc.toFixed(3)}. Files: results/metrics/*.json; summary results/tables/final/overall.md.`);
  notes(s, "B2. All AUROCs", "Every run with its 95 percent interval. ELA, the training-free baseline, was only run on the interim dev set, where it was at chance, so it is not repeated on the tests.");
}

// B3 operating point and localisation
{
  const s = pres.addSlide({ masterName: "BACKUP", sectionTitle: "Backup" });
  s.addText("Catch rate, false alarms and localisation per run", { placeholder: "title" });
  const r3 = (set, c, k) => D.models[set][c].map((r) => r[k].toFixed(2)).join(" / ");
  const rows = [hdr(["Test set", "Catch rate A", "Catch rate B", "False alarms A", "False alarms B", "Pixel F1 A", "Pixel F1 B", "TruFor catch / FA / pixel F1"])];
  SETS.forEach((t) => {
    const T = D.models[t.k].TruFor;
    rows.push([t.name, r3(t.k, "A", "tpr"), r3(t.k, "B", "tpr"), r3(t.k, "A", "fpr"), r3(t.k, "B", "fpr"), r3(t.k, "A", "pixel_f1"), r3(t.k, "B", "pixel_f1"), `${T.tpr.toFixed(2)} / ${T.fpr.toFixed(2)} / ${T.pixel_f1.toFixed(2)}`]);
  });
  s.addTable(rows, { x: MX, y: 1.4, w: CW, colW: [1.95, 1.45, 1.45, 1.45, 1.45, 1.35, 1.35, 1.68], ...TBL, fontSize: 11.5 });
  text(s, [
    { text: "How to read: ", options: { bold: true } },
    { text: "values are seed 0 / seed 1 / seed 2. Catch rate = share of edited pages above the threshold; false alarms = share of real pages above it; pixel F1 = overlap of the predicted edit area with the true box, on edited pages. TruFor's dev threshold does not transfer (it flags most real pages), so only its AUROC is a fair comparison." },
  ], { x: MX, y: 3.6, w: CW, h: 1.3, fontSize: 13 });
  caption(s, "Thresholds: dev false-alarm rate 5% (docs/threshold_rule.md), frozen with --threshold-from. Files: results/metrics/fin*_{t1_anytext,t2,t3}.json.");
  notes(s, "B3. Operating point", "Detailed operating-point numbers per run. Note that TruFor's threshold from the interim dev set flags most real AIForge pages, so its catch rate is not comparable; its AUROC is.");
}

// B4 data accounting
{
  const s = pres.addSlide({ masterName: "BACKUP", sectionTitle: "Backup" });
  s.addText("Data accounting: sources, splits, filter and leakage", { placeholder: "title" });
  const bs = D.data.receipts_by_source_split;
  const rows = [hdr(["Source", "Train receipts", "Dev receipts", "Test receipts (T1)", "Licence"]),
    ["CORD v2", fmtInt(bs["interim_v1/train"]), fmtInt(bs["interim_v1/dev"]), fmtInt(bs["interim_v1/test_id"]), "CC BY 4.0"],
    ["WildReceipt", fmtInt(bs["extra_wildreceipt_v1/train"]), fmtInt(bs["extra_wildreceipt_v1/dev"]), "\u2013", "dataset terms"],
    ["SROIE", fmtInt(bs["extra_sroie_v1/train"]), fmtInt(bs["extra_sroie_v1/dev"]), "\u2013", "dataset terms"]];
  s.addTable(rows, { x: MX, y: 1.4, w: 8.2, colW: [1.8, 1.6, 1.5, 1.8, 1.5], ...TBL, fontSize: 13 });
  const facts = [
    ["Leakage ban", `${D.data.banned_in_data.train} train + ${D.data.banned_in_data.dev} dev receipts removed (sources of AIForge test images, perceptual hash). ${D.data.banned_in_data.test_id} stay in T1; a T2/T3 subset without them was reported.`],
    ["Quality filter", `Train only: edits whose new text OCR reads with character error rate > 0.2 are dropped, A and B together (${fmtInt(D.data.train_receipts_filtered)} receipts). Dev and test unfiltered.`],
    ["Per condition", `Train ${fmtInt(tp.authentic)} real + ${fmtInt(tp.edits)} edited pages; dev ${D.data.dev_pages.authentic} real + ${D.data.dev_pages.A} A + ${D.data.dev_pages.B} B edits.`],
    ["Tests", `T1 ${D.data.t1.edits} AnyText edits + ${D.data.t1.pages - D.data.t1.edits} real. T2 ${D.data.t2["tampered/gemini-nano"]} Gemini-Nano + ${D.data.t2["tampered/qwen-inpaint"]} Qwen + ${D.data.t2["authentic/none"]} real. T3 ${D.data.t3["tampered/openai-gpt-image-2"]} GPT-image-2 + the same ${D.data.t3["authentic/none"]} real.`],
  ];
  facts.forEach(([h, d], i) => text(s, [{ text: h + ":  ", options: { bold: true } }, { text: d }], { x: MX, y: 3.25 + i * 0.8, w: CW, h: 0.75, fontSize: 13 }));
  caption(s, "Sources: data/processed/final_v1/build_info.json, data/processed/t{2,3}_*/convert_info.json, data/processed/aiforge_banlist_all.json.");
  notes(s, "B4. Data accounting", "Exact counts per source and split, the leakage ban and the quality filter.");
}

// B5 ablations
{
  const s = pres.addSlide({ masterName: "BACKUP", sectionTitle: "Backup" });
  s.addText("Dev ablations (seed 0): what changes if we train differently?", { placeholder: "title" });
  const A = D.ablation, V = D.ablation_vs_final;
  const rows = [hdr(["Variant (same change for A and B)", "A dev AUROC", "B dev AUROC", "B small boxes", "B vs final, small boxes [95%]"]),
    ["Final (early stopping on dev)", f2(A.final.A.auroc), f2(A.final.B.auroc), f2(A.final.B.by_size.small), "\u2013"],
    ["Fixed length: 8 epochs, keep the last", f2(A.fixedlen.A.auroc), f2(A.fixedlen.B.auroc), f2(A.fixedlen.B.by_size.small), `${sgn(V.fixedlen_B.by_size.small.point, 3)} [${sgn(V.fixedlen_B.by_size.small.ci_low, 3)}, ${sgn(V.fixedlen_B.by_size.small.ci_high, 3)}]`],
    ["Small boxes shown 3\u00d7 per epoch", f2(A.smallx3.A.auroc), f2(A.smallx3.B.auroc), f2(A.smallx3.B.by_size.small), `${sgn(V.smallx3_B.by_size.small.point, 3)} [${sgn(V.smallx3_B.by_size.small.ci_low, 3)}, ${sgn(V.smallx3_B.by_size.small.ci_high, 3)}]`]];
  s.addTable(rows, { x: MX, y: 1.4, w: CW, colW: [3.9, 1.7, 1.7, 1.7, 3.13], ...TBL, fontSize: 13 });
  text(s, "Neither change moves overall dev AUROC (within \u00b10.01), and B stays ahead of A. Both lift B on small boxes by about +0.05; fixed-length training does it without oversampling, so the gain looks like \u201ctrain B longer\u201d. One seed, dev only: a design hint, not a result. The frozen models were not changed.",
    { x: MX, y: 3.35, w: CW, h: 1.2, fontSize: 14 });
  caption(s, "Files: results/metrics/abl_*_s0_dev.json, compare_abl_*_dev_s0.json; docs/interim_handoff.md section 10.");
  notes(s, "B5. Ablations", "Two dev-only training changes, applied to A and B alike. They explain where the remaining errors come from but did not change the frozen models.");
}

// B6 T2 caveats
{
  const s = pres.addSlide({ masterName: "BACKUP", sectionTitle: "Backup" });
  s.addText("T2 caveat: AIForge's real receipts mix sources", { placeholder: "title" });
  const src = D.t2_source_check;
  const rr = (run) => [f2(src[run].cord_vs_all_negatives), f2(src[run].cord_within)];
  const rows = [hdr(["Model", "CORD edits vs all real receipts", "CORD edits vs CORD real receipts only"]),
    ["TruFor", ...rr("trufor_t2")], ...[0, 1, 2].map((j) => [`B seed ${j}`, ...rr(`finB_s${j}_t2`)]), ...[0, 1, 2].map((j) => [`A seed ${j}`, ...rr(`finA_s${j}_t2`)])];
  s.addTable(rows, { x: MX, y: 1.4, w: 8.4, colW: [2.0, 3.2, 3.2], ...TBL, fontSize: 13 });
  text(s, [{ text: "Why it matters: ", options: { bold: true } },
    { text: `T2's real receipts are ${D.data.t2["authentic/none"]} pages from CORD and WildReceipt (none from SROIE). Pooled AUROC partly measures how a model scores each dataset. Within CORD, B stays close to its level, while TruFor drops to about chance: part of TruFor's T2 score, which decided H1 on T2, is a source effect. This check was not declared in the freeze, so it is exploratory.` }],
  { x: 9.25, y: 1.4, w: 3.48, h: 4.6, fontSize: 13 });
  const ed = (c, g) => f2(mean(D.models.t2[c].map((x) => x.by_editor[g])));
  caption(s, `Per generator on T2 (average of 3 runs): Gemini-Nano A ${ed("A", "gemini-nano")}, B ${ed("B", "gemini-nano")}; Qwen (47 edits) A ${ed("A", "qwen-inpaint")}, B ${ed("B", "qwen-inpaint")}, so no B advantage on Qwen. Computed by slides/build/slide_data.py from results/predictions/*_t2.csv.`);
  notes(s, "B6. T2 source caveat", "Use if asked why TruFor does relatively well on T2. Within CORD receipts only, TruFor is near chance while B stays close to its level.");
}

// B7 methods
{
  const s = pres.addSlide({ masterName: "BACKUP", sectionTitle: "Backup" });
  s.addText("Method details for reproduction", { placeholder: "title" });
  const rows = [hdr(["Part", "Setting", "Why"]),
    ["Model", "SegFormer-B2, MiT-B2 ImageNet encoder, 1 output channel", "Keeps small-region detail; fits 16 GB"],
    ["Input", "Pages 1,000 px wide; 512 px crops (70% over the edit); sliding window, stride 384", "Receipts are tall, edits are small"],
    ["Loss", "BCE (positive weight 10) + Dice on edited crops", "Edited pixels are rare"],
    ["Optimiser", "AdamW, lr 6e-5, weight decay 0.01, poly schedule, batch 8, mixed precision", "Standard SegFormer recipe"],
    ["Stopping", "Max 15 epochs, early stop (patience 4) on dev AUROC with both edit types", "No condition favoured on dev"],
    ["Page score", "Mean of the 500 highest pixel probabilities", "Fixed design, not tuned"],
    ["Thresholds", "Page: 5% false alarms on dev. Pixel: best dev pixel F1. Frozen for all tests", "No tuning on test"],
    ["Statistics", "Paired bootstrap over receipt groups, 2,000 resamples, 95% interval; 3 seeds", "Pages of one receipt are not independent"],
    ["Speed", `RTX 5060 Ti 16 GB: about 11 min per epoch, 55\u2013140 min per run; ${LAT.median_s.toFixed(1)} s per receipt when used (median of ${D.latency.n_pages} dev pages), ${LAT.peak_vram_gb.toFixed(1)} GB`, "Runs on one desktop GPU, no paid API for the detector"]];
  s.addTable(rows, { x: MX, y: 1.35, w: CW, colW: [1.6, 6.6, 3.93], ...TBL, fontSize: 12 });
  caption(s, "Configs: configs/train_final_{A,B_glyph}.yaml (differ only in train_editors). Commands: README.md and CLAUDE.md.");
  notes(s, "B7. Method details", "Everything needed to reproduce a run.");
}

// B8 feedback
{
  const s = pres.addSlide({ masterName: "BACKUP", sectionTitle: "Backup" });
  s.addText("Lecturer feedback and what we did with it", { placeholder: "title" });
  const rows = [hdr(["Feedback", "What we did"]),
    ["Proposal: use real receipts and regenerate a local field, no synthetic templates", "Real CORD, WildReceipt and SROIE receipts; one field box per receipt regenerated by AI"],
    ["Proposal: compare trained and untrained detectors", "A and B fine-tuned; TruFor zero-shot; ELA training-free"],
    ["Midterm: too many words, numbers not explained, hard to follow", "One message per slide; a slide that explains AUROC, catch rate and intervals before any result; counts out of 100; details moved to backup and speaker notes"]];
  s.addTable(rows, { x: MX, y: 1.4, w: CW, colW: [5.2, 6.93], ...TBL, fontSize: 14 });
  caption(s, "Proposal feedback as recorded in the repository (README section 2); midterm feedback as given in class.");
  notes(s, "B8. Feedback", "How the feedback on the proposal and on the midterm shaped this deck.");
}

// ---------------------------------------------------------------- write
(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  const md = ["# Final presentation: speaker notes", "",
    "Generated by `slides/build/build_deck.js` together with `slides/final.pptx`; the same text is in each slide's notes.",
    "Target: 15 minutes for slides 1-13 (about 70 seconds each); References and Backup are for questions.", ""]
    .concat(NOTES.flatMap((n) => [`## ${n.title}`, "", n.body, ""]));
  fs.writeFileSync(NOTES_MD, md.join("\n"));
  console.log("wrote", OUT, "and", NOTES_MD, `(${NOTES.length} slides)`);
})();
