// Builds the RAG Analyzer presentation (French) in the style of the
// "White Blue and Grey Modern Startup Pitch Deck" template (20 x 11.25 in).
// Run `python presentation/make_assets.py` once first: it extracts the
// template's backgrounds, photos and embedded Open Sauce fonts into assets/.
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const JSZip = require(require.resolve("jszip", { paths: [path.dirname(require.resolve("pptxgenjs"))] }));
const { applyTheme } = require(path.join(
  "C:/Users/ramia/.claude/skills/synced/79d8516a-432b-4e1c-9028-db7a9f786950_a96fd57d-7f69-44e0-b670-7ed8e7a39f5f/pptx",
  "scripts/apply_theme.js"));

const OUT = process.env.DECK_OUT || "D:/Projects/RAG analyzer/presentation/RAG_Analyzer.pptx";
const ASSETS = path.join(__dirname, "assets");
const asset = (f) => path.join(ASSETS, f);

const THEME = {
  name: "RAG Analyzer",
  headFontFace: "Open Sauce Heavy",
  bodyFontFace: "Open Sauce",
  colors: {
    dk1: "424242", lt1: "FFFFFF", dk2: "2E2E2E", lt2: "D0D7DD",
    accent1: "4F86C6", accent2: "A0CEFD", accent3: "8E99A4", accent4: "E4F2FF",
    accent5: "5A5A5A", accent6: "B9C2CA", hlink: "4F86C6", folHlink: "8E99A4",
  },
};
const HEX = THEME.colors;
const GRADIENT = "A0CEFE"; // marker colour, replaced by the template's blue gradient after writing
const F = { heavy: "Open Sauce Heavy", bold: "Open Sauce Bold", semi: "Open Sauce Semi-Bold",
  reg: "Open Sauce", light: "Open Sauce Light" };

const pres = new pptxgen();
pres.defineLayout({ name: "CANVA_16x9", width: 20, height: 11.25 });
pres.layout = "CANVA_16x9";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "RAG Analyzer";
pres.author = "Rami Ayouni";
const C = pres.SchemeColor;

const M = 1.12, CW = 20 - 2 * M; // template margins: content width 17.76
const TOP = 3.9;                  // first content row under title + subtitle

// ------------------------------------------------------------------ layouts
const wordmark = (dark) => [
  { text: { text: "", options: { shape: pres.shapes.OVAL, x: M, y: 0.78, w: 0.42, h: 0.42,
    fill: { color: GRADIENT }, line: { type: "none" } } } },
  { text: { text: "RAG Analyzer", options: { x: M + 0.6, y: 0.7, w: 5, h: 0.6, fontFace: F.bold, fontSize: 24,
    color: dark ? C.background2 : C.text1, margin: 0, valign: "middle" } } },
];
const slideNumber = (dark) => ({ x: 17.88, y: 10.3, w: 1.0, h: 0.45, fontFace: F.reg, fontSize: 16,
  color: dark ? C.background2 : C.text1, align: "right" });
const contentLayout = (name, dark) => pres.defineSlideMaster({
  title: name,
  background: { path: asset(dark ? "bg_dark.png" : "bg_light2.png") },
  objects: [
    ...wordmark(dark),
    { placeholder: { options: { name: "title", type: "title", x: M, y: 1.45, w: CW, h: 1.4, fontFace: F.heavy,
      fontSize: 80, color: dark ? C.background1 : C.text1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: M, y: 2.9, w: CW, h: 0.65, fontFace: F.light,
      fontSize: 30, color: dark ? C.background2 : C.text1, valign: "top", align: "left", margin: 0 }, text: "" } },
  ],
  slideNumber: slideNumber(dark),
});
contentLayout("CONTENU_CLAIR", false);
contentLayout("CONTENU_SOMBRE", true);
pres.defineSlideMaster({ title: "COUVERTURE", background: { path: asset("bg_light.png") }, objects: [] });

// ------------------------------------------------------------------ helpers
// French typography: no line break inside « … » or before " :" (non-breaking spaces).
const fr = (t) => t.replace(/« /g, "«\u00A0").replace(/ »/g, "\u00A0»").replace(/ :/g, "\u00A0:")
  .replace(/ \?/g, "\u00A0?").replace(/ · /g, "\u00A0· ").replace(/(\d) (\d{3})\b/g, "$1\u00A0$2")
  .replace(/k = 60/g, "k\u00A0=\u00A060");
const txt = (s, text, o) => s.addText(
  typeof text === "string" ? fr(text) : text.map((r) => ({ ...r, text: fr(r.text) })),
  { fontFace: F.reg, margin: 0, isTextBox: true, valign: "top", ...o });
const content = (section, dark, title, subtitle) => {
  const s = pres.addSlide({ masterName: dark ? "CONTENU_SOMBRE" : "CONTENU_CLAIR", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  s.addText(subtitle, { placeholder: "body" });
  return s;
};
// Outlined card, as in the template: no fill, thin line in the text colour.
const card = (s, name, x, y, w, h, dark) => s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h,
  rectRadius: 0.22, fill: { color: dark ? HEX.dk1 : HEX.lt2, transparency: 100 },
  line: { color: dark ? HEX.lt2 : HEX.dk1, width: 1.25 }, objectName: name });
// Blue gradient card (the template's highlight).
const glow = (s, name, x, y, w, h, radius = 0.22) => s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h,
  rectRadius: radius, fill: { color: GRADIENT }, line: { color: HEX.dk1, width: 1.25 }, objectName: name });
const dot = (s, name, x, y, d = 0.36) => s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d,
  fill: { color: GRADIENT }, line: { type: "none" }, objectName: name });
const pill = (s, n, x, y) => {
  glow(s, `Pastille ${n}`, x, y, 1.15, 0.72, 0.36);
  txt(s, String(n).padStart(2, "0"), { x, y, w: 1.15, h: 0.72, fontFace: F.bold, fontSize: 26,
    color: C.text1, align: "center", valign: "middle", objectName: `Numéro ${n}` });
};
const bullets = (points) => points.map((p, i) => ({ text: p, options: { bullet: { indent: 22 }, breakLine: i < points.length - 1 } }));

const chartBase = (title, dark) => {
  const ink = dark ? HEX.lt1 : HEX.dk1;
  return {
    showTitle: true, title, titleFontSize: 20, titleColor: ink, titleFontFace: F.reg,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 20, dataLabelColor: ink,
    dataLabelFontFace: F.bold,
    catAxisLabelFontSize: 18, catAxisLabelColor: ink, catAxisLabelFontFace: F.reg,
    valAxisLabelFontSize: 14, valAxisLabelColor: ink, valAxisLabelFontFace: F.reg,
    valGridLine: { color: dark ? "5E5E5E" : "B9C2CA", size: 0.75 }, catGridLine: { style: "none" },
    catAxisLineShow: false, valAxisLineShow: false, valAxisHidden: true,
    legendFontFace: F.reg, legendFontSize: 18, legendColor: ink,
  };
};
const BAR = (dark) => ({ base: dark ? "A9B3BC" : "8E99A4", key: dark ? HEX.accent2 : HEX.accent1,
  mid: dark ? "E4F2FF" : "424242" });
// Results slide. Top: a band explaining the experiment (what is compared, what is
// measured, how to read the chart). Left: the chart. Right: the key number and points.
const chartSlide = (s, dark, ctx, data, opts, value, label, points) => {
  const ink = dark ? C.background1 : C.text1;
  const bandY = TOP - 0.2, bandH = 1.5, colW = CW / 3;
  card(s, "Cadre contexte", M, bandY, CW, bandH, dark);
  ctx.forEach(([head, body], i) => {
    const x = M + i * colW;
    if (i > 0) s.addShape(pres.shapes.LINE, { x, y: bandY + 0.2, w: 0, h: bandH - 0.4,
      line: { color: dark ? HEX.lt2 : HEX.dk1, width: 0.75 }, objectName: `Séparateur contexte ${i}` });
    txt(s, [{ text: head, options: { fontFace: F.bold, color: dark ? C.accent2 : C.accent1, breakLine: true } },
      { text: body }], { x: x + 0.3, y: bandY + 0.14, w: colW - 0.55, h: bandH - 0.24, fontSize: 17,
      color: ink, paraSpaceAfter: 3, objectName: `Contexte ${head}` });
  });
  const y = bandY + bandH + 0.2, h = 10.1 - y;
  card(s, "Cadre du graphique", M, y, 10.7, h, dark);
  s.addChart(pres.charts.BAR, data, { x: M + 0.25, y: y + 0.12, w: 10.2, h: h - 0.24, barDir: "col",
    showLegend: false, barGapWidthPct: 55, ...opts });
  txt(s, value, { x: 12.45, y: y - 0.12, w: 6.43, h: 1.35, fontFace: F.heavy, fontSize: 88,
    color: dark ? C.accent2 : C.accent1, valign: "middle", objectName: "Chiffre clé" });
  txt(s, label, { x: 12.45, y: y + 1.25, w: 6.43, h: 0.95, fontSize: 21, color: ink, objectName: "Légende du chiffre" });
  txt(s, bullets(points), { x: 12.45, y: y + 2.3, w: 6.43, h: h - 2.3, fontSize: 19, color: ink,
    paraSpaceAfter: 9, objectName: "Points clés" });
};

// ================================================================== 1. Couverture
pres.addSection({ title: "Introduction" });
let s = pres.addSlide({ masterName: "COUVERTURE", sectionTitle: "Introduction" });
dot(s, "Point", M, 0.78, 0.42);
txt(s, "Projet NLP & IA Générative", { x: M + 0.6, y: 0.7, w: 9, h: 0.6, fontFace: F.bold, fontSize: 24,
  color: C.text1, valign: "middle", objectName: "Cours" });
txt(s, "Présenté par :", { x: 13.4, y: 0.62, w: 5.48, h: 0.35, fontFace: F.bold, fontSize: 16, color: C.text1,
  align: "right", objectName: "Présenté par" });
txt(s, "Rami Ayouni", { x: 13.4, y: 0.98, w: 5.48, h: 0.4, fontFace: F.light, fontSize: 20, color: C.text1,
  align: "right", objectName: "Auteur" });
s.addShape(pres.shapes.LINE, { x: M, y: 1.62, w: CW, h: 0, line: { color: HEX.dk1, width: 1.25 }, objectName: "Filet" });
txt(s, [{ text: "RAG", options: { breakLine: true } }, { text: "Analyzer." }], { x: M, y: 3.6, w: 12.6, h: 5.6,
  fontFace: F.heavy, fontSize: 150, color: C.text1, valign: "bottom", lineSpacingMultiple: 0.85, objectName: "Titre" });
txt(s, "Un assistant documentaire RAG, évalué de bout en bout", { x: 14.0, y: 7.3, w: 4.88, h: 1.7,
  fontFace: F.light, fontSize: 30, color: C.text1, valign: "bottom", objectName: "Sous-titre" });
txt(s, "3IDSD-SD · ENET'Com Sfax · 2026/2027", { x: M, y: 10.05, w: 12, h: 0.5, fontFace: F.reg, fontSize: 20,
  color: C.text1, objectName: "Classe et année" });
s.addNotes("Présentation du projet : un assistant qui répond à des questions sur mes propres documents, et surtout une mesure de chaque technique vue en NLP et en IA Générative.");

// ================================================================== 2. Plan
s = pres.addSlide({ masterName: "COUVERTURE", sectionTitle: "Introduction" });
dot(s, "Point", M, 0.78, 0.42);
txt(s, "RAG Analyzer", { x: M + 0.6, y: 0.7, w: 5, h: 0.6, fontFace: F.bold, fontSize: 24, color: C.text1,
  valign: "middle", objectName: "Marque" });
txt(s, "Plan", { x: M, y: 6.2, w: 8.5, h: 2.9, fontFace: F.heavy, fontSize: 170, color: C.text1,
  valign: "bottom", objectName: "Titre" });
s.addShape(pres.shapes.LINE, { x: 10.4, y: 0, w: 0, h: 11.25, line: { color: HEX.dk1, width: 1.25 }, objectName: "Séparateur" });
const plan = ["Contexte et objectifs", "Architecture et technologies", "Résultats IA Générative",
  "Résultats NLP", "Démonstration", "Conclusion"];
plan.forEach((item, i) => {
  const y = 2.1 + i * 1.22;
  txt(s, String(i + 1).padStart(2, "0"), { x: 11.3, y, w: 1.1, h: 0.7, fontFace: F.bold, fontSize: 30,
    color: C.text1, valign: "middle", objectName: `Numéro ${i + 1}` });
  txt(s, item, { x: 12.6, y, w: 6.3, h: 0.7, fontFace: F.light, fontSize: 32, color: C.text1,
    valign: "middle", objectName: `Partie ${i + 1}` });
});
s.addNotes("Le plan : le contexte et les objectifs, l'architecture, les résultats côté IA Générative puis côté NLP, une démonstration en direct et la conclusion.");

// ================================================================== 3. Problème & objectifs
s = content("Introduction", true, "Pourquoi un RAG ?", "et pourquoi le mesurer");
card(s, "Carte problème", M, TOP, 8.3, 6.15, true);
txt(s, "Un LLM seul", { x: M + 0.5, y: TOP + 0.45, w: 7.3, h: 0.6, fontFace: F.bold, fontSize: 32,
  color: C.background1, objectName: "Titre problème" });
txt(s, bullets(["ne connaît pas nos documents privés", "invente quand il ne sait pas (hallucination)",
  "ne cite pas ses sources"]), { x: M + 0.5, y: TOP + 1.3, w: 7.3, h: 2.2, fontSize: 24, color: C.background1,
  paraSpaceAfter: 12, objectName: "Liste problème" });
glow(s, "Encadré RAG", M + 0.5, TOP + 3.85, 7.3, 1.85);
txt(s, [{ text: "RAG : ", options: { fontFace: F.bold } },
  { text: "chercher d'abord les bons passages, puis faire répondre le LLM à partir d'eux." }],
  { x: M + 0.85, y: TOP + 3.85, w: 6.6, h: 1.85, fontSize: 24, color: C.text1, valign: "middle", objectName: "Définition RAG" });
const goals = [
  ["Construire", "Un assistant qui répond en citant ses sources, et qui s'abstient si l'information est absente."],
  ["Mesurer", "Chaque technique du cours, en ne changeant qu'une chose à la fois, sur les mêmes questions."],
  ["Relier les deux cours", "NLP : représentations du texte et métriques. IA Générative : le pipeline RAG."],
];
goals.forEach(([h, d], i) => {
  const y = TOP + 0.1 + i * 2.1;
  pill(s, i + 1, 10.2, y);
  txt(s, h, { x: 11.75, y: y - 0.02, w: 7.13, h: 0.75, fontFace: F.bold, fontSize: 32, color: C.background1,
    valign: "middle", objectName: `Objectif ${i + 1}` });
  txt(s, d, { x: 11.75, y: y + 0.8, w: 7.13, h: 1.1, fontSize: 22, color: C.background2, objectName: `Objectif ${i + 1} détail` });
});
s.addNotes("Le problème : un LLM ne connaît pas mes documents et hallucine. Le RAG ajoute une étape de recherche. Mes trois objectifs : construire, mesurer chaque technique, et relier les deux cours.");

// ================================================================== 4. Données
s = content("Introduction", false, "Corpus et tests", "un corpus réel et un jeu de test écrit à la main");
const stats = [
  ["44", "PDF personnels", "30 en anglais · 14 en français"],
  ["600 k", "mots", "rapports, fiches projet, articles"],
  ["29", "questions de test", "23 avec réponse · 4 sans · 2 de synthèse"],
  ["4", "questions interlangues", "question en français, document en anglais"],
];
stats.forEach(([v, l, d], i) => {
  const w = 4.14, x = M + i * (w + 0.4), y = TOP;
  if (i === 2) glow(s, `Statistique ${i + 1}`, x, y, w, 4.4); else card(s, `Statistique ${i + 1}`, x, y, w, 4.4, false);
  txt(s, v, { x, y: y + 0.35, w, h: 1.7, fontFace: F.heavy, fontSize: 96, color: C.text1, align: "center",
    valign: "middle", objectName: `Valeur ${i + 1}` });
  txt(s, l, { x: x + 0.25, y: y + 2.05, w: w - 0.5, h: 0.95, fontFace: F.bold, fontSize: 26, color: C.text1,
    align: "center", valign: "middle", objectName: `Libellé ${i + 1}` });
  txt(s, d, { x: x + 0.3, y: y + 3.1, w: w - 0.6, h: 1.1, fontSize: 20, color: C.text1, align: "center",
    objectName: `Détail ${i + 1}` });
});
dot(s, "Point", M, TOP + 5.0);
txt(s, "Chaque question a une réponse de référence et une citation-preuve copiée du document : un passage retrouvé est « correct » s'il contient cette citation.", {
  x: M + 0.65, y: TOP + 4.88, w: CW - 0.65, h: 1.2, fontSize: 24, color: C.text1, objectName: "Principe d'évaluation" });
s.addNotes("Le corpus : 44 PDF réels, bilingues. Le jeu de test : 29 questions écrites à la main, chacune avec une citation-preuve. C'est ce qui permet de mesurer objectivement la recherche, quel que soit le découpage.");

// ================================================================== 5. Architecture (vue d'ensemble)
pres.addSection({ title: "Architecture et technologies" });
s = content("Architecture et technologies", true, "Architecture",
  "des documents et une question en entrée, une réponse citée en sortie");
const arrow = (x1, x2, y) => s.addShape(pres.shapes.LINE, { x: x1, y, w: x2 - x1, h: 0,
  line: { color: HEX.lt2, width: 2, dashType: "dash", endArrowType: "triangle" }, objectName: "Flèche" });
const head = (label, x, w) => txt(s, label, { x, y: TOP + 0.35, w, h: 0.5, fontFace: F.bold, fontSize: 24,
  color: C.accent2, objectName: `Colonne ${label}` });
// Box with a bold heading and a short description.
const block = (name, x, y, w, h, title, detail, hl = false) => {
  if (hl) glow(s, name, x, y, w, h); else card(s, name, x, y, w, h, true);
  txt(s, [{ text: title, options: { fontFace: F.bold, fontSize: 26, breakLine: true } },
    { text: detail, options: { fontSize: 20 } }],
    { x: x + 0.3, y, w: w - 0.6, h, color: hl ? C.text1 : C.background1, valign: "middle",
      paraSpaceBefore: 4, objectName: `${name} texte` });
};
const R1 = TOP + 1.2, R2 = TOP + 3.3, RH = 1.7;   // two rows: indexing, answering
const IN_X = M, IN_W = 4.2, SYS_X = 6.3, SYS_W = 7.4, OUT_X = 14.68, OUT_W = 4.2;

head("Entrées", IN_X, IN_W);
block("Entrée documents", IN_X, R1, IN_W, RH, "Documents", "44 PDF personnels, en français et en anglais");
block("Entrée question", IN_X, R2, IN_W, RH, "Question", "posée en français ou en anglais");

head("Système · RAG Analyzer", SYS_X, SYS_W);
card(s, "Cadre système", SYS_X, R1 - 0.25, SYS_W, R2 + RH + 0.25 - (R1 - 0.25), true);
block("Phase indexation", SYS_X + 0.3, R1, SYS_W - 0.6, RH, "Indexation · une seule fois",
  "conversion en Markdown · découpage · index BM25 + vecteurs bge-m3");
block("Phase réponse", SYS_X + 0.3, R2, SYS_W - 0.6, RH, "Réponse · à chaque question",
  "réécriture · recherche BM25 + dense · fusion RRF · reranking · génération par le LLM");
s.addShape(pres.shapes.LINE, { x: SYS_X + SYS_W / 2, y: R1 + RH + 0.05, w: 0, h: R2 - R1 - RH - 0.1,
  line: { color: HEX.lt2, width: 2, endArrowType: "triangle" }, objectName: "Flèche index vers réponse" });

head("Sorties", OUT_X, OUT_W);
glow(s, "Sortie", OUT_X, R1, OUT_W, R2 + RH - R1);
txt(s, [
  { text: "Réponse citée", options: { fontFace: F.bold, fontSize: 28, breakLine: true } },
  { text: "avec ses sources [1][2]", options: { fontSize: 21, breakLine: true } },
  { text: "ou « je ne sais pas » si l'information est absente", options: { fontSize: 21, breakLine: true } },
  { text: "+ les passages retrouvés et leurs scores", options: { fontSize: 21 } },
], { x: OUT_X + 0.3, y: R1, w: OUT_W - 0.6, h: R2 + RH - R1, color: C.text1, valign: "middle",
  paraSpaceAfter: 14, objectName: "Sortie texte" });

arrow(IN_X + IN_W + 0.1, SYS_X + 0.22, R1 + RH / 2);
arrow(IN_X + IN_W + 0.1, SYS_X + 0.22, R2 + RH / 2);
arrow(SYS_X + SYS_W - 0.22, OUT_X - 0.1, R2 + RH / 2);

txt(s, [{ text: "Évaluation : ", options: { fontFace: F.bold } },
  { text: "29 questions de test · Hit@k et MRR (recherche) · LLM-juge (réponse) · ROUGE, BLEU, BERTScore (texte)" }],
  { x: M, y: 9.55, w: 16.5, h: 0.5, fontSize: 20, color: C.background2, objectName: "Évaluation" });
s.addNotes("Vue d'ensemble. En entrée : mes 44 PDF et la question de l'utilisateur. Le système a deux phases. L'indexation, faite une seule fois : conversion en Markdown, découpage, double index lexical BM25 et vectoriel bge-m3. La réponse, à chaque question : la question est réécrite, cherchée dans les deux index, les rangs sont fusionnés par RRF, un cross-encoder relit les meilleurs passages, puis le LLM génère. En sortie : une réponse qui cite ses passages, ou une abstention si l'information n'est pas dans les documents. Tout est évalué sur les mêmes 29 questions.");

// ================================================================== 5b. Architecture technique
s = content("Architecture et technologies", false, "Architecture technique",
  "chaque étape, ses outils et ses paramètres");
// Step card: number + name, then one short technical fact per line.
const techStep = (n, x, y, w, h, name, facts, hl = false) => {
  if (hl) glow(s, `Étape ${n}`, x, y, w, h); else card(s, `Étape ${n}`, x, y, w, h, false);
  txt(s, [
    { text: String(n).padStart(2, "0") + "  ", options: { fontFace: F.bold, fontSize: 19, color: hl ? C.text1 : C.accent1 } },
    { text: name, options: { fontFace: F.bold, fontSize: 19, breakLine: true } },
    ...facts.map((f, i) => ({ text: f, options: { fontSize: 16, breakLine: i < facts.length - 1 } })),
  ], { x: x + 0.22, y: y + 0.18, w: w - 0.44, h: h - 0.3, color: C.text1, paraSpaceAfter: 5,
    objectName: `Étape ${n} texte` });
};
const lane = (y, title, io) => txt(s, [{ text: title, options: { fontFace: F.bold } },
  { text: "   " + io, options: { fontFace: F.light } }], { x: M, y, w: CW, h: 0.42, fontSize: 21,
  color: C.text1, valign: "middle", objectName: title });

lane(TOP - 0.2, "Indexation · une seule fois", "entrée : 44 PDF · sortie : 1 250 passages indexés deux fois");
const idx = [
  ["Ingestion", ["PyMuPDF + pymupdf4llm", "PDF en Markdown, titres et tableaux gardés", "numéro de page conservé",
    "PDF scannés écartés"]],
  ["Découpage", ["par titres : une section par passage", "64 à 768 tokens (tiktoken)", "préfixe « Document > Section »",
    "1 250 passages"]],
  ["Index lexical BM25", ["codé à la main, index inversé", "k1 = 1,5 · b = 0,75",
    "minuscules, sans accents ni mots vides"]],
  ["Index dense bge-m3", ["1 024 dimensions, fp16 sur GPU", "vecteurs normalisés : matrice numpy",
    "cache disque (hash sha1)"]],
];
const iw = (CW - 3 * 0.3) / 4, iy = TOP + 0.24, ih = 2.2;
idx.forEach(([name, facts], i) => techStep(i + 1, M + i * (iw + 0.3), iy, iw, ih, name, facts));

lane(TOP + 2.57, "Réponse · à chaque question", "entrée : la question · sortie : la réponse citée");
const ans = [
  ["Réécriture", ["par le LLM, en FR et EN", "garde noms et nombres", "ajoute des synonymes"]],
  ["Recherche", ["BM25 : top 200", "bge-m3 : top 200", "cosinus = produit scalaire"]],
  ["Fusion RRF", ["somme de 1/(60+rang)", "récompense l'accord", "sans calibrer les scores"]],
  ["Reranking", ["bge-reranker-v2-m3", "cross-encoder, fp16", "relit les 30 premiers : question et passage ensemble"]],
  ["Contexte", ["sans doublon de section", "budget : 2 000 tokens", "numérotés, avec source et page"]],
  ["Génération", ["gpt-oss-120b (Groq)", "température 0", "cite [n] ou s'abstient"]],
];
const aw = (CW - 5 * 0.22) / 6, ay = TOP + 3.02, ah = 2.65;
ans.forEach(([name, facts], i) => techStep(i + 5, M + i * (aw + 0.22), ay, aw, ah, name, facts, i === 3));

txt(s, [{ text: "Évaluation : ", options: { fontFace: F.bold } },
  { text: "29 questions · Hit@k (k = 1, 3, 5, 10) et MRR · LLM-juge Qwen, d'une autre famille que le générateur · ROUGE, BLEU, BERTScore. Chaque appel LLM, embedding et reranking est mis en cache : les résultats sont reproductibles." }],
  { x: M, y: TOP + 5.77, w: 16.4, h: 0.6, fontSize: 16, color: C.text1, objectName: "Évaluation" });
s.addNotes("Le détail technique. Indexation, une seule fois : PyMuPDF et pymupdf4llm convertissent les PDF en Markdown en gardant titres, tableaux et numéros de page ; les PDF scannés sont écartés. Le découpage suit les titres : une section par passage, entre 64 et 768 tokens, préfixée par « Document > Section ». On obtient 1 250 passages, indexés deux fois : BM25 codé à la main (k1 = 1,5, b = 0,75) et bge-m3 (vecteurs de 1 024 dimensions dans une matrice numpy). À chaque question : le LLM réécrit la question, BM25 et bge-m3 renvoient chacun 200 candidats, la fusion RRF combine les rangs, le cross-encoder relit les 30 premiers, puis on garde au plus 2 000 tokens de passages numérotés. gpt-oss-120b répond à température 0 en citant ses sources, ou s'abstient. En bleu, le reranking : l'étape qui apporte le plus. Tout est mis en cache, donc chaque expérience est reproductible.");

// ================================================================== 6. Technologies
s = content("Architecture et technologies", false, "Choix techniques", "algorithmes codés, modèles réutilisés");
const tech = [
  ["bge-m3", "Embeddings multilingues FR/EN, 8 192 tokens, exécuté en local"],
  ["BM25 codé à la main", "Retrouve les nombres et noms propres exacts"],
  ["Fusion RRF (k = 60)", "Fusionne les rangs : pas besoin de calibrer les scores"],
  ["bge-reranker-v2-m3", "Cross-encoder : relit question et passage ensemble"],
  ["numpy", "1 250 vecteurs : recherche exacte en 1 ms, pas de base vectorielle"],
  ["gpt-oss-120b (Groq)", "Génération rapide ; juge Qwen d'une autre famille"],
  ["spaCy · NLTK", "Lemmatisation et racinisation en français et en anglais"],
  ["PyTorch", "Word2Vec Skip-gram codé à la main"],
];
tech.forEach(([name, d], i) => {
  const col = i % 4, row = Math.floor(i / 4);
  const w = 4.14, h = 2.7, x = M + col * (w + 0.4), y = TOP - 0.05 + row * (h + 0.3);
  card(s, `Carte techno ${i + 1}`, x, y, w, h, false);
  dot(s, `Point techno ${i + 1}`, x + w - 0.55, y + h - 0.55, 0.28);
  txt(s, name, { x: x + 0.3, y: y + 0.28, w: w - 0.5, h: 0.5, fontFace: F.bold, fontSize: 23, color: C.text1,
    valign: "middle", fit: "none", objectName: `Techno ${i + 1}` });
  txt(s, d, { x: x + 0.3, y: y + 0.98, w: w - 0.75, h: 1.5, fontSize: 20, color: C.text1,
    objectName: `Techno ${i + 1} raison` });
});
txt(s, "Pas de LangChain : chaque étape est visible, modifiable et mesurable.", { x: M, y: 9.88, w: 15, h: 0.5,
  fontFace: F.semi, fontSize: 22, color: C.text1, objectName: "Principe technologique" });
s.addNotes("Principe : les algorithmes du cours sont codés à la main pour pouvoir les mesurer ; les gros modèles pré-entraînés sont réutilisés. bge-m3 car le corpus est bilingue. numpy suffit à cette échelle. Le juge est d'une autre famille que le générateur pour éviter qu'il se favorise.");

// ================================================================== 7. Résultat recherche
pres.addSection({ title: "Résultats IA Générative" });
s = content("Résultats IA Générative", false, "Retrouver les passages",
  "quelle méthode de recherche trouve le bon passage ?");
let b = BAR(false);
chartSlide(s, false, [
  ["On compare", "4 façons de chercher : par le sens (dense, bge-m3), par les mots (BM25), les deux fusionnées, puis relues par le reranker"],
  ["On mesure", "le MRR : 1 / rang du premier passage qui contient la citation-preuve, en moyenne sur 23 questions"],
  ["Comment lire", "1 = le bon passage toujours 1er · 0,5 = en moyenne 2e · plus haut = mieux. Découpage : récursif 512 tokens"],
], [{ name: "MRR", labels: ["Dense (sens)", "BM25 (mots)", "Hybride (RRF)", "Hybride + rerank"],
  values: [0.69, 0.73, 0.75, 0.91] }], { ...chartBase("MRR par méthode de recherche", false),
  chartColors: [b.base, b.base, b.base, b.key], dataLabelFormatCode: "0.00", valAxisMinVal: 0, valAxisMaxVal: 1,
  objectName: "Graphique MRR par recherche" },
  "0,91", "MRR de la meilleure méthode : le bon passage est presque toujours 1er", [
    "Le reranking aide sur tous les découpages testés : +0,10 à +0,17",
    "BM25 et dense se complètent : nombres exacts vs paraphrases",
    "Le découpage sémantique est le moins bon (0,73 avec rerank)",
  ]);
s.addNotes("Première question : est-ce que le système retrouve le bon passage ? Pour chaque question de test, je sais quel passage contient la réponse. Le MRR vaut 1 si ce passage arrive premier, 0,5 s'il arrive deuxième, et ainsi de suite. La recherche par le sens et par les mots font jeu égal ; les fusionner aide un peu ; faire relire les candidats par un cross-encoder aide beaucoup : 0,91. C'est vrai pour tous les découpages testés.");

// ================================================================== 8. Résultat génération
s = content("Résultats IA Générative", true, "Qualité des réponses",
  "quelles étapes améliorent la réponse finale ?");
b = BAR(true);
chartSlide(s, true, [
  ["On compare", "le pipeline construit étape par étape : chaque barre ajoute une technique à la précédente"],
  ["On mesure", "les réponses correctes sur 23, notées par un LLM-juge (Qwen) qui les compare à la réponse de référence"],
  ["Comment lire", "plus haut = mieux, 23 au maximum. Baseline : découpage fixe 512 tokens et recherche dense seule"],
], [{ name: "Réponses correctes", labels: ["Baseline", "+ découpage par titres",
  "+ hybride + rerank", "+ réécriture", "+ multi-requêtes"], values: [17, 19, 19, 20, 20] }],
  { ...chartBase("Réponses correctes sur 23 (LLM-juge)", true),
    chartColors: [b.base, b.mid, b.mid, b.key, b.key], dataLabelFormatCode: "0", valAxisMinVal: 0, valAxisMaxVal: 23,
    catAxisLabelFontSize: 15, objectName: "Graphique réponses correctes" },
  "4 / 4", "questions hors corpus : le système refuse de répondre", [
    "Aucune hallucination sur les questions hors corpus",
    "La réécriture coûte un 2e appel au LLM",
    "HyDE et la version agentique : en cours (quota API)",
  ]);
s.addNotes("Deuxième question : est-ce que la réponse finale est juste ? Je pars d'un RAG simple, puis j'ajoute une technique à la fois. Un autre LLM, de la famille Qwen, compare chaque réponse à la réponse de référence. On passe de 17 à 20 réponses correctes sur 23. Et sur les 4 questions dont la réponse n'est pas dans les documents, le système refuse de répondre au lieu d'inventer. HyDE et l'agent ne sont pas terminés à cause du quota quotidien de l'API.");

// ================================================================== 9. NLP prétraitement
pres.addSection({ title: "Résultats NLP" });
s = content("Résultats NLP", false, "Prétraitement du texte",
  "nettoyer le texte aide-t-il la recherche par mots ?");
b = BAR(false);
const prepLabels = ["Brut", "+ minuscules, accents", "+ mots vides", "+ racinisation", "Lemmatisation"];
chartSlide(s, false, [
  ["On compare", "5 préparations du texte avant BM25 et TF-IDF ; chacune ajoute une étape, la dernière remplace la racinisation"],
  ["On mesure", "le MRR (rang du bon passage), en moyenne sur 3 découpages et 23 questions"],
  ["Comment lire", "plus haut = mieux · gris : TF-IDF · bleu : BM25"],
], [
  { name: "TF-IDF", labels: prepLabels, values: [0.49, 0.53, 0.59, 0.55, 0.50] },
  { name: "BM25", labels: prepLabels, values: [0.56, 0.62, 0.71, 0.71, 0.68] },
], { ...chartBase("MRR par préparation du texte", false), chartColors: ["A9B3BC", b.key],
  dataLabelFormatCode: "0.00", dataLabelFontSize: 15, valAxisMinVal: 0, valAxisMaxVal: 0.8,
  showLegend: true, legendPos: "t", catAxisLabelFontSize: 15, barGapWidthPct: 45, objectName: "Graphique prétraitement" },
  "+0,09", "de MRR pour BM25 en retirant les mots vides", [
    "BM25 bat TF-IDF partout : saturation du tf, normalisation par la longueur",
    "Racinisation > lemmatisation : spaCy lit « allions » comme allier",
    "Vocabulaire : de 32 387 à 21 915 mots",
  ]);
s.addNotes("Chapitre II. Question : comment préparer le texte pour une recherche par mots ? Je compare cinq préparations, de la plus brute à la plus normalisée, avec deux formules du cours : TF-IDF et BM25. BM25 gagne partout grâce à la saturation du tf et à la normalisation par la longueur. Le plus gros gain vient des mots vides. La lemmatisation fait moins bien que la racinisation, et spaCy se trompe sur « allions ».");

// ================================================================== 10. NLP embeddings
s = content("Résultats NLP", true, "Embeddings",
  "quels vecteurs représentent le mieux le sens d'un passage ?");
b = BAR(true);
chartSlide(s, true, [
  ["On compare", "4 représentations : BM25 (mots, référence), Word2Vec entraîné sur le corpus, BERT brut (vecteur [CLS]), bge-m3"],
  ["On mesure", "le MRR de la recherche avec chaque représentation, sur 23 questions, découpage récursif 512 tokens"],
  ["Comment lire", "plus haut = mieux · une recherche au hasard donnerait environ 0,003"],
], [{ name: "MRR", labels: ["BM25 (mots)", "Word2Vec (codé main)", "BERT brut [CLS]", "bge-m3"],
  values: [0.73, 0.37, 0.01, 0.69] }], { ...chartBase("MRR par représentation du texte", true),
  chartColors: [b.base, b.mid, b.base, b.key], dataLabelFormatCode: "0.00", valAxisMinVal: 0, valAxisMaxVal: 1,
  objectName: "Graphique embeddings" },
  "0,86", "cosinus moyen de BERT brut entre deux textes sans rapport", [
    "BERT brut : 0,01, à peine mieux que le hasard",
    "bge-m3, entraîné par contraste : cosinus moyen 0,47",
    "Word2Vec bat BERT brut mais ne relie pas FR et EN ; seul bge-m3 réussit les 4 questions interlangues",
  ]);
s.addNotes("Chapitres II et VI. Question : quels vecteurs capturent le sens d'un passage ? Je compare un Word2Vec que j'ai entraîné sur le corpus, BERT pris tel quel, et bge-m3, avec BM25 comme référence. BERT brut est à peine meilleur que le hasard : ses vecteurs sont tous dans un cône étroit, deux textes sans rapport ont un cosinus moyen de 0,86 ; c'est l'anisotropie. Word2Vec fait mieux mais ne relie pas le français et l'anglais. bge-m3, entraîné par contraste pour la similarité, règle les deux problèmes.");

// ================================================================== 11. NLP métriques
s = content("Résultats NLP", false, "Évaluer une réponse",
  "les métriques automatiques sont-elles d'accord avec le juge ?");
b = BAR(false);
chartSlide(s, false, [
  ["On compare", "5 métriques codées à la main qui comparent la réponse à la référence : mot à mot (BLEU, ROUGE) ou par le sens (BERTScore)"],
  ["On mesure", "l'AUC : la capacité à séparer les réponses jugées correctes des autres, sur 127 réponses"],
  ["Comment lire", "1 = séparation parfaite · 0,5 = hasard · plus haut = mieux"],
], [{ name: "AUC", labels: ["BLEU-4", "ROUGE-1 F1", "BERTScore F1", "BERTScore rappel",
  "ROUGE-1 rappel"], values: [0.70, 0.71, 0.74, 0.83, 0.89] }], {
  ...chartBase("AUC par métrique (accord avec le LLM-juge)", false), barDir: "bar",
  chartColors: [b.base, b.base, b.base, b.mid, b.key], dataLabelFormatCode: "0.00",
  valAxisMinVal: 0.5, valAxisMaxVal: 1, barGapWidthPct: 45, objectName: "Graphique métriques" },
  "0,89", "AUC de ROUGE-1 rappel, la métrique la plus fiable", [
    "Réponses de 20 mots, références de 10 : la précision pénalise des mots justes",
    "BERTScore n'apporte rien ici : les faits clés sont des nombres",
    "Bon pour comparer des systèmes, pas pour noter une réponse",
  ]);
s.addNotes("Chapitre VI. Question : peut-on remplacer le LLM-juge par une métrique automatique, moins chère ? J'ai codé BLEU, ROUGE et BERTScore, et je mesure s'ils séparent les réponses correctes des fausses, selon le juge. L'AUC vaut 0,5 pour le hasard et 1 pour une séparation parfaite. Les métriques de rappel gagnent, parce que nos réponses sont plus longues que les références : la précision pénalise des mots qui ne sont pas faux.");

// ================================================================== 12. Démo
pres.addSection({ title: "Démonstration et conclusion" });
s = content("Démonstration et conclusion", true, "Démonstration", "l'interface web, sur trois questions");
const demo = [
  ["Question en français, document en anglais", "« Comparer la recherche » : la preuve est 4e avec BM25, 5e en dense, 1re avec hybride + rerank"],
  ["Une question posée en direct", "« Répondre » : question réécrite, passages, réponse citée [1]"],
  ["Une question hors corpus", "le système refuse de répondre au lieu d'inventer"],
];
demo.forEach(([h, d], i) => {
  const y = TOP + i * 1.95;
  pill(s, i + 1, M, y);
  txt(s, h, { x: M + 1.45, y: y - 0.05, w: 5.55, h: 0.85, fontFace: F.bold, fontSize: 24, color: C.background1,
    valign: "middle", objectName: `Démo ${i + 1}` });
  txt(s, d, { x: M + 1.45, y: y + 0.82, w: 5.55, h: 1.0, fontSize: 19, color: C.background2, objectName: `Démo ${i + 1} détail` });
});
// Recorded run of the same three questions: the backup if the live demo fails.
const VX = 8.75, VW = CW + M - VX, VH = VW * 9 / 16, VY = TOP - 0.1;
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: VX - 0.08, y: VY - 0.08, w: VW + 0.16, h: VH + 0.16, rectRadius: 0.12,
  fill: { color: HEX.dk1, transparency: 100 }, line: { color: HEX.lt2, width: 1.25 }, objectName: "Cadre vidéo" });
s.addMedia({ type: "video", path: asset("demo.mp4"), x: VX, y: VY, w: VW, h: VH, objectName: "Vidéo de démonstration",
  cover: "data:image/jpeg;base64," + fs.readFileSync(asset("demo_poster.jpg")).toString("base64") });
txt(s, [{ text: "En direct : ", options: { fontFace: F.bold } },
  { text: "python -m rag_analyzer.web · vidéo de secours à droite (cliquer pour lancer)" }],
  { x: M, y: VY + VH + 0.35, w: CW, h: 0.45, fontSize: 18, color: C.background2, objectName: "Lancement" });
s.addNotes("Démonstration en direct sur l'interface web : lancer python -m rag_analyzer.web avant la présentation, puis ouvrir http://127.0.0.1:8000. Trois questions : q14, une question en français sur un article en anglais, avec « Comparer la recherche » ; une question tapée en direct, avec « Répondre », pour montrer la réécriture, les passages et la réponse citée ; une question hors corpus, sur la station de Djerba, pour montrer que le système refuse d'inventer. Si la démo en direct échoue (réseau, quota de l'API), lancer la vidéo de la diapositive : elle montre exactement ces trois questions.");

// ================================================================== 13. Conclusion
s = content("Démonstration et conclusion", true, "Conclusion", "ce que montrent les mesures");
const fin = [["0,91", "MRR de recherche"], ["20 / 23", "réponses correctes"], ["0", "hallucination hors corpus"]];
s.addShape(pres.shapes.LINE, { x: M, y: TOP + 0.6, w: CW + 1.12, h: 0,
  line: { color: HEX.lt2, width: 1.5, dashType: "dash" }, objectName: "Frise" });
fin.forEach(([v, l], i) => {
  const w = 4.6, x = M + i * 6.05;
  glow(s, `Résultat final ${i + 1}`, x, TOP, w, 1.2, 0.6);
  txt(s, v, { x, y: TOP, w, h: 1.2, fontFace: F.heavy, fontSize: 60, color: C.text1, align: "center",
    valign: "middle", objectName: `Valeur finale ${i + 1}` });
  txt(s, l, { x, y: TOP + 1.4, w, h: 0.6, fontSize: 26, color: C.background1, align: "center",
    objectName: `Libellé final ${i + 1}` });
});
card(s, "Bilan", M, TOP + 2.45, CW, 3.6, true);
txt(s, [
  { text: "Meilleur pipeline : ", options: { fontFace: F.bold } },
  { text: "chunking qui respecte le texte (récursif ou par titres), BM25 + bge-m3 fusionnés par RRF, reranking, réécriture de la question.", options: { breakLine: true } },
  { text: "Limites : ", options: { fontFace: F.bold } },
  { text: "23 questions seulement · juge non validé par un humain · HyDE et agent à terminer." },
], { x: M + 0.5, y: TOP + 2.45, w: CW - 1.0, h: 3.6, fontSize: 26, color: C.background1, paraSpaceAfter: 22,
  valign: "middle", objectName: "Bilan et limites" });
s.addNotes("Bilan : la qualité de la réponse dépend surtout de la recherche ; lexical et dense sont complémentaires. Limites honnêtes : peu de questions, juge non validé par un humain, deux variantes à terminer.");

// ================================================================== 14. Merci
s = pres.addSlide({ masterName: "COUVERTURE", sectionTitle: "Démonstration et conclusion" });
dot(s, "Point", M, 0.78, 0.42);
txt(s, "RAG Analyzer", { x: M + 0.6, y: 0.7, w: 5, h: 0.6, fontFace: F.bold, fontSize: 24, color: C.text1,
  valign: "middle", objectName: "Marque" });
txt(s, "Présenté par :", { x: 13.4, y: 0.62, w: 5.48, h: 0.35, fontFace: F.bold, fontSize: 16, color: C.text1,
  align: "right", objectName: "Présenté par" });
txt(s, "Rami Ayouni", { x: 13.4, y: 0.98, w: 5.48, h: 0.4, fontFace: F.light, fontSize: 20, color: C.text1,
  align: "right", objectName: "Auteur" });
s.addShape(pres.shapes.LINE, { x: M, y: 1.62, w: CW, h: 0, line: { color: HEX.dk1, width: 1.25 }, objectName: "Filet" });
txt(s, "Merci.", { x: M, y: 2.9, w: 10.5, h: 3.0, fontFace: F.heavy, fontSize: 180, color: C.text1,
  valign: "bottom", objectName: "Merci" });
txt(s, "pour votre attention", { x: 11.4, y: 4.75, w: 7.48, h: 0.9, fontFace: F.light, fontSize: 34,
  color: C.text1, valign: "bottom", objectName: "Pour votre attention" });
txt(s, "Questions ?", { x: M, y: 6.2, w: 17.76, h: 1.9, fontFace: F.heavy, fontSize: 110, color: C.text1,
  valign: "top", objectName: "Questions" });
txt(s, "Projet NLP & IA Générative · 3IDSD-SD · ENET'Com Sfax · 2026/2027", { x: M, y: 10.05, w: 16, h: 0.5,
  fontSize: 20, color: C.text1, objectName: "Cours et année" });
s.addNotes("Merci. Je réponds à vos questions ; je peux aussi relancer la démonstration sur une question du public.");

// ------------------------------------------------------------------ post-processing
// pptxgenjs cannot write gradient fills or embed fonts: patch the package directly.
const GRAD_XML = '<a:gradFill rotWithShape="1"><a:gsLst><a:gs pos="0"><a:srgbClr val="A0CEFD"/></a:gs>' +
  '<a:gs pos="100000"><a:srgbClr val="E4F2FF"/></a:gs></a:gsLst><a:lin ang="0" scaled="0"/></a:gradFill>';
const EMBED = [ // typeface, panose, asset file (from the template's embedded fonts)
  ["Open Sauce Heavy", "00000A00000000000000", "OpenSauce-Heavy.fntdata"],
  ["Open Sauce Light", "00000400000000000000", "OpenSauce-Light.fntdata"],
  ["Open Sauce Bold", "00000800000000000000", "OpenSauce-Bold.fntdata"],
  ["Open Sauce", "00000500000000000000", "OpenSauce-Regular.fntdata"],
  ["Open Sauce Semi-Bold", "00000700000000000000", "OpenSauce-SemiBold.fntdata"],
];

async function postProcess(file) {
  const zip = await JSZip.loadAsync(fs.readFileSync(file));
  const marker = new RegExp(`<a:solidFill>\\s*<a:srgbClr val="${GRADIENT}"\\s*(?:/>|>\\s*</a:srgbClr>)\\s*</a:solidFill>`, "g");
  for (const name of Object.keys(zip.files).filter((n) => /^ppt\/(slides|slideLayouts)\/[^/]+\.xml$/.test(n))) {
    const xml = await zip.file(name).async("string");
    if (xml.includes(GRADIENT)) zip.file(name, xml.replace(marker, GRAD_XML));
  }
  let rels = await zip.file("ppt/_rels/presentation.xml.rels").async("string");
  let list = "";
  EMBED.forEach(([face, panose, f], i) => {
    const id = `rIdFont${i + 1}`;
    zip.file(`ppt/fonts/font${i + 1}.fntdata`, fs.readFileSync(path.join(ASSETS, "fonts", f)));
    rels = rels.replace("</Relationships>", `<Relationship Id="${id}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/font" Target="fonts/font${i + 1}.fntdata"/></Relationships>`);
    list += `<p:embeddedFont><p:font typeface="${face}" charset="1" panose="${panose}"/><p:regular r:id="${id}"/></p:embeddedFont>`;
  });
  zip.file("ppt/_rels/presentation.xml.rels", rels);
  let p = await zip.file("ppt/presentation.xml").async("string");
  p = p.replace(/(<p:notesSz[^>]*\/>)/, `$1<p:embeddedFontLst>${list}</p:embeddedFontLst>`);
  p = p.replace(/<p:presentation\b([^>]*)>/, (m, attrs) => {
    let a = attrs.replace(/\s(embedTrueTypeFonts|saveSubsetFonts)="[^"]*"/g, "");
    return `<p:presentation${a} saveSubsetFonts="1" embedTrueTypeFonts="1">`;
  });
  zip.file("ppt/presentation.xml", p);
  let ct = await zip.file("[Content_Types].xml").async("string");
  if (!ct.includes('Extension="fntdata"'))
    ct = ct.replace(/(<Types[^>]*>)/, '$1<Default Extension="fntdata" ContentType="application/x-fontdata"/>');
  zip.file("[Content_Types].xml", ct);
  Object.keys(zip.files).filter((n) => zip.files[n].dir).forEach((n) => { delete zip.files[n]; }); // drop folder entries only (zip.remove would drop their files)
  fs.writeFileSync(file, await zip.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  await postProcess(OUT);
  console.log("written", OUT);
})();
