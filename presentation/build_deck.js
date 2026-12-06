// Builds the RAG Analyzer presentation (French, 16:9) as a structured deck.
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(path.join(
  "C:/Users/ramia/.claude/skills/synced/79d8516a-432b-4e1c-9028-db7a9f786950_a96fd57d-7f69-44e0-b670-7ed8e7a39f5f/pptx",
  "scripts/apply_theme.js"));

const OUT = "D:/Projects/RAG analyzer/presentation/RAG_Analyzer.pptx";

const THEME = {
  name: "RAG Analyzer",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B2A33", lt1: "FFFFFF", dk2: "0E3F4C", lt2: "EAF2F4",
    accent1: "127C8C", accent2: "E8A33D", accent3: "6B8790", accent4: "2E8B62",
    accent5: "C0553E", accent6: "A9C4CB", hlink: "127C8C", folHlink: "6B8790",
  },
};
const HEX = THEME.colors; // hex-only options (chart colors, grid lines)

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "RAG Analyzer";
pres.author = "Rami Ayouni";
const C = pres.SchemeColor;

const W = 13.333, M = 0.6, CW = W - 2 * M; // content width 12.13

// ------------------------------------------------------------------ layouts
pres.defineSlideMaster({
  title: "TITRE",
  background: { color: HEX.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 2.2, w: CW, h: 1.3,
      fontSize: 48, bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: M, y: 3.65, w: CW, h: 0.8,
      fontSize: 24, color: C.accent6, valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENU",
  background: { color: HEX.lt1 },
  margin: [0.5, 0.6, 0.7, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.35, w: CW, h: 0.95,
      fontSize: 30, bold: true, color: C.text2, valign: "middle", margin: 0 }, text: "" } },
    { text: { text: "RAG Analyzer · Projet NLP & IA Générative", options: {
      x: M, y: 6.95, w: 7, h: 0.35, fontSize: 10, color: C.accent3, margin: 0 } } },
  ],
  slideNumber: { x: 12.2, y: 6.95, w: 0.55, h: 0.35, fontSize: 10, color: C.accent3, align: "right" },
});
pres.defineSlideMaster({
  title: "FIN",
  background: { color: HEX.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.45, w: CW, h: 0.95,
      fontSize: 36, bold: true, color: C.background1, valign: "middle", margin: 0 }, text: "" } },
  ],
});

// ------------------------------------------------------------------ helpers
const content = (section, title) => {
  const s = pres.addSlide({ masterName: "CONTENU", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  return s;
};
const box = (s, name, x, y, w, h, fill, extra = {}) =>
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08,
    fill: { color: fill }, line: { color: fill, width: 0 }, objectName: name, ...extra });
const numberDot = (s, n, x, y, fill = C.accent1) => {
  s.addShape(pres.shapes.OVAL, { x, y, w: 0.62, h: 0.62, fill: { color: fill },
    line: { color: fill, width: 0 }, objectName: `Pastille ${n}` });
  s.addText(String(n), { x, y, w: 0.62, h: 0.62, fontSize: 20, bold: true, color: C.background1,
    align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: `Numéro ${n}` });
};
const chartBase = (title) => ({
  showTitle: true, title, titleFontSize: 14, titleColor: HEX.dk1, titleFontFace: "+mn-lt",
  showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 13, dataLabelColor: HEX.dk1,
  dataLabelFontFace: "+mn-lt",
  catAxisLabelFontSize: 13, catAxisLabelColor: HEX.dk1, catAxisLabelFontFace: "+mn-lt",
  valAxisLabelFontSize: 11, valAxisLabelColor: HEX.accent3, valAxisLabelFontFace: "+mn-lt",
  valGridLine: { color: "D5E3E7", size: 0.5 }, catGridLine: { style: "none" },
  catAxisLineShow: false, valAxisLineShow: false,
});
// Right-hand panel: one big number, its label, then short points.
const statPanel = (s, value, label, points, color = C.accent2) => {
  s.addText(value, { x: 8.7, y: 1.6, w: 4.0, h: 1.1, fontSize: 54, bold: true, color,
    fontFace: THEME.headFontFace, margin: 0, isTextBox: true, objectName: "Chiffre clé" });
  s.addText(label, { x: 8.7, y: 2.7, w: 4.0, h: 0.75, fontSize: 16, color: C.text1, margin: 0,
    valign: "top", isTextBox: true, objectName: "Légende du chiffre" });
  s.addText(points.map((p, i) => ({ text: p, options: { bullet: true, breakLine: i < points.length - 1 } })),
    { x: 8.7, y: 3.65, w: 4.0, h: 2.9, fontSize: 15, color: C.text1, paraSpaceAfter: 8,
      valign: "top", margin: 0, isTextBox: true, objectName: "Points clés" });
};

// ================================================================== 1. Titre
pres.addSection({ title: "Introduction" });
let s = pres.addSlide({ masterName: "TITRE", sectionTitle: "Introduction" });
s.addText("RAG Analyzer", { placeholder: "title" });
s.addText("Un assistant documentaire RAG, évalué de bout en bout", { placeholder: "body" });
s.addText("Projet NLP & IA Générative · Rami Ayouni · 3IDSD-SD · ENET'Com Sfax · 2026/2027", {
  x: M, y: 6.3, w: CW, h: 0.45, fontSize: 16, color: C.background1, margin: 0, isTextBox: true,
  objectName: "Auteur et cours" });
s.addNotes("Présentation du projet : un assistant qui répond à des questions sur mes propres documents, et surtout une mesure de chaque technique vue en NLP et en IA Générative.");

// ================================================================== 2. Problème & objectifs
s = content("Introduction", "Pourquoi un RAG, et pourquoi le mesurer ?");
box(s, "Carte problème", M, 1.6, 5.3, 4.95, C.background2);
s.addText("Un LLM seul", { x: M + 0.35, y: 1.85, w: 4.6, h: 0.5, fontSize: 20, bold: true,
  color: C.text2, margin: 0, isTextBox: true, objectName: "Titre problème" });
s.addText([
  { text: "ne connaît pas nos documents privés", options: { bullet: true, breakLine: true } },
  { text: "invente quand il ne sait pas (hallucination)", options: { bullet: true, breakLine: true } },
  { text: "ne cite pas ses sources", options: { bullet: true } },
], { x: M + 0.35, y: 2.45, w: 4.6, h: 1.7, fontSize: 16, color: C.text1, paraSpaceAfter: 8,
  valign: "top", margin: 0, isTextBox: true, objectName: "Liste problème" });
s.addText("RAG : chercher d'abord les bons passages, puis faire répondre le LLM à partir d'eux.", {
  x: M + 0.35, y: 4.55, w: 4.6, h: 1.6, fontSize: 16, italic: true, color: C.accent1, valign: "top",
  margin: 0, isTextBox: true, objectName: "Définition RAG" });
const goals = [
  ["Construire", "Un assistant qui répond en citant ses sources, et qui s'abstient si l'information est absente."],
  ["Mesurer", "Chaque technique du cours, en ne changeant qu'une chose à la fois, sur les mêmes questions."],
  ["Relier les deux cours", "NLP : représentations du texte et métriques. IA Générative : le pipeline RAG."],
];
goals.forEach(([h, d], i) => {
  const y = 1.7 + i * 1.65;
  numberDot(s, i + 1, 6.4, y);
  s.addText(h, { x: 7.25, y: y - 0.02, w: 5.45, h: 0.45, fontSize: 19, bold: true, color: C.text2,
    margin: 0, isTextBox: true, objectName: `Objectif ${i + 1}` });
  s.addText(d, { x: 7.25, y: y + 0.45, w: 5.45, h: 0.95, fontSize: 15, color: C.text1, valign: "top",
    margin: 0, isTextBox: true, objectName: `Objectif ${i + 1} détail` });
});
s.addNotes("Le problème : un LLM ne connaît pas mes documents et hallucine. Le RAG ajoute une étape de recherche. Mes trois objectifs : construire, mesurer chaque technique, et relier les deux cours.");

// ================================================================== 3. Données
s = content("Introduction", "Un corpus réel et un jeu de test écrit à la main");
const stats = [
  ["44", "PDF personnels", "30 en anglais · 14 en français"],
  ["600 k", "mots", "rapports, fiches projet, articles"],
  ["29", "questions de test", "23 avec réponse · 4 sans · 2 de synthèse"],
  ["4", "questions interlangues", "question en français, document en anglais"],
];
stats.forEach(([v, l, d], i) => {
  const x = M + i * 3.11, w = 2.88;
  box(s, `Statistique ${i + 1}`, x, 1.7, w, 3.0, C.background2);
  s.addText(v, { x, y: 1.95, w, h: 1.1, fontSize: 54, bold: true, color: i === 2 ? C.accent2 : C.accent1,
    fontFace: THEME.headFontFace, align: "center", margin: 0, isTextBox: true, objectName: `Valeur ${i + 1}` });
  s.addText(l, { x: x + 0.15, y: 3.1, w: w - 0.3, h: 0.5, fontSize: 18, bold: true, color: C.text2,
    align: "center", margin: 0, isTextBox: true, objectName: `Libellé ${i + 1}` });
  s.addText(d, { x: x + 0.15, y: 3.6, w: w - 0.3, h: 0.9, fontSize: 14, color: C.text1,
    align: "center", valign: "top", margin: 0, isTextBox: true, objectName: `Détail ${i + 1}` });
});
s.addText("Chaque question a une réponse de référence et une citation-preuve copiée du document : un passage retrouvé est « correct » s'il contient cette citation.", {
  x: M, y: 5.15, w: CW, h: 0.9, fontSize: 16, color: C.text1, margin: 0, valign: "top",
  isTextBox: true, objectName: "Principe d'évaluation" });
s.addNotes("Le corpus : 44 PDF réels, bilingues. Le jeu de test : 29 questions écrites à la main, chacune avec une citation-preuve. C'est ce qui permet de mesurer objectivement la recherche, quel que soit le découpage.");

// ================================================================== 4. Architecture
pres.addSection({ title: "Architecture et technologies" });
s = content("Architecture et technologies", "Architecture : indexer une fois, répondre à chaque question");
const arrow = (s, x1, x2, y) => s.addShape(pres.shapes.LINE, { x: x1, y, w: x2 - x1, h: 0,
  line: { color: C.accent3, width: 1.5, endArrowType: "triangle" }, objectName: "Flèche" });
s.addText("Hors ligne · indexation", { x: M, y: 1.5, w: 6, h: 0.4, fontSize: 16, bold: true,
  color: C.accent1, margin: 0, isTextBox: true, objectName: "Ligne hors ligne" });
const off = [["PDF", "44 documents"], ["Markdown", "pymupdf4llm"], ["Chunking", "8 stratégies"],
  ["Double index", "BM25 + vecteurs bge-m3"]];
off.forEach(([h, d], i) => {
  const x = M + i * 3.21, w = 2.5;
  box(s, `Étape hors ligne ${i + 1}`, x, 1.95, w, 1.0, C.background2);
  s.addText([{ text: h, options: { bold: true, breakLine: true, color: C.text2 } }, { text: d, options: { color: C.text1 } }],
    { x, y: 1.95, w, h: 1.0, fontSize: 14, align: "center", valign: "middle", margin: 0.05,
      isTextBox: true, objectName: `Texte hors ligne ${i + 1}` });
  if (i < off.length - 1) arrow(s, x + w + 0.08, x + 3.21 - 0.08, 2.45);
});
s.addText("En ligne · à chaque question", { x: M, y: 3.3, w: 6, h: 0.4, fontSize: 16, bold: true,
  color: C.accent1, margin: 0, isTextBox: true, objectName: "Ligne en ligne" });
const on = [["Question", "FR ou EN"], ["Réécriture", "par le LLM"], ["Recherche", "BM25 + dense"],
  ["Fusion", "RRF des rangs"], ["Reranking", "cross-encoder"], ["Réponse", "LLM, citée [1][2]"]];
on.forEach(([h, d], i) => {
  const x = M + i * 2.086, w = 1.7;
  const hl = i === 4; // reranking: the biggest measured gain
  box(s, `Étape en ligne ${i + 1}`, x, 3.75, w, 1.1, hl ? C.accent2 : C.background2);
  s.addText([{ text: h, options: { bold: true, breakLine: true, color: C.text2 } }, { text: d, options: { color: C.text1 } }],
    { x, y: 3.75, w, h: 1.1, fontSize: 14, align: "center", valign: "middle", margin: 0.05,
      isTextBox: true, objectName: `Texte en ligne ${i + 1}` });
  if (i < on.length - 1) arrow(s, x + w + 0.06, x + 2.086 - 0.06, 4.3);
});
box(s, "Bandeau évaluation", M, 5.3, CW, 1.15, C.text2);
s.addText([
  { text: "Évaluation sur les 29 questions : ", options: { bold: true } },
  { text: "Hit@k et MRR (recherche) · LLM-juge d'une autre famille (réponse) · ROUGE, BLEU, BERTScore (texte)" },
], { x: M + 0.3, y: 5.3, w: CW - 0.6, h: 1.15, fontSize: 16, color: C.background1, valign: "middle",
  margin: 0, isTextBox: true, objectName: "Texte évaluation" });
s.addNotes("Deux phases. Hors ligne : conversion en Markdown, découpage, double index lexical et vectoriel. En ligne : la question est réécrite, cherchée dans les deux index, les rangs sont fusionnés par RRF, puis un cross-encoder relit les meilleurs passages. En orange, l'étape qui apporte le plus. Tout est évalué sur les mêmes 29 questions.");

// ================================================================== 5. Technologies
s = content("Architecture et technologies", "Choix techniques : algorithmes codés, modèles réutilisés");
const tech = [
  ["bge-m3", "Embeddings multilingues FR/EN, 8 192 tokens, exécuté en local"],
  ["BM25 codé à la main", "Retrouve les nombres et noms propres exacts"],
  ["Fusion RRF (k = 60)", "Fusionne les rangs : pas besoin de calibrer les scores"],
  ["bge-reranker-v2-m3", "Cross-encoder : relit question et passage ensemble"],
  ["numpy", "2 400 vecteurs : recherche exacte en 1 ms, pas de base vectorielle"],
  ["gpt-oss-120b (Groq)", "Génération rapide ; juge Qwen d'une autre famille"],
  ["spaCy · NLTK", "Lemmatisation et racinisation en français et en anglais"],
  ["PyTorch", "Word2Vec Skip-gram codé à la main"],
];
tech.forEach(([name, d], i) => {
  const col = i % 4, row = Math.floor(i / 4);
  const x = M + col * 3.08, y = 1.6 + row * 2.3, w = 2.85, h = 2.05;
  box(s, `Carte techno ${i + 1}`, x, y, w, h, C.background2);
  s.addText(name, { x: x + 0.2, y: y + 0.2, w: w - 0.4, h: 0.5, fontSize: 17, bold: true, color: C.accent1,
    margin: 0, isTextBox: true, objectName: `Techno ${i + 1}` });
  s.addText(d, { x: x + 0.2, y: y + 0.75, w: w - 0.4, h: 1.15, fontSize: 14, color: C.text1, valign: "top",
    margin: 0, isTextBox: true, objectName: `Techno ${i + 1} raison` });
});
s.addText("Pas de LangChain : chaque étape est visible, modifiable et mesurable.", {
  x: M, y: 6.25, w: CW, h: 0.45, fontSize: 16, italic: true, color: C.text2, margin: 0,
  isTextBox: true, objectName: "Principe technologique" });
s.addNotes("Principe : les algorithmes du cours sont codés à la main pour pouvoir les mesurer ; les gros modèles pré-entraînés sont réutilisés. bge-m3 car le corpus est bilingue. numpy suffit à cette échelle. Le juge est d'une autre famille que le générateur pour éviter qu'il se favorise.");

// ================================================================== 6. Résultat recherche
pres.addSection({ title: "Résultats IA Générative" });
s = content("Résultats IA Générative", "Recherche : le reranking apporte le plus grand gain");
s.addChart(pres.charts.BAR, [{ name: "MRR", labels: ["Dense", "BM25", "Hybride (RRF)", "Hybride + rerank"],
  values: [0.69, 0.73, 0.75, 0.91] }], {
  x: M, y: 1.55, w: 7.7, h: 5.0, barDir: "col", ...chartBase("MRR, chunking récursif 512, 23 questions"),
  chartColors: [HEX.accent1, HEX.accent1, HEX.accent1, HEX.accent2], dataLabelFormatCode: "0.00",
  valAxisMinVal: 0, valAxisMaxVal: 1, valAxisHidden: true, showLegend: false, barGapWidthPct: 60,
  objectName: "Graphique MRR par recherche" });
statPanel(s, "0,91", "MRR de la meilleure configuration", [
  "Même gain sur les 8 chunkings : +0,10 à +0,17",
  "BM25 et dense se complètent : nombres exacts vs paraphrases",
  "Le chunking sémantique est le moins bon (0,73 avec rerank)",
]);
s.addNotes("MRR : inverse du rang du premier bon passage. La recherche hybride aide un peu, le reranking cross-encoder beaucoup : 0,91. C'est vrai pour tous les découpages testés.");

// ================================================================== 7. Résultat génération
s = content("Résultats IA Générative", "Génération : réécrire la question aide encore");
s.addChart(pres.charts.BAR, [{ name: "Réponses correctes", labels: ["Baseline", "+ chunking structure",
  "+ hybride + rerank", "+ réécriture", "+ multi-requêtes"], values: [17, 19, 19, 20, 20] }], {
  x: M, y: 1.55, w: 7.7, h: 5.0, barDir: "col", ...chartBase("Réponses correctes (sur 23), selon le LLM-juge"),
  chartColors: [HEX.accent3, HEX.accent1, HEX.accent1, HEX.accent2, HEX.accent2], dataLabelFormatCode: "0",
  valAxisMinVal: 0, valAxisMaxVal: 23, valAxisHidden: true, showLegend: false, barGapWidthPct: 60,
  catAxisLabelFontSize: 12, objectName: "Graphique réponses correctes" });
statPanel(s, "4 / 4", "questions sans réponse : le système s'abstient", [
  "Aucune hallucination sur les questions hors corpus",
  "La réécriture coûte un 2e appel au LLM",
  "HyDE et la version agentique : en cours (quota API)",
], C.accent4);
s.addNotes("De 17 à 20 réponses correctes sur 23, en changeant une chose à la fois. Le système refuse correctement de répondre aux 4 questions hors corpus. HyDE et l'agent ne sont pas terminés à cause du quota quotidien de l'API.");

// ================================================================== 8. NLP prétraitement
pres.addSection({ title: "Résultats NLP" });
s = content("Résultats NLP", "Prétraitement : BM25 bat TF-IDF, les mots vides comptent");
s.addChart(pres.charts.BAR, [
  { name: "TF-IDF", labels: ["Brut", "Minuscules + accents", "+ mots vides", "+ racinisation", "Lemmatisation"],
    values: [0.49, 0.53, 0.59, 0.55, 0.50] },
  { name: "BM25", labels: ["Brut", "Minuscules + accents", "+ mots vides", "+ racinisation", "Lemmatisation"],
    values: [0.56, 0.62, 0.71, 0.71, 0.68] },
], { x: M, y: 1.55, w: 7.7, h: 5.0, barDir: "col", ...chartBase("MRR moyen sur 3 chunkings"),
  chartColors: [HEX.accent6, HEX.accent1], dataLabelFormatCode: "0.00", dataLabelFontSize: 11,
  valAxisMinVal: 0, valAxisMaxVal: 0.8, valAxisHidden: true, showLegend: true, legendPos: "t",
  legendFontSize: 13, legendFontFace: "+mn-lt", legendColor: HEX.dk1, catAxisLabelFontSize: 12,
  barGapWidthPct: 50, objectName: "Graphique prétraitement" });
statPanel(s, "+0,09", "de MRR grâce à la suppression des mots vides (BM25)", [
  "TF-IDF codé avec les formules du cours (« le chat mange » : 0,058)",
  "Racinisation > lemmatisation : spaCy lit « allions » comme allier",
  "Vocabulaire : 32 387 → 21 915 mots",
]);
s.addNotes("Chapitre II. Chaque variante ajoute une étape. BM25 bat TF-IDF partout grâce à la saturation du tf et la normalisation par la longueur. Le plus gros gain : les mots vides. La lemmatisation fait moins bien que la racinisation, et spaCy se trompe sur « allions ».");

// ================================================================== 9. NLP embeddings
s = content("Résultats NLP", "Embeddings : BERT brut ne fait pas mieux que le hasard");
s.addChart(pres.charts.BAR, [{ name: "MRR", labels: ["BM25", "Word2Vec (codé main)", "BERT brut [CLS]", "bge-m3"],
  values: [0.73, 0.37, 0.01, 0.69] }], {
  x: M, y: 1.55, w: 7.7, h: 5.0, barDir: "col", ...chartBase("MRR, chunking récursif 512 (hasard ≈ 0,003)"),
  chartColors: [HEX.accent3, HEX.accent1, HEX.accent5, HEX.accent2], dataLabelFormatCode: "0.00",
  valAxisMinVal: 0, valAxisMaxVal: 1, valAxisHidden: true, showLegend: false, barGapWidthPct: 60,
  objectName: "Graphique embeddings" });
statPanel(s, "0,86", "cosinus moyen entre deux textes sans rapport avec BERT brut (anisotropie)", [
  "bge-m3, entraîné par contraste : 0,47",
  "Word2Vec, entraîné en 25 s, bat BERT brut mais ignore le lien FR/EN",
  "Seul bge-m3 réussit les 4 questions interlangues",
], C.accent5);
s.addNotes("Chapitres II et VI. Le vecteur CLS de BERT brut est quasi aléatoire pour la recherche : tous les vecteurs sont dans un cône étroit, cosinus moyen 0,86. Mon Word2Vec, entraîné sur le corpus, fait bien mieux, mais ne relie pas le français et l'anglais. bge-m3 corrige tout cela grâce à l'entraînement contrastif.");

// ================================================================== 10. NLP métriques
s = content("Résultats NLP", "Métriques de génération : c'est le rappel qui compte");
s.addChart(pres.charts.BAR, [{ name: "AUC", labels: ["BLEU-4", "ROUGE-1 F1", "BERTScore F1", "BERTScore rappel",
  "ROUGE-1 rappel"], values: [0.70, 0.71, 0.74, 0.83, 0.89] }], {
  x: M, y: 1.55, w: 7.7, h: 5.0, barDir: "bar", ...chartBase("Accord avec le LLM-juge (AUC, 127 réponses)"),
  chartColors: [HEX.accent3, HEX.accent3, HEX.accent3, HEX.accent1, HEX.accent2], dataLabelFormatCode: "0.00",
  valAxisMinVal: 0.5, valAxisMaxVal: 1, valAxisHidden: true, showLegend: false, barGapWidthPct: 50,
  objectName: "Graphique métriques" });
statPanel(s, "0,89", "AUC de ROUGE-1 rappel, la métrique la plus fiable", [
  "Réponses de 20 mots, références de 10 : la précision pénalise des mots justes",
  "BERTScore n'apporte rien ici : les faits clés sont des nombres",
  "Bon pour comparer des systèmes, pas pour noter une réponse",
]);
s.addNotes("Chapitre VI. BLEU, ROUGE et BERTScore codés à la main, comparés au juge. AUC : capacité à séparer réponses correctes et fausses, 0,5 = hasard. Les métriques de rappel gagnent, parce que nos réponses sont plus longues que les références.");

// ================================================================== 11. Démo
pres.addSection({ title: "Démonstration et conclusion" });
s = content("Démonstration et conclusion", "Démonstration");
const demo = [
  ["Question en français, document en anglais", "python -m rag_analyzer.compare q14",
    "BM25 classe la preuve 4e, dense 5e, hybride + rerank 1re"],
  ["Une question posée en direct", "python -m rag_analyzer.ask \"…\"",
    "requête réécrite, passages et scores, réponse citée [1][2]"],
  ["Une question hors corpus", "python -m rag_analyzer.ask \"…\"",
    "le système répond qu'il ne peut pas répondre, sans inventer"],
];
demo.forEach(([h, cmd, d], i) => {
  const y = 1.65 + i * 1.6;
  numberDot(s, i + 1, M, y + 0.1);
  s.addText(h, { x: M + 0.9, y, w: 11.2, h: 0.45, fontSize: 19, bold: true, color: C.text2,
    margin: 0, isTextBox: true, objectName: `Démo ${i + 1}` });
  box(s, `Commande ${i + 1}`, M + 0.9, y + 0.5, 5.4, 0.5, C.background2);
  s.addText(cmd, { x: M + 1.05, y: y + 0.5, w: 5.2, h: 0.5, fontSize: 14, fontFace: "Courier New",
    color: C.text1, valign: "middle", margin: 0, isTextBox: true, objectName: `Commande ${i + 1} texte` });
  s.addText(d, { x: M + 6.55, y: y + 0.5, w: 4.95, h: 0.5, fontSize: 15, color: C.text1, valign: "middle",
    margin: 0, isTextBox: true, objectName: `Démo ${i + 1} résultat` });
});
s.addNotes("Trois démonstrations : la comparaison des méthodes de recherche sur q14, une question posée en direct par le public, et une question hors corpus pour montrer l'abstention.");

// ================================================================== 12. Conclusion
s = pres.addSlide({ masterName: "FIN", sectionTitle: "Démonstration et conclusion" });
s.addText("Conclusion", { placeholder: "title" });
const fin = [["0,91", "MRR de recherche"], ["20 / 23", "réponses correctes"], ["0", "hallucination hors corpus"]];
fin.forEach(([v, l], i) => {
  const x = M + i * 4.1, w = 3.9;
  s.addText(v, { x, y: 1.6, w, h: 1.1, fontSize: 54, bold: true, color: C.accent2,
    fontFace: THEME.headFontFace, margin: 0, isTextBox: true, objectName: `Résultat final ${i + 1}` });
  s.addText(l, { x, y: 2.7, w, h: 0.5, fontSize: 18, color: C.background1, margin: 0,
    isTextBox: true, objectName: `Libellé final ${i + 1}` });
});
s.addText([
  { text: "Meilleur pipeline : ", options: { bold: true } },
  { text: "chunking qui respecte le texte (récursif ou par titres), BM25 + bge-m3 fusionnés par RRF, reranking, réécriture de la question.", options: { breakLine: true } },
  { text: "Limites : ", options: { bold: true } },
  { text: "23 questions seulement · juge non validé par un humain · HyDE et agent à terminer." },
], { x: M, y: 3.6, w: CW, h: 1.4, fontSize: 17, color: C.background1, paraSpaceAfter: 10, valign: "top",
  margin: 0, isTextBox: true, objectName: "Bilan et limites" });
s.addText("Merci · Questions ?", { x: M, y: 5.6, w: CW, h: 0.9, fontSize: 36, bold: true, color: C.accent6,
  fontFace: THEME.headFontFace, margin: 0, isTextBox: true, objectName: "Merci" });
s.addNotes("Bilan : la qualité de la réponse dépend surtout de la recherche ; lexical et dense sont complémentaires. Limites honnêtes : peu de questions, juge non validé par un humain, deux variantes à terminer.");

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("written", OUT);
})();
