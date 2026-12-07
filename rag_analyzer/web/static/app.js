// RAG Analyzer demo page. All text from documents and from the LLM is inserted
// with textContent (never innerHTML), so it can't inject markup into the page.
"use strict";

const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text;
  return n;
};

const STAGES = {
  rewrite: "Réécriture de la question",
  retrieve: "Recherche",
  answer: "Réponse du LLM",
  hypothetical_doc: "Passage hypothétique (HyDE)",
  generate_queries: "Variantes de la question",
};
const stageName = (s) => STAGES[s] || s.replace(/^retrieve_(\d+)$/, "Recherche $1").replace(/^decide_(\d+)$/, "Décision de l'agent $1");
const ordinal = (n) => (n === 1 ? "1re" : `${n}e`);

let presets = [];

async function api(path, body) {
  const res = await fetch(path, body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = typeof data.detail === "string" ? data.detail : `Erreur ${res.status} du serveur.`;
    throw new Error(detail);
  }
  return data;
}

function fillSelect(select, values, selected, labels = {}) {
  for (const v of values) {
    const o = el("option", "", labels[v] || v);
    o.value = v;
    if (v === selected) o.selected = true;
    select.append(o);
  }
}

// ---------------------------------------------------------------- setup
async function init() {
  const [opts, qs] = await Promise.all([api("/api/options"), api("/api/presets")]);
  presets = qs;
  fillSelect($("pipeline"), opts.pipelines, "rewrite",
    { naive: "naïf", rewrite: "réécriture", multiquery: "multi-requêtes", hyde: "HyDE", agentic: "agentique" });
  fillSelect($("chunker"), opts.chunkers, "structure");
  fillSelect($("retriever"), opts.retrievers, "hybrid_rerank",
    { hybrid_rerank: "hybride + rerank", hybrid: "hybride (RRF)", dense: "dense (bge-m3)", bm25: "BM25" });
  for (const q of qs) {
    const o = el("option", "", `${q.id} · ${q.question}`);
    o.value = q.id;
    $("preset").append(o);
  }
  $("preset").addEventListener("change", onPreset);
  $("question").addEventListener("input", () => { if ($("preset").value) { $("preset").value = ""; showReference(null); } });
  $("btn-compare").addEventListener("click", runCompare);
  $("btn-ask").addEventListener("click", runAsk);
  $("question").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) runAsk(); });

  const st = await api("/api/status");
  setStatus(st.gpu ? `GPU : ${st.gpu} · chargement des modèles…` : "Pas de GPU détecté : tout tournera sur le CPU (lent).", st.gpu ? "" : "warn");
  try {
    await api("/api/warmup", {});
    setStatus(st.gpu ? `GPU : ${st.gpu} · modèles prêts` : "Modèles prêts sur le CPU (lent)", st.gpu ? "ok" : "warn");
  } catch (e) {
    setStatus(`Chargement des modèles impossible : ${e.message}`, "warn");
  }
}

function setStatus(text, cls) {
  $("status").textContent = text;
  $("status").className = `status ${cls || ""}`;
}

function onPreset() {
  const q = presets.find((p) => p.id === $("preset").value);
  if (!q) { showReference(null); return; }
  $("question").value = q.question;
  showReference(q);
}

function showReference(q) {
  const ref = $("reference");
  ref.replaceChildren();
  if (!q || !q.answer) { ref.hidden = true; return; }
  ref.append(el("strong", "", "Réponse de référence : "), document.createTextNode(q.answer));
  ref.hidden = false;
}

function currentQuestion() {
  const question = $("question").value.trim();
  if (question.length < 3) {
    showError("Tapez une question d'au moins 3 caractères, ou choisissez-en une dans le jeu de test.");
    return null;
  }
  return { question, qid: $("preset").value || null };
}

function setBusy(on, text) {
  $("btn-compare").disabled = on;
  $("btn-ask").disabled = on;
  if (on) $("results").replaceChildren(el("p", "busy", text));
}

function showError(msg) {
  $("results").replaceChildren(el("p", "error", msg));
}

// ---------------------------------------------------------------- passages
// Segments come from the server: [{t, hl}] where hl is null, "proof" (the evidence
// quote) or "term" (a word of the question). Highlights are <mark> elements; the
// text itself is always inserted with textContent.
function fillSegments(target, segs, cutBefore, cutAfter) {
  target.replaceChildren();
  if (cutBefore) target.append(el("span", "cut", "… "));
  for (const s of segs) target.append(s.hl ? el("mark", s.hl, s.t) : document.createTextNode(s.t));
  if (cutAfter) target.append(el("span", "cut", " …"));
}

function legend(withProof) {
  const p = el("p", "legend");
  if (withProof) p.append(el("mark", "proof", "En orange"), document.createTextNode(" : la phrase qui contient la réponse attendue. "));
  p.append(el("mark", "term", "En bleu"), document.createTextNode(" : les mots de la question retrouvés dans le passage."));
  return p;
}

function passageNode(p, label) {
  const node = $("tpl-passage").content.firstElementChild.cloneNode(true);
  node.querySelector(".num").textContent = label;
  const src = node.querySelector(".src");
  src.textContent = p.title;
  src.title = p.source; // full path on hover
  node.querySelector(".page").textContent = `p. ${p.page}`;
  node.querySelector(".folder").textContent = p.folder;
  const trail = node.querySelector(".trail");
  trail.title = p.why;
  for (const b of p.badges) {
    const chip = el("span", `chip chip-${b.kind}`);
    chip.append(el("span", "chip-label", b.label), el("b", "", b.value));
    trail.append(chip);
  }
  const text = node.querySelector(".text");
  fillSegments(text, p.snippet, p.cut_before, p.cut_after);
  if (p.evidence) {
    node.classList.add("is-evidence");
    node.querySelector(".badge").hidden = false;
  }
  if (p.cut_before || p.cut_after) {
    const more = node.querySelector(".more");
    more.hidden = false;
    more.addEventListener("click", () => {
      const open = node.classList.toggle("open");
      if (open) fillSegments(text, p.full, false, false);
      else fillSegments(text, p.snippet, p.cut_before, p.cut_after);
      more.textContent = open ? "Réduire" : "Afficher tout le passage";
    });
  }
  return node;
}

// ---------------------------------------------------------------- compare
async function runCompare() {
  const q = currentQuestion();
  if (!q) return;
  setBusy(true, "Recherche dans les trois index…");
  try {
    const data = await api("/api/compare", { ...q, chunker: "recursive_512", k: 5 });
    const wrap = el("div");
    wrap.append(el("h2", "", "Où chaque méthode classe les passages (découpage récursif 512)"));
    wrap.append(legend(data.has_evidence));
    const grid = el("div", "compare");
    for (const col of data.columns) {
      const c = el("section", "column");
      const head = el("div", "column-head");
      head.append(el("h3", "", col.label));
      if (data.has_evidence) {
        const r = el("div", `rank ${col.evidence_rank ? "hit" : "miss"}`);
        r.append(el("b", "", col.evidence_rank ? ordinal(col.evidence_rank) : "absente"),
                 el("span", "", col.evidence_rank ? "rang de la preuve" : "preuve hors du top 20"));
        head.append(r);
      }
      c.append(head);
      for (const p of col.passages) c.append(passageNode(p, `#${p.rank}`));
      grid.append(c);
    }
    wrap.append(grid);
    if (!data.has_evidence) {
      wrap.append(el("p", "answer-note", "Question libre : pas de citation-preuve connue, donc pas de rang de preuve à afficher."));
    }
    $("results").replaceChildren(wrap);
  } catch (e) {
    showError(e.message);
  } finally {
    setBusy(false);
  }
}

// ---------------------------------------------------------------- ask
// Splits the answer into text, **bold** runs and citation markers ([1], [2][3], 【1†L1-L9】).
function renderAnswer(container, answer, passageCount) {
  const re = /(\*\*[^*]+\*\*|【[^】]*】|(?:\[\d+\])+)/g;
  let last = 0;
  for (const m of answer.matchAll(re)) {
    container.append(document.createTextNode(answer.slice(last, m.index)));
    const tok = m[0];
    if (tok.startsWith("**")) {
      container.append(el("strong", "", tok.slice(2, -2)));
    } else {
      for (const n of (tok.match(/\d+/g) || []).slice(0, tok.startsWith("【") ? 1 : undefined)) {
        const i = Number(n);
        if (i >= 1 && i <= passageCount) container.append(citeButton(i));
      }
    }
    last = m.index + tok.length;
  }
  container.append(document.createTextNode(answer.slice(last)));
}

function citeButton(i) {
  const b = el("button", "cite", String(i));
  b.type = "button";
  b.setAttribute("aria-label", `Voir le passage ${i}`);
  b.addEventListener("click", () => {
    const target = document.getElementById(`passage-${i}`);
    if (!target) return;
    target.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "center" });
    target.classList.remove("flash");
    void target.offsetWidth; // restart the animation
    target.classList.add("flash");
  });
  return b;
}

async function runAsk() {
  const q = currentQuestion();
  if (!q) return;
  setBusy(true, "Le pipeline travaille : réécriture, recherche, reranking, puis réponse du LLM…");
  try {
    const data = await api("/api/ask", {
      ...q, pipeline: $("pipeline").value, chunker: $("chunker").value, retriever: $("retriever").value,
    });
    const layout = el("div", "answer-layout");

    const left = el("section");
    left.append(el("h2", "", "Réponse"));
    const ans = el("div", `answer${data.abstained ? " abstained" : ""}`);
    if (data.abstained) {
      // The prompt asks for one fixed English sentence (the experiments detect it), so the
      // page says it in French and shows the model's exact words underneath.
      ans.append(el("span", "abstain-tag", "Abstention"),
                 document.createTextNode("Les documents ne contiennent pas cette information : le système ne répond pas."));
    } else {
      renderAnswer(ans, data.answer, data.passages.length);
    }
    left.append(ans);
    if (data.abstained) left.append(el("p", "answer-note", `Réponse exacte du modèle : « ${data.answer} »`));
    if (data.reference) {
      const ref = el("p", "answer-note");
      ref.append(el("strong", "", "Référence : "), document.createTextNode(data.reference));
      left.append(ref);
    }
    left.append(el("h2", "", "Étapes du pipeline"));
    const steps = el("ol", "steps");
    for (const s of data.steps) {
      const li = el("li");
      li.append(el("span", "stage", stageName(s.stage)));
      li.append(el("span", "meta", s.kind === "search" ? `${s.ms} ms` : `${s.seconds} s · ${s.tokens_in} tokens lus`));
      if (s.kind === "search" || s.stage !== "answer") li.append(el("span", "query", s.text));
      steps.append(li);
    }
    left.append(steps);
    left.append(el("p", "stats", `${data.llm_calls} appel(s) au LLM · ${data.tokens_in} tokens envoyés · ${data.tokens_out} tokens générés`));

    const right = el("section");
    right.append(el("h2", "", `Passages envoyés au LLM (${data.passages.length})`));
    right.append(legend(data.has_evidence));
    data.passages.forEach((p, i) => {
      const node = passageNode(p, `[${i + 1}]`);
      node.id = `passage-${i + 1}`;
      right.append(node);
    });

    layout.append(left, right);
    $("results").replaceChildren(layout);
  } catch (e) {
    showError(e.message);
  } finally {
    setBusy(false);
  }
}

init().catch((e) => setStatus(`Le serveur ne répond pas : ${e.message}`, "warn"));
