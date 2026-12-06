"""Build the results page: template + narrative + data -> one self-contained HTML file.

    python -m rag_analyzer.build_report <output.html>
"""

import json
import sys
from pathlib import Path

from .run import RESULTS

HERE = Path(__file__).parent

STORY = """
<section id="story" class="stack">
  <span class="eyebrow">The simple version</span>
  <h2>The whole experiment as a story</h2>
  <div class="eli5">
    <p>Imagine a robot that has to answer questions about <b>44 books</b>. The robot is smart, but it cannot read all 44 books every time.
    So for each question, helpers find a few useful pages and put them in a <b>small backpack</b>. The robot reads only what is in the backpack, then answers.</p>
    <p>We tried many ways of doing that, and checked which way got the right page into the backpack most often.</p>
  </div>
  <div class="glossary">
    <div><b>The books</b><span>44 PDFs about the projects: water salinity, biochar, textile waste and more.</span></div>
    <div><b>Cutting into cards</b><span>Books are too big, so we cut them into small cards. This is <i>chunking</i>. There are many ways to cut.</span></div>
    <div><b>The backpack</b><span>It holds about 2,000 words. If the right card does not fit, the robot never sees it.</span></div>
    <div><b>The word-matching helper</b><span>Finds cards with the <i>exact same words</i> as the question. This is <i>BM25</i>.</span></div>
    <div><b>The meaning helper</b><span>Finds cards that <i>mean</i> the same thing, even in another language. This is <i>dense search</i>.</span></div>
    <div><b>The careful teacher</b><span>Slowly reads the best 30 cards together with the question and puts them in the right order. This is the <i>reranker</i>.</span></div>
    <div><b>The robot</b><span>Reads the backpack and answers. If the answer is not in the backpack, it says &ldquo;I don't know&rdquo;.</span></div>
    <div><b>The grader</b><span>A second robot compares the answer with the answer key and gives a grade.</span></div>
  </div>
  <div class="eli5">
    <p><b>What we learned, in one breath:</b> cut the books along their chapters, write the chapter name on every card, and let the careful teacher
    sort the cards. Then the right card gets into the backpack almost every time. When it does, the robot almost always answers correctly.
    When it does not, the robot honestly says &ldquo;I don't know&rdquo; instead of making things up.</p>
  </div>
</section>"""

PIPELINE = """
<section id="pipeline">
  <span class="eyebrow">The setup</span>
  <h2>What one question goes through</h2>
  <div class="eli5"><p><b>Simply put:</b> question in &rarr; helpers pick cards &rarr; cards go in the backpack &rarr; robot reads the backpack and answers &rarr; grader checks the answer.</p>
  <p>To know if the helpers did well, every question comes with a little sentence copied from the right page. If a card in the backpack contains that sentence, it counts as a hit.</p></div>
  <details class="grown"><summary>The detailed version</summary>
  <div class="prose stack">
    <p>Each of the 44 PDFs was converted to Markdown, then cut into chunks by one of the chunkers. Each chunk was embedded with
    <code>bge-m3</code> on the local GPU and indexed for BM25. For a question, a retriever ranks every chunk. Then the ranked chunks
    are packed into a fixed <b>2,000-token context</b>, and <code>gpt-oss-120b</code> answers from that context only, citing passages.
    A second model, <code>qwen3.8-27b</code>, grades the answer against the reference answer in <code>questions.yaml</code>.</p>
  </div>
  <div class="well scroll"><pre class="mermaid">
flowchart LR
  A[44 PDFs] --> B[Markdown]
  B --> C[Chunker]
  C --> D[Chunks]
  D --> E[bge-m3 vectors]
  D --> F[BM25 index]
  Q[Question] --> R[Retriever: dense, BM25, hybrid, + rerank]
  E --> R
  F --> R
  R --> P[Pack ranked chunks into 2,000 tokens]
  P --> L[LLM answers with citations]
  L --> J[Judge vs reference answer]
  </pre></div>
  <div class="callout prose"><p><b>How a hit is scored.</b> Each answerable question has a short evidence quote copied from its document.
  A retrieved chunk is a hit if it contains that quote, ignoring case, accents, Markdown and spacing. The same rule applies to every
  chunker. The key metric is the <b>budget hit</b>: did the evidence end up inside the 2,000 tokens the LLM actually reads?
  23 questions have evidence, so one question moves any percentage by 4.3 points.</p></div>
  </details>
</section>"""

CHUNKING = """
<div class="eli5"><p><b>Simply put:</b> before the helpers can search, the books are cut into cards. How you cut matters a lot.</p>
<p>If the cards are <b>tiny</b>, a card might say &ldquo;2 meters deep&rdquo; but not <i>what</i> is 2 meters deep, so nobody can tell it is the right card.
If the cards are <b>huge</b>, only two fit in the backpack, and the right one is often left behind.</p>
<p>The best way was to <b>cut along the chapters</b> and write the chapter name at the top of each card, like a label on a box.
Then even a card that never says the project's name still carries it in its label. With that, the right card was in the top 5 for every question
and got into the backpack 96 times out of 100.</p>
<p>In the chart, the <b style="color:var(--accent)">blue dot</b> means &ldquo;the helpers found the right card near the top&rdquo;,
and the <b style="color:var(--hit)">green dot</b> means &ldquo;the right card actually got into the backpack&rdquo;. The green dot is the one that counts.</p></div>
<details class="grown"><summary>The detailed version</summary>
<div class="prose stack">
  <p>All rows use the same dense retriever, so only the chunking changes. The two dots on each row tell different stories.
  The blue dot is ranking: is the evidence in the top 5? The green dot is delivery: does the evidence fit in the 2,000 tokens the LLM reads?</p>
  <ul class="findings">
    <li><b>Bigger chunks rank better but deliver worse.</b> 1024-token chunks find the evidence in the top 5 for 96% of questions,
    but only two of them fit in the context, so the evidence reaches the LLM 61% of the time. With 256-token chunks it is the reverse.</li>
    <li><b>Natural boundaries beat token counts.</b> Recursive splitting at about the same size as <code>fixed_512</code> raises the budget hit from 74% to 91%.
    Facts stop being cut mid-sentence.</li>
    <li><b>Structure-aware chunking wins: 100% hit@5 and 96% budget hit.</b> Each chunk is one section, prefixed with its breadcrumb
    (<code>document › section › subsection</code>). A chunk that says "80 TND per cow" without naming CoBiotic still matches a CoBiotic question through its header.</li>
    <li><b>Semantic chunking was the weakest and the least stable.</b> It cut two evidence quotes in half (last column).
    After a one-character fix to the sentence splitter, all boundaries shifted and hit@5 fell from 74% to 65%, because different questions broke.</li>
    <li><b>Parent-child searches small and answers big.</b> 135-token children rank precisely (100% hit@5), and the LLM gets their about 670-token parents.
    Fewer parents fit in the budget, so delivery is 87%.</li>
  </ul>
</div></details>
"""

RETRIEVAL = """
<div class="eli5"><p><b>Simply put:</b> we tried four ways of picking cards.</p>
<p>The <b>word-matching helper</b> is great with names and numbers like &ldquo;Salem Elfarji&rdquo; or &ldquo;26,000&rdquo;. But if you ask in French and the card is in English, it finds nothing.</p>
<p>The <b>meaning helper</b> understands both languages, but it gets confused when many cards look almost the same.</p>
<p>Letting the two helpers <b>vote</b> sounded smart, but it did not always help. A card that only one helper liked lost the vote, even when it was the right one.</p>
<p>The <b>careful teacher</b> helped every time. It is slower, so it only reads the best 30 cards, but it puts the right card first much more often.</p>
<p>Each box in the table is one combination of how the books were cut (rows) and who picked the cards (columns). Greener means the right card got into the backpack more often. Click a box to see the actual cards.</p></div>
<details class="grown"><summary>The detailed version</summary>
<div class="prose stack">
  <ul class="findings">
    <li><b>BM25 alone is a strong baseline on this corpus.</b> Names, codes and numbers ("Salem Elfarji", "HDPE", "26,000") are exact terms.
    It cannot link a French question to an English passage when no words overlap: every BM25 run misses q16.</li>
    <li><b>Hybrid with plain RRF gave mixed results.</b> It helped <code>fixed_512</code> and <code>fixed_1024</code> and hurt <code>fixed_256</code> and structure.
    Fusion rewards chunks that both retrievers rank, so a chunk found by only one of them, like a cross-lingual match, gets pushed down (see q16 below).</li>
    <li><b>The cross-encoder reranker is the biggest single gain.</b> It raises MRR on every chunker, by 0.06 to 0.25,
    and puts the evidence first for 70–78% of questions on <code>fixed_512</code>, recursive, structure and parent-child. On top of recursive, structure or parent-child chunking it reaches a 96% budget hit.</li>
    <li><b>Reranking rescues weak chunkers the most.</b> Sentence-window hit@5 goes from 65–70% to 87% because the reranker scores the surrounding window, not the lone sentence.</li>
  </ul>
</div></details>
"""

CASES = [
    ("q16", "structure+hybrid", "French question, English document",
     "“Quel pourcentage des vêtements usagés de l'UE est recyclé ?” The answer is in an English EU briefing: “only 1 % are recycled into new clothes”.",
     "Dense retrieval works across languages and ranks the evidence 3rd. BM25 finds no shared words and ranks French textile documents instead. "
     "RRF then gives the evidence chunk only 1/63, while French chunks ranked middling by both retrievers get about 1/75 + 1/61. "
     "The evidence falls out of hybrid's top 30, so the reranker never sees it. Fix: rerank the union of each retriever's own top results, or weight RRF.",
     "dense #3 → hybrid: not in top 20"),
    ("q19", "structure+hybrid_rerank", "Twenty identical-looking table pages",
     "“Quel établissement … traite 60 000 tonnes par an ?” The answer is one table row: “Salem Elfarji | … | 60000 | Sousse”.",
     "Every page of this document repeats the same header, so dense scores are tied: 0.516, 0.513, 0.510. The right page lands 3rd and does not fit the budget. "
     "The cross-encoder reads the question and the row together, matches “60 000” and “Sousse”, and moves it to 1st with a score of 0.91. "
     "This was the only question where reranking turned an abstention into a correct answer.",
     "dense #3 (outside budget) → rerank #1"),
    ("q04", "fixed_512+dense", "Ranked, but cut by the token budget",
     "“How many cattle and farmers are there in the Sfax region?” The evidence is “more than 26,000 cattle are raised by nearly 2,900 farmers”.",
     "In the baseline, the evidence chunk is ranked 4th, but the first three 512-token chunks already fill the 2,000-token context. "
     "The LLM never sees it and correctly says it cannot answer. Structure chunking ranks the CoBiotic section 2nd, inside the budget, and the answer becomes correct.",
     "fixed_512: #4 (cut) → structure: #2"),
    ("q18", "semantic_v1+dense", "A chunker that cut the fact in half",
     "“Quel est l'investissement total du projet de recyclage …?” The evidence is “Investissement Total : 10 MDT”.",
     "The first semantic chunker split sentences at colons, so the topic-shift detector saw “Investissement Total :” and “10 MDT …” as separate sentences "
     "and put a boundary between them. No chunk contains the whole fact, so no retriever can find it. Semantic chunks have no overlap to soften such cuts.",
     "evidence unreachable in semantic_v1"),
    ("q06", "fixed_256+bm25", "Broken accents from PDF extraction",
     "“Quelle est la surface spécifique du biochar BIO50 ?” The PDF text layer reads “Surface spe cifique 386 m²/g”.",
     "BM25 turns the query into the token “specifique”, but the document only contains “spe” and “cifique”, so the strongest term never matches. "
     "With 256-token chunks BM25 still reaches the right document through “biochar” and “BIO50”, but ranks the evidence 9th, outside the budget. "
     "Dense ranks it 4th, inside. Larger chunks hide the problem because they contain enough other matching words. "
     "Extraction quality sets a ceiling for every later technique.",
     "fixed_256: BM25 #9 vs dense #4"),
    ("q14", "fixed_256+dense", "Small chunks lose their context",
     "“À quelle profondeur la nappe devrait-elle se situer …?” The evidence is “optimal level of this water table located at 2 meters of depth”.",
     "With 256-token chunks, the conclusion sentence sits in a short chunk without the paper's title or topic, and ranks 15th. "
     "Structure chunks carry the paper title and section name in their header and rank it 3rd. The reranker puts it 1st.",
     "fixed_256: #15 → structure: #3 → rerank: #1"),
]

GENERATION = """
<div class="eli5"><p><b>Simply put:</b> now the robot really answers, and a second robot grades it.</p>
<p>When the right card was in the backpack, the robot answered correctly. When it was not, the robot said &ldquo;I don't know&rdquo; instead of guessing.
That is good manners for a robot. It also means every mistake comes from the helpers, not from the robot.</p>
<p>The grader is a bit picky and not always fair. It sometimes gave &ldquo;correct&rdquo; to an answer and &ldquo;half right&rdquo; to almost the same answer elsewhere,
so small differences in the table don't mean much.</p>
<p>Four fancier methods are still running. The free service only lets the robot read so much per day, so they need about two more days.</p></div>
<details class="grown"><summary>The detailed version</summary>
<div class="prose stack">
  <ul class="findings">
    <li><b>Better retrieval became better answers.</b> Moving from <code>fixed_512</code> to structure chunks fixed q04, q16, q23 and the q29 synthesis
    (from 0% to 79% of rubric points). Adding hybrid + rerank fixed q19. Every fix traces back to the evidence entering the context.</li>
    <li><b>The model abstains instead of guessing.</b> When the evidence was missing, <code>gpt-oss-120b</code> said “I cannot answer from the documents”
    and did not invent a number. All four unanswerable questions were handled in every configuration. Missed questions show up as abstentions, not hallucinations.</li>
    <li><b>Abstaining is all or nothing.</b> On q23 the baseline found one of the two facts and still refused the whole question.</li>
    <li><b>The judge is noisy at the edges.</b> Near-identical answers to q03, q10 and q11 were graded “correct” in one configuration and “partial” in another,
    depending on whether a secondary detail was included. Read differences of one or two “partial” labels as noise.</li>
  </ul>
  <p class="callout"><b>Still running:</b> rewrite, multi-query, HyDE and agentic. They need about 370k more tokens, and Groq's free tier allows about 200k per day for
  <code>gpt-oss-120b</code>, so they finish over the next two days. They appear in this table and in the explorer when done.</p>
</div></details>
"""

CAVEATS = """
<section id="caveats" class="stack">
  <span class="eyebrow">Read with care</span>
  <h2>Limits of these numbers</h2>
  <div class="eli5"><p><b>Simply put:</b> we only asked 23 questions with a known answer. With so few, getting one more right changes the score by about 4 points,
  so small differences could just be luck. These lessons are about <i>these</i> books. Other books might behave differently.</p></div>
  <ul class="findings">
    <li>23 evidence questions: one question is 4.3 points. Gaps under about 10 points could flip with a different question set.</li>
    <li>One run per configuration, at temperature 0, with one judge model. The judge's “partial” labels are inconsistent, as shown above.</li>
    <li>Token counts use the <code>cl100k</code> tokenizer as a common ruler. They are within about 15% of the models' own tokenizers.</li>
    <li>The 2,000-token budget favours mid-size chunks. A larger budget would narrow the gap for 1024-token chunks.</li>
    <li>The corpus is specific: short pitch documents next to long scientific papers, half French and half English, with some broken PDF text.
    The lessons on cross-lingual retrieval and table pages carry over; the exact percentages do not.</li>
  </ul>
</section>"""



CASE_ELI5 = {
    "q16": "You asked in French, but the answer was written in English. The meaning helper found it. The word-matching helper did not, because no words were the same. When they voted, the right card lost.",
    "q19": "Twenty pages of the same table looked like twins. The meaning helper could not tell them apart. The careful teacher read the row with &ldquo;60 000&rdquo; and &ldquo;Sousse&rdquo; and picked the right twin.",
    "q04": "The right card was found 4th, but the backpack was already full with the first three big cards. So the robot said &ldquo;I don't know&rdquo;. With chapter cards it came 2nd and fit.",
    "q18": "The scissors cut right through the middle of the fact: &ldquo;Total investment:&rdquo; on one card, &ldquo;10 MDT&rdquo; on the next. Half a fact cannot answer the question.",
    "q06": "The PDF lost some letters: &ldquo;spécifique&rdquo; became &ldquo;spe cifique&rdquo;. The word-matching helper looked for the whole word and did not find it.",
    "q14": "A tiny card said &ldquo;2 meters deep&rdquo; but not what was 2 meters deep. With the chapter name on the card, the helpers knew it was about palm trees in that oasis.",
}

def case_html(qid, cfg, title, q, why, tag):
    return (f'<article class="case"><span class="q">{qid} · {tag}</span><h3>{title}</h3>'
            f'<p class="eli5-line"><b>Simply put:</b> {CASE_ELI5[qid]}</p>'
            f'<blockquote>{q}</blockquote><details class="grown"><summary>The detailed version</summary><p>{why}</p></details>'
            f'<button type="button" data-open="{qid}|{cfg}">Open {qid} in the explorer</button></article>')


def main(out: str):
    html = (HERE / "report_template.html").read_text(encoding="utf-8")
    data = (RESULTS / "report_data.json").read_text(encoding="utf-8")
    # The corpus contains U+FFFD left by PDF extraction; write it as a JSON escape.
    data = data.replace("�", "\\ufffd")
    html = (html.replace("<!--NARRATIVE_PIPELINE-->", STORY + PIPELINE)
                .replace("<!--NARRATIVE_CHUNKING-->", CHUNKING)
                .replace("<!--NARRATIVE_RETRIEVAL-->", RETRIEVAL)
                .replace("<!--CASES-->", "".join(case_html(*c) for c in CASES))
                .replace("<!--NARRATIVE_GENERATION-->", GENERATION)
                .replace("<!--NARRATIVE_CAVEATS-->", CAVEATS)
                .replace("__DATA__", data.replace("</", "<\\/")))
    Path(out).write_text(html, encoding="utf-8")
    print(out, f"{len(html) / 1e6:.2f} MB")


if __name__ == "__main__":
    main(sys.argv[1])
