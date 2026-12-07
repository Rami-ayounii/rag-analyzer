// Records the web demo as an MP4 with French captions, for the "Démonstration" slide.
//
//   1. python -m rag_analyzer.web            (server on http://127.0.0.1:8000)
//   2. node presentation/record_demo.js      (needs playwright-core and ffmpeg-static)
//
// Drives Microsoft Edge (installed with Windows, so no browser download) and records
// it with the browser's own screencast (a frame each time the page repaints), then
// assembles the frames with their real timings into presentation/assets/demo.mp4
// (H.264, plays in PowerPoint).
const fs = require("fs");
const path = require("path");
const { execFileSync } = require("child_process");
const { chromium } = require("playwright-core");
const ffmpeg = require("ffmpeg-static");

const URL = "http://127.0.0.1:8000";
const OUT = path.join(__dirname, "assets", "demo.mp4");
const FRAMES = path.join(require("os").tmpdir(), "rag_demo_frames");

// Captions and title cards drawn on top of the page, in the deck's colours.
const OVERLAY_CSS = `
#demo-cap { position: fixed; left: 50%; bottom: 44px; transform: translateX(-50%); z-index: 99999;
  max-width: 1500px; padding: 22px 36px; border-radius: 22px; background: rgba(48,48,48,.94);
  color: #fff; font: 600 30px/1.35 "Segoe UI", system-ui, sans-serif; text-align: center;
  box-shadow: 0 10px 40px rgba(0,0,0,.35); opacity: 0; transition: opacity .35s; }
#demo-cap.on { opacity: 1; }
#demo-cap b { color: #A0CEFD; font-weight: 700; margin-right: 10px; }
#demo-card { position: fixed; inset: 0; z-index: 100000; display: flex; flex-direction: column;
  justify-content: center; padding: 0 160px; background: #424242; color: #fff;
  font-family: "Segoe UI", system-ui, sans-serif; opacity: 0; transition: opacity .5s; pointer-events: none; }
#demo-card.on { opacity: 1; }
#demo-card h1 { font-size: 120px; font-weight: 800; margin: 0 0 18px; letter-spacing: -2px; }
#demo-card p { font-size: 40px; font-weight: 300; margin: 0; color: #D0D7DD; }
#demo-card .dot { width: 46px; height: 46px; border-radius: 50%; margin-bottom: 40px;
  background: linear-gradient(90deg, #A0CEFD, #E4F2FF); }
.demo-focus { box-shadow: 0 0 0 6px #A0CEFD !important; transition: box-shadow .2s; }
`;

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

(async () => {
  fs.rmSync(FRAMES, { recursive: true, force: true });
  fs.mkdirSync(FRAMES, { recursive: true });
  const browser = await chromium.launch({ channel: "msedge", headless: true });
  const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
  await page.goto(URL);
  await page.waitForFunction(() => document.getElementById("status").textContent.includes("prêts"), null, { timeout: 180000 });
  await page.addStyleTag({ content: OVERLAY_CSS });
  await page.evaluate(() => {
    const cap = document.createElement("div"); cap.id = "demo-cap"; document.body.append(cap);
    const card = document.createElement("div"); card.id = "demo-card"; document.body.append(card);
  });

  // ---- frame capture: the browser pushes a frame whenever the page repaints
  const frames = [];
  const cdp = await page.context().newCDPSession(page);
  cdp.on("Page.screencastFrame", (f) => {
    const file = path.join(FRAMES, `f${String(frames.length).padStart(5, "0")}.jpg`);
    fs.writeFileSync(file, Buffer.from(f.data, "base64"));
    frames.push({ file, t: f.metadata.timestamp * 1000 });
    cdp.send("Page.screencastFrameAck", { sessionId: f.sessionId }).catch(() => {});
  });
  await cdp.send("Page.startScreencast", { format: "jpeg", quality: 92, maxWidth: 1920, maxHeight: 1080 });

  const caption = (step, text) => page.evaluate(([s, t]) => {
    const c = document.getElementById("demo-cap");
    c.replaceChildren();
    if (s) { const b = document.createElement("b"); b.textContent = s; c.append(b); }
    c.append(document.createTextNode(t));
    c.classList.add("on");
  }, [step, text]);
  const hideCaption = () => page.evaluate(() => document.getElementById("demo-cap").classList.remove("on"));
  const card = async (title, sub, ms) => {
    await page.evaluate(([t, s]) => {
      const c = document.getElementById("demo-card");
      c.replaceChildren();
      const dot = document.createElement("div"); dot.className = "dot";
      const h = document.createElement("h1"); h.textContent = t;
      const p = document.createElement("p"); p.textContent = s;
      c.append(dot, h, p);
      c.classList.add("on");
    }, [title, sub]);
    await sleep(ms);
    await page.evaluate(() => document.getElementById("demo-card").classList.remove("on"));
    await sleep(600);
  };
  const press = async (selector) => { // highlight, then click, so viewers see what is pressed
    await page.locator(selector).first().scrollIntoViewIfNeeded();
    await page.evaluate((sel) => document.querySelector(sel).classList.add("demo-focus"), selector);
    await sleep(900);
    await page.click(selector);
    await page.evaluate((sel) => document.querySelector(sel).classList.remove("demo-focus"), selector);
  };
  const scrollTo = async (y, steps = 14) => { // eased scroll in small steps, so frames show the motion
    const from = await page.evaluate(() => window.scrollY);
    for (let i = 1; i <= steps; i++) {
      const k = 0.5 - Math.cos((Math.PI * i) / steps) / 2;
      await page.evaluate((v) => window.scrollTo(0, v), from + (y - from) * k);
      await sleep(45);
    }
  };
  const scrollToEl = async (selector, offset = 140) => {
    const y = await page.evaluate(([sel, off]) => {
      const e = document.querySelector(sel);
      return e ? e.getBoundingClientRect().top + window.scrollY - off : 0;
    }, [selector, offset]);
    await scrollTo(y);
  };
  const typeQuestion = async (text) => {
    await page.fill("#question", "");
    await page.dispatchEvent("#question", "input");
    await page.type("#question", text, { delay: 38 });
  };

  // ================================================================ script
  await card("RAG Analyzer", "Démonstration de l'interface web · trois questions", 3200);

  // 1. Cross-lingual retrieval comparison (q14)
  await caption("1", "Une question en français sur un article en anglais (question q14 du jeu de test)");
  await sleep(1200);
  await page.selectOption("#preset", "q14");
  await sleep(2600);
  await caption("1", "« Comparer la recherche » : trois méthodes de recherche, sans appeler le LLM");
  await press("#btn-compare");
  await page.waitForSelector(".compare");
  await sleep(600);
  await scrollToEl(".compare", 330);
  await caption("1", "En orange, la phrase qui contient la réponse : « located at 2 meters of depth »");
  await sleep(5000);
  await caption("1", "Ce passage est classé 4e par BM25, 5e par la recherche dense, 1er par l'hybride + rerank");
  await sleep(5000);
  await caption("1", "Les deux recherches se complètent, et le reranker remonte la preuve en tête");
  await sleep(3400);

  // 2. A question typed live (q08), full pipeline
  await hideCaption();
  await scrollTo(0);
  await caption("2", "Une question tapée en direct");
  await typeQuestion("Quelle est la capacité de dessalement actuelle de la Tunisie ?");
  await sleep(900);
  await caption("2", "« Répondre » lance tout le pipeline : réécriture, recherche hybride, reranking, réponse");
  await press("#btn-ask");
  await page.waitForSelector(".answer-layout");
  await sleep(500);
  await scrollToEl(".answer-layout", 160);
  await caption("2", "La réponse cite sa source [1] : environ 250 000 m³ par jour");
  await sleep(4000);
  await caption("2", "En bleu, les mots de la question : le passage [1] contient bien le chiffre");
  await sleep(4400);
  if (await page.locator(".cite").count()) {
    await caption("2", "Un clic sur [1] montre le passage utilisé, avec son document et sa page");
    await press(".cite");
    await sleep(3800);
  }
  await scrollToEl(".steps", 260);
  await caption("2", "Les étapes : la question a été réécrite en français et en anglais avant la recherche");
  await sleep(5200);

  // 3. Out-of-corpus question (q26)
  await hideCaption();
  await scrollTo(0);
  await caption("3", "Une question dont la réponse n'est pas dans les documents");
  await typeQuestion("Quelle est la capacité de dessalement de la station de Djerba ?");
  await sleep(900);
  await press("#btn-ask");
  await page.waitForSelector(".answer-layout");
  await sleep(500);
  await scrollToEl(".answer-layout", 160);
  await caption("3", "Les documents ne donnent que la capacité nationale : le système s'abstient au lieu d'inventer");
  await sleep(6000);
  await hideCaption();
  await sleep(400);

  await card("0 hallucination", "sur les questions hors corpus · réponses citées, vérifiables", 3400);

  // ---- stop and assemble the video with the real frame timings
  await cdp.send("Page.stopScreencast");
  await sleep(300);
  const stop = Date.now();
  await browser.close();
  const list = frames.map((f, i) => {
    const next = frames[i + 1] ? frames[i + 1].t : Math.max(stop, f.t + 100);
    return `file '${f.file.replace(/\\/g, "/")}'\nduration ${((next - f.t) / 1000).toFixed(3)}`;
  }).join("\n") + `\nfile '${frames[frames.length - 1].file.replace(/\\/g, "/")}'\n`;
  const listFile = path.join(FRAMES, "frames.txt");
  fs.writeFileSync(listFile, list);
  execFileSync(ffmpeg, ["-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", listFile,
    "-vf", "fps=30,format=yuv420p", "-c:v", "libx264", "-preset", "slow", "-crf", "20",
    "-movflags", "+faststart", OUT], { stdio: "inherit" });
  // Poster frame for the slide: the title card.
  execFileSync(ffmpeg, ["-y", "-loglevel", "error", "-ss", "1.5", "-i", OUT, "-frames:v", "1",
    path.join(__dirname, "assets", "demo_poster.jpg")], { stdio: "inherit" });
  const secs = (frames[frames.length - 1].t - frames[0].t) / 1000;
  console.log(`${frames.length} frames, ${secs.toFixed(1)} s, ${(frames.length / secs).toFixed(1)} fps -> ${OUT}`);
  fs.rmSync(FRAMES, { recursive: true, force: true });
})();
