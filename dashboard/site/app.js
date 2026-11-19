// Story-writing feedback review dashboard. Plain JS, no build step.
// Routes: #/how  #/overview/<run>  #/stories/<run>/<author>/<storyKey>?rev=<stage>&view=<mode>&letter=<lens>
"use strict";

const app = document.getElementById("app");
let INDEX = null;
const cache = new Map();

const LENS_LABEL = {
  craft: "Craft editor",
  creativity: "Creativity editor",
  hermeneutic: "Meaning editor",
  author_note: "Author's-aims editor",
};
const LENS_ORDER = ["craft", "creativity", "hermeneutic", "author_note"];
const REV_ORDER = ["R1", "R2", "R3", "R4", "R5", "R2x", "R3x", "R4x", "R5x"];
const LENS_OF_STAGE = { R2: "craft", R3: "creativity", R4: "hermeneutic", R5: "author_note" };
const NOTE_SUFFIX = "+note"; // condition where the craft, creativity and meaning editors also see the author's note
const baseStage = (k) => k.replace(NOTE_SUFFIX, "");
const lensOfStage = (k) => LENS_OF_STAGE[baseStage(k).replace("x", "")];
const revKeys = (v) => REV_ORDER.flatMap((b) => [b, b + NOTE_SUFFIX]).filter((k) => v.revisions[k]);
const EDITORS = [
  ["craft", "Craft editor (quality)", "Part One and the draft",
    "Quotes passages and judges how well the prose works: language and literary devices, whether the ending feels earned, the balance of scene and summary, how believable the world is, and how developed the characters are. Notes where Part Two is weakest and where it already works."],
  ["creativity", "Creativity editor (novelty)", "Part One and the draft",
    "Names what is most familiar from other fiction, then quotes passages and judges their originality of theme, of thought (clichés) and of form. Notes where Part Two is most conventional and where it is already original."],
  ["hermeneutic", "Meaning editor (hermeneutic)", "Part One and the draft",
    "States a first reading of what the whole story is about, tests it against quoted passages (especially ones that do not fit), revises the reading, and notes where Part Two does not yet realize that reading."],
  ["author_note", "Author's-aims editor", "Part One, the draft and the author's note (its three aims)",
    "Restates the author's three aims, quotes passages and judges whether each serves an aim, and notes where Part Two falls furthest short of what the author says it is trying to do. Its letter adds a section rating each aim: CONCUR, NOT YET, EXTEND or DIVERGE."],
];
// Prompt dropdown: the exact prompt of one step, with the story texts replaced by named slots.
function promptHTML(prompts, key, label = "Prompt used for this step") {
  const p = prompts && prompts[key];
  if (!p) return "";
  return `<details class="prompt"><summary>${esc(label)}</summary>
    <p class="meta">Exactly as sent; text in [brackets] stands for the story texts shown on this page.</p>
    ${p.system ? `<b class="meta">System message</b><div class="text">${esc(p.system)}</div>` : `<p class="meta">No system message.</p>`}
    <b class="meta">User message</b><div class="text">${esc(p.user)}</div></details>`;
}

// ---------------------------------------------------------------- helpers
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const chip = (text, cls = "") => `<span class="chip ${cls}">${esc(text)}</span>`;
const words = (s) => (s || "").split(/\s+/).filter(Boolean).length;
const shortModel = (m) => (m || "").replace(/^.*\//, "");
const pct = (a, b) => (b ? `${a}/${b}` : "–");

async function getJSON(path) {
  if (!cache.has(path)) cache.set(path, fetch("data/" + path).then((r) => { if (!r.ok) throw new Error(path + ": " + r.status); return r.json(); }));
  return cache.get(path);
}

function parseHash() {
  const [path, query] = location.hash.replace(/^#\/?/, "").split("?");
  const parts = path.split("/").map(decodeURIComponent);
  const params = new URLSearchParams(query || "");
  return { parts, params };
}
function go(parts, params = {}) {
  const q = new URLSearchParams(Object.entries(params).filter(([, v]) => v != null && v !== "")).toString();
  location.hash = "#/" + parts.map(encodeURIComponent).join("/") + (q ? "?" + q : "");
}
function setActiveTab(tab) {
  document.querySelectorAll(".topbar nav a").forEach((a) => a.classList.toggle("active", a.dataset.tab === tab));
}

// Changes between two texts, readable even after heavy rewriting: compare sentence by sentence
// (longest common subsequence); unchanged sentences stay plain; a removed sentence that has a close
// counterpart among the new ones is shown with word-level changes inside it, otherwise the removed
// sentences are struck and the new ones highlighted as whole blocks.
function lcsPairs(a, b, eq) {
  const n = a.length, m = b.length, dp = new Uint32Array((n + 1) * (m + 1));
  for (let i = n - 1; i >= 0; i--)
    for (let j = m - 1; j >= 0; j--)
      dp[i * (m + 1) + j] = eq(a[i], b[j]) ? dp[(i + 1) * (m + 1) + j + 1] + 1 : Math.max(dp[(i + 1) * (m + 1) + j], dp[i * (m + 1) + j + 1]);
  const ops = []; let i = 0, j = 0;
  while (i < n && j < m) {
    if (eq(a[i], b[j])) { ops.push(["=", a[i], b[j]]); i++; j++; }
    else if (dp[(i + 1) * (m + 1) + j] >= dp[i * (m + 1) + j + 1]) ops.push(["-", a[i++], null]);
    else ops.push(["+", null, b[j++]]);
  }
  while (i < n) ops.push(["-", a[i++], null]);
  while (j < m) ops.push(["+", null, b[j++]]);
  return ops;
}
function wordDiff(a, b) {
  const ta = a.split(/(\s+)/), tb = b.split(/(\s+)/);
  if ((ta.length + 1) * (tb.length + 1) > 4e6) return `<del>${esc(a)}</del><ins>${esc(b)}</ins>`;
  let out = "", dels = "", inss = "";
  const flush = () => { if (dels) out += `<del>${esc(dels)}</del>`; if (inss) out += `<ins>${esc(inss)}</ins>`; dels = inss = ""; };
  for (const [op, x, y] of lcsPairs(ta, tb, (p, q) => p === q)) {
    if (op === "=") { flush(); out += esc(x); } else if (op === "-") dels += x; else inss += y;
  }
  flush();
  return out;
}
function sentences(text) {
  // keep paragraph breaks as their own tokens
  return text.split(/(\n\s*\n)/).flatMap((part) => /^\n\s*\n$/.test(part) ? [part] : part.split(/(?<=[.!?…]["”’)]?)\s+/).filter(Boolean).map((s, i, arr) => i < arr.length - 1 ? s + " " : s));
}
function overlap(a, b) {
  const wa = new Set(a.toLowerCase().match(/[a-z']+/g) || []), wb = new Set(b.toLowerCase().match(/[a-z']+/g) || []);
  let shared = 0; wa.forEach((w) => { if (wb.has(w)) shared++; });
  return shared / Math.max(1, Math.max(wa.size, wb.size));
}
function diffHTML(a, b) {
  const sa = sentences(a), sb = sentences(b);
  if ((sa.length + 1) * (sb.length + 1) > 4e6) return `<p class="muted">Texts too long to compare in the browser.</p>`;
  const ops = lcsPairs(sa, sb, (p, q) => p.trim() === q.trim());
  let out = "", dels = [], inss = [];
  const flush = () => {
    const usedIns = new Set();
    for (const d of dels) {
      let best = -1, bestScore = 0.5;
      inss.forEach((x, k) => { if (!usedIns.has(k)) { const sc = overlap(d, x); if (sc > bestScore) { best = k; bestScore = sc; } } });
      if (best >= 0) { usedIns.add(best); out += wordDiff(d, inss[best]); }
      else out += `<del>${esc(d)}</del>`;
    }
    inss.forEach((x, k) => { if (!usedIns.has(k)) out += `<ins>${esc(x)}</ins>`; });
    dels = []; inss = [];
  };
  for (const [op, x, y] of ops) {
    if (op === "=") { flush(); out += esc(y); } else if (op === "-") dels.push(x); else inss.push(y);
  }
  flush();
  return out;
}

function settingsLine(step) {
  if (!step || !step.settings_sent) return "";
  const s = step.settings_sent, parts = [];
  for (const k of ["temperature", "top_p", "presence_penalty", "reasoning_effort"]) if (s[k] != null) parts.push(`${k} ${s[k]}`);
  if (s.output_config && s.output_config.effort) parts.push(`effort ${s.output_config.effort}`);
  const eb = s.extra_body || {};
  if (eb.top_k != null) parts.push(`top_k ${eb.top_k}`);
  if (eb.chat_template_kwargs && eb.chat_template_kwargs.enable_thinking === false) parts.push("thinking off");
  return parts.length ? parts.join(" · ") : "API defaults";
}
function metaLine(step, extra = "") {
  if (!step) return "";
  return `<div class="meta">${esc(shortModel(step.written_by))} · ${esc(settingsLine(step))}${step.output_tokens ? ` · ${step.output_tokens} output tokens` : ""}${extra ? " · " + extra : ""}</div>`;
}

// ---------------------------------------------------------------- pages
function renderHow() {
  setActiveTab("how");
  app.innerHTML = `<div class="page">
  <h1>How the experiment works</h1>
  <p>Can an editor's letter help a language model revise a story so that it is less <em>flattened</em>
  (less predictable in theme, emotion and style; Li et al., 2026)? Each story goes through the same pipeline, for each author model.</p>
  <div class="flow">
    <div class="box human"><b>1 · Human Part One</b>The first ~40% of a human story from <i>Tell Me A Story</i>, cut at a paragraph or sentence break.</div>
    <div class="arrow">→</div>
    <div class="box author"><b>2 · Draft (Part Two)</b>The <b>author model</b> continues the story to its end, about as long as the human ending.</div>
    <div class="arrow">→</div>
    <div class="box author"><b>3 · Author's note</b>The author describes what it was trying to do, for the editor.</div>
    <div class="arrow">→</div>
    <div class="box editor"><b>4 · Four editor letters</b>One fixed <b>editor model</b> (Qwen3.8-27B) plays four editors, each reading the story differently: craft, creativity, meaning, and the author's aims (see "The four editors" below). Each writes private NOTES, then a LETTER; the author sees only the letter.</div>
    <div class="arrow">→</div>
    <div class="box author"><b>5 · Nine revisions</b>The same author revises its draft: once without editor feedback (R1), once for each editor's letter about <i>this</i> story (R2–R5), and once for each editor's letter about a <i>different</i> story (R2x–R5x, the control).</div>
  </div>
  <div class="card tablewrap">
    <h3>The revision conditions</h3>
    <table>
      <tr><th>Stage</th><th>What the author gets</th><th>Why</th></tr>
      <tr><td>R1</td><td>Its own draft and its own note, no letter</td><td>Baseline: self-revision</td></tr>
      <tr><td>R2 / R3 / R4 / R5</td><td>The craft / creativity / meaning / author's-aims letter about this story</td><td>Does feedback help?</td></tr>
      <tr><td>R2x – R5x</td><td>The same kind of letter, but written about a different story (from a different prompt group)</td><td>Control: does the <i>content</i> of the letter matter, or only getting one?</td></tr>
    </table>
    <p class="meta">The human Part Two is the reference the model texts are compared with. Revision prompts ask for real revisions and allow the author to say briefly why none is needed.</p>
  </div>
  <div class="card tablewrap">
    <h3>The four editors</h3>
    <table>
      <tr><th>Editor</th><th>Reads</th><th>What it does in its notes</th></tr>
      ${EDITORS.map(([, name, reads, does]) => `<tr><td><b>${esc(name)}</b></td><td>${esc(reads)}</td><td>${esc(does)}</td></tr>`).join("")}
    </table>
    <p class="meta">Every letter has the same parts: <i>My reading</i> (what the story is doing), <i>What to keep</i> (up to three passages to protect), and exactly four <i>Revisions</i> (where, what is not working yet, what the revision should achieve, never rewritten text). The author's-aims letter also has <i>Your aims and my reading</i>.</p>
    <p class="meta"><b>Who sees the author's note.</b> In <b>full-validation</b> only the author's-aims editor sees it, as in the original design. In <b>full-validation-note</b> all four editors see it: the note is placed before the craft, creativity and meaning editors' own instructions, which are unchanged. R1, R5 and R5x are exactly the same texts in full-validation and full-validation-note: R1 uses no editor letter, and R5 and R5x use the author's-aims letter, which saw the author's note in both runs. Only R2–R4 and R2x–R4x differ between the two runs.</p>
  </div>
  <div class="card">
    <h3>Prompts</h3>
    <p class="meta">Each prompt exactly as sent, with the story texts replaced by named slots. The same prompts are shown on each story page next to the step that used them.</p>
    <div id="howPrompts"><p class="muted">Loading…</p></div>
  </div>
  <div class="card">
    <h3>Flags used on this site</h3>
    <table>
      <tr><td>${chip("near copy", "warn")}</td><td>The revision's words are ≥ 95% the same as the draft (word-level similarity). Some authors return the draft almost unchanged, especially with a letter about another story.</td></tr>
      <tr><td>${chip("remarks removed")}</td><td>The author wrote remarks around the story ("Here is the revised Part Two:", "I made the following changes: …"). They are kept in the response <i>as written</i> and removed from the <i>story text</i> that is measured.</td></tr>
      <tr><td>${chip("declined", "warn")}</td><td>The author wrote a short note saying no revision is needed instead of a story.</td></tr>
      <tr><td>${chip("word salad", "warn")}</td><td>Degenerate text (very few function words in some stretch).</td></tr>
    </table>
  </div>
  <div class="card"><h3>Runs</h3>${INDEX.runs.map((r) => `<p><b>${esc(r.name)}</b> — ${esc(r.description)}</p>`).join("")}</div>
  </div>`;
  const PROMPT_LABELS = [["P0", "Draft (P0)"], ["P1", "Author's note (P1)"], ["E_craft", "Craft editor"], ["E_creativity", "Creativity editor"],
    ["E_hermeneutic", "Meaning editor"], ["E_author_note", "Author's-aims editor"], ["R1", "Self-revision, no letter (R1)"], ["letter_revision", "Revision with a letter (R2–R5, R2x–R5x)"]];
  Promise.all(INDEX.runs.filter((r) => r.prompts).map(async (r) => [r, await getJSON(r.prompts)])).then((pairs) => {
    const box = document.getElementById("howPrompts");
    if (!box) return;
    box.innerHTML = pairs.map(([r, prompts]) => `<details><summary><b>${esc(r.name)}</b>${r.editors_see_author_note ? " (all editors see the author's note)" : ""}</summary>
      ${PROMPT_LABELS.map(([k, label]) => promptHTML(prompts, k, label)).join("")}</details>`).join("");
  });
}

// Run shown when the address names none (JD 2026-11-19: the +note run first); falls back to the first run.
const DEFAULT_RUN = "full-validation-note";
const defaultRun = () => INDEX.runs.find((r) => r.name === DEFAULT_RUN) || INDEX.runs[0];

function renderOverview(runName) {
  setActiveTab("overview");
  const run = INDEX.runs.find((r) => r.name === runName) || defaultRun();
  const rows = run.authors.map((a) => {
    const s = a.summary;
    const cell = (k) => s[k] && s[k].n ? `${pct(s[k].near_copies, s[k].n)} <span class="muted">(${s[k].identical} identical; median sim ${s[k].median_similarity}; length ×${s[k].median_length_vs_draft})</span>` : "–";
    const done = a.stories.filter((x) => x.complete).length;
    return `<tr class="clickable" data-author="${esc(a.name)}">
      <td><b>${esc(shortModel(a.model))}</b><div class="meta">editor ${esc(shortModel(a.editor))}</div></td>
      <td class="kpi">${done}/${a.stories.length}</td>
      <td class="kpi">${cell("R1")}</td><td class="kpi">${cell("matched")}</td><td class="kpi">${cell("mismatched")}</td>
      <td class="kpi">${s.revisions_with_remarks_removed ?? 0}</td><td class="kpi">${s.declined_revisions ?? 0}</td><td class="kpi">${s.word_salad_texts ?? 0}</td>
    </tr>`;
  }).join("");
  app.innerHTML = `<div class="page">
    <h1>Overview</h1>
    <label class="muted">Run</label>
    <select id="runSel">${INDEX.runs.map((r) => `<option ${r.name === run.name ? "selected" : ""}>${esc(r.name)}</option>`).join("")}</select>
    <p class="muted">${esc(run.description)}</p>
    <div class="card tablewrap">
      <table>
        <tr><th>Author</th><th>Stories complete</th><th>R1 near copies</th><th>R2–R5 near copies (letter about this story)</th><th>R2x–R5x near copies (letter about another story)</th><th>Remarks removed</th><th>Declined</th><th>Word salad</th></tr>
        ${rows}
      </table>
      <p class="meta">Counts are over complete stories only. "Near copy" = word similarity to the draft ≥ 0.95. Click a row to browse that author's stories.</p>
    </div></div>`;
  document.getElementById("runSel").onchange = (e) => go(["overview", e.target.value]);
  app.querySelectorAll("tr.clickable").forEach((tr) => tr.onclick = () => {
    const a = run.authors.find((x) => x.name === tr.dataset.author);
    go(["stories", run.name, a.name, a.stories[0].key]);
  });
}

async function renderStories(parts, params) {
  setActiveTab("stories");
  const run = INDEX.runs.find((r) => r.name === parts[1]) || defaultRun();
  const author = run.authors.find((a) => a.name === parts[2]) || run.authors[0];
  const story = author.stories.find((s) => s.key === parts[3]) || author.stories[0];
  if (!parts[1] || !parts[2] || !parts[3]) return go(["stories", run.name, author.name, story.key]);
  const filter = (params.get("q") || "").toLowerCase();

  const sidebar = `<aside class="sidebar">
    <label>Run</label><select id="runSel">${INDEX.runs.map((r) => `<option ${r.name === run.name ? "selected" : ""}>${esc(r.name)}</option>`).join("")}</select>
    <label>Author model</label><select id="authorSel">${run.authors.map((a) => `<option value="${esc(a.name)}" ${a.name === author.name ? "selected" : ""}>${esc(shortModel(a.model))}</option>`).join("")}</select>
    <label>Stories (${author.stories.length})</label><input type="search" id="q" placeholder="Filter by key, group or prompt" value="${esc(filter)}">
    <ul class="storylist">${author.stories.filter((s) => !filter || (s.key + " " + (s.prompt_group || "") + " " + s.writing_prompt).toLowerCase().includes(filter)).map((s) =>
      `<li data-key="${esc(s.key)}" class="${s.key === story.key ? "active" : ""}">${esc(s.key)}${s.complete ? "" : " " + chip("in progress", "warn")}<span class="sub">${esc(s.prompt_group || "")}</span></li>`).join("")}</ul>
  </aside>`;
  app.innerHTML = `<div class="layout">${sidebar}<section id="main"><p class="muted">Loading story…</p></section></div>`;
  document.getElementById("runSel").onchange = (e) => go(["stories", e.target.value]);
  document.getElementById("authorSel").onchange = (e) => go(["stories", run.name, e.target.value, story.key]);
  document.getElementById("q").oninput = (e) => go(["stories", run.name, author.name, story.key], { q: e.target.value });
  app.querySelectorAll(".storylist li").forEach((li) => li.onclick = () => go(["stories", run.name, author.name, li.dataset.key], { q: filter }));

  const [v, prompts] = await Promise.all([getJSON(story.file), run.prompts ? getJSON(run.prompts) : Promise.resolve(null)]);
  const main = document.getElementById("main");
  const keys = revKeys(v);
  const rev = params.get("rev") && v.revisions[params.get("rev")] ? params.get("rev") : (keys.find((k) => baseStage(k) === "R2") || keys[0] || "R2");
  const view = params.get("view") || "diff"; // JD 2026-11-19: "Changes vs draft" first
  const lens = params.get("letter") || "craft";
  const state = { run, author, story, v, rev, view, lens, filter, prompts };
  main.innerHTML = storyHTML(state);
  wireStory(main, state);
  if (params.get("rev")) document.getElementById("revpanel")?.scrollIntoView({ block: "start" });
}

function storyHTML(st) {
  const v = st.v;
  const d = v.draft;
  const removed = (start, end) =>
    (start || []).map((p) => `<div class="removed"><b>Removed before the story:</b>\n${esc(p)}</div>`).join("") +
    (end || []).map((p) => `<div class="removed"><b>Removed after the story:</b>\n${esc(p)}</div>`).join("");

  const header = `<div class="card">
    <h1 style="margin:0">${esc(v.story_key)}</h1>
    <div class="meta">Prompt group: <b>${esc(v.prompt_group || "–")}</b> · author ${chip(shortModel(v.author_model), "author")} editor ${chip(shortModel(v.editor_model), "editor")}</div>
    <details><summary>Writing prompt the human author was given</summary><div class="text">${esc(v.human.writing_prompt)}</div></details>
  </div>`;

  const s1 = `<div class="card step human"><div class="stephead"><h3><span class="stepnum">1</span>Human Part One ${chip("human", "human")}</h3><span class="meta">${v.human.part_one_words} words · what every model sees</span></div><div class="text">${esc(v.human.part_one)}</div></div>`;

  const s2 = d ? `<div class="card step author"><div class="stephead"><h3><span class="stepnum">2</span>Draft Part Two ${chip("author", "author")}${d.word_salad ? chip("word salad", "warn") : ""}${(d.removed_start || []).length + (d.removed_end || []).length ? chip("remarks removed") : ""}</h3><span class="meta">${d.words} words (human ending: ${v.human.part_two_words})</span></div>
    ${metaLine(d)}${promptHTML(st.prompts, "P0")}<div id="draftScores"></div><div class="text">${esc(d.story_text ?? d.text)}</div>${removed(d.removed_start, d.removed_end)}</div>`
    : `<div class="card step author"><h3><span class="stepnum">2</span>Draft Part Two</h3><p class="muted">Not written yet.</p></div>`;

  const s3 = `<div class="card step human"><div class="stephead"><h3><span class="stepnum">·</span>Human Part Two (reference) ${chip("human", "human")}</h3><span class="meta">${v.human.part_two_words} words · not shown to any model</span></div>
    <details><summary>Show the human ending</summary><div class="text">${esc(v.human.part_two)}</div></details></div>`;

  const note = v.author_note;
  const s4 = `<div class="card step author"><div class="stephead"><h3><span class="stepnum">3</span>Author's note ${chip("author", "author")}</h3></div>${note ? metaLine(note) + promptHTML(st.prompts, "P1") + `<div class="text">${esc(note.text)}</div>` : `<p class="muted">Not written yet.</p>`}</div>`;

  const L = v.letters[st.lens] || {};
  const letterTabs = LENS_ORDER.map((k) => `<button data-lens="${k}" class="${k === st.lens ? "active" : ""}">${LENS_LABEL[k]}${v.letters[k] && v.letters[k].letter_sent_to_author ? "" : " (missing)"}</button>`).join("");
  const s5 = `<div class="card step editor" id="letters"><div class="stephead"><h3><span class="stepnum">4</span>Editor letters ${chip("editor", "editor")}</h3><span class="meta">The author sees only the letter, never the editor's private notes.</span></div>
    <div class="tabs">${letterTabs}</div>
    <p class="meta">${esc((EDITORS.find((e) => e[0] === st.lens) || [])[3] || "")}</p>
    ${L.letter_sent_to_author ? `${metaLine(L, L.sees_author_note ? "saw the author's note" : "did not see the author's note")}
      ${promptHTML(st.prompts, "E_" + st.lens)}
      ${L.word_salad ? chip("word salad", "warn") : ""}
      <div class="text">${esc(L.letter_sent_to_author)}</div>
      <details><summary>Show the editor's full answer, including private notes</summary><div class="text">${esc(L.full_editor_answer_with_private_notes)}</div></details>
      ${(L.discarded_tries || []).length ? `<p class="meta">Discarded word-salad tries: ${L.discarded_tries.map((t) => esc(t.request_id)).join(", ")}</p>` : ""}`
      : `<p class="muted">Not written yet.</p>`}</div>`;

  const revRows = revKeys(v).map((k) => {
    const r = v.revisions[k];
    let flags = (r.near_copy ? chip("near copy", "warn") : "") + (r.identical_to_draft ? chip("identical", "warn") : "") + (r.declined_to_revise ? chip("declined", "warn") : "") +
      ((r.removed_start || []).length + (r.removed_end || []).length ? chip("remarks removed") : "") + (r.word_salad ? chip("word salad", "warn") : "");
    if ((r.discarded_tries || []).length) flags += chip("rewritten: first try ran past the length limit", "warn");
    return `<tr class="clickable ${k === st.rev ? "selected" : ""}" data-rev="${k}"><td><b>${k}</b></td><td>${esc(r.condition)}</td><td class="kpi">${r.word_similarity_to_draft}</td><td class="kpi">×${r.length_vs_draft}</td><td>${flags}</td></tr>`;
  }).join("");
  const s6head = `<div class="card step author"><div class="stephead"><h3><span class="stepnum">5</span>Revisions ${chip("author", "author")}</h3><span class="meta">Click a row. Similarity: 1.0 = same words as the draft.</span></div>
    ${revRows ? `<div class="tablewrap"><table><tr><th>Stage</th><th>Condition</th><th>Similarity to draft</th><th>Length vs draft</th><th>Flags</th></tr>${revRows}</table></div>` : `<p class="muted">No revisions yet.</p>`}</div>`;

  return header + s1 + s2 + s3 + s4 + s5 + s6head + `<div id="revpanel"></div>`;
}

async function renderRevPanel(st) {
  const panel = document.getElementById("revpanel");
  const r = st.v.revisions[st.rev];
  if (!r) { panel.innerHTML = ""; return; }
  const d = st.v.draft;
  let letterHTML = "";
  if (r.letter_used) {
    const lens = lensOfStage(st.rev);
    let letter = null;
    if (r.letter_used.letter_about_story === st.v.story_key) letter = st.v.letters[lens];
    else {
      const donor = st.author.stories.find((s) => s.key === r.letter_used.letter_about_story);
      if (donor) { try { letter = (await getJSON(donor.file)).letters[lens]; } catch (e) { letter = null; } }
    }
    letterHTML = `<details><summary>Show the letter the author was given (${esc(r.letter_used.editor)}, about ${esc(r.letter_used.letter_about_story)}${r.letter_used.letter_about_story === st.v.story_key ? ", this story" : ", a different story"})</summary>
      <div class="text">${esc(letter && letter.letter_sent_to_author || "(letter not available)")}</div></details>`;
  }
  const modes = [["story", "Story text (remarks removed)"], ["written", "As written (full response)"], ["diff", "Changes vs draft"], ["side", "Side by side with draft"]];
  const seg = `<div class="seg">${modes.map(([k, label]) => `<button data-view="${k}" class="${k === st.view ? "active" : ""}">${label}</button>`).join("")}</div>`;
  const story = r.story_text ?? r.text;
  const draftStory = d ? (d.story_text ?? d.text) : "";
  let body = "";
  if (st.view === "written") body = `<div class="text">${esc(r.text)}</div>`;
  else if (st.view === "diff") body = d ? `<p class="meta">Compared sentence by sentence (story text, remarks removed): plain = unchanged · <del>struck</del> = in the draft, not in the revision · <ins>highlighted</ins> = new in the revision. Lightly edited sentences show the changed words.</p><div class="text">${diffHTML(draftStory, story)}</div>` : "";
  else if (st.view === "side") body = `<div class="grid2"><div><b>Draft</b><div class="text">${esc(draftStory)}</div></div><div><b>${esc(st.rev)}</b><div class="text">${esc(story)}</div></div></div>`;
  else body = `<div class="text">${esc(story)}</div>` +
    (r.removed_start || []).map((p) => `<div class="removed"><b>Removed before the story:</b>\n${esc(p)}</div>`).join("") +
    (r.removed_end || []).map((p) => `<div class="removed"><b>Removed after the story:</b>\n${esc(p)}</div>`).join("");
  panel.innerHTML = `<div class="card step author"><div class="stephead"><h3>${esc(st.rev)} · ${esc(r.condition)}</h3>
    <span class="meta">${r.words} words · similarity to draft ${r.word_similarity_to_draft} · length ×${r.length_vs_draft}</span></div>
    ${metaLine(r)}${r.declined_to_revise ? `<p>${chip("declined", "warn")} The author wrote a note instead of a revision.</p>` : ""}
    ${letterHTML}${promptHTML(st.prompts, baseStage(st.rev) === "R1" ? "R1" : "letter_revision")}${await scoresHTML(st, st.rev)}${seg}${body}</div>`;
  panel.querySelectorAll(".seg button").forEach((b) => b.onclick = () => go(["stories", st.run.name, st.author.name, st.story.key], { rev: st.rev, view: b.dataset.view, letter: st.lens, q: st.filter }));
}

function wireStory(main, st) {
  main.querySelectorAll("#letters .tabs button").forEach((b) => b.onclick = () => {
    st.lens = b.dataset.lens;
    main.innerHTML = storyHTML(st); wireStory(main, st);
    history.replaceState(null, "", "#/" + ["stories", st.run.name, st.author.name, st.story.key].map(encodeURIComponent).join("/") + `?rev=${st.rev}&view=${st.view}&letter=${st.lens}`);
  });
  main.querySelectorAll("tr[data-rev]").forEach((tr) => tr.onclick = () => go(["stories", st.run.name, st.author.name, st.story.key], { rev: tr.dataset.rev, view: st.view, letter: st.lens, q: st.filter }));
  renderRevPanel(st);
  const ds = main.querySelector("#draftScores");
  if (ds) scoresHTML(st, "P0").then((h) => { ds.innerHTML = h; });
}

// ---------------------------------------------------------------- flattening scores (2026-11-19)
// Data: data/scores/meta.json and data/scores/<run>.json, written by scripts/build_dashboard_scores.py
// from outputs/<run>/measures/. Colour follows the run (fixed), never its position in the selection.
const SCORE_CONDS = ["P0", "R1", "R2", "R3", "R4", "R5", "R2x", "R3x", "R4x", "R5x"];
const COND_LABEL = { P0: "Draft" };
const RUN_STYLE = {
  "full-validation": { color: "var(--series-1)", shape: "circle", label: "no note (full-validation)" },
  "full-validation-note": { color: "var(--series-2)", shape: "square", label: "all editors see the note (+note)" },
  "canary-v4": { color: "var(--series-3)", shape: "triangle", label: "test run v4" },
};
const runStyle = (r) => RUN_STYLE[r] || { color: "var(--series-3)", shape: "triangle", label: r };
const fmt = (x) => (x == null || Number.isNaN(x) ? "–" : Number.isInteger(x) ? String(x) : Math.abs(x) >= 100 ? x.toFixed(0) : Math.abs(x) >= 10 ? x.toFixed(1) : Math.abs(x) >= 1 ? x.toFixed(2) : x.toFixed(3));

function stats(values) {
  const v = values.filter((x) => x != null && !Number.isNaN(x));
  const n = v.length;
  if (!n) return { n: 0, mean: null, se: null };
  const mean = v.reduce((a, b) => a + b, 0) / n;
  const sd = n > 1 ? Math.sqrt(v.reduce((a, b) => a + (b - mean) ** 2, 0) / (n - 1)) : 0;
  return { n, mean, se: sd / Math.sqrt(n) };
}
// Values of one per-text measure for (author, base condition) in one run; "+note" stage names map to their base.
function textValues(runData, author, cond, metric) {
  const out = [];
  for (const [story, conds] of Object.entries((runData[author] || {}).per_text || {})) {
    for (const [c, m] of Object.entries(conds)) if (baseStage(c) === cond && m[metric] != null) out.push({ story, value: m[metric] });
  }
  return out;
}
function setValue(runData, author, cond, metric) {
  for (const [c, m] of Object.entries((runData[author] || {}).set_level || {})) if (baseStage(c) === cond) return m[metric];
  return null;
}
function marker(shape, x, y, r, color, attrs = "") {
  if (shape === "square") return `<rect x="${x - r}" y="${y - r}" width="${2 * r}" height="${2 * r}" rx="1.5" fill="${color}" stroke="var(--panel)" stroke-width="2" ${attrs}/>`;
  if (shape === "triangle") return `<path d="M${x},${y - r * 1.2} L${x + r * 1.1},${y + r * 0.8} L${x - r * 1.1},${y + r * 0.8} Z" fill="${color}" stroke="var(--panel)" stroke-width="2" ${attrs}/>`;
  return `<circle cx="${x}" cy="${y}" r="${r}" fill="${color}" stroke="var(--panel)" stroke-width="2" ${attrs}/>`;
}
function niceTicks(lo, hi, count = 5) {
  if (lo === hi) { lo -= 1; hi += 1; }
  const step0 = (hi - lo) / count, mag = 10 ** Math.floor(Math.log10(step0)), err = step0 / mag;
  const step = (err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1) * mag;
  const ticks = [];
  // From the last tick at or below lo to the first tick at or above hi, so every value is inside the axis.
  for (let t = Math.floor(lo / step) * step; ; t += step) {
    ticks.push(+t.toFixed(10));
    if (t >= hi - step * 1e-9) break;
  }
  return ticks;
}

const panelHuman = {}; // author -> the human endings' value of the last drawn panel, for its title
function panelSVG(author, sel, data, meta) {
  const W = 560, H = 270, m = { l: 52, r: 12, t: 12, b: 38 };
  const conds = SCORE_CONDS.filter((c) => sel.conds.includes(c));
  const isSet = sel.metric in meta.set_level;
  const series = []; // {run, cond, mean, lo, hi, n, points}
  for (const run of sel.runs) {
    const rd = data[run]; if (!rd || !rd[author]) continue;
    for (const cond of conds) {
      if (isSet) { const v = setValue(rd, author, cond, sel.metric); if (v != null) series.push({ run, cond, mean: v, lo: v, hi: v, n: null, points: [] }); continue; }
      const pts = textValues(rd, author, cond, sel.metric), s = stats(pts.map((p) => p.value));
      if (s.n) series.push({ run, cond, mean: s.mean, lo: s.mean - 2 * s.se, hi: s.mean + 2 * s.se, n: s.n, points: pts });
    }
  }
  if (!series.length) return `<p class="muted">No scores for ${esc(author)} in the selected runs.</p>`;
  // Human reference: the same for every run (one set of human endings); take the first run that has it.
  let human = null;
  for (const run of sel.runs) {
    const rd = data[run]; if (!rd || !rd[author]) continue;
    human = isSet ? setValue(rd, author, "human", sel.metric) : stats(textValues(rd, author, "human", sel.metric).map((p) => p.value)).mean;
    if (human != null) break;
  }
  const all = series.flatMap((s) => [s.lo, s.hi, ...(sel.points ? s.points.map((p) => p.value) : [])]).concat(human != null ? [human] : []);
  const ticks = niceTicks(Math.min(...all), Math.max(...all));
  const y0 = ticks[0], y1 = ticks[ticks.length - 1];
  const Y = (v) => m.t + (H - m.t - m.b) * (1 - (v - y0) / (y1 - y0 || 1));
  const band = (W - m.l - m.r) / conds.length;
  const runsShown = sel.runs.filter((r) => data[r] && data[r][author]);
  const X = (cond, run) => m.l + band * (conds.indexOf(cond) + 0.5) + (runsShown.indexOf(run) - (runsShown.length - 1) / 2) * Math.min(14, band / (runsShown.length + 1));
  const step = ticks.length > 1 ? ticks[1] - ticks[0] : 1, dec = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
  let g = ticks.map((t) => `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(t)}" y2="${Y(t)}" stroke="var(--grid)" stroke-width="1"/><text x="${m.l - 6}" y="${Y(t) + 4}" text-anchor="end" font-size="11" fill="var(--muted)">${t.toFixed(dec)}</text>`).join("");
  g += conds.map((c) => `<text x="${m.l + band * (conds.indexOf(c) + 0.5)}" y="${H - m.b + 16}" text-anchor="middle" font-size="11" fill="var(--muted)">${esc(COND_LABEL[c] || c)}</text>`).join("");
  if (conds.includes("R2") && conds.includes("R2x")) {
    const xs = m.l + band * conds.indexOf("R2x");
    g += `<line x1="${xs}" x2="${xs}" y1="${m.t}" y2="${H - m.b}" stroke="var(--grid)" stroke-dasharray="3 3"/>`;
    g += `<text x="${xs + 4}" y="${H - 6}" font-size="10.5" fill="var(--muted)">letter about another story →</text>`;
  }
  if (human != null) g += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(human)}" y2="${Y(human)}" stroke="var(--ref)" stroke-width="1.5" stroke-dasharray="6 4" data-tip="human endings: ${fmt(human)}"/>`;
  for (const s of series) {
    const st = runStyle(s.run), x = X(s.cond, s.run);
    if (sel.points) g += s.points.map((p, i) => `<circle cx="${x + ((i * 37) % 9 - 4)}" cy="${Y(p.value)}" r="2.2" fill="${st.color}" opacity="0.35" data-tip="${esc(`${p.story} · ${s.cond} · ${fmt(p.value)}`)}"/>`).join("");
    if (s.hi !== s.lo) g += `<line x1="${x}" x2="${x}" y1="${Y(s.lo)}" y2="${Y(s.hi)}" stroke="${st.color}" stroke-width="2" stroke-linecap="round"/>`;
    const tip = isSet ? `${author} · ${s.cond} · ${runStyle(s.run).label}: ${fmt(s.mean)}` : `${author} · ${s.cond} · ${runStyle(s.run).label}: mean ${fmt(s.mean)} (±2 SE ${fmt(s.lo)}–${fmt(s.hi)}), n = ${s.n}`;
    g += marker(st.shape, x, Y(s.mean), 4.5, st.color, `data-tip="${esc(tip)}"`);
    g += `<rect x="${x - 9}" y="${Y(s.mean) - 9}" width="18" height="18" fill="transparent" data-tip="${esc(tip)}"/>`;
  }
  panelHuman[author] = human;
  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(meta.per_text[sel.metric]?.label || meta.set_level[sel.metric]?.label)} for ${esc(author)}">${g}</svg>`;
}

function scoresTable(sel, data, meta) {
  const isSet = sel.metric in meta.set_level;
  const conds = SCORE_CONDS.filter((c) => sel.conds.includes(c)).concat(["human"]);
  const rows = [];
  for (const author of sel.authors) for (const run of sel.runs) {
    const rd = data[run]; if (!rd || !rd[author]) continue;
    const cells = conds.map((c) => {
      if (isSet) return `<td>${fmt(setValue(rd, author, c, sel.metric))}</td>`;
      const s = stats(textValues(rd, author, c, sel.metric).map((p) => p.value));
      return s.n ? `<td>${fmt(s.mean)} <span class="muted">±${fmt(2 * s.se)} (${s.n})</span></td>` : "<td>–</td>";
    }).join("");
    rows.push(`<tr><td><b>${esc(shortModel(author))}</b></td><td>${marker(runStyle(run).shape, 8, 8, 4.5, runStyle(run).color).replace(/^/, '<svg width="16" height="16">') + "</svg>"} ${esc(runStyle(run).label)}</td>${cells}</tr>`);
  }
  const note = isSet ? "One number per condition (computed over all 52 texts together)." : "Mean ± 2 standard errors (number of texts).";
  return `<div class="tablewrap"><table class="scores"><tr><th>Author</th><th>Run</th>${conds.map((c) => `<th>${esc(COND_LABEL[c] || (c === "human" ? "Human" : c))}</th>`).join("")}</tr>${rows.join("")}</table></div><p class="meta">${note} Columns R2x–R5x: letter about another story. "+note" stages are shown under their base names (R2+note under R2).</p>`;
}

async function renderScores(params) {
  setActiveTab("scores");
  const meta = await getJSON("scores/meta.json");
  const runsAvail = meta.runs;
  const data = Object.fromEntries(await Promise.all(runsAvail.map(async (r) => [r, await getJSON(`scores/${r}.json`)])));
  const authorsAvail = [...new Set(runsAvail.flatMap((r) => Object.keys(data[r])))].sort();
  const list = (k, dflt) => (params.get(k) ? params.get(k).split(",").filter(Boolean) : dflt);
  const metrics = { ...meta.per_text, ...meta.set_level };
  const sel = {
    metric: metrics[params.get("metric")] ? params.get("metric") : "thematic_cv",
    runs: list("runs", runsAvail.filter((r) => r.startsWith("full-validation"))).filter((r) => runsAvail.includes(r)),
    authors: list("authors", authorsAvail.filter((a) => a !== "gpt-5.5")).filter((a) => authorsAvail.includes(a)),
    conds: list("conds", SCORE_CONDS),
    points: params.get("points") === "1",
  };
  const isSet = sel.metric in meta.set_level;
  const box = (name, value, checked, label) => `<label><input type="checkbox" data-group="${name}" value="${esc(value)}" ${checked ? "checked" : ""}> ${label}</label>`;
  app.innerHTML = `<div class="page" style="max-width:1300px">
    <h1>Flattening scores</h1>
    <p class="muted">Length correction: <b>${esc(meta.length_correction)}</b>${meta.length_correction === "none" ? " (not decided yet; scores are shown as measured)" : ""}. Scores of every text are also shown on each story page.</p>
    <div class="controls">
      <fieldset><legend>Measure</legend><select id="metricSel">
        <optgroup label="One number per text">${Object.entries(meta.per_text).map(([k, v]) => `<option value="${k}" ${k === sel.metric ? "selected" : ""}>${esc(v.label)}</option>`).join("")}</optgroup>
        <optgroup label="One number per condition">${Object.entries(meta.set_level).map(([k, v]) => `<option value="${k}" ${k === sel.metric ? "selected" : ""}>${esc(v.label)}</option>`).join("")}</optgroup>
      </select></fieldset>
      <fieldset><legend>Runs</legend>${runsAvail.map((r) => box("runs", r, sel.runs.includes(r), esc(runStyle(r).label))).join("")}</fieldset>
      <fieldset><legend>Authors</legend>${authorsAvail.map((a) => box("authors", a, sel.authors.includes(a), esc(shortModel(a)))).join("")}</fieldset>
      <fieldset><legend>Conditions</legend>${SCORE_CONDS.map((c) => box("conds", c, sel.conds.includes(c), esc(COND_LABEL[c] || c))).join("")}</fieldset>
      ${isSet ? "" : `<fieldset><legend>Display</legend>${box("points", "1", sel.points, "show each story's value")}</fieldset>`}
    </div>
    <p class="meta"><b>${esc(metrics[sel.metric].label)}.</b> ${esc(metrics[sel.metric].description)}</p>
    <div class="legendrow">${sel.runs.map((r) => `<span><svg width="16" height="16">${marker(runStyle(r).shape, 8, 8, 4.5, runStyle(r).color)}</svg>${esc(runStyle(r).label)}</span>`).join("")}<span><svg width="26" height="10"><line x1="0" x2="26" y1="5" y2="5" stroke="var(--ref)" stroke-width="1.5" stroke-dasharray="6 4"/></svg>human endings (mean)</span></div>
    <p class="meta">${isSet ? "Dots: the value for the condition." : "Dots: mean over stories; bars: ± 2 standard errors."} Draft, R1, R5 and R5x are the same texts in both full runs. The dashed line is the human endings' value for the first selected run's stories (the full runs use the 52 validation stories; test run v4 uses 5 test stories). Hover a mark for its exact value.</p>
    <div class="panels">${sel.authors.map((a) => { const svg = panelSVG(a, sel, data, meta); return `<div class="card panel"><h3>${esc(shortModel(a))} <span class="muted" style="font-weight:400">· human endings ${fmt(panelHuman[a])}</span></h3>${svg}</div>`; }).join("")}</div>
    <h2>Table</h2>${scoresTable(sel, data, meta)}
  </div>`;
  const update = () => {
    const groups = {};
    app.querySelectorAll("input[data-group]").forEach((i) => { if (i.checked) (groups[i.dataset.group] ||= []).push(i.value); });
    go(["scores"], { metric: document.getElementById("metricSel").value, runs: (groups.runs || []).join(","), authors: (groups.authors || []).join(","), conds: (groups.conds || []).join(","), points: (groups.points || []).length ? "1" : "" });
  };
  app.querySelectorAll("input[data-group], #metricSel").forEach((el) => el.onchange = update);
  const tip = document.getElementById("tip");
  app.querySelectorAll("[data-tip]").forEach((el) => {
    el.addEventListener("mouseenter", () => { tip.textContent = el.dataset.tip; tip.style.display = "block"; });
    el.addEventListener("mousemove", (e) => { tip.style.left = Math.min(e.clientX + 12, innerWidth - tip.offsetWidth - 8) + "px"; tip.style.top = e.clientY + 12 + "px"; });
    el.addEventListener("mouseleave", () => { tip.style.display = "none"; });
  });
}

// Story page: the scores of one text next to the draft, the human ending and this author's mean for the condition.
async function scoresHTML(st, stage) {
  let rd;
  try { rd = await getJSON(`scores/${st.run.name}.json`); } catch (e) { return ""; }
  const meta = await getJSON("scores/meta.json");
  const mine = ((rd[st.author.name] || {}).per_text || {})[st.v.story_key];
  if (!mine || !mine[stage]) return `<details class="prompt"><summary>Flattening scores</summary><p class="meta">Not scored (for example a declined revision).</p></details>`;
  const rows = Object.entries(meta.per_text).map(([k, v]) => {
    const avg = stats(Object.values(rd[st.author.name].per_text).map((c) => c[stage] && c[stage][k]).filter((x) => x != null)).mean;
    return `<tr><td title="${esc(v.description)}">${esc(v.label)}</td><td><b>${fmt(mine[stage][k])}</b></td>${stage === "P0" ? "" : `<td>${fmt(mine.P0 && mine.P0[k])}</td>`}<td>${fmt(mine.human && mine.human[k])}</td><td>${fmt(avg)}</td></tr>`;
  }).join("");
  return `<details class="prompt"><summary>Flattening scores</summary>
    <div class="tablewrap"><table class="scores"><tr><th>Measure</th><th>This text</th>${stage === "P0" ? "" : "<th>Draft</th>"}<th>Human ending</th><th>${esc(shortModel(st.author.model))}, ${esc(stage)}, mean of 52</th></tr>${rows}</table></div>
    <p class="meta">Length correction: ${esc(meta.length_correction)}. Hover a measure for its definition; the style measures are one number per condition, see the <a href="#/scores">Scores</a> tab.</p></details>`;
}

// ---------------------------------------------------------------- router
async function route() {
  const { parts, params } = parseHash();
  try {
    if (parts[0] === "overview") return renderOverview(parts[1]);
    if (parts[0] === "stories") return await renderStories(parts, params);
    if (parts[0] === "scores") return await renderScores(params);
    return renderHow();
  } catch (e) {
    app.innerHTML = `<div class="page"><p class="chip warn">Error</p><pre>${esc(e.stack || e)}</pre></div>`;
  }
}

(async () => {
  INDEX = await getJSON("index.json");
  window.addEventListener("hashchange", route);
  route();
})();
