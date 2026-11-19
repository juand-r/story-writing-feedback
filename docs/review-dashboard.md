# Review dashboard (for JD and colleagues)

A password-protected website for reading the experiment's texts story by story, in pipeline order.
Requested by JD on 2026-11-18: "get all this up on a dashboard where my colleagues and I can review.
Then push it to my railway."

- **URL:** https://review-production-5adffbb4.up.railway.app
- **Login:** user `review`; the password is a Railway variable (`BASIC_AUTH_PASS`, service `review`)
  and is also saved on spark-e7f3 in `~/.config/story-writing-feedback/review-dashboard-login`. It is
  never in git.
- **Railway:** project `story-writing-feedback-review` (id in `dashboard/railway_project_id`),
  service `review`, environment `production`, JD's account.

## What the site shows

- **How it works:** the pipeline (human Part One → author draft → author's note → four editor
  letters → nine revisions) and the revision conditions R1, R2–R5, R2x–R5x.
- **Overview:** per run and author, how many stories are complete, near-copy counts for R1 / matched
  letters / mismatched letters, removed remarks, declined revisions and word salad.
- **Stories:** one page per story and author, in pipeline order: human Part One, draft, human Part
  Two (the reference), author's note, the four letters (private editor notes behind a toggle), and the
  revisions. Each revision can be shown as story text (remarks removed), as written (the full
  response), changes against the draft, or side by side with the draft; the letter the author was
  given is shown with it (for R2x–R5x, the letter about the other story).

## Flattening scores (added 2026-11-19, JD's request)

- **Story pages:** each draft and revision has a "Flattening scores" dropdown: that text's per-text
  measures next to the draft, the human ending, and the author's mean for the same condition.
- **Scores tab:** one panel per author; x = condition (draft, R1, R2–R5, R2x–R5x), y = the chosen
  measure; mean ± 2 standard errors per run (blue circle = no note, orange square = +note, green
  triangle = test run v4), the human endings as a dashed line, optional per-story dots; the style
  measures (one number per condition) are plain dots. Controls for measure, runs, authors and
  conditions; the same numbers as a table below. The URL keeps the selection, so a view can be shared.
- **Data:** `scripts/build_dashboard_scores.py` reads `outputs/<run>/measures/<author>/per_text.csv` and
  `per_condition.csv` (written by `scripts/measure_run.py`) and writes `dashboard/site/data/scores/`.
  `scripts/deploy_dashboard.sh` runs it after the story data.
- **Length correction:** not decided (docs/metrics-decisions.md item 8), so the scores are shown as
  measured and the site says "Length correction: none". To change it: implement the method in
  `apply_length_correction` in `scripts/build_dashboard_scores.py` (or in `measure_run.py` and rerun
  it), add its name to `LENGTH_CORRECTIONS`, then `LENGTH_CORRECTION=<name> bash scripts/deploy_dashboard.sh`.

## How to refresh or redeploy

    bash scripts/deploy_dashboard.sh          # rebuilds dashboard/site/data from outputs/, then railway up

`RUNS` (default `"full-validation canary-v4"`) chooses which runs appear. The data directory is
gitignored and travels inside the Docker image (`railway up --no-gitignore`). The first deploy used
`--setup`, which created the project, the service, the login variables and the domain; do not run
`--setup` again.

Check after a deploy (needs Playwright; the AI-Research-Index venv has it):

    <AI-Research-Index>/jdr-scratch/.venv/bin/python scripts/dashboard_smoke.py \
        --url https://review-production-5adffbb4.up.railway.app --user review --password <pw> \
        --run canary-v4 --author llama-3.1-8b --story test/example_004 --shots <dir>

## Deploy log (append-only)

- 2026-11-18 19:50 CST — first deploy (commit 21c14d4). Data: canary-v4 (5 test stories, all
  five authors, complete) and full-validation (Opus 5.5 drafts and author's notes for 52
  stories; letters and all revisions not yet run; Qwen, Gemma and Llama still on mll). Unauthenticated
  requests get 401; the browser smoke test passed against the live URL with no page errors.
- 2026-11-18 20:32 CST — redeploy (commit cc64dfa). full-validation now has Qwen (232 records: drafts, notes, 128 of 208 letters) and Llama (136 records: drafts, notes, 32 letters) besides Opus (104). No revisions yet in the full run.
- 2026-11-18 21:05 CST — redeploy. full-validation: Qwen 376 records (7 stories complete), Llama 264 (drafts, notes, 160 letters), Opus 104. Gemma and the Opus letter job started at about 20:43; no records saved yet.
- 2026-11-18 23:18 CST — redeploy (commit 3e1df14). full-validation: all four authors, 52 stories each (Qwen, Opus, Gemma, Llama). Llama still shows its 4 cut-off revisions (006 R3x, 012 R5x, 030 R5x, 046 R5x); their retries are running (mll job 128295) and go into the next deploy.
- 2026-11-18 23:20 CST — password changed to one JD chose (Railway variable BASIC_AUTH_PASS and the local login file; not in git). New password verified (200), old one refused (401).
- 2026-11-18 23:21 CST — password changed again at JD's request (Railway variable and local login file). Verified: new password 200, previous one 401.
- 2026-11-18 23:43 CST — redeploy (commit 863eecd): How it works now describes the four editors and who sees the author's note, and lists every prompt; each story step has a dropdown with the exact prompt it used (JD's request). The full-validation-note run is listed (seeded stores only so far; its jobs are next).
- 2026-11-19 01:22 CST — redeploy: full run final for all four authors (Llama with its 4 retries); +note partial (Qwen 500 records, 5 stories complete; Llama 411).
- 2026-11-19 04:07 CST — final deploy for both runs (commit 25c8dda): full-validation and full-validation-note, 4 authors x 52 complete stories each, scores from the final cleaner. Browser smoke test passed on the live site for both runs (full-validation-note Llama 006, full-validation Opus 024).
- 2026-11-19 04:49 CST — final deploy after the validator's three Llama fixes (commit 3b851a4); Llama re-scored in both runs.
- 2026-11-19 08:35 CST — deploy with the flattening scores (Scores tab and story-page dropdowns; length correction: none). Browser smoke test passed on the live site, including the Scores tab.
- 2026-11-19 08:44 CST — wording of step 5 on How it works changed at JD's request ("once without editor feedback", "once for each editor's letter about"); live.
- 2026-11-19 08:52 CST — How it works and the run description now say plainly that R1, R5 and R5x are the same texts in both runs (JD); live.
- 2026-11-19 09:01 CST — Overview and Stories open on full-validation-note by default (JD); live.
- 2026-11-19 09:03 CST — "Changes vs draft" is the default revision view on story pages (JD); live.
