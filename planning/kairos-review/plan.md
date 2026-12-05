# Kairos code review: plan

*Started 2026-11-29. Review manager: session master-thesis-48. Reviewers: master-thesis-a5 (causal model core: `terms/`, `nodes/`, `kan.py`, `plot.py`, `drift/`) and master-thesis-c3 (`discovery/`, `benchmarks/`, `baselines/`, `simulation/`, `tests/`, `diagnostics/`).*

**Starting point:** commit `91a40f8`, working tree clean, `pytest`: 142 passed.

**Rules given to the reviewers**
- Goals in order: bugs (each backed by a check they ran), simpler code, obvious baseline gains. Only 2–3 iterations, and nothing tuned to the benchmark.
- Small, local fixes and refactors are made directly and show in `git diff`.
- Architectural changes are **not** made: they are listed in this file for you to decide.
- No files are deleted. Removed code goes to `kairos/diagnostics/set_aside/`.
- CausalArena: smoke tests only. Changes that affect discovery are checked on all five made-up world kinds.

**Context:** the CausalArena draft leaderboard ([HF space](https://huggingface.co/spaces/Jupiter7321/CausalArena-leaderboard-private)) ranks 18 methods by F1, SHD, SID and nSHD over three families (synthetic, semantic, formula) × two regimes (obs-only, obs+int). Mean F1: GIES 0.51, TabCausal 0.49, CDIS 0.34, AVICI 0.33. PC scores 0.29, NOTEARS 0.22 and LiNGAM 0.22, on the observational half only. The best on semantic obs-only is FoundCause at 0.63. The page shows no protocol details (how undirected edges are scored, background knowledge, replicates).

---

## 0. Summary

- **The maths and the search are sound.** Every formula in `docs/causal_kan.md` that we checked matches the code, and the search makes no wrong moves.
- **Bugs:** three real bugs were found and fixed. All three are in `ChangeFit`/`KANPlot` for less-used node kinds, so none affects discovery or CausalArena scores.
- **Cleanup:** one duplicated piece of code merged, one duplicate world removed, and 16 broken diagnostic scripts set aside.
- **Price and restarts:** for the first time, both are tested on synthetic worlds, and both defaults hold up.
- **Baseline gains:** no obvious ones. The remaining gap is in the score (the known noise and category issues, and three-parent gates), not in bugs.
- **Tests:** 142 passed before and after. Nothing is committed: everything shows in `git status` / `git diff` under `kairos/`.
- **Second round (Parts 5–6):**
  - The benchmark now follows the official rules on all three test sets and writes a submission folder.
  - Our PC matches the board's PC world by world (F1 0.302 vs 0.302 over 20 worlds).
  - Fair rivals: GIES, PC, SDCD, DAS and RandomRegress (CDIS optional). FoundCause, TabCausal and Axiom appear only as labelled references.
  - Kairos should be reported as `kairos-standardised`, with mortgage and medication reported apart. Tests: 153.

## 1. Changes made directly (verified by me)

| # | Who | Where | What and why | How I checked it |
|---|---|---|---|---|
| 1 | a5 | `drift/change.py` | **Bug:** `ChangeFit` crashed on an ordered (ordinal) variable. The penalty left out its cut-points (matrix size 23 vs 24). It now uses `node.size(design)` and carries the cut-points through to both before and after | Reran a5's script: ordinal gains {level 0.0, x 76.5}, no crash. Node/Binary gains unchanged (2386.1, 26.4) |
| 2 | a5 | `drift/change.py` | **Bug:** `ChangeFit` wiped the fitted node it was given (all heights reset to 0). It now works on a copy | Reran: predictions at x = 1, 3 are the same before and after (−0.98, 1.00) |
| 3 | a5 | `drift/change.py` | A category variable used to crash with an obscure `IndexError`. It now raises a clear "not handled yet" error (proper support is proposal A1) | Reran: clear error message |
| 4 | a5 | `plot.py` | **Bug:** `KANPlot` drew every curve of a category variable as flat 0, because those curves live in the node's side nodes. It now plots one panel per category, in log-odds against the reference category | Reran: plotted range ≈ 5.76, matching the fitted side curve (5.77) |
| 5 | a5 | `terms/term.py` (new) + `spline.py`, `levels.py`, `surface.py` | **Duplicate code:** `band`, `zero_average_basis` and `__call__` were written 2–3 times, identically. They now live in one base class `Term` (−81/+45 lines) | Discovery fingerprint (5-variable world with a gate) byte-identical to `HEAD`, reproduced by me. Tests pass |
| 6 | a5 | `change.py`, `noise_shape.py` | Removed an obsolete `assert` and an unused import; whitespace | — |
| 7 | c3 | `src/simulator.py` | **Duplicate world:** the `Simulator` class reproduced world 1 of `simulation/scenarios.py`. The file now uses `savings_habits().world`. The old class is kept in `diagnostics/set_aside/src/simulator_class.py` | My own check: `Simulator(seed=2).sample(10000)` and the new world give bit-identical income, savings and Y. Nothing else imports `Simulator` |
| 8 | c3 | `diagnostics/checks/`, `diagnostics/why/` → `diagnostics/set_aside/diagnostics/…` | **Dead scripts:** 16 scripts (plus 9 output files) imported code already in `set_aside`, so they could not run. Moved with `git mv` (staged), nothing deleted | Reran c3's import checker: 0 broken imports left in `diagnostics/` and `src/` |

**Also verified as correct, with no change needed:**
- Continuous evidence equals the exact marginal likelihood (214.5411 = 214.5411).
- The Laplace evidence is within 0.005 of a brute-force integral.
- λ from the fixed point matches a grid scan.
- Curves and surface rows/columns average zero.
- **Scale correction (Jacobian):** I reran this one myself with bell noise. Code −482.330, exact −482.330.
- Ordinal and category derivatives agree with finite differences (error 1e-8).
- Calibration on null data: the noise model never picks a non-bell shape on bell data (0/40), pair screening is calibrated, and `ChangeFit` flags no change in 0/20 no-change runs.
- Search: 96,000 random loop/ancestor checks, 0 mismatches. Every move's gain equals the score difference, and every legal move is offered.
- CausalArena scoring: F1 and SHD logic correct (a reversed arrow counts 1 in SHD, as the leaderboard's numbers suggest). C coding correct. Measurement scales map to kinds correctly on the two local files.

## 2. What the price and restart tests found (c3, synthetic worlds only)

5 world kinds × 20 seeds = 100 worlds. The script reuses the real search loop unchanged (I compared it line by line). The raw output is in c3's scratchpad (`price_restarts.txt`), and the numbers below match it.

| Price per arrow | 0 | 2 | **4** | 6 | 8 |
|---|---|---|---|---|---|
| Mean F1 (20 restarts) | 0.883 | 0.911 | **0.917** | 0.916 | 0.907 |

| Restarts | 0 | 10 | **20** | 40 |
|---|---|---|---|---|
| Mean F1 (price 4) | 0.867 | 0.917 | **0.917** | 0.921 |

**What this shows:**
- **Price:** F1 is flat between 2 and 6, so 4 is justified exactly as `causal_kan.md` §5 asks. Price 0 adds false arrows (20 found vs 15 true in "general"), and 8 starts losing real ones.
- **Restarts:** restarts help (+0.05 over none), but 10, 20 and 40 are within noise. In 69 of 100 worlds no restart improved anything, though in a few the last improvement came late (up to restart 37 of 40).
- **Recommendation:** keep both, and update §5's "Status: neither number has been tested yet" (decision B3 below).

## 3. Decisions for you

### A. Architectural (not done)

| # | Proposal | Why | My view |
|---|---|---|---|
| A1 | **Drift for category variables:** make `ChangeFit` work on a `CategoryNode` (its layout and side nodes would need the change columns) | It currently raises "not handled yet" (change 3 in Part 1) | Needed before drift experiments on CausalArena, which has nominal variables. Medium effort |
| A2 | **Drift surfaces cap:** `ChangeFit` screens before and after separately and takes the union, so a node can get up to 4 surfaces against the limit of 2 (confirmed in the code, `change.py:56–62`) | Inconsistent with discovery, and costs more freedom | Cap at 2 (the best by score) rather than pool. Pooling would miss a sign flip, which is why the union was chosen. Small change, but it changes drift results, so it's your call |
| A3 | **Use interventions downstream:** in both local obs+int files *every* intervention target is a root (I confirmed this: 3 roots in each file, set on about 67 rows each). So kairos' current use (drop a variable's own intervened rows) cannot orient anything. The information is in which *other* variables shift with C, CD-NOD-style | Potentially the biggest gain in the obs+int regime | A new score component. Check the other 48 scenarios' targets first (needs a download). Worth a look in the second semester, not now |
| A4 | **Three-parent gate** (mortgage: a wrong graph is about 1,589 points ahead) | Known limit: surfaces take two parents | Needs a new term kind. Not a quick fix |

### B. Small (my recommendation in bold, I can do them on your OK)

| # | Item |
|---|---|
| B1 | **Surface level:** surfaces average zero along each row and column, but not overall when the parents are dependent (−0.063 in a5's check, the same as mgcv `ti()`). So "the constant holds the level" holds exactly only for curves. **Add one sentence to `causal_kan.md` §3.3** (rather than changing the stored constant) |
| B2 | **nSHD = SHD / (d(d−1))** in `report.py`, as on the leaderboard (c3 verified the formula against its numbers). Needs the variable count passed to the score. **Yes, small.** Correction to c3: failed runs are *not* silently dropped. The summary already has a "failed" count per method |
| B3 | **`causal_kan.md` §5:** replace "Status: neither number has been tested yet" with the sweep in Part 2, and add c3's script as `diagnostics/worlds/price_restarts.py` so it is reproducible. **Yes** |
| B4 | **Broken links:** `causal_kan.md` (l.676, l.763) and `src/causal_model/TYPES_AND_NOISE_PLAN.md` point to `HANDOVER.md`, which was removed in commit `91a40f8`. **Remove or replace those references.** Also **move `TYPES_AND_NOISE_PLAN.md` (partly superseded, per its own header) from `src/` to `docs/`** |
| B5 | Category variables in drift: add to `causal_kan.md` §6 / §8 that they are not supported yet (until A1) |
| B6 | SID metric (leaderboard reports it). **Skip for now:** the leaderboard ranks by F1 |

## 4. Claims I rejected or could not confirm

- **c3:** "report.py drops failed runs instead of counting them". **Rejected:** a `failed` column exists. Only the leaderboard-style *rate* is missing.
- **a5:** scale check 5 as reported (−332.60 = −332.60) did not reproduce from the saved script, which includes noise-shape gains. **Confirmed independently** with my own script (−482.330 = −482.330), so the claim holds.
- **c3:** the F1/SHD cross-check over 3,000 random pairs was run inline and not saved. I checked the scoring code by reading it and with a hand example instead. It is correct.
- **Not rerun by me:** the 100-world price/restart sweep (about an hour). I checked that its script uses the real search loop and that the reported numbers match its output file.
- **Leaderboard protocol** (how undirected edges are handled, background knowledge, number of replicates): not stated on the page. **Now answered in Part 5** (the paper's Appendix B).

---

# Second round (same day): running the benchmark and fair comparisons

*Reviewers:*
- *master-thesis-a5: protocol, code and submission; owns `src/benchmarks/causal_arena/`.*
- *master-thesis-c3: fair comparison, then review of a5's diff and the tests.*

*Sources:*
- *paper arXiv 2609.11897, Appendix B;*
- *dataset repo `LAMDA-Tabular/CausalArena`;*
- *public Space `LAMDA-Tabular/CausalArena-leaderboard`, its `index.html` payload.*

*The Space link you gave (`Jupiter7321/...-private`) is an older draft. Its footer says "Private draft: verify before public release". Numbers below come from the public Space.*

## 5. Running the benchmark: accurate comparison and submission

### 5.1 The official rules (each from the source, checked by me)

| Rule | Source | Our code |
|---|---|---|
| **Pairs without a direction** (PC, GIES) are pointed at random, one fixed seed per file | Paper B.2 | Already the case (`found.py`). The seeds aren't published, so single directions can't match exactly |
| A **turned arrow counts once** in SHD | Not in the paper. Axiom's accepted submission says so. I recomputed one of its files: 3 turned + 0 extra + 26 missing = 29 = its score; counting twice would give 32 | Already the case |
| **nSHD** = SHD / (d(d−1)) | Paper B.2 | **Added** |
| **Averages:** each world's 5 replicates first, then over worlds | Paper B.1 | **Changed** (it used to average over files directly) |
| A **failed run counts as an empty graph** (F1 0, SHD = number of true arrows), never dropped | Paper B.1 ("never silently removed"). On the board, PC has F1 0 in 20 cells: tp 0, fp 0, fn 31 in one I opened | **Changed** (it used to leave failures out of the means) |
| **Inputs:** "Every method wrapper receives standardized tabular inputs". Intervention flags are allowed; methods that don't read them are scored on observational data only | Paper §4.5, B.1 | PC is now exported for `obs` only. Kairos: see 6.3 |
| **Pools:** the paper's averages use all 1,200 worlds. Only 600 are public | Paper §7.2 | Every report now says "public half only" |
| **One hour per graph** | Paper B.3 | **Not enforced** (decision E1) |

### 5.2 What changed in the code (a5; reviewed by c3 and by me)

All uncommitted, in `kairos/`. pytest: **153 passed** (142 + 11 new tests by c3); I reran it.
- **All three test sets:**
  - `scenarios.py`, `data.py`: semantic (as before), formula and synthetic (500 made-up worlds, 10 to 100 variables). Synthetic files have a different layout: their `mask` *is* the intervention flags. In semantic and formula files `mask` is all ones and the flags are in `x[...,1]`.
  - New options `--families` and `--sizes`.
- **Scores (`scoring.py`, `report.py`):**
  - nSHD.
  - Per-world means first.
  - Failures scored as empty graphs, through one code path (`Report.measures`) used by the summary, the CSV and the export.
  - Results grouped by test set and regime.
- **Submission export (`export.py`, new):** `--export` writes one folder per method, in the official layout:
  - `manifest.json`
  - `summary.csv`
  - `predictions/*.npz` (adjacency, node order)

  Fields only you can fill are marked "FILL IN before sending": version, link, licence, contact, hardware.
- **Leaderboard comparison (`reference.py`, new):** `--reference` downloads the public board's page once. It prints our per-world numbers next to theirs (semantic and formula) and the public-half average.
- **Kairos ablation:** `kairos-standardised` gets only the standardised table, as the other methods do. It works out variable types from the number of distinct values (2 → yes/no, up to 10 → ordered, more → continuous). This makes kairos follow the protocol strictly.
- **My change:** `--no-roots-given` skips the diagnostic "roots given" pass. That pass gives kairos the true root variables and is never part of the protocol, so skipping it halves the time of a full run. Smoke-tested; README updated.

### 5.3 How accurate is it? (checked by me)

- **Our PC vs the board's PC, world by world** (5 replicates, obs-only):
  - a5, 20 worlds: mean F1 **0.302 vs 0.302**, SHD 32.2 vs 32.1, largest single gap 0.075.
  - My own run, 4 different worlds: 0.216 vs 0.224, largest gap 0.022.
  - a5 also compared arrow by arrow on 4 worlds: every difference is on a pair PC left without a direction, which is pointed by a random seed. So the rest matches.
- **Failures match:** our PC fails on the same formula worlds where the board gives PC an empty graph. On 3 of them the SHDs match the true-arrow counts exactly (32, 37, 35).
- **Synthetic:** the board publishes no per-world synthetic numbers, so synthetic results can only be compared with averages over all 1,000 made-up worlds (public and held-back). Not like for like.

### 5.4 Running it

From `kairos/`:

    # protocol runs only, semantic + formula (no "roots given"):
    PYTHONPATH=. venv/bin/python -m src.benchmarks.causal_arena.run --families semantic formula \
        --methods kairos-standardised kairos pc-fisherz --no-roots-given --reference --export
    # the same in the background, 5 files at a time:
    WORKERS=5 bash scripts/run_causal_arena.sh --families semantic formula --methods kairos-standardised --no-roots-given --export

| Test set | Files (both regimes, 5 replicates) | Kairos time per file | Total for one kairos method |
|---|---|---|---|
| semantic | 500 | 20–90 s (a5's smoke runs) | ≈ 6–12 CPU-hours |
| formula | 500 | similar | ≈ 6–12 CPU-hours |
| synthetic, 10–50 variables | 4,000 | grows with size (not measured above 24 variables) | days |
| synthetic, 100 variables | 1,000 | **≈ 13 min** (one file, measured by a5 while the CPU was shared, so an upper bound) | **≈ 215 CPU-hours** |

**Recommended order:**
1. semantic + formula with `kairos-standardised` and `kairos`;
2. synthetic with `--sizes 10 20 30`;
3. 50 and 100 variables only if you want a submission that covers synthetic too.

### 5.5 Submitting

1. Run with `--export`. Folders appear in `<out>/submission/<method>/`.
2. Fill in the "FILL IN" fields in `manifest.json`. That includes `training_disclosure`: it already names the 2 worlds kairos was developed on (6.3).
3. Validate with the official tool. **Neither c3 nor I could run it:** Claude Code's auto-mode safety check blocked running a downloaded script. a5 ran it in its own session: "Validation passed" on 4 exports (PC semantic+formula with 15 failed rows; PC synthetic; kairos; kairos-standardised). I read the validator's code (it only reads files) and checked a fresh export against its rules by hand. To run it yourself:

       ! cd /private/tmp/claude-501/-Users-tiagosilva-Documents-Master-Thesis/82059598-3ae3-4341-a656-a7c3072155f7/scratchpad/arena/validator && cp ../validate_submission.py . && /Users/tiagosilva/Documents/Master_Thesis/kairos/venv/bin/python -I validate_submission.py ../my_pc/submission/pc-fisherz

   (validator sha256 `8ccc0525…af75c`. The scratchpad may be cleared later; the file is `tools/validate_submission.py` in the dataset repo.)
4. Open a pull request or Discussion on the dataset repo `LAMDA-Tabular/CausalArena` (their README). This is public, so it's your call.

### 5.6 Decisions for you

| # | Decision | My view |
|---|---|---|
| E1 | **One-hour limit per graph.** Not enforced: a run that takes longer just keeps going. Enforcing it needs each run in its own process with a deadline (`parallel.py`): an architectural change | Needed only if 100-variable worlds come close to an hour. At ≈13 min they don't, so **skip for now**. The export says "No timeout was enforced" |
| E2 | **Which kairos to report or submit:** `kairos` (also reads the variable types from `graph.json` and the original units) or `kairos-standardised` (exactly the official inputs) | **`kairos-standardised` as the headline**, `kairos` as an ablation row. a5's smoke run (5 files, not verified by me) has standardised 0–0.12 F1 lower |
| E3 | **Synthetic scope:** all 500 worlds (days) or up to 30 variables | Up to 30 first |
| E4 | **Edge scores** (AUROC/AP): kairos could give each arrow a score (its evidence gain) instead of 0/1 | Optional, a kairos-side change; later |
| E5 | **SID:** left blank. The board's "reachability" version isn't defined anywhere we found | Leave blank, as the schema allows |
| E6 | **Commit** the benchmark changes | Your call; nothing is committed |

Item B2 (nSHD) from Part 3 is **done**.

## 6. Fair comparisons

### 6.1 Verdict per method (c3; sources checked by me)

**What "fair" means here:** the method gets the same information as kairos, and none of its choices were made by looking at the benchmark.

| Verdict | Methods | Why |
|---|---|---|
| **Fair: the floor** | RandomRegress | Random-order control |
| **Fair, with a caveat** | GIES, PC, CDIS, IGSP (graph search); DAS, LiNGAM (functional); DAGMA, NOTEARS, NOTEARS-MLP, SDCD (optimisation) | Library defaults, "no hyperparameter search on benchmark labels" (B.4). Caveats: PC and GIES point undirected pairs at random, while kairos orients by its score; CDIS assumes hidden causes; fixed cut-offs (0.3 or 0.1); PC, DAS, LiNGAM, DAGMA and the NOTEARS methods are observational-only (obs+int is compared only with GIES, CDIS, IGSP and SDCD) |
| **Fair, but report in a separate group** | Arrow, AVICI, CauScale, CDFM, SEA (pretrained) | Pretrained on their own simulated worlds. The paper's audit (§6.2) finds their training covers 13–38% of CausalArena's world types, so part of the score can come from that overlap |
| **Not fair as a rival** (show only as a labelled reference line) | **FoundCause** | Its cut-off of 0.5 was picked "because it had higher average F1/SHD on the main, sample-size, and semantic/formula checks" (B.4), that is, on the benchmark |
| | **TabCausal** | Same four authors as CausalArena (paper bibliography; Hugging Face model card). Its repository history has "Add CausalArena TabCausal checkpoint" (2026-08-22) and a v3 checkpoint (2026-11-23), after the paper (2026-09-11). No training disclosure. Overlap isn't proven, but it can't be ruled out |
| | **Axiom** (submitted later, ranked 1st on the public board) | Its own disclosure: the author "has viewed the leaderboard and visible public metrics" |

**Every method gets the variable names.** The data files carry them, and their metadata also holds the true graph (`edge_list_with_type`). The paper doesn't say whether wrappers use either. So "no method uses names" can't be proven, only "the paper doesn't say so".

### 6.2 Recommended comparison set and its reference numbers (public half, world by world)

Mean F1 over the 50 public worlds in each cell, from the board's per-world results. c3 computed all of these; I recomputed six methods (GIES, PC, SDCD, DAS, FoundCause, TabCausal), which matched.

| Method | Semantic obs | Semantic obs+int | Formula obs | Formula obs+int | Public board (overall) |
|---|---|---|---|---|---|
| GIES | 0.531 | 0.537 | 0.462 | 0.508 | 0.502 |
| CDIS (optional) | 0.377 | 0.378 | 0.222 | 0.218 | 0.326 |
| SDCD | 0.366 | 0.370 | 0.278 | 0.289 | 0.345 |
| PC | 0.322 | – | 0.204 | – | 0.276 |
| RandomRegress | 0.260 | – | 0.196 | – | 0.246 |
| DAS | 0.217 | – | 0.162 | – | 0.237 |
| *FoundCause (reference)* | *0.626* | – | *0.523* | – | *0.592* |
| *TabCausal (reference)* | *0.417* | *0.446* | *0.465* | *0.527* | *0.476* |

**Why this set:**
- GIES is the closest rival: a score-based search that uses interventions, like kairos.
- DAS fits curves (splines) per arrow, the closest model type to kairos.
- PC is the classic constraint-based method.
- SDCD is an optimisation method that uses interventions.
- RandomRegress is the floor.

The "public board" column covers synthetic too, so it isn't directly comparable with a semantic+formula-only run.

### 6.3 Kairos against the same rules (c3's check, verified by me)

| # | Finding | What to do |
|---|---|---|
| K1 | Kairos read each variable's **type** from `graph.json` (`measurement_scale`), which no official wrapper gets. On 2 worlds, 44 of 46 types can be worked out from the data; only category vs ordered cannot | Fixed by `kairos-standardised` (E2) |
| K2 | Kairos got values in their **original units** (de-standardised with the file's metadata). The others get standardised values | Same |
| K3 | Kairos uses the **intervention flags**: allowed (§4.5). Compare obs+int only with GIES, CDIS, IGSP and SDCD (and the pretrained AVICI, CauScale and TabCausal) | – |
| K4 | **Price 4 and 20 restarts** were tuned on made-up worlds only (a search of `diagnostics/worlds` finds no CausalArena reference) | Say so in the thesis |
| K5 | **Kairos's design was shaped on 2 public worlds:** mortgage (`TYPES_AND_NOISE_PLAN.md`: "measured 2026-11-18"; "lowered F1 in 7 of 8 runs") and medication (`diagnostics/smoke/`). They are in effect a development set | **Report them separately** from the other 48. Already in the export's training disclosure and the README |
| K6 | The **"roots given"** pass gives kairos the true roots | Diagnosis only. Never in thesis tables; `--no-roots-given` leaves it out |

### 6.4 What the thesis must say

1. Scores are on the public half, against the board's per-world numbers, not the paper's headline averages.
2. Which kairos is the headline (E2), and the ablation if both are shown.
3. Mortgage and medication were used during development (K5).
4. Price and restarts come from made-up worlds only (K4).
5. "Roots given" results, if shown at all, are diagnostic.
6. PC and GIES point undirected pairs at random; kairos must orient every arrow.
7. Pretrained scores may partly reflect training overlap (§6.2). FoundCause's cut-off and TabCausal's authorship, as above.

### 6.5 Not verified by me

- Kairos's smoke F1s and its 100-variable timing: a5's numbers; I didn't rerun kairos.
- The official validator run: a5's session only (5.5).
- The 13–38% training-coverage figures are the paper's own audit; nobody re-checked them against the seven original papers.
