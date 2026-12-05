# Literature Review: Revision Plan

*Written 2026-11-29. Sources: a cross-review by two Claude sessions (a5 reviewed the first half of `text/3-literature-review.tex`, c3 the second half, and each critiqued the other's findings), plus my own evaluation. I checked every quoted line against the file. No `.tex` or `.bib` file has been changed.*

**Status (2026-11-29): applied with your decisions.**
- Restructure (Part 2, B1–B4) and quick fixes A1 and A3–A10: done in the text.
- D4: the "This work" row is left empty.
- B5, every C task, D1–D3, E and the Part 5 checks: added as `% DRAFT` / `% CHECKED` comments in `text/3-literature-review.tex`.
- New BibTeX entries are in `references-to-check.bib`, which is not loaded.
- The build passes with no undefined references.

**How to use this file:** answer the decisions in Part 1 first, because some later tasks depend on them. Then go through the phases in order. Each task has an ID so you can say "do A1–A6" or "skip C9".

Priorities: **must** = an error or a gap an examiner would catch · **should** = clearly improves the review · **optional** = nice to have.

---

## Part 0: Verdict in one paragraph

Both reviewers support the restructure (7 subsections instead of 9, each matching a column of the comparison table). Both say the most serious problems are these four:
1. **Gap text missing:** nothing follows the comparison table, so the review never states the research gap.
2. **Uncited papers:** Chapter 1 cites two fairness-of-recourse papers (Gupta 2019, Barrainkua 2026) that the review never discusses and the bib doesn't contain.
3. **Closest prior art missing:** the nearest earlier work on "which causal mechanism changed" (Budhathoki et al. 2021) is absent.
4. **Table contradictions:** a few table cells contradict the text, and the "This work" row claims things that are only partly built.

The paragraphs you have written are mostly sound. The fixes are small, apart from four places where a reviewer suggests cutting or replacing your own prose. Those are left to you (Part 1).

---

## Part 1: Decisions for you

| ID | Question | Options | My recommendation |
|---|---|---|---|
| **D1** | Olson et al. 2021 paragraph (l.138–151, Atari reinforcement learning). It is the longest paragraph in Data-Manifold Methods and the furthest from tabular recourse about people. | (a) keep as is · (b) cut to 1–2 sentences · (c) replace with CRUDS (`downs2020cruds`, already in bib) | **(b)**: keeps your text and frees space |
| **D2** | CD-NOD bullet list (l.340–363) explains orientation rules, Meek rules and KPCA in detail. Only "it flags which variables' mechanisms change, in batch, at O(N³) cost" matters for your gap. | (a) keep · (b) keep the first bullet's idea as 2–3 sentences, cut the rest | **(b)**, since the detail belongs in Background if anywhere |
| **D3** | The **Unc.** column (does a work measure uncertainty?) has no text behind it. | (a) a new sub-subsection "Recourse under causal uncertainty" (what the reviewers proposed) · (b) **one paragraph** added to the existing "Causal Constraints and Recourse as Interventions" (`karimi2020algorithmic` is already there) plus Dominguez-Olmedo et al. 2022 · (c) drop the column | **(b)**: same coverage, no new heading. Keep the column, because your per-edge uncertainty bands are what decide that an edge changed |
| **D4** | The "This work" row (l.497) marks Time, Loc. and Unc. as done (✓) and Online as planned (∘). `kairos/` detects changes **in batch, between two windows**, not on a stream. | (a) mark Time/Loc./Unc. as ∘ too · (b) keep ✓ and add to the caption "✓ = done in batch between windows; ∘ = planned" | **(b)**: it is accurate and shows progress |
| **D5** | How much new reading to take on before January (the deadline is January 2027; Chapter 1 is planned for 4–10 Jan). | (a) core list only (Part 3, marked ★) · (b) core + optional | **(a)**, adding optional papers only if time allows |
| **D6** | The title, "Towards Fair Algorithmic Recourse with KANs", doesn't mention drift, though drift is now about half the review. | (a) keep · (b) revisit after the gap text (task D1) is written | **(b)**, as the comment in `main.tex` already says |

**DECISIONS - PART 1**
D1 - Keep as is; D2 - Keep as is; D3 - Perform (a); D4 - For now, keep kairos' row empty i will fill it close to the delivery; D5 - (a); D6 - (b)

---

## Part 2: Target structure

```
2.2 Literature Review                      opening paragraph rewritten (A7)
 2.2.1 Counterfactual Search Methods        unchanged + Ustun 2019 (C1) + CARLA sentence (C11)
        Exact Solver-Based · Gradient-Based · Evolutionary and Surrogate-Based
 2.2.2 Plausibility and Causal Consistency  unchanged + uncertainty paragraph (D3)
        Data-Manifold · Causal Constraints and Recourse as Interventions
 2.2.3 Fairness of Recourse
        [existing text] + Gupta 2019, Barrainkua 2026 (C2, C3)
        Fairness Over Time and Under Shift   NEW: Fonseca moved here (B3), Bell 2025,
                                             equal improvability, delayed impact, causal shift views
 2.2.4 Recourse in a Changing World         was "Recourse and Causal Models Under Drift"
        Recourse That Breaks Over Time       existing "Recourse in a Changing World" text
        Recourse That Causes Its Own Drift   unchanged
 2.2.5 Locating and Explaining Change       NEW grouping, ordered general → specific
        Detecting and Explaining Drift       blank section moved here
        Attributing Change to Mechanisms     NEW: Budhathoki 2021, Komnick 2026
        Learning Causal Structure from Change  moved from 2.2.4 (unchanged text)
        Tracking Causal Models Online        blank, moved from 2.2.4
 2.2.6 Readable Models                      merge of two subsections
        Additive Models with Interactions    blank section
        KANs as Structural Equations         existing "Readable Structural Equations" + Valencia, Priyadarshini
 2.2.7 Comparison and Research Gaps         table regrouped + NEW gap text
```

**Why this order:** it follows your argument. First, how recourse is found and kept realistic (2.2.1–2.2.2). Then whether it is fair (2.2.3), and how it breaks when the world changes (2.2.4). Then how to find *what* changed (2.2.5), and which representation makes that change readable (2.2.6). The gap (2.2.7) falls out of the table. Each subsection supplies one or two table columns: Rec./Causal → 2.2.1–2.2.2, Fair → 2.2.3, Time → 2.2.4, Loc./Online → 2.2.5, Read. → 2.2.6.
**DECISION**
I Accept the new ordering. Don't change content just restructure.
---

## Part 3: Tasks by phase

### Phase A: Quick fixes (no new reading, about 1 hour)

| ID | Where | Change | Why | Priority |
|---|---|---|---|---|
| A1 | Table l.471, `joshi2019towards` | Causal (✓) → blank | Text l.160–162 says they "do not model causal relationships between features" | must |
| A2 | Table l.497 + caption | Apply decision D4 | The row must match what is built | must |
| A3 | l.89, DiCE | "assumes a differentiable and static model" → drop "and static" | l.264 already says all earlier works assume a fixed world | should |
| A4 | l.281, De Toni | "One of the most relevant works on recourse in changing environments is" → "The closest work to this thesis is". End the paragraph by naming the two gaps it leaves: it does not say *which* mechanism changed, and it ignores fairness. | You treat it as your main competitor, and the text should say so | should |
| A5 | l.226, CERTIFAI | "burden, the expected distance to the counterfactual for a group" → "…the average distance to the counterfactual among the members of a group who received the unfavourable decision" | Gupta and Barrainkua (C2, C3) argue about exactly this definition | should |
| A6 | l.367 | "Both also rule out most hidden confounders" → "CD-NOD allows only hidden confounders that change with the time index; Perry et al. assume there are none (causal sufficiency)" | More precise | should |
| A7 | l.7–13 opening + l.264 drift intro | Rewrite after Phase B: "This section", list all seven subsections, and fix "three steps" (the NOTE at l.262 already flags it). **I draft, you approve.** | Both reviewers' must-fix #1 | must |
| A8 | Comments in `1-introduction.tex` l.13 and `2-background.tex` recourse comment | `wachter2018counterfactual` → `wachter2017counterfactual` (the key that exists in the bib) | It is in a comment today, but it would break the build once uncommented | optional |
| A9 | l.364 | Point back to Background (`sec:bg-drift`) for the sparse mechanism shift hypothesis instead of explaining it again | Background l.631 already covers it | optional |
| A10 | l.153–164, REVISE | Move the "diagnostic" sentence before "Identified limitations include" | Every other paragraph gives the contribution first, then the limitations | optional |

**DECISION**
Accept all suggestions except for A2 which you should refer to D4's decision
### Phase B: Restructure (moves only, your text unchanged)

| ID | Change |
|---|---|
| B1 | Rename and regroup headings as in Part 2 (heading moves plus `\label`s; existing `\ref`s keep working) |
| B2 | Move "Learning Causal Structure from Change" and "Tracking Causal Models Online" under 2.2.5 |
| B3 | Move the Fonseca 2023 paragraph (l.246–250) to open "Fairness Over Time and Under Shift". It measures recourse *reliability*, not fairness (its Fair cell is correctly blank), so it motivates that sub-subsection rather than sitting among the fairness criteria |
| B4 | Merge "Interpretable Additive Models" + "Readable Structural Equations" into 2.2.6 |
| B5 | Write short framing sentences for the new or renamed containers (2.2.4, 2.2.5, 2.2.6), plus one closing sentence at the end of 2.2.1, 2.2.2 and 2.2.3 that ties back to the thesis (e.g. "None of these works asks whether recourse stays fair when the causal mechanisms themselves change"). **I draft, you approve.** Write the closing sentences *after* the gap text (D1) so the wording matches |

**DECISION** 
Accept the suggestions

### Phase C: New content

★ = core reading (decision D5). "bib?" says whether the entry already exists.

| ID | Section | Paper(s) | What to say | bib? | Priority |
|---|---|---|---|---|---|
| C1 | 2.2.1, before Russell | ★ Ustun, Spangher & Liu 2019 | Integer programming for linear classifiers, immutable vs. actionable features. It coined "recourse" and audits it across age groups. Table: Rec ✓, Fair (✓) | yes | should |
| C2 | 2.2.3, after CERTIFAI | ★ Gupta et al. 2019, *Equalizing Recourse across Groups* | The first group-level criterion (equal average distance to the boundary), not causal | **no** | must |
| C3 | 2.2.3, after von Kügelgen | ★ Barrainkua, De Toni, Lozano & Quadrianto 2026 (AAAI, vol. 40(24), pp. 19693–19701) | Proposes MISOB, a training method that minimises the *worst-case* social burden across groups, linking prediction fairness and recourse fairness. **De Toni co-authorship confirmed**, so say so: it places this thesis against that group. Cite the AAAI version (the arXiv v1 had a different title, "Who Pays for Fairness?") | **no** | must |
| C4 | 2.2.3 sub-subsection | ★ Bell et al. 2025 (already there), ★ Guldogan et al. 2023 (equal improvability, ICLR), ★ Liu et al. 2018 (*Delayed Impact of Fair ML*), D'Amour et al. 2020 (*Fairness is not Static*), ★ Singh et al. 2021, Schrouff et al. 2022 | Order: Fonseca → Bell → equal improvability → delayed impact → causal views of fairness under shift. Rezaei 2021 and Giguere 2022 are optional. **Kayastha "robust equal improvability" is dropped:** the only source found is a short research statement, not a peer-reviewed paper | no (except Bell) | should |
| C5 | 2.2.2 (decision D3) | ★ Dominguez-Olmedo, Karimi & Schölkopf 2022 (ICML) | Recourse that stays valid under uncertainty about the causal model, alongside `karimi2020algorithmic` | no | should |
| C6 | 2.2.5 Detecting and Explaining Drift | ★ Hinder et al. 2024 survey (Part B), ★ Hinder et al. 2023 (model-based explanations), Webb et al. 2018. Optional: Kulinski et al. 2020 (feature shift detection, a non-causal contrast) | Methods that say *where* the data changed, not just *that* it changed | no | should |
| C7 | 2.2.5 Attributing Change | ★ **Budhathoki, Janzing, Blöbaum & Ng 2021**, *Why did the distribution change?* (AISTATS, PMLR 130); ★ **Komnick, Lammers, Hammer, Vaquet & Hinder** 2026 (causal explanation of drift, Springer CCIS 2842). The author order is Komnick first, Hinder *last*: the comment in your `.tex` (l.~391) has it wrong | Budhathoki splits a distribution change into each causal mechanism's share, using Shapley values (a way of sharing credit among contributors). It compares two snapshots and has no recourse. This is the **nearest prior art** to "which edge changed". Table: Causal ✓, Loc ✓, Time (✓) | no | **must** |
| C8 | 2.2.5 Tracking Online | ★ Kummerfeld & Danks 2013 (LoSST), ★ Huang, Zhang, Gong & Glymour 2019 (ICML, state-space models), Hoang 2026 (in bib, KAN online learning). Optional: Song, Kolar & Xing 2009 | Learning or updating causal structure from a data stream | Hoang only | should |
| C9 | 2.2.5 or 2.2.6 | ★ Liu et al. 2025 KAN toy continual-learning example (`liu2025kan`) **and** ★ Yu, Yu & Wang 2024, *KAN or MLP: A Fairer Comparison* (KANs forget *more* than MLPs in class-incremental learning) | Present both sides. Spline locality is a *reason* to use sparse per-edge updates, not a guarantee against forgetting | liu yes, Yu no | should |
| C10 | 2.2.6 Additive Models | ★ Rudin 2019, ★ Lou et al. 2012 and 2013 (GA2M + FAST screening), Nori et al. 2019 (EBM/InterpretML), ★ Agarwal et al. 2021 (NAMs). CAM moves here from the existing text | The line your surfaces and screening come from: additive curves, then a few pair surfaces chosen by screening | **Rudin: no** (also cited in Ch.1) | should |
| C11 | 2.2.6 KANs | `valencia2026counterfactual`, `priyadarshini2026learning` (both in bib) | KAN counterfactuals and KAN fair representations, neither causal. Without them, l.447's claim "none… provides any connection to recourse" looks unaware of them. Also add that none of the KAN works updates equations online | yes | should |
| C12 | 2.2.1 opening | CARLA (Pawelczyk et al. 2021) | One sentence: the standard benchmark. Chapter 4 l.26 needs it in the bib anyway | **no** | optional |
| C13 | 2.2.3 | `ezzeddine2026fair` | In bib, never discussed. A short paragraph after von Kügelgen, or remove it from the bib | yes | optional |

**DECISION**  
Add this as comment text so that i can read the actual paper and review the content of your writting

### Phase D: Gap text and table

| ID | Change | Priority |
|---|---|---|
| D1 | Write 2–4 paragraphs after the table: **(1)** no row has Rec + Causal + Time + Loc together. **(2)** De Toni 2025, the closest work, fits its model once and does not locate the changed mechanism. **(3)** The localisation rows (Huang, Perry, Budhathoki, Komnick) produce no recourse. **(4)** The fairness gap as a two-by-two: *causal but static* (von Kügelgen, Barrainkua) versus *dynamic but not causal* (Bell, Liu 2025), with nothing in the causal-and-dynamic corner. End with the research questions, which then feed Chapter 1 | **must** |
| D2 | Regroup table rows to match Part 2. Add rows for every new paper (Ustun, Gupta, Barrainkua, Budhathoki, Dominguez-Olmedo, Komnick, Hinder, Valencia, Priyadarshini, and the rest from Phase C). Move Fonseca into the fairness-over-time group | should |
| D3 | `konig2026performative`: the bib year is 2025 (NeurIPS 2025). It renders correctly; rename the key only if you want consistency | optional |

**DECISION**  
Add this as comment text so that i can read the actual paper and review the content of your writting


### Phase E: Bibliography

Entries to **add** (none exist yet): Gupta 2019 · Barrainkua 2026 · Budhathoki 2021 · Rudin 2019 · Pawelczyk 2021 (CARLA) · Dominguez-Olmedo 2022 · Guldogan 2023 · Liu 2018 · Singh 2021 · Hinder 2023, 2024 · Komnick 2026 · Kummerfeld & Danks 2013 · Huang 2019 · Yu 2024 · Lou 2012, 2013 · Agarwal 2021 · plus any optional ones you choose.

To **settle**: `bell2024fairness` and `downs2020cruds` (in bib, never cited; they don't print). Cite or remove them. CRUDS depends on decision D1.

Fetch each new entry from the publisher or DBLP rather than typing it by hand. The reviewers named these papers from memory.

**DECISION**  
Add this as comment text so that i can read the actual paper and review the content of your writting
---

## Part 5: Checks against the papers (not yet done)

Checked against the files by me: every quoted line above, the Joshi contradiction, the missing bib keys, the Wachter key, the uncited `bell2024fairness`/`ezzeddine2026fair`/`downs2020cruds`, the König year, and that `kairos/` has a batch drift module but no online layer.

### Verified against the sources (2026-11-29)

**Every new paper the reviewers suggested exists**, with the authors, venue and topic they gave: Gupta 2019, Barrainkua 2026, Budhathoki 2021, Dominguez-Olmedo 2022, Guldogan 2023, Yu 2024, Huang 2019, Komnick 2026, the Hinder 2023 and 2024 papers, Kummerfeld & Danks 2013, Webb 2018, Singh 2021, Schrouff 2022, Rezaei 2021, Giguere 2022, Liu 2018, D'Amour 2020, Song 2009, Kulinski 2020, Lou 2012 and 2013, Agarwal 2021, Nori 2019, Rudin 2019 and CARLA 2021. There were three corrections:
- **Kayastha 2025** (robust equal improvability): the only trace is a short research statement. Dropped from C4.
- **"Hinder et al. 2026"** is really Komnick et al. 2026 (Hinder is the last author). See C7.
- **Gupta 2019:** sources disagree on the author list. Some include Venkatasubramanian. Take the BibTeX from the arXiv record.

A bonus find for C9: *Kolmogorov-Arnold Networks Still Catastrophically Forget but Differently from MLP* (AAAI 2025). Plain KANs forget more than MLPs, but can do better when combined with continual-learning strategies. It is a good companion to Yu 2024.

**Claims about your existing text, checked in the papers:**
- **ROAR (l.300), "bounded by a 1-Lipschitz function":** c3 was **wrong**. The paper's own proof sketch says "we can bound the cost difference … by a 1-Lipschitz function", so your sentence follows the paper. Lipschitz is not an assumption. The theorem covers linear models only. A clearer, optional wording: "and, for linear models, bound how much more a robust recourse costs than a non-robust one". **optional** (was should)
- **Rawal 2020 (l.308), "causally generated recourse is not immune to it":** **supported**. The abstract says updates invalidate recourse "including causal recourse generation algorithms". Keep the clause and the table's Causal (✓). **no change** (c3's suggestion dropped)
- **Liu 2025 (l.327), "recourse costs falling by around 70%":** **misleading**. The paper's introduction says "reduced by around 70%", but its results section says the cost is "70% or lower *than* top-k", which means a reduction of *at least 30%*, not 70%. Suggested wording: "with recourse costs at most about 70% of the baseline's", or drop the number. **should** (stronger than before)
- **MACE (l.60), "provably optimal distances":** **partly right**. The abstract says exactly this, but the method is optimal only up to a chosen tolerance ε, found by binary search. Suggested wording: "provably within a chosen tolerance of the optimal distance". **optional**

### Still to check (not done)
- **DACE (l.49–55):** does the paper also cover MLPs? Check the 519/600/22–34 s figures. optional
- **MOC (l.108):** check "at most 40 features". optional
- **Olson (l.138–151):** check "blinded to its own ship's position" (only if D1 = keep). optional

**Decision** Check this and add as comment so that i can change it myself

---

## Final
Apply the changes step by step as i told you in the **Decision** after each phase.
