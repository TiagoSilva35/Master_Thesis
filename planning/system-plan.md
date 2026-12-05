# Kairos: plan for the whole system

*Written 2026-12-03 and revised the same day after two rounds of review by another session
(`arch_reviewer`: 12 points, then 7). The changes are listed in Section 12. This is a plan only: no code
was changed.*

*Sources: `kairos/docs/causal_kan.md` (the causal model as built), the decks in `presentations/` (the
intended scope, mostly `architecture/presentation_full.tex`), the literature review
(`literature_review/text/3-literature-review.tex`, especially "Comparison and Research Gaps"), the open
items in `planning/kairos-review/plan.md`, and the code of `drift/change.py` and `nodes/node.py`.*

---

## 0. Summary

**What the thesis has to show.** Not that a causal KAN can be built: KaCGM and CAM already do that. It
has to show that a causal model you can read one edge at a time can do three things:

1. say **which mechanism changed**;
2. keep the recourse it already gave **valid**, by changing only the parts of the model that really
   changed, so that promises are not broken by noise;
3. say whether the change made recourse **less fair**, and through which edge.

These are the three research questions suggested at the end of the literature review.

**Where things stand.** Component 1, the causal model (kairos), is built and tested: the graph search,
curves, surfaces, scales, the noise model, yes/no, ordered and category variables, and a batch change
test (`ChangeFit`). Nothing else from the architecture deck is built: counterfactuals, the classifier,
the recourse search, the action store, the monitor and the online learner.

**What I recommend, in order:**

1. **Freeze the causal model now.** Fix only what the other parts need, and rerun the drift numbers that
   predate the 25 November rewrite.
2. **Build a thin end-to-end loop first, in batch, on world 1.** This is a "walking skeleton": every part
   exists in its simplest form, and the parts are connected.
3. **Make it online with two bounded windows of people per variable.** `ChangeFit` is the **test**. The
   **commit** is sparse: only the flagged terms and the node's constant are refitted, and every other
   term stays exactly as it was. Today's `ChangeFit` cannot be committed as it is, because its "after"
   node moves every term (5.4). The commit also **waits** until enough people have arrived after the
   flag, so that it is fitted on the new regime only. Otherwise one change turns into a series of
   commits.
4. **Then the action store and the monitor.** At each commit the store rechecks every issued action;
   this is exact and cheap. The monitor measures the fairness gaps and splits a change in a gap between
   the terms that changed and the change in who the people are.
5. **Then the experiments,** on simulated worlds and on CausalArena SCMs with drift added. Keep the
   worlds used for tuning apart from the worlds used for reporting, and stay within the compute budget
   of 6.5.

**Where this plan departs from the architecture deck.** Each time it moves to something simpler or
already tested:

- the change test is `ChangeFit`, which is already built and checked against false alarms, instead of
  the group lasso, whose λ, λ₂ and γ are set by hand;
- the recourse search tries every small set of actionable variables over a grid of values, instead of
  a gradient search;
- every issued action is rechecked at each commit, instead of only the ones a change could touch;
- running totals (exact online statistics) become a stretch goal, because windows already meet the
  online requirement.

**Validity has a margin by default.** The cheapest action that passes sits right at the threshold, so
any small move would flip it. Each action must therefore pass under at least 90% of the curves the data
still allow (5.3).

**The January report** needs Chapter 4: the problem, the architecture and the experimental design.
Sections 3, 4 and 6 are written so they can become that chapter.

**Decisions for you** are in Section 8. Each one comes with my recommendation.

---

## 1. Where things stand

### 1.1 Built: the causal model (component 1)

| Part | State | Evidence |
|---|---|---|
| Graph search (add, remove, reverse; price 4 per arrow; 20 restarts) | built | mean F1 0.917 on 100 made-up worlds (5 kinds × 20 seeds); price and restarts tested (kairos review, 2026-11-29) |
| Equations: curves, levels, surfaces, scale, noise size and shape; yes/no, ordered, category nodes | built | 153 tests, checked against independent references |
| 95% bands | built | coverage 97–100% on average (2026-11-11) |
| Batch change test `ChangeFit` | built, with four gaps for online use (5.4) | caught 20/20 real changes with 0–1 false alarms in about 120 checks (2026-11-11). **This predates the rewrite: rerun it in M0.** No change was flagged in 0/20 runs where nothing changed (2026-11-29) |
| CausalArena benchmark | ready; the full run is not done | smoke runs only; the mortgage graph is still wrong (a three-parent gate) |

### 1.2 Planned in the decks, not built

| Part | Job | State |
|---|---|---|
| Classifier | accept or reject: the Y equation plus a threshold | not built (the Y node exists) |
| Counterfactual generator | for a rejected person, the cheapest action that works | removed on 2026-11-11; comes back with the recourse search |
| Action store | keeps every issued action and rechecks them when the model changes | not built |
| Learner | online: watches the stream and commits a change when the evidence is strong | prototyped, then removed; only the batch `ChangeFit` exists |
| Monitor | curves, group gaps, and the edge behind a gap | not built |
| Fairness policy | the protected attribute, and which routes are legitimate | taken out of the model on purpose (2026-11-11); it belongs in the search and the monitor |

### 1.3 What the literature review says is missing

| Need | Closest work | What it leaves open |
|---|---|---|
| Recourse that accounts for a changing world | De Toni et al. 2025 (T-SAR) | the estimator is fitted once; it does not say which mechanism changed; no fairness |
| Repairing recourse over time | Kostrzewa et al. 2026 | no causal model; only small synthetic data |
| Saying which mechanism changed | Budhathoki et al. 2021; Komnick et al. 2026; CD-NOD; Perry et al. 2022 | batch only; they name variables, not edges; no recourse |
| Fair recourse | von Kügelgen et al. 2022 (causal); Barrainkua et al. 2026; Bell et al. 2025 (over time) | nobody asks whether fair recourse stays fair when a mechanism changes |
| Acting on causes | König et al. 2026 | one step only; the SCM never changes |

---

## 2. The claim and the research questions

These are the research questions suggested at the end of `3-literature-review.tex`, with the part of the
system that answers each.

| RQ | Question | Answered by | Main evidence |
|---|---|---|---|
| RQ1 | Can a causal model that is readable edge by edge locate which mechanisms changed, with a measure of uncertainty, from a stream? | Learner and causal model | how often the right terms are flagged and wrong ones are not; delay before a flag; false alarms |
| RQ2 | When only some mechanisms change, can recourse be kept valid by changing only those parts of the model, at lower cost than refitting everything? | Learner (sparse commits), action store, recourse search | share of promises kept over time; repairs made when nothing really changed; refits and searches run |
| RQ3 | Does recourse that was fair before a change stay fair after it, and can the located change explain why not? | Monitor | group gaps over time; whether the gap is blamed on the right term, when several terms and the population change at once |

**How to present the model.** The causal KAN is the way the model is written, not the new idea. Say it
plainly: each equation is a sum of one curve per edge. That is a KAN with no hidden layers (KaCGM's KAAM
variant) and also a spline CAM. What is new is what the system does with that readability when the
world drifts.

**The "This work" row of Table `tab:lr-comparison`** (your decision D4 was to fill it in close to
delivery). This is which part earns each mark:

| Column | Earned by |
|---|---|
| Rec. | the recourse search (5.3) |
| Causal | the causal model (5.1) |
| Fair | the monitor (5.6). It measures fairness; it does not enforce it |
| Time | the learner (5.4) |
| Loc. | `ChangeFit`'s gain for each term |
| Read. | the curves, surfaces and change curves |
| Unc. | the bands, the evidence, and validity as a probability (5.3) |
| Online | the learner with bounded windows (one pass, bounded memory) |

---

## 3. The problem, stated precisely (for Chapter 4, §Problem Formulation)

**In plain words.** A bank decides on loans with a rule built on a causal model of how people's features
cause each other and the outcome. A rejected person is given an action, such as "raise your income to
2.5". The world keeps changing. When the person comes back after acting, will the bank's rule at that
moment accept them, and did the action really make them more likely to repay? The system has to keep
its promises where it can, notice when it cannot, and tell whether the broken promises fall more on
some groups than on others, and why.

**In symbols** (notation of §2.1.1 of the report):

- **The world at time t** is an SCM M_t with equations x_j := f_{j,t}(pa_j, u_j). Between two times only a
  few of the f_j change. This is the sparse mechanism shift hypothesis: an assumption to test, not a fact.
  A person keeps their own noise u when a mechanism changes (D5).
- **The model at time t** is kairos' estimate M̂_t, with a version number. The noise it recovers for a
  person, z, is **not** the true u. z comes from the model's equations, u from the world.
- **The decision** is h_t(x) = 1 if P̂_t(Y = 1 | pa_Y(x)) ≥ τ. The threshold τ stays fixed over time. In
  the experiments each method is a whole bank, so h_t is that method's own rule at time t.
- **Recourse at time t** for a rejected person x^F:

      a*_t = argmin over a in A(x^F) of c(a; x^F)   such that   the action passes with margin (5.3)

  The person after action a, x̂^SCF_t(a), is computed in M̂_t with the recovered noise z: recover the
  noise, apply the action, recompute what follows.
- **Three kinds of validity** at a later time t′, for an action a issued at t:
  1. **Believed:** x̂^SCF_{t′}(a), computed in M̂_{t′} from the stored z, is accepted by h_{t′}. This is
     what the system can see and act on.
  2. **Decision validity (the headline):** the person's true values after acting, x^SCF_{t′}(a) from
     the true M_{t′} and the true u, are accepted by the bank's rule h_{t′}. Did the promise hold?
  3. **Outcome validity:** under the true M_{t′}, the person's true chance of Y = 1 after acting is at
     least τ. Did the action really help? This is the "improvement" in König et al.

  The gap between 1 and 2 measures how wrong the model is about this person. 2 and 3 can only be
  computed in simulation.
- **Fairness at time t**, for groups s: the gap in mean cost among rejected people, the gap in the share
  of promises kept, and the gap in repair cost (5.6).
- **The task**, from the stream:
  1. locate the changed terms of M̂ and change only those;
  2. find the broken promises;
  3. repair them at the least extra cost;
  4. report the gaps, and how much of a change in a gap each changed term, and the change in the
     population, explains.

**Toy example.** Use the running example of §2.1.5 ("Drift in a causal model"). The savings equation
changes from 0.5·X1² to 0.4·X1², and Y's equation stays the same. For the classifier this is only
covariate shift, so it needs no update. Yet the action "raise income to 2.47" stops working, because
2.52 is now needed. The system should flag income → savings, refit only that curve and the savings
constant, find this person's broken promise in the recheck, and repair it to 2.52 (plus the margin).

---

## 4. The system

    people arrive: features now, outcome later
           │
           ├──────────────► Learner ─── commit ───► Causal model (kairos, every version kept)
           │                   │                      ▲          ▲          ▲
           ▼                   │ Change               │ reads    │ reads    │ reads
      Classifier ── rejected ──┼──► Recourse search ──┘          │          │
      (Y node + τ)  ▲          │         │ action                │          │
           └────────┼──────────┤         ▼                       │          │
                    │          └──► Action store ── recheck all, repair ┘   │
                    │                    │ results                          │
                    └──── reads ─── Monitor ◄───────────────────────────────┘
                                 (gaps by group; which term explains them)

**Rules** (kept from the deck):

1. Only the Learner writes to the causal model. Every other part only reads it.
2. Every committed change goes out as a **Change** record. The action store and the monitor react to it.
3. The monitor only reads. It never changes anything.
4. Every version of the model is kept, so any past decision can be replayed.

**The two records the parts exchange:**

| Record | Fields |
|---|---|
| **Change** | state (*detected* at the flag, *committed* once fitted); version; time of the flag and of the commit; node; the flagged terms (edges, surfaces) and their gains; the level's gain; the noise size's gain; each flagged term's old and new curve with bands; how many people it was based on |
| **Issued action** | person id; group; time; model version; the person's features; their recovered noise z; the seed of their noise draws for yes/no, ordered and category nodes (so every recheck reuses the same draws); the action; its cost; the margin used; its chance and validity probability at issue; whether any node was pending when it was issued (5.4) |

| Part | Takes in | Gives back | Learns? |
|---|---|---|---|
| Causal model | a person and an action | the person after the action; the chance of Y = 1 | only through the Learner |
| Classifier | a person | accept or reject | no: it reads the Y node |
| Recourse search | a rejected person | the cheapest action that passes with margin, with its validity probability | no: it is a search |
| Learner | people, and outcomes when they arrive | a Change, when the evidence is strong | yes: the only part that learns |
| Action store | a Change | every stored action rechecked; broken ones repaired or retired | no |
| Monitor | everything, read only | gaps by group; how much each term and the population explain; drift reports | no |
| Simulator (experiments only) | a world and a drift | people with known noise, and the true answers | — |

---

## 5. Component by component

Each part is built in small steps. A step counts as done only when a test checks it against an
independent reference, such as the true equations of a simulated world.

### 5.1 Causal model: freeze it, then add a few things

**Freeze.** Add no new term kinds and do no more noise or score work, unless a later step is blocked.
What to do with the open items of the kairos review:

| Item | When |
|---|---|
| A2: at most 2 surfaces in `ChangeFit` | becomes part of "frozen surfaces" below (M3) |
| A1: `ChangeFit` for category variables | **M3**. CausalArena scenarios have category variables, so M5 will need it |
| A3 (use interventions downstream), A4 (three-parent gate) | later; neither is on the critical path |
| B1, B3, B4, B5 (documentation) | M0 |

Run the full CausalArena benchmark yourself and write it up as the evidence for the discovery chapter.
**Then stop working on discovery.** It is not the claimed contribution, and it is where time disappears
fastest.

**What the other parts need from the model:**

| Addition | Needed by | Test |
|---|---|---|
| **Counterfactuals** for every node kind: recover the noise, apply the action, recompute in causal order | recourse search, recheck | compare with the simulator's true counterfactual. This needs people whose noise persists (5.7) |
| **Curve draws**: heights drawn from each node's fitted spread, i.e. curves the data still allow | validity with margin | about 95% of drawn curves lie inside the band at each point |
| **Versions**: keep the old nodes when a change is committed | replay, monitor | after a commit, old predictions are reproduced exactly |
| **An offset in a fit**: fit some terms while others are held fixed (subtracted from the target, or added to the logit for yes/no nodes) | the sparse commit (5.4) | fitting with an offset equals fitting the full node when the held terms are the true ones |
| **Uncertainty after a fit with an offset** (below) | curve draws and the margin after a commit | band coverage after a sparse commit, not only after a full fit |

**Uncertainty after a fit with an offset.** A fit with an offset treats the held terms as exact. Its
covariance is then too narrow, and the link between refitted and held terms is lost. The curve draws,
and so the margin, would be overconfident on exactly the terms that just changed. Write the refit as
β_r = M·(y − W_h·β_h), with M = (W_rᵀW_r + S_r)⁻¹W_rᵀ. The held heights β_h come from older people, so
their error is independent of the recent window's noise. That gives:

- held block: the old covariance Cov_h, unchanged;
- refitted block: the fit's own covariance **plus** A·Cov_h·Aᵀ, with A = M·W_h (the held terms' error
  carried into the refit);
- between the two: −A·Cov_h.

For yes/no nodes, use the Laplace curvature H in place of WᵀW. The minimum is the block form without
the correction terms, but then the coverage test will show the gap.

**Four changes `ChangeFit` needs before it can run on a stream** (M3), all found in `drift/change.py`:

1. **Keep the current version's knots.** Today it calls `place_knots(pooled)`, so the knots move at
   every check.
2. **Keep the current version's surfaces.** Today it screens both windows at every check, so a surface
   can appear or disappear without any gain of its own. Surfaces are chosen again only when a node is
   refitted from scratch (the fallback). This also settles A2.
3. **Do not commit its "after" node.** `_split` builds it from the shared parts, refitted on both windows
   and re-centred by `store`, plus every term's change part. So every term moves, flagged or not. The
   commit is done separately (5.4).
4. **A gain for the noise size.** Its gains assume bell noise (`solver`), and its after node never
   calls `read_noise`. Re-reading the noise at every commit would break the guarantee that unflagged
   things stay fixed. A counterfactual is x = g⁻¹(f + s·z) with z stored standardised, so a new s moves
   every stored action through that node by Δs·z, even where no term changed. So the noise size gets its
   own gain, in the same way as the level: the evidence of the recent leftovers with a re-estimated size,
   minus the evidence under the current noise model, minus ½ log N for each re-estimated number. The size
   is re-read only if that gain passes the margin. The noise shape is chosen again only in a refit from
   scratch.

**Recovering the noise**, node by node:

- *Continuous node* (on scale g, with noise size s): z = (g(x) − f(pa)) / s(pa). Keep z. After the action
  the new value is g⁻¹(f(pa_new) + s(pa_new)·z). Example: Ana's savings are 0.5 above what her income
  predicts. After she raises her income, she is still 0.5 above.
- *Yes/no, ordered or category feature*: the value only tells you a range for the hidden noise. For
  example, x = 1 means "above the cut". Draw several values from that range, simulate each, and report
  the share that pass (as in Karimi et al. 2020). Store the seed, so every recheck reuses the **same**
  draws. Otherwise random noise alone would flip actions near the threshold.
- *Y*: no noise is kept. The model reports the chance, as it does now.

### 5.2 Classifier

**Recommendation:** h(x) = 1 if P(Y = 1 | Y's parents) ≥ τ, read from the Y node. τ stays fixed over
time, for example at the value that accepts a chosen share of people at warm-up.

- **Why:** there is one model, and it is readable. Drift upstream cannot move the rule, which changes
  only when the Y node gets a commit.
- **The cost:** it reads only Y's causes, so it may be less accurate than a model that uses every
  feature. Measure this once at warm-up: compare the Y node with an off-the-shelf model on all features
  (AUC and calibration).
- **The alternative:** any external classifier, with the causal model used only to simulate what an
  action does. The research questions do not need it. Add it only if the supervisors ask for it.

### 5.3 Recourse search

**Inputs.**

- **Actionable variables**, each with a range and a direction: education can only go up; age and the
  protected attribute can never change. Defaults come from `Background`.
- **Cost:** c(a; x) = Σ_j w_j · |v_j − x_j| / spread_j, where v_j is the new value. The spreads are
  measured once at warm-up and then never change. That way the same action costs the same at every
  time, and a change in a gap cannot come from a moving ruler. Percentile costs (Ustun et al.) would
  move as the population moves, so do not use them here.

**Passing with a margin (the default).** The cheapest action that passes sits, by construction, right at
the threshold. Any small move in the model, even pure noise, would then flip about half of the issued
actions, and "promises kept" would mostly measure noise. So an action passes only if its **validity
probability** is at least 0.9. That is the share of curve draws (5.1) under which its chance reaches τ.
Be clear about what this covers: **the model's uncertainty at the time the action is issued, not
drift.** De Toni et al. prove that margins of this kind do not protect against time. Report promises
kept for several margins (0.5, 0.9, 0.99). Together they show the price of robustness, the trade-off
between cost and invalidation described by Rawal et al. and Pawelczyk et al.

**The search:**

1. Take every set of 1 or 2 actionable variables (3 only if needed).
2. For each set, build a grid of values inside the allowed range. By default that is inside the data's
   range, where the curves are reliable.
3. Simulate each candidate with the counterfactual engine, using the mean curves. Keep the ones whose
   chance reaches τ.
4. Check the cheapest candidates for the margin with the curve draws, cheapest first. Return the first
   that passes, then refine it on a finer grid around it.

**Why a grid and not a gradient search** (the deck chose gradients):

- it is simpler;
- it cannot get stuck at a local optimum;
- category actions are handled by simply listing the levels;
- it is fast enough with up to about 5 actionable variables (see 6.5).

Move to gradients only if actions need many variables at once.

**Tests:**

- on world 1, the action matches the one computed from the true equations, to within one grid step;
- the search never touches a variable that cannot change;
- the returned action meets the margin;
- the reported cost equals the cost formula applied to the returned action.

**How this relates to König et al.** Their point is that acting on causes alone is not enough. Here the
classifier *is* the Y equation, so an action that passes under the model raises the model's chance of
the real outcome: in the model's eyes it is an improvement. Whether it is an improvement in the world is
**outcome validity**, measured in simulation. That metric, not the graph, is how this work answers
König et al. That Y has no children is an assumption about the world, not something background knowledge
makes true. The worlds are chosen so that it holds (6.1).

### 5.4 Learner (online)

**What "online" means here** (as you defined it on 2026-11-05): people arrive one at a time; each is seen
once; memory and time per person stay bounded; a short warm-up batch is allowed; outcomes arrive late.
Bounded windows meet all of this (D1).

**Warm-up.** Discover the graph on the first N people, fit the model, fix the knots, choose the
surfaces, and keep the warm-up people as the fixed set every curve is centred on.

**Two windows per node:**

- the **reference window**: people the current version describes, at most R_ref;
- the **recent window**: the last R_new people. For the Y node, the last R_new people whose outcome has
  arrived.

**Every k arrivals: the test.** Run `ChangeFit(reference, recent)` with the four changes of 5.1:
current knots, current surfaces, no committing its after node, and a gain for the noise size. A term is
flagged if its gain is above the margin (calibration, below).

**When a term is flagged: wait, then commit.** A flag usually comes while the recent window still holds
people from before the change. A refit on that window would blend the old and new curves. The blended
window would then become the reference, the next check would flag the same term again, and one real
change would turn into a series of commits. So:

1. **Detect.** Publish the Change as *detected* and mark the node as pending. The monitor shows it, and
   the node keeps its current version. Recourse is still issued with that version in the meantime, so
   actions issued while a node is pending are marked. Their promises-kept rate, reported separately, is
   the cost of waiting.
2. **Wait** until R_post people have arrived after the flag, all of them from the new regime if the
   change was sudden.
3. **Test again** with `ChangeFit(reference, people after the flag)`. If nothing passes now, drop the
   detection: it counts as a false alarm in the calibration.
4. **Commit, sparsely,** on the people after the flag:
   - refit **only the terms flagged in step 3 and the node's constant**, with every other term held fixed
     as an offset. The constant always moves with the flagged terms: each change curve averages zero, so
     part of a local change shows up in the level;
   - set the covariance as in 5.1;
   - re-read the noise size only if its own gain passed;
   - centre the refitted curves on the warm-up people, and move their averages into the constant;
   - raise the version by one, and publish the Change as *committed*.
5. **Reset.** The reference window becomes the people after the flag, because the new version describes
   them. The recent window starts empty, and there is no test until it holds at least R_min people.

The price of waiting is a delay of R_post people between the flag and the commit. Report it as **time to
commit**, next to the detection delay. Gradual drift will still give a series of commits, and it should:
the monitor reads them as one episode.

**Tests:**

- after a commit on node j, every term that was not flagged is **bit-identical**, and so is the noise
  size if its gain did not pass;
- after a commit on node j, every stored counterfactual value of every node other than j and its
  descendants is bit-identical;
- on a development world with one sudden change, measure **commits per change** over the seeds. The
  target is 1, so a median above 1 means R_post is too small.

The first test is what gives RQ2 its advantage over the full-refit baseline. Refits move every curve a
little even when nothing changed, and that triggers repairs nobody needed.

**Calibration, against a target fixed now.** A CausalArena stream has about 25 nodes × 4 terms × 40
checks ≈ 4,000 tests, so even 0.1% false alarms per test means about 4 false commits per stream. The
target is fixed **before any tuning**:

> **at most 1 false commit per 10,000 people**, summed over every node, on streams where nothing changes.

The margin grows with the number of terms tested in a check:

    margin = 3 + log(number of terms tested in the check)

This is the same reasoning as the price per arrow in the graph search. The margin acts as the prior odds
against a change, and with more terms the prior chance that any particular one changed is smaller. Then
count false commits on no-drift streams, on streams with only covariate shift (world 3) and on streams
with interactions (worlds 4 and 5). If the target is missed on development worlds, raise k or R_min
before touching the margin. On the reporting worlds, report the measured rate as it comes out. Set k,
R_ref, R_new, R_post and R_min on development worlds only (6.4).

**Fallback.** Refit the node from scratch on the recent window, with new knots and surfaces chosen
again, and announce a **broad change**, if:

- many terms flag at once (more than a third of a node's terms, say), or
- many recent people fall outside the knots.

When this happens, the sparse-shift assumption does not hold, and the report should say so.

**Outcomes.**

- *Main setting:* every outcome arrives, after a delay.
- *Ablation:* outcomes arrive only for accepted people (selective labels). Then a change in Y's equation
  cannot be seen where nobody is accepted, and the monitor must show those regions.

**Why not the deck's group lasso.** It needs three settings chosen by hand (λ, λ₂ and γ), and the deck
itself notes that one real change can take several commits on the same edge. `ChangeFit` uses the same
evidence as the rest of kairos, takes its λ from the data, has been checked against false alarms, and
its gains are the explanation. Comparing the two detectors is an optional ablation.

**Running totals are a stretch goal.** Keeping exact running statistics (WᵀW, Wᵀy, …) instead of
windows would cover continuous nodes only. No research question depends on it, and a window of 5,000
people × 25 values is about 1 MB. Do it only if there is time after M5.

### 5.5 Action store

The store keeps every issued action. At each commit it does four things:

1. **Recheck everything.** Recompute every stored action's person in the new version, from their stored
   noise and the same noise draws. That is one vectorised forward pass per action: milliseconds for
   100,000 actions, and exact by construction. This replaces the deck's selective recheck, which only
   rechecked the actions a change could touch. The costly steps are refits and repairs, not rechecks.
   A selective recheck would also have had to cover every ancestor of Y, not only the action's path:
   under D5 each of them is recomputed from the stored noise, so in world 6 a change on debt affects a
   person who was told to raise their income.
2. **Repair** each broken action: search again, starting near the old action, with the same margin.
   Record the extra cost, which can be negative.
3. **Retire** the action of anyone who is now accepted without acting (as in Kostrzewa et al.).
4. **Record who is affected:** for each action, its chance under the old and the new version. An action
   counts as affected if the chance moved by more than ε, with ε tied to the margin. Grouped by
   protected group, this is the "who" of the drift report.

**Tests:**

- a change in a root's distribution (exogenous drift) leaves every stored action's chance unchanged,
  because a person who persists keeps their own root value;
- a Change that touches no ancestor of Y leaves every chance unchanged;
- a repaired action meets the margin under the new version.

### 5.6 Monitor

The protected attribute is a variable in the graph, usually a root. For every period and every group:

| Measure | Meaning |
|---|---|
| Rejection rate | share of people rejected |
| Recourse cost | mean cost of the cheapest action among rejected people (the group notion of von Kügelgen et al.) |
| Promises kept | share of issued actions still valid: decision validity; in simulation, outcome validity too |
| Repair burden | extra cost added by repairs |
| Social burden (simulation only) | the recourse cost of people who would repay but were rejected (Barrainkua et al.). It needs the true Y |

**How much each change explains of a change in a gap, from t0 to now.** The "players" are each term
that changed since t0, plus **the population** (who the people are). The population is a player
because a gap can move with no term changing at all; Budhathoki et al. count root distributions as
mechanisms in the same way.

The value of a group of players is the gap computed with:

- those terms at their new versions, and the other changed terms at their old versions;
- the current people if the population is in the group, the people at t0 if not.

Each player's share is its **Shapley value**: its average effect over every order in which the players
could be switched to new. With 1 to 3 changed terms plus the population, that is 4 to 16 gap
computations.

The cost gap needs a new recourse search for each of them, so it is computed once per episode, on a
sample of people (6.5). The promises-kept gap needs only rechecks, so it is cheap.

**Sampling and intervals.** Sample people **within each group**, so the smaller group has enough people
both for the recourse sample of each period and for the Shapley split. Report every gap, and every
share, with a bootstrap interval: resample the sampled people many times and take the spread of the
results.

**A drift report for every Change:**

- each flagged term's old and new curve with bands, both centred on the warm-up people, so that a shift
  in who the people are does not look like a change in a curve;
- the node's level change, shown separately. When two terms of one node change, their common level
  cannot be split between them, for the same reason a curve and the constant can trade level (§3.1 of
  `causal_kan.md`). So the report shows each term's change of shape, and the level for the node as a
  whole;
- who is affected: the share of each group's actions whose chance moved by more than ε (5.5);
- one sentence, for example: "Version 13, savings → Y: between 2k and 5k, extra savings now raise the
  score less than before (gain 25)."

Read consecutive commits on the same term, close together in time, as **one episode**.

**Enforcing fairness is not in the first version.** RQ3 asks whether recourse stays fair and why, not
how to fix it. The fairness policy can be added to the search later, as agreed on 2026-11-11.

### 5.7 Simulator: what it must add

- **People who persist.** Draw each person's noise once and apply the mechanisms separately, so the same
  person can be replayed in the old world, in the new world and after an action. That gives the true
  counterfactual. Today `Equation.draw` draws the noise inside.
- **Streams:** an arrival order, and changes that are sudden, gradual, incremental or recurring (Lu et
  al.), with the change times known.
- **Delayed outcomes**, and optionally outcomes only for accepted people.
- **A protected group:** a yes/no root with arrows into some features.
- **The RQ3 worlds** (6.1), with several changes at once.
- **The true split:** for each change in a gap, the true Shapley split, computed from the true old and
  new mechanisms and the true populations.

Returning people who followed an action are, strictly speaking, interventional rows for the variables
they changed. In the first version, leave them out of the learner's data. Feeding them in belongs with
the "recourse causes its own drift" work (König et al.; Liu et al.), which is a stretch goal.

---

## 6. Evaluation (for Chapter 4, §Experimental Design)

### 6.1 Worlds

| Set | What | Why |
|---|---|---|
| Made-up worlds | the six in `simulation/scenarios.py`, turned into streams, plus copies where nothing changes | the truth is known and runs are quick; for RQ1 and RQ2 |
| **RQ3 worlds (new)** | group G → income. At the same time: (1) savings → Y becomes stricter at low savings, where G = 1 is concentrated; (2) age → Y changes the same way for everyone, with age independent of G, which overlaps with (1) on the same node; (3) incomes rise for everyone, a change in the population only. A control world moves change (1) to high savings | the three changes have different true shares of the gap, and the overlap makes the split non-trivial. **The pass criterion is the error against the true Shapley split** (5.7), not a guess about the shares. Even a change that is the same for everyone in log-odds can move the gap, because what it costs in feature units depends on the curve slopes where each group sits and on who crosses τ |
| CausalArena SCMs with drift added | a few finance and credit, education and housing scenarios; change one or two equations at a known time | made by someone else, with 17–25 variables of mixed types, so the results do not come from worlds built to suit kairos |
| Real dated loan data (optional) | a case study with no ground truth | qualitative only; check the licence and availability first |

**Rules for the CausalArena worlds:**

- **Y must be a yes/no variable.** Drop Y's descendants from the data. What is left is still a valid SCM,
  with Y as a sink, because a descendant of Y cannot cause anything that stays. If a scenario has no
  suitable yes/no variable, skip it.
- **Scoring RQ1 when the graph was discovered** (smoke F1 is about 0.61):
  - per variable, for every flag: did this variable's true mechanism change?
  - per term, only on edges that are in both the true and the discovered graph;
  - separately, count flags on edges that are not in the true graph, and true changed edges that are
    missing from the discovered graph (these cannot be flagged at all).

  The clean per-term result comes from the true-graph control (6.2).

**Drift kinds**, what should be flagged, and what happens to issued actions:

| Kind | Example | Change expected | Issued actions |
|---|---|---|---|
| Exogenous (a root's distribution) | incomes rise for everyone | none on any term; the monitor reports a population share | unchanged |
| Endogenous (a feature's equation) | income adds less to savings | income → savings | may break; the rule is unchanged |
| Target (Y's equation) | savings matter less | savings → Y | may break; the rule changes |
| Interaction | income's effect depends more on savings | a surface | may break |
| Structural or hidden cause | a new direct cause; a hidden common cause | out of scope | report what happens |

### 6.2 Baselines and ablations

| Name | What is different | What it answers |
|---|---|---|
| Static | fitted at warm-up; never updated | the cost of doing nothing (RQ2) |
| Full refit | every node refitted on the recent window every k people | the obvious alternative: more work, and every curve moves even with no drift, which triggers repairs that were not needed (RQ2) |
| **Same detector, dense commit** | `ChangeFit` flags and waits as in 5.4, then refits the whole node (variant 1) or the whole model (variant 2) on the people after the flag | the key ablation for RQ2. "Full refit" differs from our method both in *when* it refits and in *how much*; this one differs only in how much, so it isolates the effect of sparse commits |
| Oracle | the true SCM at every time | the best possible result (RQ2) |
| Non-causal recourse | the same search, but features do not affect each other | why the causal model matters (RQ2) |
| True graph | the true graph instead of the discovered one | how much discovery errors cost (RQ1, RQ2) |
| Node-level location | CD-NOD's changing-mechanism step (the port exists, with C = period); a per-node test after Budhathoki et al. (DoWhy's gcm module has an implementation; check it) | edge-level against variable-level answers (RQ1) |
| T-SAR (De Toni et al.) | the closest work, if its code can be used; otherwise say why it is left out | RQ2 |
| Margin 0.5 / 0.9 / 0.99 | how much robustness each action must have | the price of robustness (RQ2) |
| Group-lasso learner (the deck's design) | optional | which detector works better (RQ1) |

### 6.3 Metrics

| RQ | Metrics |
|---|---|
| RQ1 | precision and recall of flags, per term and per variable (rules of 6.1); delay (people after the change until the flag); time to commit (until the commit); commits per real change; false commits per 10,000 people with no drift, against the target of 5.4; error of the curves against the truth |
| RQ2 | share of promises kept over time (believed, decision, outcome validity), for each margin, and separately for actions issued while a node was pending; share repaired; extra cost of repairs; repairs made when nothing really changed; refits and searches run; time and memory per person |
| RQ3 | gaps per period and their change, with bootstrap intervals; the split between changed terms and the population; error against the true Shapley split |
| Model | AUC and calibration of the Y node against a model that uses every feature: the price of reading only causes |

### 6.4 Protocol

- At least 20 seeds per made-up world for headline numbers; 10 for CausalArena worlds (6.5). Report the
  mean and the spread. Compare methods on the same people and the same seeds.
- **Split development from reporting.** Tune k, the window sizes, the margin and the grid on development
  worlds and seeds, and report on the rest. Mortgage and medication were used while developing kairos,
  so they stay in development.
- Every method gets the same information: warm-up size, outcomes and delay.
- The false-commit target (5.4) is fixed before any tuning, and the reporting worlds only report it.
- Recourse samples are drawn within each group, and gaps carry bootstrap intervals (5.6).

### 6.5 Compute budget

**Measured** on 2026-12-03: one `ChangeFit` call per node of world 6, with 2,500 + 2,500 people, 16
intervals and screening on. One run, so the times are rough.

| Node | Kind | Parents | Seconds |
|---|---|---|---|
| income | continuous | 2 (with 1 surface) | 0.06 |
| savings | continuous | 2 | 0.03 |
| Y | yes/no | 5 (with 2 surfaces) | 1.80 |

The yes/no node dominates. With frozen surfaces, the screening time goes away. Everything below this
line is an **estimate**, to be replaced by measurements in M1 and M3.

| Item | Assumptions | Estimate (one process) |
|---|---|---|
| Learner, made-up worlds | 40,000 people after warm-up, a check every 500 → 80 checks; world 6 ≈ 2 s per check, worlds 1–5 ≤ 0.5 s; 20 seeds; 3 learners (ours, full refit, dense commit) | ≈ 6 h |
| Learner, CausalArena | about 20 variables, several yes/no nodes: guess ≈ 10 s per check; a check every 1,000 people → 40 checks; 10 seeds; 3 learners; 5 scenarios | ≈ 16 h |
| Issue searches, made-up worlds | guess 20–50 ms per person (up to 16,000 candidates in one pass). **Issue recourse to a random sample** of 200 rejected people per period, drawn within each group: about 4,000 per stream; 6 methods; 6 worlds; 20 seeds | ≈ 16–40 h |
| Margin checks | curve draws (200) on the few cheapest candidates of each search, about 1,000 extra simulated people against up to 16,000 candidates | ≈ +6% on every search |
| Issue searches, CausalArena | with yes/no, ordered or category nodes on the path, each candidate is simulated once per noise draw: guess 5 draws, so ≈ 0.2 s per search; 100 people per period, about 2,000 per stream; 4 methods (static, ours, dense commit, oracle); 5 scenarios; 10 seeds | ≈ 22 h |
| Repair searches | the recheck counts broken actions exactly and cheaply. The extra cost of repairs is **estimated on a sample of up to 100 broken actions per commit**. Ours: a few commits per stream → about 300 searches. Full refit: a refit every check, each breaking some actions by noise → up to 80 × 100 = 8,000 searches per stream. Dense commit: in between | ≈ 12 h, mostly full refit |
| Shapley split | up to 16 gap computations × 300 people sampled within groups × a search each, once per episode; only our method; 2 RQ3 worlds; 20 seeds | ≈ 7 h |

**Total:** about 80–105 h on one process, about 16–21 h with 5 processes and runs that can resume (as
`parallel.py` does for the benchmark). That fits April–May on a laptop, but only with the sampling
above.

**What M1 and M3 must measure** to replace these guesses:

- the time of one search, with and without noise draws;
- the time of the margin check;
- the time of one CausalArena check;
- how many actions a commit breaks, for ours, full refit and dense commit.

If the measured times are much worse, cut in this order: fewer CausalArena scenarios, then fewer methods
on worlds 3–5, then fewer seeds for the non-headline worlds.

---

## 7. Order of work

| Milestone | Contents | Done when | When |
|---|---|---|---|
| **M0 Freeze the causal model** | B1, B3, B4, B5; **rerun the `ChangeFit` drift numbers** (`repeat.py`, 6 worlds × 5 seeds) with both margins, 3 and 3 + log(terms tested), so §1.1 matches what will be used; the full CausalArena run (you) | tests pass; the drift numbers and the benchmark summary are current; `causal_kan.md` §8 says what is frozen | 3–13 Dec |
| **M1 Walking skeleton** (batch) | world 1 with persistent noise; counterfactuals for continuous nodes; grid search over one variable with the margin; `ChangeFit` on windows from before and after, then a sparse commit; recheck every action; one table: promises kept before and after the drift, with and without repair; time one search | each step has a test against the true equations; the search time is measured | 14–20 Dec if time allows, otherwise the first week of February |
| **Report** | Chapter 4 from Sections 3, 4 and 6; the RQs in Chapter 1 from Section 2; Chapter 5 | delivered | 21 Dec – 10 Jan, delivery in January |
| **M2 Recourse engine** | actionability, costs, sets of 2 variables, curve draws and margin, noise recovery for discrete nodes with stored seeds, the classifier's price; simulator with groups, streams and the RQ3 worlds | the tests of 5.1–5.3 and 5.7 pass | February |
| **M3 Online learner** | the four `ChangeFit` changes, including the noise-size gain; fits with an offset and their covariance; detect, wait, then commit sparsely (the bit-identical and counterfactual tests); calibration against the false-commit target; fallback; delayed and selective outcomes; A1 (category variables) | false commits measured against the target; commits per sudden change measured; band coverage after a sparse commit; check times measured | March |
| **M4 Action store and monitor** | recheck all, repair, retire; who is affected; gaps; the Shapley split with the population; drift reports | the tests of 5.5–5.6 pass | late March – April |
| **M5 Experiments** | development and reporting split; baselines; CausalArena drifts; tables and figures for each RQ, within the budget of 6.5 | every number in the thesis comes from a script in the repo | April – May |
| **M6 Writing** | the thesis | — | May – June |

The skeleton (M1) is the step that removes the most risk, because it shows the parts fit together
before any of them is polished. If the supervisors want a preliminary experiment in the January report,
M1 is it. If not, the report can stay a plan, since Chapter 4 only has to show a justified direction.

---

## 8. Decisions for you

| # | Decision | Options | My recommendation |
|---|---|---|---|
| D1 | What "online" allows | running totals only · bounded windows allowed | **Windows allowed.** One pass and bounded memory still hold; running totals become a stretch goal |
| D2 | Change test | `ChangeFit` · group lasso (deck) | **`ChangeFit`** (with the four changes of 5.1); the group lasso as an optional ablation |
| D3 | Classifier | Y node + τ · external classifier | **Y node + τ**; add an external one only if asked |
| D4 | Recourse search | grid over small sets · gradient | **Grid** |
| D5 | Does a person keep their noise when a mechanism changes? | yes · no (recover it again under the new model) | **Yes**, stated as an assumption, and the simulator follows it |
| D6 | Which validity is the headline | believed · decision · outcome | **Decision validity**, with outcome validity next to it, and believed validity to show the model's error |
| D7 | Fairness | measure only · also enforce | **Measure only** in the first version |
| D8 | Fairness measures | — | group cost gap, promises-kept gap, repair burden; social burden in simulation |
| D9 | Graph in the experiments | discovered · true | **Discovered** as the main setting, **true** as a control |
| D10 | Outcomes | all, delayed · accepted only | **All, delayed** as the main setting; accepted only as an ablation |
| D11 | Open kairos-review items | A1, A2, A3, A4 | **A1 and A2 in M3** (A2 through frozen surfaces); A3 and A4 later |
| D12 | Real-data case study | yes · no | **Optional**, only after M5 is on track |
| D13 | Development and reporting split of worlds | yes · no | **Yes** |
| D14 | What a commit changes | `ChangeFit`'s after node · current terms + the flagged change parts · refit the flagged terms with the rest held fixed | **Refit the flagged terms and the constant on the recent window, with the rest held fixed.** It is consistent, and unflagged terms stay bit-identical |
| D15 | Which actions to recheck at a commit | only those a change could touch · all | **All.** It is exact and cheap |
| D16 | The margin an action must pass with | none · validity probability ≥ 0.9 · a margin on τ | **Validity probability ≥ 0.9** by default; also report 0.5 and 0.99 |
| D17 | When a commit is fitted, after a flag | at once, on the recent window · wait for R_post people after the flag · on the newest part of the window · estimate the change point | **Wait for R_post people after the flag**, test again, then commit on them. It is the simplest, and it is unbiased for a sudden change. Estimating the change point is the upgrade if time to commit turns out too long |
| D18 | False alarms | a fixed margin of 3, reporting the rate · a margin that grows with the number of terms tested | **margin = 3 + log(terms tested)**, against the target of at most 1 false commit per 10,000 people, fixed now |
| D19 | The noise model at a commit | always re-read · only if the noise size's own gain passes · never | **Only if its gain passes.** The shape is chosen again only in a refit from scratch |

---

## 9. Risks

| Risk | What to do about it |
|---|---|
| A commit moves terms that did not change, so promises break for no reason | The sparse commit and its bit-identical test (5.4) |
| Issued actions sit on the threshold, so "promises kept" measures noise | The default margin (5.3); the same noise draws at every recheck (5.1) |
| One real change turns into a series of commits, each fitted on a mixed window | Detect, wait for R_post people, test again, then commit (5.4); measure commits per sudden change |
| The margin is overconfident on terms that were just refitted | The covariance after a fit with an offset (5.1), and the band-coverage test after a sparse commit |
| A re-read noise size moves every stored action through the node | Re-read it only if its own gain passes (5.1, D19) |
| Discovery work keeps growing (scores, noise, three-parent terms) | Time-box it inside M0, report the benchmark honestly, and stop |
| False alarms under covariate shift combined with interactions | Use the calibration as a gate. Surfaces already fixed the known cases (worlds 4 and 5). Tune on development worlds only |
| Checking many times raises the false-alarm rate | Check on a schedule (every k people), and measure false alarms per 10,000 people |
| The experiments do not fit on a laptop | The budget and the sampling of 6.5; measure real times in M1 and M3; resumable parallel runs |
| Y's outcomes are late and seen only for accepted people | Main setting: all outcomes delayed. Ablation: accepted only. Show the regions where nobody is accepted |
| Actions push people beyond the data, where the curves are guesses | Keep actions inside the data's range by default, and warn with `Spline.outside` |
| Many mechanisms change at once (sparse shift fails) | The fallback refit, reported as a broad change |
| New preprints take away the novelty | Repeat the literature search before submission; this area moved quickly in 2026 |
| "It's just a GAM or CAM" | Say so first (Section 2): the new part is maintenance under drift |
| Results only on simulations | Add CausalArena SCMs from outside, and optionally a real case study. State the limit: there is no public real recourse data over time (Bell et al.) |

---

## 10. Left out of the first version on purpose

- **Structural drift:** new arrows appearing, or arrows turning round. The graph is found once, at
  warm-up.
- **Hidden common causes** and **three-parent terms.**
- **Running totals** instead of windows (5.4), and **selective recheck by footprint** (5.5).
- **A learned recourse generator** (a VAE or a KAN). It would drift too. At most, use it later as a
  starting point for the search.
- **Enforcing fair recourse,** and the "promise" or hedging rules from the earlier designs.
- **Recourse that changes the population it acts on** (performative drift; König et al., Liu et al.):
  a stretch goal once M5 is done.
- **More CausalArena tuning** after M0.

---

## 11. Suggested folders (names are yours to change)

| Folder under `kairos/src/` | Holds |
|---|---|
| `causal_model/counterfactual/` | noise recovery, actions, recomputing in causal order; curve draws |
| `recourse/` | actionability, costs, the search, validity with margin |
| `stream/` | windows, the learner, sparse commits, versions, the Change record |
| `actions/` | the action store, recheck, repair, retire |
| `monitor/` | gaps, the Shapley split, drift reports |
| `experiments/` | streams, baselines, metrics, the development and reporting split |

Each folder gets its own `.feature` file, with checks against the true equations, the same way the
existing kairos tests are written.

---

## 12. Changes after the review of 2026-12-03

The review was by `arch_reviewer` (12 points). Each point was checked against `drift/change.py` and
`nodes/node.py` before the plan was changed. If you have this file open in VS Code, use Compare, not
Overwrite.

| # | Point | Where it changed the plan |
|---|---|---|
| 1 | A commit of `ChangeFit`'s after node moves every term (shared parts refitted on both windows, knots moved, curves re-centred) | 5.1 (four changes), 5.4 (sparse commit and the bit-identical test), D14 |
| 2 | The cheapest action sits on the threshold | 5.3 (margin by default; it covers model uncertainty, not drift), 6.2, D16 |
| 3 | Change regions do not localise (change curves average zero; level shared; significance region ≠ zero region; the footprint must cover every ancestor of Y) | 5.5 (recheck all; "affected" as a change in chance), 5.6 (shape per term, level per node) |
| 4 | Recheck everything instead of selectively | 5.5, 6.3 ("people rechecked" dropped), D15 |
| 5 | Running totals are not needed; `ChangeFit` does not include the noise model | 5.4 (stretch goal), 5.1 (noise handled at the commit; refined in round 2, point 2), D1 |
| 6 | Compute budget | 6.5 (measured `ChangeFit` times, estimates, sampling) |
| 7 | Three kinds of validity; z is not u | 3, D6 |
| 8 | The König paragraph was wrong | 5.3 (rewritten) |
| 9 | Common random numbers for discrete noise draws | 4 (Issued action record), 5.1 |
| 10 | One change makes the Shapley split trivial; the population moves gaps too | 5.6 (population as a player), 6.1 (RQ3 worlds with several changes) |
| 11 | CausalArena: scoring with a discovered graph; Y must be a sink; A1 needed | 6.1 (rules), 5.1 and 7 (A1 in M3) |
| 12 | Learner details: what the reference holds after a commit, frozen surfaces, fixed knots, rerun the drift numbers | 5.4, 5.1, 7 (M0) |

**Second round** (7 points, all accepted):

| # | Point | Where it changed the plan |
|---|---|---|
| 1 | A commit fitted on a window that mixes old and new people is biased, and one change becomes several commits | 5.4 (detect, wait for R_post people, test again, commit; the commits-per-change test), 4 (Change state), D17 |
| 2 | Re-reading the noise size at a commit moves every stored action through the node by Δs·z | 5.1 (a gain for the noise size), 5.4 (the counterfactual test), D19 |
| 3 | After a fit with an offset, the covariance is too narrow and the link to the held terms is lost | 5.1 (covariance with the carried-over error; coverage after a sparse commit) |
| 4 | RQ2 needs the "same detector, dense commit" ablation | 6.2 |
| 5 | A change that is the same for everyone in log-odds can still move the gap; sample within groups; bootstrap | 6.1 (the pass criterion is the error against the true split), 5.6, 6.3, 6.4 |
| 6 | A false-commit target fixed before tuning; how the margin depends on the number of tests | 5.4 (the target, margin = 3 + log(terms tested)), 6.3, 6.4, D18 |
| 7 | The budget left out repair searches, noise draws and margin checks | 6.5 |

**Closing notes** (review closed): actions issued while a node is pending are marked and reported
separately (4, 5.4, 6.3); the M0 rerun uses both margins (7).
