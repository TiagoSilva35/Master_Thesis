# How the causal KAN works

Every number below comes from running kairos on 10,000 people from the small world in
`src/simulator.py`, unless the text says otherwise.

## 1. The idea

A causal KAN is a set of equations, one per variable, that say how the world produces each
value. The small world:

    income  = anything between 0 and 4
    savings = 0.5 · income² + noise
    Y       = 1 (loan paid back) with a chance that rises with income and savings

As a graph, where an arrow means "is a direct cause of":

    income ──────────► Y
      │                ▲
      └──► savings ────┘

Each arrow carries **one curve**: how the cause pushes the effect. The pushes are added at
the effect. So the whole model can be looked at: one small plot per arrow.

| Word | Meaning | Example |
|---|---|---|
| Variable | something measured for each person | income |
| Parent, child | the two ends of an arrow | income is a parent of savings |
| Root | a variable with no parents | income |
| Push | how much a parent moves the child, for one person | income 3 pushes savings up by 1.83 |
| Noise | what the parents do not explain | this person saves 0.49 more than expected |

## 2. The parts

    people (a table of data)
        │
        ▼
    discovery/    finds which arrows exist             → a graph
        │             scores parent sets with ▼
        ▼
    nodes/        one equation per variable            → curves, surfaces, scale, noise
        │             built from ▼
        │         terms/  curves, levels, surfaces
        ▼
    kan.py        the nodes in causal order: the causal KAN
        │
        ├──► plot.py    one plot per arrow
        └──► drift/     did an equation change between two periods?

Finding the graph and fitting the equations are **not two separate phases**. A graph's score is the
evidence of its fitted equations (section 4), so every equation is fitted, many times over, while the
graph is searched. At the end, `build()` makes one node per variable with the parents and scale found,
and `fit()` fits them once more on the winning graph.

Everything is fitted on **one batch**: all the people at once. Updating sample by sample (online) is not
built yet.

Folders are under `src/causal_model/`.

## 3. One variable's equation (`nodes/node.py`)

    scale(x) = constant + Σ curves + Σ surfaces + noise

Savings, as fitted, for a person with income 3 and savings 5:

    savings = 2.68 + curve(income) + noise
       5    = 2.68 +     1.83      + 0.49

The truth is 0.5 · 3² = 4.5, and the model predicts 4.51. The noise, 0.49, is what makes this
person different from others with the same income. It matters for recourse: "what if *you* earned
more?" keeps your noise.

### 3.1 A curve (`terms/spline.py`)

A curve is a sum of small bumps. Each bump sits at a fixed place on the axis and has a **height**,
which is a number the data choose:

    curve(x) = Σ weight_k(x) · height_k

At any x at most four bumps count. With bumps at −1, 0, 1, 2, 3, 4 and 5, income 2.4 gives:

| Bump at | −1 | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|---|
| Weight | 0 | 0 | 0.036 | 0.539 | 0.415 | 0.011 | 0 |

**How a weight is computed** (`Spline._bumps`). The distance between two neighbouring knots is the
*gap*:

    gap = (highest − lowest) / intervals

Here *lowest* and *highest* are the smallest and largest values the parent takes in the data the curve
is fitted on (`Node._edge`: `values.min()`, `values.max()`; for a drift test, both periods pooled).
Dividing by the gap is a normalization: it counts distances in knots, not in income units, so the
bump has the same shape whatever the units are.

Bump k sits at

    centre_k = lowest + (k − 1) · gap,        k = 0, 1, …, intervals + 2

so the first centre is one gap below the lowest value and the last is one gap above the highest. The
weight of bump k at x depends only on how many gaps x is from that centre, u = |x − centre_k| / gap:

    weight_k(x) = (4 − 6u² + 3u³) / 6      if u < 1
                  (2 − u)³ / 6             if 1 ≤ u < 2
                  0                        if u ≥ 2

This is the cubic B-spline bump. It is 2/3 at its centre, falls smoothly to 0 two gaps away, and has
no corners. Each bump reaches only two gaps to either side, so at most four are non-zero at any x.
Inside the range the weights always add up to 1.

Check with income 2.4 (lowest 0, highest 4, 4 intervals, so gap = 1). The bump at 2 has u = 0.4, so
its weight is (4 − 0.96 + 0.192) / 6 = 0.539. The bump at 1 has u = 1.4, so its weight is
0.6³ / 6 = 0.036. These are the numbers in the table.

**Where the formula comes from.** Three things are wanted from a curve:

1. Between two neighbouring knots it is a cubic (a + b·t + c·t² + d·t³), so it is simple.
2. It has no jumps and no corners, whatever heights the data choose.
3. Each height changes the curve only near its own bump.

The cubic B-spline bump is the shape that gives all three. Two ways to see it:

*(a) A chain of Bézier pieces.* Inside the interval from knot j to knot j + 1, measure x as the share of
the way through it:

    t = (x − knot_j) / gap        0 at the left knot, 1 at the right knot

A cubic Bézier piece mixes four Bernstein weights:

    b0 = (1 − t)³     b1 = 3t(1 − t)²     b2 = 3t²(1 − t)     b3 = t³

The four bumps that are non-zero in this interval are fixed mixes of them:

| Bump at | Its weight inside the interval | As Bernstein weights |
|---|---|---|
| j − 1 | (1 − t)³ / 6 | 1/6 · b0 |
| j | (4 − 6t² + 3t³) / 6 | 4/6 · b0 + 2/3 · b1 + 1/3 · b2 + 1/6 · b3 |
| j + 1 | (1 + 3t + 3t² − 3t³) / 6 | 1/6 · b0 + 1/3 · b1 + 2/3 · b2 + 4/6 · b3 |
| j + 2 | t³ / 6 | 1/6 · b3 |

So inside one interval the curve is a Bézier piece whose four control points are averages of the four
nearby heights h:

    P0 = (h_(j−1) + 4·h_j + h_(j+1)) / 6
    P1 = (2·h_j + h_(j+1)) / 3
    P2 = (h_j + 2·h_(j+1)) / 3
    P3 = (h_j + 4·h_(j+1) + h_(j+2)) / 6

Plain Bézier pieces, each with its own free control points, can meet at a jump or a corner. Here the
control points are built from shared heights: the last point of one piece, P3, is the first point of
the next, P0, so there is no jump, and the slopes and bends match too (see (b)). Choosing one height per
bump therefore always gives a smooth curve. Income 2.4 is t = 0.4 in the interval from 2 to 3: the bump
at 1 gets 0.6³/6 = 0.036 and the bump at 4 gets 0.4³/6 = 0.011, as in the table.

*(b) The numbers 4, 6, 3 and 1/6.* Write the bump with u, the number of gaps from its centre. It is a
mirror image, so only u ≥ 0 is needed: a *near* cubic for 0 ≤ u < 1, a *far* cubic for 1 ≤ u < 2, and 0
beyond. Where two pieces meet, three things must match: the **value**, the **slope** (how steep it is,
the first derivative) and the **bend** (how fast the slope changes, the second derivative). Picture
driving along the curve: no jump, no sudden turn of the wheel, no jerk on the wheel.

- At u = 2 the far piece meets 0, so its value, slope and bend are 0 there. The only cubic that does
  this is far(u) = c · (2 − u)³.
- At u = 0 the top of a mirror image is flat (slope 0), so the near piece has no plain u term:
  near(u) = p + q·u² + r·u³.
- At u = 1 the two pieces meet:

  | | near | far |
  |---|---|---|
  | value | p + q + r | c |
  | slope | 2q + 3r | −3c |
  | bend | 2q + 6r | 6c |

  Setting each row equal gives r = 3c, q = −6c, p = 4c.
- The weights add up to 1. On a knot, one bump has u = 0 and two have u = 1:
  near(0) + 2 · far(1) = 4c + c + c = 6c = 1, so c = 1/6.

That gives near(u) = (4 − 6u² + 3u³) / 6 and far(u) = (2 − u)³ / 6. Check halfway between two knots
(two bumps at u = 0.5, two at u = 1.5): 2 · (2.875 + 0.125) / 6 = 1.

**The formula in the code** (`terms/spline.py`):

| Formula | Code |
|---|---|
| knots: lowest, lowest + gap, …, highest | `self.knots = np.linspace(low, high, intervals + 1)` |
| gap | `self.gap = self.knots[1] - self.knots[0]` |
| centre_k, from lowest − gap to highest + gap | `self.centers = np.linspace(low - self.gap, high + self.gap, intervals + 3)` |
| u = \|x − centre_k\| / gap, for every person and every bump | `u = np.abs(x[..., None] - self.centers) / self.gap` (a table: one row per person, one column per bump) |
| near and far | `near = (4.0 - 6.0 * u**2 + 3.0 * u**3) / 6.0`, `far = (2.0 - u) ** 3 / 6.0` (both are computed for every bump; the next line throws away the cells where they do not apply) |
| the "if u < 1 … if u < 2 … else 0" | `np.where(u < 1.0, near, np.where(u < 2.0, far, 0.0))` |
| curve(x) = Σ weight_k(x) · height_k | `self.weights(x) @ self.heights` |

Beyond the range (`Spline.weights`), x is first moved to the nearest edge, and each weight carries on in
a straight line from there:

    weight_k(x) = weight_k(edge) + (x − edge) · (slope of weight_k at the edge)

The slope is the derivative of the bump (`Spline._bump_slopes`). With d = (x − centre_k) / gap and u = |d|:

    slope_k(x) = (−2u + 1.5u²) · sign(d) / gap        if u < 1
                 −½ (2 − u)² · sign(d) / gap          if 1 ≤ u < 2
                 0                                    if u ≥ 2

sign(d) is there because a bump rises on the left of its centre and falls on the right; dividing by the
gap turns "per gap" into "per unit of x". With lowest 0, highest 4 and gap 1, income 5 has edge 4 and
is 1 beyond it: the bumps at 3, 4 and 5 have weights 0.167, 0.667, 0.167 and slopes −0.5, 0, 0.5 at the
edge, so at 5 their weights are −0.333, 0.667, 0.667 (still adding up to 1).

So learning a curve means choosing a few heights, and the equation is a plain weighted sum of them.
Each curve averages zero over the people, and the constant holds the level: "1.83" reads as "1.83
above the average person". Beyond the data the curve goes on as a straight line.

In symbols, the average of a curve over the N people is a weighted sum of its heights:

    average of curve = (1/N) Σ_i Σ_k weight_k(x_i) · h_k = Σ_k ā_k · h_k,     ā_k = (1/N) Σ_i weight_k(x_i)

Because the weights add up to 1, raising every height by the same amount raises the curve by that amount
everywhere, so a curve and the constant can trade level and give the same predictions. `Node.store` makes
the split unique: it takes the average out of every height and gives it to the constant,

    h_k ← h_k − Σ_m ā_m h_m          constant ← constant + Σ_m ā_m h_m

**How many heights.** A curve splits the range of its parent, from the lowest to the highest value seen,
into equal **intervals** (8 by default; the small world in `src/simulator.py` uses 16, and the
table above uses 4 to stay short). The 9 interval ends are the knots. A bump sits on each knot,
plus one extra beyond each end, so a curve has intervals + 3 = **11 heights**. The knots are evenly
spaced, not placed where most people are, and they never move once the curve is made. A surface uses
4 intervals per parent, so 7 × 7 = 49 heights: it has far more heights for the data to decide, so it is
kept coarser.

### 3.2 A categorical parent (`terms/levels.py`)

Gender or an event type has no "in between", so it gets **one height per level** instead of a curve.
Ordered levels (credit bands) are pulled towards their neighbours, unordered ones towards the average.

    term(x) = h_(level of x)

In the bump language, the weight is 1 on the person's level and 0 on the others (a level never seen gets
1/L on each of the L levels, so the term gives the average height). The pull is a penalty with its own
strength λ, chosen like a curve's (section 4):

    ordered:     penalty = Σ_k (h_(k+1) − h_k)²          neighbours pulled together
    unordered:   penalty = Σ_k (h_k − h̄)²,  h̄ = average   every level pulled to the average

Only the order is used, never the codes themselves, and re-numbering unordered levels changes nothing.
A huge λ makes every level the same height: the parent then has no effect, as if the arrow were left out.

### 3.3 A surface (`terms/surface.py`)

Some effects depend on two parents together. A gate is the clearest case: w = flag · 2x moves with x
only if the flag is on. Curves are added, so they cannot say "only if". A surface stores a height for
each **pair** of values:

| | Share of w left unexplained |
|---|---|
| Two curves | 61% |
| Two curves and one surface | 2% |

(Made-up data, 1,000 people.) A surface holds only what depends on both parents; the rest stays in the
curves, so each effect has one place to be read. `nodes/screening.py` decides which pairs get one, at
most two per variable: it looks for groups of people (high x and flag on, ...) whose leftovers are all
too high or all too low, and keeps a surface only if the score rises by more than 3 (section 4).

**The surface in symbols.** Each parent gets its own bumps (4 intervals, so 7 bumps), and every pair of
bumps gets a height:

    surface(x1, x2) = Σ_j Σ_k weight_j(x1) · weight_k(x2) · h_jk

A categorical side uses its levels as bumps; with a yes/no flag this is one curve of x for each value
of the flag, which is how a gate is written.

*Only the interaction.* Every row and every column of the grid h, read as a curve, must average zero over
the data (`Surface.centre_on`). Whatever depends on one parent alone then stays in that parent's curve.
The grids that obey this are described by fewer numbers, 6 × 6 = 36 instead of 49: `free` turns them into
the full grid.

*The pull.* Neighbouring heights are pulled together in both directions, with one λ for the surface:

    penalty = Σ_jk (h_(j+1)k − h_jk)² + Σ_jk (h_j(k+1) − h_jk)²

Only a flat grid costs nothing, and a flat grid that averages zero is zero. So a huge λ switches the
interaction off.

*Which pairs are tried* (`PairScreening`). People are put in cells by both parents (quarters of a
continuous parent, levels of a categorical one). With e_i the leftover of person i after the curves:

    T = Σ_cells (Σ_(i in cell) e_i)² / (people in cell)   /   average of e²

If there is no interaction, each cell's sum is just noise and T is close to the number of *free cells*,
(rows − 1) · (columns − 1), give or take √(2 · free cells). The rows and columns lose one each because the
curves already took out their averages. A pair is tried only if

    (T − free cells) / √(2 · free cells) > 2

i.e. T lies more than two typical deviations above chance. Toy example: two quartered parents give
3 · 3 = 9 free cells, so T is about 9 ± 4.2 by chance, and a pair needs T > 17.5 to be tried.

### 3.4 The scale (`nodes/scale.py`)

Some equations are a sum only after undoing a bend. z = e^(x + y) is not a sum of curves, but
log z = x + y is. Kairos tries x, log x (positive values) and log-odds (values between 0 and 1, like
probabilities), and keeps the one with the best score:

| z = e^(x + y), made-up | Score |
|---|---|
| plain | 2,127 |
| **log** | **2,310** |

Taking the log squeezes large values together, which makes every error look smaller. The score
subtracts exactly that squeeze (the Jacobian), so the comparison is fair.

**The correction in symbols** (the change-of-variables rule). Write z = f(x) for the scale. The equation
says z = sum + noise, with noise density p. The density of x itself is

    density of x = p(f(x) − sum) · f′(x)

because a small step dx in x is a step f′(x) · dx in z. Taking logs and adding over the people:

    evidence on a scale = evidence of z + Σ_i log f′(x_i)

The second part is `Scale.stretch`, added in `Node.store`:

| Scale | f(x) | log f′(x) |
|---|---|---|
| plain | x | 0 |
| log | log x | −log x |
| log-odds | log(x / (1 − x)) | −log x − log(1 − x) |

Toy example: at x = 100 the log scale has f′ = 1/100. An error of 0.01 in log x is an error of 1 in x, so
the density per unit of x is 100 times smaller than per unit of log x, and log(1/100) = −4.6 is added.

### 3.5 The noise (`nodes/noise_model.py`, `nodes/noise_shape.py`)

The curves are fitted as if the noise were a bell of one size. Then the noise is read off the leftovers:

- **Size:** it may grow or shrink with the prediction (large incomes vary more). One number.
- **Shape:** one of 15: peaked, bell or flat; leaning right, left or neither.

Why it matters: with bell noise and a straight line, "x causes y" and "y causes x" fit equally well.
With any other noise, only the true direction leaves noise that looks the same for everyone.

**Size in symbols** (`NoiseModel`). With e_i the leftover of person i:

    size_i² = level · e^(growth · position_i)
    position_i = (prediction_i − average prediction) / spread of the predictions,   kept within ±2.5

growth is tried at 0, ±0.4, ±0.8 and ±1.2 (0 is one size for everyone), and level is the value that fits
best: level = average of e_i² / e^(growth · position_i).

**Shape in symbols** (`NoiseShape`). Divide each leftover by its size, z_i = e_i / size_i. A shape is

    density(z) = C · e^(−(|p| / w)^power),      p = distance from the peak
                                                w = e^lean on the right of the peak, e^(−lean) on the left

- power 2 is the bell, 1 is peaked with long tails, 4 is flat with short tails;
- lean 0 is symmetric, lean > 0 has a longer right side;
- each shape is shifted and stretched to have average 0 and spread 1, and C makes its area 1.

power ∈ {1, 2, 4} and lean ∈ {−1.2, −0.5, 0, 0.5, 1.2} give the 15 shapes.

**What it adds to the evidence.** The log-likelihood of the leftovers under bells of sizes s_i is

    L(s) = Σ_i [ −½ log(2π s_i²) − e_i² / (2 s_i²) ]

and the pair (growth, shape) with the largest

    gain = L(growing size) − L(one size) − ½ log N            (the ½ log N only if growth ≠ 0)
         + [log-likelihood of the shape − of the bell] − log 15   (the log 15 only if shape ≠ bell)

is kept, if the gain is above 0 (otherwise: bell, one size, gain 0). ½ log N is the usual price for one
extra number fitted to N people (the BIC price), and log 15 is the price of picking one of 15 shapes that
were equally likely beforehand. Where the noise floor (section 4) is most of the noise, there is little
real noise to have a shape, so the shape's gain is shrunk by the share of noise that is not floor.

### 3.6 Yes/no, ordered and category variables

Their value is not a number plus noise, so they have their own equations:

| Variable | File | Equation |
|---|---|---|
| yes/no (and the outcome Y) | `nodes/binary.py` | chance of 1 = σ(sum) |
| ordered (credit band) | `nodes/ordinal.py` | the sum pushes a person up the levels, cut-points mark where each starts |
| category (event type) | `nodes/category.py` | one sum per category; the largest is the most likely |

σ(s) = 1 / (1 + e^−s) turns any number into a chance between 0 and 1. For the person above:

    sum = −0.65 + 1.02 (income) + 1.17 (savings) = 1.54
    σ(1.54) = 0.823         (the true chance is 0.818)

**The three likelihoods.** s is the sum for a person (constant + curves + surfaces). The likelihood of
the data is the chance the equation gave to what was actually seen, multiplied over the people; its log
is a sum.

*Yes/no* (`BinaryNode`):

    log-likelihood = Σ_i [ y_i · log σ(s_i) + (1 − y_i) · log(1 − σ(s_i)) ]

*Ordered* (`OrdinalNode`), with cut-points γ_0 = 0 < γ_1 < … (γ_0 is fixed because the constant already
sets the level):

    P(x ≤ c) = σ(γ_c − s)        P(x = c) = σ(γ_c − s) − σ(γ_(c−1) − s)

with σ(γ_(−1) − s) = 0 below the lowest level and 1 above the highest. Toy example: 3 levels, γ = 0 and 2,
s = 1: P(0) = σ(−1) = 0.27, P(≤ 1) = σ(1) = 0.73 so P(1) = 0.46, and P(2) = 0.27.

*Category* (`CategoryNode`), one sum s_c per category, with s = 0 for the most common one (the reference):

    P(x = c) = e^(s_c) / Σ_d e^(s_d)

Toy example: scores 0, 1, −1 give e^0, e^1, e^(−1) = 1, 2.72, 0.37, a total of 4.09, so chances 0.24,
0.67, 0.09. Each curve has one λ, shared by all the categories.

In all three, log-likelihood = Σ_i log P(x_i), using the chance the person's own value got.

## 4. Choosing the heights, and the score (`nodes/fitting.py`)

**Heights.** They are chosen to leave small leftovers while the curve stays smooth. How smooth is a
strength **λ** per curve: λ near 0 trusts only the data (wiggly), a huge λ allows only straight lines.
Savings' curve got λ = 11.

**The score.** The *evidence* of an equation is how probable the data is under it, as a logarithm.
Adding 4 to the evidence means the data is e⁴ ≈ 55 times more probable. It rewards small leftovers and
charges for freedom, so a wiggly curve that only fits the noise loses:

    evidence = −N/2 · log(size of the leftovers²)   −   the price of the freedom used
               + what the noise's size and shape add   + the scale's correction

λ is the value with the highest evidence. Kairos finds it by repeating

    λ = noise² · freedom / bending

(freedom: how many directions of the curve the data decided; bending: how much the curve bends) until
the evidence stops rising. Nothing is set by hand, and the same score decides λ, surfaces, scale, noise
and arrows.

**The floor.** An exact formula leaves no leftovers, and the logarithm would go to infinity. So nothing
is trusted beyond 1% of its spread: the leftovers are never taken smaller than that.

**Bands.** The fit also says how unsure each height is, so every curve has a 95% band: income 3 pushes
savings by between 1.81 and 1.85.

### 4.1 The fit in symbols

| Symbol | Meaning | Savings |
|---|---|---|
| N | the number of people | 10,000 |
| y | each person's value on the scale, minus the average (centred) | savings − average savings |
| W | the *design*: one row per person; a column of 1s for the constant, then each curve's bump weights, then each surface's columns | 10,000 rows × (1 + 19) columns (16 intervals, so 19 bumps) |
| β | the coefficients: the constant, then every height | 20 numbers |
| B_j | the bending matrix of curve j | |
| λ_j | the strength of its smoothness belief | 11 |

**Bending.** For a curve with heights h,

    h · B · h = Σ_k (h_(k−1) − 2·h_k + h_(k+1))²

the sum of squared *second differences*. Heights on a straight line cost nothing: 1, 2, 3 gives
1 − 4 + 3 = 0. A peak costs: 0, 1, 0 gives (0 − 2 + 0)² = 4. (Levels and surfaces use the pulls in 3.2
and 3.3 instead.)

**The penalty** puts every belief in one matrix:

    S = ridge · I + Σ_j λ_j · B_j

ridge is a very weak belief that every number is near 0 (0.001; 1/25 for yes/no, ordered and category
variables, where it says that log-odds beyond ±10 are rare). It is needed because the constant and a curve
can trade level (3.1), so without it there is no single answer.

**The heights** make the leftovers small and the bending small at the same time:

    β̂ = the β that makes   ‖y − Wβ‖²   +   β · S · β   smallest
                           leftovers²       bending, weighted by λ

Setting its slope in every direction to zero, −2Wᵀ(y − Wβ) + 2Sβ = 0, gives

    β̂ = (WᵀW + S)⁻¹ Wᵀ y

(*penalized least squares*; `Node.solver`).

**The noise size** is read from what is left over:

    σ̂² = ( ‖y − Wβ̂‖² + β̂ · S · β̂ ) / N  +  floor
    floor = 10⁻⁴ · ( variance of y + Σ_j variance of curve j's pushes )

10⁻⁴ of the variance is 1% of the spread, since √10⁻⁴ = 0.01. That is "the floor" above.

**How unsure the heights are:**

    Cov(β) = σ̂² · (WᵀW + S)⁻¹

The band of a curve at x uses its bump weights w(x):

    curve(x) ± 1.96 · √( w(x) · Cov · w(x) )

1.96 spreads hold 95% of a bell.

**λ** (`BayesianFitting`, after MacKay 1992). For curve j:

    freedom_j = λ_j · [ tr( (ridge · I + λ_j B_j)⁻¹ B_j )  −  tr( Cov_j · B_j ) / σ̂² ]
                         how unsure the bending was         how unsure it is
                         before the data                    after the data
    bending_j = β̂_j · B_j · β̂_j

tr (the *trace*) is the sum of a matrix's diagonal, here a total amount of uncertainty. freedom_j lies
between 0 and the number of heights: how many directions of the curve the data, not the belief, decided.
At the λ with the highest evidence,

    λ_j = σ̂² · freedom_j / bending_j

The code computes the right-hand side, multiplies λ_j by (right-hand side / λ_j)^1.5 (longer steps,
never more than ×100 or less than ×0.01), halves a step that lowers the evidence, and stops when the
evidence rises by less than 0.001.

### 4.2 What the evidence is

The evidence is the **Bayesian evidence**, also called the *marginal likelihood*. It answers: "before
seeing the data, how probable did this equation make the data we actually got?"

Toy example: does income explain savings? Two candidate equations:

| | Equation | Its bet |
|---|---|---|
| A | savings = constant | everything on "income does nothing" |
| B | savings = constant + curve(income) | spread over many possible curves (many sets of heights), because it does not know which is right |

- If savings really follow a curve of income, one of B's many curves matches and B wins by far.
- If income really does nothing, B wasted most of its bet on curves that did not happen, and A wins.

So the evidence rewards a close fit **and** charges, without being told to, for freedom that the data did
not need. That charge is the "price of the freedom used" in the formula above. The smoothness belief
(λ) is the bet itself: it says which curves were thought likely before the data, namely curves that
bend little.

**Continuous variables** have an exact formula for the evidence. **Yes/no, ordered and category
variables** have none, so `nodes/laplace.py` approximates it (the *Laplace approximation*): it finds the
best heights, then treats the fit around that top as a bell whose width comes from how quickly the fit
gets worse away from it.

**The exact formula, derived** (continuous variables, `Node.solver`).

1. *The belief before the data* is a bell over the coefficients: curves that bend much are improbable.

       p(β) ∝ e^( −β · S · β / (2σ²) )

2. *The data, given the coefficients:* each person's value is the sum plus bell noise.

       p(y | β) ∝ e^( −‖y − Wβ‖² / (2σ²) )

3. *The evidence* is the chance of the data averaged over every β the belief allows. This is
   equation B's "spread bet":

       p(y) = ∫ p(y | β) · p(β) dβ

   Both parts are bells in β, and the integral of a bell has a known value:

       log p(y) = −N/2 · log(2πσ²) + ½ log|S| − ½ log|WᵀW + S| − ( ‖y − Wβ̂‖² + β̂ · S · β̂ ) / (2σ²)

   |·| is the *determinant*: how much a matrix stretches volumes.

4. *Use the best σ²* (σ̂² above, without the floor). The last term then becomes −N/2. Dropping −N/2 · (1 +
   log 2π), which is the same for every equation of the same variable, leaves the score in the code:

       evidence = −N/2 · log σ̂²  +  ½ log|S| − ½ log|WᵀW + S|
                  the fit            the price of the freedom used (always ≤ 0)

Toy example of the price: one height, a belief of strength 1, and data that weigh WᵀW = 10,000. The price
is ½ log(1 / 10,001) = −4.6, which is about ½ log N: a number that the data decide fully costs about
½ log N, the same as the BIC price in 3.5. A number that the data barely touch (WᵀW ≈ 0) costs ½ log 1 = 0.

**The Laplace approximation** (`nodes/laplace.py`). For yes/no, ordered and category variables the
integral in step 3 has no formula. Instead:

1. Find the top of the hill

       height(β) = log-likelihood(β) − ½ β · S · β

   with Newton's method: β ← β + (H + S)⁻¹ (g − Sβ), where g is the slope of the log-likelihood and H is
   its curvature (minus its second derivative). For yes/no: g = Wᵀ(y − π) and H = Wᵀ diag(π(1 − π)) W,
   with π_i = σ(s_i). The hill has a single top (the log-likelihoods are concave), so Newton finds it from
   any start.
2. Treat the hill near its top β̂ as a bell. Then the integral has the same form as for a continuous
   variable:

       evidence ≈ height(β̂) + ½ log|S| − ½ log|H + S|

   H plays the part of WᵀW / σ².

### 4.3 One score at every level

| Level | Chosen by |
|---|---|
| Heights | the most probable heights for the current λ |
| λ (one per curve and per surface) | the highest evidence, by the fixed point above |
| Surfaces, scale, noise size and shape | the highest evidence (a surface must add more than 3) |
| Arrows | the graph's score: the sum of the variables' evidence − 4 per arrow (section 5) |

Each variable's evidence depends only on its own parents. So adding, removing or reversing an arrow
changes only the variables the arrow points into, and only those are refitted. `evidence_score.py`
remembers every variable and parent set already scored, which is what makes the search fast enough.

## 5. Finding the graph (`discovery/`)

**Score of a graph** = the sum of its variables' evidence − 4 per arrow. For income and savings alone:

| | income | savings | Total |
|---|---|---|---|
| income → savings | −134.5 (no parents) | 12,035.5 (from income) | **11,901** |
| savings → income | 17,880.8 (from savings) | −7,182.6 (no parents) | 10,698 |

In symbols, with E(v | P) the evidence of variable v with parents P (on its best scale, section 3.4):

    Score(G) = Σ_v [ E(v | parents of v in G) − 4 · (number of parents of v) ]

Since the price is the same for every arrow, it is a belief before the data, log P(G) = −4 · (number of
arrows) + a constant, so Score(G) is the log of how probable the graph is after seeing the data, up to a
constant: log p(data | G) + log P(G).

The score is a sum over variables, so a single change only moves the parts it touches:

    add a → b:       gain = E(b | P_b ∪ {a}) − E(b | P_b) − 4
    remove a → b:    gain = E(b | P_b ∖ {a}) − E(b | P_b) + 4
    reverse a → b:   gain = the "remove" gain for b + [ E(a | P_a ∪ {b}) − E(a | P_a) ]

(The reverse keeps the number of arrows, so the 4 does not change.)

The true direction is ahead by 1,203. Why a direction can be known from data: the equations of the true
graph fit simply (one curve, noise of one kind). The reversed equation is of a stranger form, because
it has to undo a curve with noise inside, and it fits worse.

**The search** (`graph_search.py`):

1. Start with no arrows.
2. Make the single change (add, remove or reverse an arrow) that raises the score most. Repeat until
   none does. Loops are never allowed.
3. Shake the best graph (6 random arrows removed or reversed) and climb again, 20 times. Keep the best.
4. Flag an arrow as **doubtful** if its reverse scores within 3:

       [ E(a | P_a) + E(b | P_b) ]  −  [ E(a | P_a ∪ {b}) + E(b | P_b ∖ {a}) ]  <  3

In step 2, each round looks at **every** possible single change to the whole graph (every missing
arrow that could be added, every arrow that could be removed or reversed), not only at the latest arrow.

**Why a price per arrow, if the evidence already charges for freedom?** Because the search compares
thousands of graphs and keeps the best one. Toy example: flip 1,000 fair coins ten times each, and the
luckiest coin looks biased. In the same way, among thousands of candidate arrows a few gain some points
by chance alone. The price stops those lucky gains.

**Why 4?** A gain of 4 means the data are e⁴ ≈ 55 times more probable with the arrow. That sounds like a
lot, but evidence grows with the number of people, and real effects earn much more:

| Arrow (10,000 people) | Gain |
|---|---|
| income → savings | 19,218 |
| income → Y | 18 |
| savings → Y, a weak effect | 16 |

So the price decides only the borderline arrows. Two ways to read it:

- **As a belief before the data:** a price of 4 says each possible arrow has odds of e⁻⁴ ≈ 1 in 55 of
  existing. Real causal graphs are sparse (few arrows of all those possible), so this is a fair belief.
- **On the usual scale of evidence:** Kass and Raftery (1995) call a difference of 3 to 5 in log
  evidence "strong" (6 to 10 on their 2 · log scale). 4 is in the middle.

**Why 20 restarts, of 6 arrows each?** No theory gives a number. Restarts exist because climbing stops
at the first graph that no single change improves, which need not be the best graph. 20 is a budget of
time.

**Status: neither number has been tested yet.** Every comparison in `diagnostics/worlds/` changes the
equations, none changes the price or the restarts. What would justify them, on all five kinds of made-up
worlds:

| Number | Test | It is justified if |
|---|---|---|
| Price | F1 with prices 0, 2, 4, 6, 8 | F1 is flat around 4 |
| Restarts | the restart at which the best graph was last improved; F1 with 10, 20, 40 restarts | the best graph is almost always found well before restart 20, and F1 is the same with 40 |

The price may be costing real arrows: on the mortgage file, only 30 of 44 true arrows earn it
(`HANDOVER.md`, section 6). Whether they would be found at price 0 is not known.

What it found:

    income  ← no parents
    savings ← income (gain 19,218)
    Y       ← income (18), savings (16)

The gain is how much evidence is lost without the arrow. With only 2,000 people it does not find
savings → Y: savings is almost a function of income, so few people show the difference.

**What is given, not found** (`background.py`): which variable is the outcome, which are roots (if
known), and each variable's kind (continuous, yes/no, ordered, category).

**Interventions:** in a row where a variable was set from outside, its parents did not produce it. That
row is left out of that variable's equation only: E(v | P) is computed on the rows where v was not set,
and every other variable still uses all the rows (as in GIES, Hauser & Bühlmann 2012).

| File | Job |
|---|---|
| `background.py` | what is known beforehand |
| `node_maker.py` | the right node for each kind of variable |
| `evidence_score.py` | the score of one variable with one parent set, remembered |
| `graph.py` | the arrows so far, and the loop check |
| `graph_search.py` | the search |
| `discovered_graph.py` | the result: `summary()`, and `build()` for the causal KAN |

## 6. Did the world change? (`drift/change.py`)

`ChangeFit` takes people from before and after and fits one equation to both, with an extra **change
part** per curve that counts only for the people after. A change is kept only if the data become more
than e³ ≈ 20 times more probable.

Example: 5,000 people before and 5,000 after savings changed from 0.5 · income² to 0.3 · income².

| | Income 2 | Income 4 |
|---|---|---|
| Before: predicted (true) | 1.99 (2.0) | 8.02 (8.0) |
| After: predicted (true) | 1.23 (1.2) | 4.81 (4.8) |

Flagged: the income curve (gain 6,362) and the level (6,999). A shift in *who the people are*, with no
equation changed, is not flagged (tested in `tests/features/drift.feature`). This is why each arrow has
its own curve: the model says **which** mechanism changed.

**In symbols.** Let after_i = 1 for a person from the second period and 0 for the first. The knots are
placed on both periods pooled, and the equation is

    scale(x) = constant + Σ curves + Σ surfaces                    shared by both periods
             + after · ( Δconstant + Σ Δcurves + Σ Δsurfaces )     the change parts
             + noise

- In the design (4.1) this adds a copy of the columns, multiplied by after_i.
- Each Δcurve must average zero over the data, so a change of level shows up only in Δconstant.
- Each change part has its own λ, with the flattening pull Σ_k (Δh_(k+1) − Δh_k)², which costs nothing
  only when the change is zero. Its λ starts at 10⁴ (almost switched off), so a change has to earn its
  way in.
- The gain of change part j is the evidence with it fitted minus the evidence with its λ set to 10⁸
  (switched off), the rest unchanged:

      gain_j = E(all fitted) − E(λ_j = 10⁸)        flagged if gain_j > 3

## 7. Use it

```python
from src.causal_model.discovery import Background, GraphSearch
from src.causal_model.plot import KANPlot

found = GraphSearch(Background(outcome="Y")).run(data)   # data: {name: array}, one value per person
print(found.summary())
model = found.build()                                    # the causal KAN
model.fit(data)
model.node("savings").predict({"income": array})         # what the parents explain
model.node("savings").noise(people)                      # what they do not
KANPlot(model).figure().savefig("curves.png")
```

## 8. What it cannot do (yet)

- **Three parents at once** (a gate on a product): surfaces take two.
- **Hidden causes:** it assumes every common cause is measured.
- **Directions the data do not show:** a straight line with bell noise has none. The flag says so.
- **Counterfactuals and recourse** ("what if this person's income changed?") are not built. The pieces
  are: the noise is recovered, and the equations are in causal order.
- **Online updates:** everything is fitted on a batch.
- **Fairness** is kept out on purpose: the model describes the world; which routes are unfair is decided
  in the recourse search and the monitor.

How well it finds graphs, and what is still wrong: `HANDOVER.md`, sections 5 to 7.
