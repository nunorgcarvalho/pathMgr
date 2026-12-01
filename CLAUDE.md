# pathMgr

**Path Manager** — a python package for **symbolic path analysis**. Three jobs:

1. **Specify** a model of dependencies between variables: directed paths and bidirected
   covariances, with coefficients that are sympy symbols, numbers, or expressions.
2. **Compute** the covariance or correlation between any two variables — including latent
   and intermediate ones — on demand, symbolically.
3. **Draw** the corresponding path diagram, exportable as TikZ (for LaTeX writeups) and as
   a raster image.

## Scope boundary — read this before adding a feature

pathMgr is a **symbolic derivation and visualization tool**. It does **not** fit models to
data: no estimation, no optimization, no fit statistics, no data input at all. Do not drift
into re-implementing lavaan or OpenMx. If a proposed feature needs a dataset, it does not
belong here.

The other boundary is internal and one-directional: `pathmgr.core` is a **generic**
path-analysis engine that knows nothing about genetics, and `pathmgr.genetics` is a layer on
top of it. `genetics` imports from `core`; `core` never imports from `genetics`, and no
genetics concept (`V_A`, `rho_g`, transmission, pedigree) may leak into `core`.
`render` likewise stays out of `core`'s computation path.

## Setup and test

```bash
source ~/alkes_nuno/.venv_py13/bin/activate
cd /n/groups/price/nuno/pathMgr
pip install -e ".[dev]"      # add ",render" once rendering lands
pytest                       # from the repo root
```

Core dependency is **sympy**. Import name is `pathmgr` (lowercase, PEP 8); the project and
repo are `pathMgr`.

## Module layout

```
src/pathmgr/
  core/                 generic path analysis — no genetics, no rendering
    model.py            Model, Variable, DirectedEdge, BidirectedEdge  ← the spec object
    units.py            Units: the scale a model is stated on + its reference population
    symbols.py          SymbolRegistry: symbol identity + safe expression parsing
    text.py             text front-end: from_text / to_text, a thin layer over the builder
    ram.py              closed-form covariance engine  ← RAMEngine
    tracing.py          Wright chain-enumeration engine ← WrightTracer, Decomposition
                        (also the SPECIFICATION for co-path semantics)
  render/               diagram output — never imported by core
    layout.py           node placement: explicit coords + layered auto fallback
    style.py            the drawing conventions, shared by both back ends
    tikz.py             TikZ export + pdflatex compilation
    raster.py           PNG/SVG/PDF via matplotlib (imported lazily)
  genetics/             the genetics layer, built on core
    alleles.py          the allele-level transmission motif ← allele_motif
    pedigree.py         pedigree scaffolding + the g-level unroller ← am_pedigree, g_level_model
                        also the graph distances N_mu / N_lin the path framework is a function of
    am.py               AM dynamics + the equilibrium fixed point ← AMDynamics, equilibrium
    relatives.py        covariance between relatives AT equilibrium ← RelativeOracle
                        the STATIONARY model; a different object from pedigree.py's unroller
    closed_forms.py     the writeup's own closed forms, hand-transcribed, engine-free BY DESIGN
    records.py          check-result record writer (psgs.check_result/1), no popstatgensim import
    plan.py             reader of the compiled plan (psgs.plan/1): symbols (one per id, older entries
                        merged), scenarios, claims, generation references
    exprtree.py         expression trees (JSON) to sympy; index sums expanded over a model's sets
    relation_pedigrees.py  a canonical small pedigree per psgs relation name ("mates", ...)
    path_model.py       builder from a path_model scenario spec (pathmgr.path_model/1) ← PathModel;
                        symbol and node bindings (the node-family map, accessors m(i)/p(i), the
                        index values a model contains), moment statistics -> engine.cov
    statements.py       statement evaluators: verdicts on a plan's symbolic claims (holds / violated /
                        not_applicable), the instances evaluated, assumptions, diagnosis, chain
                        decomposition ← check_plan;
                        run as `python -m pathmgr check PLAN -o RESULTS` (src/pathmgr/__main__.py)
tests/
  conftest.py                 shared helpers: ram_sigma wrapper, canonical() comparison
  battery.py                  THE shared model battery — add models here
  test_agreement.py           the standing property: RAM engine == Wright tracer
  test_model.py               specification API unit tests
  test_text.py                text front-end: grammar, errors, builder equivalence
  test_ram.py                 RAM engine: battery, queries, units, robustness
  test_tracing.py             tracer: enumeration, decomposition, LaTeX, limits
  test_validation_models.py   two hand-encoded models, checked to round-trip
  test_am_spec_spike.py       AM unit vs. the writeup's boxed results
  test_copath.py              co-paths: Sunde's rules, the allele-level decisive test
  test_alleles.py             the allele motif and its validation table
  test_alleles_unstandardized.py   the motif on the document's p_k q_k scale, two generations deep
  test_pedigree.py            the unroller; pins generation indexing at low t
  test_am_dynamics.py         trajectories, equilibrium, convergence; tested at V_P(0) != 1
  test_relative_covariance_section1.py   Section 1 derived by the engine
  test_am_lineage.py          the directed AM encoding: lineal result, equilibrium, mate corr
  test_relative_covariance_section23.py  section 2.3: 16 relationship classes, engine vs closed form
  test_statements_io.py       plan reader, expression trees, index sums, result records
  test_path_model.py          the path-model builder, every psgs relation, R63; the cross-check with
                              popstatgensim needs POPSTATGENSIM_SRC=<checkout>/src (skips without it)
  test_statements.py          verdicts, the numeric path, assumptions, the check command; the end-to-end
                              plan written by popstatgensim needs POPSTATGENSIM_SRC (skips without it)
  test_plan_reading.py        the plan read as ruled: merged symbols, node families, accessors,
                              instances, text-model declarations, the allele scale (self-contained)
  test_notebook.py            re-executes the notebook; skips without nbconvert
  fixtures/
    am_equilibrium_handwritten.pmg   superseded encoding, kept as a regression fixture
scripts/
  scale_ram.py                developer tooling: regenerates docs/scale_ram.md
examples/
  pathmgr_tour.ipynb          THE documentation — four acts, committed executed with outputs
  spec_demo.py                runnable tour: both front-ends, engine, tracer, co-paths
  make_figures.py             produces examples/figures/ — including the highlighted chain
                              and the section-2.3 relationship-class figures (class_*)
  am_equilibrium.pmg          the AM model as text, using a co-path
  figures/                    generated diagrams (tikz + png + pdf)
docs/
  assortment_representation_trap.md   READ THIS ONE — the project's central lesson
  scale_ram.md                measured RAM-engine timings (generated by scripts/scale_ram.py)
  scale_alleles.md            measured M limit for the allele motif
  scale_pedigree.md           measured depth limit, symbolic vs numeric
```

**Naming — the two parents.** Suffix `_m` / `_p` = **maternal / paternal**, never `_f`. Two
distinct axes are in play and they must stay visually apart: *which person* is a **subscript**
(`g_m`, `g_p`) and *which gamete a variant came from* is a **superscript** (`z^{(m)}_p` is the
maternally-inherited allele of the paternal parent). Picking `_p` over `_f` makes the parent label
and the origin label correspond — the maternal parent transmits the child's `z_mat` — which `_f`
did on one side only. Sex plays no part in any model here; these are transmission channels.
Beware: `V_f` and a latent factor named `f` appear in generic-core examples and are unrelated.

**Naming.** `docs/` files are named for *what is inside them*, and two kinds of document are kept
apart: `scale_*.md` are measured limits (`scale_ram.md` is generated — do not hand-edit it), while
a design note recording how a construction works gets its own name. These were all called
`profile_*` and the trap write-up was a section of a generated timing report, where nobody looking
for it would find it. "Profile" also means a role definition one directory up, in `~/thesisMgr`.

## The specification API

```python
import pathmgr as pm

m = pm.Model("bivariate regression")
m.declare("V_1", positive=True)          # declare assumptions BEFORE first use
m.add_vars("x1", "x2", "y")              # observed
m.add_var("f", latent=True)              # latent
m.add_path("x1", "y", "b1")              # directed: y regresses on x1 with coeff b1
m.add_variance("x1", "V_1")              # bidirected self-edge
m.add_cov("x1", "x2", "c12")             # bidirected
m.assume("V_A + V_E", 1)                 # side relation, not an edge
A, S, F, order = m.ram()                 # symbolic RAM matrices
print(m.describe())
```

Conventions, all load-bearing:

- **Directed edge** `a -> b` with coefficient `c` means *`b` regresses on `a`*, and becomes
  `A[b, a] = c`.
- **Co-path** `a -- b` is covariance from **matching**, a third edge type — see the co-path
  section below. Not interchangeable with a bidirected edge in either direction.
- **Bidirected edge** `a <-> b` is a **disturbance** covariance, `S[a, b] = S[b, a]`. On an
  exogenous variable `a <-> a` is its variance; on an **endogenous** variable it is the
  *residual* variance — never the total, which the model implies rather than states. This
  catches people out; say so in docstrings.
- **Latent vs observed** matters twice: `F` selects observed rows, and diagrams draw latents
  as circles, observed variables as boxes. Latents remain legitimate query targets.
- `Model` is a **mutable builder** with `.copy()`. It is not persistent/immutable because
  the driving use case accumulates one growing graph (a pedigree, generation by generation).
  `model.revision` increments on every structural change — **engines must key their caches
  on it**, since the symbolic `(I - A)^-1` is the expensive step.
- `m.assume(...)` records side relations (`rho_g = rho_y * h2_eq`, `V_A + V_E = 1`) that are
  *not* edges. Engines may substitute them in, but only opt-in, never silently.

## The text front-end

`pm.from_text(...)` / `m.to_text()` (or `Model.from_text`). It is a **thin layer over the
builder** — the parser makes builder calls and nothing else, so the two front-ends cannot
diverge in meaning. Keep it that way: no feature may exist in text that the builder lacks.
`tests/test_am_spec_spike.py::test_text_front_end_produces_the_identical_model` is the
guard, comparing the full AM model built both ways.

```
units: unstandardized                  # or: standardized to base generation (gen 0)
latent: g_i, e_i                       # everything else is observed
observed: z                            # only needed for isolated nodes
positive: V_A, V_E                     # sympy assumptions on SYMBOLS
label: g_i = $g_i$                     # rendering label
assume: V_A + V_E = 1                  # side relation, not an edge

y_i ~ g_i + e_i                        # directed; coefficient 1 implied
y   ~ b1*x1 + b2*x2
g_o ~ 1/2*g_m + 1/2*g_p + s_o          # exact rationals, not floats
g_c ~ ((1 + rho_g)/2)*g_p              # parenthesize a compound coefficient

x1  ~~ V_1*x1                          # a variance
g_i ~~ (V_A*pi_ij)*g_j                 # a covariance, expression value

y_m -- mu*y_p                          # a co-path (matching); see the co-path section
S_m -- mu2*Sx_p [couple0]              # [name] names the mating process
```

Directives may appear in any order (they are all processed before the equations), so a
`latent:` line can sit at the bottom. Variables are created on first use in a variable
position. Every parse error carries its line number and the offending line
(`TextSyntaxError`).

**The one rule to internalize: every right-hand-side term must end in a variable name.**
In `(V_A*pi_ij)*g_j` the trailing identifier is the variable and everything before the final
`*` is the coefficient. There is deliberately **no** bare-variance shorthand, because
`g_i ~~ V_A` cannot be disambiguated — is `V_A` the variance of `g_i`, or a variable it
covaries with? Write `g_i ~~ V_A*g_i`. As a backstop, a name used both as a variable and as
a coefficient symbol is rejected outright.

## The RAM engine

```python
eng = pm.RAMEngine(model)
eng.sigma()                       # FULL Sigma over all nodes — the primary object
eng.sigma_observed()              # (F Sigma F^T, observed names) — a view, not primary
eng.cov("g_i", "g_j")             # any pair: latent-latent, latent-observed, observed-observed
eng.var("y_i"); eng.corr("y_i", "y_j")
eng.explain("y_i", "y_j")         # covariance + both variances + UNITS
eng.check_standardization()        # variables whose implied variance isn't 1
```

- **The full matrix is primary.** The whole point of pathMgr is covariances between *any* two
  variables, so `F` is applied only when asked. Never bake the observed filter into the core.
- **Recursive models never form `(I - A)^-1`.** Two topological sweeps build `T = S (I-A)^-T`
  and then `Sigma = (I-A)^-1 T` entry by entry, exploiting Σ's symmetry to halve the work.
  Cyclic models fall back to the explicit inverse — a genuine capability the chain tracer in
  [tracing.py](src/pathmgr/core/tracing.py) cannot match, since a feedback loop has
  infinitely many Wright chains but a closed-form geometric sum. A structurally singular
  `(I - A)` raises `SingularModelError`.
- **`Sigma` is cached against `model.revision`** and rebuilt on any structural change. Build
  the whole pedigree first, *then* query — mutating mid-query pays the build again.
- **Simplification is explicit, never reflexive.** The only automatic step is `expand` per
  entry as it is built (cheap, and what makes terms cancel). `cov` defaults to
  `form="expanded"` — canonical, and the form to compare term-by-term against the tracer.
  `corr` defaults to `"simplified"` because an unsimplified ratio is unreadable. `"raw"` and
  `"factored"` are also available.
- **Side relations are opt-in.** `apply_assumptions=True` substitutes only unambiguous
  `Symbol = expr` relations. A relation like `V_A + V_E = 1` could be solved either way, so it
  is skipped unless you name the symbol to eliminate: `apply_assumptions=["V_E"]`.
- See [docs/scale_ram.md](docs/scale_ram.md) for measured timings and the budget for
  unrolling generations. Regenerate with `python scripts/scale_ram.py N`.

## The Wright tracer

```python
d = pm.WrightTracer(model).trace("y_i", "y_j")
print(d)                          # itemized chains + total
d.total                           # same expression the RAM engine returns
d.to_latex()                      # align* for a writeup; style="tabular" also available
[c.directed_edges() for c in d]   # for highlighting a chain on a diagram
```

A chain is `x <- ... <- u  <->  v -> ... -> y`: backward to an ancestor, **exactly one**
bidirected edge (`u == v` is a variance), then forward. Its value is the product of the
directed coefficients and the bidirected value; the covariance is the sum over chains. This is
the RAM identity written out term by term.

**One classical rule is deliberately not enforced: "no variable may appear twice in a chain".**
It belongs to the *standardized* formulation, where a chain may turn around anywhere using
`Var = 1` and tracing stops at exogenous variables. Here `S` entries are **disturbance**
(co)variances, so a turning point is written explicitly as `u <-> u`, and for an endogenous
variable that is only its residual — the rest of its variance arrives via chains continuing
back to its ancestors, which necessarily visit the turning-point variable in *both* legs.
Dropping those would lose `Var[w]`'s ancestral part entirely. A node may repeat *across* legs;
within a leg it cannot, which in a DAG is automatic. `Chain.revisits` reports them, since
that's what a reader hand-checking against a textbook will query.

**Cyclic models cannot be traced** — a feedback loop has infinitely many chains. Raises
`UntraceableModelError` pointing at `RAMEngine`, never silently truncating. Since co-paths compose
with the inverse fallback too, **`RAMEngine` strictly dominates `WrightTracer` in capability**: any
model the tracer handles, the engine handles, and it also handles cyclic and cyclic-with-co-path
models the tracer cannot. What the tracer alone gives is the *decomposition*. Enumeration is also
capped by `max_chains` (`ChainLimitError`) so a wide lattice fails loudly instead of hanging.

## Co-paths (assortative mating)

A **third edge type**, distinct from both arrows, following Sunde et al. 2025 Nat Commun
(Supplementary Notes 1 and 3 — in `~/thesisMgr/corpus/literature/`, read-only, and the authority
here). A co-path denotes covariance attributable to **matching**, inducing covariance *without
causing variance*.

```python
m.add_copath("y_m", "y_p", correlation="rho_y")       # PREFERRED: the correlation it induces
m.add_copath("y_m", "y_p", "mu")                      # the raw mu; process defaults to the pair
m.add_copath("S_m", "Sx_p", "mu_prime", process="couple0")   # cross-trait: same process
```
```
y_m -- [rho_y]*y_p               # text grammar: BRACKETS mean "this is the correlation"
y_m -- mu*y_p                    # unbracketed: the raw mu
S_m -- mu2*Sx_p [couple0]        # a TRAILING [name] names the mating process
```

**Two quantities, and they are not interchangeable.** `Cov[a,b] = mu * Var[a] * Var[b]`, so a
target correlation `rho` needs `mu = rho / V` for endpoints of variance `V`. Write `[rho]` and the
engines derive `mu` from the model's own variances; write `mu` and you own the arithmetic. Prefer
`[rho]`: matching fixes a correlation, and a hand-written `mu` is right for exactly the variances
it was computed against. Brackets are unambiguous against the trailing `[process]` because the
process bracket is anchored to end-of-line. Diagrams render a declared correlation bracketed,
`[\rho_y]`, so the scale is visible in the figure — this is *not* a standardized `Units` model, it
is one edge stated on the correlation scale.

**How the correlation form is resolved, and why the order matters.** `mu = rho/(sd_a*sd_b)` needs
the endpoints' *true* variances. A co-path does not change the variance of the pair it matches
(`sigma0[b,a] = 0` for two people unrelated before assortment — Sunde's "without causing variance"),
but it **does** change their descendants' — that is the whole content of the AM dynamics. So the
engines resolve co-paths in `copath_resolution_order` (increasing depth of the deeper endpoint) and
compute each one's variances with only the already-resolved co-paths in play. Every dependency of a
co-path at depth *d* sits at depth *< d*, so this is exact, not approximate. The pedigree therefore
declares `correlation=rho_y` and **nothing writes `mu_t` by hand** — which is what closes the
generation-indexing trap for good. `CoPathVarianceError` now fires only for a **cyclic** model,
where "upstream" has no meaning. Two partners' variances are often equal only *given* the recursion
the model recorded via `assume`, so the equal-variance test consults those assumptions; without that
every pedigree result grows a `sqrt` it should not have.

**Why it is not a bidirected edge, and cannot be emulated by one.** Matching induces correlation
among *all the causes* of the matched variables, so the association propagates **backward** up
the graph. An `S` entry is a disturbance covariance and does not. So `S[y_m, y_p] = c` gets
`Cov[y_m, y_p]` right and `Cov[g_m, g_p] = 0`. The decisive check, in `tests/test_copath.py`:
split each parent's `g` into allele nodes and confirm
`Cov[z_mat_m, z_mat_p] = beta^2 rho_y / (4 V_P)` **without it being specified**. A bidirected
edge gives 0 there.

**The coefficient is not the correlation.** Sunde Eq. (1) is `Cov[a,b] = mu Var[a] Var[b]`, so a
target phenotypic correlation `rho_y` needs `mu = rho_y / V_P` — **generation-indexed**, because
`V_P` grows under assortment. With `V_P = 1` in the base generation `mu = rho_y` and every
first-generation test passes while later ones are wrong by a power of `V_P`.

**Tracing rules.** A chain is `[segment] -- [segment] -- ...`, each segment a standard valid
chain. A chain cannot start or end with a co-path, and may use **at most one co-path per mating
process**. Co-paths from *different* processes may combine, and must — that is what accumulates
`((1+rho_g)/2)^d` across generations. Implementing "one co-path per chain" would silently
truncate every multi-generation result to first order in `rho_g`.

**Do not replace the enumeration with sequential rank-one updates against a running `Sigma`.**
That construction (`Sigma += mu*(outer(Sigma e_a, Sigma e_b) + transpose)`, once per co-path)
looks equivalent and agrees wherever each couple pairs with an unrelated partner — including on
the half-sibling pedigree. It breaks once the **couple-relatedness graph has a cycle**: using the
running `Sigma` on *both* legs lets one mating process be crossed twice in a chain. The symptom
is order dependence, so it cannot be right in both orders.
`test_sequential_rank_one_updates_reuse_a_copath` pins this on `A x B` mated, `A` and `B` each
having a child by someone else, and those two children mating.

**The RAM form.** Bundling each leg into a `Sigma_0` entry, a co-path sequence contributes a
scalar times an **outer product** of one `Sigma_0` column and one `Sigma_0` row — which is
exactly why it reaches the causes, where a bidirected edge contributes `B` columns instead. The
engine sums over sequences of distinct-process co-paths, pruning wherever the connecting
`Sigma_0` entry is zero. **`Sigma_0 (I - C Sigma_0)^-1` is NOT the closed form**: it re-uses the
same co-path, adding `rho_y^3 V_P + rho_y^5 V_P + ...` on a single mated pair
(0.3495 against the correct 0.3180). `test_the_geometric_series_form_overcounts` pins that, so
nobody "simplifies" the enumeration into a matrix inverse later. Restricted to distinct
co-paths the sum is a simple-walk enumeration, which has no closed form in general — hence
`CoPathLimitError` rather than a silent truncation.

## Covariance between relatives at equilibrium (section 2.3)

`genetics/relatives.py` answers "what is Cov[g_A, g_B] for this pair in this pedigree" exactly and
symbolically, at assortative-mating equilibrium. `RelativeOracle(pedigree)` is the notebook-facing
entry point; `RELATIONSHIP_CLASSES` is the table of 16 named classes as data.

**It is a stationary model, and that is why it is not `g_level_model`.** Section 2.3 works at
equilibrium and drops the `(eq)` superscript, so `V_A` is one symbol rather than one per
generation, every founder carries `V_A` whatever generation they marry in at, and
`V_K = V_A(1 - rho_g)/2`. `g_level_model` unrolls forward from a randomly mating base and grows
`V_A`; `((1 + rho_g)/2)^d` is **false** there, as [pedigree.py](src/pathmgr/genetics/pedigree.py)'s
own docstring warns. The two agree exactly at the fixed point, which is the sense in which this
model is that one's limit. Nothing asserts stationarity -- `Var[g] = V_A` comes back out of the
engine for every individual, founders and descendants alike, and that is what earns the name.

**`closed_forms.py` must never import the engine.** It is a hand transcription of the writeup's
algebra, and comparing it against the oracle is worth something only while the two sides are
independent. If one ever calls the other, the tests still pass and stop checking anything. When
they disagree, the engine is the oracle and the transcription is the suspect.

**Co-paths here are declared by `correlation=rho_y`, not by a raw `mu`.** The writeup's own
`make_figures.py` writes `mu = rho_y/(V_A+V_E)` by hand and is correct to, *because at equilibrium
every `V_Y` is the same expression*. That is a property of equilibrium, not of the builder, and the
builder walks an arbitrary pedigree -- so the declared form is kept deliberately. Do not
"simplify" it back.

**`eq:chain-weight` (the binomial sum) is authoritative over `eq:chain-weight-cases`.** The two
diverge at exactly one configuration, `N_mu = 1, N_o = 1`, which the writeup's script excludes as
"a meiosis absorbed into a lineal chain". `chain_weight_cases` raises there rather than returning
the branch's value, because a silent wrong answer in that corner would read as a finding about the
engine. No row of the class table is affected either way.

**The class figures show which pedigree each class is measured on.** `examples/make_figures.py`
emits `class_full_sibs`, `class_half_sibs`, `class_step_sibs`, `class_step_step_sibs` and
`class_spouses_of_sibs` as `.tikz` + `.png` + `.pdf`, for the verification notebook in
popstatgenwriteups. Three things about them are deliberate:

- They are drawn from the **equilibrium g-level model itself**, not from a one-node-per-individual
  schematic. The figure is then the model the oracle computes on and cannot drift from it; the cost
  is that it is busier than a bare pedigree sketch, which is the right trade for a diagram a reader
  may hand-trace.
- The four sibling figures are **one pedigree gaining one mating each time**, which is
  `tab:relationship-classes`' own framing of those rows. Drawn as a progression, the picture
  changes by exactly one mating between consecutive figures while the probands stay put.
- `spouses of sibs` is drawn from `spouses_of_sibs_pedigree()`, a minimal six-individual pedigree,
  because `relationship_class_pedigree()` also carries the class but at 21 individuals cannot be
  drawn legibly. The two are checked against each other, so the small one is not a different model.

**A caption is rendered entirely as math.** Both back ends wrap it in `$...$`, so math mode
discards ordinary spaces and reads `**` as a double superscript. Prose in a caption must be
wrapped (`\mathrm{...}`, spaced with `\;`) and expressions must come from `sp.latex`, or the
caption renders as `spousesofsibs` and `rho_g * *2`. `legend=` is **raster-only** — `to_tikz` has
no such parameter, and `emit` splits it out for that reason.

**A per-chain contribution table already exists**: `Decomposition.to_latex(style="tabular")`. That
is the artifact that makes a formula-vs-simulation mismatch diagnosable at a glance, so do not
build a second one. Half siblings are the case worth looking at — Nagylaki's
`(1 + 2 rho_g + rho_g rho_y)/4` decomposes into five routes, and a total alone cannot say which is
disagreeing.

**Nothing caps the number of mating chains on a path** -- "spouses of sibs" uses three, and a test
exists whose job is to fail if a ceiling is ever reintroduced. A cap belongs in a simulator's path
search, never in the symbolic oracle.

**`at()` polices `V_Y = V_A + V_E` but deliberately not `rho_g = rho_y h^2`.** The first is an
identity of the model (GE-indep makes `Cov[g,e]` zero), so a measured `V_Y` that misses it is
carrying contamination worth raising on. The second is the relation whose realized departure the
comparison against simulation exists to *measure*, so enforcing it would defeat the purpose.

## Rendering

```python
from pathmgr.render import to_tikz, to_standalone, write_pdf, to_image, Layout, DiagramStyle

to_tikz(model, layout=Layout({"y_m": (0, 0), ...}))   # snippet to paste into a writeup
write_pdf(model, "fig.pdf")                            # compiles it (pdflatex)
to_image(model, "fig.png", legend=True)                # matplotlib: png / svg / pdf
to_tikz(model, highlight=chain)                        # ONE traced chain, emphasized + captioned
```

**The three edge types must be visually unmistakable**, and that is a correctness concern, not a
cosmetic one: a reader who takes a co-path for a covariance arrow applies the wrong tracing rules
and gets a wrong answer by hand. So the co-path differs on three axes at once and stays
distinguishable in grayscale:

| edge | shape | arrowheads | weight |
|---|---|---|---|
| directed `a -> b` | straight | one | thin |
| bidirected `a <-> b` | **curved** | **two** | thin |
| co-path `a -- b` | straight | **none** | **thick, own color** |

`to_image(..., legend=True)` draws a key. A variance is a self-loop, suppressible with
`DiagramStyle(show_variances=False)`.

**A style flag governs what CONTEXT is drawn; it must never suppress a highlighted edge.**
`show_variances=False` still hides the surrounding variances, but the chain's own are always drawn
and emphasized — in the allele chain the two `z <-> z` loops carry the `1/2 * 1/2` that produces the
whole `/4`, so hiding them makes the figure contradict its caption and leaves a hand-tracing reader
off by a factor of four. `DiagramStyle.draws_variance()` is where the rule lives; any new filter
must follow it, and `test_the_suppression_rule_is_stated_once_and_covers_every_filter` enumerates
them.

**Highlighting a traced chain is the figure this project exists to produce** — the diagram and
the covariance in one object. Pass any `Chain` from the tracer; its edges are emphasized, the rest
faded, and the caption gives both the Wright chain and **the product being formed**
(`Cov[...] = 1/2 · β · μ · β · 1/2 = ...`), from `Chain.tex_factors()` / `tex_contribution()`. `examples/make_figures.py` produces
it for the allele-level model, where the highlighted chain *is* the proof that a co-path reaches
the causes.

**Compaction is a display step, and it verifies itself.** `UnrolledModel.compact(expr)` rewrites a
result with `V_P(t) = V_A(t) + V_E` and `rho_g(t) = rho_y V_A(t)/V_P(t)` — so the avuncular
covariance reads `V_A0*(1 + rho_g_0)*(1 + rho_g_1)/4` instead of a ratio of four sums. `cov()` is
unchanged and nothing downstream consumes the compacted form. Three things it does deliberately:
every candidate is checked by substituting `compact_definitions()` back and comparing, so it can
decline to shorten but **cannot alter a value**; it is applied **per generation**, because
eliminating `V_E` globally instead mixes generations and makes results *longer*; and it needs the
derived sums intact, so it works on `factor()` output and not on `expand()` output. `V_P(t)`
collapses to 1 **only when the model states it** via `assume` — never inferred from numbers.
`explain_compaction()` gives the one line that must accompany a compacted result.
`Equilibrium.compact()` does the same for the fixed point, where the radicand
`(V_A0 + V_E)**2 - 4 V_A0 V_E rho_y` is otherwise expanded beyond recognition.

**Careful with `Model.substitutions(solve_for=[...])`**: it takes the **first** assumption
mentioning the symbol. On an unrolled model, asking it to eliminate `V_E` returns the `V_A`
recursion solved for `V_E`, not whatever relation you had in mind, and says nothing. Solve the
specific relation yourself when you know which one you mean.

**The caption goes through the style, like every other label.** It is the only part of a figure
that renders arbitrary symbolic expressions, so it is the part most likely to need adjusting, and
it used to bypass `DiagramStyle` entirely — which produced figures whose caption *contradicted* the
diagram above it (`show_unit_coefficients=True` drew seven factors while the caption wrote three).
`DiagramStyle.caption_options()` supplies the caption's share of the style as plain kwargs, because
`core` may not import `render`; `Chain.tex_caption(omit_unit=..., latex_names=...)` takes them.

**`latex_names` renders a symbol the way the *document* names it** — `{V_A0 + V_E: r"\VPo"}` — the
analog of `node_label_overrides` but keyed by expression, and it applies to edge labels as well as
captions so one figure cannot call the same sum two different things. **Composite** keys work, not
only plain symbols, which is the case that actually came up; `pathmgr.core.tracing.tex()` does it by
substituting a placeholder symbol, longest key first. Note the raster back end **drops names it
cannot typeset**: a document macro is defined in the document, and matplotlib's mathtext has never
seen it, so `to_image` falls back to the plain expression rather than raising mid-`savefig`. TikZ
output, which goes to real LaTeX, keeps them.

**A repeated coefficient can be coded into the edge instead of labeled on every edge.**
`code_repeated_coefficients` (OFF by default — it changes a dense figure by design) lifts any
coefficient appearing on `coefficient_code_threshold` edges into the legend, drawing those edges with
a color **and a dash pattern**. The dash is not decoration: color alone would fail this module's own
grayscale principle, and printed it would leave every coded edge an identical black line *with its
label removed*. Solid is reserved for uncoded edges. Keyed on the **value**, never the edge type, and
directed/bidirected counted separately — grouping by "self-loop" would state one number for several
different ones. Highlight wins on color and width; **the dash survives highlight and fade**, so
coefficient identity is not erased by studying a chain. Assignment is hashed, not sorted, so it is
*stable*: a new coefficient does not reshuffle the others and the writeup does not churn. Off when
`highlight=` is passed. `CoefficientCoding.coded` is the elided set, exposed as data —
`coefficient_legend_tikz` is a convenience built on it, never the only route.

**Escape hatches, because automation will never win the hardest figures.**
`label_placement_overrides` sets *where* a label goes (`label_overrides` only ever set its text),
`loop_overrides` aims a variance loop, and `suppressed_labels` removes one entirely. All keyed either
way round, like `label_overrides`. An overridden label is still an obstacle, so pinning one by hand
does not quietly break its neighbors. Suppression is enforced in `edge_label`, not per back end —
honoring it in placement and forgetting it in a renderer is exactly what the moved-loop regression
was made of.

**`diagnose()` also reports the figure's SIZE, because nothing else did.** Every collision metric
asks "do things overlap each other"; none asked "how big is the whole picture" — so the placer could
improve every number it knew about while making a figure too wide for its page, and report success.
That happened: a `sidewaysfigure` came out 0 collisions / 0 ambiguous / 0 crossings and gained an
overfull hbox, because the two outermost loops had open air beside them and went flat sideways,
putting their labels outside the node span. `Extent` reports width, height, the node span, the
`overhang` between them, and which labels reach outside it; `diagnose(max_width=…)` turns that into
a tripwire that names the responsible labels. **Report only** — the placer is not made to optimize
under a size budget, which would trade away collision-freedom nobody asked to lose. The absolute cm
are estimated (~5% low on the measured figure); the overhang and the named labels are the exact,
actionable part.

**Ambiguity does not count leadered labels.** A hairline back to the edge resolves attribution by
construction, so counting it as ambiguous undercounts leaders on exactly the figures they exist for.
They are reported separately as `leadered` rather than dropped — "moved far and connected" is a
different state from "unattributable", and folding them into a quietly better number would improve a
metric for a reason no reader could see. Re-reporting the existing figures: ambiguous 53 → 39, with
14 reclassified; the writeup's four figures have none, so their numbers were already honest.

**Group a decomposition by crossing set before believing a chain's factors.**
`Decomposition.by_crossings()` groups chains by *which matings they cross* and sums each group;
`report("crossings")` prints it. This is a correctness affordance, not a convenience: **a single
chain's factor list looks exactly like an explanation** — a product of recognizable quantities in
the right shape — and is correct for that chain while not being what the person it runs through
contributes. Where a mating chain passes through someone, one chain turns on their `e` and carries
`V_E`, another turns on their `g` and carries `V_A`; only the group sum puts `V_P` in that slot,
which is what the theory says. Reading one chain instead caused a real error downstream.

A group's sum reports a product only when there honestly is one, and says which kind:
`"aligned"` (members agree on every factor but one, so the sum is the common factors with that slot
summed — an exact chain-ordered product), `"factored"` (`sp.factor` is a single product, but with no
chain order to report), or `"none"` (report the sum, claim nothing). **Every product is verified
against the sum before being returned**, because a plausible-looking factorization that is wrong is
precisely the failure this view exists to remove. A summed slot is parenthesized, for the same
reason.

**Two method notes, both learned the hard way, both likely to recur.**

- **A mechanism cannot be both the escape hatch and one of the ordinary options it escapes from.**
  Offering leader-line placements as ordinary candidates carrying a penalty fired *zero* leaders on
  every real figure, and not because the penalty was mistuned: the penalty that stops an uncrowded
  diagram sprouting hairlines is necessarily larger than the cost of the collisions leaders exist to
  fix. The escape hatch has to be a second pass, reached only when the ordinary options have failed.
- **Measuring a consumer's figure with anything but the consumer's own style call is not measuring
  their figure.** A reproduction of a reported defect came back clean because it used an
  approximation of the writeup's style instead of its actual call, which maps a long expression
  through `latex_names` and blanks several labels. Import their generator and use their style.

**`diagnose()` reports; it does not fix** — following `edge_node_crossings`. It covers **model**
health as well as layout, because a figure that draws beautifully from a model that cannot be
resolved is the worse failure: it flags a co-path declared by `correlation=` on a node carrying
another co-path (one person with two mates — every half-sibling pedigree), which the engines raise on.
A figure script asserts `diagnose(model, layout, style).ok`.

**A moved self-loop's label is emitted at an absolute coordinate**, never in the path. TikZ puts an
in-path label at `midway`, which for a loop is *on the arc*, and `pmLabel` is `fill=white` — so the
label erases the loop it annotates. The broken output compiles clean, scores clean on the collision
metric, and is stable under the determinism test. Only an assertion on the **emitted** file catches
it; placement had computed the right point all along and the emitter threw it away.

**Label placement is measured, not eyeballed.** `render/diagnostics.py::collision_report` counts
and totals label-label, label-**foreign**-edge and label-node overlaps plus ambiguous labels, and a
placement change is judged by that number across the writeup figures and the battery — you cannot
see whether a change helped, because the eye goes to the worst label and ignores four new small
ones. Rect overlaps are reported as area; a label over a line as the **length of line covered**,
since the area of intersection with a zero-width path is zero and the covered length is exactly how
much of the line the label's white fill erases.

Four things the pass does that are easy to get wrong:

- **A label may sit on its OWN edge** — that is what `fill=white` is for — but not on anybody
  else's. Without that distinction every label flees the edge it annotates.
- **The one exception is a self-loop's own arc**, which IS an obstacle for its own label: a `1/4`
  bisected by the loop it annotates is the most visible defect a crowded figure has.
- **Zero overlap is not enough.** A label can sit in clear space and still belong to nobody, so
  there is an ambiguity term: it must end up nearer its own edge than any foreign one.
- **Rect overlaps are scored as a fraction of the label's own area**, not as raw cm². Raw areas are
  small numbers next to a covered edge length, which made a label-on-a-node look cheaper than a
  label-on-a-line — measured, label-node collisions went *up* while everything else improved.

Self-loops participate in placement, choosing a direction and looseness. A loop appears in the
placements dict **only if its default collided**; absent means "draw it as you always have", which
is what keeps an uncrowded figure byte-identical. **Determinism is not negotiable** — same model in,
same TikZ out, byte for byte, asserted by a test. A nondeterministic figure makes a writeup diff
unreadable.

**Label sizes are estimated, and the estimator knows two structural facts.** `style.text_width`
models a math label per atom: a superscript and subscript on the same base **stack**, so they cost
`max(sup, sub)` and not their sum, and a `\frac` is as wide as its wider part. Fitted against
fifteen actually-compiled labels: a plain character count was **23.7% mean / 68.3% worst** error,
this is **7.4% / 20.6%**. It matters because the old count made exactly this project's symbols
(`z^{(m)}_{o1,1}`) come out 55–68% too *wide*, so labels fled space they could have used. A
two-pass compile reading back real node dimensions is the proper fix and a much bigger job.

**Nodes are sized by their contents** (`rectangle_inset` / `ellipse_inset`, with
`node_min_*` only a floor for a one-character label) — a uniform `minimum width/height` is what
makes a diagram crowded. Ellipses get a larger inset because an ellipse has proportionally less
usable area than its bounding box; that is geometry, not padding.

**Edges stop at each node's real boundary**, computed per node in
[placement.py](src/pathmgr/render/placement.py). A constant clearance under-shortens for a wide
ellipse and over-shortens for a small node, which is how arrowheads end up buried. Draw order is
node fills → edges → node text, in *both* back ends, so an edge crossing an unrelated node stays
visible without ever running across a label.

**No edge is drawn through a third node.** Two mechanisms, in that order. The pedigree layout
places children near their parents and gives each individual a block narrower than the spacing
between people, so most crossings never arise — those spacing defaults were found by *measuring*
crossings over a grid and are load-bearing, not taste. Whatever still crosses gets a targeted bend
from `route_edges`, which tries zero first, so an edge with a clear path is never touched and clean
figures stay byte-identical. `edge_node_crossings` is the geometric check, kept as a test at three,
four and five generations because the count grows with depth.

**Edge labels avoid collisions, deterministically.** A greedy candidate-and-score pass
(positions along the edge × perpendicular offsets) scored against node boxes and already-placed
labels. The exact midpoint is always the first candidate, so an uncluttered diagram is unchanged.
Determinism is not a nicety — identical model in, identical TikZ out, or figure diffs in the writeup
become unreadable; there is a test. Both back ends share the pass so they cannot disagree.

**Layout**: explicit coordinates are the reliable path and what pedigrees should use
(`pedigree_layout` takes a generation per individual). The layered auto fallback exists so an
arbitrary model renders at all — its bar is "legible and correct", and it does one barycenter pass
to cut edge crossings. Do not sink time into making it beautiful.

**Dependencies.** The TikZ output needs `tikz` with `shapes.geometric` (latent ellipse) and
`arrows.meta` (the default Stealth tips — TikZ's built-in `->` draws a hairline that is hard to see
on anything wider than a few nodes), plus `xcolor`. `popstatgenwriteups`' `config.sty` loads all of
these. `to_standalone` emits only the libraries the chosen style needs, and
`DiagramStyle.portable()` drops back to built-in tips for a snippet going somewhere that may not
load `arrows.meta`.

`standalone.cls` **is** genuinely absent from this TinyTeX and cannot be added without a TeX Live
infrastructure update, so `to_standalone` defaults to `article` with the page sized to the drawing.

Two environment gotchas worth keeping: a raw `#RRGGBB` in TikZ trips `Illegal parameter number`
(`#` is a TeX special), so colors are emitted as `\definecolor` declarations; and `write_pdf`
calls `pdflatex` directly rather than `latexmk`, since the system perl on compute nodes is
incomplete. **Verify a compile by `grep -c '^!' file.log`, not by whether a PDF appeared** —
`-interaction=nonstopmode` writes one anyway after a hard error, and `write_pdf` checks the error
count for exactly that reason.

**Probing for a TikZ library: `kpsewhich tikzlibraryX.code.tex` gives false negatives.** Some
libraries ship as `pgflibraryX.code.tex` instead — `arrows.meta` is one, and probing the wrong name
made it look absent here. Check both, or just try compiling `\usetikzlibrary{X}`.

matplotlib is an optional extra (`pip install -e ".[render]"`) imported lazily, so `import pathmgr`
never needs a drawing dependency — a test asserts that.

## The allele-level motif

```python
from pathmgr.genetics import allele_motif
motif = allele_motif(n_variants=2, n_children=2)
motif.z("m", "mat", 0)    # the allele m inherited FROM THEIR MOTHER at variant 0
motif.x("o", 0)           # the child's diploid genotype at variant 0
doc = allele_motif(n_variants=2, alleles="unstandardized", n_generations=2)
doc.p, doc.q              # (p_0, p_1), (q_0, q_1): alleles of variance p_k q_k, the document's scale
doc.generation            # {"mm": 0, "mp": 0, "pm": 0, "pp": 0, "m": 1, "p": 1, "o": 2}
```

**Two scales.** `alleles="unstandardized"` is the writeup's: centered alleles of variance `p_k q_k`,
`V_A0 = sum_k 2 p_k q_k beta_k^2`, with `q_k = 1 - p_k` recorded by `assume` and not substituted.
`alleles="standardized"` (the Python default, kept for the figures and the older tests) gives each
founder allele variance 1/2, i.e. the same motif at `p_k q_k = 1/2`. A `path_model` spec defaults to
the document's scale (design section 7) and builds the standardized form only when it asks; on a
standardized model the adapter refuses the variance or covariance of alleles, never reading
`2 p_k q_k` as 1, but reads their correlation, which is scale-free.

**Deeper motifs.** `n_generations` builds a binary tree of assortatively mated couples (each person's
parents are their name plus `m`/`p`), ending in the couple `m`, `p` and their children. Later
couples' co-paths are declared by correlation. Compare its expressions with `sp.cancel`: they run to
thousands of operations, and `simplify` or `RAMEngine.corr` will not finish.

Alleles are indexed by **parental origin, not by transmission**. "Transmitted" is defined relative
to a chosen descendant, so it is not a property of an individual and cannot be carried up a
pedigree; maternal/paternal origin is intrinsic, which makes the motif reusable at every
parent–child pair. Transmission coefficients are **1/2, not sqrt(1/2)** — they are regression
coefficients, and `E[child's allele | maternal] = (A + B)/2`.

**The only cross-couple statement in the model is one co-path between the founders' phenotypes.**
Every allele covariance, the offspring's linkage disequilibrium, and the departure from
Hardy–Weinberg are *derived*. Replace that co-path with a bidirected edge and all of them go to
exactly zero — which is the sharpest test of the co-path there is.

Two results worth knowing:

- **`Var[g_o] = V_A + rho_g V_A / 2` is exact, not a polygenic approximation.** The diagonal and
  off-diagonal contributions combine into a perfect square,
  `sum_k beta_k^4 + sum_{k≠k'} beta_k^2 beta_k'^2 = (sum_k beta_k^2)^2`.
- **Per-variant inflation is `1/M` of the total.** Be careful which ratio:
  `diagonal/(diagonal + off_diagonal) = 1/M` is the share, while `diagonal/off_diagonal = 1/(M-1)`.
  The share is the rigorous version of the hand-wave, and it is *why the g-level model is
  legitimate*.

**Segregation residuals are not optional.** The child's genotype is not determined by the parents'
— only its conditional distribution is. Omit them and you have written down blending inheritance,
which halves `V_A` every generation (there is a test that does exactly this and checks it halves).
**Their variance is read off the model, never written as a constant**: the builder computes
`(Var z_mat + Var z_pat - 2 Cov)/4` of the transmitting parent with the engine, which is the
writeup's eq:seg-var-allele, `(p_k q_k - D_k/k)/2`. Founders have `D = 0` (so `p_k q_k / 2`, or
`1/4` standardized), but their children acquire `D^(1)_k/k = p_k^2 q_k^2 beta_k^2 rho_y / V_Y0`, so a
grandchild's residual is smaller, while its allele keeps variance `p_k q_k` (Constant-freq comes
back out). Summed over variants the shortfall, `sum_k beta_k^4 p_k^2 q_k^2 rho_y / V_Y0`, is exactly
what the g-level unroller drops by holding `V_K` constant; a test pins it at generation 2.

See [docs/scale_alleles.md](docs/scale_alleles.md): comfortable to M = 12, but **M = 2 is the
right size to work at** — every result is visible there and the expressions stay readable.

## The pedigree unroller

```python
from pathmgr.genetics import am_pedigree, g_level_model, AMParameters
pedigree = am_pedigree(n_generations=2, children_per_couple=2, half_sib_at=0)
unrolled  = g_level_model(pedigree)                        # symbolic
fast      = g_level_model(pedigree, AMParameters(values={"V_A0": 0.4, "V_E": 0.6, "rho_y": 0.3}))
pedigree.relationship("i0_0", "i2_0")   # 'lineal' — derived from structure, never stored
```

`Pedigree` is **structure only** and knows no genetics; the builders walk it. A test asserts that
boundary against the code of `Pedigree`/`am_pedigree` rather than the module text.

**Two things here are easy to get wrong quietly, and both are pinned by tests.**

*Generation indexing.* The relative-pair formulas index to the **parents'** generation:
`Cov[sibs] = Cov[g_parent, g_child] = V_A(t)(1+rho_g(t))/2`. Using the offspring's `V_A` is wrong by
~4e-4 near equilibrium — indistinguishable from numerical noise — but by 1.6e-2 at the first
generation. **Test the indexing at low `t`**; near equilibrium it would pass either way.

*`((1+rho_g)/2)^d` is equilibrium-only.* On a finite unroll a lineal pair spanning several
generations is a **chained product using each generation's own `rho_g`**, not a power of one. Never
reconcile a mismatch by adjusting the formula. At equilibrium `V_A` stops moving, the index becomes
invisible, and the writeup's boxed forms come back.

`mu_t = rho_y/V_P(t)` is recomputed per generation, and `V_A(t)`/`V_P(t)` are carried as
**per-generation symbols** so each coefficient stays one ratio however deep the pedigree goes. That
also makes the indexing visible in the rendered figure — the two co-paths in
[examples/figures/am_pedigree.pdf](examples/figures/am_pedigree.pdf) are labeled `rho_y/(V_A0+V_E)` and
`rho_y/(V_A1+V_E)`.

`V_K` is **held constant** at `V_A(0)/2` — an explicit `AMParameters` field, not an assumption. That
is the model Sunde et al. and the writeup both use. Which of `rho_y`/`mu` is held constant is also
explicit: holding `mu` is a *different model*, available so the difference can be shown rather than
stumbled into.

Depth: **symbolic to ~6 generations, numeric past 10** — see
[docs/scale_pedigree.md](docs/scale_pedigree.md). The split matters: use
`AMParameters(values=...)` for trajectories.

## Dynamics and equilibrium

```python
from pathmgr.genetics import AMDynamics, equilibrium, plot_trajectories
equilibrium()                                   # symbolic fixed point, derived not quoted
AMDynamics(0.4, 0.6, 0.3).trajectory(12)        # V_A(t), rho_g(t), h2(t), relative pairs
plot_trajectories(AMDynamics(0.4, 0.6, 0.3), "dynamics.png")
```

**The recursion is read off the engine, not asserted.** `recursion_from_model` builds a
one-generation pedigree and asks for `Var[g_child]`; it comes out as
`V_K + V_A(t)(1+rho_g(t))/2` because that is what the path model implies. Every equilibrium result
is then derived from it, so the boxed results are reproductions rather than restatements.

**The fixed-point quadratic is NOT the writeup's form.** `relative_covariance.tex` gives
`(1 - V_A0) rho_g^2 - rho_g + rho_y V_A0 = 0`, which is correct *there* because the writeup fixes
`V_P(0) = 1` and uses it to eliminate `V_P`. It is **20% wrong at `V_P(0) = 1.2`**. The general form,
which the package derives and which reduces to the writeup's exactly when `V_A(0) + V_E = 1`:

```
V_E rho_g^2  -  rho_g V_P(0)  +  rho_y V_A(0)  =  0
```

Equilibrium is solved **explicitly**, never by unrolling until things stop moving.
`AMDynamics.generations_to_converge()` reports 6 generations to 1% and 10 to 0.1% — an independent
reproduction of Sunde et al.'s six-to-ten.

**Never choose test parameters that sum to 1.** Three separate results in this project have been
right at `V_P = 1` and wrong elsewhere: seven rows of the allele table, one value in the co-path
table, and this quadratic. `AMDynamics.unit_phenotypic_variance` flags the case so it is never
silent, and every scale-sensitive test runs at three scales of which only one is 1.

## The correctness property — do not let this rot

`tests/test_agreement.py` asserts the two engines agree symbolically (`simplify(a - b) == 0`)
on every variable pair of every model in `tests/battery.py`. **Add a model to the battery and
it is covered automatically** — nothing in the agreement test needs editing. This is the
project's principal defense against subtle tracing bugs and the reason the package is worth
writing rather than doing by hand. When you add a feature or a model, add it to the battery.

## Gotchas that shaped the design

**Symbol names collide with sympy builtins, silently.** The notation of statistical
genetics is a minefield: plain `sympify` turns `pi` (realized relatedness) into 3.14159…,
`E` (environment) into Euler's number, `beta` and `gamma` into special functions, `I` into
the imaginary unit; `S`, `N`, `O`, `Q` are singletons. `SymbolRegistry.parse` therefore
parses with a curated global namespace of constructors and functions only, so every bare
identifier becomes a plain `Symbol`. The reserved names are exactly the keys of
`symbols._SAFE_GLOBALS`.

**Symbol identity depends on assumptions.** In sympy `Symbol('V_A') != Symbol('V_A',
positive=True)` — distinct objects whose expressions will not cancel. Each `Model` owns a
registry so one name is always one Symbol. `declare()` must precede first use; re-declaring
differently raises rather than silently bifurcating. New names get `real=True`.

**"Standardized" is not a complete statement.** Wright's classic tracing rules assume
unit-variance variables, but the genetics is written in unstandardized components (`V_A`,
`V_E`, `V_K`) on a scale that *shifts every generation* under assortative mating. So
`Units.standardized()` refuses to construct without a named reference population, and every
result must carry the model's units so a returned expression is never scale-ambiguous.

**Infinite ancestral regress.** At AM equilibrium the ancestral graph extends back forever.
A naive tracer will not terminate or will silently truncate. Finite-generation unrolling
terminates by construction; equilibrium must come from an **explicit fixed-point solve**,
never from "unroll a lot". A tracer must fail loudly rather than truncate.

**Ask for the entry, do not build the matrix.** With co-paths, materializing the whole `Sigma` pays
an `O(n^2)` outer product per co-path sequence while a single entry pays `O(1)` — a 300× difference
at five generations. `RAMEngine.cov` computes the entry directly and never materializes `Sigma` when
co-paths are present. `sigma()` is still the primary object; it is just the wrong tool at depth.

**Symbolic blowup.** sympy expressions grow fast with pedigree depth. Simplify deliberately
at defined points; do not assume `simplify()` is cheap. For a recursive (acyclic) model,
prefer forward substitution in topological order over a general symbolic matrix inverse.
Also: sympy will not always reduce what looks obvious — `sqrt((V_A + V_E)**2)` survives
`simplify()` even with both symbols declared positive. Compare squared, or `factor` inside the
root.

**Bidirected edges on endogenous variables are a trap.** A bidirected edge is a covariance
between *disturbances*. For two exogenous variables that coincides with their covariance,
which is why the distinction is easy to miss. For an endogenous variable it does not, and if
that variable has no disturbance variance of its own its disturbance is identically zero and
cannot covary with anything — so asserting that it does yields a `Sigma` that is **not
positive semi-definite**, with an implied correlation above 1 and no other complaint.
`Model.validate()` reports this as an error, and the warning case (endogenous but with a
disturbance variance) too. This bit while writing the RAM profile: encoding assortative mating
as `g_m <-> g_p` is right for a founding couple and wrong the moment a mate is
someone's child. The fix is to make assortment a **directed path from the partner's
phenotype** — the full account, including the co-path encoding that supersedes it, is
[docs/assortment_representation_trap.md](docs/assortment_representation_trap.md), which
matters for [pedigree.py](src/pathmgr/genetics/pedigree.py).

## Correctness properties

**The two-engine property (standing, non-negotiable).** Every covariance is computed two
ways — the RAM identity `Sigma = F (I - A)^-1 S (I - A)^-T F^T`, and explicit Wright chain
enumeration — and they must agree **symbolically on every model**. Keep this a property
test over a corpus of models. It is the project's main defense against subtle tracing bugs,
and it is why the package is worth writing rather than doing by hand.

**Ground truth already exists.** `popstatgenwriteups`'
`writeups/statistical_genetics/relative_covariance/relative_covariance.tex` carries
hand-derived boxed results to validate against — notably `rho_g = rho_y h2_eq`,
`V_A_eq = V_A0 / (1 - rho_g)`, the collateral result `V_A_eq ((1+rho_g)/2)^d`, and the
lineal result `V_A_eq ((1+rho_y)/2)((1+rho_g)/2)^(d-1)`. Published cross-checks: Sunde et
al. 2024/2025 Nat Commun, in `~/thesisMgr/corpus/literature/` (read-only). **If pathMgr and
the writeup disagree, the disagreement is a finding** — surface it to the user rather than
silently conforming to either.

## Conventions

- Tests live in `tests/`, run with `pytest` from the repo root, and stay green.
- Project-repo commits do **not** reference thesisMgr task IDs.
- Tracked as thesis work in `~/thesisMgr` (project `pathMgr`); see
  `~/thesisMgr/.claude/profiles/worker-pathMgr.md`.
