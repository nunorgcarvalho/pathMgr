# pathMgr inventory, November 2026

Read-only survey of pathMgr (branch `integration`, from `main` at `c2b606c`) and of how
popstatgenwriteups (branch `restructure`) uses it. Written as input to the integration
architecture design, whose question for pathMgr is: can it read the same machine-readable
translation of the writeup (symbols, assumptions, checkable equations) that the simulator's
checks read, and confirm statements by path tracing where path analysis applies?

References are `file:line` in this repository unless prefixed `psgw:`, which is
`popstatgenwriteups/writeups/statistical_genetics/relative_covariance/`. Nothing in
popstatgenwriteups was modified. No individual-level data is involved anywhere in this survey.

## 1. Summary

- pathMgr is a mature symbolic engine (about 18.7k lines including tests, 34 commits): a model
  builder, two covariance engines that must agree, a text front end, a TikZ/raster renderer, and
  a genetics layer that already encodes the writeup's assortative-mating model and its section 2.3
  relationship classes.
- It already serves the writeup, but through **Python code the writeup author wrote by hand**
  (`psgw:figures/make_figures.py`, 4176 lines, about 35 `check_*` functions, roughly 1500
  asserts). Each check builds a model for one figure or table and asserts hand-typed expressions.
  Nothing reads a declarative description of the document.
- Strengths for the integration: exact symbolic output, a clean separation between a generic core
  and a genetics layer, a text spec that round-trips, and a standing two-engine agreement test.
- Gaps for the integration: no declarative input (everything is Python objects), no notion of
  "statement", "assumption scope", or "verdict", a genetics layer wired to one model family
  (`y = g + e`, `V_A`, `V_E`, `rho_y`), and several statement classes that path analysis cannot
  express at all (section 5).

## 2. The model specification format and API

### 2.1 Objects (`src/pathmgr/core/model.py`)

| Object | Where | Meaning |
|---|---|---|
| `Variable` | model.py:30 | name, `latent` flag, optional label; `observed` is derived (:38) |
| `DirectedEdge` | :46 | `src -> dst`, sympy coefficient; becomes `A[dst, src]` |
| `BidirectedEdge` | :58 | disturbance covariance; `a <-> a` is a variance (`is_variance` :66) |
| `CoPath` | :75 | third edge type, covariance from matching (Sunde et al. 2025); `process`, and either raw `coefficient` (mu) or declared `correlation` |
| `Model` | :262 | mutable builder, `revision` counter (:593) that engines key caches on |
| `Units` | `core/units.py:19` | `unstandardized` or `standardized(reference)`; a standardized model must name its reference population (:36) |
| `SymbolRegistry` | `core/symbols.py:47` | one Symbol per name, assumptions declared before use, safe string parsing (:85) |

Builder API (model.py): `declare` (:283), `sym` (:290), `expr` (:294), `add_var`/`add_vars`
(:299, :311), `add_path` (:325), `add_cov` (:347), `add_variance` (:364), `add_copath` (:368),
`remove_*` (:456-480), `assume` (:494), `assumptions` (:510), `substitutions` (:513), matrices
`A_matrix`/`S_matrix`/`F_matrix`/`ram` (:615-644), `cycles`/`is_recursive` (:649, :671),
`validate` (:675), `copy` (:799), `describe` (:826).

Semantics worth knowing (all load-bearing for an adapter):

- `a -> b` with coefficient `c` means `b` regresses on `a`. A bidirected self-edge on an
  *endogenous* variable is its **residual** variance, not its total (CLAUDE.md, "The
  specification API").
- Coefficients and covariance values are arbitrary sympy expressions (`V_A*pi_ij`, `1/2`), parsed
  safely so that `pi`, `E`, `beta` etc. stay symbols (symbols.py:1-20, :85).
- `assume(lhs, rhs)` (model.py:494) records a **side relation**, not an edge. Engines substitute
  these only on request (`apply_assumptions`, see 3.1). This is the closest existing thing to an
  "assumption" object, but it is an algebraic relation among symbols (`V_A + V_E = 1`), not a
  structural claim.
- Structural assumptions are encoded **by the absence of edges** (no `g_i -> e_j` edge is the
  No-IGE assumption; `tests/test_relative_covariance_section1.py:23-35` asserts the consequences
  the engine derives). There is no first-class record of which assumption justified which absence.

### 2.2 Text front end (`core/text.py`)

`from_text` (:94) and `to_text` (:366) are a thin layer over the builder; the test
`tests/test_am_spec_spike.py:82` guards that both front ends build the identical model.
Directives: `units:`, `latent:`, `observed:`, `positive:`, `label:`, `assume:`. Equations:
`y ~ b1*x1 + b2*x2` (directed), `x ~~ V*x` (variance/covariance), `a -- mu*b [process]` and
`a -- [rho]*b` (co-path, bracket means declared correlation). Errors carry line numbers
(`TextSyntaxError`, :82). An example file is `examples/am_equilibrium.pmg`. This is a
model-specification language, not a statement language: it cannot say "Cov[g_o, g_m] equals ...".

### 2.3 Genetics layer constructors (`src/pathmgr/genetics/`)

| Constructor | Where | Produces |
|---|---|---|
| `allele_motif` | alleles.py:154 | per-variant allele nodes, Mendelian transmission edges of 1/2, segregation residuals; one base generation plus one offspring generation |
| `Pedigree`, `am_pedigree` | pedigree.py:120, :372 | scaffolding only: individuals, couples, generations, `relationship`, `mating_distance`, `lineal_distance` (:181, :248, :258), `has_mating_loop` (:275, the negation of No-mating-loops) |
| `g_level_model` | pedigree.py:742 | `y = g + e` on every individual, one co-path per couple declared by `correlation`, finite unroll from a random-mating base; `AMParameters` (:452) with `hold` in `{rho_y, mu}` and optional numeric `values` |
| `equilibrium_g_level_model` | relatives.py:255 | the stationary (equilibrium) counterpart: every founder `Var[g] = V_A`, `V_K = V_A(1-rho_g)/2` |
| `RelativeOracle` | relatives.py:570 | `cov_g`, `cov_y`, `cov_gy`, `decompose`, `at`, `explain`; results in the `(V_A, rho_g, rho_y)` basis |
| `RELATIONSHIP_CLASSES`, `WRITEUP_TABLE_CLASSES`, `SCRIPT_CLASSES` | relatives.py:894, :1117, :1126 | the writeup's table rows as data: pedigree builder, proband pair, `PathProperties` (see 4) |

## 3. What it computes

### 3.1 RAM engine (`core/ram.py`)

`RAMEngine` (:119): `sigma()` (:177, full matrix over all nodes, the primary object), `sigma_observed`
(:199), `inverse_IA` (:206), `cov` (:212), `var` (:236), `corr` (:242), `explain` (:269, returns a
`CovarianceReport`), `check_standardization` (:285). Output is **symbolic** (sympy), exact over
rationals, with `form` in `raw | expanded | simplified | factored`. `corr` divides by the
model-implied standard deviations, never assuming unit variance. Acyclic models use two
topological sweeps and never form `(I-A)^-1` (module docstring, :1-40); cyclic models fall back to
the inverse; singular `(I-A)` raises `SingularModelError` (:82). Co-paths are resolved in
`copath_resolution_order` (model.py:184) so a declared correlation derives its `mu` from the
upstream variances; a cycle raises `CoPathVarianceError` (model.py:134). Side relations apply only
when requested (`apply_assumptions=True` or a list of symbols to eliminate).

Numeric use is by substitution (`expr.subs`, `RelativeOracle.at`, relatives.py:681, which refuses
inconsistent over-determined values within a tolerance) or by `AMParameters(values=...)`, which
resolves the generation recursion to numbers at build time.

### 3.2 Wright tracer (`core/tracing.py`)

`WrightTracer` (:712): `trace(x, y)` returns a `Decomposition` (:510) of `Chain`s (:215) with
`to_latex`, `by_crossings` (:543, grouping by co-path crossing set), `tex_caption`. `cov`/`var`
(:748, :759). Cyclic models raise `UntraceableModelError` (:148); enumeration is capped by
`max_chains` (`ChainLimitError`, :152). Standing property: `tests/test_agreement.py` (RAM engine
equals tracer on the shared battery `tests/battery.py`). The tracer is the specification of
co-path semantics; the RAM engine dominates it in capability, the tracer alone gives the
itemized decomposition.

### 3.3 Genetics results beyond a single query

- `recursion_from_model` (am.py:72) reads `V_A(t+1)` off the engine; `equilibrium` (am.py:227) solves the
  coupled fixed point symbolically and derives, rather than quotes, the quadratic. It is
  **not** the writeup's form unless `V_P(0) = 1` (am.py module docstring); the discrepancy is
  documented and deliberate.
- `AMDynamics` (am.py:295): numeric trajectories of `V_A`, `rho_g`, `h^2` across generations.
- `closed_forms.py`: the writeup's `eq:path-product`, `eq:chain-weight`, proband corrections,
  hand-transcribed and engine-free by design (module docstring); `chain_weight` (:86),
  `cov_genetic` (:262), `cov_phenotypic` (:271).
- Scale limits (docs/): symbolic unrolled pedigrees comfortable to 6 generations, numeric to 12+
  (`docs/scale_pedigree.md`); allele motif comfortable to 12 variants (`docs/scale_alleles.md`);
  RAM timings in `docs/scale_ram.md`.

### 3.4 What kind of quantity it can produce

Only **second moments of linear-Gaussian-equivalent structural models**: covariances and
variances (and ratios of them) as functions of the declared symbols. No expectations of
nonlinear functions, no distributions, no conditional expectations other than those encoded as
extra parameters (for example `pi_ij` as a symbol in `tests/test_validation_models.py:78-128`).

## 4. Rendering (`src/pathmgr/render/`)

`to_tikz` (tikz.py:196: bare `tikzpicture` for `\input`, optional highlighted chain and coefficient
legend), `to_standalone` (:543), `write_pdf` (:594, compiles with pdflatex),
`to_image` (raster.py:395, PNG/SVG/PDF through matplotlib, imported lazily), `draw_on_axes` (:102).
`Layout` (layout.py:20) with `layered_layout` (:113) and `pedigree_layout` (:165); placement and
label collision avoidance in `placement.py`; label-collision measurement in
`diagnostics.py` (`diagnose` :501, `collision_report` :118). `class_figure`, `render_class`,
`render_sibling_ladder` (relatives.py:1218-1273) draw the section 2.3 classes.
Rendering is independent of the engines and does not need to change for the integration.

## 5. How popstatgenwriteups uses pathMgr today (read-only search)

### 5.1 Figures: `psgw:figures/make_figures.py`

- Imports `pathmgr as pm`, `pathmgr.render` (`DiagramStyle`, `Layout`, `to_tikz`) and
  `pathmgr.render.diagnostics.diagnose` (lines 25-27). Header (lines 6-11): each figure is emitted as
  a bare `tikzpicture` for `\input`, and every hand-typed table entry is asserted against what
  the RAM engine returns, so drift fails the script.
- Generates the `.tikz` files in `psgw:figures/v2/`: `am_pair`, `ibd_cousins`,
  `ibd_one_generation`, `path_diagram_example`, `path_example_digraph`, `path_example_pedigree`,
  `step_sib_people`. Some figures are hand-drawn rather than rendered from a model, with the
  reason recorded (lines 2225-2229, 2604: chain nodes are not variables of any path model).
- Usage counts: `pm.RAMEngine` 24, `pm.Model` 16, `pm.from_text` 16, `pm.WrightTracer` 3. It builds
  its models by hand per figure (`mated_pair_2v` :94, `path_diagram_example` :1239,
  `mated_pair_general` :3482, ...) rather than through the genetics layer (the genetics layer is used by the simulation notebooks, 5.2).
- Check groups (main, lines 3914-3946, each printing "N results agree with pathMgr"):
  `check_mated_pair_2v`, `check_allele_level`, `check_segregation_variance`, `check_offspring`,
  `check_relative_table`, `check_dynamics`, `check_as_recursion`, `check_c_recursion`,
  `check_state_readouts`, `check_equilibrium`, `check_g_transmit`, `check_g_only_figure`,
  `check_ibd_one_generation`, `check_ibd_cpaths`, `check_ibd_cousins`, `check_path_diagram_example`,
  `check_am_pair`, `check_chain_formulas`, `check_pedigree_sets`, `check_one_step_rules`,
  `check_step_sib_figure`, `check_path_example`, `check_path_formula`, `check_chain_digraph`,
  `check_reduced_figure`, `check_gen2_alleles`, `check_general_formulas`, `check_genomic_relatedness`.
  Run with `python make_figures.py --check`.
- Checks that are **not** pathMgr (independent legs): expected-IBD enumeration by gene origin
  (lines 1615-1640, 3550-3562), genetic degree (`check_genetic_degree` :1566), chain-digraph and
  pedigree-set combinatorics. `check_ibd_cpaths` is explicitly three-way: exact enumeration,
  the text's coalescence-path sum, and pathMgr (:1616-1623).
- Notes: pathMgr raises `CoPathVarianceError` rather than returning a wrong number on cyclic
  mating structures (:1745). The script patches `to_tikz` output in two places that pathMgr has
  no option for (loop label clearance, :1146-1159); both substitutions are counted so a change in
  pathMgr's output fails there.

### 5.2 Oracle leg for the simulator: `psgw:simulation/`

- `three_way.py:120-150`: `compare_symbolic` loops `pg.WRITEUP_TABLE_CLASSES`, builds
  `rc.oracle()` (a `RelativeOracle`), and asserts the closed form and the oracle are identically
  equal expressions in `(V_A, rho_g, rho_y)` for all eleven table rows at both levels (g and y).
- `check_theory_vs_oracle.py`: 104 numeric comparisons of `theory.py` against the oracle.
- `build_classes_notebook.py:222`: notebook imports `render_class`, `render_sibling_ladder` and
  draws the class figures by calling pathMgr.
- `equilibrium.py:167`, `assumptions.py:7`, `build_notebook.py:393`: comments record which writeup
  statements pathMgr **assumes** rather than derives (`eq:g-seg-var`, `Constant-freq`,
  `No-inbreeding`, the cross-mate disturbance structure) and so cannot test.
- README (`psgw:simulation/README.md:14-56`): the three-way diagnosis table (formula vs oracle =
  algebra error; oracle vs simulation = simulator bug or violated assumption).

### 5.3 Other mentions

`psgw:relative_covariance.tex:1934` introduces pathMgr in the path-analysis appendix (two-engine
agreement as the correctness check, `eq:ram`). `psgw:relative_covariance.tex:91` (the reading
guide) says each `.tikz` in `figures/v2` is generated by `make_figures.py`, which also asserts
hand-typed table entries. `psgw:ESTIMAND_IDEAS.md:9,159` marks ideas as unverified until checked
in pathMgr. `psgw:eftedal/eftedal.tex:20` evaluates a path-coefficient product on a pedigree.
`psgw:CLAUDE.md:18` lists pathMgr among validation tools; `tex/config.sty:19` loads tikz for the
emitted diagrams; the `Makefile:8` notes figures come from pathMgr. There are no `.tikz` files or
notes that pathMgr consumes; the flow is one-way, pathMgr output into the writeup.

## 6. Which writeup statements pathMgr could confirm, and which not

Classification of the authoritative document's assumption boxes (`psgw:relative_covariance.tex`,
labels as listed by `\begin{assumption}`), and of its equation kinds.

### 6.1 Assumptions

| Writeup assumption | pathMgr treatment |
|---|---|
| Additive-phenotype (:214), Additivity (:266), Linearity (:280) | **Encoded**: `y = g + e` and `g = sum beta_k x_k` as directed edges of coefficient 1 / beta |
| GE-indep-within (:232), GE-indep-across (:238), Env-indep (:244), GE-joint-indep-* (:1231, :1237) | **Encoded by absent edges and covariances**; the engine derives the consequences (`tests/test_relative_covariance_section1.py:23-35`) |
| Segregation (:557), Independent-assortment (:568) | **Encoded**: transmission edges 1/2 plus segregation residual variance (`alleles.py`, `eq:g-seg-var` in `equilibrium_g_level_model`); the residual value is *assumed*, not derived, at the g level (`psgw:simulation/equilibrium.py:167`); derivable only at the allele level, and only exact while the transmitting parent's alleles are uncorrelated (alleles.py module docstring) |
| Discrete-generations (:431) | **Encoded** by pedigree generation structure (`Pedigree`) |
| No-mating-loops (:441) | **Checkable structurally**: `Pedigree.has_mating_loop` (pedigree.py:275); also needed for engine co-path handling |
| Primary-AM (:1473), No-convergence (:1489) | **Encoded**: one co-path per couple between phenotypes, no edges after mating |
| Random-mating (:1159), Unrelated-mates (:956), Outbred-founders (:709) | **Encoded** as absence of co-path / founder covariance structure; Outbred-founders only at the allele level |
| Constant-freq (:540), No-mutation (:549), No-recent-mutation (:698), Large-Ne (:1185), Random-mates-unrelated (:1192), Many-variants (:1343), Biallelic (:255), Constant-fitness (:1149), Max-MRCAs (:963) | **Cannot confirm**: statements about finite populations, frequency dynamics, drift, mutation or counting of ancestors. pathMgr's model simply takes them as given (`psgw:simulation/assumptions.py:7`) |
| Effects-first-moment-zero (:361), Effects-second-moment-* (:1265, :1275), Effects-genotype-independence (:1285), Effects-alpha-minus-one (:1310), Effects-env-constant (:342) | **Not applicable as stated**: distributional statements about random effects. Their *consequences* for second moments can be encoded by choosing coefficient values, not tested |
| Kinship-screened (:1411), Degree-screened (:1439) | **Cannot confirm**: conditional-independence statements over genotypic and pedigree information |

### 6.2 Equation and statement kinds

Can confirm (symbolically, exact), under the assumptions encoded above:

- Variances and covariances among `g`, `y`, `e` of individuals and relatives as functions of
  `(V_A, V_E, rho_y)`, including each row of `tab:relationship-classes` (all 11, plus the
  script-only extras), both `g`-level and `y`-level; `eq:path-product` and the proband
  corrections by identity of expressions (`three_way.py`).
- Single-generation and multi-generation recursions (`V_A(t)`, `rho_g(t)`, `eq:VA-eq`,
  the fixed-point quadratic) read off the engine.
- `eq:ram`, co-path rule `Cov[a,b] = mu Var[a] Var[b]`, the `rho`-to-`mu` conversion, chain
  decompositions (which chains contribute).
- Allele-level covariances produced "without being specified" by co-paths back-propagating to
  alleles (`tests/test_copath.py`, `tests/test_alleles.py`), for small `M` (to about 12).
- Statements conditioned on information only when that conditioning can be expressed as extra
  parameters or fixed values of the structure (for example Level 2 with `pi_ij` symbol).

Cannot confirm:

- Anything needing **finite loci and sampling**: variance of a sample estimator, finite-`M` or
  finite-`N` corrections, drift, frequency change. No data input exists and none may be added
  (scope boundary, CLAUDE.md).
- **IBD and coalescence probabilities**, expectations of nonlinear functions of transmission, and
  expected IBD given a pedigree. These are checked in `make_figures.py` by gene-origin
  enumeration, not by pathMgr. pathMgr only sees the second-moment consequences once IBD is a
  symbol.
- **Pedigree enumeration**: pathMgr takes one concrete pedigree and returns its covariances. It
  has no notion of a distribution over pedigrees, of "all relationship classes of degree k", or of
  graph counts such as the chain digraph and `|C(i,j)|`; it only supplies graph distances (`N_mu`,
  `N_lin`) for a given pedigree, and `RELATIONSHIP_CLASSES` is a hand-curated list.
- **Phenotypic self-covariance as a path product**: the oracle deliberately refuses `Var[y]` read
  through `eq:path-product-pheno` (`closed_forms.py`, relatives.py:887).
- **Infinite or equilibrium structure by unrolling**: equilibrium is only available through the
  stationary model builder or the explicit fixed-point solve, never as a limit.
- **Depth beyond the scale limits** symbolically (about 6 generations), and anything not linear in
  the structural coefficients (inequalities, asymptotics, bounds).
- **Measurement and estimation statements**: estimators, their bias, GWAS-type quantities. Out of
  scope by design.
- Standardization claims are checkable only against a named reference population
  (`check_standardization`, ram.py:285); "standardized" without a reference is rejected by design.

## 7. What an adapter from a shared quantity and assumption vocabulary would need

Assuming the shared translation lists, in document order: quantities (symbol, meaning, level
such as `g`, `y`, allele; individual or relation set), assumptions (id, scope start, scope end by
revocation), and checks (equation id, left side, right side, tolerance, which assumptions it
needs). The adapter should be a new module on the genetics side of the core/genetics boundary
(`genetics` may import `core`, never the reverse; CLAUDE.md "Scope boundary"), reading JSON or
YAML, with no writeup-specific names baked into `core`.

1. **A declarative statement object and a verdict type.** Today a check is Python asserts inside a
   figure script. The adapter needs `Statement` (lhs, rhs, relation set, assumption set) in and
   `Verdict` out, with an explicit `not applicable` and a reason (for example "requires finite-M
   sampling", "nonlinear in transmission", "no model encodes assumption X"). The "confirmed",
   "refuted (expressions differ by ...)", and "not applicable" outcomes must be distinct; `assert`
   cannot express the third, and the oracle's current refusal (`self` at the `y` level) is a
   one-off.
2. **A quantity-to-query mapping.** Map vocabulary symbols to engine calls and node names:
   `Cov[g_i, g_j]` to `engine.cov("g_<i>", "g_<j>")`, `V_A`, `V_E`, `rho_y` to declared symbols,
   `rho_g`, `V_Y`, `h^2` to derived expressions in the compact basis (`EquilibriumModel.compact`,
   relatives.py:215, and `UnrolledModel.compact`, pedigree.py:566). Node naming (`g_`, `e_`, `y_`,
   `s_`, `z_mat`/`z_pat`) is a pathMgr convention and the adapter must own the mapping both ways.
   Vocabulary differences to resolve: pathMgr's RAM `A` is the writeup's `\B{B}`; the writeup uses
   standardized `z` and centered `x^{(u)}` at alleles where `alleles.py` uses its own conventions.
3. **An assumption-to-structure registry, with scope.** For each assumption id, say how the model
   is built or checked: absent edge families, co-path presence, `assume()` side relations,
   structural validators (`Pedigree.has_mating_loop`, `Model.validate`). Scope (introduced when
   needed, in force until revoked) is not modeled anywhere: a model is built once. The adapter
   must **rebuild or branch** a model per scope interval (a revoked assumption means adding the
   missing edge families, for example Random-mating to Primary-AM adds co-paths) and must report
   when a statement's required assumptions have no encoding, which maps to "not applicable".
   The `assume()` mechanism can carry side relations but not structural claims; either extend it
   with a tagged structural-assumption record or keep the registry in the adapter.
4. **A model-family builder driven by the assumption set.** The genetics constructors are fixed to
   one family (`y = g + e`, variance components `V_A`, `V_E`, one phenotypic correlation `rho_y`,
   additive transmission). `make_figures.py` builds about 16 further models by hand (two-variant
   mates, allele level, c/a/s recursions). For a different quantity or assumption set (for
   example indirect effects, or a second trait, as in Sunde's cross-trait four-co-path scheme) the
   adapter would need a generic builder from a model specification in the shared format down to
   `Model`, or the text format (`.pmg`) as the target. The text front end is the natural
   serialization target: it is human-readable and round-trips.
5. **Relation-set resolution.** Statements about "full sibs", "nuclear family", "first cousins"
   must resolve to a pedigree plus proband pair. `RELATIONSHIP_CLASSES` covers the writeup's table
   and the script's extras only. A shared vocabulary of relation sets (and whatever the simulator
   defines) needs a canonical-pedigree table, or a generic builder from a relation name to the
   smallest pedigree containing it; the existing `RelationshipClass.build_drawable` shows the pattern
   of keeping a small drawable pedigree beside the computed one.
6. **Expression comparison with a stated basis.** The oracle works in the `(V_A, rho_g, rho_y)`
   basis and the engine in `(V_A, V_E, rho_y)`. The adapter needs a canonical way to parse a
   right-hand side from the translation (use `Model.expr`, model.py:294, to avoid the sympy
   name-collision and symbol-identity traps), substitute the model's own symbol objects, and
   decide equality by `sp.simplify(lhs - rhs) == 0` in a declared basis. It also needs a numeric
   path (`RelativeOracle.at` with tolerance, relatives.py:681) for statements stated as
   approximations, and a policy for the symbolic depth limit (fall back to numeric
   `AMParameters(values=...)`).
7. **Equilibrium versus unrolled.** A statement must say which model it lives in. The two
   builders disagree by design on `V_K` and on whether `((1+rho_g)/2)^d` holds. The translation
   needs an explicit "stationary" versus "finite unroll from random-mating base" tag, or the
   adapter must infer it from whether the statement mentions the `(eq)` superscript or `t`.
8. **Result reporting for the verification report.** `CovarianceReport` (ram.py:95) and
   `Decomposition.to_latex` (tracing.py:640) already give explanatory output; the adapter should
   attach them to a verdict, so a report can show *which chains* produce a mismatch. Also the
   translation's document-order requirement means the adapter evaluates statements sequentially
   under the evolving assumption scope; model caching keys on `model.revision` (model.py:593) and
   will be rebuilt at each scope change, which is acceptable at the scales measured but should be
   cached per assumption-set.
9. **Shared quantity identity across tools.** The simulator's derived-quantity API and pathMgr
   must agree on what a vocabulary symbol means, notably on scale (unstandardized `V_A` vs
   standardized to a reference generation; pathMgr insists the reference be named), on whether
   `rho_g` is realized or model-derived (the oracle's `at` accepts measured values and warns when
   `V_Y != V_A + V_E`), and on the `rho_y`-held versus `mu`-held convention (`AMParameters.hold`).
   These belong in the shared vocabulary rather than in either tool.
10. **Packaging.** The adapter must not add a data-input path (scope boundary) or import
    genetics concepts into `core`. Fixing the existing wart that the writeup's figure script
    imports internals and patches TikZ output is separate from the adapter; the simulation README
    already notes the importable oracle is being packaged in pathMgr.

### 7.1 Suggested order of work (for the design to adopt or reject)

1. Define the verdict type and a `Statement` record; wrap `RelativeOracle` and `RAMEngine.cov`
   as the first two statement evaluators (covers `tab:relationship-classes`, `eq:path-product`,
   recursions, fixed point).
2. Add the assumption registry with tagged structural claims, starting with the ones already
   encoded (section 6.1, "Encoded").
3. Add the text-format or builder bridge for model families beyond `y = g + e`.
4. Explicitly list statements marked `not applicable` and why, so the verification report is
   complete rather than silently partial.

## 8. Test and repository state

`pytest` from the repo root runs 18 test modules (see CLAUDE.md for the map); the standing
properties are RAM-versus-tracer agreement and the decisive allele-level co-path test. The
documentation is the executed notebook `examples/pathmgr_tour.ipynb`. A quick check on this
branch confirmed the package imports and the text front end reproduces `Cov[g_o, g_m] = V_A/2` for a
one-child, no-assortment motif. The test suite was not re-run for this inventory.
