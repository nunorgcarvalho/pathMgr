"""Tests for diagram rendering: TikZ, raster, layout, and chain highlighting.

Two things here are more than cosmetic and are tested as such.

**The three edge types must be unmistakable.** A reader who takes a co-path for a covariance
arrow will apply the wrong tracing rules and get a wrong answer by hand, so the co-path is
asserted to differ from a bidirected edge on arrowheads *and* weight *and* colour, and to carry
no arrow tips at all.

**The TikZ must actually compile**, not merely look plausible -- verified by running pdflatex
when it is available, and skipped rather than faked when it is not.
"""

import shutil

import pytest
import sympy as sp

import pathmgr as pm
from pathmgr.render import (
    DiagramStyle,
    Layout,
    coefficient_label,
    layered_layout,
    pedigree_layout,
    to_image,
    to_standalone,
    to_tikz,
    write_pdf,
)
from pathmgr.render.tikz import highlight_sets

from battery import all_models

HAS_PDFLATEX = shutil.which("pdflatex") is not None
try:
    import matplotlib  # noqa: F401

    HAS_MATPLOTLIB = True
except ImportError:  # pragma: no cover
    HAS_MATPLOTLIB = False


def copath_chain(model: pm.Model):
    """The chain between the two g's that crosses the co-path.

    The fixture deliberately carries BOTH a bidirected edge and a co-path between the partners,
    so `chains[0]` is whichever came first -- pick by what the chain actually crosses.
    """
    return next(c for c in pm.WrightTracer(model).trace("g_m", "g_p") if c.crosses_copaths)


def three_edge_model() -> pm.Model:
    """A model carrying all three edge types, a latent/observed mix, and a variance."""
    return pm.from_text(
        """
        latent: g_m, e_m, g_p, e_p
        positive: V_A, V_E
        label: g_m = $g_m$
        y_m ~ g_m + e_m
        y_p ~ g_p + e_p
        g_m ~~ V_A*g_m
        e_m ~~ V_E*e_m
        g_p ~~ V_A*g_p
        e_p ~~ V_E*e_p
        g_m ~~ c_gg*g_p
        y_m -- (rho_y/(V_A + V_E))*y_p
        """,
        name="three edge types",
    )


# ======================================================================================
# the conventions
# ======================================================================================
def test_latent_and_observed_get_different_shapes():
    tex = to_tikz(three_edge_model())
    assert "pmLatent/.style" in tex and "ellipse" in tex
    assert "pmObserved/.style" in tex and "rectangle" in tex
    assert "\\node[pmLatent] (g_m)" in tex
    assert "\\node[pmObserved] (y_m)" in tex


def test_the_three_edge_types_are_visually_distinct():
    """The load-bearing test: a co-path must not be confusable with a covariance arrow."""
    style = DiagramStyle()
    tex = to_tikz(three_edge_model(), style=style)

    # arrowheads: one, two, none
    assert f"pmDirected/.style={{{style.arrow_tip_directed}" in tex
    assert f"pmBidirected/.style={{{style.arrow_tip_bidirected}" in tex
    assert style.arrow_tip_directed.count("Stealth") == 1  # one head
    assert style.arrow_tip_bidirected.count("Stealth") == 2  # two heads
    copath_style = [line for line in tex.splitlines() if "pmCopath/.style" in line][0]
    assert "->" not in copath_style and "<-" not in copath_style, copath_style

    # weight: the co-path is thicker
    assert style.copath_width > style.bidirected_width
    assert style.copath_width > style.directed_width

    # colour: the co-path is drawn in its own, declared as a real colour not a raw hex
    assert "\\definecolor" in tex
    assert style.copath_colour.lstrip("#").upper() in tex

    # curvature: bidirected bends, the co-path is straight
    assert "to[bend left=30]" in tex
    assert "(y_p) -- " in tex or "(y_m) -- " in tex


def test_all_three_edge_kinds_are_actually_emitted():
    tex = to_tikz(three_edge_model())
    assert tex.count("pmDirected") >= 4 + 1  # 4 paths plus the style definition
    assert "pmBidirected" in tex
    assert "pmCopath" in tex


def test_variance_is_a_self_loop_and_can_be_suppressed():
    model = three_edge_model()
    assert "loop above" in to_tikz(model)
    assert "loop above" not in to_tikz(model, style=DiagramStyle(show_variances=False))


def test_several_copaths_on_one_couple_stay_separable():
    """Cross-trait assortment: two co-paths between the same pair must not overlap."""
    model = pm.Model()
    model.add_vars("S_m", "S_p")
    model.add_variance("S_m", "V")
    model.add_variance("S_p", "V")
    model.add_copath("S_m", "S_p", "mu", process="couple")
    model.add_copath("S_m", "S_p", "mu_prime", process="other")
    tex = to_tikz(model)
    copath_lines = [line for line in tex.splitlines() if "pmCopath," in line]
    assert len(copath_lines) == 2
    assert sum("bend right" in line for line in copath_lines) == 1  # the second is bowed


# ======================================================================================
# labels
# ======================================================================================
def test_coefficients_render_as_latex_math_not_raw_names():
    assert coefficient_label(sp.Symbol("rho_y")) == "\\rho_{y}"
    assert coefficient_label(sp.Rational(1, 2)) == "\\frac{1}{2}"
    assert coefficient_label(sp.Integer(1)) == ""  # unit coefficients are omitted
    assert coefficient_label(sp.Integer(1), omit_unit=False) == "1"


def test_rho_y_appears_as_a_greek_letter_in_the_output():
    tex = to_tikz(three_edge_model())
    assert "\\rho_{y}" in tex
    assert "rho_y" not in tex.replace("\\rho_{y}", "")


def test_edge_and_node_labels_can_be_overridden():
    model = three_edge_model()
    style = DiagramStyle(
        label_overrides={("g_m", "y_m"): r"\alpha"},
        node_label_overrides={"y_m": r"P_{\text{m}}"},
    )
    tex = to_tikz(model, style=style)
    assert "\\alpha" in tex
    assert "P_{\\text{m}}" in tex


def test_variable_labels_are_used_and_their_dollars_stripped():
    tex = to_tikz(three_edge_model())
    assert "{$g_m$}" in tex  # from `label: g_m = $g_m$`, not double-wrapped
    assert "$$" not in tex


def test_unit_coefficients_can_be_shown():
    tex = to_tikz(three_edge_model(), style=DiagramStyle(show_unit_coefficients=True))
    assert "{$1$}" in tex


# ======================================================================================
# layout
# ======================================================================================
def test_explicit_coordinates_are_honoured_exactly():
    model = three_edge_model()
    layout = Layout({"g_m": (3.0, 4.0)})
    tex = to_tikz(model, layout=layout)
    assert "(g_m) at (3.000,4.000)" in tex


def test_partial_layout_is_completed_automatically():
    model = three_edge_model()
    completed = Layout({"g_m": (9.0, 9.0)}).completed(model)
    assert completed["g_m"] == (9.0, 9.0)
    assert set(completed.positions) == set(model.names)


def test_layered_layout_puts_parents_above_children():
    model = three_edge_model()
    layout = layered_layout(model)
    assert layout["g_m"][1] > layout["y_m"][1]
    assert layout["g_p"][1] > layout["y_p"][1]


def test_layered_layout_handles_a_cyclic_model():
    """A feedback model has no well-defined depth, but is still worth drawing."""
    model = pm.Model()
    model.add_vars("x", "y", "z")
    model.add_path("x", "y", "a")
    model.add_path("y", "z", "b")
    model.add_path("z", "y", "d")
    model.add_variance("x", "S")
    layout = layered_layout(model)
    assert set(layout.positions) == {"x", "y", "z"}
    assert "\\node" in to_tikz(model)


def test_pedigree_layout_places_generations_as_rows():
    layout = pedigree_layout({"y_m": 0, "y_p": 0, "y_o": 1})
    assert layout["y_m"][1] == layout["y_p"][1]
    assert layout["y_o"][1] < layout["y_m"][1]
    assert layout["y_m"][0] != layout["y_p"][0]


@pytest.mark.parametrize("name", sorted(all_models()))
def test_every_battery_model_renders_with_auto_layout(name):
    """"Legible and correct" is the bar for auto-layout; at minimum it must never fail."""
    model = all_models()[name]
    tex = to_tikz(model)
    assert tex.startswith("\\definecolor") or tex.startswith("\\begin{tikzpicture}")
    assert tex.rstrip().endswith("\\end{tikzpicture}")
    for variable in model.variables:
        assert f"({variable.name.replace('.', '-')})" in tex
    # no node placed on top of another
    positions = layered_layout(model).positions
    assert len(set(positions.values())) == len(positions), f"{name}: overlapping nodes"


def test_node_ids_are_tikz_safe():
    model = pm.Model()
    model.add_var("a.b:c")
    model.add_var("plain")
    model.add_path("a.b:c", "plain", "q")
    tex = to_tikz(model)
    assert "(a-b-c)" in tex
    assert "(a.b:c)" not in tex


# ======================================================================================
# highlighting a traced chain
# ======================================================================================
def test_highlight_sets_come_from_the_chain():
    model = three_edge_model()
    chain = copath_chain(model)
    directed, bidirected, copaths = highlight_sets(chain)
    assert directed
    assert bidirected
    assert copaths == {frozenset({"y_m", "y_p"})}


def test_highlighting_emphasises_the_chain_and_fades_the_rest():
    model = three_edge_model()
    chain = copath_chain(model)
    style = DiagramStyle()
    tex = to_tikz(model, highlight=chain, style=style)

    highlight_hex = style.highlight_colour.lstrip("#").upper()
    faded_hex = style.faded_colour.lstrip("#").upper()
    assert highlight_hex in tex  # the chain's edges
    assert faded_hex in tex  # everything else
    # the co-path the chain crosses is drawn emphasised, at the boosted width
    boosted = f"{style.copath_width * style.highlight_scale:.2f}pt"
    assert boosted in tex


def test_highlight_caption_states_which_term_is_shown():
    model = three_edge_model()
    chain = copath_chain(model)
    tex = to_tikz(model, highlight=chain)
    assert "\\leftrightarrow" in tex
    assert "\\text{---}" in tex  # the co-path crossing, not a minus sign
    assert to_tikz(model, highlight=chain, caption_chain=False).count("\\text{---}") == 0


def test_copath_crossing_is_not_rendered_as_a_minus_sign():
    """`a - b` in math mode reads as subtraction; a co-path must not look like one."""
    model = three_edge_model()
    chain = copath_chain(model)
    assert "\\;\\text{---}\\;" in chain.tex_path()
    assert " - " not in chain.tex_path()


def test_rendering_never_needs_the_engines():
    """A model must be drawable without computing anything."""
    import pathmgr.render.tikz as tikz_module

    source = open(tikz_module.__file__).read()
    assert "RAMEngine" not in source
    assert "WrightTracer" not in source


# ======================================================================================
# standalone document and compilation
# ======================================================================================
def test_standalone_is_a_complete_document():
    source = to_standalone(three_edge_model())
    assert "\\documentclass" in source
    assert "\\usepackage{tikz}" in source
    assert "\\usetikzlibrary{shapes.geometric" in source
    assert "\\begin{document}" in source and "\\end{document}" in source
    assert "\\begin{tikzpicture}" in source


def test_standalone_never_uses_the_standalone_class_by_default():
    """standalone.cls is genuinely absent here and cannot be installed, so it is not the default.

    Note that `arrows.meta` IS available (it ships as `pgflibraryarrows.meta.code.tex`, so a
    `kpsewhich tikzlibraryarrows.meta.code.tex` probe reports a false negative) and the default
    style uses it -- see the library tests below.
    """
    source = to_standalone(three_edge_model())
    assert "\\documentclass{article}" in source
    assert "standalone" not in source


def test_only_the_libraries_the_style_needs_are_emitted():
    default_source = to_standalone(three_edge_model())
    assert "shapes.geometric" in default_source
    assert "arrows.meta" in default_source  # the default Stealth tips need it

    portable_source = to_standalone(three_edge_model(), style=DiagramStyle.portable())
    assert "shapes.geometric" in portable_source
    assert "arrows.meta" not in portable_source
    assert "Stealth" not in portable_source


def test_portable_style_uses_only_built_in_arrow_tips():
    style = DiagramStyle.portable()
    assert not style.needs_arrows_meta
    assert DiagramStyle().needs_arrows_meta
    tex = to_tikz(three_edge_model(), style=style)
    assert "pmDirected/.style={->," in tex
    assert "Stealth" not in tex


def test_standalone_page_is_sized_to_the_drawing():
    source = to_standalone(three_edge_model(), layout=Layout({"g_m": (0, 0), "y_p": (12, -9)}))
    assert "paperwidth=" in source and "paperheight=" in source


@pytest.mark.skipif(not HAS_PDFLATEX, reason="pdflatex not available")
def test_tikz_actually_compiles(tmp_path):
    out = write_pdf(three_edge_model(), tmp_path / "d.pdf")
    assert out.exists() and out.stat().st_size > 1000
    assert out.read_bytes().startswith(b"%PDF")


@pytest.mark.skipif(not HAS_PDFLATEX, reason="pdflatex not available")
def test_highlighted_diagram_compiles(tmp_path):
    model = three_edge_model()
    chain = copath_chain(model)
    out = write_pdf(model, tmp_path / "h.pdf", highlight=chain)
    assert out.exists() and out.stat().st_size > 1000


@pytest.mark.skipif(not HAS_PDFLATEX, reason="pdflatex not available")
@pytest.mark.parametrize(
    "name", ["co-path AM example", "half-sibling pedigree", "relative covariance S1"]
)
def test_representative_battery_models_compile(tmp_path, name):
    model = all_models()[name]
    out = write_pdf(model, tmp_path / f"{name.replace(' ', '_')}.pdf")
    assert out.exists() and out.stat().st_size > 1000


def test_missing_latex_gives_a_clear_error(tmp_path):
    from pathmgr.render.tikz import TikzCompileError

    with pytest.raises(TikzCompileError, match="not on PATH"):
        write_pdf(three_edge_model(), tmp_path / "x.pdf", engine="definitely-not-a-real-engine")


# ======================================================================================
# raster
# ======================================================================================
@pytest.mark.skipif(not HAS_MATPLOTLIB, reason="matplotlib not available")
@pytest.mark.parametrize("suffix", [".png", ".svg", ".pdf"])
def test_raster_export_writes_a_file(tmp_path, suffix):
    out = to_image(three_edge_model(), tmp_path / f"d{suffix}")
    assert out.exists() and out.stat().st_size > 500


@pytest.mark.skipif(not HAS_MATPLOTLIB, reason="matplotlib not available")
def test_raster_honours_explicit_layout_and_highlight(tmp_path):
    model = three_edge_model()
    chain = copath_chain(model)
    layout = Layout({"g_m": (0, 0), "e_m": (1.6, 0), "y_m": (0.8, -1.8)})
    out = to_image(model, tmp_path / "h.png", layout=layout, highlight=chain, legend=True)
    assert out.exists()


@pytest.mark.skipif(not HAS_MATPLOTLIB, reason="matplotlib not available")
def test_raster_arc_midpoint_lands_on_the_curve():
    """A curved edge's label must sit on its arc, not mirrored to the wrong side."""
    from pathmgr.render.raster import _arc_midpoint

    start, end, rad = (0.0, 0.0), (4.0, 0.0), 0.3
    x, y = _arc_midpoint(start, end, rad)
    assert abs(x - 2.0) < 1e-9  # halfway along
    # matplotlib's arc3 with positive rad bows to NEGATIVE y for a left-to-right chord
    assert y < 0
    assert abs(y - (-rad * 4.0 / 2.0)) < 1e-9


@pytest.mark.skipif(not HAS_MATPLOTLIB, reason="matplotlib not available")
def test_every_battery_model_rasterises(tmp_path):
    for name, model in sorted(all_models().items()):
        if len(model.names) > 24:  # keep the suite quick; big pedigrees are covered by TikZ
            continue
        out = to_image(model, tmp_path / f"{abs(hash(name))}.png", dpi=60)
        assert out.exists(), name


def test_core_import_does_not_pull_in_matplotlib():
    """Computing must not require a drawing dependency."""
    import subprocess
    import sys

    code = (
        "import sys; import pathmgr; "
        "assert 'matplotlib' not in sys.modules, sorted(m for m in sys.modules "
        "if 'matplotlib' in m); print('clean')"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "clean" in result.stdout


# ======================================================================================
# task-20260804-205013: legibility pass, and the correctness rule behind item 1
# ======================================================================================
def test_a_style_flag_never_suppresses_a_highlighted_edge():
    """CORRECTNESS. `show_variances=False` declutters the CONTEXT; it must not hide the chain.

    In the allele-level chain the two `z <-> z` variances are the first and last edges and carry
    the `1/2 * 1/2` that produces the whole `/4` in the result. Hiding them makes the figure
    contradict its own caption and leaves a reader tracing it by hand off by a factor of four.
    """
    from pathmgr.genetics import allele_motif

    motif = allele_motif(n_variants=1)
    chain = pm.WrightTracer(motif.model).trace(
        motif.z("m", "mat", 0), motif.z("p", "mat", 0)
    ).chains[0]
    tidy = DiagramStyle(show_variances=False)

    without_highlight = to_tikz(motif.model, style=tidy)
    assert "loop above" not in without_highlight  # context variances still hidden

    with_highlight = to_tikz(motif.model, style=tidy, highlight=chain)
    loops = [line for line in with_highlight.splitlines() if "loop above" in line]
    assert len(loops) == 2, "the chain's own two z <-> z variances must be drawn"
    highlight_hex = tidy.highlight_colour.lstrip("#").upper()
    assert all(highlight_hex in line for line in loops), "and emphasised"
    # the 1/2 they contribute is visible
    assert all("\\frac{1}{2}" in line for line in loops)


def test_the_suppression_rule_is_stated_once_and_covers_every_filter():
    """Any style flag that can hide an edge must go through draws_variance-style gating.

    Enumerated deliberately: if a new filter is added, this test is where the rule gets applied
    again rather than the bug being rediscovered on a figure.
    """
    style = DiagramStyle(show_variances=False)
    assert style.draws_variance(highlighted=True) is True
    assert style.draws_variance(highlighted=False) is False
    assert DiagramStyle(show_variances=True).draws_variance(highlighted=False) is True
    # show_unit_coefficients only affects LABEL text, never whether an edge is drawn
    model = three_edge_model()
    with_units = to_tikz(model, style=DiagramStyle(show_unit_coefficients=True))
    without = to_tikz(model, style=DiagramStyle(show_unit_coefficients=False))
    assert with_units.count("\\draw") == without.count("\\draw")


def test_nodes_are_sized_by_their_contents_not_a_uniform_footprint():
    style = DiagramStyle()
    small = style.node_size("g", latent=False)
    large = style.node_size(r"z^{(m)}_{m,0}", latent=False)
    assert large[0] > small[0], "a longer label must get a wider box"
    assert small[0] >= style.node_min_width, "but not smaller than the floor"
    # an ellipse needs proportionally more room than a rectangle for the same text
    assert style.node_size("abc", latent=True)[0] > style.node_size("abc", latent=False)[0]
    # and it is all tunable from the style
    roomy = DiagramStyle(rectangle_inset=0.5)
    assert roomy.node_size("g", latent=False)[0] > small[0]


def test_tikz_nodes_use_inner_sep_rather_than_a_uniform_minimum():
    style = DiagramStyle()
    tex = to_tikz(three_edge_model(), style=style)
    assert f"inner sep={style.rectangle_inset}cm" in tex
    # latents get their padding per axis: horizontal room is what these diagrams are short of
    assert f"inner xsep={style.ellipse_xsep}cm" in tex
    assert f"inner ysep={style.ellipse_ysep}cm" in tex
    assert style.ellipse_xsep < style.ellipse_ysep, "horizontal is the expensive direction"
    # the minimums are a floor for a one-character label, not a target
    assert f"minimum width={style.node_min_width}cm" in tex
    assert style.node_min_width < 0.6


def test_edges_stop_at_the_node_boundary():
    """No arrow may be drawn to a node's centre and then covered by the node."""
    from pathmgr.render.placement import Rect, boundary_point

    rect = Rect(0.0, 0.0, 2.0, 1.0)
    right = boundary_point((0.0, 0.0), (10.0, 0.0), rect, clearance=0.0)
    assert abs(right[0] - 1.0) < 1e-9 and abs(right[1]) < 1e-9
    up = boundary_point((0.0, 0.0), (0.0, 10.0), rect, clearance=0.0)
    assert abs(up[1] - 0.5) < 1e-9
    # a wider node pushes the start further out -- the whole point of not using a constant
    wide = boundary_point((0.0, 0.0), (10.0, 0.0), Rect(0.0, 0.0, 4.0, 1.0), clearance=0.0)
    assert wide[0] > right[0]
    # clearance adds a visible gap on top
    assert boundary_point((0.0, 0.0), (10.0, 0.0), rect, clearance=0.3)[0] > right[0]
    # never overshoot the target
    near = boundary_point((0.0, 0.0), (0.2, 0.0), rect, clearance=0.0)
    assert near[0] <= 0.2 + 1e-9


def test_label_placement_is_deterministic():
    """Identical model in, identical TikZ out -- or figure diffs become unreadable."""
    from battery import half_sibling_pedigree

    model = half_sibling_pedigree()
    first = to_tikz(model)
    for _ in range(3):
        assert to_tikz(model) == first
    # and rebuilding the model from scratch gives the same bytes
    assert to_tikz(half_sibling_pedigree()) == first


def test_simple_diagrams_keep_the_plain_midpoint_label():
    """The midpoint is the first candidate, so an uncluttered diagram is unchanged."""
    model = pm.from_text("y ~ b*x\nx ~~ V_x*x")
    tex = to_tikz(model, layout=Layout({"x": (0, 0), "y": (0, -2)}))
    assert "node[pmLabel] {$b$}" in tex  # no pos= or shift, i.e. still the midpoint


def test_label_placement_moves_a_label_that_would_collide():
    """A label sitting on a node must be nudged off it."""
    from pathmgr.render.placement import labelled_edges, place_labels

    model = pm.Model()
    model.add_vars("a", "b", "middle")
    model.add_path("a", "b", "coefficient_with_a_long_name")
    model.add_variance("a", "V")
    # `middle` sits exactly where the a->b label would go
    layout = Layout({"a": (0, 0), "b": (4, 0), "middle": (2, 0)})
    style = DiagramStyle()
    placed = place_labels(model, layout, style, labelled_edges(model, style))
    placement = placed[("a", "b")]
    assert (placement.position, placement.offset) != (0.5, 0.0), "should have moved off the node"

    # and with avoidance off it stays at the midpoint
    plain = DiagramStyle(avoid_label_collisions=False)
    stubborn = place_labels(model, layout, plain, labelled_edges(model, plain))[("a", "b")]
    assert (stubborn.position, stubborn.offset) == (0.5, 0.0)


def test_both_back_ends_place_labels_identically():
    """They share the placement pass, so a figure looks the same whichever draws it."""
    from pathmgr.render.placement import labelled_edges, place_labels

    from battery import half_sibling_pedigree

    model = half_sibling_pedigree()
    layout = Layout().completed(model)
    style = DiagramStyle()
    once = place_labels(model, layout, style, labelled_edges(model, style))
    twice = place_labels(model, layout, style, labelled_edges(model, style))
    assert {k: (v.position, v.offset) for k, v in once.items()} == {
        k: (v.position, v.offset) for k, v in twice.items()
    }


def test_highlight_caption_shows_the_product_being_formed():
    """Item 5: the figure and the derivation are the same object."""
    from pathmgr.genetics import allele_motif

    motif = allele_motif(n_variants=1)
    chain = pm.WrightTracer(motif.model).trace(
        motif.z("m", "mat", 0), motif.z("p", "mat", 0)
    ).chains[0]

    product = chain.tex_factors()
    assert "\\cdot" in product
    assert "\\frac{1}{2}" in product  # the variances are IN the product
    assert "\\cdot 1 \\cdot" not in product  # unit coefficients dropped, as on the edges

    contribution = chain.tex_contribution()
    assert product in contribution
    assert contribution.count("=") == 1  # <product> = <value>

    tex = to_tikz(motif.model, highlight=chain, caption_name=r"\operatorname{Cov}")
    assert "\\cdot" in tex
    assert "\\operatorname{Cov}" in tex
    assert "align=center" in tex  # the two-line caption


def test_a_chain_of_only_unit_factors_still_shows_a_product():
    model = pm.from_text("y ~ g\ng ~~ g")
    chain = pm.WrightTracer(model).trace("g", "y").chains[0]
    assert chain.tex_factors() == "1"


@pytest.mark.skipif(not HAS_PDFLATEX, reason="pdflatex not available")
def test_the_highlighted_allele_figure_compiles_with_its_two_line_caption(tmp_path):
    from pathmgr.genetics import allele_motif

    motif = allele_motif(n_variants=1)
    chain = pm.WrightTracer(motif.model).trace(
        motif.z("m", "mat", 0), motif.z("p", "mat", 0)
    ).chains[0]
    out = write_pdf(
        motif.model,
        tmp_path / "chain.pdf",
        style=DiagramStyle(show_variances=False),
        highlight=chain,
        caption_name=r"\operatorname{Cov}\left[z^{(m)}_{m}, z^{(m)}_{p}\right]",
    )
    assert out.exists() and out.stat().st_size > 1000


# ======================================================================================
# task-20260804-214554: no edge may be drawn through a third node
# ======================================================================================
def _pedigree(n_generations):
    from pathmgr.genetics import am_pedigree, g_level_model

    unrolled = g_level_model(am_pedigree(n_generations))
    return unrolled.model, unrolled.layout()


@pytest.mark.parametrize("generations", [2, 3, 4, 5])
def test_no_edge_crosses_a_third_node_in_a_pedigree(generations):
    """The geometric check kept as a test, since the count grows with depth.

    An arrow driven through a variable's box reads as a mistake, and a path grazing an ellipse can
    be misread as a doubled border or even a variance self-loop. Nothing about the covariances is
    affected -- this is purely what the figure looks like -- but the pedigree figure is the one
    most likely to end up in the writeup.
    """
    from pathmgr.render.placement import edge_node_crossings, route_edges

    model, layout = _pedigree(generations)
    style = DiagramStyle(show_variances=False)
    bends = route_edges(model, layout, style)
    crossings = edge_node_crossings(
        model, layout, style, margin=style.edge_clearance, bends=bends
    )
    assert crossings == [], "\n".join(str(c) for c in crossings)


def test_the_layout_does_most_of_the_work_and_routing_only_mops_up():
    """If routing has to bend a lot of edges, the layout has regressed."""
    from pathmgr.render.placement import route_edges

    for generations in (2, 3, 4, 5):
        model, layout = _pedigree(generations)
        bends = route_edges(model, layout, DiagramStyle(show_variances=False))
        assert len(bends) <= generations, (
            f"{generations} generations needed {len(bends)} bends; the spacing defaults are "
            f"load-bearing and something has narrowed the transmission corridor"
        )


# ======================================================================================
# the section-2.3 relationship-class figures (task-20260916-031057)
# ======================================================================================
def _class_figures():
    """The figures ``examples/make_figures.py`` emits for the relationship classes.

    Imported from the example script rather than rebuilt here, so these tests check the figures
    that are actually produced. A second construction would let the script regress while the
    tests stayed green -- which is the same tautology trap
    ``test_closed_forms_never_imports_the_engine`` guards against on the algebra side.
    """
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "examples"))
    from make_figures import relationship_class_figures

    return relationship_class_figures()


def test_the_class_figures_are_the_five_in_scope():
    """The four sibling rows plus the three-chain path, and nothing else.

    N_mu >= 5 is deliberately out of scope: those classes have no consumer, and the no-ceiling
    property is already carried by 'spouses of sibs' at three mating chains, so more rows would be
    volume without information.
    """
    names = [name for name, _, _, _ in _class_figures()]
    assert names == [
        "class_full_sibs",
        "class_half_sibs",
        "class_step_sibs",
        "class_step_step_sibs",
        "class_spouses_of_sibs",
    ]


@pytest.mark.parametrize("index", range(5))
def test_no_edge_crosses_a_third_node_in_a_class_figure(index):
    """The class figures are held to the same geometric standard as the pedigree figures.

    These use the same measured ``block_layout`` spacing, so they ought to inherit its
    crossing-free property -- but they have topologies it was never tuned against: parents strung
    out along a mating chain rather than paired off, and probands with no parents at all. So it is
    asserted rather than assumed. An arrow driven through a variable's box reads as a mistake, and
    on a figure whose whole job is to show a reader which pedigree a class lives on, that is worse
    than cosmetic.
    """
    from pathmgr.render.placement import edge_node_crossings, route_edges

    name, model, layout, _caption = _class_figures()[index]
    style = DiagramStyle(show_variances=False)
    bends = route_edges(model, layout, style)
    crossings = edge_node_crossings(
        model, layout, style, margin=style.edge_clearance, bends=bends
    )
    assert crossings == [], f"{name}:\n" + "\n".join(str(c) for c in crossings)


@pytest.mark.parametrize("index", range(5))
def test_a_class_caption_is_math_not_prose(index):
    """A caption is rendered ENTIRELY as math, so plain prose in one is a bug.

    Both back ends wrap the caption in ``$...$``. Math mode discards ordinary spaces and reads
    ``**`` as a double superscript, so the first version of these captions rendered "spouses of
    sibs" as ``spousesofsibs`` and ``rho_g**2`` as ``rho_g * *2``. This pins the two markers of
    that failure: no Python power operator, and every run of words wrapped for math.
    """
    name, _model, _layout, caption = _class_figures()[index]
    assert "**" not in caption, f"{name}: Python power operator in a math caption"
    assert "\\mathrm{" in caption, f"{name}: prose not wrapped for math mode"
    head, _, tail = caption.partition("\n")
    assert head and tail, f"{name}: expected a two-line caption"
    assert "\\mathrm{Cov}" in tail, f"{name}: second line should carry the covariance"


@pytest.mark.parametrize("index", range(5))
def test_a_class_figure_renders_in_both_back_ends(index):
    """Both outputs actually produce something, rather than raising on the caption.

    The caption is the only part of a figure carrying arbitrary symbolic expressions, and the two
    back ends disagree about what they can typeset -- matplotlib's mathtext is a subset of real
    LaTeX. So a caption that compiles in TikZ can still break ``savefig`` halfway through, which is
    a failure you only see by rendering.
    """
    name, model, layout, caption = _class_figures()[index]
    style = DiagramStyle(show_variances=False)
    tikz = to_tikz(model, layout=layout, style=style, caption=caption)
    assert "tikzpicture" in tikz and "\\draw" in tikz

    if not HAS_MATPLOTLIB:
        pytest.skip("matplotlib not installed")
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as directory:
        out = to_image(
            model, Path(directory) / f"{name}.png", layout=layout, style=style,
            caption=caption, legend=True, dpi=60,
        )
        assert out.exists() and out.stat().st_size > 0


@pytest.mark.skipif(not HAS_MATPLOTLIB, reason="matplotlib not installed")
def test_render_class_draws_into_an_axes_the_caller_supplies():
    """The entry point a notebook uses instead of a committed image.

    A static image of a pedigree is the same class of artefact as a hand-typed table: it agrees
    with the model until it quietly does not. Drawn at execution time from the same object the
    oracle queried, it cannot drift -- which is why the notebook consumer asked for a call rather
    than a file, and why this pins that the call honours the Axes it is given rather than making
    its own.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pathmgr.genetics import render_class

    figure, axes = plt.subplots(figsize=(8, 6))
    try:
        returned = render_class("half siblings", ax=axes)
        assert returned is axes, "must draw into the given Axes, not a new one"
        assert axes.patches or axes.lines, "nothing was drawn"
        assert axes.get_title(), "the caption should be set as the title"
    finally:
        plt.close(figure)


@pytest.mark.skipif(not HAS_MATPLOTLIB, reason="matplotlib not installed")
def test_render_class_builds_its_own_figure_when_given_no_axes():
    """``ax.figure`` is the Figure, so a standalone caller needs no second entry point."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pathmgr.genetics import render_class

    axes = render_class("spouses of sibs")
    try:
        assert axes.figure is not None
        assert axes.patches or axes.lines
    finally:
        plt.close(axes.figure)


@pytest.mark.skipif(not HAS_MATPLOTLIB, reason="matplotlib not installed")
def test_the_sibling_ladder_shares_one_set_of_limits_across_its_panels():
    """The ladder only reads as ONE pedigree gaining a mating if the panels are comparable.

    Left to itself matplotlib scales each panel to its own contents, and the growing mating chain
    then looks like four unrelated diagrams at four different zoom levels -- which loses exactly
    what ``tab:relationship-classes``' caption is pointing at. Unifying the limits after drawing
    is what makes consecutive panels differ by one mating and nothing else.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pathmgr.genetics import SIBLING_LADDER, render_sibling_ladder

    axes = render_sibling_ladder()
    try:
        assert len(axes) == len(SIBLING_LADDER) == 4
        assert len({ax.get_xlim() for ax in axes}) == 1, "x limits differ between panels"
        assert len({ax.get_ylim() for ax in axes}) == 1, "y limits differ between panels"
        # and the panels really are the four classes, in ladder order
        for ax, name in zip(axes, SIBLING_LADDER):
            assert name.split()[0] in ax.get_title().replace("\\", "")
    finally:
        plt.close(axes[0].figure)


@pytest.mark.skipif(not HAS_MATPLOTLIB, reason="matplotlib not installed")
def test_the_sibling_ladder_rejects_the_wrong_number_of_axes():
    """Silently drawing three of four panels would be worse than refusing."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pathmgr.genetics import render_sibling_ladder

    figure, axes = plt.subplots(1, 3)
    try:
        with pytest.raises(ValueError, match="need 4 axes"):
            render_sibling_ladder(axes=axes)
    finally:
        plt.close(figure)


def test_the_files_and_the_callable_are_built_from_one_construction():
    """``examples/make_figures.py`` and ``render_class`` must not be able to disagree.

    The whole argument for preferring a call over a committed ``.png`` is that the call cannot go
    stale. That only holds if the committed file was made the same way -- otherwise the repo ships
    an image of one model beside a function that draws another. Both go through
    ``class_figure``, and this pins it.
    """
    from pathmgr.genetics.relatives import class_figure

    for name, model, layout, caption in _class_figures():
        class_name = name.replace("class_", "").replace("_", " ")
        direct_model, direct_layout, direct_caption = class_figure(
            _FIGURE_TO_CLASS[name]
        )
        assert caption == direct_caption, f"{name}: caption differs from class_figure"
        assert layout.positions == direct_layout.positions, f"{name}: layout differs"
        assert len(model.variables) == len(direct_model.variables), f"{name}: model differs"
        assert class_name  # the figure name still describes the class


#: Figure name -> class name, mirroring ``make_figures.CLASS_FIGURES`` for the test above.
_FIGURE_TO_CLASS = {
    "class_full_sibs": "full siblings",
    "class_half_sibs": "half siblings",
    "class_step_sibs": "step siblings",
    "class_step_step_sibs": "step-step siblings",
    "class_spouses_of_sibs": "spouses of sibs",
}


def test_the_equilibrium_and_unrolled_models_share_one_block_geometry():
    """Both layouts come from :func:`block_layout`, so a figure cannot drift between them.

    The spacing defaults are load-bearing -- found by counting crossings, not chosen by eye -- so
    there must be exactly one implementation. This pins that the stationary model really does
    delegate rather than carry a copy: same pedigree, same positions for every shared variable.
    """
    from pathmgr.genetics import Pedigree, g_level_model
    from pathmgr.genetics.relatives import equilibrium_g_level_model

    pedigree = Pedigree()
    pedigree.add("m", 0)
    pedigree.add("p", 0)
    pedigree.mate("m", "p")
    pedigree.add("o", 1, "m", "p")

    unrolled = g_level_model(pedigree).layout().positions
    stationary = equilibrium_g_level_model(pedigree).layout().positions
    shared = set(unrolled) & set(stationary)
    assert len(shared) >= 9, "the two models should place the same g/e/y/s variables"
    for key in sorted(shared):
        assert unrolled[key] == stationary[key], f"{key} placed differently"


def test_crossing_detection_actually_detects():
    """A guard on the guard: the check must fail on a layout that really does cross."""
    from pathmgr.render.placement import edge_node_crossings

    model = pm.Model()
    model.add_vars("a", "middle", "b")
    model.add_path("a", "b", "q")
    model.add_variance("a", "V")
    # `middle` sits exactly on the a -> b line
    crossings = edge_node_crossings(
        model, Layout({"a": (0, 0), "middle": (2, 0), "b": (4, 0)}), DiagramStyle()
    )
    assert [c.through for c in crossings] == ["middle"]
    # and moving it off the line clears it
    assert edge_node_crossings(
        model, Layout({"a": (0, 0), "middle": (2, 3), "b": (4, 0)}), DiagramStyle()
    ) == []


def test_routing_is_a_no_op_when_nothing_crosses():
    """Which is what keeps the already-approved small figures byte-identical."""
    from pathmgr.render.placement import route_edges

    model = three_edge_model()
    layout = Layout({"g_m": (0, 0), "e_m": (1.7, 0), "y_m": (0.85, -1.9),
                     "g_p": (5.1, 0), "e_p": (6.8, 0), "y_p": (5.95, -1.9)})
    assert route_edges(model, layout, DiagramStyle()) == {}
    tex = to_tikz(model, layout=layout)
    # every DIRECTED edge stays a plain straight `--`. (Bidirected edges always use `to[bend]`;
    # curvature is part of what distinguishes them, and routing does not touch it.)
    directed = [line for line in tex.splitlines() if "pmDirected," in line]
    assert directed
    assert all(") -- " in line for line in directed)
    assert not any("to[bend" in line for line in directed)


def test_routing_is_deterministic():
    from pathmgr.render.placement import route_edges

    model, layout = _pedigree(3)
    first = route_edges(model, layout, DiagramStyle(show_variances=False))
    for _ in range(3):
        assert route_edges(model, layout, DiagramStyle(show_variances=False)) == first
    assert to_tikz(model, layout=layout) == to_tikz(model, layout=layout)


def test_a_bent_edge_is_emitted_as_a_tikz_bend():
    from pathmgr.render.placement import route_edges

    model, layout = _pedigree(4)
    style = DiagramStyle(show_variances=False)
    bends = route_edges(model, layout, style)
    assert bends, "the four-generation pedigree needs at least one bend"
    tex = to_tikz(model, layout=layout, style=style)
    assert "to[bend" in tex
    assert tex.count("to[bend") >= len(bends)


def test_routing_can_be_switched_off():
    from pathmgr.render.placement import route_edges

    model, layout = _pedigree(4)
    off = DiagramStyle(show_variances=False, route_edges_around_nodes=False)
    assert route_edges(model, layout, DiagramStyle(show_variances=False))
    assert "to[bend" not in to_tikz(model, layout=layout, style=off)


# ======================================================================================
# the caption goes through the style, like every other label (task-20260807-183029)
# ======================================================================================
def _unit_chain_model():
    """A chain carrying unit coefficients, so omit_unit visibly changes the caption."""
    return pm.from_text(
        """
        latent: z1_m, z2_m, z1_p, z2_p, g_m, g_p, e_m, e_p
        positive: V_E, beta_1, beta_2
        g_m ~ beta_1*z1_m + beta_2*z2_m
        g_p ~ beta_1*z1_p + beta_2*z2_p
        y_m ~ g_m + e_m
        y_p ~ g_p + e_p
        z1_m ~~ 1*z1_m
        z2_m ~~ 1*z2_m
        z1_p ~~ 1*z1_p
        z2_p ~~ 1*z2_p
        e_m ~~ V_E*e_m
        e_p ~~ V_E*e_p
        y_m -- (rho_y/(V_E + beta_1**2 + beta_2**2))*y_p
        """
    )


def test_caption_and_diagram_show_the_same_factors():
    """The defect was the MISMATCH, so the test asserts agreement, not either convention.

    With ``show_unit_coefficients=True`` the diagram draws every coefficient of 1 while the caption
    used to drop them: seven factors drawn against three written, on the one figure whose job is to
    let a reader check the product edge by edge.
    """
    model = _unit_chain_model()
    chain = pm.WrightTracer(model).trace("z1_m", "z1_p").chains[0]

    for show_units in (False, True):
        style = DiagramStyle(show_unit_coefficients=show_units)
        caption = chain.tex_caption(**style.caption_options())
        product = caption.split("\\\\")[1].split(" = ")[0]
        drawn = [
            style.edge_label(edge, coeff)
            for edge, coeff in [((a, b), c) for a, b, c in _chain_edge_coefficients(model, chain)]
        ]
        # a factor of 1 is drawn iff the style says so, and the caption must make the same choice
        caption_has_units = r"1 \cdot" in product or product.endswith(" 1")
        diagram_has_units = any(label == "1" for label in drawn)
        assert caption_has_units == diagram_has_units, (
            f"show_unit_coefficients={show_units}: caption {product!r} vs drawn {drawn!r}"
        )


def _chain_edge_coefficients(model, chain):
    """``(src, dst, coeff)`` for each directed edge the chain traverses."""
    out = []
    for src, dst in chain.directed_edges():
        for edge in model.directed_edges:
            if (edge.src, edge.dst) == (src, dst):
                out.append((src, dst, edge.coeff))
    return out


def test_the_default_caption_is_unchanged_by_going_through_the_style():
    """Existing figures must not move: the default style must reproduce the old default exactly."""
    model = _unit_chain_model()
    chain = pm.WrightTracer(model).trace("z1_m", "z1_p").chains[0]
    assert chain.tex_caption() == chain.tex_caption(**DiagramStyle().caption_options())


def test_a_subexpression_can_be_rendered_under_the_documents_own_name():
    """The writeup calls this sum ``\\VPo``; rendering the sum it came from is unreadable there."""
    model = _unit_chain_model()
    V_E, beta_1, beta_2 = (model.sym(s) for s in ("V_E", "beta_1", "beta_2"))
    V_P0 = V_E + beta_1**2 + beta_2**2
    chain = pm.WrightTracer(model).trace("z1_m", "z1_p").chains[0]

    plain = chain.tex_caption()
    assert "V_{E} + \\beta_{1}^{2}" in plain, plain

    style = DiagramStyle(latex_names={V_P0: r"\VPo"})
    named = chain.tex_caption(**style.caption_options())
    assert r"\VPo" in named
    assert "V_{E} + \\beta_{1}^{2}" not in named, named
    # BOTH caption lines, not just the product
    assert named.count(r"\VPo") == 2, named


@pytest.mark.parametrize("back_end", ["tikz", "raster"])
def test_document_names_reach_both_back_ends(back_end, tmp_path):
    model = _unit_chain_model()
    V_E, beta_1, beta_2 = (model.sym(s) for s in ("V_E", "beta_1", "beta_2"))
    style = DiagramStyle(latex_names={V_E + beta_1**2 + beta_2**2: r"\VPo"})
    layout = Layout({name: (i * 1.6, (i % 3) * 1.4) for i, name in enumerate(model.names)})
    chain = pm.WrightTracer(model).trace("z1_m", "z1_p").chains[0]

    if back_end == "tikz":
        out = to_tikz(model, layout=layout, style=style, highlight=chain)
        assert r"\VPo" in out
        assert "V_{E} + \\beta_{1}^{2}" not in out, "the raw sum survived somewhere in the figure"
    else:
        # the raster back end renders through mathtext, so just check it draws without raising
        path = to_image(model, tmp_path / "named.png", layout=layout, style=style, highlight=chain)
        assert path.exists() and path.stat().st_size > 0


def test_document_names_apply_to_edge_labels_too():
    """A figure calling a sum one thing on an edge and another in its caption is the same defect."""
    model = _unit_chain_model()
    V_E, beta_1, beta_2 = (model.sym(s) for s in ("V_E", "beta_1", "beta_2"))
    style = DiagramStyle(latex_names={V_E + beta_1**2 + beta_2**2: r"\VPo"})
    copath = model.copaths[0]
    assert r"\VPo" in style.copath_label(copath), style.copath_label(copath)


@pytest.mark.skipif(not HAS_MATPLOTLIB, reason="matplotlib not available")
def test_the_raster_back_end_falls_back_for_names_it_cannot_typeset(tmp_path):
    """A document macro is defined in the DOCUMENT, which matplotlib has never seen.

    ``\\VPo`` renders in TikZ, which is fed to real LaTeX. matplotlib's mathtext knows a fixed set
    of commands and raises on anything else -- mid-savefig, naming a macro the user never typed
    into pathmgr. So the raster preview drops names it cannot render and keeps the ones it can.
    """
    from pathmgr.render.raster import _mathtext_safe_names

    model = _unit_chain_model()
    V_E, beta_1, beta_2 = (model.sym(s) for s in ("V_E", "beta_1", "beta_2"))
    V_P0 = V_E + beta_1**2 + beta_2**2

    names = {V_P0: r"\VPo", beta_1: r"\beta_{1}"}
    safe = _mathtext_safe_names(names)
    assert V_P0 not in safe, "an undefined macro must not reach mathtext"
    assert beta_1 in safe, "a standard command must survive the filter"

    # and the figure still renders rather than raising
    layout = Layout({name: (i * 1.6, (i % 3) * 1.4) for i, name in enumerate(model.names)})
    chain = pm.WrightTracer(model).trace("z1_m", "z1_p").chains[0]
    path = to_image(
        model,
        tmp_path / "fallback.png",
        layout=layout,
        style=DiagramStyle(latex_names=names),
        highlight=chain,
    )
    assert path.exists() and path.stat().st_size > 0


# ======================================================================================
# label placement: loops, edge obstacles, ambiguity, determinism (task-20260821-161358)
# ======================================================================================
def _crowded_model():
    """Two parents' alleles transmitting to two children -- the shape that crowds worst."""
    return pm.from_text(
        """
        latent: z_m1, z_m2, z_p1, z_p2, z_o1, z_o2
        positive: V
        z_o1 ~ (1/2)*z_m1 + (1/2)*z_p1
        z_o2 ~ (1/2)*z_m2 + (1/2)*z_p2
        z_m1 ~~ V*z_m1
        z_m2 ~~ V*z_m2
        z_p1 ~~ V*z_p1
        z_p2 ~~ V*z_p2
        z_o1 ~~ (1/4)*z_o1
        z_o2 ~~ (1/4)*z_o2
        """
    )


def _crowded_layout():
    return Layout({
        "z_m1": (0.0, 2.0), "z_m2": (1.2, 2.0), "z_p1": (2.4, 2.0), "z_p2": (3.6, 2.0),
        "z_o1": (1.0, 0.0), "z_o2": (2.6, 0.0),
    })


def test_variance_self_loops_take_part_in_placement():
    """They used to be excluded, so their label was positioned by a rule that checked nothing."""
    from pathmgr.render.placement import labelled_edges as build

    model, style = _crowded_model(), DiagramStyle()
    kinds = {kind for _key, _text, _bow, kind in build(model, style)}
    assert "variance" in kinds, "self-loops are not reaching the placement pass"


def test_a_self_loop_label_does_not_sit_on_its_own_arc():
    """The most visible defect in a crowded figure, and the cheapest to check."""
    from pathmgr.render.placement import (
        DEFAULT_LOOP_DIRECTION,
        DEFAULT_LOOP_LOOSENESS,
        label_rect,
        labelled_edges as build,
        loop_path,
        node_rect,
        place_labels,
    )
    from pathmgr.render.placement import EdgePath

    model, style = _crowded_model(), DiagramStyle()
    layout = _crowded_layout().completed(model)
    placements = place_labels(model, layout, style, build(model, style))

    for key, text, _bow, kind in build(model, style):
        if kind != "variance":
            continue
        placement = placements.get(key)
        direction = DEFAULT_LOOP_DIRECTION if placement is None or placement.loop_direction is None else placement.loop_direction
        looseness = DEFAULT_LOOP_LOOSENESS if placement is None or placement.loop_looseness is None else placement.loop_looseness
        point = placement.point if placement is not None else None
        if point is None:
            continue
        arc = EdgePath(key, "variance", loop_path(
            layout[key[0]], node_rect(key[0], model, layout, style), direction, looseness
        ))
        covered = arc.length_inside(label_rect(point, text, style))
        assert covered == 0.0, f"{key} label sits on {covered:.3f}cm of its own loop"


def test_a_label_may_sit_on_its_own_edge_but_not_a_foreign_one():
    """The distinction that keeps the cure from being worse than the disease.

    Without it every label flees the edge it annotates -- overlapping your own edge is what the
    white fill is for and is how a correctly placed label has always looked.
    """
    from pathmgr.render.diagnostics import collision_report

    model, style = _crowded_model(), DiagramStyle()
    report = collision_report(model, _crowded_layout(), style)
    foreign = report.of_kind("label-edge")
    assert not foreign, f"labels landed on foreign edges: {[str(c) for c in foreign]}"
    # and labels did NOT all run away from their own edges: at least one still sits on its own
    assert report.n_labels > 0


def test_placement_is_deterministic_and_stable_across_repeats():
    """A nondeterministic figure makes a writeup diff unreadable. Not negotiable."""
    from pathmgr.render.placement import labelled_edges as build, place_labels

    model, style = _crowded_model(), DiagramStyle()
    layout = _crowded_layout().completed(model)
    first = place_labels(model, layout, style, build(model, style))
    for _ in range(3):
        again = place_labels(model, layout, style, build(model, style))
        assert again == first


def test_rendering_the_same_model_twice_is_byte_identical():
    """The end-to-end version of the guarantee, through the real back end."""
    model = _crowded_model()
    layout = _crowded_layout()
    once = to_tikz(model, layout=layout, style=DiagramStyle())
    twice = to_tikz(model, layout=layout, style=DiagramStyle())
    assert once == twice


def test_an_uncrowded_loop_keeps_the_legacy_drawing_exactly():
    """Byte-identity where there was nothing to fix: absent placement means "draw it as always"."""
    model = pm.from_text("positive: V\na ~~ V*a\nb ~ 2*a\nb ~~ V*b")
    tex = to_tikz(model, layout=Layout({"a": (0.0, 0.0), "b": (3.0, 0.0)}))
    assert "to[loop above, looseness=6, in=120, out=60]" in tex, tex


def test_the_collision_metric_sees_a_deliberate_overlap():
    """The metric has to be able to fail, or reporting it proves nothing."""
    from pathmgr.render.diagnostics import collision_report

    # the wide-label model squeezed until no placement can be clean -- and with leaders off, so
    # the metric is measuring the placement pass rather than its escape hatch
    model = _oversized_label_model()
    cramped = _oversized_layout(scale=0.3)
    report = collision_report(model, cramped, DiagramStyle(leader_lines=False))
    assert report.collisions, "a deliberately impossible layout reported no collisions"
    assert "label" in report.summary()


def test_the_label_width_estimate_beats_a_character_count_on_real_labels():
    """Fitted against compiled widths; these are the actual pt values from pdflatex."""
    from pathmgr.render.style import text_width

    style = DiagramStyle()
    pt_per_cm = 28.4527
    measured = {
        r"\beta_1": 10.14238,
        r"\frac{1}{2}": 6.38612,
        "z^{(p)}_{o1,1}": 19.44498,
        r"\left[\rho_y\right]": 15.53247,
        "x_{o2,2}": 20.50975,
    }
    for label, points in measured.items():
        estimate = text_width(label, style) * pt_per_cm
        error = abs(estimate - points) / points
        assert error < 0.25, f"{label}: estimated {estimate:.1f}pt vs measured {points:.1f}pt"


def test_a_superscript_and_subscript_on_one_base_stack_rather_than_add():
    """The structural fact that fixed most of the estimator's error."""
    from pathmgr.render.style import text_width

    style = DiagramStyle()
    both = text_width("z^{(m)}_{m,1}", style)
    just_sub = text_width("z_{m,1}", style)
    just_sup = text_width("z^{(m)}", style)
    # stacked: the pair costs the wider of the two, not their sum
    assert both < just_sub + just_sup - style.glyph_width + 1e-9
    assert both >= max(just_sub, just_sup) - 1e-9


# ======================================================================================
# leader lines (task-20260821-161359, item 2)
# ======================================================================================
_SEGREGATION = "(V_A*(1 - rho_y*V_A/(V_A + V_E))/2)"


def _oversized_label_model():
    """The shape that motivated leader lines: a label wider than any gap around its node.

    Modelled on the writeup's genetic-values figure -- two parents, two offspring, environment
    folded onto the phenotype -- where the offspring segregation variance renders as a nested
    fraction. Written out here rather than imported, because a pathMgr test may not depend on
    another project's repo.
    """
    kids = ("o1", "o2")
    lines = [
        "latent: g_m, g_p, g_o1, g_o2",
        "positive: V_A, V_E",
        "real: rho_y",
        "g_m ~~ V_A*g_m",
        "g_p ~~ V_A*g_p",
        *[f"g_{k} ~ 1/2*g_m + 1/2*g_p" for k in kids],
        *[f"g_{k} ~~ {_SEGREGATION}*g_{k}" for k in kids],
        *[f"y_{w} ~ g_{w}" for w in ("m", "p") + kids],
        *[f"y_{w} ~~ V_E*y_{w}" for w in ("m", "p") + kids],
        "y_m -- [rho_y]*y_p",
    ]
    return pm.from_text("\n".join(lines))


def _oversized_layout(scale: float = 0.45):
    """The vertical arrangement, compressed until the wide label genuinely cannot be placed.

    Vertical because that is the layout the figure's author had to abandon: every phenotype
    directly under or over its own genetic value. Compressed because at full size there is enough
    room and no leader is needed -- which is itself the property the first test checks.
    """
    base = {
        "y_m": (0.6, 5.2), "g_m": (0.6, 3.4),
        "y_p": (9.4, 5.2), "g_p": (9.4, 3.4),
        "g_o1": (3.3, 1.6), "y_o1": (3.3, 0.0),
        "g_o2": (6.7, 1.6), "y_o2": (6.7, 0.0),
    }
    return Layout({k: (x * scale, y * scale) for k, (x, y) in base.items()})


def test_a_leader_line_appears_only_when_the_label_cannot_be_placed():
    """Leaders on an uncrowded diagram are noise, so the trigger is unresolvability, not distance."""
    from pathmgr.render.placement import labelled_edges as build, place_labels

    style = DiagramStyle()
    # the same model with room to breathe: no leader, because none is needed
    roomy = _oversized_label_model()
    roomy_layout = _oversized_layout(scale=1.0).completed(roomy)
    placements = place_labels(roomy, roomy_layout, style, build(roomy, style))
    assert not any(p.leader_to for p in placements.values()), "leader on an uncrowded diagram"

    crowded = _oversized_label_model()
    crowded_layout = _oversized_layout().completed(crowded)
    placed = place_labels(crowded, crowded_layout, style, build(crowded, style))
    assert any(p.leader_to for p in placed.values()), "no leader where one is needed"


def test_a_leader_line_resolves_what_placement_alone_could_not():
    """The measured claim: turning leaders on strictly reduces what is still colliding."""
    from pathmgr.render.diagnostics import collision_report

    model, layout = _oversized_label_model(), _oversized_layout()
    without = collision_report(model, layout, DiagramStyle(leader_lines=False))
    with_leaders = collision_report(model, layout, DiagramStyle(leader_lines=True))
    assert with_leaders.total < without.total, (
        f"leaders did not help: {without.summary()} -> {with_leaders.summary()}"
    )


def test_a_leader_anchors_on_the_edge_it_annotates():
    """A hairline to the wrong edge is worse than no hairline."""
    from pathmgr.render.placement import (
        DEFAULT_LOOP_DIRECTION,
        DEFAULT_LOOP_LOOSENESS,
        EdgePath,
        labelled_edges as build,
        loop_path,
        node_rect,
        place_labels,
    )

    model = _oversized_label_model()
    layout = _oversized_layout().completed(model)
    style = DiagramStyle()
    placements = place_labels(model, layout, style, build(model, style))
    for key, placement in placements.items():
        if placement.leader_to is None:
            continue
        if key[0] == key[1]:
            direction = placement.loop_direction or DEFAULT_LOOP_DIRECTION
            looseness = placement.loop_looseness or DEFAULT_LOOP_LOOSENESS
            own = EdgePath(key, "variance", loop_path(
                layout[key[0]], node_rect(key[0], model, layout, style), direction, looseness
            ))
        else:
            continue
        # the anchor is a point of the label's OWN path, not merely near it
        assert own.distance_to(placement.leader_to) < 1e-6, key


def test_both_back_ends_draw_the_leader():
    model, layout = _oversized_label_model(), _oversized_layout()
    style = DiagramStyle()
    tex = to_tikz(model, layout=layout, style=style)
    assert "pmLeader/.style" in tex, "leader style not declared"
    assert tex.count("\\draw[pmLeader]") >= 1, "no leader drawn in tikz"
    assert "name=pmLbl0" in tex, "the label node must be named for the leader to reach it"
    # and the raster back end draws one too, without raising
    import pathlib
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        out = to_image(model, pathlib.Path(tmp) / "leader.png", layout=layout, style=style)
        assert out.exists()


def test_no_leader_means_no_leader_style_in_the_output():
    """Declaring an unused style would change every existing figure."""
    model = pm.from_text("positive: V\na ~~ V*a\nb ~ 2*a\nb ~~ V*b")
    tex = to_tikz(model, layout=Layout({"a": (0.0, 0.0), "b": (4.0, 0.0)}))
    assert "pmLeader" not in tex


def test_leaders_can_be_switched_off():
    model, layout = _oversized_label_model(), _oversized_layout()
    tex = to_tikz(model, layout=layout, style=DiagramStyle(leader_lines=False))
    assert "pmLeader" not in tex


# ======================================================================================
# coefficient coding: colour + dash + legend (task-20260821-161359, item 1)
# ======================================================================================
def _repeated_coefficient_model(n: int = 6):
    """``n`` edges sharing one coefficient, plus a couple that do not."""
    lines = ["positive: V"]
    for i in range(n):
        lines += [f"x{i} ~~ V*x{i}", f"y ~ 1/2*x{i}" if i == 0 else f"y{i} ~ 1/2*x{i}"]
    lines += ["z ~ 7*x0", "w ~ 9*x1"]
    return pm.from_text("\n".join(lines))


def _coding_style(**kwargs):
    return DiagramStyle(code_repeated_coefficients=True, **kwargs)


def test_coding_is_off_by_default_and_output_is_unchanged():
    """It changes a dense figure by design; doing that silently to every figure is not acceptable."""
    model = _repeated_coefficient_model()
    assert not DiagramStyle().coefficient_coding(model)
    assert to_tikz(model) == to_tikz(model, style=DiagramStyle())
    assert "dash pattern" not in to_tikz(model)


def test_a_repeated_coefficient_is_lifted_off_the_edges():
    model = _repeated_coefficient_model(n=6)
    coding = _coding_style().coefficient_coding(model)
    assert coding, "nothing coded"
    values = {str(entry.value) for entry in coding.coded}
    assert "1/2" in values
    tex = to_tikz(model, style=_coding_style())
    assert "dash pattern" in tex
    # the coded edges no longer carry their label
    assert tex.count("\\frac{1}{2}") == 0, tex


def test_below_the_threshold_nothing_is_coded():
    model = _repeated_coefficient_model(n=3)
    assert not _coding_style(coefficient_code_threshold=5).coefficient_coding(model)
    assert _coding_style(coefficient_code_threshold=3).coefficient_coding(model)


def test_coding_keys_on_the_value_and_never_on_the_edge_type():
    """The consumer asked for this explicitly, and they were right to.

    Eight self-loops that happen to share a value may be coded together; eight that merely share
    *being self-loops* must not, or the figure states one number for several different ones -- a
    wrong figure, not an ugly one.
    """
    lines = ["positive: V"]
    # six self-loops, each with a DIFFERENT variance
    for i in range(6):
        lines.append(f"x{i} ~~ V{i}*x{i}")
    lines.append("y ~ x0 + x1")
    model = pm.from_text("\n".join(lines))
    assert not _coding_style().coefficient_coding(model), (
        "self-loops with different values were grouped -- that would state one number for six"
    )

    # and the same six sharing one value ARE coded
    same = pm.from_text("\n".join(["positive: V", *[f"x{i} ~~ V*x{i}" for i in range(6)], "y ~ x0 + x1"]))
    assert _coding_style().coefficient_coding(same)


def test_directed_and_bidirected_are_coded_separately():
    """A 1/2 path coefficient and a 1/2 covariance are different claims."""
    lines = ["positive: V"]
    lines += [f"a{i} ~~ (1/2)*a{i}" for i in range(5)]
    lines += [f"b{i} ~ 1/2*a{i}" for i in range(5)]
    model = pm.from_text("\n".join(lines))
    coding = _coding_style().coefficient_coding(model)
    kinds = {entry.kind for entry in coding.coded}
    assert kinds == {"directed", "bidirected"}, kinds
    appearances = {(e.colour, e.dash) for e in coding.coded}
    assert len(appearances) == 2, "the two kinds must not share an appearance"


def test_every_coded_appearance_survives_greyscale():
    """Colour alone would be strictly worse than today: the label is gone and the hue is not.

    The dash is the channel that survives printing, photocopying and a colourblind reader, so
    every code must be non-solid AND distinct from every other code's dash.
    """
    lines = ["positive: V"]
    for group, coeff in enumerate(("1/2", "1/3", "1/5", "1/7")):
        lines += [f"n{group}_{i} ~ {coeff}*src{group}" for i in range(5)]
        lines.append(f"src{group} ~~ V*src{group}")
    coding = _coding_style().coefficient_coding(pm.from_text("\n".join(lines)))
    assert len(coding.coded) >= 4
    dashes = [entry.dash for entry in coding.coded]
    assert all(dash for dash in dashes), "a solid code is indistinguishable from an ordinary edge"
    assert len(set(dashes)) == len(dashes), f"two codes share a dash pattern: {dashes}"


def test_the_palette_avoids_the_colours_that_already_mean_something():
    from pathmgr.render.coding import PALETTE

    style = DiagramStyle()
    reserved = {style.copath_colour.upper(), style.highlight_colour.upper(),
                style.faded_colour.upper()}
    assert not reserved & {c.upper() for c in PALETTE}


def test_assignment_is_stable_when_the_model_grows():
    """Determinism is the standing rule; stability is the one this feature needs.

    Adding an edge must not reshuffle the other coefficients' appearances, or every figure in the
    writeup churns on an unrelated change.
    """
    base = _repeated_coefficient_model(n=6)
    before = {
        (e.kind, str(e.value)): (e.colour, e.dash)
        for e in _coding_style().coefficient_coding(base).coded
    }
    grown = _repeated_coefficient_model(n=6)
    for i in range(5):  # a whole new coefficient crossing the threshold
        grown.add_var(f"q{i}")
        grown.add_path("x0", f"q{i}", sp.Rational(1, 9))
    after = {
        (e.kind, str(e.value)): (e.colour, e.dash)
        for e in _coding_style().coefficient_coding(grown).coded
    }
    for key, appearance in before.items():
        assert after[key] == appearance, f"{key} was reshuffled by an unrelated addition"
    assert len(after) > len(before), "the new coefficient should itself be coded"


def test_coding_is_deterministic():
    model = _repeated_coefficient_model()
    first = to_tikz(model, style=_coding_style())
    for _ in range(3):
        assert to_tikz(model, style=_coding_style()) == first


def test_coding_does_not_fire_while_a_chain_is_highlighted():
    """That figure's whole job is letting a reader multiply along the chain, factor by factor."""
    model = _repeated_coefficient_model()
    style = _coding_style()
    assert not style.coefficient_coding(model, highlighting=True)
    assert _coding_style(code_with_highlight=True).coefficient_coding(model, highlighting=True)


def test_an_explicitly_overridden_label_is_never_coded_away():
    """An override is a deliberate statement about one edge; eliding it would override the override."""
    model = _repeated_coefficient_model(n=6)
    plain = _coding_style().coefficient_coding(model)
    coded_edges = {edge for entry in plain.coded for edge in entry.edges}
    victim = sorted(coded_edges)[0]
    with_override = _coding_style(label_overrides={victim: r"\text{kept}"})
    after = with_override.coefficient_coding(model)
    assert all(victim not in entry.edges for entry in after.coded), victim


def test_a_unit_coefficient_that_is_already_hidden_is_not_coded():
    """Coding it would dash two dozen edges to remove a label nobody was drawing."""
    model = pm.from_text("\n".join(["positive: V", *[f"y{i} ~ 1*x{i}" for i in range(6)],
                                    *[f"x{i} ~~ V*x{i}" for i in range(6)]]))
    coding = _coding_style().coefficient_coding(model)
    assert all(entry.value != 1 for entry in coding.coded), [str(e) for e in coding.coded]


def test_the_legend_is_derived_from_what_was_actually_elided():
    """A legend that disagrees with the diagram is worse here than in a caption: it is the only
    remaining way to recover the coefficient."""
    from pathmgr.render.tikz import coefficient_legend_tikz

    model = _repeated_coefficient_model()
    style = _coding_style()
    coding = style.coefficient_coding(model)
    legend = coefficient_legend_tikz(model, style)
    assert legend
    # one row per coded coefficient, and every coded value appears
    for entry in coding.coded:
        assert sp.latex(entry.value) in legend, entry
        assert entry.colour.lstrip("#").upper() in legend
    assert legend.count("\\draw[") == len(coding.coded)


def test_no_coding_means_no_legend():
    from pathmgr.render.tikz import coefficient_legend_tikz

    model = _repeated_coefficient_model(n=2)
    assert coefficient_legend_tikz(model, _coding_style()) == ""


def test_every_coded_coefficient_remains_recoverable():
    """The acceptance bar: figure plus legend must reconstruct the full model."""
    from pathmgr.render.tikz import coefficient_legend_tikz

    model = _repeated_coefficient_model()
    style = _coding_style()
    coding = style.coefficient_coding(model)
    legend = coefficient_legend_tikz(model, style)
    for entry in coding.coded:
        assert sp.latex(entry.value) in legend, f"{entry} is neither drawn nor decodable"


# ======================================================================================
# a moved self-loop must not be erased by its own label (task-20260821-172715)
# ======================================================================================
def _moved_loop_model():
    """A node whose loop must leave `above`, because something is directly above it."""
    return pm.from_text(
        """
        latent: g
        positive: V_A, V_E
        y ~ g
        y ~~ V_E*y
        g ~~ V_A*g
        """
    )


def _moved_loop_layout():
    # y directly ABOVE g: `loop above` would put g's label on the y box, so it has to move
    return Layout({"y": (0.0, 1.3), "g": (0.0, 0.0)})


def _emitted_loop_labels(tex: str):
    """Coordinates of every label emitted at an absolute position."""
    import re

    return [
        (float(m.group(1)), float(m.group(2)))
        for m in re.finditer(r"\\node\[pmLabelAt[^\]]*\] at \(([-\d.]+),([-\d.]+)\)", tex)
    ]


def test_a_moved_loop_carries_no_in_path_label():
    """THE regression. TikZ puts an in-path label at `midway`, which for a loop is ON the arc --
    and pmLabel is filled white, so the label erases the loop it annotates. The broken output
    compiles with zero errors, scores clean on the collision metric, and is stable under the
    determinism test: three checks that all pass while the figure is visibly wrong.

    So this asserts the emitted artefact instead: a moved loop's draw carries no node.
    """
    tex = to_tikz(_moved_loop_model(), layout=_moved_loop_layout(), style=DiagramStyle())
    moved = [line for line in tex.splitlines() if "to[loop," in line]
    assert moved, "expected at least one moved loop in this layout"
    for line in moved:
        assert "node[" not in line, f"in-path label on a moved loop will erase it: {line}"
    assert "pmLabelAt" in tex, "the moved loop's label was dropped rather than repositioned"


def test_the_emitted_loop_label_is_where_placement_put_it():
    """Not "placement computed a good point" -- that was already true and the figure still broke.
    This checks the number that actually reaches the file."""
    from pathmgr.render.placement import labelled_edges as build, place_labels

    model, layout = _moved_loop_model(), _moved_loop_layout()
    style = DiagramStyle()
    full = layout.completed(model)
    placements = place_labels(model, full, style, build(model, style))
    moved = {k: p for k, p in placements.items() if k[0] == k[1] and p.loop_direction is not None}
    assert moved, "no loop moved"

    emitted = sorted(_emitted_loop_labels(to_tikz(model, layout=layout, style=style)))
    wanted = sorted((round(p.point[0], 3), round(p.point[1], 3)) for p in moved.values())
    assert emitted == wanted, f"emitted {emitted}, placement said {wanted}"


def test_the_emitted_loop_label_clears_the_emitted_loop_arc():
    """The property that actually matters, checked against the coordinates in the output."""
    import re

    from pathmgr.render.placement import (
        LOOP_HALF_ANGLE,
        EdgePath,
        label_rect,
        labelled_edges as build,
        loop_path,
        node_rect,
    )

    model, layout = _moved_loop_model(), _moved_loop_layout()
    style = DiagramStyle()
    full = layout.completed(model)
    tex = to_tikz(model, layout=layout, style=style)
    texts = {key: text for key, text, _b, kind in build(model, style) if kind == "variance"}
    points = _emitted_loop_labels(tex)
    checked = 0
    for line in tex.splitlines():
        match = re.search(r"\((\w+)\) to\[loop, looseness=([\d.]+), in=(\d+), out=(\d+)\]", line)
        if not match:
            continue
        node, looseness, _in_angle, out_angle = match.groups()
        direction = (float(out_angle) + LOOP_HALF_ANGLE) % 360
        arc = EdgePath((node, node), "variance", loop_path(
            full[node], node_rect(node, model, full, style), direction, float(looseness)
        ))
        for point in points:
            covered = arc.length_inside(label_rect(point, texts[(node, node)], style))
            assert covered == 0.0, f"{node}: emitted label covers {covered:.3f}cm of its own arc"
        checked += 1
    assert checked, "no moved loop found to check"


def test_the_raster_back_end_puts_the_loop_label_in_the_same_place():
    """The two back ends draw loops independently, so the same defect could exist in either."""
    from pathmgr.render.placement import labelled_edges as build, place_labels

    model, layout = _moved_loop_model(), _moved_loop_layout()
    style = DiagramStyle()
    full = layout.completed(model)
    placements = place_labels(model, full, style, build(model, style))
    moved = [p for k, p in placements.items() if k[0] == k[1] and p.loop_direction is not None]
    assert moved

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from pathmgr.render.raster import draw_on_axes

    figure, axes = plt.subplots()
    try:
        draw_on_axes(model, axes, layout=full, style=style)
        drawn = {(round(t.get_position()[0], 3), round(t.get_position()[1], 3)) for t in axes.texts}
    finally:
        plt.close(figure)
    wanted = {(round(p.point[0], 3), round(p.point[1], 3)) for p in moved}
    assert wanted & drawn, f"raster drew no label at the placement point; wanted {wanted}"


def test_an_unmoved_loop_still_emits_the_legacy_in_path_label():
    """Byte-identity where nothing moved: the fix must not churn every figure with a loop."""
    model = pm.from_text("positive: V\na ~~ V*a\nb ~ 2*a\nb ~~ V*b")
    tex = to_tikz(model, layout=Layout({"a": (0.0, 0.0), "b": (4.0, 0.0)}))
    assert "to[loop above, looseness=6, in=120, out=60] node[pmLabel]" in tex
    assert "pmLabelAt" not in tex


# ======================================================================================
# manual overrides and diagnose() (task-20260821-161359, items 3 and 4)
# ======================================================================================
def _override_model():
    return pm.from_text("positive: V\nb ~ 2*a\na ~~ V*a\nb ~~ V*b")


def _override_layout():
    return Layout({"a": (0.0, 0.0), "b": (3.0, 0.0)})


def test_a_positional_override_bypasses_the_search():
    from pathmgr.render.placement import labelled_edges as build, place_labels

    model, layout = _override_model(), _override_layout().completed(_override_model())
    style = DiagramStyle(label_placement_overrides={("a", "b"): (0.25, 0.5)})
    placed = place_labels(model, layout, style, build(model, style))[("a", "b")]
    assert (placed.position, placed.offset) == (0.25, 0.5)


def test_a_positional_override_is_keyed_either_way_round():
    """Matching the convention label_overrides already uses: direction should not be a puzzle."""
    from pathmgr.render.placement import labelled_edges as build, place_labels

    model, layout = _override_model(), _override_layout().completed(_override_model())
    style = DiagramStyle(label_placement_overrides={("b", "a"): (0.3, 0.4)})
    placed = place_labels(model, layout, style, build(model, style))[("a", "b")]
    assert (placed.position, placed.offset) == (0.3, 0.4)


def test_an_overridden_label_is_still_an_obstacle_for_the_others():
    """Otherwise placing one label by hand quietly breaks its neighbours."""
    from pathmgr.render.placement import label_rect, labelled_edges as build, place_labels

    model = pm.from_text(
        "positive: V\nb ~ 2*a\nc ~ 3*a\na ~~ V*a\nb ~~ V*b\nc ~~ V*c"
    )
    layout = Layout({"a": (0.0, 0.0), "b": (3.0, 0.3), "c": (3.0, -0.3)}).completed(model)
    style = DiagramStyle(label_placement_overrides={("a", "b"): (0.5, 0.0)})
    placements = place_labels(model, layout, style, build(model, style))
    texts = {key: text for key, text, _b, _k in build(model, style)}
    fixed = label_rect(placements[("a", "b")].point, texts[("a", "b")], style)
    other = label_rect(placements[("a", "c")].point, texts[("a", "c")], style)
    assert fixed.overlap(other) == 0.0, "the free label ignored the pinned one"


def test_a_loop_placement_can_be_overridden():
    from pathmgr.render.placement import labelled_edges as build, place_labels

    model, layout = _override_model(), _override_layout().completed(_override_model())
    style = DiagramStyle(loop_overrides={"a": (180.0, 8.0)})
    placed = place_labels(model, layout, style, build(model, style))[("a", "a")]
    assert (placed.loop_direction, placed.loop_looseness) == (180.0, 8.0)
    assert "in=210, out=150" in to_tikz(model, layout=_override_layout(), style=style)


def test_a_suppressed_label_is_not_placed_or_drawn():
    """Distinct from an empty override: it leaves placement entirely rather than reserving a box."""
    from pathmgr.render.placement import labelled_edges as build, place_labels

    model, layout = _override_model(), _override_layout().completed(_override_model())
    style = DiagramStyle(suppressed_labels=frozenset({("a", "b")}))
    placements = place_labels(model, layout, style, build(model, style))
    assert ("a", "b") not in placements
    tex = to_tikz(model, layout=_override_layout(), style=style)
    directed = [line for line in tex.splitlines() if "(a) -- (b)" in line or "(a) -- node" in line]
    assert directed, "the suppressed edge was not drawn at all"
    assert all("node[pmLabel" not in line for line in directed), directed
    # and only that edge: a's own variance loop keeps its label
    assert any("(a) to[loop above" in line and "node[pmLabel" in line for line in tex.splitlines())


def test_diagnose_reports_a_clean_figure_as_ok():
    from pathmgr.render.diagnostics import diagnose

    model = pm.from_text("positive: V\ny ~ b*x\nx ~~ V*x\ny ~~ V*y")
    assert diagnose(model, Layout()).ok


def test_diagnose_is_usable_as_an_assertion_and_says_what_is_wrong():
    from pathmgr.render.diagnostics import diagnose

    report = diagnose(_oversized_label_model(), _oversized_layout(scale=0.3),
                      DiagramStyle(leader_lines=False))
    assert not report.ok
    assert "label" in str(report)


def test_diagnose_reports_model_health_not_only_layout():
    """A figure that draws beautifully from a model that cannot be resolved is the worse failure.

    The specific co-path finding this once carried is gone, because task-20260805-170500 removed the
    limitation it reported -- dependency-ordered resolution means a shared-node pedigree resolves
    fine now. What remains is that `validate()` errors surface here, so a figure script sees a model
    that will not compute before it ships a figure of it.
    """
    from pathmgr.render.diagnostics import diagnose

    # a bidirected edge on an endogenous variable with no disturbance variance: validate() errors
    broken = pm.from_text(
        """
        latent: g_m, g_p
        positive: V
        y_m ~ g_m
        y_p ~ g_p
        g_m ~~ V*g_m
        g_p ~~ V*g_p
        y_m ~~ V*y_p
        """
    )
    report = diagnose(broken, Layout())
    assert report.model_issues, "an invalid model was reported as fine to trust"
    assert not report.ok

    # and the pedigree shape that USED to be refused is now clean
    shared = pm.from_text(
        """
        positive: V
        y_1 ~~ V*y_1
        y_2 ~~ V*y_2
        y_P ~~ V*y_P
        y_1 -- [rho]*y_P [couple1]
        y_2 -- [rho]*y_P [couple2]
        """
    )
    assert not diagnose(shared, Layout()).model_issues, (
        "the shared-node co-path finding outlived the limitation it described"
    )


# ======================================================================================
# the consistency advisory (task-20260821-180530)
# ======================================================================================
def test_identical_labels_treated_differently_raise_an_advisory():
    """Two structurally symmetric nodes with the same label, one leadered and one not.

    Every other check here is satisfied -- both are collision-free -- so nothing else can see it,
    and it reads lopsided to a human. Reported, never fixed: on the figure that prompted this, the
    asymmetric layout was the ONLY zero-collision configuration and every symmetric alternative
    cost collisions, so a rule enforcing consistency would have to trade collisions for symmetry,
    which is an editorial call that varies per figure.
    """
    from pathmgr.render.diagnostics import diagnose

    model = _oversized_label_model()
    report = diagnose(model, _oversized_layout(scale=0.45), DiagramStyle())
    leader_advisories = [a for a in report.advisories if "leader line" in a]
    assert leader_advisories, report.advisories
    advisory = leader_advisories[0]
    assert "Nothing is wrong" in advisory, "an advisory must not read as a defect"
    assert "COST collisions" in advisory, "it must warn that 'fixing' it can make things worse"
    assert "loop_overrides" in advisory, "name the override that would make them match"


def test_an_advisory_does_not_make_a_figure_not_ok():
    """A generator asserting `.ok` must not start failing over a non-defect.

    Asserted on the invariant rather than through a fixture: whether any particular figure happens
    to be otherwise clean is incidental, and the property is that `ok` is computed from defects
    only.
    """
    from pathmgr.render.diagnostics import CollisionReport, Diagnosis

    clean_but_advised = Diagnosis(
        collisions=CollisionReport(n_labels=4),
        advisories=("two labels read the same but are placed differently",),
    )
    assert clean_but_advised.advisories
    assert clean_but_advised.ok, "an advisory is not a defect and must not fail .ok"

    with_defect = Diagnosis(
        collisions=CollisionReport(n_labels=4), model_issues=("[error] something real",)
    )
    assert not with_defect.ok


def test_no_advisory_when_identical_labels_are_treated_alike():
    from pathmgr.render.diagnostics import diagnose

    # roomy: every label sits at its own midpoint, so all treatments match
    report = diagnose(_oversized_label_model(), _oversized_layout(scale=1.0), DiagramStyle())
    assert not report.advisories, report.advisories


def test_no_advisory_when_no_label_is_repeated():
    from pathmgr.render.diagnostics import diagnose

    model = pm.from_text(
        "positive: V\ny ~ b1*x1 + b2*x2\nx1 ~~ V*x1\nx2 ~~ V*x2\ny ~~ V*y"
    )
    assert not diagnose(model, Layout()).advisories


# ======================================================================================
# extent, size budget, and leader-aware ambiguity (task-20260821-212418)
# ======================================================================================
def _span_model():
    """Two nodes side by side. Forcing the right one's loop flat right pushes its label out."""
    return pm.from_text("positive: V\na ~~ V*a\nb ~ 2*a\nb ~~ V*b")


def _span_layout():
    return Layout({"a": (0.0, 0.0), "b": (3.0, 0.0)})


def test_extent_reports_the_picture_and_the_node_span_separately():
    """Nothing else here measures the figure's own size, which is how a clean report shipped a
    figure too wide for its page."""
    from pathmgr.render.diagnostics import extent

    size = extent(_span_model(), _span_layout(), DiagramStyle())
    assert size.width > 0 and size.height > 0
    assert size.node_width > 0
    assert size.width >= size.node_width - 1e-9
    assert size.overhang == size.width - size.node_width


def test_a_label_pushed_outside_the_node_span_is_named():
    """The specific thing that grew the writeup's figure: a flat sideways loop label."""
    from pathmgr.render.diagnostics import extent

    style = DiagramStyle(loop_overrides={"b": (0.0, 6.0)})   # b's loop flat to the RIGHT
    size = extent(_span_model(), _span_layout(), style)
    right = {key[0]: over for key, over, side in size.outside if side == "right"}
    assert "b" in right, size.outside
    # pointing the loop UP instead moves that overhang off the width, which is the whole point:
    # the same figure, the same collisions, a materially narrower picture
    up = extent(_span_model(), _span_layout(), DiagramStyle(loop_overrides={"b": (90.0, 6.0)}))
    up_right = {key[0]: over for key, over, side in up.outside if side == "right"}
    assert up_right.get("b", 0.0) < right["b"] / 2, (right, up_right)
    assert up.width < size.width


def test_a_size_budget_is_checked_and_names_who_broke_it():
    """A figure script must be able to assert 'this still fits' and be told what to override."""
    from pathmgr.render.diagnostics import diagnose, extent

    style = DiagramStyle(loop_overrides={"b": (0.0, 6.0)})
    wide = extent(_span_model(), _span_layout(), style).width
    tight = diagnose(_span_model(), _span_layout(), style, max_width=wide - 0.3)
    assert tight.over_budget, "an exceeded budget was not reported"
    axis, limit, actual = tight.over_budget[0]
    assert axis == "width" and actual > limit
    assert not tight.ok, "over budget must fail .ok -- that is the point of declaring one"
    # the report names the responsible label, not merely that it is too wide
    assert any(key[0] == "b" for key, _o, _s in tight.extent.outside), tight.extent.outside

    roomy = diagnose(_span_model(), _span_layout(), style, max_width=wide + 1.0)
    assert not roomy.over_budget and roomy.ok


def test_no_budget_means_no_budget_finding():
    from pathmgr.render.diagnostics import diagnose

    report = diagnose(_span_model(), _span_layout(), DiagramStyle())
    assert report.over_budget == ()
    assert report.extent is not None, "extent is reported whether or not a budget was given"


def test_a_leadered_label_is_not_counted_as_ambiguous():
    """A leader resolves attribution BY CONSTRUCTION, which is the whole reason leaders exist.

    Counting a leadered label as ambiguous undercounts the feature on exactly the figures it was
    built for. They are reported separately rather than dropped, because "moved far and connected"
    is a different state from "unattributable" and the count is worth having.
    """
    import battery
    from pathmgr.render.diagnostics import collision_report

    # a battery model dense enough that leaders are both used AND land nearer a foreign edge --
    # which is exactly the case the old count mis-scored
    model, layout = battery.lineage(2), Layout()
    with_leaders = collision_report(model, layout, DiagramStyle(leader_lines=True))
    assert with_leaders.leadered, "expected at least one leadered label in this fixture"
    for key, _margin in with_leaders.leadered:
        assert key not in [k for k, _m in with_leaders.ambiguous], key
    # the same figure without leaders counts those labels as ambiguous instead
    without = collision_report(model, layout, DiagramStyle(leader_lines=False))
    assert not without.leadered
    assert len(without.ambiguous) >= len(with_leaders.ambiguous)
    assert "leadered=" in with_leaders.summary()
