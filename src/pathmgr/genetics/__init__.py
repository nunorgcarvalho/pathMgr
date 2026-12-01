"""The genetics layer: pedigrees and assortative mating, built on the generic core.

This is where pathMgr stops being a generic SEM tool. The boundary is one-directional:
this package imports from :mod:`pathmgr.core`, never the reverse, and no genetics concept
(V_A, rho_g, transmission, pedigree) may leak into the core.

- :mod:`.alleles`      -- the allele-level transmission motif, one generation
- :mod:`.pedigree`     -- pedigree scaffolding and the g-level unroller
- :mod:`.am`           -- assortative-mating dynamics and the equilibrium fixed point
- :mod:`.relatives`    -- covariance between relatives AT equilibrium (writeup section 2.3)
- :mod:`.closed_forms` -- the writeup's own closed forms, kept independent of the engine
- :mod:`.records`, :mod:`.plan`, :mod:`.exprtree` -- the shared check-result record writer,
  compiled-plan reader and expression-tree-to-sympy conversion (integration with psgs)
- :mod:`.relation_pedigrees`, :mod:`.path_model` -- a canonical small pedigree per psgs relation
  name, and the builder from a ``path_model`` scenario spec to one of the models above
- :mod:`.statements` -- verdicts on a compiled plan's symbolic claims (``python -m pathmgr check``)
"""

from .alleles import AlleleMotif, allele_motif
from .am import (
    AMDynamics,
    Equilibrium,
    equilibrium,
    plot_trajectories,
    recursion_from_model,
)
from .closed_forms import (
    MatingChain,
    PathProperties,
    chain_weight,
    chain_weight_cases,
    cov_genetic,
    cov_phenotypic,
    proband_correction,
)
from .path_model import (
    CannotBuild,
    PathModel,
    PathModelError,
    build_path_model,
    pedigree_from_spec,
)
from .pedigree import (
    AMParameters,
    Couple,
    Individual,
    Pedigree,
    UnrolledModel,
    am_pedigree,
    g_level_model,
)
from .relation_pedigrees import (
    RELATION_PEDIGREES,
    SUPPORTED_RELATIONS,
    UNSUPPORTED_RELATIONS,
    relation_pedigree,
)
from .relatives import (
    RELATIONSHIP_CLASSES,
    SCRIPT_CLASSES,
    SIBLING_LADDER,
    WRITEUP_TABLE_CLASSES,
    EquilibriumModel,
    EquilibriumParameters,
    RelationshipClass,
    RelativeOracle,
    class_caption,
    class_figure,
    collateral_pedigree,
    equilibrium_g_level_model,
    in_law_pedigree,
    path_example_pedigree,
    relationship_class,
    relationship_class_pedigree,
    remated_individuals,
    render_class,
    render_sibling_ladder,
    sib_chain_pedigree,
    spouses_of_sibs_pedigree,
    step_sib_pedigree,
)

__all__ = [
    "RELATIONSHIP_CLASSES",
    "RELATION_PEDIGREES",
    "SCRIPT_CLASSES",
    "SIBLING_LADDER",
    "SUPPORTED_RELATIONS",
    "UNSUPPORTED_RELATIONS",
    "WRITEUP_TABLE_CLASSES",
    "AMDynamics",
    "AMParameters",
    "AlleleMotif",
    "CannotBuild",
    "Couple",
    "Equilibrium",
    "EquilibriumModel",
    "EquilibriumParameters",
    "Individual",
    "MatingChain",
    "PathModel",
    "PathModelError",
    "PathProperties",
    "Pedigree",
    "RelationshipClass",
    "RelativeOracle",
    "UnrolledModel",
    "allele_motif",
    "am_pedigree",
    "build_path_model",
    "chain_weight",
    "chain_weight_cases",
    "class_caption",
    "class_figure",
    "collateral_pedigree",
    "cov_genetic",
    "cov_phenotypic",
    "equilibrium",
    "equilibrium_g_level_model",
    "g_level_model",
    "in_law_pedigree",
    "path_example_pedigree",
    "pedigree_from_spec",
    "plot_trajectories",
    "proband_correction",
    "recursion_from_model",
    "relation_pedigree",
    "relationship_class",
    "relationship_class_pedigree",
    "remated_individuals",
    "render_class",
    "render_sibling_ladder",
    "sib_chain_pedigree",
    "spouses_of_sibs_pedigree",
    "step_sib_pedigree",
]
