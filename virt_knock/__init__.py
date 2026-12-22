"""virt_knock — CUDA-Native Single-Cell Virtual Gene Knockout

Implements the scTenifoldKnk 2.0 workflow (Osorio et al., Patterns, 2022)
with native CUDA acceleration via PyTorch.

Pipeline (single / multi-gene knockout):
    1. quality control and CPM normalization
    2. PC network construction (exact by default, optional randomized SVD)
    3. tensor decomposition (CP-ALS by default, optional bootstrap mean)
    4. virtual knockout (rows of the knocked-out genes zeroed)
    5. manifold alignment (``ma_method="manifold"``) or heat-kernel manifold
       alignment (``ma_method="heat"``)
    6. differential regulation (Box-Cox Z-scores, chi-square test, FDR,
       predicted direction)
    7. enrichment analysis (GSEA + ORA, optional)

Transcriptome-wide mode (``scTenifoldKnkCUDA.run_transcriptome_wide``):
    every gene (or a subset) is perturbed in turn; by default all distances
    are read from one heat kernel of the WT network
    (``hk_manifold_alignment``), and ``perturbation_map()`` ranks the
    knockouts against a reference signature.
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from .core import (
    cpm_normalize,
    run_qc,
    build_pc_networks,
    tensor_decompose_mean,
    strict_direction,
    virtual_knockout,
    manifold_alignment,
    differential_regulation,
    differential_regulation_from_distances,
    scTenifoldKnkCUDA,
)
from .pcnet import pc_network_exact
from .prior import build_prior_matrix, read_prior_network
from .memory import check_memory
from .empirical import empirical_null_pvalues, fit_empirical_null
from .tensor import tensor_decompose_cp
from .heat import (
    heat_kernel,
    hk_manifold_alignment,
    knockout_direction,
)
from .perturbation import (
    TranscriptomeWideResult,
    perturbation_map,
)
from .enrichment import (
    run_enrichment_all,
    run_gsea_prerank,
    run_ora_enrichr,
    resolve_enrichr_libraries,
    SPECIES_PRESETS,
)

__version__ = "0.6.2+audit.3"
__all__ = [
    # pipeline
    "run_qc",
    "cpm_normalize",
    "build_pc_networks",
    "pc_network_exact",
    "build_prior_matrix",
    "read_prior_network",
    "check_memory",
    "empirical_null_pvalues",
    "fit_empirical_null",
    "tensor_decompose_mean",
    "tensor_decompose_cp",
    "strict_direction",
    "virtual_knockout",
    "manifold_alignment",
    "differential_regulation",
    "differential_regulation_from_distances",
    "scTenifoldKnkCUDA",
    # scTenifoldKnk 2.0 features
    "heat_kernel",
    "hk_manifold_alignment",
    "knockout_direction",
    "TranscriptomeWideResult",
    "perturbation_map",
    # enrichment
    "run_enrichment_all",
    "run_gsea_prerank",
    "run_ora_enrichr",
    "resolve_enrichr_libraries",
    "SPECIES_PRESETS",
]
