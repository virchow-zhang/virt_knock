"""virt_knock — CUDA-Native Single-Cell Virtual Gene Knockout

Implements a mean-network variant of scTenifoldKnk (Osorio et al., Patterns, 2022)
with native CUDA acceleration via PyTorch.

Pipeline:
    1. QC filtering
    2. PC network construction (randomized SVD on GPU)
    3. Bootstrap network averaging
    4. Virtual knockout (outgoing edges)
    5. Manifold alignment (directed Laplacian, CPU)
    6. Differential regulation (chi-square + FDR)
    7. Enrichment analysis (GSEA + ORA, optional)
"""

from .core import (
    run_qc,
    build_pc_networks,
    iter_pc_networks,
    tensor_decompose_mean,
    strict_direction,
    prepare_wt,
    virtual_knockout,
    manifold_alignment,
    differential_regulation,
    scTenifoldKnkCUDA,
)
from .enrichment import (
    run_enrichment_all,
    run_gsea_prerank,
    run_ora_enrichr,
    resolve_enrichr_libraries,
    SPECIES_PRESETS,
)

__version__ = "0.3.0+cuda.1"
__all__ = [
    "run_qc",
    "build_pc_networks",
    "iter_pc_networks",
    "tensor_decompose_mean",
    "strict_direction",
    "prepare_wt",
    "virtual_knockout",
    "manifold_alignment",
    "differential_regulation",
    "scTenifoldKnkCUDA",
    "run_enrichment_all",
    "run_gsea_prerank",
    "run_ora_enrichr",
    "resolve_enrichr_libraries",
    "SPECIES_PRESETS",
]
