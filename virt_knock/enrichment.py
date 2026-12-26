"""
Enrichment analysis for virtual gene knockout results.

Provides GSEA prerank (all genes ranked by Z-score) and ORA (Enrichr)
against GO Biological Process, KEGG, and Reactome gene set libraries.
"""
import os
import time
from typing import List, Optional

import pandas as pd

try:
    import gseapy as gp
    _HAS_GSEAPY = True
except ImportError:
    _HAS_GSEAPY = False


# Species-aware gene set library presets (Enrichr / gseapy)
SPECIES_PRESETS = {
    "human": {
        "go":   "GO_Biological_Process_2023",
        "kegg": "KEGG_2021_Human",
        "reactome": "Reactome_2022",
    },
    "mouse": {
        "go":   "GO_Biological_Process_2023",
        "kegg": "KEGG_2019_Mouse",
        "reactome": "Reactome_2022",
    },
}

DEFAULT_SPECIES = "human"

def resolve_enrichr_libraries(species=None,
                              gsea_libraries=None,
                              ora_libraries=None):
    """Resolve Enrichr gene set libraries from species name or explicit lists.

    Parameters
    ----------
    species : str, optional
        Species key in SPECIES_PRESETS (e.g. ``\"human\"``, ``\"mouse\"``).
        Ignored when explicit *gsea_libraries* or *ora_libraries* are given.
    gsea_libraries, ora_libraries : list of str, optional
        Explicit library lists (take precedence over *species*).

    Returns
    -------
    tuple of (list of str, list of str)
        Resolved (GSEA libraries, ORA libraries).
    """
    if species is None:
        species = DEFAULT_SPECIES
    if species not in SPECIES_PRESETS:
        raise ValueError(f"Unknown species: {species}")
    preset = SPECIES_PRESETS[species]
    if gsea_libraries is None and ora_libraries is None:
        libs = list(preset.values())
        return libs, libs
    if gsea_libraries is None:
        gsea_libraries = list(preset.values())
    if ora_libraries is None:
        ora_libraries = list(preset.values())
    return gsea_libraries, ora_libraries

# Default gene set libraries (backward-compatible, default to human)
DEFAULT_GSEA_LIBRARIES = list(SPECIES_PRESETS[DEFAULT_SPECIES].values())
DEFAULT_ORA_LIBRARIES = list(SPECIES_PRESETS[DEFAULT_SPECIES].values())

GSEA_MIN_SIZE = 10
GSEA_MAX_SIZE = 500
N_PERM = 1000
SEED = 42


def _check_gseapy():
    if not _HAS_GSEAPY:
        raise ImportError(
            "gseapy is required for enrichment analysis. "
            "Install it with: pip install gseapy"
        )


def run_gsea_prerank(
    dreg_df: pd.DataFrame,
    out_dir: str,
    libraries: Optional[List[str]] = None,
    min_size: int = GSEA_MIN_SIZE,
    max_size: int = GSEA_MAX_SIZE,
    n_perm: int = N_PERM,
    seed: int = SEED,
    verbose: bool = True,
) -> dict:
    """Run GSEA prerank analysis on differential regulation results.

    All genes are ranked by Z-score from the virtual knockout output.

    Parameters
    ----------
    dreg_df : pd.DataFrame
        Output of ``differential_regulation`` with columns: Gene, Z.
    out_dir : str
        Output directory for GSEA results.
    libraries : list of str, optional
        Enrichr gene set library names.  Defaults to GO BP, KEGG Human, Reactome.
    min_size, max_size : int
        Gene set size filters.
    n_perm : int
        Number of permutations.
    seed : int
        Random seed.
    verbose : bool
        Print progress messages.

    Returns
    -------
    dict
        Library name → prerank result object.
    """
    _check_gseapy()

    if libraries is None:
        libraries = DEFAULT_GSEA_LIBRARIES

    os.makedirs(out_dir, exist_ok=True)

    # Build preranked list: gene → Z-score
    prerank = dreg_df.set_index("Gene")["Z"].dropna().sort_values(ascending=False)
    prerank = prerank[~prerank.index.duplicated(keep="first")]

    if verbose:
        print(f"\n  [GSEA] Preranked {len(prerank)} genes "
              f"(Z range: {prerank.max():.2f} to {prerank.min():.2f})")

    results = {}
    for lib in libraries:
        lib_short = lib.replace(" ", "_")
        lib_dir = os.path.join(out_dir, f"gsea_{lib_short}")
        if verbose:
            print(f"  Running GSEA prerank: {lib} ...", end=" ", flush=True)
        t0 = time.perf_counter()

        try:
            pre_res = gp.prerank(
                rnk=prerank,
                gene_sets=lib,
                outdir=lib_dir,
                min_size=min_size,
                max_size=max_size,
                permutation_num=n_perm,
                seed=seed,
                no_plot=False,
                verbose=False,
            )
            n_sig = (pre_res.res2d['FDR q-val'] < 0.25).sum()
            results[lib] = pre_res
            if verbose:
                print(f"OK ({n_sig}/{len(pre_res.res2d)} sig, "
                      f"{time.perf_counter()-t0:.1f}s)")
        except Exception as exc:
            raise RuntimeError(f"Enrichment failed for {lib}: {exc}") from exc

    return results


def run_ora_enrichr(
    gene_list: List[str],
    out_dir: str,
    libraries: Optional[List[str]] = None,
    verbose: bool = True,
) -> dict:
    """Run over-representation analysis (ORA) via Enrichr.

    Parameters
    ----------
    gene_list : list of str
        Gene symbols to test for enrichment.
    out_dir : str
        Output directory for ORA results.
    libraries : list of str, optional
        Enrichr gene set library names.
    verbose : bool
        Print progress messages.

    Returns
    -------
    dict
        Library name → enrichr result object.
    """
    _check_gseapy()

    if libraries is None:
        libraries = DEFAULT_ORA_LIBRARIES

    os.makedirs(out_dir, exist_ok=True)

    if verbose:
        print(f"\n  [ORA] Testing {len(gene_list)} significant genes")

    results = {}
    for lib in libraries:
        lib_short = lib.replace(" ", "_")
        lib_dir = os.path.join(out_dir, f"ora_{lib_short}")
        if verbose:
            print(f"  Running ORA: {lib} ...", end=" ", flush=True)
        t0 = time.perf_counter()

        try:
            enr = gp.enrichr(
                gene_list=gene_list,
                gene_sets=lib,
                outdir=lib_dir,
                no_plot=False,
                verbose=False,
            )
            n_sig = (enr.results['Adjusted P-value'] < 0.05).sum()
            results[lib] = enr
            if verbose:
                print(f"OK ({n_sig}/{len(enr.results)} sig, "
                      f"{time.perf_counter()-t0:.1f}s)")
        except Exception as exc:
            raise RuntimeError(f"Enrichment failed for {lib}: {exc}") from exc

    return results


def run_enrichment_all(
    dreg_df: pd.DataFrame,
    out_dir: str,
    ora_p_cutoff: float = 0.05,
    gsea_libraries: Optional[List[str]] = None,
    ora_libraries: Optional[List[str]] = None,
    species: Optional[str] = None,
    verbose: bool = True,
) -> dict:
    """Run full enrichment suite (GSEA + ORA) on knockout results.

    Parameters
    ----------
    dreg_df : pd.DataFrame
        Output of ``differential_regulation``.
    out_dir : str
        Base output directory.  GSEA/ORA results go into subdirectories.
    ora_p_cutoff : float
        Adjusted p-value threshold for selecting ORA genes.
    gsea_libraries, ora_libraries : list of str, optional
        Gene set libraries (takes precedence over *species*).
    species : str, optional
        Species for automatic library selection (e.g. ``\"human\"``, ``\"mouse\"``).
        Ignored when explicit *gsea_libraries* or *ora_libraries* are given.
    verbose : bool
        Print progress.

    Returns
    -------
    dict
        {"gsea": {...}, "ora": {...}}
    """
    _check_gseapy()

    gsea_libraries, ora_libraries = resolve_enrichr_libraries(
        species=species,
        gsea_libraries=gsea_libraries,
        ora_libraries=ora_libraries,
    )

    if verbose:
        print(f"\n{'='*60}")
        print(f"  Enrichment Analysis")
        print(f"{'='*60}")

    if not 0 <= ora_p_cutoff <= 1:
        raise ValueError("ora_p_cutoff must be in [0, 1]")
    adjp_col = next((col for col in ("adjusted_p-value", "p.adj", "padj", "adj.P.Val")
                     if col in dreg_df), None)
    if adjp_col is None:
        raise ValueError("ORA requires adjusted p-values")
    results = {"gsea": {}, "ora": {}}
    if dreg_df["Z"].nunique() <= 1:
        if verbose:
            print("  Skipped enrichment: no variation in ranking scores.")
        return results

    results["gsea"] = run_gsea_prerank(
        dreg_df=dreg_df,
        out_dir=os.path.join(out_dir, "gsea"),
        libraries=gsea_libraries,
        verbose=verbose,
    )
    sig = dreg_df.loc[dreg_df[adjp_col] < ora_p_cutoff, "Gene"]
    sig_genes = sig.dropna().unique().tolist()
    if len(sig_genes) >= 3:
        results["ora"] = run_ora_enrichr(
            gene_list=sig_genes, out_dir=os.path.join(out_dir, "ora"),
            libraries=ora_libraries, verbose=verbose,
        )
    elif verbose:
        print(f"  [ORA] Skipped: fewer than 3 genes at adjusted p < {ora_p_cutoff}.")

    if verbose:
        print("  Enrichment complete.")
        _print_top_enrichment(results)
    return results


def _print_top_enrichment(results, top_n=3):
    """Summarize the current invocation, ignoring stale files in out_dir."""
    for lib, run in results["gsea"].items():
        top = run.res2d.loc[run.res2d["FDR q-val"] < 0.25].head(top_n)
        if not top.empty:
            print(f"  Top GSEA -- {lib}:")
            print(top[["Term", "NES", "FDR q-val"]].to_string(index=False))
    for lib, run in results["ora"].items():
        top = run.results.loc[run.results["Adjusted P-value"] < 0.05].head(top_n)
        if not top.empty:
            print(f"  Top ORA -- {lib}:")
            print(top[["Term", "Adjusted P-value"]].to_string(index=False))
