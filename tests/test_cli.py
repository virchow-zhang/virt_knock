"""End-to-end command-line tests (small synthetic matrix, CPU).

These exercise the packaged CLI (``python -m virt_knock``) rather than the
functions directly: output files, columns and the transcriptome-wide /
perturbation-map path.
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_inputs(tmp_path: Path):
    rng = np.random.default_rng(4)
    n_genes, n_cells = 24, 150
    modules = rng.gamma(shape=2.0, scale=1.0, size=(3, n_cells))
    loadings = np.zeros((n_genes, 3))
    idx = np.arange(n_genes)
    loadings[idx, idx % 3] = rng.uniform(0.5, 2.0, size=n_genes)
    counts = rng.poisson(5.0 * loadings @ modules)
    genes = [f"g{i + 1}" for i in range(n_genes)]
    matrix = pd.DataFrame(counts, index=genes,
                          columns=[f"c{i + 1}" for i in range(n_cells)])
    matrix_path = tmp_path / "expr.tsv"
    matrix.to_csv(matrix_path, sep="\t")
    signature = pd.DataFrame({"gene": genes, "score": rng.normal(size=n_genes)})
    signature_path = tmp_path / "signature.tsv"
    signature.to_csv(signature_path, sep="\t", index=False)
    return matrix_path, signature_path


def _run_cli(args, cwd):
    env = dict(os.environ, KMP_DUPLICATE_LIB_OK="TRUE")
    return subprocess.run(
        [sys.executable, "-m", "virt_knock", *args],
        cwd=str(cwd), env=env, text=True, capture_output=True, timeout=600,
    )


def test_cli_single_knockout(tmp_path):
    matrix_path, _ = _write_inputs(tmp_path)
    out_dir = tmp_path / "single"
    args = [
        "-i", str(matrix_path), "-g", "g1", "-n", "2", "-c", "100",
        "--min-lib-size", "30", "--no-timestamp", "-o", str(out_dir),
        "--seed", "0", "--no-cpm",
    ]
    result = _run_cli(args, REPO_ROOT)
    assert result.returncode == 0, result.stderr
    outputs = list(out_dir.glob("knockout_g1_d_regulation.csv"))
    assert len(outputs) == 1
    frame = pd.read_csv(outputs[0])
    assert {"Gene", "Distance", "Z", "FC", "p-value", "adjusted_p-value",
            "direction", "directionScore"} <= set(frame.columns)
    assert len(frame) > 0
    assert frame.set_index("Gene").loc["g1", "direction"] == "down"


def test_cli_transcriptome_wide_with_signature(tmp_path):
    matrix_path, signature_path = _write_inputs(tmp_path)
    out_dir = tmp_path / "tw"
    result = _run_cli([
        "-i", str(matrix_path), "--transcriptome-wide", "-g", "g1,g4,g7",
        "--no-cpm", "--signature", str(signature_path),
        "-n", "2", "-c", "100", "--min-lib-size", "30",
        "--no-timestamp", "-o", str(out_dir), "--seed", "0",
    ], REPO_ROOT)
    assert result.returncode == 0, result.stderr
    distances = pd.read_csv(out_dir / "perturbation_distances.csv", index_col=0)
    directions = pd.read_csv(out_dir / "perturbation_directions.csv", index_col=0)
    assert distances.shape[0] == 3
    assert distances.shape == directions.shape
    assert set(np.unique(directions.to_numpy())) <= {-1.0, 0.0, 1.0}
    assert (out_dir / "perturbation_map.csv").exists()
    assert (out_dir / "perturbation_map.png").exists()


def test_cli_rejects_signature_without_transcriptome_wide(tmp_path):
    matrix_path, signature_path = _write_inputs(tmp_path)
    result = _run_cli([
        "-i", str(matrix_path), "-g", "g1", "--signature", str(signature_path),
        "--no-cpm", "-n", "1", "-c", "100", "--min-lib-size", "30",
        "--no-timestamp", "-o", str(tmp_path / "out"),
    ], REPO_ROOT)
    assert result.returncode != 0
    assert "--signature" in result.stderr
