"""Compare both reference routines on the same real PBMC submatrix."""
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from capacity import load_counts
from virt_knock import core

R = r"""
library(Matrix)
library(MASS)
options(digits=17)
args <- commandArgs(TRUE)
seed <- as.integer(args[3])
print(RNGkind())
for (root in args[1:2]) {
  for (f in list.files(file.path(root, "R"), pattern="[.]R$", full.names=TRUE)) source(f)
}
dims <- scan("shape.txt", quiet=TRUE)
x <- matrix(readBin("counts.bin", "integer", n=prod(dims), size=4, endian="little"),
            nrow=dims[1], ncol=dims[2])
rownames(x) <- sprintf("g%05d", seq_len(nrow(x))-1)
colnames(x) <- as.character(seq_len(ncol(x))-1)
for (route in c("heat","manifold")) {
  elapsed <- system.time({
    ans <- scTenifoldKnk(x, gKO=rownames(x)[1], nc_nNet=10, nc_nCells=500,
        qc_minLibSize=0, qc_minPCT=0, qc_removeOutlierCells=FALSE,
        nCores=1, seed=seed, ma_method=route)
  })
  write(elapsed[3],paste0(route,"-time.txt"))
  write.csv(as.matrix(ans$tensorNetworks$WT),paste0(route,"-wt.csv"))
  write.csv(ans$diffRegulation,paste0(route,"-dr.csv"),row.names=FALSE)
}
"""


def compare(x, folder, route, seed, strict=False):
    model = core.scTenifoldKnkCUDA(x, [x.index[0]], random_state=seed, ma_method=route, r_numerics=strict,
        qc_kws=dict(min_lib_size=0, min_percent=0, min_exp_avg=0, remove_outlier_cells=False))
    start = time.perf_counter()
    result = model.run()
    elapsed = time.perf_counter()-start
    result = result.set_index('Gene').sort_index()
    ref = pd.read_csv(folder/f'{route}-dr.csv').set_index('gene').sort_index()
    wt = pd.read_csv(folder/f'{route}-wt.csv',index_col=0)
    assert list(result.index)==list(ref.index)==list(x.index)
    assert wt.index.equals(model.wt_tensor.index) and wt.columns.equals(model.wt_tensor.columns)
    out = dict(r_numerics=strict,seed=seed, mode=route, shape=list(x.shape),
               r_seconds=float((folder/f'{route}-time.txt').read_text()), python_seconds=elapsed,
               wt_max=float(np.max(np.abs(wt.values-model.wt_tensor.values))))
    for key,col in [('Distance','distance'),('Z','Z'),('FC','FC'),('p-value','p.value'),
                    ('adjusted_p-value','p.adj'),('directionScore','directionScore')]:
        a,b = result[key].values,ref[col].values
        assert np.array_equal(np.isnan(a),np.isnan(b))
        keep = ~np.isnan(a)
        a,b = a[keep],b[keep]
        assert np.isfinite(a).all() and np.isfinite(b).all()
        out[key] = float(np.max(np.abs(a-b)))
    out['direction_disagreements'] = int((result.direction != ref.direction).sum())
    out['distance_spearman'] = float(spearmanr(result.Distance,ref.distance).statistic)
    out['top20_overlap'] = len(set(result.nlargest(20,'Distance').index)
                               & set(ref.nlargest(20,'distance').index))
    out['fdr_disagreements'] = int(((result['adjusted_p-value'] < .05) != (ref['p.adj'] < .05)).sum())
    print(out)
    return out


if __name__ == '__main__':
    x = load_counts(sys.argv[1],1024) if '--full-cells' in sys.argv else load_counts(sys.argv[1],512).iloc[:,:1500].copy()
    seed = int(sys.argv[4])
    folder = Path(sys.argv[2]).resolve()/str(seed)
    folder.mkdir(exist_ok=True,parents=True)
    root = Path(sys.argv[3]).resolve()
    x.values.T.astype('<i4').tofile(folder/'counts.bin')
    (folder/'shape.txt').write_text('%d %d' % x.shape)
    if '--reuse-r' not in sys.argv:
        subprocess.run(['Rscript','--vanilla','-',str(root/'scTenifoldNet'),str(root/'scTenifoldKnk'),str(seed)],
                        input=R, text=True, cwd=folder,check=True)
    if '--r-only' not in sys.argv:
        strict = '--r-numerics' in sys.argv
        rows = [compare(x,folder,route,seed,strict) for route in ['heat','manifold']]
        (folder/('strict.json' if strict else 'parity.json')).write_text(json.dumps(rows,indent=2))
        for row in rows:
            assert row['wt_max'] == 0 and row['fdr_disagreements'] == 0
            assert row['direction_disagreements'] == 0 and row['top20_overlap'] == 20
            if strict:
                assert row['Z'] < 1e-9 and row['FC'] < 1e-8
            assert max(row[k] for k in ['Distance','p-value','adjusted_p-value','directionScore']) < 1e-7
