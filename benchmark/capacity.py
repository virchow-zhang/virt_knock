"""Capacity benchmark. Download the public PBMC file separately, see AUDIT.md."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import threading
import time

import h5py
import numpy as np
import pandas as pd
import psutil
import torch
from scipy.sparse import csc_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from virt_knock import scTenifoldKnkCUDA, heat, tensor, pcnet


def load_counts(path, genes=20000):
    with open(path, 'rb') as stream:
        assert hashlib.sha256(stream.read()).hexdigest() == 'ebc5dedc938830e20f8e1aafb893b0a9e0bf88584f3ef2d00b232dd277a188af'
    with h5py.File(path) as f:
        m = f['matrix']
        sparse = csc_matrix((m['data'][:], m['indices'][:], m['indptr'][:]), shape=m['shape'][:])
    detected = np.bincount(sparse.indices, minlength=sparse.shape[0])
    idx = np.argsort(-detected, kind='stable')[:genes]
    assert detected[idx].min() > 0
    return pd.DataFrame(sparse[idx].toarray(), index=[f'g{i:05d}' for i in range(genes)])


def main():
    x = load_counts(sys.argv[1])
    folder = Path(sys.argv[2])
    folder.mkdir(exist_ok=True, parents=True)
    print(x.shape, flush=True)
    route = sys.argv[3] if len(sys.argv)>3 else 'heat'
    model = scTenifoldKnkCUDA(x, ['g00000'], ma_method=route,
                              qc_kws=dict(min_lib_size=0, min_percent=0, min_exp_avg=0,
                                          remove_outlier_cells=False, max_mt_ratio=None))
    samples = []
    stages = []
    proc = psutil.Process()
    monitor = subprocess.Popen(['nvidia-smi','-i','0','--query-gpu=utilization.gpu,memory.used',
                                '--format=csv,noheader,nounits','-lms','200'],
                               stdout=subprocess.PIPE, text=True)
    def read():
        for line in monitor.stdout:
            util, mem = map(int, line.split(','))
            samples.append([time.perf_counter()-start, util, mem, proc.memory_info().rss])
    def trace(mod, name):
        fn = getattr(mod, name)
        def invoke(*a, **kw):
            t = time.perf_counter()
            try:
                y = fn(*a, **kw)
            except RuntimeError as exc:
                raise AssertionError(f"{name} failed on CUDA: {exc}") from exc
            torch.cuda.synchronize()
            row = [name, t-start, time.perf_counter()-t, torch.cuda.max_memory_allocated()]
            if name == '_cp_storage':
                row.append(str(y[0][0].layout))
            print(row, flush=True)
            stages.append(row)
            return y
        setattr(mod, name, invoke)
    for mod,name in [(pcnet,'_pc_network_exact_torch'), (tensor,'_cp_storage'),
                     (heat,'_heat_kernel_torch'), (heat,'_dual_direction'), (heat,'_direction_gpu')]:
        trace(mod, name)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    th = threading.Thread(target=read)
    th.start()
    try:
        out = model.run()
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        assert len(out)==20000 and np.isfinite(out[['Distance','p-value','adjusted_p-value']]).all().all()
        assert sum(s[0]=='_pc_network_exact_torch' for s in stages)==10
        assert sum(s[0]=='_heat_kernel_torch' for s in stages)==int(route=='heat')
        assert sum(s[0]=='_dual_direction' for s in stages)==1
        print('SUCCESS', elapsed, out.shape, out.columns)
    finally:
        monitor.terminate()
        monitor.wait()
        th.join()
        (folder/'trace.json').write_text(json.dumps(dict(samples=samples,stages=stages)))
    report = dict(route=route, seconds=elapsed, allocated_gb=torch.cuda.max_memory_allocated()/1e9,
                  reserved_gb=torch.cuda.max_memory_reserved()/1e9, gpu=torch.cuda.get_device_name(),
                  util_pct=float(np.mean([s[1] for s in samples])), samples=len(samples),
                  max_used_mib=max(s[2] for s in samples), host_rss_gb=max(s[3] for s in samples)/1e9,
                  shape=list(model.qc_counts.shape), rows=len(out), stages=stages)
    print(report)
    (folder/'capacity.json').write_text(json.dumps(report,indent=2))
    out.to_csv(folder/'out.csv', index=False)
    if '--save-wt' in sys.argv:
        np.save(folder/'wt.npy',model.wt_tensor.values)


if __name__ == '__main__':
    main()
