"""Check macOS OpenMP coexistence in isolated subprocesses, using real Scroll 5 inputs."""
import argparse
import ctypes
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

KIT=Path(__file__).resolve().parent

def child(order, overlay):
    if overlay:
        sys.path.insert(0,overlay)
    points=np.array(json.loads((KIT/'clicks.json').read_text())['clicks_local'])
    def tensor():
        import torch
        if overlay:
            assert Path(torch.__file__).is_relative_to(Path(overlay))
        torch.set_num_threads(2)
        ct=np.load(KIT/'ct.npy',allow_pickle=False)
        assert torch.from_numpy(ct).sum().item()==129768169
    def native():
        from vc import fiber_trace as ft
        from vc.volume import NormalSampler
        sampler=NormalSampler(str(KIT/'norm.lasagna.json'))
        normals,valid=sampler.sample(points.astype('f'),threads=2)
        assert valid.all() and np.isfinite(normals).all()
        field=ft.open_prediction_field(str(KIT/'pred.lasagna.json'),scaledown_power=0,cache_bytes=16<<20)
        cfg=ft.TraceConfig(step_voxels=4.,parallel_threads=2,trace_to_base_scale=1.,
            smoothness_normal_weight=0.,smoothness_tangent_weight=0.,cumulative_smoothness_tangent_weight=0.)
        result=ft.trace_segment(field,points,0,1,cfg)
        line=np.asarray(result.fused_line)
        assert result.accepted and len(line)>2 and np.isfinite(line).all()
        np.testing.assert_allclose(line[[0,-1]],points,atol=1e-3)
        return line,normals
    if order=='torch-first':
        tensor()
    line,normals=native()
    if order=='native-first':
        tensor()
    dyld=ctypes.CDLL(None)
    dyld._dyld_get_image_name.restype=ctypes.c_char_p
    images=[dyld._dyld_get_image_name(i).decode() for i in range(dyld._dyld_image_count())]
    runtimes=[s for s in images if s.endswith('/libomp.dylib')]
    assert len(runtimes)==1,runtimes
    print(json.dumps(dict(nodes=len(line),trace=hashlib.sha256(line.tobytes()).hexdigest(),
                          normals=hashlib.sha256(normals.tobytes()).hexdigest(),runtime=runtimes[0])))

def main():
    par=argparse.ArgumentParser(description=__doc__)
    par.add_argument('--child',choices=('native-first','torch-first'))
    par.add_argument('--overlay',default='')
    args=par.parse_args()
    if args.child:
        child(args.child,args.overlay)
        return
    torch_root=Path(importlib.util.find_spec('torch').origin).parent
    brew=Path(subprocess.check_output(['brew','--prefix','libomp'],text=True).strip())/'lib/libomp.dylib'
    assert brew.is_file()
    with tempfile.TemporaryDirectory(prefix='vc-openmp-') as tmp:
        overlay=Path(tmp)
        copied=overlay/'torch'
        subprocess.run(['cp','-cR',str(torch_root),str(copied)],check=True)
        private=copied/'lib/libomp.dylib'
        assert private.is_file() and not private.is_symlink()
        private.unlink()
        private.symlink_to(brew)
        ref=None
        for mode in ('workaround','ordinary','isolated'):
            for order in ('torch-first','native-first'):
                env=os.environ.copy()
                for key in ('DYLD_LIBRARY_PATH','KMP_DUPLICATE_LIB_OK'):
                    env.pop(key,None)
                if mode=='workaround':
                    env['DYLD_LIBRARY_PATH']=str(brew.parent)
                cmd=[sys.executable,__file__,'--child',order]
                if mode=='isolated':cmd+=['--overlay',tmp]
                p=subprocess.run(cmd,env=env,capture_output=True,text=True,timeout=120)
                if mode=='ordinary' and p.returncode!=0 and 'Error #15' in p.stderr:
                    print(mode,order,'OpenMP error 15',flush=True)
                    continue
                if p.returncode:
                    raise RuntimeError(f'{mode} {order}: {p.stderr}')
                r=json.loads(p.stdout.strip().splitlines()[-1])
                print(mode,order,r,flush=True)
                if ref is None:ref=r
                if mode in ('workaround','isolated'):
                    assert r==ref,(ref,r)
if __name__=='__main__':main()
