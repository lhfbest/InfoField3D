"""Optional OpenMP implementation of the segment integral."""
import ctypes as ct
from pathlib import Path
import numpy as np
from infofield3d import _evaluate


def cpu_query(field, tau0=3.0, threads=16):
    if not isinstance(threads, int) or not 1 <= threads <= 256:
        raise ValueError("Expected 1 to 256 CPU threads")
    if not tau0 > 0:
        raise ValueError('Expected a positive optical depth cap')
    lib=ct.CDLL(str(Path(__file__).with_name('rays.so')))
    kernel=lib.rays
    kernel.restype=None
    kernel.argtypes=[ct.c_int]*3+[ct.c_void_p]*8
    n,u=field.keep.shape
    fixed=[np.ascontiguousarray(x,dtype=np.float64) for x in
           (field.precision,field.qr,field.quadratic,field.amplitudes)]
    fixed.append(np.ascontiguousarray(field.keep,dtype=np.uint8))
    if [x.shape for x in fixed]!=[(u,3,3),(n,u,3),(n,u),(u,),(n,u)] or field.sources.shape!=(n,3):
        raise ValueError('Invalid field dimensions')

    def integrate(d, length):
        d=np.ascontiguousarray(d,dtype=np.float64)
        length=np.ascontiguousarray(length,dtype=np.float64)
        if d.shape != (n, 3) or length.shape != (n,):
            raise ValueError("Field geometry changed after setup")
        result=np.empty((n,5))
        kernel(n,u,threads,*(x.ctypes.data for x in (*fixed,d,length,result)))
        return result[:,0],result[:,1],result[:,2:]

    def query(x):
        x=np.asarray(x,dtype=float)
        if x.shape!=(3,) or not np.isfinite(x).all() or np.any(np.all(x==field.sources,axis=1)):
            raise ValueError('Expected a finite XYZ position distinct from all sources')
        v,g=_evaluate(x,field,tau0,4.,np,integrate)
        return float(v),g
    return query
