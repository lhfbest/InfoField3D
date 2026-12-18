"""Build a compact point-to-vector table from reviewed surface descriptions."""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from example import BOUNDS
from semantics import ROOT, Encoder, bake

def descriptions(path):
    with open(path,encoding='utf8') as f:
        for line in f:
            yield json.loads(line)

def pack(folder):
    with np.load(ROOT/'assets/dense.npz') as data:
        keep=data['points'][:,2]>.835
        out={k:data[k][keep] for k in ('points','normals','area')}
        groups=data['group'][keep]
    region=np.load(Path(folder)/'region.npy')[keep]
    # Tiny disconnected fragments inherit the closest annotated sample on the same object.
    for group in np.unique(groups[region<0]):
        valid=np.flatnonzero((groups==group)&(region>=0))
        missing=(groups==group)&(region<0)
        if not len(valid):raise ValueError("Object lacks a surface description")
        nearest=cKDTree(out['points'][valid]).query(out['points'][missing])[1]
        region[missing]=region[valid[nearest]]
    ids,index=np.unique(region,return_inverse=True)
    out['region']=index.astype('i2')
    names=dict(descriptions(ROOT/'captions/regions.jsonl'))
    out['descriptions']=np.array([names[k] for k in ids])
    encode=Encoder()
    out['features']=np.stack([encode(str(text)) for text in out['descriptions']])
    out['preview']=bake(out,BOUNDS)
    np.savez_compressed(ROOT/'assets/parts.npz',**out)

if __name__=='__main__':pack(sys.argv[1])
