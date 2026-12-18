"""Text dot products against unit vectors shared by points on each geometric patch."""
from pathlib import Path
import hashlib
from functools import lru_cache
from dataclasses import dataclass
import os
import tempfile
from urllib.request import urlopen
import numpy as np
from field_grid import preview_grid
from infofield3d import build_scene, value_and_gradient

ROOT = Path(__file__).resolve().parent
SOURCE = "https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/"
FILES = {
    "tokenizer.json": "da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0",
    "onnx/model_quantized.onnx": "afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1"
}

def model_file(remote):
    path = ROOT / 'models' / 'mini' / Path(remote).name
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() != FILES[remote]:
            raise ValueError(f"Unexpected SHA-256 for {path}")
        return str(path)
    print("Downloading", remote, flush=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as tmp:
        temp=Path(tmp.name)
    try:
        with urlopen(SOURCE+remote,timeout=60) as src, temp.open('wb') as f:
            for block in iter(lambda:src.read(1<<20),b''):
                f.write(block)
        if hashlib.sha256(temp.read_bytes()).hexdigest()!=FILES[remote]:
            raise ValueError("Unexpected model hash")
        os.replace(temp,path)
    finally:
        temp.unlink(missing_ok=True)
    return str(path)



def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


class Encoder:
    def __init__(self):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        opt=ort.SessionOptions()
        opt.intra_op_num_threads=4
        opt.inter_op_num_threads=1
        self.tokenizer=Tokenizer.from_file(model_file('tokenizer.json'))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        self.model=ort.InferenceSession(model_file('onnx/model_quantized.onnx'),opt,
                                        providers=['CPUExecutionProvider'])

    @lru_cache(maxsize=128)
    def __call__(self,text):
        if not text.strip() or not text.isascii():
            raise ValueError("Enter an English description.")
        x=np.array([self.tokenizer.encode(text).ids],np.int64)
        if x.size>128:raise ValueError("Shorten the description.")
        tokens=self.model.run(None,dict(input_ids=x,token_type_ids=x*0,attention_mask=x*0+1))[0]
        return unit(tokens[0].mean(0))


@dataclass
class Response:
    vectors: np.ndarray
    cosines: np.ndarray
    weights: np.ndarray
    scores: np.ndarray
    mass: np.ndarray
    density: np.ndarray


class SemanticIndex:
    def __init__(self):
        self.encode=Encoder()
        with np.load(ROOT/'assets'/'parts.npz') as data:
            self.points=data['points']
            self.areas=data['area']
            self.part=data['region']
            self.features=data['features']
            self.descriptions=data['descriptions']
            self.preview=data['preview']
            self.scene=build_scene(self.points,data['normals'],self.areas,self.part,max_units=400)
        self.area=patch_areas(self.part,self.areas,len(self.features))

    def retrieve(self,texts,weights):
        w=np.asarray(weights,dtype=float)
        if (not texts or w.shape!=(len(texts),) or not np.isfinite(w).all()
                or (w<0).any() or not np.isfinite(w.sum()) or w.sum()<=0):
            raise ValueError("Use nonnegative weights with a positive sum.")
        w=w/w.sum()
        q=np.stack([self.encode(t.strip()) if a else np.zeros_like(self.features[0])
                    for t,a in zip(texts,w)])
        # Identical point descriptors are stored once. self.part expands the rows.
        similarity = self.features @ q.T
        scores = similarity @ w
        density = np.exp((scores - 1.) / .03)
        density /= density @ self.area
        return Response(q, similarity.T, w, scores, density*self.area, density)

    def point_scores(self,response):
        return response.scores[self.part]

    def bind(self,response):
        field=self.scene.condition(response.density[self.part])
        def query(x):
            return value_and_gradient(x,field)
        query.field=field
        return query


def patch_areas(part,area,n):
    ok=part>=0
    return np.bincount(part[ok],weights=area[ok],minlength=n)


def bake(data,bounds):
    """Tabulate patch responses only for display. Each geometry unit belongs to one patch."""
    scene=build_scene(data['points'],data['normals'],data['area'],data['region'],max_units=400)
    xyz=preview_grid(bounds)
    rows=[preview_scores(scene.condition(data['region']==i),xyz.reshape(-1,3))
          for i in range(len(data['features']))]
    return np.array(rows,dtype='f')


def preview_scores(field, xyz):
    """Score the heatmap grid in blocks without allocating spatial derivatives."""
    from scipy.special import erf
    from infofield3d import monomials
    f=field
    out=[]
    for block in np.array_split(xyz,max(1,int(np.ceil(len(xyz)*len(f.sources)/1200)))):
        r=block[:,None,:]-f.sources
        length=np.linalg.norm(r,axis=2,keepdims=True)
        d=r/length
        a=np.einsum('bsi,bsui->bsu',d,(d@f.precision.reshape(-1,3).T).reshape(*d.shape[:2],-1,3))
        b=np.einsum('bsi,sui->bsu',d,f.qr)
        root=np.sqrt(2*a)
        integral=np.sqrt(np.pi)*f.amplitudes*np.exp(-.5*np.maximum(f.quadratic-b*b/a,0))
        tau=(f.keep*integral*(erf((a*length+b)/root)-erf(b/root))/root).sum(-1)
        trans=np.exp(-tau/(1+(tau/3)**4)**.25)
        mono=monomials(d.reshape(-1,3),f.powers,f.degree,np)
        raw=np.einsum('bsk,sk->bs',mono.reshape(*d.shape[:2],-1),f.response[:,0,:,0])
        pos=.5*(raw+np.hypot(raw,f.positive_eps[:,0]))
        out.append(np.maximum((trans*pos).sum(1)/f.scales[0],f.score_epsilon))
    return np.concatenate(out)


