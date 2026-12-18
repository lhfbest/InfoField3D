"""Measure the full dense query, with no embedding cache hits during timing."""
import csv
from time import perf_counter as now
import numpy as np
from field_grid import preview_grid
from semantics import SemanticIndex,preview_scores
from example import BOUNDS,START,solve

def check():
    s=SemanticIndex()
    cases=[(['book'],[1]),(['coffee pot handle'],[1]),(['coffee pot lid'],[1]),(['human'],[1]),
           (['rim of the bowl'],[1]),(['middle drawer handle'],[1]),
           (['coffee pot handle','coffee pot lid'],[.8,.2]),
           (['coffee pot handle','coffee pot lid'],[.2,.8])]
    xyz=preview_grid(BOUNDS)
    points=xyz.reshape(-1,3)
    with open('vector_runs.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['text','weights','run','cosine_max','semantic_ms','bind_ms','path_ms','total_ms','x','y','z'])
        for texts,weights in cases:
            times=[]
            for i in range(-1,5):
                s.encode.__call__.cache_clear()
                t=now()
                r=s.retrieve(texts,weights)
                grid=r.mass@s.preview
                t1=now()
                query=s.bind(r)
                t2=now()
                path,_=solve(query,START)
                t3=now()
                assert np.allclose(r.cosines,r.vectors@s.features.T)
                assert np.isclose(r.mass.sum(),1.) and (r.mass>0).all()
                if i<0:
                    ids=np.union1d(np.arange(0,len(points),89),np.flatnonzero(points[:,2]<BOUNDS[2,0]))
                    exact=preview_scores(query.field,points[ids])
                    assert np.allclose(grid[ids],exact,atol=1e-7,rtol=1e-6)
                    continue
                row=1000*np.array([t1-t,t2-t1,t3-t2,t3-t])
                times.append(row)
                w.writerow([' | '.join(texts),str(weights),i,r.cosines.max(),*row,*path[-1]])
            print(texts,weights,np.median(times,axis=0).round(3))
    a,b=cases[-1][0]
    x=s.retrieve([a],[1])
    y=s.retrieve([b],[1])
    for w in np.linspace(0,1,21):
        mix=s.retrieve([a,b],[w,1-w])
        assert np.allclose(mix.scores,w*x.scores+(1-w)*y.scores,atol=1e-7)
    r=s.retrieve([a,b],[.4,.6])
    assert np.all(s.part>=0) and np.all(s.part<len(s.features))
    expected=s.point_scores(r)
    errors=[]
    for block in np.array_split(np.arange(len(s.points)),32):
        dense=s.features[s.part[block]]
        errors.append(np.max(abs((dense@r.vectors.T)@r.weights-expected[block])))
    assert max(errors)<1e-6
    print('Maximum pointwise error',max(errors))
    print('Dense mixture and grid checks passed.')

if __name__=='__main__':check()
