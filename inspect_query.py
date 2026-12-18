"""Recompute the dense pointwise product and export every region for inspection."""
import argparse
import csv
import numpy as np
from semantics import SemanticIndex

def inspect():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phrase')
    parser.add_argument('--out',default='response.csv')
    parser.add_argument('--points',help='optional .npz with coordinates, vector indices and scores')
    args=parser.parse_args()
    index=SemanticIndex()
    r=index.retrieve([args.phrase],[1])
    expected=index.point_scores(r)
    # Validate the uncompressed product without requiring the entire N x 384 table in RAM.
    actual=np.concatenate([index.features[block] @ r.vectors[0]
                           for block in np.array_split(index.part,32)])
    np.testing.assert_allclose(actual,expected,atol=1e-6,rtol=0)
    if args.points:
        np.savez_compressed(args.points,xyz=index.points,features=index.features,
                            region=index.part,dot=expected,query=r.vectors[0])
    counts=np.bincount(index.part)
    with open(args.out,'w',encoding='utf-8-sig',newline='') as out:
        w=csv.writer(out)
        w.writerow(['region','description','point_count','dot','task_mass'])
        for j in np.argsort(-r.scores):
            w.writerow([j,index.descriptions[j],counts[j],r.scores[j],r.mass[j]])
    print(len(expected),'points checked. Peak description:',index.descriptions[r.scores.argmax()])

if __name__=='__main__':inspect()
