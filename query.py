# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.24","scipy>=1.11","pillow>=9.2","matplotlib>=3.7","moderngl>=5.10","glfw>=2.7","onnxruntime>=1.18","tokenizers==0.21.4"]
# ///
"""Optional open-vocabulary tabletop viewer and numerical command line."""
import argparse
import numpy as np
from example import tabletop, bind, solve, TASKS, BOUNDS, BALL, START
from semantics import SemanticIndex


def run():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target',nargs=2,action='append',metavar=('TEXT','WEIGHT'))
    parser.add_argument('--no-gui',action='store_true')
    parser.add_argument('--save',help='save selected RGB and point-cloud view to a PNG')
    args=parser.parse_args()
    rows=args.target or [('coffee pot handle',100)]
    texts=[r[0] for r in rows]
    weights=[float(r[1]) for r in rows]
    if not np.isfinite(weights).all() or min(weights)<0 or not np.isfinite(sum(weights)) or sum(weights)<=0:
        parser.error("Choose finite nonnegative weights with positive sum.")
    index=SemanticIndex() if args.target or args.no_gui else None
    if args.no_gui:
        try:
            r=index.retrieve(texts,weights)
        except ValueError as exc:
            parser.error(str(exc))
        for text,w,cos in zip(texts,r.weights,r.cosines):
            print(f'{w:.1%}  {text}  peak cosine {cos.max():.4f}' if w else f'0%  {text}  inactive')
        path,score=solve(index.bind(r),START)
        print('relative view',path[-1].round(5),'score',round(score,6))
        return
    if len(rows)>4:
        parser.error('The desktop layout fits four targets. Use --no-gui for more.')
    scene,points,tasks=tabletop()
    from query_ui import QueryDemo
    from graphics import glfw,window
    if not glfw.init():
        parser.error('Desktop display required. Try --no-gui.')
    screen=glfw.get_video_mode(glfw.get_primary_monitor()).size
    w,h=(1470,796) if args.save else (min(1500,int(.95*screen.width)),min(820,int(.9*screen.height)))
    win=window(max(1060,w),max(610,h),not args.save)
    glfw.set_window_title(win,"InfoField3D · View planning")
    glfw.set_window_size_limits(win,1060,610,glfw.DONT_CARE,glfw.DONT_CARE)
    try:
        demo=QueryDemo(index,texts,weights,win,points,tasks,[bind(scene,w) for w in tasks],
                       solve,list(TASKS),BOUNDS,BALL,START)
        if args.save:
            if demo.path is None:demo.optimize()
            if demo.path is not None:demo.seek(1.)
            demo.snapshot().save(args.save)
            if demo.path is None:parser.error(demo.error)
        else:demo.loop()
    finally:
        glfw.terminate()

if __name__=='__main__':
    run()
