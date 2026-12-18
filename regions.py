"""Unsupervised surface patches for independent visual descriptions."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import maximum_filter, gaussian_filter
from PIL import Image
from pathlib import Path

ROOT=Path(__file__).resolve().parent/'assets'
def segment(p,n,rgb):
    dist,ids=cKDTree(p).query(p,k=13)
    unit=np.median(dist[:,3])
    curv=np.std(n[ids],axis=1)
    col=np.median(rgb[ids],axis=1)
    feature=np.hstack([n*.65,col*.9,curv*2])
    x=np.repeat(np.arange(len(p)),ids.shape[1])
    y=ids.ravel()
    keep=(x<y)&(dist.ravel()<unit*2.7)
    x=x[keep];y=y[keep]
    distance=np.linalg.norm(feature[x]-feature[y],axis=1)+.025*dist.ravel()[keep]/unit
    sizes=np.ones(len(p),int)
    parent=np.arange(len(p))
    cost=np.zeros(len(p))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    order=distance.argsort()
    for turn in (0,1):
        for k in order:
            a,b=root(x[k]),root(y[k])
            if a==b:continue
            if turn==0:
                if distance[k]>min(cost[a]+8/sizes[a],cost[b]+8/sizes[b]):continue
            elif min(sizes[a],sizes[b])>max(30,len(p)*.012):continue
            if sizes[a]<sizes[b]:a,b=b,a
            sizes[a]+=sizes[b]
            cost[a]=distance[k]
            parent[b]=a
    return np.array([root(i) for i in range(len(p))])

def render(row,px,labels,k):
    v=px[:,labels==k]
    counts=(v>=0).sum(1)
    first=counts.argmax()
    penalty=np.cos((np.arange(len(row))-first)*2*np.pi/len(row))
    second=(counts*(1-penalty)).argmax()
    ims=[]
    for i in (first,second):
        mask=np.zeros(352*352,dtype='f')
        mask[v[i,v[i]>=0]]=1.
        mask=maximum_filter(mask.reshape(352,352),size=5)
        mask=np.asarray(Image.fromarray(gaussian_filter(mask,1.1)).resize((224,224)))[...,None]*.90
        img=np.asarray(Image.fromarray(row[i]).resize((224,224)))
        ims.append((img*(1-mask)+np.array([255,8,36])*mask).clip(0,255).astype('uint8'))
    return Image.fromarray(np.hstack(ims))

def make(destination):
    dest=Path(destination)
    dest.mkdir(exist_ok=True)
    g=np.load(ROOT/'dense.npz')
    pts,norm,pix,group=[g[k] for k in ['points','normals','pixel','group']]
    tiles=np.asarray(Image.open(ROOT/'views.jpg')).reshape(-1,140,8,140,3).transpose(0,2,1,3,4)
    region=np.full(len(pts),-1,int)
    patches=[]
    for j,row in enumerate(tiles):
        ids=group==j
        px=pix[:,ids]
        colors=np.array([row[i,(v//352*140//352),(v%352*140//352)] for i,v in enumerate(px)])/255.
        rgb=np.einsum('vpc,vp->pc',colors,px>=0)/np.maximum((px>=0).sum(0)[:,None],1)
        labels=segment(pts[ids],norm[ids],rgb)
        ks,sizes=np.unique(labels,return_counts=True)
        print(j,[(int(k),int(sizes[idx])) for idx,k in enumerate(ks) if sizes[idx]>30][:3],(sizes>30).sum())
        for k in ks[np.argsort(-sizes)]:
            if (labels==k).sum()<30:continue
            region[np.flatnonzero(ids)[labels==k]]=len(patches)
            img=render(row,px,labels,k)
            img.save(dest/f'{len(patches):03d}.png')
            patches.append((j,img))
    np.save(dest/'region.npy',region)
    for j in range(len(tiles)):
        imgs=[(k,img) for k,(i,img) in enumerate(patches) if i==j]
        if not imgs:continue
        sheet=Image.new('RGB',(720,120*((len(imgs)+2)//3)))
        from PIL import ImageDraw
        for i,(k,im) in enumerate(imgs):
            sheet.paste(im.resize((240,120)),(i%3*240,i//3*120))
            ImageDraw.Draw(sheet).text((i%3*240+3,i//3*120+3),str(k),fill='black')
        sheet.save(dest/f'group{j}.jpg')
if __name__=='__main__':
    import sys
    make(sys.argv[1])
