"""Build automatic scene proposals and multi-view RGB-D features. No labels or material IDs."""
from pathlib import Path
import sys
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from graphics import ASSETS, Studio, window, gl, glfw, Image, unit, VERT, FRAG, matrix, world


ANGLES=[(0,14),(45,38),(90,16),(135,38),(180,14),(225,38),(270,16),(315,38)]
SIZE=352

def groups(mesh,cloud):
    # Weld coincident vertices, then merge components whose projected hulls touch.
    xyz,idx=np.unique(mesh['xyz'].T.round(5),axis=0,return_inverse=True)
    faces=idx[mesh['faces'].reshape(-1,3)]
    adj=coo_matrix((np.ones(faces.size),(faces.ravel(),np.roll(faces,1,axis=1).ravel())),
                   shape=(len(xyz),len(xyz)))
    n,c=connected_components(adj,directed=False)
    axis=np.random.default_rng(0).normal(size=(256,3))
    axis=np.vstack((np.eye(3),axis/np.linalg.norm(axis,axis=1,keepdims=True)))
    lo=[];hi=[]
    for i in range(n):
        proj=xyz[c==i]@axis.T
        lo.append(proj.min(0));hi.append(proj.max(0))
    lo,hi=np.stack(lo),np.stack(hi)
    # Use the dominant horizontal plane of the unlabelled display cloud.
    support=np.bincount(cloud[:,2].clip(0)).argmax()/1000
    size=(hi[:,:3]-lo[:,:3]).max(1)
    active=(hi[:,2]>support-.01)&(size<.9)
    near=np.zeros((n,n),bool)
    for i in range(n):
        near[i]=((lo-hi[i]).max(1)<.002)&((lo[i]-hi).max(1)<.002)
    count,group=connected_components(near&active[:,None]&active,directed=False)
    labels=group[c[faces[:,0]]]
    blocks=[]
    for i in range(count):
        ids=group==i
        if not active[ids].all() or size[ids].max()<.04:continue
        tri=np.flatnonzero((labels==i)&(xyz[faces,2].max(1)>support-.02))
        if tri.size:blocks.append(tri)
    # Add the broad horizontal support from geometry, outside the contact graph.
    for i in np.flatnonzero((size>=.9)&(np.abs(hi[:,2]-support)<.01)):
        blocks.append(np.flatnonzero(c[faces[:,0]]==i))
    return blocks

class Scan:
    def __init__(self,mesh):
        self.win=window(SIZE,SIZE,False)
        self.ctx=ctx=gl.create_context()
        studio=Studio(ctx)
        self.studio=studio
        self.colors=[ctx.texture((SIZE,SIZE),n,dtype=t) for n,t in [(4,'f1'),(4,'f4'),(4,'f4')]]
        self.fb=ctx.framebuffer(self.colors,ctx.depth_renderbuffer((SIZE,SIZE)))
        fs=FRAG.replace('out vec4 rgb;',"""layout(location=0) out vec4 rgb;
          layout(location=1) out vec4 point; layout(location=2) out vec4 orient;""")
        fs=fs.replace('rgb=vec4(lit,1);','rgb=vec4(lit,1); point=vec4(P,1); orient=vec4(n,1);')
        old=studio.prog
        studio.prog=ctx.program(vertex_shader=VERT,fragment_shader=fs)
        studio.prog['light'].write(old['light'].read())
        studio.prog['maps'].value,studio.prog['depth'].value=0,1
        vertices=np.vstack((mesh['xyz'],mesh['normal']/32767,mesh['uv']/8192,mesh['color']/255,mesh['layer'])).T
        self.vbo=ctx.buffer(vertices.astype('f').tobytes())

    def render(self,indices,pos):
        center=(pos.max(0)+pos.min(0))*.5
        radius=np.linalg.norm(pos-center,axis=1).max()
        ctx=self.ctx
        vao=ctx.vertex_array(self.studio.prog,[(self.vbo,"3f 3f 2f 3f 1f",
            "pos","normal","uv","color","layer")],ctx.buffer(indices.astype('u4').tobytes()))
        self.studio.vao=vao
        imgs=[];pts=[];normals=[]
        for az,el in ANGLES:
            u,h=np.deg2rad([az,el])
            eye=center+radius*3.6*np.array([np.cos(u)*np.cos(h),np.sin(u)*np.cos(h),np.sin(h)])
            self.fb.use();self.fb.clear(.84,.84,.84,0)
            self.studio.draw(eye,center,39)
            def read(i,dtype):
                return np.frombuffer(self.colors[i].read(),dtype).reshape(SIZE,SIZE,4)[::-1]
            imgs.append(read(0,np.uint8)[:,:,:3])
            pts.append(read(1,np.float32))
            normals.append(read(2,np.float32)[:,:,:3])
        vao.release()
        return np.stack(imgs),np.stack(pts),np.stack(normals)

def fuse(pts,normal):
    valid=pts[...,3]>.5
    xyz=pts[valid][:,:3]
    scale=max(.0015,np.ptp(xyz,axis=0).max()/78)
    # Keep one visible observation per voxel. Project by nearest visible XYZ per view.
    _,ids=np.unique(np.floor(xyz/scale).astype('i4'),axis=0,return_index=True)
    x=xyz[ids];n=normal[valid][ids]
    pixels=[]
    for p,ok in zip(pts,valid):
        d,i=cKDTree(p[ok][:,:3]).query(x,distance_upper_bound=scale*.72)
        pixels.append(np.r_[np.flatnonzero(ok),-1][i])
    return x,n,np.array(pixels,dtype='i4'),np.full(len(x),scale**2,'f')

def build():
    mesh=np.load(ASSETS/'studio.npz')
    blocks=groups(mesh,np.load(ASSETS/'surface.npz')['xyz_mm'])
    scan=Scan(mesh)
    faces=mesh['faces'].reshape(-1,3);verts=mesh['xyz'].T
    data=[];views=[]
    for row,tri in enumerate(blocks):
        ids=faces[tri].ravel()
        images,pts,normals=scan.render(ids,verts[ids])
        x,n,pixels,areas=fuse(pts,normals)
        print(row,len(x),x.min(0).round(3),x.max(0).round(3),flush=True)
        data.append((x,n,pixels,areas,np.full(len(x),row,'i2')))
        photos=[Image.fromarray(im) for im in images]
        views.append(np.stack([np.asarray(im.resize((140,140))) for im in photos]))
    glfw.terminate()
    x,n,pix,area,group=[np.concatenate(t,axis=1 if i==2 else 0) for i,t in enumerate(zip(*data))]
    np.savez_compressed(ASSETS/'dense.npz',points=x,normals=n,pixel=pix,area=area,group=group)
    Image.fromarray(np.vstack([np.hstack(row) for row in views])).save(ASSETS/'views.jpg',quality=95)

if __name__=='__main__':build(*sys.argv[1:])
