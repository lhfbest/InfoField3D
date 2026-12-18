"""Interactive, local two-task viewer. Drag the scene or the camera independently."""
from functools import lru_cache
from time import monotonic
from pathlib import Path

from matplotlib import get_data_path
from PIL import ImageFont

from graphics import (glfw, gl, np, Image, ImageDraw, window, Studio, Points,
                      field_points, unit, matrix)

MINT, WHITE, MUTED = '#6BEBCC', '#F0F6FF', '#A1B8D1'
BLUE, GOLD, LILAC = '#65B0FF', '#FFCA64', '#CCA5FF'
DURATION = 2.6
STAGES = ('Surface weights','Information field','Feasible region','View optimization')


def smooth(x):
    t = np.clip(x,0.,1.)
    return t*t*(3.-2.*t)


@lru_cache(None)
def font(size,bold):
    name = 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
    return ImageFont.truetype(str(Path(get_data_path())/'fonts'/'ttf'/name),size)


class Overlay:
    """One transparent layer for labels and the projected camera guide."""
    def __init__(self,ctx):
        self.ctx = ctx
        self.tex = None
        shader = ctx.program(vertex_shader="""#version 330
        out vec2 uv;
        void main(){
            vec2 p=vec2((gl_VertexID<<1)&2, gl_VertexID&2);
            uv=vec2(p.x,1.-p.y); gl_Position=vec4(2.*p-1.,0,1);
        }""",fragment_shader="""#version 330
        in vec2 uv; uniform sampler2D overlay; out vec4 frag;
        void main(){frag=texture(overlay,uv);}""")
        self.quad = ctx.vertex_array(shader,[])

    def begin(self,w,h,ratio):
        self.r=ratio
        self.im=Image.new('RGBA',(round(w*ratio),round(h*ratio)))
        self.pen=ImageDraw.Draw(self.im)
        if not self.tex or self.tex.size!=self.im.size:
            if self.tex:self.tex.release()
            self.tex=self.ctx.texture(self.im.size,4)

    def text(self,x,y,s,size=13,color=WHITE,bold=False,anchor='lm'):
        self.pen.text((x*self.r,y*self.r),s,font=font(round(size*self.r),bold),
                      anchor=anchor,fill=color)

    def rect(self,box,color,r=8,border=None):
        self.pen.rounded_rectangle(tuple(x*self.r for x in box),r*self.r,fill=color,
                                   outline=border,width=max(1,round(self.r)))

    def line(self,xy,color,width=2):
        self.pen.line([tuple(v*self.r for v in p) for p in xy],color,
                      max(1,round(width*self.r)),joint='curve')

    def dot(self,p,r,color):
        x,y=p
        self.pen.ellipse(tuple(z*self.r for z in (x-r,y-r,x+r,y+r)),fill=color)

    def finish(self):
        self.ctx.enable_only(gl.BLEND)
        self.ctx.blend_func=gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA
        self.tex.write(self.im.tobytes())
        self.tex.use(0)
        self.quad.render(vertices=3)


def inside(box,x,y):
    return box[0]<=x<=box[2] and box[1]<=y<=box[3]


def orbit(yaw,elevation):
    return np.array([np.cos(yaw)*np.cos(elevation),np.sin(yaw)*np.cos(elevation),
                     np.sin(elevation)])


class Demo:
    sidebar=0
    persistent_field=False

    def __init__(self,win,points,tasks,queries,solve,labels,bounds,ball,start):
        self.win,self.queries,self.solve,self.labels=win,queries,solve,labels
        self.bounds,self.ball,self.default=bounds,ball,start.copy()
        self.ctx=gl.create_context()
        self.ui=Overlay(self.ctx)
        self.studio=Studio(self.ctx)
        self.cloud=Points(self.ctx)
        self.layers=[self.cloud.task(points,w,field_points(q,bounds,ball))
                     for q,w in zip(queries,tasks)]
        self.aim=[np.average(points,axis=0,weights=w) for w in tasks]
        self.task=0
        self.drag=None
        self.dirty=True
        self.reset()
        self.layout()

    def reset(self):
        self.yaw,self.pitch,self.zoom=-.48,.60,1.
        self.start=self.default.copy()
        self.initial_target=np.array([0.,0.,1.])
        self.initial_fov=45.
        self.edit()

    def edit(self):
        self.path=None
        self.running=False
        self.progress=0.
        self.error=''
        self.dirty=True

    def optimize(self,task=None):
        if task is not None:self.task=task
        self.edit()
        try:
            path,score=self.solve(self.queries[self.task],self.start)
        except (RuntimeError,ValueError) as err:
            self.error='Try a different start or reset the camera.'
            print(err,flush=True)
            return
        print(f'{self.labels[self.task]}    start {self.start.round(3)}    '
              f'xyz {path[-1].round(3)}    score {score:.4f}',flush=True)
        self.animate(path)

    def animate(self,path):
        length=np.r_[0,np.linalg.norm(np.diff(path,axis=0),axis=1).cumsum()]
        self.path=path
        self.arc=length/length[-1] if length[-1]>1e-10 else np.linspace(0,1,len(path))
        self.running=True
        self.started=monotonic()

    def seek(self,t):
        if self.path is None:self.optimize()
        self.running=False
        if self.path is not None:self.progress=float(np.clip(t,0,1))
        self.dirty=True

    def layout(self):
        self.w,self.h=glfw.get_window_size(self.win)
        self.fb=glfw.get_framebuffer_size(self.win)
        self.pixel=self.fb[0]/max(1,self.w)
        extra=getattr(self,'sidebar',0)
        self.size=s=int(min((self.w-extra-66)/2,self.h-200))
        self.left=(self.w+extra-2*s-16)//2
        self.right=self.left+s+16
        self.top=(self.h-s-200)//2+102
        self.bottom=self.top+s
        self.edge=self.right+s
        x,y=self.left,self.top-76
        self.controls={'drawer':(self.edge-414,y,self.edge-218,y+38),
                       'bowl':(self.edge-214,y,self.edge,y+38),
                       'reset':(x,self.bottom+39,x+92,self.bottom+76),
                       'skip':(self.edge-297,self.bottom+38,self.edge-157,self.bottom+78),
                       'go':(self.edge-146,self.bottom+38,self.edge,self.bottom+78)}
        self.bar=(x+116,self.bottom+49,self.edge-320,self.bottom+68)

    def limit(self,x):
        p=np.clip(x,*self.bounds.T)
        center,r=self.ball
        delta=p-center
        if delta@delta<r*r:
            p=center+unit(delta)*(r+1e-7)
        return p

    def pose(self):
        t=smooth((self.progress-.29)/.71)
        if self.path is None:return self.start.copy(),0.
        return self.limit(np.array([np.interp(t,self.arc,v) for v in self.path.T])),t

    def move_eye(self,dx,dy,scroll=0):
        if not (dx or dy or scroll):return
        if self.path is not None:
            self.start,t=self.pose()
            self.initial_target,self.initial_fov=self.framing(t)
        d=self.start-self.ball[0]
        a=np.arctan2(d[1],d[0])-dx*4.5/self.size
        b=np.clip(np.arctan2(d[2],np.linalg.norm(d[:2]))+dy*3./self.size,.13,1.56)
        radius=np.linalg.norm(d)*np.exp(-np.clip(scroll,-8,8)*.045)
        self.start=self.limit(self.ball[0]+orbit(a,b)*radius)
        self.edit()

    def mouse(self,x,y):
        if self.drag is None:return
        mode,x0,y0=self.drag
        self.drag=(mode,x,y)
        if mode=='orbit':
            self.yaw-=(x-x0)*4./self.size
            self.pitch=np.clip(self.pitch+(y-y0)*3./self.size,-1.48,1.48)
        elif mode=='camera':
            self.move_eye(x-x0,y-y0)
        else:self.seek((x-self.bar[0])/(self.bar[2]-self.bar[0]))
        self.dirty=True

    def scroll(self,x,y,delta):
        if self.top<=y<=self.bottom:
            if self.left<=x<=self.left+self.size:
                self.zoom=np.clip(self.zoom*np.exp(np.clip(delta,-8,8)*.055),.58,2.6)
            elif self.right<=x<=self.edge:self.move_eye(0,0,delta)
        self.dirty=True

    def down(self,x,y):
        for k,box in self.controls.items():
            if not inside(box,x,y):continue
            if k=='skip':self.seek(1.)
            elif k=='reset':self.reset()
            else:self.optimize({'drawer':0,'bowl':1}.get(k))
            return
        if inside(self.bar,x,y):
            self.drag=('scrub',x,y)
            self.mouse(x,y)
        elif self.top<=y<=self.bottom:
            if self.left<=x<=self.left+self.size:self.drag=('orbit',x,y)
            if self.right<=x<=self.edge:self.drag=('camera',x,y)

    def key(self,key):
        if key==glfw.KEY_ESCAPE:glfw.set_window_should_close(self.win,True)
        elif key==glfw.KEY_R:self.reset()
        elif key==glfw.KEY_SPACE:self.seek(1.) if self.running else self.optimize()
        elif key in (glfw.KEY_1,glfw.KEY_2):self.optimize(key-glfw.KEY_1)
        elif key==glfw.KEY_ENTER:self.optimize()
        elif key==glfw.KEY_END:self.seek(1.)

    def camera_matrix(self):
        z=orbit(self.yaw,self.pitch)
        x=unit(np.cross([0,0,1],z))
        y=np.cross(z,x)
        m=np.eye(4)
        m[:3,:3]=np.array([x*self.zoom,y*self.zoom,-z*.36])
        m[:3,3]=-m[:3,:3]@[-.04,.015,1.40]
        return m

    def guide(self,m,eye,target,t,mask):
        ui=self.ui
        s=self.size
        # Clip all guides at the viewport, including when the user zooms in.
        original=ui.pen
        layer=Image.new('RGBA',(round(s*ui.r),)*2)
        ui.pen=ImageDraw.Draw(layer)
        def proj(p):
            q=np.asarray(p)@m[:2,:3].T+m[:2,3]
            return (.5+q*[.5,-.5])*s
        if mask>0:
            center,r=self.ball
            a=np.linspace(0,2*np.pi,104)
            ring=np.array([np.cos(a),np.sin(a),np.zeros_like(a)]).T
            for plane in range(3):
                ui.line(proj(center+r*np.roll(ring,plane,axis=1)),(200,153,255,int(110*mask)),1)
            ui.line(proj(center)+ring[:,:2]*r*s*.5*self.zoom,(209,175,255,int(210*mask)),1.4)
        tip=proj(eye)
        if self.path is not None and t>0:
            track=proj(np.vstack((self.path[self.arc<t],eye)))
            ui.line(track,'#06152A',5)
            ui.line(track,WHITE,2.4)
            ui.dot(track[0],6,WHITE)
            ui.dot(track[0],4,BLUE)
        direction=unit(target-eye)
        right=unit(np.cross(direction,[0,0,1]))
        up=np.cross(right,direction)
        corners=[eye+.10*direction+.052*(i*right+j*up) for i,j in
                 [(-1,-1),(1,-1),(1,1),(-1,1)]]
        corners=proj(corners)
        for color,w in [('#082037',3.6),(MINT,1.6)]:
            for pt in corners:ui.line([tip,pt],color,w)
            ui.line([*corners,corners[0]],color,w)
        color=MINT if self.progress==1 else GOLD
        ui.dot(tip,8,'#07182C')
        ui.dot(tip,5.6,color)
        if self.path is not None and 0<t<1:
            nxt=min(len(self.path)-1,np.searchsorted(self.arc,t,side='right'))
            delta=proj(self.path[nxt])-tip
            if np.linalg.norm(delta)>2:
                d=unit(delta)
                e=tip+d*min(38,max(17,np.linalg.norm(delta)))
                h=np.array([-d[1],d[0]])*5
                for col,width in [('#061525',5),(GOLD,2.5)]:
                    ui.line([tip,e],col,width)
                    ui.line([e-8*d+h,e,e-8*d-h],col,width)
        if self.progress==1:
            ui.line(tip+ring[:,:2]*11,MINT,1.4)
        ui.pen=original
        ui.im.alpha_composite(layer,(round(self.left*ui.r),round(self.top*ui.r)))

    def controls_layer(self,mask):
        ui,x,y,s=self.ui,self.left,self.top,self.size
        ui.text(x,y-57,'InfoField',23,WHITE,True)
        width=font(round(23*ui.r),True).getlength('InfoField')/ui.r
        ui.text(x+width,y-57,'3D',23,MINT,True)
        if self.sidebar:
            if self.task!=2:
                ui.line([(x+177,y-68),(x+177,y-46)],'#345066',1)
                ui.text(x+195,y-57,self.labels[self.task],18,WHITE,True)
            elif s>476:ui.text(x+182,y-56,'Advanced',14,MUTED)
        mapping={'drawer':self.labels[0],'bowl':self.labels[1],'reset':'Reset',
                 'skip':'Show result','go':'Run again  ↻' if self.progress==1. else 'Optimize  →'}
        unavailable=self.layers[self.task] is None
        for k,b in self.controls.items():
            active=k==('drawer','bowl',None)[self.task]
            bg=MINT if k=='go' else '#153B3D' if active else '#102238'
            ui.rect(b,bg,9,MINT if k=='go' else '#3E827D' if active else '#30465D')
            ui.text((b[0]+b[2])/2,(b[1]+b[3])/2,mapping[k],13,
                    '#052326' if k=='go' else MINT if active else WHITE,True,'mm')
        ui.text(x,y-19,'3D  /  Scene' if unavailable else '3D  /  Information field',14,WHITE,True)
        ui.text(x+s,y-19,'Drag to rotate · Scroll to zoom' if s>400 else 'Drag to rotate',12,MUTED,False,'rm')
        ui.text(self.right,y-19,'RGB  /  Camera',14,WHITE,True)
        ui.text(self.edge,y-19,'Drag to set start · Scroll for distance' if s>400 else 'Drag to set start',12,MUTED,False,'rm')
        for a in [x,self.right]:
            ui.rect((a-1,y-1,a+s+1,y+s+1),None,1,'#32485C')
        stage=np.searchsorted([.09,.19,.29],self.progress,side='right')
        left=STAGES[stage] if self.path is not None else ('Query preview' if self.task==2 else 'Start position')
        if unavailable:left='Scene overview'
        elif self.task==2 and self.path is None:left='Live similarity'
        right=('Candidate view' if self.task==2 else 'Selected view') if self.progress==1 else 'Camera view' if stage==3 else 'Initial view'
        for a,tag in ((x,left),(self.right,right)):
            tw=font(round(13*ui.r),True).getlength(tag)/ui.r
            ui.rect((a+12,y+12,a+34+tw,y+42),'#061525EA',6)
            ui.text(a+23,y+27,tag,13,MINT if a==x else WHITE,True)
        if mask>.6:
            ui.rect((x+12,self.bottom-43,x+253,self.bottom-12),'#061525EA',6)
            ui.dot((x+26,self.bottom-27),4.5,LILAC)
            ui.text(x+38,self.bottom-27,'Example region · outside sphere',12,'#DFC3FD')
        a,b,c,d=self.bar
        mid=(b+d)/2
        end=a+(c-a)*self.progress
        ui.line([(a,mid),(c,mid)],'#2A445E',4)
        ui.line([(a,mid),(end,mid)],MINT,4)
        ui.dot((end,mid),6,MINT)
        helptext=('Compare the middle handle with the handles above and below.',
                  'Keep both the bowl and its destination in view.', 'Relative view only. Similarity does not confirm that a target is present.')[self.task]
        if self.path is None and self.task==2:helptext='Hover over the cloud to inspect similarity. Press Enter to optimize.'
        elif self.path is None:helptext='Adjust the start in the camera panel, then select Optimize.'
        ui.text(x,self.bottom+19,self.error or helptext,13,GOLD if self.error else MUTED)

    def framing(self,t):
        focus=smooth(t*4.)
        target=(1.-focus)*self.initial_target+focus*self.aim[self.task]
        # Focal zoom only affects the presentation, not the position search.
        final_fov=(30.,22.,getattr(self,'query_fov',30.))[self.task]
        fov=self.initial_fov+(final_fov-self.initial_fov)*smooth((t-.25)/.75)
        return target,fov

    def draw(self):
        self.layout()
        if self.size<50:return
        if self.running:
            self.progress=min(1.,(monotonic()-self.started)/DURATION)
            self.running=self.progress<1.
        self.dirty=False
        f=self.progress
        eye,t=self.pose()
        target,fov=self.framing(t)
        ctx=self.ctx
        ctx.screen.use()
        ctx.clear(.026,.063,.113,1.)
        self.ui.begin(self.w,self.h,min(2.,self.pixel))
        m=self.camera_matrix()
        s=round(self.size*self.pixel)
        y=self.fb[1]-round(self.bottom*self.pixel)
        ctx.viewport=(round(self.left*self.pixel),y,s,s)
        ctx.clear(.047,.115,.188,1.,viewport=ctx.viewport)
        mask=smooth((f-.18)/.09) if self.path is not None else 1.
        if self.task==2 and self.path is None:mask=0.
        heat=1.
        if not self.persistent_field and self.path is not None:
            heat=smooth((f-.07)/.09)*(1-.68*smooth(t*5))
        self.cloud.draw(m,self.layers[self.task],s/670*self.zoom**.55,heat,mask)
        if self.layers[self.task] is None:mask=0.
        elif self.task!=2 or self.path is not None:self.guide(m,eye,target,t,mask)
        ctx.viewport=(round(self.right*self.pixel),y,s,s)
        ctx.clear(.19,.22,.25,1.,viewport=ctx.viewport)
        self.studio.draw(eye,target,fov)
        ctx.viewport=(0,0,*self.fb)
        self.controls_layer(mask)
        self.ui.finish()

    def snapshot(self):
        self.draw()
        return Image.frombytes('RGB',self.fb,self.ctx.screen.read(viewport=(0,0,*self.fb))).transpose(Image.Transpose.FLIP_TOP_BOTTOM)

    def begin_loop(self):
        self.optimize()

    def loop(self):
        win=self.win
        def press(w,button,action,mods):
            if action==glfw.PRESS:self.down(*glfw.get_cursor_pos(w))
            else:self.drag=None
        glfw.set_mouse_button_callback(win,press)
        glfw.set_cursor_pos_callback(win,lambda w,x,y:self.mouse(x,y))
        glfw.set_scroll_callback(win,lambda w,x,y:self.scroll(*glfw.get_cursor_pos(w),y))
        glfw.set_key_callback(win,lambda w,k,s,a,m:self.key(k) if a==glfw.PRESS else None)
        glfw.set_framebuffer_size_callback(win,lambda *args:setattr(self,'dirty',True))
        glfw.set_window_refresh_callback(win,lambda *args:setattr(self,'dirty',True))
        self.begin_loop()
        while not glfw.window_should_close(win):
            if self.running or self.dirty:
                self.draw()
                glfw.swap_buffers(win)
            if self.running or self.dirty:glfw.poll_events()
            else:glfw.wait_events_timeout(.25)


def show(points,tasks,queries,solve,labels,bounds,ball,start,save):
    if not save:
        if not glfw.init():raise RuntimeError("Desktop unavailable. Use --no-gui.")
        mode=glfw.get_video_mode(glfw.get_primary_monitor())
        width=min(1240,int(mode.size.width*.89))
        height=min(786,int(mode.size.height*.87))
    else:width,height=1180,755
    win=window(width,height,not save)
    try:
        glfw.set_window_size_limits(win,900,610,glfw.DONT_CARE,glfw.DONT_CARE)
        demo=Demo(win,points,tasks,queries,solve,labels,bounds,ball,start)
        if not save:
            demo.loop()
            return
        rows=[]
        for task in [0,1]:
            demo.optimize(task)
            demo.seek(1)
            rows.append(demo.snapshot())
        im=Image.new('RGB',(rows[0].width,2*rows[0].height))
        for i,row in enumerate(rows):im.paste(row,(0,i*row.height))
        im.save(save)
    finally:
        glfw.terminate()
