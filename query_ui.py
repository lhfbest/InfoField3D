"""Live sentence-to-surface similarity, with independent orbit and camera controls."""
from concurrent.futures import ThreadPoolExecutor
from PIL import ImageOps, ImageDraw
from semantics import SemanticIndex
from textwrap import wrap
from time import monotonic
from viewer import Demo, MINT, MUTED, WHITE, GOLD, font, inside, smooth
from graphics import ASSETS, glfw, np, field_points, look, Image

COLORS=('#FFAD50','#36E9D6','#D8A4FF','#FF798D')


class Layers:
    """Reuse both vertex buffers while the point response cross-fades."""
    def __init__(self,demo):
        self.ids=demo.index.part
        p=demo.index.points
        self.surface=np.ones((len(p),8),'f')
        self.surface[:,:3]=p
        self.grid=field_points(None,demo.bounds,demo.ball,np.ones(demo.index.preview.shape[1])).astype('f')
        self.buffers=[]
        self.vaos=[]
        for data in (self.surface,self.grid):
            buf=demo.ctx.buffer(data.tobytes(),dynamic=True)
            self.buffers.append(buf)
            self.vaos.append(demo.ctx.vertex_array(demo.cloud.prog,[(buf,"3f 3f 1f 1f","pos","color","alpha","valid")]))
        self.current=None

    def __getitem__(self,i):
        return self.vaos[i]

    def set(self,demo,response,colors):
        # Brightness follows the mixed score. Hue distinguishes the individual queries.
        level=response.scores
        strength=((1+level.max())*.5)**6
        light=1-np.exp(-8*strength*np.exp((level-level.max())/.08))
        a=response.weights[:,None]*np.exp((response.cosines-1.)/.08)
        color=a.T@colors/np.maximum(a.sum(0)[:,None],1e-12)
        peak=np.exp((level-level.max())/.07)
        tint=color*(.42+.25*light[:,None]+.33*peak[:,None]) + peak[:,None]**2*[.04,.15,.09]
        rgba=np.column_stack((np.minimum(tint,1.),light**2*peak**.70))
        raw=response.mass@demo.index.preview
        grid=field_points(None,demo.bounds,demo.ball,raw)[:,3:7]
        grid[:,3]*=.65+.35*(1-np.exp(-8*strength))
        self.goal=np.vstack((rgba,grid)).astype('f')
        # Start a new interpolation at the visible state, even during rapid edits.
        self.origin=self.current if self.current is not None else self.goal
        self.started=monotonic()-(.11 if demo.drag and demo.drag[0]=='weight' else .04)
        self.moving=True

    def update(self,immediate=False):
        if not self.moving:return False
        t=1. if immediate else smooth((monotonic()-self.started)/.18)
        self.current=self.origin*(1-t)+self.goal*t
        surface=self.current[:-len(self.grid)]
        self.surface[:,3:7]=surface[self.ids]
        self.grid[:,3:7]=self.current[-len(self.grid):]
        self.buffers[0].write(self.surface)
        self.buffers[1].write(self.grid)
        self.moving=t<1.
        return self.moving


class QueryDemo(Demo):
    sidebar=274
    persistent_field=True

    def __init__(self,index,texts,weights,*args):
        self.index=index
        self.texts=list(texts)
        self.weights=list(np.asarray(weights)/sum(weights)*100)
        self.cursor=None
        self.focus=None
        self.selected=False
        self.interactive=False
        self.future=None
        self.worker=ThreadPoolExecutor(max_workers=1)
        self.response=None
        self.loading=None
        self.last_example=0
        self.pending=False
        self.cards=[Image.open(ASSETS / name).convert('RGB') for name in ('drawer.jpg','bowl.jpg')]
        self.thumbs={}
        super().__init__(*args)
        self.labels.append('Semantic query')
        self.live=None
        self.layers.append(None)
        self.queries.append(None)
        self.aim.append(self.initial_target.copy())
        if index is None:
            self.optimize(0)
        else:
            self.open_advanced()

    def open_advanced(self):
        self.edit()
        self.task=2
        self.focus=None
        self.cursor=None
        self.layout()
        if self.index is None:
            if self.loading is None:self.loading=self.worker.submit(SemanticIndex)
        else:
            if self.live is None:self.live=Layers(self)
            self.preview()

    def edit(self):
        if self.future is not None:self.future.cancel()
        self.future=None
        self.jump=None
        super().edit()

    def changed(self):
        if self.path is not None:
            self.start,t=self.pose()
            self.initial_target,self.initial_fov=self.framing(t)
        self.edit()
        self.pending=True
        self.task=2

    def preview(self):
        self.edit()
        self.task=2
        self.pending=False
        self.aim[2]=self.initial_target.copy()
        self.queries[2]=None
        self.response=None
        self.layers[2]=None
        try:
            r=self.index.retrieve(self.texts,self.weights)
        except ValueError as exc:
            self.error=str(exc)
            return False
        self.response=r
        self.layers[2]=self.live
        self.live.set(self,r,np.array([list(bytes.fromhex(c[1:])) for c in COLORS[:len(r.weights)]])/255.)
        return True

    def compute(self,r,start):
        q=self.index.bind(r)
        path,score=self.solve(q,start)
        p=self.index.points
        masses=r.density[self.index.part]*self.index.areas
        aim=masses@p
        xyz=(p-path[-1])@look(path[-1],aim).T
        span=np.max(np.abs(xyz[:,:2]),axis=1)/np.maximum(-xyz[:,2],.03)
        order=span.argsort()
        extent=span[order[np.searchsorted(masses[order].cumsum(),.96)]]
        fov=np.clip(np.degrees(2*np.arctan(1.4*extent)),13.,90.)
        return q,path,aim,fov

    def optimize(self,task=None):
        if task in (0,1):
            self.last_example=task
            self.focus=None
            self.cursor=None
            self.drag=None
            self.pending=False
            super().optimize(task)
            self.layout()
            return
        if self.task==2 and self.index is None:return
        if self.task!=2 and self.focus is None and task!=2:
            super().optimize()
            return
        if self.future is not None:return
        if self.pending or self.task!=2:self.preview()
        if self.response is None:return
        self.focus=None
        self.edit()
        self.future=self.worker.submit(self.compute,self.response,self.start.copy())
        self.error='Optimizing the continuous field…'
        if not self.interactive:self.finish_search()

    def finish_search(self):
        future,self.future=self.future,None
        try:
            self.queries[2],path,self.aim[2],self.query_fov=future.result()
        except (RuntimeError,ValueError) as exc:
            self.error=str(exc)
            return
        self.error=''
        self.animate(path)
        if self.jump is not None:
            self.progress=self.jump
            self.running=False
            self.jump=None

    def seek(self,t):
        if self.path is None:self.optimize()
        if self.future is not None:self.jump=float(np.clip(t,0,1))
        elif self.path is not None:super().seek(t)

    def draw(self):
        if self.loading is not None and self.loading.done():
            job,self.loading=self.loading,None
            try:
                self.index=job.result()
            except Exception as exc:
                print(f"Semantic model unavailable: {exc}",flush=True)
                if self.task==2:self.error='Model unavailable. Check your connection and retry.'
            else:
                if self.task==2:self.open_advanced()
        if self.pending:self.preview()
        if self.future is not None and self.future.done():self.finish_search()
        moving=self.task==2 and self.layers[2] is not None and self.live.update(not self.interactive)
        super().draw()
        self.dirty=self.dirty or moving or self.future is not None or self.loading is not None

    def layout(self):
        super().layout()
        x,y=self.left-self.sidebar,self.top-11
        self.sx=x
        del self.controls['drawer'],self.controls['bowl']
        self.back=(self.edge-176,self.top-76,self.edge,self.top-38)
        self.advanced=(x+13,self.bottom+7,x+243,self.bottom+63)
        start=self.top-10
        h=min(210,(self.advanced[1]-start-36)//2)
        self.tiles=[(x+13,start+i*(h+14),x+243,start+i*(h+14)+h) for i in range(2)]
        self.inputs=[]
        self.sliders=[]
        self.remove=[]
        for i in range(len(self.texts)):
            a=y+i*88
            self.inputs.append((x+54,a,x+219,a+34))
            self.remove.append((x+220,a,x+248,a+34))
            self.sliders.append((x+22,a+42,x+188,a+66))
        self.add=(x+14,y+len(self.texts)*88,x+242,y+len(self.texts)*88+33)

    def inspect_surface(self):
        if self.cursor is None or self.task!=2 or self.response is None:return None
        x,y=self.cursor
        m=self.camera_matrix()
        target=np.array([2*(x-self.left)/self.size-1,1-2*(y-self.top)/self.size])
        d=self.index.points@m[:2,:3].T+(m[:2,3]-target)
        dist=np.einsum('ij,ij->i',d,d)
        candidates=np.flatnonzero((dist<(10/self.size)**2)&(self.index.part>=0))
        if not len(candidates):return None
        nearest=candidates[np.argmin(self.index.points[candidates]@m[2,:3])]
        return self.index.part[nearest]

    def vector_image(self,x,y,vector,color):
        u=self.ui
        z=np.tanh(vector.reshape(12,32)*15.)
        low=np.array([109,131,255])
        high=np.array(list(bytes.fromhex(color[1:])))
        pixels=abs(z[:,:,None])*np.where(z[:,:,None]>0,high,low)+[9,24,36]
        img=Image.fromarray(np.clip(pixels,0,255).astype('uint8'))
        u.im.paste(img.resize((round(224*u.r),round(56*u.r)),Image.Resampling.NEAREST),
                   (round(x*u.r),round(y*u.r)))

    def examples_panel(self):
        u,x,y=self.ui,self.sx,self.top
        u.text(x+16,y-49,'Examples',19,WHITE,True)
        u.text(x+16,y-26,'Select a task to run it.',12,MUTED)
        for i,box in enumerate(self.tiles):
            a,b,c,d=box
            active=i==self.task
            col=MINT if active else MUTED
            u.rect(box,'#103337' if active else '#122B43',10,MINT if active else '#35516B')
            pad=3
            w,h=round((c-a-2*pad)*u.r),round((d-b-54)*u.r)
            key=(i,w,h)
            if key not in self.thumbs:
                if len(self.thumbs)>5:self.thumbs.clear()
                im=ImageOps.fit(self.cards[i],(w,h),Image.Resampling.LANCZOS)
                matte=Image.new('L',(w,h))
                ImageDraw.Draw(matte).rounded_rectangle((0,0,w-1,h-1),round(7*u.r),fill=255)
                im.putalpha(matte)
                self.thumbs[key]=im
            u.im.alpha_composite(self.thumbs[key],(round((a+pad)*u.r),round((b+pad)*u.r)))
            u.rect((a+10,b+10,a+43,b+33),'#071728EB',6)
            u.text(a+26.5,b+21.5,f'{i+1:02}',12,WHITE,True,'mm')
            u.text(a+13,d-25,('Middle drawer','Bowl on plate')[i],14,col if active else WHITE,True)
            cx,cy=c-24,d-25
            u.dot((cx,cy),11,MINT if active else '#264861')
            u.pen.polygon([((cx+dx)*u.r,(cy+dy)*u.r) for dx,dy in ((-3,-5),(5,0),(-3,5))],
                          fill='#07312F' if active else WHITE)
        a,b,c,d=self.advanced
        u.line([(a,b-9),(c,b-9)],'#284156',1)
        for j in range(3):
            yy=b+20+7*j
            u.line([(a+6,yy),(a+24,yy)],MUTED,1.5)
            u.dot((a+(11 if j!=1 else 19),yy),2.2,MUTED)
        u.text(a+36,b+17,'Advanced',13,WHITE,True)
        u.text(a+36,b+38,'Custom semantic query',12,MUTED)
        u.line([(c-14,b+22),(c-9,b+27),(c-14,b+32)],MUTED,2)

    def controls_layer(self,mask):
        super().controls_layer(mask)
        u,x,y=self.ui,self.sx,self.top
        u.rect((x,y-76,x+256,self.bottom+78),'#0C1E32',12,'#29415A')
        if self.task!=2:
            self.examples_panel()
            return
        a,b,c,d=self.back
        u.rect(self.back,'#112941',8,'#31516B')
        u.text((a+c)/2,(b+d)/2,'←  Back to examples',13,WHITE,True,'mm')
        u.text(x+15,y-50,'Custom query',18,WHITE,True)
        if self.index is None:
            u.text(x+16,y,'Loading text encoder…' if self.loading else 'Model unavailable',14,MUTED)
            if not self.loading:
                u.rect(self.add,'#112941',7,'#31516B')
                u.text(x+128,self.add[1]+16,'Retry',13,WHITE,True,'mm')
            return
        u.text(x+15,y-27,'Live text  /  Relative weights',12,MUTED)
        display_pct=np.floor(self.weights).astype(int)
        diff=100-display_pct.sum()
        if diff>0:display_pct[np.argsort(display_pct-self.weights)[:diff]]+=1
        for i,s in enumerate(self.texts):
            col=COLORS[i]
            a,b,c,d=self.inputs[i]
            u.text(x+31,b+17,f'{i+1:02d}',13,col,True,'mm')
            u.rect((a,b,c,d),'#061526',6,col if self.focus==i else '#2B445E')
            u.dot((a+12,b+17),4,col)
            is_focus=self.focus==i
            if is_focus and self.selected:
                u.rect((a+22,b+6,c-5,b+28),'#29486C',3)
            display=s or 'Type a target'
            if is_focus and not self.selected:display+='│'
            fs=13
            while fs>11 and font(round(fs*u.r),False).getlength(display)>u.r*(c-a-30):fs-=1
            ft=font(round(fs*u.r),False)
            if ft.getlength(display)>u.r*(c-a-30):
                if is_focus:
                    while ft.getlength(display)>u.r*(c-a-30):display=display[1:]
                else:
                    while ft.getlength(display+'…')>u.r*(c-a-30):display=display[:-1]
                    display+='…' 
            u.text(a+24,b+17,display,fs,WHITE if s else MUTED)
            if len(self.texts)>1:u.text(x+234,b+17,'×',20,MUTED,False,'mm')
            a,b,c,d=self.sliders[i]
            h=(b+d)/2
            t=a+(c-a)*(self.weights[i]/100.)
            u.line([(a,h),(c,h)],'#2A435A',4)
            u.line([(a,h),(t,h)],col,4)
            u.dot((t,h),5.5,col)
            pct=display_pct[i]/100
            u.text(x+239,h,f'{pct:.0%}',13,col,True,'rm')
        if len(self.texts)<4:
            a,b,c,d=self.add
            u.rect(self.add,'#112941',7,'#31516B')
            u.text((a+c)/2,(b+d)/2,'+   Add target',13,WHITE,True,'mm')
        r=self.response
        h=self.add[3]+23 if len(self.texts)<4 else self.add[1]+9
        if r is not None and self.task==2 and h+20<self.bottom:
            if (self.focus is not None and r.weights[self.focus]) or len(r.weights)==1:
                i=self.focus or 0
                scores=r.cosines[i]
                tag=f'Q{i+1}'
                title=f'Text vector  {i+1:02d}'
                vector=r.vectors[i]
                c=COLORS[i]
            else:
                scores=r.scores
                tag='Mix'
                title='Mixed vector'
                vector=r.weights@r.vectors
                c=MINT
            hovered=self.inspect_surface()
            j=hovered if hovered is not None else int(scores.argmax())
            if hovered is not None:
                px,py=self.cursor
                bx=min(px+14,self.left+self.size-125)
                by=max(self.top+6,py-42)
                u.rect((bx,by,bx+116,by+32),'#061526F4',6,'#46637C')
                u.text(bx+10,by+16,f'{tag}  ·  {scores[j]:.3f}',13,c,True)
                u.dot((px,py),4,WHITE)
                u.dot((px,py),2,c)
            if h+181<self.bottom:
                u.text(x+16,h,title,12,WHITE,True)
                u.text(x+240,h,'384 dimensions',11,MUTED,False,'rm')
                self.vector_image(x+16,h+14,vector,c)
                h+=95
            if h+180<self.bottom:
                u.text(x+16,h,'Surface vector',12,WHITE,True)
                u.text(x+240,h,'Under cursor' if hovered is not None else 'Peak score',11,MUTED,False,'rm')
                self.vector_image(x+16,h+14,self.index.features[j],c)
                h+=95
            if h+72<self.bottom:
                u.text(x+16,h,'Dot product',12,WHITE,True)
                u.text(x+240,h,f'q · f    {scores[j]:.3f}',12,c,True,'rm')
                axis=h+58
                u.line([(x+16,axis),(x+240,axis)],'#365069',1.)
                for k,value in enumerate(scores):
                    xx=x+16+224*(k+.5)/len(r.mass)
                    u.line([(xx,axis),(xx,axis-44*value)],WHITE if k==j else c,2.5 if k==j else 1.)
                if h+105<self.bottom:u.text(x+16,h+79,f'{len(r.scores)} region vectors',12,MUTED)
                if h+145<self.bottom:
                    label=str(self.index.descriptions[j])
                    u.text(x+16,h+108,'Indexed description',11,MUTED)
                    for n,line in enumerate(wrap(label,29)):
                        if h+130+17*n<self.bottom+20:u.text(x+16,h+130+17*n,line,12,WHITE)

    def down(self,x,y):
        self.dirty=True
        self.cursor=None
        self.selected=False
        self.focus=None
        if self.task!=2:
            for i,box in enumerate(self.tiles):
                if inside(box,x,y):
                    self.optimize(i)
                    return
            if inside(self.advanced,x,y):
                self.open_advanced()
                return
            return super().down(x,y)
        if inside(self.back,x,y):
            self.optimize(self.last_example)
            return
        if self.index is None:
            if not self.loading and inside(self.add,x,y):self.open_advanced()
            return
        for i,box in enumerate(self.inputs):
            if inside(box,x,y):
                self.focus=i
                self.selected=True
                return
            if len(self.texts)>1 and inside(self.remove[i],x,y):
                self.weights.pop(i)
                self.weights=([100*v/sum(self.weights) for v in self.weights] if sum(self.weights)
                              else [100/len(self.weights)]*len(self.weights))
                self.texts.pop(i)
                self.changed()
                self.layout()
                return
            if len(self.texts)>1 and inside(self.sliders[i],x,y):
                self.drag=('weight',i,self.weights.copy())
                self.mouse(x,y)
                return
        if len(self.texts)<4 and inside(self.add,x,y):
            self.focus=len(self.texts)
            self.texts.append('')
            share=100/len(self.texts)
            self.weights=[v*(100-share)/100 for v in self.weights]+[share]
            self.changed()
            self.layout()
            return
        super().down(x,y)

    def mouse(self,x,y):
        old=self.cursor
        self.cursor=(x,y) if self.task==2 and not self.drag and self.left<x<self.left+self.size and self.top<y<self.bottom else None
        if self.cursor is not None or old is not None:self.dirty=True
        if self.drag and self.drag[0]=='weight':
            i=self.drag[1]
            a,_,b,_=self.sliders[i]
            share=float(np.clip((x-a)/(b-a),0,1))*100
            base=self.drag[2]
            other=sum(base)-base[i]
            self.weights=[share if j==i else (100-share)*(v/other if other>1e-8 else 1/(len(base)-1))
                          for j,v in enumerate(base)]
            self.changed()
        else:super().mouse(x,y)

    def release(self):
        self.drag=None

    def insert(self,text):
        i=self.focus
        if i is None:return
        if not text.isascii() or not text.isprintable():
            self.error='The text encoder expects English input.'
            self.dirty=True
            return
        self.texts[i]=(('' if self.selected else self.texts[i])+text)[:128]
        self.selected=False
        self.changed()

    def keyboard(self,key,mods):
        if self.focus is None:
            if key==glfw.KEY_ESCAPE and self.task==2:
                self.optimize(self.last_example)
                return
            self.key(key)
            return
        i=self.focus
        if key==glfw.KEY_ESCAPE:self.focus=None
        elif key in (glfw.KEY_ENTER,glfw.KEY_KP_ENTER):self.optimize()
        elif key==glfw.KEY_TAB:
            self.focus=(i+1)%len(self.texts)
            self.selected=True
        elif key in (glfw.KEY_BACKSPACE,glfw.KEY_DELETE):
            self.texts[i]='' if self.selected else self.texts[i][:-1]
            self.selected=False
            self.changed()
        elif mods & (glfw.MOD_CONTROL|glfw.MOD_SUPER):
            if key==glfw.KEY_A:self.selected=True
            if key==glfw.KEY_V:
                data=glfw.get_clipboard_string(self.win)
                if data:self.insert(data.decode('utf8').strip().replace('\n',' '))
        self.dirty=True

    def begin_loop(self):
        self.interactive=True
        if self.running:self.started=monotonic()
        def click(win,button,action,mods):
            if action==glfw.PRESS:self.down(*glfw.get_cursor_pos(win))
            else:self.release()
        glfw.set_mouse_button_callback(self.win,click)
        glfw.set_char_callback(self.win,lambda win,c:self.insert(chr(c)))
        glfw.set_key_callback(self.win,lambda win,k,s,a,m:self.keyboard(k,m) if a!=glfw.RELEASE else None)
