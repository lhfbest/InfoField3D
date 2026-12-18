"""Static scene and point rendering. The optimizer is independent of OpenGL."""
from io import BytesIO
from pathlib import Path

import glfw
import moderngl as gl
import numpy as np
from PIL import Image, ImageDraw
from field_grid import preview_grid, particles

ASSETS = Path(__file__).parent / "assets"


def window(width, height, visible=True):
    if not glfw.init():
        raise RuntimeError("A desktop display is required. Use --no-gui for numerical results.")
    for key, value in [(glfw.VISIBLE, visible), (glfw.CONTEXT_VERSION_MAJOR, 3),
                       (glfw.CONTEXT_VERSION_MINOR, 3), (glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE),
                       (glfw.OPENGL_FORWARD_COMPAT, True), (glfw.SAMPLES, 4)]:
        glfw.window_hint(key, value)
    win = glfw.create_window(width, height, "InfoField3D", None, None)
    if not win:
        raise RuntimeError("OpenGL 3.3 required for the viewer")
    glfw.make_context_current(win)
    glfw.swap_interval(1)
    return win


def unit(v):
    return v / max(np.linalg.norm(v), 1e-10)


def look(eye, aim):
    forward = unit(aim-eye)
    # Transport the horizontal camera axis from overhead without a pole flip.
    right = np.array([0.,1.,0.]) - forward[1]*(forward-[0.,0.,1.])/(1.-forward[2])
    upright = np.cross(forward, [0.,0.,1.])
    t = np.clip((np.linalg.norm(upright)-.40)/.40,0.,1.)
    angle = np.arctan2(np.cross(right,upright)@forward, right@upright)*t*t*(3-2*t)
    right = right*np.cos(angle) + np.cross(forward,right)*np.sin(angle)
    return np.stack((right, np.cross(right, forward), -forward))


def world(eye, aim):
    view = np.eye(4)
    view[:3, :3] = look(eye, aim)
    view[:3, 3] = -view[:3, :3] @ eye
    return view


def matrix(uniform, a):
    uniform.write(a.T.astype("f").tobytes())


VERT = """#version 330
in vec3 pos, normal, color;
in vec2 uv;
in float layer;
uniform mat4 vp, light;
out vec3 N, P, tex, base, shadow;
void main() {
    gl_Position=vp*vec4(pos,1);
    N=normal; P=pos; tex=vec3(uv,layer); base=color;
    shadow=(light*vec4(pos,1)).xyz*.5+.5;
}"""
FRAG = """#version 330
in vec3 N, P, tex, base, shadow;
uniform vec3 eye;
uniform sampler2DArray maps;
uniform sampler2DShadow depth;
out vec4 rgb;
void main() {
    vec3 n=normalize(N), v=normalize(eye-P), l=normalize(vec3(.45,.6,1.8));
    if(dot(n,v)<0.) n=-n;
    vec3 albedo=base;
    if(tex.z>-.5) albedo*=texture(maps,tex).rgb;
    float shade=1.;
    if(all(lessThan(abs(shadow.xy-.5), vec2(.497)))){
        shade=0.;
        for(int i=-2;i<=2;i++) for(int j=-2;j<=2;j++)
            shade+=texture(depth,shadow+vec3(vec2(i,j)*.00054,-.0012))*.04;
    }
    float metal=float(tex.z<0. || abs(tex.z-13.)<.5 || abs(tex.z-19.)<.5);
    float highlight=pow(max(dot(n,normalize(v+l)),0.),40.)*shade;
    float rim=pow(1.-max(dot(n,v),0.),3.);
    float sun=max(dot(n,l),0.)*shade;
    vec3 ambient=vec3(.59,.63,.69)+.095*n.z+.08*max(dot(v,n),0.);
    vec3 lit=albedo*(ambient+vec3(.39,.35,.30)*sun);
    lit+=(.08+.12*metal)*highlight+(.018+.085*metal)*rim;
    rgb=vec4(lit,1);
}"""


class Studio:
    def __init__(self, ctx):
        self.ctx = ctx
        with np.load(ASSETS/"studio.npz") as a:
            vertices = np.vstack((a["xyz"], a["normal"]/32767., a["uv"]/8192.,
                                  a["color"]/255., a["layer"])).T
            vbo = ctx.buffer(vertices.astype("f").tobytes())
            idx = ctx.buffer(a["faces"].tobytes())
            layers = [int(k) for k in a.files if k.isdigit()]
            self.maps = ctx.texture_array((512, 512, max(layers)+1), 3)
            for i in layers:
                im = Image.open(BytesIO(a[str(i)])).resize((512,512),Image.Resampling.LANCZOS)
                self.maps.write(im.tobytes(), viewport=(0,0,i,512,512,1))
            self.maps.build_mipmaps()
        self.prog = ctx.program(vertex_shader=VERT, fragment_shader=FRAG)
        self.vao = ctx.vertex_array(self.prog, [(vbo, "3f 3f 2f 3f 1f",
                                    "pos","normal","uv","color","layer")], idx)
        light = world(np.array([.45,.6,2.8]), np.array([0.,0.,1.]))
        light[2,3] += 2.
        light = np.diag([.81,.81,-.33,1.]) @ light
        self.depth = ctx.depth_texture((2048,2048))
        self.depth.repeat_x = self.depth.repeat_y = False
        fb = ctx.framebuffer(depth_attachment=self.depth)
        shadow = ctx.program(vertex_shader="""#version 330
            in vec3 pos; uniform mat4 light;
            void main(){gl_Position=light*vec4(pos,1);}""", fragment_shader="""#version 330
            void main(){}""")
        matrix(shadow["light"],light)
        fb.use()
        ctx.enable_only(gl.DEPTH_TEST)
        fb.clear()
        ctx.vertex_array(shadow, [(vbo,"3f 36x","pos")],idx).render()
        matrix(self.prog["light"], light)
        self.prog["maps"].value, self.prog["depth"].value = 0, 1
        ctx.screen.use()
        fb.release()

    def draw(self, eye, aim, fov):
        f = 1./np.tan(np.radians(fov)/2)
        near, far = .012, 12.
        proj = np.array([[f,0,0,0],[0,f,0,0],[0,0,-(far+near)/(far-near),-2*far*near/(far-near)],
                         [0,0,-1,0]])
        matrix(self.prog["vp"], proj @ world(eye, aim))
        self.prog["eye"].value = tuple(eye)
        self.maps.use(0)
        self.depth.use(1)
        self.ctx.enable_only(gl.DEPTH_TEST)
        self.vao.render()


def field_points(query,bounds,ball,raw=None):
    grid = preview_grid(bounds)
    if raw is not None:
        raw=raw.reshape(grid.shape[:3])
    elif hasattr(query, "field"):
        from semantics import preview_scores
        raw = preview_scores(query.field,grid.reshape(-1,3)).reshape(grid.shape[:3])
    else:
        raw = np.array([query(x)[0] for x in grid.reshape(-1,3)]).reshape(grid.shape[:3])
    xyz, level = particles(grid, raw)
    palette = np.array([[20,59,137],[15,147,255],[21,242,226],[196,255,101],[255,173,50],[255,57,38]])
    rgb = np.array([np.interp(level,np.linspace(0,1,len(c)),c) for c in palette.T]).T
    legal = np.linalg.norm(xyz-ball[0],axis=1)>=ball[1]
    return np.column_stack((xyz,rgb/255.,.028+.94*level**1.35,legal))


class Points:
    def __init__(self, ctx):
        self.ctx = ctx
        self.prog = ctx.program(vertex_shader="""#version 330
        in vec3 pos, color; in float alpha, valid;
        uniform mat4 vp; uniform float size, mask, opacity; uniform int layer;
        out vec4 c;
        void main(){
            gl_Position=vp*vec4(pos,1.);
            gl_PointSize=size;
            c=vec4(color,alpha*opacity*mix(1.,valid,mask));
            if(layer==1)gl_PointSize *= .60+.60*sqrt(alpha);
            if(layer==2)c=vec4(.018,.056,.105,.40*smoothstep(.35,.88,alpha));
            if(layer>=2 && c.a<.0001)gl_Position=vec4(2.,2.,2.,1.);
            if(layer==3)gl_PointSize *= .65+.35*alpha;
        }""",fragment_shader="""#version 330
        in vec4 c; out vec4 frag;
        void main(){
            float r=length(gl_PointCoord-.5);
            frag=vec4(c.rgb,c.a*(1.-smoothstep(.27,.5,r)));
        }""")
        with np.load(ASSETS/"surface.npz") as cloud:
            p=cloud["xyz_mm"]/1000.
            b=np.where(p[:,2]<.91,.40,1.10)*(.60+.40*cloud['rgb'].mean(1)/255)
            self.base=self.make(np.column_stack((p, b[:,None]*[.60,.84,1.], np.ones((len(p),2)))))

    def make(self, vertices):
        return self.ctx.vertex_array(self.prog,[(self.ctx.buffer(vertices.astype("f").tobytes()),
                                              "3f 3f 1f 1f","pos","color","alpha","valid")])

    def task(self, p, w, field, colors=None):
        q=p[w>0]
        rgb=np.tile([1.,.38,.09],(len(q),1))
        rgb[:,1]+=.45*w[w>0]/w.max()
        if colors is not None:rgb=colors[w>0]
        return self.make(np.column_stack((q,rgb,np.ones((len(q),2))))),self.make(field)

    def draw(self, vp, layers, scale, heat, mask):
        self.ctx.enable_only(gl.BLEND|gl.PROGRAM_POINT_SIZE)
        self.ctx.blend_func=gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA
        matrix(self.prog['vp'],vp)
        draws=[(self.base,2.5,.88,0.,0)]
        if layers is not None:
            # Composite the volume last so dense surface points cannot erase it.
            draws.extend([(layers[0],10.,1.,0.,2),
                          (layers[0],6.,1.,0.,3),
                          (layers[1],4.95,heat,mask,1)])
        for vao,size,opacity,cut,layer in draws:
            self.prog["layer"].value=layer
            if opacity<=0:continue
            self.prog['mask'].value=cut
            self.prog['size'].value=max(1.2,size*scale)
            self.prog['opacity'].value=opacity
            vao.render(gl.POINTS)
