# build.py — Genera el repo dalvia-pop-3d listo para GitHub
import numpy as np, os, math, zipfile

OUT = 'dalvia-pop-3d'
os.makedirs(f'{OUT}/models', exist_ok=True)
os.makedirs(f'{OUT}/previews', exist_ok=True)

# ---------- utilidades de malla ----------
def lathe(profile, seg=64):
    V, F = [], []
    for i in range(seg):
        a = 2*math.pi*i/seg
        for (r, y) in profile:
            V.append((r*math.cos(a), y, r*math.sin(a)))
    n = len(profile)
    for i in range(seg):
        j = (i+1) % seg
        for k in range(n-1):
            a, b = i*n+k, j*n+k
            F.append((a, b, b+1)); F.append((a, b+1, a+1))
    return np.array(V, float), np.array(F, int)

def cylinder(r, h, y0=0.0, seg=48):
    return lathe([(r, y0), (r, y0+h)], seg)

def uv_sphere(r, c=(0,0,0), rings=20, seg=32):
    V, F = [], []
    for i in range(rings+1):
        phi = math.pi*i/rings
        for j in range(seg):
            th = 2*math.pi*j/seg
            V.append((c[0]+r*math.sin(phi)*math.cos(th), c[1]+r*math.cos(phi),
                      c[2]+r*math.sin(phi)*math.sin(th)))
    for i in range(rings):
        for j in range(seg):
            a=i*seg+j; b=i*seg+(j+1)%seg; c2=(i+1)*seg+(j+1)%seg; d=(i+1)*seg+j
            F.append((a,b,c2)); F.append((a,c2,d))
    return np.array(V,float), np.array(F,int)

def torus(R, r, c=(0,0,0), seg=48, tseg=20, arc=None):
    V, F = [], []
    a0, a1 = (0, 2*math.pi) if arc is None else arc
    for i in range(seg+1):
        u = a0 + (a1-a0)*i/seg
        for j in range(tseg):
            v = 2*math.pi*j/tseg
            rr = R + r*math.cos(v)
            V.append((c[0]+rr*math.cos(u), c[1]+r*math.sin(v), c[2]+rr*math.sin(u)))
    for i in range(seg):
        for j in range(tseg):
            a=i*tseg+j; b=i*tseg+(j+1)%tseg; c2=(i+1)*tseg+(j+1)%tseg; d=(i+1)*tseg+j
            F.append((a,b,c2)); F.append((a,c2,d))
    return np.array(V,float), np.array(F,int)

def box(sx, sy, sz, c=(0,0,0)):
    x,y,z = sx/2, sy/2, sz/2
    V = np.array([( x, y, z),( x, y,-z),( x,-y, z),( x,-y,-z),
                  (-x, y, z),(-x, y,-z),(-x,-y, z),(-x,-y,-z)],float)+np.array(c)
    F = np.array([(0,2,3),(0,3,1),(4,5,7),(4,7,6),(0,1,5),(0,5,4),
                  (2,6,7),(2,7,3),(0,4,6),(0,6,2),(1,3,7),(1,7,5)],int)
    return V, F

def xform(V, rot=None, t=(0,0,0), s=1.0):
    V = V.copy()
    if s != 1.0 and not np.isscalar(s): V *= np.array(s)
    elif s != 1.0: V *= s
    if rot:
        for axis, ang in ((0,rot[0]),(1,rot[1]),(2,rot[2])):
            if ang:
                a = math.radians(ang); c,sn = math.cos(a), math.sin(a)
                if axis==0: V = V@np.array([[1,0,0],[0,c,-sn],[0,sn,c]])
                if axis==1: V = V@np.array([[c,0,sn],[0,1,0],[-sn,0,c]])
                if axis==2: V = V@np.array([[c,-sn,0],[sn,c,0],[0,0,1]])
    return V + np.array(t)

def cat(meshes):
    Vs, Fs = [], []; off = 0
    for V, F in meshes:
        Vs.append(V); Fs.append(F+off); off += len(V)
    return np.vstack(Vs), np.vstack(Fs)

def mug_handle(R, yc, tube=0.55, side=1, seg=36, tseg=12):
    """Asa en 'C': diámetro vertical, abultada hacia afuera en ±x."""
    Rh = R*0.55; bx = side*(R + tube*0.4)
    V, F = [], []
    for i in range(seg+1):
        u = math.pi*i/seg
        cx = bx + side*Rh*math.sin(u); cy = yc + Rh*math.cos(u)
        n = (side*math.sin(u), math.cos(u), 0.0)
        for j in range(tseg):
            v = 2*math.pi*j/tseg; cv, sv = math.cos(v), math.sin(v)
            V.append((cx + tube*cv*n[0], cy + tube*cv*n[1], tube*sv))
    for i in range(seg):
        for j in range(tseg):
            a=i*tseg+j; b=i*tseg+(j+1)%tseg; c=(i+1)*tseg+(j+1)%tseg; d=(i+1)*tseg+j
            F.append((a,b,c)); F.append((a,c,d))
    return np.array(V,float), np.array(F,int)

def swirl_cream(x, z, base_y, n=5):
    parts, y = [], base_y
    for i in range(n):
        r = 3.2*(1 - i/(n+0.5))
        V, F = uv_sphere(r, (x, y + r*0.55, z), rings=16, seg=28)
        parts.append((V, F)); y += r*0.9
    return cat(parts)

# ---------- los 6 modelos (variables 100% locales) ----------
def build_frappe():
    mats = {'glass':((0.92,0.95,0.97),0.30),'coffee':((0.42,0.25,0.13),1.0),
            'cream':((0.98,0.96,0.90),1.0),'straw':((0.10,0.08,0.09),1.0),
            'bean':((0.23,0.12,0.06),1.0)}
    Vcup,Fcup = lathe([(3.0,0.0),(3.2,0.3),(3.6,6.0),(4.5,14.0),(4.55,14.3),(4.3,14.3),(3.55,6.0),(3.0,0.45)])
    Vliq,Fliq = lathe([(3.0,0.45),(3.5,6.0),(4.25,13.6)])
    Vs,Fs = xform(cylinder(0.45,9)[0], rot=(16,0,-14), t=(2.0,12.8,0.5)), cylinder(0.45,9)[1]
    Vsw,Fsw = swirl_cream(0,0,13.6)
    beans=[]
    for i,(bx,bz) in enumerate([(-2.2,1.0),(2.0,-1.2),(0.3,2.2),(-0.8,-2.1),(2.6,0.8)]):
        Vb,Fb = uv_sphere(0.55, rings=10, seg=14)
        beans.append((xform(Vb, rot=(35,20*i,0), s=(1.0,0.65,0.8), t=(bx,17.2+0.3*math.sin(i),bz)), Fb))
    Vbn,Fbn = cat(beans)
    return mats,[('cup',Vcup,Fcup,'glass'),('liquid',Vliq,Fliq,'coffee'),
                 ('swirl',Vsw,Fsw,'cream'),('straw',Vs,Fs,'straw'),('beans',Vbn,Fbn,'bean')]

def build_aloe():
    mats = {'glass':((0.90,0.94,0.92),0.30),'juice':((0.85,0.78,0.25),1.0),
            'ice':((0.94,0.98,1.0),0.8),'straw':((0.35,0.72,0.25),1.0),
            'handle':((0.88,0.92,0.90),0.35)}
    Vcup,Fcup = lathe([(3.2,0.0),(3.4,0.4),(3.9,3.0),(4.1,7.0),(4.1,13.0),(4.35,13.6),(4.4,13.8),
                       (4.15,13.8),(3.85,13.0),(3.85,7.0),(3.65,3.0),(3.15,0.45)])
    Vliq,Fliq = lathe([(3.15,0.5),(3.6,3.0),(3.8,7.0),(3.8,12.2)])
    ice=[]
    for i in range(6):
        a=i*1.1; rr=1.5+0.9*(i%2)
        Vi,Fi = box(2.1,1.9,2.1)
        ice.append((xform(Vi, rot=(20*i,35*i,10*i), t=(rr*math.cos(a),4.2+i*1.45,rr*math.sin(a))), Fi))
    Vic,Fic = cat(ice)
    Vs,Fs = xform(cylinder(0.42,7.5)[0], rot=(12,0,15), t=(-1.4,10.0,0)), cylinder(0.42,7.5)[1]
    Vh,Fh = mug_handle(4.1,7.0,0.55,side=1)
    return mats,[('cup',Vcup,Fcup,'glass'),('juice',Vliq,Fliq,'juice'),('ice',Vic,Fic,'ice'),
                 ('straw',Vs,Fs,'straw'),('handle',Vh,Fh,'handle')]

def build_malteada():
    mats = {'glass':((0.94,0.94,0.96),0.30),'shake':((0.96,0.93,0.82),1.0),
            'choc':((0.30,0.15,0.08),1.0),'base':((0.92,0.93,0.95),0.4)}
    Vfoot,Ffoot = lathe([(0.1,0.0),(3.6,0.0),(3.7,0.5),(2.0,0.9),(0.9,1.2)])
    Vstem,Fstem = lathe([(0.7,1.0),(0.8,1.0),(0.8,3.6),(0.7,3.6)])
    Vbowl,Fbowl = lathe([(1.4,3.4),(2.2,3.8),(3.4,5.2),(4.1,7.0),(4.35,8.4),(4.4,9.4),(4.2,9.4),
                         (4.0,8.5),(3.85,7.2),(3.1,5.4),(2.0,4.0),(1.3,3.7)])
    Vshk,Fshk = lathe([(1.5,3.8),(2.3,4.2),(3.3,5.5),(3.9,7.2),(4.0,8.8)])
    Vsw,Fsw = swirl_cream(0,0,8.6,n=6)
    driz=[]
    for R,y,r in [(3.3,8.5,0.28),(2.5,9.9,0.24),(1.6,11.3,0.2)]:
        Vd,Fd = torus(R,r,c=(0,y,0),seg=40,tseg=10); driz.append((Vd,Fd))
    Vdr,Fdr = cat(driz); Vg,Fg = cat([(Vfoot,Ffoot),(Vstem,Fstem)])
    return mats,[('glass',Vg,Fg,'base'),('bowl',Vbowl,Fbowl,'glass'),('shake',Vshk,Fshk,'shake'),
                 ('swirl',Vsw,Fsw,'shake'),('drizzle',Vdr,Fdr,'choc')]

def build_ganoderma():
    mats = {'glass':((0.93,0.90,0.86),0.30),'coffee':((0.16,0.09,0.05),1.0),
            'crema':((0.55,0.36,0.20),1.0),'shroom':((0.55,0.20,0.12),1.0),
            'steam':((0.95,0.95,0.95),0.35)}
    Vcup,Fcup = lathe([(3.4,0.0),(3.5,0.3),(3.9,2.0),(4.2,4.5),(4.3,6.4),(4.35,7.0),
                       (4.1,7.0),(3.9,4.5),(3.6,2.0),(3.3,0.35)])
    Vliq,Fliq = lathe([(3.35,0.35),(3.6,2.0),(3.9,4.5),(4.05,6.3)])
    Vcr,Fcr = lathe([(3.9,4.5),(4.02,6.25),(0.0,6.28)])
    Vh,Fh = mug_handle(4.3,3.6,0.5,side=1)
    shrooms=[]
    for k,(sx,sz,rz) in enumerate([(-5.3,2.5,6),(5.5,-1.5,-5),(-4.7,-2.9,-15)]):
        Vs2,Fs2 = cylinder(1.8,0.45)
        shrooms.append((xform(Vs2, rot=(5,0,rz), t=(sx,0.4+0.16*k,sz)), Fs2))
    Vsh,Fsh = cat(shrooms)
    steam=[]
    for i,sx in enumerate([-1.2,0.4,1.6]):
        Vst,Fst = torus(0.9,0.16,seg=30,tseg=8,arc=(0,math.pi*1.2))
        steam.append((xform(Vst, rot=(0,0,90*(i%2)), t=(sx,8.2+i*1.3,0)), Fst))
    Vst,Fst = cat(steam)
    return mats,[('cup',Vcup,Fcup,'glass'),('coffee',Vliq,Fliq,'coffee'),('crema',Vcr,Fcr,'crema'),
                 ('handle',Vh,Fh,'glass'),('shrooms',Vsh,Fsh,'shroom'),('steam',Vst,Fst,'steam')]

def build_cremoso():
    mats = {'glass':((0.94,0.92,0.88),0.30),'coffee':((0.45,0.28,0.14),1.0),
            'foam':((0.97,0.94,0.86),1.0)}
    Vcup,Fcup = lathe([(4.2,0.0),(4.4,0.4),(4.7,2.5),(4.9,5.0),(5.0,7.5),(5.05,8.6),(5.0,9.0),
                       (4.75,9.0),(4.6,7.5),(4.5,5.0),(4.3,2.5),(4.05,0.4)])
    Vliq,Fliq = lathe([(4.05,0.4),(4.3,2.5),(4.5,5.0),(4.6,7.5),(4.65,8.0)])
    Vfo,Ffo = lathe([(4.62,7.9),(4.70,8.55),(4.52,9.05),(4.30,9.15),(0.0,9.12)])
    Vpo,Fpo = uv_sphere(0.85, rings=12, seg=20)
    Vpo = xform(Vpo, s=(1,0.5,1), t=(0,9.35,0))
    Vh,Fh = mug_handle(4.9,4.5,0.6,side=-1)
    return mats,[('cup',Vcup,Fcup,'glass'),('coffee',Vliq,Fliq,'coffee'),('foam',Vfo,Ffo,'foam'),
                 ('peak',Vpo,Fpo,'foam'),('handle',Vh,Fh,'glass')]

def build_espirulina():
    mats = {'glass':((0.92,0.96,0.92),0.30),'smooth':((0.75,0.92,0.70),1.0),
            'juice':((0.15,0.45,0.18),1.0),'straw':((0.20,0.70,0.35),1.0),
            'choc':((0.30,0.15,0.08),1.0),'powder':((0.10,0.40,0.15),1.0),
            'grain':((0.78,0.62,0.35),1.0)}
    Vtall,Ftall = lathe([(2.9,0.0),(3.1,0.3),(3.5,5.0),(4.2,12.5),(4.3,13.6),(4.05,13.6),
                         (3.4,5.0),(3.0,0.45)])
    Vsmt,Fsmt = lathe([(3.0,0.45),(3.4,5.0),(4.0,12.8)])
    Vsw,Fsw = swirl_cream(0,0,13.0)
    driz=[]
    for R,y,r in [(2.9,13.2,0.22),(1.9,14.6,0.18)]:
        Vd,Fd = torus(R,r,c=(0,y,0),seg=36,tseg=8); driz.append((Vd,Fd))
    Vdr,Fdr = cat(driz)
    Vside,Fside = lathe([(2.6,0.0),(2.7,0.3),(3.1,3.5),(3.3,6.5),(3.35,7.0),(3.1,7.0),(2.9,3.5),(2.55,0.4)])
    Vjui,Fjui = lathe([(2.55,0.4),(2.9,3.5),(3.05,6.6)])
    Vju,Fju = lathe([(2.9,3.5),(3.02,6.55),(0.0,6.58)])
    Vs,Fs = xform(cylinder(0.4,6.5)[0], rot=(12,0,12), t=(-1.0,9.5,0)), cylinder(0.4,6.5)[1]
    Vpw,Fpw = uv_sphere(1.6, rings=10, seg=16); Vpw = xform(Vpw, s=(1,0.5,1), t=(5.8,0.8,2.2))
    Vg2,Fg2 = uv_sphere(0.5, rings=8, seg=12); Vg2 = xform(Vg2, s=(1,0.55,0.8), t=(6.6,0.6,-0.5))
    sh = lambda V: xform(V, t=(6.5,0,0.5))
    return mats,[('tallcup',Vtall,Ftall,'glass'),('smoothie',Vsmt,Fsmt,'smooth'),
                 ('swirl',Vsw,Fsw,'smooth'),('drizzle',Vdr,Fdr,'choc'),
                 ('sidecup',sh(Vside),Fside,'glass'),('juice',sh(Vjui),Fjui,'juice'),
                 ('jsurface',sh(Vju),Fju,'juice'),('straw',sh(Vs),Fs,'straw'),
                 ('powder',Vpw,Fpw,'powder'),('grain',Vg2,Fg2,'grain')]

# ---------- exportador OBJ + MTL ----------
def export_obj(name, mats, parts):
    with open(f'{OUT}/models/{name}.mtl','w') as m:
        for mn,(c,a) in mats.items():
            m.write(f'newmtl {mn}\nKd {c[0]:.3f} {c[1]:.3f} {c[2]:.3f}\n'
                    f'Ka 0.05 0.05 0.05\nKs 0.3 0.3 0.3\nNs 32\nd {a:.2f}\n\n')
    with open(f'{OUT}/models/{name}.obj','w') as f:
        f.write(f'mtllib {name}.mtl\n# Dalvia Pop Express — {name}\n')
        voff = 1
        for pname,V,F,mn in parts:
            f.write(f'o {pname}\nusemtl {mn}\n')
            for v in V: f.write(f'v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}\n')
            for fc in F: f.write(f'f {fc[0]+voff} {fc[1]+voff} {fc[2]+voff}\n')
            voff += len(V)

# ---------- README, .gitignore e index.html ----------
README = """# Dalvia Pop Express — Vasos 3D

Seis modelos 3D de las bebidas insignia de **Dalvia Pop Express**, en formato
OBJ + MTL (abrible en Blender, MeshLab, Windows 3D Viewer y web).

| Modelo | Archivo | Descripción |
|---|---|---|
| Frappé 3 en 1 | `models/frappe-3-en-1.obj` | Café + leche + ganoderma, crema batida y granos |
| Aloe Vera | `models/aloe-vera.obj` | Jugo natural con hielos y pajita verde |
| Malteada | `models/malteada.obj` | Copa de pedestal, café y ganoderma, drizzle de chocolate |
| Café con Ganoderma | `models/cafe-ganoderma.obj` | Taza de vidrio, reishi en rodajas y vapor |
| Café Cremoso | `models/cafe-cremoso.obj` | Doble pared, capa de espuma cremosa |
| Espirulina Multicereal | `models/espirulina.obj` | Smoothie verde + vaso de jugo, cereales y espirulina |

## Ver en 3D (web)
```bash
python -m http.server 8000
# abre http://localhost:8000
