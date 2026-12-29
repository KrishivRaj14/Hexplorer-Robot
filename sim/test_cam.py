"""cam_solid.py on made-up depth pictures: floors of all kinds, camera heights and leans."""
import sys, os, math, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["HOME"]="/tmp/camhome"; os.makedirs("/tmp/camhome",exist_ok=True)
import cam_solid as cs, wander
U,V=np.meshgrid((np.arange(640)-320)/337.,(np.arange(480)-240)/337.)
def render(rng,h,pitch,roll,boxes,floor):
    p=math.radians(pitch); q=cs.plane(h,pitch,roll); iz=q[0]*V+q[1]+q[2]*U
    z=np.where(iz>.1,1/np.maximum(iz,.1),0.); fl=z>0
    dy,dz=V*math.cos(p)+math.sin(p),math.cos(p)-V*math.sin(p)       # ray: down, ahead (level frame), side = -U
    near=np.where(fl,z,99.); isf=fl.copy()
    for x0,x1,y0,y1,top in boxes:                                   # ahead x0..x1, left y0..y1, height top
        for t,cond in ((x0/np.maximum(dz,1e-3),"f"),((h-top)/np.where(np.abs(dy)<1e-6,1e-6,dy),"t"),(-y0/np.where(np.abs(U)<1e-6,1e-6,U),"s"),(-y1/np.where(np.abs(U)<1e-6,1e-6,U),"s")):
            X,Y,Z=t*dz,-t*U,h-t*dy
            hit=(t>0)&(X>=x0-1e-4)&(X<=x1+1e-4)&(Y>=y0-1e-4)&(Y<=y1+1e-4)&(Z>=-1e-3)&(Z<=top+1e-3)&(t<near)
            near=np.where(hit,t,near); isf&=~hit
    z=np.where(near<90,near,0.); z=z+rng.normal(0,1,z.shape)*.004*z*z
    if floor=="matt": drop=rng.random(z.shape)<.05
    if floor=="shiny":                                              # far floor gone, patches gone, reflections (deeper), loose dots
        drop=isf&((z>rng.uniform(.6,.9))|(np.sin(U*9+rng.uniform(0,6))+np.sin(V*23)>1.1))
        ref=isf&(rng.random(z.shape)<.25)&(z>.7); z=np.where(ref,z*rng.uniform(1.3,2.2,z.shape),z); drop&=~ref
    if floor=="mirror":
        drop=isf&(rng.random(z.shape)<.97)
    dots=isf&(rng.random(z.shape)<(.01 if floor!="matt" else .002)); z=np.where(dots,rng.uniform(.5,2.5,z.shape),z)
    if floor!="matt":                                               # some patches of nonsense
        for _ in range(3):
            a,b=rng.integers(150,300),rng.integers(20,600); z[a:a+5,b:b+5]=rng.uniform(.5,1.)
    z[drop&~dots]=0
    return np.clip(z*1000,0,65535).astype(np.uint16)
A=[math.atan((320-(20+(i+.5)*75))/337) for i in range(8)]
def want(boxes):
    return [min([x0 for x0,x1,y0,y1,t in boxes if y0<x0*math.tan(a)<y1],default=None) for a in A]
import tempfile
scenes={"empty":[],"box 15 cm, 0.7 m":[(.7,1.,-.15,.15,.15)],"box 10 cm, 0.8 m":[(.8,1.1,-.2,.2,.10)],"foot + leg 0.7 m":[(.7,.95,.05,.17,.09),(.82,.95,.05,.17,1.)],
 "pallet 14 cm, 0.9 m":[(.9,2.,-.6,.6,.14)],"thin post 6 cm, 0.8 m":[(.8,.86,-.03,.03,1.)],"wall 1 m":[(1.,1.1,-3,3,2.)],"person 1.2 m":[(1.2,1.4,0,.3,1.7)]}
bad=0; ms=[]; saved=[]
for floor in ("matt","shiny","mirror"):
    for name,B in scenes.items():
        miss=false=old=n=0
        for seed in range(6):
            rng=np.random.default_rng(seed); h=rng.uniform(.15,.35); base=rng.uniform(1,10)
            if os.path.exists(cs.FILE): os.remove(cs.FILE)
            s=cs.Solid()
            for k in range(6): s.look(render(rng,h,base+rng.normal(0,1),rng.normal(0,.7),[], "matt"))      # it has seen a normal floor before
            for k in range(9):
                d=render(rng,h+rng.normal(0,.004),base+rng.uniform(0,3)*(floor!="matt")+rng.normal(0,.8),rng.normal(0,.8),B,floor)
                t=time.time(); o=s.look(d); ms.append(time.time()-t)
                if k<3: continue
                n+=1; got=min([v for v in o[2:6] if v is not None],default=9.); x=min([b[0] for b in B],default=9.)
                miss+=x<1.1 and not abs(got-x)<.2; false+=got<min(x,1.05)-.12; w_=wander.cam_analyze(d)['c_front']; old+=w_ is not None and w_<min(x,1.05)-.12
        bad+=(miss>.1*n)+(false>.03*n)
        print(f"{floor:7s} {name:22s} missed {100*miss/n:3.0f}%   false alarm {100*false/n:3.0f}%   (old code: {100*old/n:3.0f}%)")
print("wrong:",bad," time per picture: %.0f ms"%(1000*np.mean(ms)))
