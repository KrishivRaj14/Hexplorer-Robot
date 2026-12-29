"""Simulator with walls that block the view. usage: sim_ray.py SCRIPT WORLD START MINUTES [picture] [seed]"""
import sys, math, types, io, contextlib, signal, importlib.util, os
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
F=os.path.abspath(sys.argv[1]); EXP=os.path.basename(F).startswith(("explore","roam"))
sp=importlib.util.spec_from_file_location("mod",F); mod=importlib.util.module_from_spec(sp); sys.modules["mod"]=mod; sp.loader.exec_module(mod)
w=mod.w if EXP else mod
def box(a,b,c,d): return [(a,b,c,b),(c,b,c,d),(c,d,a,d),(a,d,a,b)]
def house(furn):
    s=[(0,0,0,1.6),(10,0,10,1.6),(0,1.6,1.5,1.6),(2.5,1.6,5,1.6),(6,1.6,8,1.6),(9,1.6,10,1.6),(0,1.6,0,5.1),(0,5.1,10,5.1),
       (10,1.6,10,5.1),(3.4,1.6,3.4,5.1),(6.8,1.6,6.8,5.1),(0,0,4,0),(5,0,10,0),(0,0,0,-3.5),(0,-3.5,10,-3.5),(10,-3.5,10,0)]
    if furn: s+=box(0.05,3.9,2.0,5.0)+box(4.2,3.2,5.2,3.9)+box(8.6,4.2,9.9,5.0)+box(1.0,-3.4,3.0,-2.5)+box(6.5,-2.2,7.7,-1.4)
    return s
def ware():
    s=box(0,0,20,12)
    for y in (2.5,6.0,9.5): s+=box(3,y-.5,9,y+.5)+box(11,y-.5,17,y+.5)
    return s+box(18.2,4,19,4.8)+box(1,8,1.8,8.6)
WORLDS=dict(house=(house(False),[(1,.8,0),(9,.8,math.pi),(5,3.5,-1.57),(4.5,-2,1.57)],[]),
            furn=(house(True),[(1,.8,0),(9,.8,math.pi),(5,2.4,-1.57),(4.5,-2,1.57)],[]),
            low=(house(True),[(1,.8,0),(9,.8,math.pi),(5,2.4,-1.57),(4.5,-2,1.57)],[(3.2,.25,3.55,.6),(7.0,.9,7.3,1.3),(3.4,-1.6,3.7,-1.3)]),
            # room - 0.8 m wide pathway with a bend - second room; a 0.8 m dead-end on the way
            thin=([(0,0,4,0),(0,0,0,3.5),(0,3.5,4,3.5),(4,0,4,1.3),(4,2.1,4,3.5),(4,1.3,8,1.3),(4,2.1,7.2,2.1),(8,1.3,8,5),(7.2,2.1,7.2,5),
                   (7.2,5,5,5),(5,5,5,8.5),(5,8.5,10,8.5),(10,8.5,10,5),(10,5,8,5)]+box(.05,2.6,1.2,3.4),[(1,1,0),(7.5,7,-1.57),(3,1.7,0),(1.5,1.7,3.1)],[]),
            bend=([(0,0,4,0),(0,0,0,3.5),(0,3.5,4,3.5),(4,0,4,1.3),(4,2.1,4,3.5),(4,1.3,8,1.3),(4,2.1,7,2.1),(8,1.3,8,5),(7,2.1,7,5),
                   (7,5,5,5),(5,5,5,8.5),(5,8.5,10,8.5),(10,8.5,10,5),(10,5,8,5)]+box(.05,2.6,1.2,3.4),[(1,1,0),(7.5,7,-1.57),(3,1.7,0),(1.5,1.7,3.1)],[]),
            # the user's picture: small cluttered spot, counter ahead, way out to the left (0.9 m) behind
            # a cupboard end, leading round a corner to a hall and another room
            nook=([(-1.3,1.5,1.0,1.5),(1.0,1.5,1.0,-1.6),(1.0,-1.6,-1.1,-1.6),(-1.1,-1.6,-1.1,.6),(-1.1,.6,-3.2,.6),(-1.3,1.5,-2.2,1.5),
                   (-2.2,1.5,-2.2,4.5),(-3.2,.6,-3.2,4.5),(-3.2,4.5,-5,4.5),(-2.2,4.5,0,4.5),(-5,4.5,-5,8),(-5,8,0,8),(0,8,0,4.5)]
                  +box(.45,-.4,.95,.9)+box(-.4,-1.55,.2,-1.1),[(-.35,0,1.45),(-.4,-.2,1.6),(-.3,0,0),(-.35,.3,3.1)],[]),
            # the user's pictures from the warehouse: wall left, block 1.2 m ahead, open to the right / wall right, open to the left
            # his map: long alley (1.1 m) at the bottom left, big open hall to the right
            alley=([(0,0,0,9),(0,9,16,9),(16,9,16,0),(16,0,1.1,0),(1.1,0,1.1,-5),(0,0,0,-5),(0,-5,1.1,-5)]+box(3,2,4,2.6)+box(9,5,10,6),[(.6,1.2,-1.57),(.55,-2,-1.57),(8,3,0)],[]),
            spotr=(box(-7,-10,9,5)+[(-2.5,.75,1.3,.75),(.1,.75,.1,1.6),(2.2,1.6,3.5,1.7)]+box(1.27,-.87,1.7,.36)+box(1.1,-2.07,1.9,-1.27),[(-.3,0,0)],[]),
            spotl=(box(-6,-3,9,9)+[(-1.6,-1.6,.6,-.75),(.6,-.75,1.0,-.35)]+box(.75,-.35,.95,.05)+[(.95,-.3,1.45,-.12)],[(-.3,0,0)],[]),
            # people around: something 1.2 m ahead, one ahead left, one left, one behind right; free to the right
            spotc=(box(-7,-6,7,6)+box(1.15,-.55,1.4,.05)+box(.8,.45,1.25,.7)+box(.15,.95,.65,1.3)+box(-.95,-1.1,-.35,-.65)+[(-3,-.6,-.8,-1.0),(-.8,-1.4,1,-2.4)],[(-.3,0,0)],[]),
            ware=(ware(),[(1.5,1.2,0),(18.7,1.2,3.1),(10,4.2,1.57),(1.5,11,-.5)],[]))
segs,starts,low=WORLDS[sys.argv[2]]; start=starts[int(sys.argv[3])]; minutes=float(sys.argv[4]); pic=sys.argv[5] if len(sys.argv)>5 else None
rng=np.random.default_rng(int(sys.argv[6]) if len(sys.argv)>6 else 0)
S=np.array(segs,float); LS=np.array([q for b in low for q in box(*b)],float).reshape(-1,4)
# optional: a person who stands in the hallway for a while
person=None; FAST="FASTCAM" in os.environ
if EXP and FAST: mod._cam["every"]=.1
if "PERSON" in os.environ: person=[float(v) for v in os.environ["PERSON"].split(",")]   # x,y,t0,t1
class FT:
    t=1000.0
    def time(s): return s.t
    def sleep(s,d): s.t+=d
ft=FT(); w.time=ft
if EXP: mod.time=ft
if hasattr(mod,"explore"): mod.explore.time=ft                 # roam.py uses explore.py's map
w.STATE_FILE=f"/tmp/simstate_{os.getpid()}"
def cast(x,y,ang,segs_):
    dx,dy=np.cos(ang)[:,None],np.sin(ang)[:,None]
    ex,ey=(segs_[:,2]-segs_[:,0])[None],(segs_[:,3]-segs_[:,1])[None]; qx,qy=(segs_[:,0]-x)[None],(segs_[:,1]-y)[None]
    den=dx*ey-dy*ex; den=np.where(np.abs(den)<1e-9,1e-9,den)
    t=(qx*ey-qy*ex)/den; u=(qx*dy-qy*dx)/den
    return np.where((t>0.02)&(u>=0)&(u<=1),t,np.inf).min(1)
def world(): 
    if person and person[2]<ft.t-1000<person[3]: return np.vstack([S,np.array(box(person[0]-.2,person[1]-.2,person[0]+.2,person[1]+.2))])
    return S
allseg=np.vstack([S,LS]); PTS=[]
for a_,b_,c_,d_ in allseg:
    n=int(math.hypot(c_-a_,d_-b_)/.03)+2; PTS.append(np.c_[np.linspace(a_,c_,n),np.linspace(b_,d_,n)])
PTS=np.vstack(PTS)
a=types.SimpleNamespace(minutes=minutes,speed=.18,slow_speed=.12,turn_rate=.15,stop=.8,slow=1.2,min_turn=20.,clear_frames=2,veer=.1,back=.3,back_speed=.08,
  side_speed=.06,side_max=.35,grace=2.,xmin=.6,zmin=.1,zmax=1.,band_lo=.05,band_hi=1.2,floor_mode=False)
R=dict(x=start[0],y=start[1],yaw=start[2],vx=0,wz=0,m=None,nx=0,seq=0,min=9.,at=None,tr=[],cam=[],camn=0,ct=0)
mem=w.ObstacleMemory(); ex=w.Explorer(); cost=[]
import time as rt
if EXP and "FALSECAM" in os.environ:
    fx,fy=[float(v) for v in os.environ["FALSECAM"].split(",")]; up0=mod.Mapper.update
    def up1(self,*q):
        r=up0(self,*q)
        if not getattr(self,"fc",0) and ft.t-1000>12: self.fc=1; self.cam_cells.update({self.ij(fx+a*.1,fy+b*.1):ft.t for a in range(-2,3) for b in range(-3,4)})
        return r
    mod.Mapper.update=up1
def lid(): return R["x"]+.3*math.cos(R["yaw"]),R["y"]+.3*math.sin(R["yaw"])
def clear():
    c,s=math.cos(R["yaw"]),math.sin(R["yaw"]); dx,dy=PTS[:,0]-R["x"],PTS[:,1]-R["y"]; bx,by=c*dx+s*dy,-s*dx+c*dy
    return np.hypot(bx-np.clip(bx,-.43,.43),by-np.clip(by,-.235,.235)).min()
def sense():
    lx,ly=lid(); yw=R["yaw"]; an=rng.uniform(-math.pi,math.pi,3000); r=cast(lx,ly,an+yw,world())
    k=np.isfinite(r)&(r<15); r=r[k]+rng.normal(0,.015,k.sum()); an=an[k]
    if "NOISE" in os.environ:                    # a noisy place: jumpy distances, missing points, spots that are not there
        k=rng.random(len(r))>.25; r=r[k]+rng.normal(0,.035,k.sum()); an=an[k]
        for _ in range(rng.poisson(float(os.environ["NOISE"]))):
            r=np.r_[r,rng.uniform(.65,4)+rng.normal(0,.04,8)]; q_=rng.uniform(-math.pi,math.pi); an=np.r_[an,q_+rng.normal(0,.04,8)]
    P=np.c_[r*np.cos(an),r*np.sin(an),np.full(len(r),.4)].astype(np.float32)
    keep={}; res=w.lidar_analyze(P,a,rng,{"coef":None,"t":0,"src":None},keep); now=ft.t
    mem.add(keep["obst"],lx,ly,yw,now); md,ms=mem.front(lx,ly,yw)
    if md is not None and (res["l_front"] is None or md<res["l_front"]-.05): res["l_front"],res["l_side"]=md,ms
    res["tb"]=mem.turn_blocked(lx,ly,yw); res["near_l"],res["near_r"]=mem.side_near(lx,ly,yw)
    if hasattr(mem,"turn_blocked_sides"):
        res["tb_l"],res["tb_r"]=mem.turn_blocked_sides(lx,ly,yw); res["room_l"],res["room_r"]=mem.turn_blocked_sides(lx,ly,yw,.25)
        res["creep"]=mem.creep_room(lx,ly,yw) if res["tb"]>=2 else None
        for nm,sg in (("shift_l",1),("shift_r",-1)): res[nm]=mem.front(lx-sg*.35*math.sin(yw),ly+sg*.35*math.cos(yw),yw)[0]
    kk=np.array(list(mem.cells.keys()),float).reshape(-1,2)
    res["sweep"]=int((np.hypot((kk[:,0]+.5)*.1-R["x"],(kk[:,1]+.5)*.1-R["y"])<w.TURN_RADIUS+.1).sum())
    # camera: 2 pictures/s, arriving 1 s late
    if now-R["ct"]>(.1 if FAST else .5):
        R["ct"]=now; st=[]
        for A in w.strip_angles():
            AA=A+np.array([-.07,0,.07]); v=min((cast(lx,ly,AA+yw,np.vstack([world(),LS]) if len(LS) else world())*np.cos(AA)).min(),1.5)
            st.append(v if v>.45 else None)
        R["cam"].append((now+(.2 if FAST else 1.0),st))
    while R["cam"] and R["cam"][0][0]<=now:
        st=R["cam"].pop(0)[1]; best=None
        for v,A in zip(st,w.strip_angles()):
            if v is not None and abs(v*math.tan(A))<w.PATH_HALF and (best is None or v<best): best=v
        R["cs"]=(best,now,w.wrap(yw))
        if EXP: mod._cam.update(n=mod._cam["n"]+1,t=now,strips=st)
    q=rt.time(); res.update(ex.update(lx,ly,w.wrap(yw),mem,keep["obst4"])); cost.append(rt.time()-q)
    return res
if EXP and "PEOPLE" in os.environ:                    # x,y,h (human) or x,y,t (person-shaped thing); ...
    PP=[(float(q.split(",")[0]),float(q.split(",")[1]),q.split(",")[2]=="h") for q in os.environ["PEOPLE"].split(";")]
    S=np.vstack([S]+[np.array(box(x-.2,y-.15,x+.2,y+.15)) for x,y,_ in PP]); 
    for x,y,_ in PP:
        for a_,b_,c_,d_ in box(x-.2,y-.15,x+.2,y+.15): PTS=np.vstack([PTS,np.c_[np.linspace(a_,c_,14),np.linspace(b_,d_,14)]])
    mod.greet.FLAG=f"/tmp/simflag_{os.getpid()}"; mod.greet.time=ft
    BOX=[]
    class FP:
        t=0; m=None
        def get(s):
            if ft.t-s.t>.35:
                s.t=ft.t; lx,ly=lid(); yw=R["yaw"]; out=[]
                for x,y,h in PP:
                    d=math.hypot(x-lx,y-ly); a=math.atan2(y-ly,x-lx)
                    if d<4 and cast(lx,ly,np.array([a]),S)[0]>d-.35:
                        b=w.wrap(a-yw); front=abs(b)<math.radians(26)
                        if front and not h: continue
                        out.append([d*math.cos(b)+rng.normal(0,.05),d*math.sin(b)+rng.normal(0,.05),int(front and h)])
                c,s_=math.cos(yw),math.sin(yw); dx,dy=PTS[:,0]-lx,PTS[:,1]-ly; ah,sd=c*dx+s_*dy-.13,-s_*dx+c*dy
                g_=mod._now["greeter"]; z=mod.greet.in_punch_area(ah,sd); fr=ah[z].min() if z.any() else 9.; far=ah[z&(ah>.5)].min() if (z&(ah>.5)).any() else 9.
                if "INTRUDE" in os.environ and g_.show=="box" and ft.t-g_.show_t>3: far=.6
                if g_.show=="box": BOX.append((min(fr,9.),abs(math.degrees(w.wrap(math.atan2(g_.target[1]-R["y"],g_.target[0]-R["x"])-yw)))))
                s.m=dict(t=ft.t,cam=True,people=out,front=fr,far=far,fp=[[float(u+.13),float(v)] for u,v in zip(ah[z&(ah<.9)],sd[z&(ah<.9)])])
            return s.m
    mod.greet.People=FP
class L:
    def get(s):
        if ft.t>=R["nx"]: R["seq"]+=1; R["nx"]=ft.t+.15; R["m"]=sense()
        lx,ly=lid(); cs=R.get("cs",(None,ft.t,R["yaw"])); m=dict(R["m"])
        m.update(x=lx,y=ly,yaw=w.wrap(R["yaw"]),pose_t=ft.t,lidar_t=ft.t,seq=R["seq"],cam_t=cs[1],cam_yaw=cs[2],c_front=cs[0],c_side=0,l_mem=False); return m
def send(state,vx=0,wz=0,vy=0):
    R.setdefault("st",[]); R["st"].append((ft.t-1000,state,R["yaw"],R["x"],R["y"]))
    if state==4:
        R["vx"]+=(.85*vx-R["vx"])*.2; R["wz"]+=(.9*wz-R["wz"])*.15          # the robot does not stop at once
        c,s=math.cos(R["yaw"]),math.sin(R["yaw"]); R["x"]+=.05*(R["vx"]*c-.85*vy*s); R["y"]+=.05*(R["vx"]*s+.85*vy*c); R["yaw"]+=.05*R["wz"]
    b=clear()
    if b<R["min"]: R["min"],R["at"]=b,(round(ft.t-1000),round(R["x"],2),round(R["y"],2),round(math.degrees(R["yaw"])))
    R["tr"].append((R["x"],R["y"],R["yaw"]))
def hold(st,sec):
    for _ in range(int(sec*20)): send(st); ft.sleep(.05)
buf=io.StringIO()
sys.argv+=["--minutes",str(minutes)]                       # roam.py has no time limit by itself
with contextlib.redirect_stdout(buf): w.wander_loop(a,L(),send,hold,True)
out=buf.getvalue(); tr=np.array(R["tr"])
# true score: share of the floor a robot can stand on that got within 1 m of it (in view)
g=.2; gx,gy=np.arange(S[:,[0,2]].min()+.1,S[:,[0,2]].max(),g),np.arange(S[:,[1,3]].min()+.1,S[:,[1,3]].max(),g)
G=np.array([(p,q) for p in gx for q in gy]); D=np.array([np.hypot(PTS[:,0]-p[0],PTS[:,1]-p[1]).min() for p in G]); ok=D>.3
occ={(round((p[0]-gx[0])/g),round((p[1]-gy[0])/g)):n for n,p in enumerate(G) if ok[n]}
s0=min(occ,key=lambda k:math.hypot(gx[k[0]]-start[0],gy[k[1]]-start[1])); st=[s0]; seen={s0}
while st:
    i,j=st.pop()
    for n in ((i+1,j),(i-1,j),(i,j+1),(i,j-1)):
        if n in occ and n not in seen: seen.add(n); st.append(n)
T=np.array([G[occ[k]] for k in seen]); hit=np.zeros(len(T),bool)
for p in tr[::20]:
    d=np.hypot(T[:,0]-p[0],T[:,1]-p[1]); k=np.flatnonzero((d<1.0)&~hit)
    if len(k):
        r=cast(p[0],p[1],np.arctan2(T[k,1]-p[1],T[k,0]-p[0]),S); hit[k[r>d[k]]]=True
areas=dict(nook=[(-1.1,-1.6,1,1.5),(-3.2,.6,-1.3,1.5),(-3.2,1.7,-2.2,4.5),(-5,4.5,0,8)],thin=[(0,0,4,3.5),(4,1.3,7,2.1),(7.2,2.5,8,5),(5,5.2,10,8.5)],bend=[(0,0,4,3.5),(4,1.3,7,2.1),(7,2.5,8,5),(5,5.2,10,8.5)],ware=[(3,.2,17,2),(3,3,17,5.5),(3,6.5,17,9),(3,10,17,11.8),(9,0,11,12),(0,0,3,12),(17,0,20,12)]).get(sys.argv[2],[(0,1.8,3.4,5.1),(3.4,1.8,6.8,5.1),(6.8,1.8,10,5.1),(0,-3.5,5,-.2),(5,-3.5,10,-.2),(0,0,5,1.6),(5,0,10,1.6)])
inn=sum(bool(((tr[:,0]>q[0]+.2)&(tr[:,0]<q[2]-.2)&(tr[:,1]>q[1]+.2)&(tr[:,1]<q[3]-.2)).any()) for q in areas)
walk=np.hypot(*np.diff(tr[:,:2],axis=0).T).sum()
res=[l for l in out.splitlines() if l.startswith("Result")][0][8:80]
st4=[q for q in R["st"] if q[1]==4]; still=sum(math.hypot(q[3]-p[3],q[4]-p[4])<.002 and abs(q[2]-p[2])<.002 for p,q in zip(st4,st4[1:]))/20
print(f"standing still {still:4.0f} s |",end=" ")
print(f"{os.path.basename(F):12s} {sys.argv[2]} {sys.argv[3]}: rooms/aisles entered {inn}/{len(areas)} | within 1 m {100*hit.mean():3.0f}% | walked {walk:5.1f} m in {(ft.t-1000)/60:.1f} min | closest {R['min']:.2f} m at {R['at']} | think max {max(cost)*1000:.0f} ms avg {np.mean(cost)*1000:.0f} | {res}")
open(f"/tmp/simlog_{os.path.basename(F)}_{sys.argv[2]}_{sys.argv[3]}.txt","w").write(out)
if pic and EXP:
    ex.map_t=0; lx,ly=lid(); open(pic,"wb").write(ex.draw(lx,ly,R["yaw"],ft.t+10) or b"")

if "PEOPLE" in os.environ:
    for l in out.splitlines():
        if any(k in l for k in ("PERSON","HUMAN","Not a human","They left","Back on","BOXING!","clear ahead","too close","into the way","no boxing")): print("    ",l.strip()[:100])
    print("     nearest thing in the punching area while boxing:", round(min(b[0] for b in BOX),2) if BOX else "never boxed", "| aimed at the person within", round(max(b[1] for b in BOX)) if BOX else "-", "deg")
