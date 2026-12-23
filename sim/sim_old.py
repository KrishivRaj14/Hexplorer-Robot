DEBUG=False
import importlib.util, types, math, signal, io, contextlib, sys, numpy as np
WF=sys.argv[1] if len(sys.argv)>1 else "/home/claude/hexplorer-robot/wander.py"
s=importlib.util.spec_from_file_location("w",WF); w=importlib.util.module_from_spec(s); s.loader.exec_module(w)
w.STATE_FILE="/home/claude/sim/state"
class FT:
    def __init__(s): s.t=1000.0
    def time(s): return s.t
    def sleep(s,d): s.t+=d
def seg_pts(segs, step=0.03):
    P=[]
    for (x0,y0,x1,y1) in segs:
        n=int(math.hypot(x1-x0,y1-y0)/step)+1
        P.append(np.c_[np.linspace(x0,x1,n),np.linspace(y0,y1,n)])
    return np.vstack(P)
def box(x0,y0,x1,y1): return [(x0,y0,x1,y0),(x1,y0,x1,y1),(x1,y1,x0,y1),(x0,y1,x0,y0)]
def rot(segs, ang, ox=0, oy=0):
    c,s_=math.cos(ang),math.sin(ang)
    f=lambda x,y:(ox+c*x-s_*y, oy+s_*x+c*y)
    return [(*f(a,b),*f(c2,d)) for a,b,c2,d in segs]
SPEEDS=(0.18,0.12)
def run(name, segs, start, minutes=2, picture=None, lowbox=None):
    ft=FT(); w.time=ft
    for sg in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP): signal.signal(sg,signal.default_int_handler)
    W=seg_pts(segs); rng=np.random.default_rng(0)
    a=types.SimpleNamespace(minutes=minutes,speed=SPEEDS[0],slow_speed=SPEEDS[1],turn_rate=0.15,stop=0.8,slow=1.2,
        min_turn=20.0,clear_frames=2,veer=0.10,back=0.30,back_speed=0.08,side_speed=0.06,side_max=0.35,
        grace=2.0,wait=1.5,rotate_above=100.0,max_turn=0.25,xmin=0.6,zmin=0.1,zmax=1.0,band_lo=0.05,band_hi=1.2,floor_mode=False)
    mem=w.ObstacleMemory(); explorer=w.Explorer() if hasattr(w,'Explorer') else None; planner=types.SimpleNamespace(house=None); plane={"coef":None,"t":0,"src":None}
    R=dict(cx=start[0],cy=start[1],yaw=start[2],seq=0,next=0,m=None,trace=[],minclr=9,states=[],target=None,herr=[])
    def lid(): return R["cx"]+w.LIDAR_AHEAD*math.cos(R["yaw"]), R["cy"]+w.LIDAR_AHEAD*math.sin(R["yaw"])
    def body_clear():
        c,s_=math.cos(R["yaw"]),math.sin(R["yaw"]); dx,dy=W[:,0]-R["cx"],W[:,1]-R["cy"]
        bx,by=c*dx+s_*dy,-s_*dx+c*dy
        return np.hypot(bx-np.clip(bx,-0.43,0.43),by-np.clip(by,-0.235,0.235)).min()
    def sense():
        lx,ly=lid(); c,s_=math.cos(R["yaw"]),math.sin(R["yaw"])
        dx,dy=W[:,0]-lx,W[:,1]-ly; fx,fy=c*dx+s_*dy,-s_*dx+c*dy
        near=np.hypot(fx,fy)<6
        P=np.vstack([np.c_[fx[near],fy[near],np.full(near.sum(),z)] for z in (0.2,0.6)]).astype(np.float32)
        P[:,:2]+=rng.normal(0,0.01,(len(P),2)).astype(np.float32)
        keep={}
        res=w.lidar_analyze(P,a,rng,plane,keep)
        now=ft.t
        mem.add(keep["obst"],lx,ly,R["yaw"],now)
        md,ms=mem.front(lx,ly,R["yaw"])
        if md is not None and (res["l_front"] is None or md<res["l_front"]-0.05): res["l_front"],res["l_side"]=md,ms
        res["tb"]=mem.turn_blocked(lx,ly,R["yaw"]); res["near_l"],res["near_r"]=mem.side_near(lx,ly,R["yaw"])
        if hasattr(mem,"turn_blocked_sides"): res["tb_l"],res["tb_r"]=mem.turn_blocked_sides(lx,ly,R["yaw"]); res["room_l"],res["room_r"]=mem.turn_blocked_sides(lx,ly,R["yaw"],0.25)
        if hasattr(w,"SWING_SHIFT"):
            for nm,sg in (("shift_l",1),("shift_r",-1)):
                res[nm]=mem.front(lx-sg*w.SWING_SHIFT*math.sin(R["yaw"]),ly+sg*w.SWING_SHIFT*math.cos(R["yaw"]),R["yaw"])[0]
        if hasattr(mem,"back_free"): res["back_free"]=mem.back_free(lx,ly,R["yaw"])
        if hasattr(mem,"turn_reach"): res["reach_l"],res["reach_r"]=mem.turn_reach(lx,ly,R["yaw"])
        res["creep"]=(mem.creep_room(lx,ly,R["yaw"]) if res["tb"]>=2 and hasattr(mem,"creep_room") else None)
        if hasattr(w,"Explorer"):
            ccx,ccy=R["cx"],R["cy"]
            if mem.cells:
                kk=np.array(list(mem.cells.keys()),dtype=float); res["sweep"]=int((np.hypot((kk[:,0]+0.5)*0.1-ccx,(kk[:,1]+0.5)*0.1-ccy)<w.TURN_RADIUS+0.1).sum())
            else: res["sweep"]=0
            res.update(explorer.update(lx,ly,R["yaw"],mem,keep.get("obst4",keep["obst"])))
            if DEBUG and R["seq"]%10==0: print("DBG t",round(ft.t-1000,1),"pos",round(R["cx"],2),round(R["cy"],2),"yaw",round(math.degrees(R["yaw"])),"hint",res["hint"] and round(math.degrees(res["hint"])),"route end",explorer.route[-1] if explorer.route else None, file=sys.stderr)
        return res
    class L:
        def get(s):
            if ft.t>=R["next"]:
                R["seq"]+=1; R["next"]=ft.t+0.15; R["m"]=sense()
            lx,ly=lid(); m=dict(R["m"])
            cf=None
            if lowbox and ft.t-1000>lowbox[2]:
                c,s_=math.cos(R["yaw"]),math.sin(R["yaw"])
                bx,by=lowbox[0]-lx,lowbox[1]-ly; f_,l_=c*bx+s_*by,-s_*bx+c*by
                if 0.5<f_<1.5 and abs(l_)<w.PATH_HALF+0.15:
                    cf=f_-0.15
                    if False: planner.add_camera([(lowbox[0]+dx_,lowbox[1]+dy_) for dx_ in (-0.15,0,0.15) for dy_ in (-0.15,0,0.15)], ft.t)
            m.update(x=lx,y=ly,yaw=w.wrap(R["yaw"]),pose_t=ft.t,lidar_t=ft.t,seq=R["seq"],cam_t=ft.t-0.3,cam_yaw=w.wrap(R["yaw"]),c_front=cf,c_side=0,l_mem=False)
            return m
        def tell(s,msg): R["ask"]=msg["replan"]; R["ask_t"]=ft.t
    def send(state,vx=0,wz=0,vy=0):
        if not R["states"] or R["states"][-1]!=state: R["states"].append(state)
        if state==4:
            c,s_=math.cos(R["yaw"]),math.sin(R["yaw"])
            R["cx"]+=0.85*0.05*(vx*c-vy*s_); R["cy"]+=0.85*0.05*(vx*s_+vy*c); R["yaw"]+=0.9*wz*0.05
            if abs(vx)>0.01 and abs(wz)<0.03:
                h=planner.house if planner.house is not None else 0
                R["herr"].append(abs(((math.degrees(R["yaw"]-h)+45)%90)-45))
        bc=body_clear()
        if bc<R["minclr"]: R["minclr"]=bc; R["at"]=(round(ft.t-1000,1),state,round(vx,2),round(wz,2),round(R["cx"],2),round(R["cy"],2),round(math.degrees(R["yaw"])))
        R["trace"].append((R["cx"],R["cy"]))
    def hold(state,secs):
        for _ in range(int(secs*20)): send(state); ft.sleep(0.05)
    buf=io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc=w.wander_loop(a,L(),send,hold,True)
    out=buf.getvalue().splitlines()
    open("/home/claude/sim/last_log.txt","w").write(buf.getvalue())
    res=[l for l in out if l.startswith("Result")][0]
    turns=[l for l in out if l.startswith("Turning on the spot") or "SUDDEN" in l or "STOPPED" in l or l.startswith("Plan:")]
    curves=sum(1 for l in out if "CURVE" in l)
    tr=np.array(R["trace"]); dist=np.hypot(*np.diff(tr,axis=0).T).sum()
    he=np.array(R["herr"]) if R["herr"] else np.array([0])
    true_house=math.degrees(segs_angle)%90 if (segs_angle:=None) else None
    print(f"{name}: {res[8:70]} | walked {dist:.1f} m | closest {R['minclr']:.2f} m | walking off-wall angle median {np.median(he):.1f}, 95% {np.percentile(he,95):.1f} deg")
    vis=set((int(math.floor(x_/0.5)),int(math.floor(y_/0.5))) for x_,y_ in R["trace"])
    R["area"]=len(vis)*0.25
    print(f"      floor covered: {R['area']:.1f} m2")
    print(f"      spot turns/sudden: {len(turns)}, seconds curving while walking: {curves}")
    for l in turns[:4]: print("     ", l.strip())
    print("      closest at (t,state,vx,wz,cx,cy,yaw):", R.get("at"))
    if picture:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(6,6))
        for x0,y0,x1,y1 in segs: ax.plot([x0,x1],[y0,y1],"k-",lw=2)
        ax.plot(tr[:,0],tr[:,1],"g-",lw=1.5); ax.plot(tr[0,0],tr[0,1],"bo")
        ax.set_aspect("equal"); ax.set_title(name); fig.savefig(picture,dpi=80); plt.close(fig)
    return R
