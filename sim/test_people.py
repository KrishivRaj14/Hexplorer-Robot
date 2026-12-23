"""people_check on built scenes, with the LiDAR's real tilt (12 deg forward)."""
import sys, os, math, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import people_check as pc
rng=np.random.default_rng(0); T=math.radians(12)
R=np.array([[math.cos(T),0,math.sin(T)],[0,1,0],[-math.sin(T),0,math.cos(T)]])      # LiDAR -> level
def scan(objs,LH):
    P=np.vstack(objs); v=np.c_[P[:,0],P[:,1],P[:,2]-LH]@R; el=np.degrees(np.arctan2(v[:,2],np.hypot(v[:,0],v[:,1])))
    P=P[(el>-7)&(el<52)]; return P+rng.normal(0,.012,P.shape)
def cyl(x,y,r,a,b,n=600): t=rng.random(n)*6.2832; return np.c_[x+r*np.cos(t),y+r*np.sin(t),a+rng.random(n)*(b-a)]
def person(x,y,h=1.75,f=0.,step=.1):
    c,s=math.cos(f),math.sin(f); n=1500; t=rng.random(n)*6.2832; ex,ey=.21*np.cos(t),.12*np.sin(t)
    return np.vstack([cyl(x-s*step,y+c*step,.07,.05,.85),cyl(x+s*step,y-c*step,.07,.05,.85),np.c_[x-ex*s+ey*c,y+ex*c+ey*s,.85+rng.random(n)*(h-1.1)],cyl(x,y,.09,h-.25,h,300)])
def bx(x0,y0,x1,y1,a,b,n=3000):
    u,z=rng.random(n),a+rng.random(n)*(b-a); f=rng.integers(0,4,n)
    return np.c_[np.select([f==0,f==1],[np.full(n,x0),np.full(n,x1)],x0+u*(x1-x0)),np.select([f==2,f==3],[np.full(n,y0),np.full(n,y1)],y0+u*(y1-y0)),z]
def table(x,y): return np.vstack([cyl(x+a,y+b,.025,0,.72,250) for a in (0,1.) for b in (-.4,.4)]+[bx(x-.05,y-.45,x+1.05,y+.45,.7,.74)])
def chair(x,y): return np.vstack([cyl(x+a,y+b,.02,0,.45,200) for a in (0,.4) for b in (-.2,.2)]+[bx(x,y-.22,x+.42,y+.22,.42,.47),bx(x+.38,y-.22,x+.42,y+.22,.47,.95,800)])
yes={"person %.1f m ahead"%d:[person(d,.05)] for d in (.55,.7,.85,1.,1.2,1.4,1.7,2,3,5)}
yes.update({"person 0.45 m, legs apart":[person(.5,0,step=.16)],"person 0.5 m, legs wide":[person(.5,.05,step=.22)],"person 0.8 m legs apart":[person(.8,0,step=.2)],"person 0.9 m sideways":[person(.9,.1,f=1.57)],"person 1.0 m to the left":[person(.1,1.)],
  "person 1.2 m behind":[person(-1.4,.2)],"person 0.7 m ahead, small step":[person(.7,-.1,step=.13)],"tall 1.95 m at 1 m":[person(1,0,1.95)],"person 1.5 m right":[person(.5,-1.4)]})
no={"wall 1 m ahead":[bx(1,-3,1.1,3,0,2.4,9000)],"chair 0.8 m":[chair(.8,0)],"chair 1.5 m":[chair(1.5,.2)],"table 0.7 m":[table(.7,0)],"table 1.5 m":[table(1.5,0)],
  "plant 1 m tall, 0.9 m":[cyl(.9,0,.25,0,1.,2000)],"coat stand 1 m":[cyl(1,0,.03,0,1.6),cyl(1,0,.25,1.5,1.8)],"coat stand 2 m":[cyl(2,0,.03,0,1.6),cyl(2,0,.25,1.5,1.8)],
  "box 0.4 m tall":[bx(.8,-.2,1.2,.2,0,.4)],"couch 1 m":[bx(1,-1,1.9,1,0,.8,8000)],"shelf":[bx(1.2,-2,1.8,2,0,2,8000)],"door posts 0.9 m apart":[cyl(1,.45,.05,0,2),cyl(1,-.45,.05,0,2)]}
bad=0
for LH in (.45,.25):
    print(f"--- LiDAR {LH} m up")
    for lst,want in ((yes,True),(no,False)):
        for k,o in lst.items():
            c,r=pc.detect_people(scan(o,LH),LH,pc.view_limit(R)); ok=bool(c)==want; bad+=not ok
            print(("ok   " if ok else "WRONG"),f"{k:32s}","; ".join(f"PERSON {q['dist']:.1f} m top {q['top']:.2f} {q['why']}" for q in c) or "nobody", "" if ok else [q["why"] for q in r][:4])
# harder, like a real room: several LiDAR frames, moving people, furniture, rug
def frames(make,LH,n=5,dt=.1,rug=0.):
    out=[]
    for k in range(n):
        g=rng.uniform(-4,4,(3000,2)); fl=np.c_[g,rng.random(3000)*.02+rug*np.exp(-((g[:,0]-1)**2+g[:,1]**2)/2)]
        o=[fl]+make(k*dt); P=scan(o,LH); out.append(P[rng.random(len(P))<.35])
    return out
def walk(x,y,vx,vy): return lambda t:[person(x+vx*t,y+vy*t,f=math.atan2(vy,vx))]
couch=lambda x,y:bx(x,y-1,x+.9,y+1,0,.8,8000)
hard={"walking past 1 m left, 1.2 m/s":walk(-.3,1,1.2,0),"walking past 1 m right":walk(.3,-1,-1.2,0),"walking past in front 1.5 m":walk(1.5,-.3,0,1.2),"walking behind 1.3 m":walk(-1.5,-.3,0,1.),
 "standing behind, 1 m from LiDAR":lambda t:[person(-1.05,.1)],"standing behind, 1.5 m":lambda t:[person(-1.5,0)],
 "standing left 1 m":lambda t:[person(0,1.)],"standing right 1 m":lambda t:[person(-.3,-1.)],
 "against a couch (left)":lambda t:[person(.2,1.),couch(-.3,2.2)],"touching a couch in front":lambda t:[person(1.45,0),couch(1.6,0)],
 "next to a plant":lambda t:[person(.2,1.5),cyl(.5,2.,.25,0,1.,1500)],"0.2 m from a wall":lambda t:[person(0,1.2),bx(-3,1.55,3,1.65,0,2.4,9000)],"on a thick rug":lambda t:[person(1.2,0)]}
empty={"room: walls, couch, table, chair, plant":lambda t:[bx(-3,2,3,2.1,0,2.4,9000),bx(-3,-2.1,3,-2,0,2.4,9000),bx(3,-2,3.1,2,0,2.4,6000),couch(1.6,.8),table(.8,-1.6),chair(-1.6,1.),cyl(2.6,-1.6,.25,0,1.,1500)],
 "door frame and curtain":lambda t:[bx(1.5,-.5,1.6,-.4,0,2.1),bx(1.5,.5,1.6,.6,0,2.1),bx(-1,1.5,-.3,1.55,0,2.3)],"cable behind":lambda t:[np.c_[-.8-rng.random(400)*2,.1*np.sin(np.arange(400)*.02),.1+.15*rng.random(400)]],
 "cable + coat stand":lambda t:[cyl(-1.5,.5,.03,0,1.6),cyl(-1.5,.5,.25,1.5,1.8)]}
find=getattr(pc,"find_people",None)
for LH in (.45,.25):
    n=0
    for lst,want in ((hard,True),(empty,False)):
        for k,o in lst.items():
            hit=0
            for rep in range(5):
                fr=frames(o,LH,rug=.12 if "rug" in k else 0.)
                c=find(fr,LH,pc.view_limit(R))[0] if find else pc.detect_people(np.vstack(fr),LH,pc.view_limit(R))[0]
                hit+=bool(c)
            ok=hit>=4 if want else hit==0; n+=not ok; bad+=not ok
            print(("ok   " if ok else "WRONG"),f"LiDAR {LH}: {k:42s} person in {hit}/5", "" if ok or want else [(round(q["x"],1),round(q["y"],1),q["why"]) for q in c][:3])
# walking up from 3 m to 0.5 m
f=pc.Follow(); miss=0
for n,d in enumerate(np.arange(3,.5,-.05)):
    P=scan([person(d,.1,step=.05+.1*(n%2))],.45); c,_=pc.detect_people(P,.45,pc.view_limit(R)); miss+=not f.update(P,c,n*.15)
print("walking up from 3 m to 0.5 m: missed in",miss,"of",n+1,"frames;  wrong scenes:",bad)
