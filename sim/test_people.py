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
# walking up from 3 m to 0.5 m
f=pc.Follow(); miss=0
for n,d in enumerate(np.arange(3,.5,-.05)):
    P=scan([person(d,.1,step=.05+.1*(n%2))],.45); c,_=pc.detect_people(P,.45,pc.view_limit(R)); miss+=not f.update(P,c,n*.15)
print("walking up from 3 m to 0.5 m: missed in",miss,"of",n+1,"frames;  wrong scenes:",bad)
