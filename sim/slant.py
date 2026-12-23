import sys
from sim_old import *
# a straight corridor 1.0 m wide pointing ANG deg right of where the robot faces
ANG=math.radians(float(sys.argv[3]) if len(sys.argv)>3 else 20); Wd=float(sys.argv[4]) if len(sys.argv)>4 else 1.0
u=(math.sin(ANG),math.cos(ANG)); n=(math.cos(ANG),-math.sin(ANG)); c=(0.1,0.0)
def P(a,b): return (c[0]+a*u[0]+b*n[0], c[1]+a*u[1]+b*n[1])
h=Wd/2
pts=[P(-1.5,-h),P(5,-h),P(5,h),P(-1.5,h)]
segs=[pts[0]+pts[1],pts[1]+pts[2],pts[2]+pts[3]]
segs=[tuple(s) for s in segs]
segs+= [P(-1.5,-h)+P(-1.5,-h-2)] + [P(-1.5,h)+P(-1.5,h+2)]
R=run("slant corridor", segs, start=(0.0,0.0,math.pi/2), minutes=0.5, picture=sys.argv[2])
tr=np.array(R["trace"]); print("   got along the corridor: %.2f m"%max(( (p[0]-c[0])*u[0]+(p[1]-c[1])*u[1]) for p in tr))
for l in open("last_log.txt").read().splitlines():
    if any(k in l for k in ("OBSTACLE","STOPPED","Too tight","Room to","DEAD","JUNCTION","EXPLORING","Clear","wide","backing","Result")): print("  ",l.strip()[:140])
