import sys
from sim_old import *
# vertical corridor x -0.6..1.2; it already walked the top part (pre-marked as visited).
# left hallway between y=-0.45 and y=1.0, going left to x=-5. Junk at the top-left corner.
segs=[(-0.6,1.0,-0.6,4),(1.2,-3,1.2,4),(-0.6,4,1.2,4),      # top part of the corridor
      (-5,1.0,-0.6,1.0),(-5,-0.45,-0.6,-0.45),(-5,-0.45,-5,1.0),  # left hallway
      (-0.6,-0.45,-0.6,-3),(-0.6,-3,1.2,-3)]                       # bottom part (dead end)
segs+=box(-0.6,0.85,0.1,1.15)+box(-0.95,-0.45,-0.6,-0.2)   # junk at both corners
Orig=w.Explorer
class Pre(Orig):
    def update(self,x,y,yaw,mem,o):
        if not getattr(self,"_pre",False):
            self._pre=True
            for yy in np.arange(-2.8,3.9,0.1):           # it walked this corridor before
                cx,cy=0.3,yy
                ci,cj=int(math.floor(cx/0.5)),int(math.floor(cy/0.5))
                for di in (-2,-1,0,1,2):
                    for dj in (-2,-1,0,1,2):
                        qx,qy=(ci+di+0.5)*0.5,(cj+dj+0.5)*0.5
                        if math.hypot(qx-cx,qy-cy)<=1.0: self.visited[(ci+di,cj+dj)]=self.visited.get((ci+di,cj+dj),0)+1
        return super().update(x,y,yaw,mem,o)
w.Explorer=Pre
sx=float(sys.argv[3]) if len(sys.argv)>3 else 0.05
R=run("swing test", segs, start=(sx,float(sys.argv[4]) if len(sys.argv)>4 else -1.6,math.pi/2), minutes=1.0, picture=sys.argv[2] if len(sys.argv)>2 else "swing.png")
tr=np.array(R["trace"]); print("   got into the left hallway (x < -1.5):", bool((tr[:,0]<-1.5).any()), " furthest left x=%.2f"%tr[:,0].min())
for l in open("last_log.txt").read().splitlines():
    if any(k in l for k in ("OBSTACLE","STOPPED","Swung","SWING","Room to","DEAD","JUNCTION","EXPLORING","Clear","Result")) and "SWING WIDE" not in l: print("  ",l.strip()[:115])
