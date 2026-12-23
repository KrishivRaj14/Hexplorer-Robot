import sys
from sim_old import *
# room; wall ahead; clutter beside-left that it only "sees" once it has turned 30 deg
bx=[float(v) for v in sys.argv[3].split(",")]
segs=box(-3,-3,3,1.6)+box(*bx)
Orig=w.ObstacleMemory
class Late(Orig):
    def add(self,pts,x,y,yaw,now):
        if not getattr(self,"_inj",False) and abs(w.wrap(yaw-math.pi/2))>math.radians(30):
            self._inj=True; print("INJECT at yaw", round(math.degrees(yaw)), file=sys.stderr)
            for i in range(int(math.floor(bx[0]/0.1)),int(math.floor(bx[2]/0.1))+1):
                for j in range(int(math.floor(bx[1]/0.1)),int(math.floor(bx[3]/0.1))+1):
                    self.cells[(i,j)]=[now,"view"]
        r=super().add(pts,x,y,yaw,now)
        if getattr(self,"_inj",False) and not getattr(self,"_p",0): self._p=1; print("after add: cells",len(self.cells),"tb",self.turn_blocked(x,y,yaw),"x,y",round(x,2),round(y,2), file=sys.stderr)
        return r
w.ObstacleMemory=Late
R=run("mid-turn test", segs, start=(0.0,0.0,math.pi/2), minutes=0.6, picture=sys.argv[2])
for l in open("last_log.txt").read().splitlines():
    if any(k in l for k in ("OBSTACLE","STOPPED","Too tight","Room to","DEAD","JUNCTION","EXPLORING","Clear","wide")): print("  ",l.strip()[:130])
