import sys
from sim_old import *
import sim_old
# like the screenshot: wall 1 m ahead; a box at the back-left corner it saw earlier (in memory)
BOXES=[(-0.55,-0.25,-0.30,0.05),(0.25,-0.6,0.5,-0.35)]
segs=box(-3,-3,3,1.3)+box(*BOXES[0])+box(*BOXES[1])
Orig=w.ObstacleMemory
class Pre(Orig):
    def add(self, pts, x, y, yaw, now):
        if not getattr(self,"_pre",False):
            self._pre=True
            for BOX in BOXES:
              for i in range(int(math.floor(BOX[0]/0.1)), int(math.floor(BOX[2]/0.1))+1):
                for j in range(int(math.floor(BOX[1]/0.1)), int(math.floor(BOX[3]/0.1))+1):
                    self.cells[(i,j)]=[now,"view"]
        return super().add(pts,x,y,yaw,now)
w.ObstacleMemory=Pre
R=run("creep test", segs, start=(0.0,0.2,math.pi/2), minutes=0.7, picture=sys.argv[2] if len(sys.argv)>2 else "creep.png")
log=open("last_log.txt").read()
for l in log.splitlines():
    if any(k in l for k in ("OBSTACLE","STOPPED","CREEP","Room to","DEAD","JUNCTION","EXPLORING","Result")): print("  ",l.strip()[:120])
