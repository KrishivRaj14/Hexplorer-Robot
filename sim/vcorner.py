import sys
from sim_old import *
# like the picture: two walls meeting in a V just ahead, open floor behind, walls left/right
segs=[(-1.5,1.5,0.1,0.75),(0.1,0.75,1.0,2.5),           # the V ahead (apex 0.75 m ahead of centre)
      (-1.5,1.5,-1.5,-3),(1.0,2.5,1.4,2.5),(1.4,2.5,1.4,-3),(-1.5,-3,1.4,-3)]
R=run("V corner", segs, start=(0.0,-0.1,math.pi/2), minutes=float(sys.argv[3]) if len(sys.argv)>3 else 1.0, picture=sys.argv[2])
for l in open("last_log.txt").read().splitlines():
    if not l.startswith("  ") or "TURNED" in l: print("  ",l.strip()[:140])
