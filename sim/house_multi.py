import sys
sys.argv=[sys.argv[0]]+sys.argv[1:]
from sim_old import *
src=open("house.py").read()
segs=eval(src[src.index("segs=")+5:src.index("R=run")].strip())
starts=[(1.0,0.8,0.0),(9.0,0.8,math.pi),(5.0,3.5,-math.pi/2),(4.5,-2.0,math.pi/2),(2.0,0.8,math.pi/2),(7.0,0.8,-math.pi/2),(1.5,3.0,0.5),(8.0,-2.5,2.5)]
k=int(sys.argv[2]); R=run(f"house start {k}", segs, start=starts[k], minutes=4)
open(f"/tmp/hm_log_{k}.txt","w").write(open("last_log.txt").read())
