import sys
from sim_old import *
# 20 x 12 m warehouse, 3 rows of racks (1 m deep) with 2.5 m aisles, a few pallets
segs=box(0,0,20,12)
for y0 in (2.5,6.0,9.5):
    segs+=box(3,y0-0.5,9,y0+0.5)+box(11,y0-0.5,17,y0+0.5)
segs+=box(18.2,4.0,19.0,4.8)+box(1.0,8.0,1.8,8.6)+box(9.6,11.0,10.4,11.6)
k=int(sys.argv[3]) if len(sys.argv)>3 else 0
starts=[(1.5,1.2,0.0),(19.0,1.2,math.pi),(10.0,4.2,math.pi/2),(1.5,11.0,-0.5)]
R=run(f"warehouse {k}", segs, start=starts[k], minutes=float(sys.argv[4]) if len(sys.argv)>4 else 6, picture=sys.argv[2])
