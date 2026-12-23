import sys
sys.argv=[sys.argv[0]]+sys.argv[1:]
from sim_old import *
# hallway 1.6 m wide along y=0..1.6, x 0..10; 3 rooms above (4x3.5 m) with 1 m doors; a room below
segs=[(0,0,0,1.6),(10,0,10,1.6),
      # top wall of hallway with doors at x 1.5-2.5, 5-6, 8-9
      (0,1.6,1.5,1.6),(2.5,1.6,5,1.6),(6,1.6,8,1.6),(9,1.6,10,1.6),
      # rooms above
      (0,1.6,0,5.1),(0,5.1,10,5.1),(10,1.6,10,5.1),(3.4,1.6,3.4,5.1),(6.8,1.6,6.8,5.1),
      # bottom wall with a door at x 4-5 into a room below
      (0,0,4,0),(5,0,10,0),(0,0,0,-3.5),(0,-3.5,10,-3.5),(10,-3.5,10,0)]
R=run("house: hallway + 4 rooms, 8 min", segs, start=(1.0,0.8,0.0), minutes=8, picture=sys.argv[2] if len(sys.argv)>2 else "house.png")
