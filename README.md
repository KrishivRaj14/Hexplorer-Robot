# Hexplorer-Robot
Detailed overview of Hexplorer Dog project

I used Claude to write the code for this project, but the ideas and the debugging were all mine. I told Claude exactly what I wanted the code to do, and whenever the robot did something wrong, I figured out why it was happening and what needed to change.

## Run it (one window)

On the laptop, get the newest code onto the robot:

    cd $HOME\hexapod-code; git pull; scp -O wander.py robot_start.sh robot@192.168.1.10:~/

Then one SSH window to the mini PC (`ssh robot@192.168.1.10`):

    bash ~/robot_start.sh --minutes 10

It checks each sensor: if it is already sending data it is used as it is, if not
it is (re)started (LiDAR driver on the Jetson, Fast-LIO, camera + receiver). Then it
runs wander.py. The sensors STAY ON afterwards, so the next run starts in seconds.
Ctrl+C: the robot lies down; the sensors keep running.
`--restart-sensors` restarts them anyway; `--stop-sensors` turns them all off.
The first run asks once for the Jetson password to set up password-free
login. Logs: /tmp/hx_*.log.
Live view: http://192.168.1.10:8080

## Warehouse version (simple)

`warehouse.py` is a simpler copy of wander.py for open spaces (wide aisles):
same sensors, memory, exploring and map, without the tight-corner tricks.
wander.py is unchanged. Copy it over and run it with `--warehouse`:

    scp -O warehouse.py robot_start.sh robot@192.168.1.10:~/
    bash ~/robot_start.sh --warehouse --minutes 10

Its map is saved to ~/warehouse_map.png.

## Just walk around and dodge things (roam.py)

    bash ~/robot_start.sh --roam      # until Ctrl+C; or --minutes 10

Steers to the most open direction while it keeps walking; no plan, no covering the floor. Boxes at
people the camera is sure of within 2.25 m (off: --no-dance).
20 % faster than explore.py. Needs wander.py, explore.py, greet.py, dance.py, people_check.py,
person_cam.py, cam_solid.py and hx_vision/ next to it.
Started over SSH it watches the connection: laptop gone for 2 s = stands still, 5 s = lies down gently, motors off.
The depth camera only counts solid things that stand on the floor, on any floor (cam_solid.py, test: sim/test_cam.py).

## Just stand still

    scp -O stand_hold.py robot_start.sh robot@192.168.1.10:~/
    bash ~/robot_start.sh --stand             # stands until Ctrl+C, then lies down; no sensors, no walking

## People check (LiDAR + camera, robot does not move)

    scp -O -r hx_vision person_cam.py people_check.py wander.py cam_sender.py cam_receiver.py robot_start.sh robot@192.168.1.10:~/
    bash ~/robot_start.sh --people            # robot stays as it is
    bash ~/robot_start.sh --people --stand    # robot stands up (needs stand_hold.py; never walks)

Page: http://192.168.1.10:8081 - people all around the robot, up to 4 m away.
green PERSON = the camera recognises a human (3 of 5 pictures), distance from the LiDAR;
blue person? = person-shaped for the LiDAR where the camera does not look (it sees 27 deg to
each side), or the camera is not sure yet, or too dark;
orange no = wrong shape, or the camera looks at it and sees no human.
The detector (hx_vision: YOLOX-tiny + onnxruntime) runs on the mini PC without internet
and installs nothing.

## explore.py: cover the whole floor by following a planned path

    cd $HOME\hexapod-code; git pull; scp -O wander.py explore.py people_check.py cam_sender.py cam_receiver.py robot_start.sh robot@192.168.1.10:~/
    bash ~/robot_start.sh --explore --minutes 20

Page: http://192.168.1.10:8080 - green = covered (it was within 2 m; COVER in explore.py), yellow = floor it still has to go
to, black = walls, blue = planned path, orange = stops, purple = low thing the
camera saw, red = robot at real size. Saved to ~/explore_map.png.

It plans one chunk (~8 m), follows it, and only changes it when something is in
the way: stop, look again 1 s, then go around and rejoin. wander.py is unchanged
but must be on the robot too. It does NOT see stairs going down, or glass.

Camera: cam_sender.py (Jetson) + cam_receiver.py (mini PC) replace the old camera
programs (always the newest picture). If they give no pictures, robot_start.sh uses
the old ones; `--old-camera` forces that. Speed and delay: /tmp/hx_camera_fast.log

Tests: sim/sim_ray.py (walls block the view), sim/test_people.py.

## Boxing for people

    bash ~/robot_start.sh --dance --box             # try the boxing alone (stands up, boxes, lies down; checks nothing!)
    bash ~/robot_start.sh --explore --minutes 20    # explores; boxes when it meets a person

While exploring, a person within 2.25 m and 75 deg left or right of straight ahead: stop on the path, turn to them, box towards them (Dobot's
boxing mode), turn back, go on along the same path (greet.py). It only boxes if 0.7 m ahead of the
nose and 30 deg to each side is clear (map, LiDAR, people); if not it backs up to 0.6 m, else
carries on and tries again further on. Seen only by the LiDAR (to the side): it turns so the camera
can look; not a human: carries on. One show per person until they were gone for 60 s.
`--no-dance` switches it off. Settings at the top of greet.py (NEAR, FRONT, ROOM, SIDE, AGAIN).
