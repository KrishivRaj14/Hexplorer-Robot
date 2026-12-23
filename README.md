# Hexplorer-Robot
Detailed overview of Hexplorer Dog project

## Run it (one window)

On the laptop, get the newest code onto the robot:

    cd $HOME\hexapod-code; git pull; scp -O wander.py robot_start.sh robot@192.168.1.10:~/

Then one SSH window to the mini PC (`ssh robot@192.168.1.10`, password 123):

    bash ~/robot_start.sh --minutes 10

It restarts the LiDAR on the Jetson, starts Fast-LIO, the camera and its receiver,
waits until all data arrives, then runs wander.py. Ctrl+C: the robot lies down,
then every sensor program it started is stopped. The first run asks once for the
Jetson password (123) to set up password-free login. Logs: /tmp/hx_*.log.
Live view: http://192.168.1.10:8080
