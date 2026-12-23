#!/bin/bash
# robot_start.sh - start every sensor, wait until the data flows, then run
# wander.py. One window instead of four. Run it on the mini PC:
#
#   bash ~/robot_start.sh                 # explore for 5 minutes
#   bash ~/robot_start.sh --minutes 10    # anything after the script name goes to wander.py
#   bash ~/robot_start.sh --check --stand # stand up and look, no walking
#   bash ~/robot_start.sh --no-camera     # LiDAR only (does not start the camera)
#
# What it does:
#   1. password-free login to the Jetson (asks for its password once, ever)
#   2. restarts the LiDAR driver on the Jetson (same as lidar_fix.sh)
#   3. starts Fast-LIO (LiDAR + IMU receivers, position)     log: /tmp/hx_fastlio.log
#   4. starts the camera on the Jetson                        log on the Jetson: /tmp/hx_camera.log
#      and the camera receiver here                           log: /tmp/hx_camera_rx.log
#   5. waits until LiDAR, position and camera data arrive
#   6. runs wander.py; when it ends (time up, Ctrl+C) it stops everything it started.
# Ctrl+C at any time: the robot lies down (wander.py does that), then all stops.

JETSON=robot@192.168.1.20
WANDER_ARGS=("$@")
USE_CAMERA=1
for a in "$@"; do [ "$a" = "--no-camera" ] && USE_CAMERA=0; done

say() { echo "[robot_start] $*"; }
fail() { say "PROBLEM: $*"; cleanup; exit 1; }

PIDS=()
cleanup() {
    trap - EXIT INT TERM
    say "stopping the sensor programs..."
    for p in "${PIDS[@]}"; do kill -- -"$p" 2>/dev/null; done      # each runs in its own group
    sleep 1
    for p in "${PIDS[@]}"; do kill -9 -- -"$p" 2>/dev/null; done
    if [ "$USE_CAMERA" = 1 ]; then
        ssh -n -o BatchMode=yes -o ConnectTimeout=5 $JETSON \
            'pkill -f realsense_depth_tcp_publisher.py' 2>/dev/null
    fi
    say "done."
}
trap cleanup EXIT
trap 'exit 130' INT TERM

# start a program in the background, in its own process group, with a log
start_bg() {   # start_bg LOGFILE COMMAND...
    local log=$1; shift
    PYTHONUNBUFFERED=1 setsid bash -c "$*" > "$log" 2>&1 < /dev/null &
    PIDS+=($!)
}

# wait until a ROS topic delivers a message (sensor side uses CycloneDDS)
wait_topic() {   # wait_topic SECONDS TOPIC WHAT
    local t=$1 topic=$2 what=$3 end=$((SECONDS + $1))
    while [ $SECONDS -lt $end ]; do
        if ( source /opt/ros/humble/setup.bash
             export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
             timeout 8 ros2 topic echo --once --no-arr "$topic" ) > /dev/null 2>&1; then
            say "$what: OK"; return 0
        fi
        sleep 1
    done
    return 1
}

# ---- 1. password-free login to the Jetson (once)
if ! ssh -n -o BatchMode=yes -o ConnectTimeout=5 $JETSON true 2>/dev/null; then
    say "one-time setup: password-free login to the Jetson."
    say "Type the Jetson's password (123) when asked."
    [ -f ~/.ssh/id_ed25519 ] || ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519 -q
    ssh-copy-id -o ConnectTimeout=5 -i ~/.ssh/id_ed25519.pub $JETSON >/dev/null || \
        fail "could not log in to the Jetson (192.168.1.20). Is it on?"
    ssh -n -o BatchMode=yes -o ConnectTimeout=5 $JETSON true || fail "password-free login still not working"
    say "password-free login to the Jetson: OK"
fi

# ---- 2. restart the LiDAR driver on the Jetson (it often fails at boot)
say "restarting the LiDAR driver on the Jetson..."
ssh -o BatchMode=yes -o ConnectTimeout=5 $JETSON 'bash -s' > /tmp/hx_lidar_restart.log 2>&1 <<'JEOF'
pkill -f livox_lidar_node; pkill -f livox_tcp_bridge.py; pkill -f "ros2 launch livox"
sleep 3
pkill -9 -f livox_lidar_node; sleep 1
bash /home/robot/jetson_services.sh
sleep 6
tail -5 /tmp/livox_driver.log
JEOF
grep -q "bind failed\|Init Failed" /tmp/hx_lidar_restart.log && \
    fail "LiDAR driver failed to start (see /tmp/hx_lidar_restart.log). Run this script again."
say "LiDAR driver restarted"

# ---- 3. Fast-LIO (LiDAR + IMU receivers + position)
pkill -f depth_bridge_receiver.py 2>/dev/null
say "starting Fast-LIO (takes ~15 s)..."
start_bg /tmp/hx_fastlio.log "bash ~/hexplorer/scripts/start_fastlio.sh"
wait_topic 60 /livox/lidar "LiDAR data" || \
    fail "no LiDAR data after 60 s (see /tmp/hx_fastlio.log). Run this script again."
wait_topic 60 /lidar_odometry/pose "position (Fast-LIO)" || \
    fail "no position from Fast-LIO after 60 s (see /tmp/hx_fastlio.log)"

# ---- 4. camera on the Jetson + receiver here
if [ "$USE_CAMERA" = 1 ]; then
    say "starting the camera on the Jetson..."
    ssh -o BatchMode=yes -o ConnectTimeout=5 $JETSON 'bash -s' <<'JEOF'
pkill -f realsense_depth_tcp_publisher.py; sleep 1
source /opt/ros/humble/setup.bash
export LD_LIBRARY_PATH=/usr/local/lib:$LD_LIBRARY_PATH
export PYTHONPATH=/usr/local/lib/python3.10/dist-packages:$PYTHONPATH
setsid nohup python3 /home/robot/realsense_depth_tcp_publisher.py > /tmp/hx_camera.log 2>&1 < /dev/null &
JEOF
    sleep 4
    start_bg /tmp/hx_camera_rx.log "source /opt/ros/humble/setup.bash; \
        export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp; \
        python3 ~/hexplorer/bridges/depth_bridge_receiver.py"
    wait_topic 40 /camera/depth/image_raw "camera data" || \
        fail "no camera data after 40 s. Check the camera cable, or run with --no-camera"
fi

# ---- 5. run wander.py
say "all sensors running. Live view: http://192.168.1.10:8080"
say "starting wander.py ${WANDER_ARGS[*]}"
source /opt/ros/humble/setup.bash
source ~/robot_controller_release/ros2_packages/setup.bash
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
python3 ~/wander.py "${WANDER_ARGS[@]}"
say "wander.py finished."
