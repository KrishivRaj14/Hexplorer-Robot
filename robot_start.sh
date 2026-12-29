#!/bin/bash
# robot_start.sh - make sure every sensor is running, then run wander.py.
# One window instead of four. Run it on the mini PC:
#
#   bash ~/robot_start.sh                     # explore for 5 minutes
#   bash ~/robot_start.sh --minutes 10        # options go on to wander.py
#   bash ~/robot_start.sh --roam              # walk to open space, dodge things, box at people (roam.py)
#   bash ~/robot_start.sh --stand             # ONLY stand still until Ctrl+C (no sensors, no walking)
#   bash ~/robot_start.sh --check --stand     # stand up and look, no walking
#   bash ~/robot_start.sh --no-camera         # LiDAR only
#   bash ~/robot_start.sh --restart-sensors   # restart the sensors even if they work
#   bash ~/robot_start.sh --stop-sensors      # just turn all sensors off, then quit
#   bash ~/robot_start.sh --explore           # explore.py: map, planned path, cover all floor,
#                                             # boxes for people within 2.25 m (--no-dance: off)
#   bash ~/robot_start.sh --dance             # try the dance alone (--dance --box: boxing)
#   bash ~/robot_start.sh --old-camera        # use the previous owner's (slower) camera programs
#   bash ~/robot_start.sh --warehouse         # run the simple warehouse.py instead of wander.py
#   bash ~/robot_start.sh --people            # people_check.py: find people with the LiDAR (no moving)
#   bash ~/robot_start.sh --people --stand    # same, but the robot stands up (never walks)
#
# The sensors STAY ON after wander.py ends, so the next run starts in seconds:
#   * sensor already sending data -> used as it is
#   * sensor not sending data     -> (re)started
# Steps:
#   1. password-free login to the Jetson (asks for its password once, ever)
#   2. LiDAR + position: if no data, restart the LiDAR driver on the Jetson
#      (same as lidar_fix.sh) and Fast-LIO here          log: /tmp/hx_fastlio.log
#   3. camera: if no data, start it on the Jetson         log there: /tmp/hx_camera.log
#      and the receiver here                              log: /tmp/hx_camera_rx.log
#   4. run wander.py (Ctrl+C: the robot lies down; the sensors keep running)

JETSON=robot@192.168.1.20
# the address the laptop used to log in (cable or Wi-Fi): the web pages are there
HERE=$(echo "$SSH_CONNECTION" | awk '{print $3}'); HERE=${HERE:-192.168.1.10}
SSH="ssh -o BatchMode=yes -o ConnectTimeout=5"
USE_CAMERA=1
RESTART=0
DANCE=1
OLD_CAMERA=0
STOP_ONLY=0
SCRIPT=wander.py
WANDER_ARGS=()
for a in "$@"; do
    case "$a" in
        --restart-sensors) RESTART=1 ;;
        --stop-sensors)    STOP_ONLY=1 ;;
        --explore)         SCRIPT=explore.py ;;
        --roam)            SCRIPT=roam.py ;;
        --old-camera)      OLD_CAMERA=1 ;;
        --warehouse)       SCRIPT=warehouse.py ;;
        --dance)           SCRIPT=dance.py ;;
        --no-dance)        DANCE=0 ;;
        --people)          SCRIPT=people_check.py ;;
        --no-camera)       USE_CAMERA=0; WANDER_ARGS+=("$a") ;;
        *)                 WANDER_ARGS+=("$a") ;;
    esac
done

say() { echo "[robot_start] $*"; }
fail() { say "PROBLEM: $*"; exit 1; }

# --stand on its own: only stand until Ctrl+C, no sensors needed
if [ $# = 1 ] && [ "$1" = --stand ]; then
    [ -f ~/stand_hold.py ] || fail "~/stand_hold.py is not on the robot - copy it over with scp first"
    source /opt/ros/humble/setup.bash
    source ~/robot_controller_release/ros2_packages/setup.bash
    export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
    exec python3 ~/stand_hold.py
fi

# start a program in the background, detached (keeps running after this
# script and the SSH window close); its process group id goes to a .pid file
start_bg() {   # start_bg NAME COMMAND...
    local name=$1; shift
    PYTHONUNBUFFERED=1 setsid nohup bash -c "$*" > "/tmp/hx_$name.log" 2>&1 < /dev/null &
    echo $! > "/tmp/hx_$name.pid"
}
stop_bg() {    # stop_bg NAME [extra pkill pattern]
    local name=$1 pat=$2
    if [ -f "/tmp/hx_$name.pid" ]; then
        local p; p=$(cat "/tmp/hx_$name.pid")
        kill -- -"$p" 2>/dev/null; sleep 1; kill -9 -- -"$p" 2>/dev/null
        rm -f "/tmp/hx_$name.pid"
    fi
    [ -n "$pat" ] && pkill -f "$pat" 2>/dev/null
}

# does a ROS topic deliver a message within SECONDS? (sensor side uses CycloneDDS)
has_data() {   # has_data SECONDS TOPIC
    local end=$((SECONDS + $1))
    while :; do
        if ( source /opt/ros/humble/setup.bash
             export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
             timeout 6 ros2 topic echo --once --no-arr "$2" ) > /dev/null 2>&1; then
            return 0
        fi
        [ $SECONDS -ge "$end" ] && return 1
        sleep 1
    done
}

stop_camera() {
    stop_bg camera_rx depth_bridge_receiver.py
    stop_bg camera_fast cam_receiver.py
    $SSH -n $JETSON 'pkill -f "[c]am_sender.py"; pkill -f "[r]ealsense_depth_tcp_publisher.py"' 2>/dev/null
}
# the new camera programs: always the newest picture, no queue
start_fast_camera() {
    [ -f ~/cam_sender.py ] && [ -f ~/cam_receiver.py ] || { say "cam_sender.py / cam_receiver.py not on the robot"; return 1; }
    $SSH $JETSON 'cat > ~/cam_sender.py' < ~/cam_sender.py || return 1
    $SSH $JETSON 'bash -s' <<'JEOF'
source /opt/ros/humble/setup.bash
export LD_LIBRARY_PATH=/usr/local/lib:$LD_LIBRARY_PATH
export PYTHONPATH=/usr/local/lib/python3.10/dist-packages:$PYTHONPATH
setsid nohup python3 ~/cam_sender.py > /tmp/hx_camera.log 2>&1 < /dev/null &
JEOF
    start_bg camera_fast "source /opt/ros/humble/setup.bash; \
        export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp; python3 ~/cam_receiver.py"
    cat ~/cam_sender.py ~/cam_receiver.py | cksum > /tmp/hx_camera_version
    has_data 20 /camera/depth/image_raw
}
stop_lidar() {
    stop_bg fastlio start_fastlio.sh
}

# ---- 1. password-free login to the Jetson (once)
if ! $SSH -n $JETSON true 2>/dev/null; then
    say "one-time setup: password-free login to the Jetson."
    say "Type the Jetson's password when asked."
    [ -f ~/.ssh/id_ed25519 ] || ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519 -q
    ssh-copy-id -o ConnectTimeout=5 -i ~/.ssh/id_ed25519.pub $JETSON >/dev/null || \
        fail "could not log in to the Jetson (192.168.1.20). Is it on?"
    $SSH -n $JETSON true || fail "password-free login still not working"
    say "password-free login to the Jetson: OK"
fi

if [ "$STOP_ONLY" = 1 ]; then
    say "turning all sensors off..."
    stop_camera
    stop_lidar
    say "done (the LiDAR driver on the Jetson stays up; it is restarted when needed)."
    exit 0
fi
if [ "$RESTART" = 1 ]; then
    say "--restart-sensors: turning the sensors off first"
    stop_camera
    stop_lidar
fi

# ---- 2. LiDAR + position
say "checking LiDAR and position..."
if has_data 3 /lidar_odometry/pose && has_data 3 /livox/lidar; then
    say "LiDAR + position: already running, OK"
else
    say "not running: restarting the LiDAR driver on the Jetson..."
    stop_lidar
    $SSH $JETSON 'bash -s' > /tmp/hx_lidar_restart.log 2>&1 <<'JEOF'
pkill -f livox_lidar_node; pkill -f livox_tcp_bridge.py; pkill -f "ros2 launch livox"
sleep 3
pkill -9 -f livox_lidar_node; sleep 1
bash /home/robot/jetson_services.sh
sleep 6
tail -5 /tmp/livox_driver.log
JEOF
    grep -q "bind failed\|Init Failed" /tmp/hx_lidar_restart.log && \
        fail "LiDAR driver failed to start (see /tmp/hx_lidar_restart.log). Run this script again."
    say "starting Fast-LIO (takes ~15 s)..."
    start_bg fastlio "bash ~/hexplorer/scripts/start_fastlio.sh"
    has_data 60 /livox/lidar || \
        fail "no LiDAR data after 60 s (see /tmp/hx_fastlio.log). Run with --restart-sensors."
    say "LiDAR data: OK"
    has_data 60 /lidar_odometry/pose || \
        fail "no position from Fast-LIO after 60 s (see /tmp/hx_fastlio.log). Run with --restart-sensors."
    say "position (Fast-LIO): OK"
fi

# ---- 3. camera
if [ "$USE_CAMERA" = 1 ]; then
    say "checking the camera..."
    # the new camera did not work earlier (since boot): stay with the old one
    [ "$RESTART" = 1 ] && rm -f /tmp/hx_fast_camera_failed
    [ -f /tmp/hx_fast_camera_failed ] && OLD_CAMERA=1
    FAST_ON=0; pgrep -f cam_receiver.py > /dev/null && FAST_ON=1
    # a newer camera program was copied over: restart the camera only
    if [ "$FAST_ON" = 1 ] && [ "$(cat ~/cam_sender.py ~/cam_receiver.py | cksum)" != "$(cat /tmp/hx_camera_version 2>/dev/null)" ]; then
        say "the camera program was updated: restarting the camera once"
        stop_camera; FAST_ON=0
    fi
    if [ "$FAST_ON" != "$OLD_CAMERA" ] && has_data 3 /camera/depth/image_raw; then
        say "camera: already running, OK"
    elif [ "$OLD_CAMERA" = 0 ] && { say "starting the camera (new, less delay)..."; stop_camera; sleep 2; start_fast_camera; }; then
        say "camera data: OK"
    else
        [ "$OLD_CAMERA" = 0 ] && {
            say "the new camera program gave no pictures; its messages:"
            $SSH -n $JETSON 'tail -5 /tmp/hx_camera.log'; tail -3 /tmp/hx_camera_fast.log 2>/dev/null
            touch /tmp/hx_fast_camera_failed
            say "using the old one instead"; }
        stop_camera; sleep 2
        $SSH $JETSON 'bash -s' <<'JEOF'
source /opt/ros/humble/setup.bash
export LD_LIBRARY_PATH=/usr/local/lib:$LD_LIBRARY_PATH
export PYTHONPATH=/usr/local/lib/python3.10/dist-packages:$PYTHONPATH
setsid nohup python3 /home/robot/realsense_depth_tcp_publisher.py > /tmp/hx_camera.log 2>&1 < /dev/null &
JEOF
        sleep 4
        start_bg camera_rx "source /opt/ros/humble/setup.bash; \
            export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp; \
            python3 ~/hexplorer/bridges/depth_bridge_receiver.py"
        has_data 40 /camera/depth/image_raw || \
            fail "no camera data after 40 s. Check the camera cable, or run with --no-camera"
        say "camera data: OK"
    fi
fi

# ---- 4. run wander.py (the sensors keep running afterwards)
say "all sensors running. Live view: http://$HERE:8080"
say "starting $SCRIPT ${WANDER_ARGS[*]}"
source /opt/ros/humble/setup.bash
if [ "$SCRIPT" = people_check.py ]; then
    export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp      # sensors only, no robot control
    say "people picture: http://$HERE:8081"
else
    source ~/robot_controller_release/ros2_packages/setup.bash
    export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
fi
[ "$SCRIPT" = wander.py ] || [ "$SCRIPT" = warehouse.py ] || [ -f ~/wander.py ] || fail "~/wander.py is needed too"
[ -f ~/"$SCRIPT" ] || fail "~/$SCRIPT is not on the robot - copy it over with scp first"
if [ "$SCRIPT" = people_check.py ] && [[ " ${WANDER_ARGS[*]} " == *" --stand "* ]]; then
    # stand_hold.py stands and holds still; Ctrl+C: it lies down, damping, and
    # only then the detector is stopped
    [ -f ~/stand_hold.py ] || fail "~/stand_hold.py is not on the robot - copy it over with scp first"
    python3 ~/people_check.py &
    PEOPLE=$!
    trap : INT                      # Ctrl+C goes to stand_hold.py; this script waits for it
    trap 'kill $PEOPLE 2>/dev/null' EXIT
    say "the robot STANDS UP now (it does not walk). Ctrl+C: it lies down."
    ( source ~/robot_controller_release/ros2_packages/setup.bash
      export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
      exec python3 ~/stand_hold.py )
elif { [ "$SCRIPT" = explore.py ] || [ "$SCRIPT" = roam.py ]; } && [ "$DANCE" = 1 ]; then
    # people_check.py finds the people, with low priority: walking comes first
    GREEN=""; if [ "$SCRIPT" = roam.py ]; then GREEN=--green; fi      # only sure ones
    [ "$SCRIPT" != roam.py ] || [ -f ~/cam_solid.py ] || fail "~/cam_solid.py is not on the robot - copy it over with scp first"
    for f in people_check.py person_cam.py greet.py dance.py; do
        [ -f ~/$f ] || fail "~/$f is not on the robot - copy all files over with scp first"
    done
    ( export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp; exec nice -n 10 python3 ~/people_check.py --light $GREEN ) > /tmp/hx_people.log 2>&1 &
    PEOPLE=$!
    trap : INT
    trap 'kill $PEOPLE 2>/dev/null' EXIT
    say "people page: http://$HERE:8081"
    python3 ~/"$SCRIPT" "${WANDER_ARGS[@]}"
else
    python3 ~/"$SCRIPT" "${WANDER_ARGS[@]}"
fi
say "$SCRIPT finished. Sensors are still on (turn off: bash ~/robot_start.sh --stop-sensors)."
