
#!/usr/bin/env bash

set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"

PX4_DIR="${PX4_DIR:-$ROOT/dependencies/PX4-Autopilot}"
PX4_BUILD="$PX4_DIR/build/px4_sitl_default"
PX4_BIN="$PX4_BUILD/bin"
PX4_ROOTFS="$PX4_BUILD/rootfs"

AGENT="$ROOT/dependencies/Micro-XRCE-DDS-Agent/install/bin/MicroXRCEAgent"

RUN_DIR="$ROOT/results/uav_sim"
LOCK_DIR="$RUN_DIR/launcher.lock"
READY_FILE="$RUN_DIR/dds_synct.ready"

HEADLESS_MODE=0
WORLD_FILE="$ROOT/assets/uav/worlds/x500_nav.sdf"
MODELS_DIR=""
MODEL="x500"
DDS_SYNCT=0

PIDS=()

export GZ_IP=127.0.0.1
export GZ_PARTITION=autodrivebenchmark
export ROS_DOMAIN_ID=0

export RMW_IMPLEMENTATION=rmw_fastrtps_cpp


fail() {
    echo "ERROR: $*" >&2
    exit 1
}


cleanup() {
    trap - EXIT INT TERM

    echo "Stopping simulator processes..."

    # Stop only processes started by this launcher.
    for ((i=${#PIDS[@]}-1; i>=0; i--)); do
        kill -TERM "${PIDS[$i]}" 2>/dev/null || true
    done

    sleep 3

    for pid in "${PIDS[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
            kill -KILL "$pid" 2>/dev/null || true
        fi

        wait "$pid" 2>/dev/null || true
    done

    rm -f "$LOCK_DIR/stop"
    rmdir "$LOCK_DIR" 2>/dev/null || true

    echo "Simulator stopped."
}


stop_simulator() {
    if [ -d "$LOCK_DIR" ]; then
        touch "$LOCK_DIR/stop"
        echo "Simulator shutdown requested."
    else
        echo "Simulator is not running."
    fi
}


check_children() {
    for pid in "${PIDS[@]}"; do
        kill -0 "$pid" 2>/dev/null ||
            fail "Simulator process $pid exited"
    done
}


check_stop() {
    if [ -f "$LOCK_DIR/stop" ]; then
        exit 0
    fi
}


configure_dds() {
    echo "Configuring DDS for fixed-step simulation..."

    # Change the runtime default rather than using
    # a persistent user parameter override.
    timeout 10 "$PX4_BIN/px4-param" \
        set-default UXRCE_DDS_SYNCT "$DDS_SYNCT"

    # Verify that the effective value is correct.
    timeout 10 "$PX4_BIN/px4-param" \
        compare UXRCE_DDS_SYNCT "$DDS_SYNCT"

    timeout 10 "$PX4_BIN/px4-uxrce_dds_client" stop

    timeout 10 "$PX4_BIN/px4-uxrce_dds_client" \
        start -t udp -h 127.0.0.1 -p 8888

    echo "DDS configuration completed."
}


start_simulator() {

    [ "$(uname -s)" = "Linux" ] ||
        fail "This launcher version targets Linux/WSL"

    [ -z "${PX4_SIM_SPEED_FACTOR:-}" ] ||
        fail "PX4_SIM_SPEED_FACTOR must not be set"

    [ -x "$PX4_BIN/px4" ] ||
        fail "PX4 SITL is not built"

    [ -x "$PX4_BIN/px4-param" ] ||
        fail "PX4 parameter client not found"

    [ -x "$PX4_BIN/px4-uxrce_dds_client" ] ||
        fail "PX4 DDS client not found"

    [ -x "$AGENT" ] ||
        fail "Micro XRCE-DDS Agent not found"

    [ -f "$WORLD_FILE" ] ||
        fail "World file not found: $WORLD_FILE"

    [ -f "$PX4_ROOTFS/gz_env.sh" ] ||
        fail "PX4 Gazebo environment not found"

    command -v gz >/dev/null ||
        fail "Gazebo not installed"

    command -v timeout >/dev/null ||
        fail "timeout command not available"

    mkdir -p "$RUN_DIR"

    # Only one simulator instance is supported.
    mkdir "$LOCK_DIR" 2>/dev/null ||
        fail "Simulator lock exists: $LOCK_DIR"

    trap cleanup EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM

    if pgrep -x px4 >/dev/null 2>&1; then
        fail "Another PX4 process is running"
    fi

    echo "pending" > "$READY_FILE"

    WORLD_NAME="$(/usr/bin/python3 -c '
import sys
import xml.etree.ElementTree as ET

world = ET.parse(sys.argv[1]).getroot().find("world")
print(world.attrib["name"])
' "$WORLD_FILE")"

    cd "$PX4_ROOTFS"

    source ./gz_env.sh

    if [ -n "$MODELS_DIR" ]; then

        [ -f "$MODELS_DIR/$MODEL/model.sdf" ] ||
            fail "Generated UAV model not found"

        export GZ_SIM_RESOURCE_PATH="$MODELS_DIR${GZ_SIM_RESOURCE_PATH:+:$GZ_SIM_RESOURCE_PATH}"

        export PX4_GZ_MODELS="$MODELS_DIR"
    fi

    # Prevent inherited model and home-position
    # settings from overriding the benchmark.
    unset PX4_GZ_MODEL_NAME
    unset PX4_GZ_MODEL_POSE
    unset PX4_HOME_LAT PX4_HOME_LON PX4_HOME_ALT

    if gz topic -l | grep -qE '^/world/.*/clock$'; then
        fail "A Gazebo world is already running in this partition"
    fi

    echo "Starting Micro XRCE-DDS Agent..."

    "$AGENT" udp4 -p 8888 \
        > "$RUN_DIR/agent.log" 2>&1 &

    PIDS+=("$!")

    echo "Starting Gazebo server..."

    GZ_ARGS=(-v 4 -r -s)

    # True headless rendering on Linux without
    # a graphical display.
    if [ "$HEADLESS_MODE" -eq 1 ] &&
       [ -z "${DISPLAY:-}" ] &&
       [ -z "${WAYLAND_DISPLAY:-}" ]; then

        GZ_ARGS+=(--headless-rendering)
    fi

    gz sim "${GZ_ARGS[@]}" "$WORLD_FILE" \
        > "$RUN_DIR/gazebo.log" 2>&1 &

    PIDS+=("$!")

    echo "Waiting for Gazebo world: $WORLD_NAME"

    WORLD_READY=0

    for ((i=0; i<60; i++)); do

        check_stop
        check_children

        if gz service -i \
            --service "/world/$WORLD_NAME/scene/info" \
            2>&1 | grep -q "Service providers"; then

            WORLD_READY=1
            break
        fi

        sleep 1
    done

    [ "$WORLD_READY" -eq 1 ] ||
        fail "Gazebo world startup timed out"

    echo "Starting PX4 SITL..."

    export HEADLESS=1
    export PX4_SIMULATOR=gz
    export PX4_SYS_AUTOSTART=4001
    export PX4_GZ_STANDALONE=1
    export PX4_GZ_WORLD="$WORLD_NAME"
    export PX4_SIM_MODEL="gz_$MODEL"

    export PX4_UXRCE_DDS_PORT=8888
    export PX4_UXRCE_DDS_NS=""

    "$PX4_BIN/px4" -d \
        > "$RUN_DIR/px4.log" 2>&1 &

    PIDS+=("$!")

    echo "Waiting for PX4 startup..."

    PX4_READY=0

    for ((i=0; i<60; i++)); do

        check_stop
        check_children

        if grep -q "Startup script returned successfully" \
            "$RUN_DIR/px4.log"; then

            PX4_READY=1
            break
        fi

        sleep 1
    done

    [ "$PX4_READY" -eq 1 ] ||
        fail "PX4 startup timed out"

    if ! configure_dds; then
        echo "failed" > "$READY_FILE"
        fail "DDS configuration failed"
    fi

    check_children

    if [ "$HEADLESS_MODE" -eq 0 ]; then

        echo "Starting Gazebo GUI..."

        gz sim -g \
            > "$RUN_DIR/gazebo_gui.log" 2>&1 &

        PIDS+=("$!")
    fi

    echo "ready" > "$READY_FILE"

    echo "Simulator ready."
    echo "World: $WORLD_NAME"
    echo "Model: $MODEL"
    echo "Logs: $RUN_DIR"

    while true; do
        check_stop
        check_children
        sleep 0.5
    done
}


COMMAND="${1:-}"

case "$COMMAND" in

    start)
        shift

        while [ "$#" -gt 0 ]; do

            case "$1" in

                --headless)
                    HEADLESS_MODE=1
                    shift
                    ;;

                --world-file)
                    WORLD_FILE="$2"
                    shift 2
                    ;;

                --models-dir)
                    MODELS_DIR="$2"
                    shift 2
                    ;;

                --model)
                    MODEL="$2"
                    shift 2
                    ;;

                --dds-synct)
                    DDS_SYNCT="$2"
                    shift 2
                    ;;

                *)
                    fail "Unknown argument: $1"
                    ;;
            esac
        done

        WORLD_FILE="$(realpath "$WORLD_FILE")"

        if [ -n "$MODELS_DIR" ]; then
            MODELS_DIR="$(realpath "$MODELS_DIR")"
        fi

        start_simulator
        ;;

    stop)
        stop_simulator
        ;;

    *)
        echo "Usage: $0 start [options] | stop"
        exit 1
        ;;
esac
