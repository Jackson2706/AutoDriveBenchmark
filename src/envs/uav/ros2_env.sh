
#!/usr/bin/env bash

# AutoDriveBenchmark ROS 2 sidecar runtime.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"

export GZ_IP=127.0.0.1
export GZ_PARTITION=autodrivebenchmark

export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_DOMAIN_ID=0

# Avoid importing packages from SafeRL.
unset PYTHONHOME
unset PYTHONPATH

case "$(uname -s)" in

    Linux)
        # Ubuntu / WSL2
        export PATH="/usr/bin:/bin:$PATH"

        if [ ! -f /opt/ros/humble/setup.bash ]; then
            echo "ROS 2 Humble not installed" >&2
            return 1
        fi

        source /opt/ros/humble/setup.bash || return 1
        ;;

    Darwin)
        # Apple Silicon macOS
        CONDA_BASE="$(conda info --base)" || return 1

        source "$CONDA_BASE/etc/profile.d/conda.sh" || return 1
        conda activate ros2_px4 || return 1

        PY_VERSION="$(python3 -c \
            'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"

        BREW_PREFIX="$(brew --prefix)"

        GZ_PACKAGE="$BREW_PREFIX/lib/python$PY_VERSION/site-packages/gz"
        GZ_PYTHON="$ROOT/dependencies/gz_python/$PY_VERSION"

        if [ ! -d "$GZ_PACKAGE" ]; then
            echo "Gazebo Python bindings not found" >&2
            return 1
        fi

        mkdir -p "$GZ_PYTHON"
        ln -sfn "$GZ_PACKAGE" "$GZ_PYTHON/gz"

        export PYTHONPATH="$GZ_PYTHON${PYTHONPATH:+:$PYTHONPATH}"

        export DYLD_FALLBACK_LIBRARY_PATH="$BREW_PREFIX/lib${DYLD_FALLBACK_LIBRARY_PATH:+:$DYLD_FALLBACK_LIBRARY_PATH}"
        ;;

    *)
        echo "Unsupported operating system" >&2
        return 1
        ;;
esac

# Load firmware-matched PX4 ROS messages.
ROS_WS="$ROOT/dependencies/ros2_ws/install/setup.bash"

if [ ! -f "$ROS_WS" ]; then
    echo "PX4 ROS workspace not built: $ROS_WS" >&2
    return 1
fi

source "$ROS_WS" || return 1
