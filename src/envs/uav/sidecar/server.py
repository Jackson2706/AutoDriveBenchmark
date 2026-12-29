"""Sidecar process: serves SimCore to the SafeRL-side X500Env over a local socket.

Started by X500Env (never by hand during normal use):
    bash -c 'source scripts/uav/ros2_env.sh && exec python -u -m src.envs.uav.sidecar.server'
Protocol: multiprocessing.connection (stdlib), 127.0.0.1 only, authkey from ADB_SIDECAR_AUTHKEY.
Requests/replies are dicts of plain Python values. Errors are returned, never swallowed:
    {"ok": False, "error": "...", "sim_error": bool}
"""
import os
import sys
import traceback
from multiprocessing.connection import Listener

from src.envs.uav.sidecar.core import SensorTimeout, SimCore, SimError, TelemetryTimeout


def _plain(x):
    """Convert numpy scalars/arrays inside replies to plain Python."""
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if hasattr(x, "tolist"):
        return x.tolist()
    return x


def main():
    authkey = bytes.fromhex(os.environ["ADB_SIDECAR_AUTHKEY"])
    listener = Listener(("127.0.0.1", 0), authkey=authkey)
    print(f"ADB_SIDECAR_PORT {listener.address[1]}", flush=True)
    conn = listener.accept()
    core = None
    try:
        while True:
            try:
                req = conn.recv()
            except EOFError:
                break
            cmd = req.get("cmd")
            try:
                if cmd == "init":
                    core = SimCore(**req["kwargs"])
                    rep = {"origin": core.origin, "ground_z": core.ground_z, "dt": core.dt}
                elif cmd == "reset":
                    rep = core.reset(req["start"], req["yaw"], req["goal"], req.get("strategy", "land_teleport"),
                                     static=req.get("static", ()), moving=req.get("moving", ()))
                elif cmd == "step":
                    rep = core.step(req["velocity"], req["yaw_rate"])
                elif cmd == "snapshot":
                    rep = core.snapshot()
                elif cmd == "ping":
                    rep = {}
                elif cmd == "close":
                    conn.send({"ok": True})
                    break
                else:
                    raise ValueError(f"unknown command {cmd!r}")
                conn.send({"ok": True, **_plain(rep)})
            except Exception as e:  # report every failure to the env, with its type
                conn.send({"ok": False, "sim_error": isinstance(e, SimError), "sensor_timeout": isinstance(e, SensorTimeout),
                           "telemetry_timeout": isinstance(e, TelemetryTimeout),
                           "telemetry": _plain(getattr(e, "diag", None)),
                           "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()})
    finally:
        if core is not None:
            core.close()
        conn.close()
        listener.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
