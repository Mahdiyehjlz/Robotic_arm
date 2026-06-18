"""
UR5 trajectory + feedforward generator  (ALL-IN-ONE, Colab-ready).

This single script does BOTH stages and writes ONE file per joint:

    joint_1_with_tau.csv ... joint_6_with_tau.csv
    columns:  time | position | velocity | acceleration | tau

Both 20-sim filedata blocks in each CONTROL point at the SAME file:
    Position block -> column 2 (position)
    torque  block -> column 5 (tau)

STAGE 1  Jerk-limited S-curve (double-S) trajectory  -> position/velocity/accel
STAGE 2  Recursive Newton-Euler inverse dynamics      -> joint-side tau (feedforward)

Torques are pure joint-side RNE (NO gear ratio) because the 20-sim K block applies
the -1/n scaling. Dynamic parameters are the Macchelli values that match your 20-sim
Link blocks.

=========================  COLAB SETUP (IMPORTANT)  =========================
Robotics Toolbox needs NumPy < 2. Run this in a FIRST cell, let it restart, then
run this script in a SECOND cell:

    !pip install "numpy<2" roboticstoolbox-python
    import os; os.kill(os.getpid(), 9)      # forces a runtime restart

(The "session crashed" message after the restart is expected - just run the script.)
============================================================================

20-SIM ALIGNMENT
* Home angles are all 0 deg -> set every Integrate.theta_initial = 0 and PID.theta_ref = 0.
* The total move time is printed at the end -> set the 20-sim finish time to >= that.
* Use the implicit (Modified BDF) integration method in the simulator.
"""

from __future__ import annotations

import importlib
import math
import subprocess
import sys
from dataclasses import dataclass, field

import numpy as np


# --------------------------------------------------------------------------- #
#  Environment helpers
# --------------------------------------------------------------------------- #
def ensure_package(pip_name: str, import_name: str | None = None) -> None:
    try:
        importlib.import_module(import_name or pip_name)
    except ImportError:
        print(f"Installing '{pip_name}' ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", pip_name])


def resolve_output_dir(save_to_drive: bool, drive_subdir: str) -> str:
    if not save_to_drive:
        return "."
    try:
        from google.colab import drive  # type: ignore
        import os

        drive.mount("/content/drive")
        target = f"/content/drive/MyDrive/{drive_subdir}"
        os.makedirs(target, exist_ok=True)
        print(f"Outputs -> {target}")
        return target
    except Exception as exc:
        print(f"Drive not mounted ({exc}); writing to current directory.")
        return "."


# --------------------------------------------------------------------------- #
#  Configuration
# --------------------------------------------------------------------------- #
@dataclass
class RunConfig:
    # All joints start at 0. Target: a clean, non-singular pose that loads the
    # shoulder & elbow under gravity (so the feedforward is meaningful).
    home_angles_deg: list[float] = field(
        default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    )
    target_angles_deg: list[float] = field(
        default_factory=lambda: [-60.0, -75.0, 90.0, -105.0, -90.0, 45.0]
    )

    # Moderate / smooth limits (gentle on the harmonic drives), radian units.
    vel_max: float = 1.0      # rad/s   (~57 deg/s)
    acc_max: float = 2.0      # rad/s^2
    jerk_max: float = 12.0    # rad/s^3

    dt: float = 1.0e-3        # 1 kHz
    synchronize: bool = True  # all joints start & finish together (industrial PTP)

    gravity: float = 9.80665  # m/s^2, world -Z

    save_to_drive: bool = False
    drive_subdir: str = "ur5_csv"
    make_plots: bool = True


# --------------------------------------------------------------------------- #
#  STAGE 1 - double-S trajectory
# --------------------------------------------------------------------------- #
def plan_double_s(distance, v_max, a_max, j_max):
    h = distance  # > 0
    if v_max * j_max >= a_max**2:           # a_max reached
        Tj = a_max / j_max
        Ta = Tj + v_max / a_max
    else:                                   # a_max not reached
        Tj = math.sqrt(v_max / j_max)
        Ta = 2 * Tj
    if h >= v_max * Ta:                     # v_max reached (cruise phase)
        Tv = h / v_max - Ta
    else:                                   # v_max not reached
        Tv = 0.0
        if h >= 2 * a_max**3 / j_max**2:    # a_max still reached
            Tj = a_max / j_max
            Ta = Tj / 2 + math.sqrt((Tj / 2) ** 2 + h / a_max)
        else:                               # neither reached
            Tj = (h / (2 * j_max)) ** (1.0 / 3.0)
            Ta = 2 * Tj
    return Tj, Ta, Tv, 2 * Ta + Tv


def build_segments(Tj, Ta, Tv, j_max, sign):
    const_acc = max(0.0, Ta - 2 * Tj)
    durations = [Tj, const_acc, Tj, max(0.0, Tv), Tj, const_acc, Tj]
    jerks = [j * sign for j in (+j_max, 0.0, -j_max, 0.0, -j_max, 0.0, +j_max)]
    return durations, jerks


def evaluate_profile(query_t, durations, jerks, q0):
    seg_t0, seg_q, seg_v, seg_a, seg_j = [], [], [], [], []
    t0, q, v, a = 0.0, q0, 0.0, 0.0
    for d, J in zip(durations, jerks):
        seg_t0.append(t0); seg_q.append(q); seg_v.append(v); seg_a.append(a); seg_j.append(J)
        q = q + v * d + a * d**2 / 2 + J * d**3 / 6
        v = v + a * d + J * d**2 / 2
        a = a + J * d
        t0 += d
    total, fq, fv, fa = t0, q, v, a

    seg_t0 = np.asarray(seg_t0)
    qt = np.clip(np.asarray(query_t, float), 0.0, total)
    idx = np.clip(np.searchsorted(seg_t0, qt, side="right") - 1, 0, len(durations) - 1)
    loc = qt - seg_t0[idx]
    sq, sv, sa, sj = (np.array(x)[idx] for x in (seg_q, seg_v, seg_a, seg_j))
    q_arr = sq + sv * loc + sa * loc**2 / 2 + sj * loc**3 / 6
    v_arr = sv + sa * loc + sj * loc**2 / 2
    a_arr = sa + sj * loc
    done = qt >= total - 1e-12
    q_arr[done], v_arr[done], a_arr[done] = fq, fv, fa
    return q_arr, v_arr, a_arr


def generate_trajectory(cfg: RunConfig):
    home = np.deg2rad(cfg.home_angles_deg)
    target = np.deg2rad(cfg.target_angles_deg)

    plans = []
    for j in range(6):
        h = target[j] - home[j]
        if abs(h) < 1e-9:
            plans.append((None, None, home[j], 0.0)); continue
        Tj, Ta, Tv, T_min = plan_double_s(abs(h), cfg.vel_max, cfg.acc_max, cfg.jerk_max)
        durs, jerks = build_segments(Tj, Ta, Tv, cfg.jerk_max, math.copysign(1, h))
        plans.append((durs, jerks, home[j], T_min))

    T_sync = max((p[3] for p in plans), default=1.0) or 1.0
    t = np.arange(0.0, T_sync + cfg.dt / 2, cfg.dt)
    Q = np.zeros((len(t), 6)); V = np.zeros((len(t), 6)); A = np.zeros((len(t), 6))

    for j in range(6):
        durs, jerks, q0, T_min = plans[j]
        if durs is None:
            Q[:, j] = q0; continue
        k = (T_sync / T_min) if (cfg.synchronize and T_min > 0) else 1.0
        q, v, a = evaluate_profile(t / k, durs, jerks, q0)
        Q[:, j], V[:, j], A[:, j] = q, v / k, a / (k * k)

    print(f"S-curve total move time = {T_sync:.3f} s  "
          f"({'synchronized' if cfg.synchronize else 'asynchronous'}, "
          f"{len(t)} samples @ {1/cfg.dt:g} Hz).")
    print(f"-> set 20-sim finish time to >= {T_sync:.3f} s")
    return t, Q, V, A


# --------------------------------------------------------------------------- #
#  STAGE 2 - UR5 model + RNE feedforward
# --------------------------------------------------------------------------- #
def build_ur5(gravity):
    from roboticstoolbox import DHRobot, RevoluteDH

    links = [
        RevoluteDH(d=0.089159, a=0.0,      alpha=np.pi / 2),
        RevoluteDH(d=0.0,      a=-0.425,   alpha=0.0),
        RevoluteDH(d=0.0,      a=-0.39225, alpha=0.0),
        RevoluteDH(d=0.10915,  a=0.0,      alpha=np.pi / 2),
        RevoluteDH(d=0.09465,  a=0.0,      alpha=-np.pi / 2),
        RevoluteDH(d=0.0823,   a=0.0,      alpha=0.0),
    ]
    ur5 = DHRobot(links, name="UR5_Macchelli")
    ur5.gravity = np.array([0.0, 0.0, -gravity])

    inertias = [
        np.array([[0.0067, 0, 0],      [0, 0.0064, 0], [0, 0, 0.0067]]),
        np.array([[0.0149, 0, 0],      [0, 0.3564, 0], [0, 0, 0.3553]]),
        np.array([[0.0025, 0, 0.0034], [0, 0.0551, 0], [0.0034, 0, 0.0546]]),
        np.array([[0.0012, 0, 0],      [0, 0.0012, 0], [0, 0, 0.0009]]),
        np.array([[0.0012, 0, 0],      [0, 0.0012, 0], [0, 0, 0.0009]]),
        np.array([[0.0001, 0, 0],      [0, 0.0001, 0], [0, 0, 0.0001]]),
    ]
    masses = [3.7, 8.393, 2.33, 1.1219, 1.1219, 0.1879]
    coms = [
        np.array([0.0,    -0.02561, 0.00193]),
        np.array([0.2125,  0.0,     0.11336]),
        np.array([0.15,    0.0,     0.0265]),
        np.array([0.0,    -0.0018,  0.01634]),
        np.array([0.0,     0.0018,  0.01634]),
        np.array([0.0,     0.0,    -0.001159]),
    ]
    for link, I, m, r in zip(ur5.links, inertias, masses, coms):
        link.I, link.m, link.r = I, m, r
    return ur5


def compute_torques(ur5, Q, V, A):
    try:
        from tqdm import tqdm
        steps = tqdm(range(Q.shape[0]), desc="RNE", unit="step")
    except ImportError:
        steps = range(Q.shape[0])
    tau = np.empty_like(Q)
    for k in steps:
        tau[k] = ur5.rne(Q[k], V[k], A[k])
    return tau


# --------------------------------------------------------------------------- #
#  Output
# --------------------------------------------------------------------------- #
def save_outputs(cfg, out_dir, t, Q, V, A, tau):
    import os
    import pandas as pd

    written = []
    for j in range(6):
        frame = pd.DataFrame({
            "time": t, "position": Q[:, j], "velocity": V[:, j],
            "acceleration": A[:, j], "tau": tau[:, j],
        })
        path = os.path.join(out_dir, f"joint_{j + 1}_with_tau.csv")
        frame.to_csv(path, index=False)
        written.append(path)
        print(f"  Joint {j + 1}: {path}  (end {np.rad2deg(Q[-1, j]):+.1f} deg, "
              f"peak |tau| {np.max(np.abs(tau[:, j])):.2f} Nm)")
    if cfg.make_plots:
        _plot(out_dir, t, Q, V, A, tau)
    return written


def _plot(out_dir, t, Q, V, A, tau):
    import os
    import matplotlib.pyplot as plt

    for j in range(6):
        fig, ax = plt.subplots(4, 1, figsize=(8, 10), sharex=True)
        for a_, data, lbl in zip(ax, (Q, V, A, tau),
                                 ("Position [rad]", "Velocity [rad/s]",
                                  "Acceleration [rad/s^2]", "Torque [Nm]")):
            a_.plot(t, data[:, j], lw=2); a_.set_ylabel(lbl); a_.grid(True, lw=0.7)
        ax[-1].set_xlabel("Time [s]")
        fig.suptitle(f"Joint {j + 1} - S-curve trajectory & feedforward torque")
        fig.tight_layout(rect=[0, 0.03, 1, 0.96])
        fig.savefig(os.path.join(out_dir, f"joint_{j + 1}_plot.png")); plt.close(fig)


# --------------------------------------------------------------------------- #
#  Orchestration
# --------------------------------------------------------------------------- #
def run(cfg: RunConfig = RunConfig()):
    ensure_package("roboticstoolbox-python", "roboticstoolbox")
    ensure_package("pandas")
    ensure_package("tqdm")

    out_dir = resolve_output_dir(cfg.save_to_drive, cfg.drive_subdir)

    print("Stage 1: generating S-curve trajectory ...")
    t, Q, V, A = generate_trajectory(cfg)

    print("Stage 2: building UR5 and computing feedforward torques ...")
    ur5 = build_ur5(cfg.gravity)
    tau = compute_torques(ur5, Q, V, A)

    print("Saving ...")
    written = save_outputs(cfg, out_dir, t, Q, V, A, tau)

    if not cfg.save_to_drive:
        try:
            from google.colab import files  # type: ignore
            import shutil
            shutil.make_archive("ur5_csvs", "zip", out_dir)
            files.download("ur5_csvs.zip")
        except Exception:
            pass

    print("\nDone. In 20-sim: point BOTH filedata blocks of each CONTROL at the same "
          "joint_i_with_tau.csv (Position=col 2, torque=col 5), set every "
          "theta_initial=0 and theta_ref=0, and set finish time to the move time above.")
    return t, Q, V, A, tau


if __name__ == "__main__":
    run()
