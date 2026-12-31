"""
trajectory.py -- Standalone, reusable trajectory-generation module (Task 5 / Deliverable 6).
No dependency on the robot model, so it can be reused for any manipulator.

Time scalings s(t): 0 -> 1 over duration T, each returns (s, s_dot, s_ddot):
  * cubic_scalar      s = 3u^2 - 2u^3                (zero end velocity)
  * quintic_scalar    s = 10u^3 - 15u^4 + 6u^5       (zero end velocity AND acceleration)
  * trapezoid_scalar  accel - cruise - decel (LSPB)  (constant cruise velocity)
Trajectories:
  * joint_trajectory(q_list, T_seg)  -> joint positions, velocities, accelerations, time
  * cartesian_line(T0, T1, T_seg)    -> poses + linear/angular velocity and acceleration, time
  * min_duration(...)                -> shortest segment time that respects velocity/acceleration limits
"""
import numpy as np


def cubic_scalar(t, T):
    u = np.clip(np.asarray(t, float) / T, 0, 1)
    s = 3*u**2 - 2*u**3
    v = (6*u - 6*u**2) / T
    a = (6 - 12*u) / T**2
    return s, v, a


def quintic_scalar(t, T):
    u = np.clip(np.asarray(t, float) / T, 0, 1)
    s = 10*u**3 - 15*u**4 + 6*u**5
    v = (30*u**2 - 60*u**3 + 30*u**4) / T
    a = (60*u - 180*u**2 + 120*u**3) / T**2
    return s, v, a


def trapezoid_scalar(t, T, ramp=0.25):
    """Trapezoidal velocity profile (LSPB); 'ramp' = fraction of T spent accelerating (0 < ramp <= 0.5)."""
    if not 0 < ramp <= 0.5:
        raise ValueError("ramp must be in (0, 0.5]")
    t = np.clip(np.asarray(t, float), 0, T)
    ta = ramp * T
    vmax = 1.0 / (T - ta)
    acc = vmax / ta
    s = np.where(t < ta, 0.5*acc*t**2,
        np.where(t < T - ta, 0.5*acc*ta**2 + vmax*(t - ta),
                 1 - 0.5*acc*(T - t)**2))
    v = np.where(t < ta, acc*t, np.where(t < T - ta, vmax, acc*(T - t)))
    a = np.where(t < ta, acc, np.where(t < T - ta, 0.0, -acc))
    return s, v, a


SCALARS = {"cubic": cubic_scalar, "quintic": quintic_scalar, "trapezoid": trapezoid_scalar}
# peak |s_dot|*T and peak |s_ddot|*T^2 of each scaling (used by min_duration)
PEAKS = {"cubic": (1.5, 6.0), "quintic": (1.875, 10/np.sqrt(3)), "trapezoid": (4/3, 16/3)}


def min_duration(delta, v_max, a_max, profile="quintic"):
    """Shortest rest-to-rest duration for displacement(s) 'delta' so that every component
       stays within v_max and a_max (arrays or scalars)."""
    kv, ka = PEAKS[profile]
    d = np.abs(np.atleast_1d(delta))
    return float(max(np.max(kv*d/np.asarray(v_max)), np.max(np.sqrt(ka*d/np.asarray(a_max))), 1e-3))


def joint_trajectory(q_list, T_seg, dt=0.01, profile="quintic"):
    """Rest-to-rest joint-space motion through via points q_list (n x dof).
       T_seg: scalar or list of segment durations. Returns (Q, Qd, Qdd, t)."""
    f = SCALARS[profile]
    q_list = np.asarray(q_list, float)
    n_seg = len(q_list) - 1
    T_seg = np.broadcast_to(np.asarray(T_seg, float), (n_seg,))
    P, V, A, TT = [], [], [], []
    t0 = 0.0
    for k in range(n_seg):
        t = np.arange(0, T_seg[k] + 1e-9, dt)
        if k > 0:
            t = t[1:]                    # do not duplicate the shared via point
        s, v, a = f(t, T_seg[k])
        dq = q_list[k+1] - q_list[k]
        P.append(q_list[k] + np.outer(s, dq)); V.append(np.outer(v, dq)); A.append(np.outer(a, dq))
        TT.append(t + t0); t0 += T_seg[k]
    return np.vstack(P), np.vstack(V), np.vstack(A), np.concatenate(TT)


def _log_so3(R):
    """Rotation vector (axis*angle) of R."""
    c = np.clip((np.trace(R) - 1)/2, -1, 1)
    ang = np.arccos(c)
    if ang < 1e-9:
        return np.zeros(3)
    if np.pi - ang < 1e-6:
        k = np.argmax(np.diag(R))
        w = R[:, k] + np.eye(3)[:, k]
        return ang * w / np.linalg.norm(w)
    return ang * np.array([R[2,1]-R[1,2], R[0,2]-R[2,0], R[1,0]-R[0,1]]) / (2*np.sin(ang))


def _exp_so3(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th)*K + (1-np.cos(th))*K@K


def cartesian_line(T0, T1, T_seg, dt=0.01, profile="quintic"):
    """Straight-line TCP path with geodesic (SLERP) orientation, R(s) = R0 exp(s log(R0^T R1)).
       Returns dict(poses (N,4,4), v (N,3), w (N,3), a (N,3), alpha (N,3), t (N,)) with linear /
       angular velocity and acceleration in the base frame."""
    f = SCALARS[profile]
    t = np.arange(0, T_seg + 1e-9, dt)
    s, sd, sdd = f(t, T_seg)
    p0, p1 = T0[:3, 3], T1[:3, 3]
    R0 = T0[:3, :3]
    w_body = _log_so3(R0.T @ T1[:3, :3])          # total rotation, body frame of R0
    w_base = R0 @ w_body                           # constant rotation axis, base frame
    poses = np.tile(np.eye(4), (len(t), 1, 1))
    for i, si in enumerate(s):
        poses[i, :3, 3] = p0 + si*(p1 - p0)
        poses[i, :3, :3] = R0 @ _exp_so3(si*w_body)
    dp = p1 - p0
    return dict(poses=poses, v=np.outer(sd, dp), a=np.outer(sdd, dp),
                w=np.outer(sd, w_base), alpha=np.outer(sdd, w_base), t=t)
