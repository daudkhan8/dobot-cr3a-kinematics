"""
ik_dls.py -- Numerical inverse kinematics by Damped Least Squares (Levenberg-Marquardt).

Update rule:   dq = J^T (J J^T + lambda^2 I)^-1 e          (Wampler / Nakamura)
Adaptive damping (LM-style): if the step reduces the error, lambda is decreased
(more Gauss-Newton-like); if not, the step is rejected and lambda is increased.
"""
import numpy as np, time
from dobot_model import fk, jacobian, pose_error, Q_MIN, Q_MAX


def ik_dls(T_des, q0, tol_pos=1e-6, tol_rot=1e-6, max_iter=200, lam0=0.05,
           lam_min=1e-6, lam_max=1.0, max_step=0.5, clamp=True, adaptive=True):
    """Return (q, info). info has: success, iters, pos_err, rot_err, history, time.
       adaptive=False keeps lambda fixed at lam0 and accepts every step (plain DLS),
       used only for the damping-strategy comparison in run_all.py."""
    t0 = time.perf_counter()
    q = np.array(q0, float).copy()
    lam = lam0
    e = pose_error(T_des, fk(q))
    hist = [np.linalg.norm(e)]
    it = 0
    for it in range(1, max_iter + 1):
        if np.linalg.norm(e[:3]) < tol_pos and np.linalg.norm(e[3:]) < tol_rot:
            it -= 1
            break
        J = jacobian(q)
        # DLS step (solved as a linear system: cheaper & more stable than inverse)
        dq = J.T @ np.linalg.solve(J @ J.T + (lam**2) * np.eye(6), e)
        n = np.max(np.abs(dq))
        if n > max_step:                       # step-size limiter
            dq *= max_step / n
        q_new = q + dq
        if clamp:
            q_new = np.clip(q_new, Q_MIN, Q_MAX)
        e_new = pose_error(T_des, fk(q_new))
        if not adaptive:                                 # plain DLS: always accept
            q, e = q_new, e_new
        elif np.linalg.norm(e_new) < np.linalg.norm(e):   # accept, relax damping
            q, e = q_new, e_new
            lam = max(lam / 2, lam_min)
        else:                                            # reject, increase damping
            lam = min(lam * 4, lam_max)
        hist.append(np.linalg.norm(e))
    pe, re = np.linalg.norm(e[:3]), np.linalg.norm(e[3:])
    ok = bool(pe < tol_pos and re < tol_rot)
    return q, dict(success=ok, iters=it, pos_err=pe, rot_err=re, history=hist,
                   time=time.perf_counter() - t0)


def ik_pinv_baseline(T_des, q0, tol=1e-6, max_iter=200):
    """Plain Jacobian pseudo-inverse (for comparison only -- NOT our submitted method)."""
    q = np.array(q0, float)
    for it in range(max_iter):
        e = pose_error(T_des, fk(q))
        if np.linalg.norm(e) < tol:
            return q, dict(success=True, iters=it, history=None)
        dq = np.linalg.pinv(jacobian(q)) @ e
        n = np.max(np.abs(dq))
        if n > 0.5: dq *= 0.5 / n
        q = np.clip(q + dq, Q_MIN, Q_MAX)
    return q, dict(success=False, iters=max_iter, history=None)


def ik_dls_robust(T_des, q0, n_restarts=15, seed=0, **kw):
    """DLS with random restarts (handles local minima / joint-limit traps)."""
    rng = np.random.default_rng(seed)
    q, info = ik_dls(T_des, q0, **kw)
    tot_it, tot_t, k = info['iters'], info['time'], 0
    while not info['success'] and k < n_restarts:
        k += 1
        q, info = ik_dls(T_des, rng.uniform(-np.pi, np.pi, 6) * np.array([1, .6, .6, 1, 1, 1]), **kw)
        tot_it += info['iters']; tot_t += info['time']
    info.update(iters=tot_it, time=tot_t, restarts=k)
    return q, info
