"""
run_all.py -- Integrated simulation + analysis for the Dobot CR3A (Tasks 1-6, Deliverables 1, 5-9).
Run:  python run_all.py        (needs numpy, scipy, matplotlib, pillow; ~2-3 min)
Outputs figures/*.png, figures/pick_place.gif, results.json
Sections:
  1  geometry figures (frames, dimensioned diagram)          Deliverable 1
  2  FK sample output                                         Deliverable 3
  3  Jacobian checks, velocity example, singularities         Deliverable 5
  4  workspace                                                Deliverable 7
  5  trajectory module demos                                  Deliverable 6
  6  pick-and-place (IK + trajectory + limit checks + GIF)    Deliverable 8
  7  numerical validation and performance                     Deliverable 9
"""
import numpy as np, json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.optimize import brentq
from dobot_model import (fk, fk_all, jacobian, jacobian_fd, det_jacobian_closed_form, pose_error,
                         within_limits, Q_MIN, Q_MAX, QD_MAX, HOME, D1, A2, A3, D4, D5, D6)
from ik_dls import ik_dls, ik_dls_robust, ik_pinv_baseline
import trajectory as tj

HERE = os.path.dirname(os.path.abspath(__file__))
F = os.path.join(HERE, "figures") + os.sep
os.makedirs(F, exist_ok=True)
R = {}
plt.rcParams.update({"figure.dpi": 110, "font.size": 9})
QDD_MAX = np.full(6, 6.0)   # rad/s^2 -- design assumption (Dobot does not publish joint accel. limits)
SPEED_MARGIN = 0.8          # plan at <= 80 % of datasheet joint speed
JN = [f"J{i+1}" for i in range(6)]


def draw_arm(ax, q, frames=True, lw=3, scale=0.05, color="#1f4e79"):
    Fr = fk_all(q)
    P = np.array([f[:3, 3] for f in Fr])
    ax.plot(P[:, 0], P[:, 1], P[:, 2], "-o", color=color, lw=lw, ms=4)
    if frames:
        for i, f in enumerate(Fr):
            for k, c in enumerate("rgb"):
                v = f[:3, k] * scale
                ax.plot([f[0,3], f[0,3]+v[0]], [f[1,3], f[1,3]+v[1]], [f[2,3], f[2,3]+v[2]], c, lw=1.2)
            ax.text(f[0,3], f[1,3], f[2,3]+0.02, f"{{{i}}}", fontsize=8)
    return P


def set_axes(ax, lim=0.6, zl=(-0.05, 0.85)):
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(*zl)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_zlabel("z [m]")
    ax.set_box_aspect((1, 1, (zl[1]-zl[0])/(2*lim)))


# =============================================================== 1. geometry figures
q_demo = np.deg2rad([20, 30, 90, -40, -60, 30])
fig = plt.figure(figsize=(11, 5))
ax = fig.add_subplot(121, projection="3d"); draw_arm(ax, np.zeros(6)); set_axes(ax, 0.4)
ax.set_title("Zero pose q = 0 (Dobot zero: arm upright)\nframes {0}..{6}  [x red, y green, z blue]")
ax = fig.add_subplot(122, projection="3d"); draw_arm(ax, q_demo); set_axes(ax, 0.5)
ax.set_title("Example pose q = [20, 30, 90, -40, -60, 30] deg")
plt.tight_layout(); plt.savefig(F+"fig1_frames.png"); plt.close()

# dimensioned kinematic diagram: zero pose in two orthographic views + joint axes + limits
Fr = fk_all(np.zeros(6)); P = np.array([f[:3, 3] for f in Fr]); Z = [f[:3, 2] for f in Fr]
dims = [(0, 1, f"d1 = {D1*1e3:.1f}"), (1, 2, f"|a2| = {abs(A2)*1e3:.0f}"), (2, 3, f"|a3| = {abs(A3)*1e3:.0f}"),
        (3, 4, f"d4 = {D4*1e3:.1f}"), (4, 5, f"d5 = {D5*1e3:.0f}"), (5, 6, f"d6 = {D6*1e3:.0f}")]
fig, axs = plt.subplots(1, 3, figsize=(13, 5.6), gridspec_kw=dict(width_ratios=[1, 1, 0.9]))
for ax, (i0, i1, ttl) in zip(axs[:2], [(0, 2, "Front view (x0-z0), q = 0"), (1, 2, "Side view (y0-z0), q = 0")]):
    ax.plot(P[:, i0], P[:, i1], "-", color="#1f4e79", lw=5, solid_capstyle="round", zorder=2)
    ax.plot(P[:, i0], P[:, i1], "o", color="w", mec="#1f4e79", ms=8, zorder=3)
    ax.fill_between([-0.08, 0.08], -0.02, 0, color="0.6")
    for j in range(6):                                   # joint axes z_{j-1}
        o, z = P[j], Z[j]
        if np.hypot(z[i0], z[i1]) > 0.5:                 # axis lies in the drawing plane
            ax.plot([o[i0]-0.06*z[i0], o[i0]+0.06*z[i0]], [o[i1]-0.06*z[i1], o[i1]+0.06*z[i1]], "r--", lw=1.2)
        else:                                            # axis normal to the plane
            ax.plot(o[i0], o[i1], marker="$\\odot$", color="r", ms=14)
    groups = {}                                          # joint labels (merge joints drawn at one point)
    for j in range(6):
        key = (round(P[j, i0], 3), round(P[j, i1], 3)); groups.setdefault(key, []).append(JN[j])
    for (x_, y_), lab in groups.items():
        ax.annotate("/".join(lab), (x_, y_), xytext=(-12, -14), textcoords="offset points", color="r", fontsize=8, ha="right")
    for a, b, lab in dims:                               # dimension labels on visible links
        d = P[b] - P[a]
        if np.hypot(d[i0], d[i1]) > 0.02:
            m = (P[a] + P[b]) / 2
            ax.annotate("", (P[b, i0], P[b, i1]), (P[a, i0], P[a, i1]),
                        arrowprops=dict(arrowstyle="<->", color="k", lw=0.8, shrinkA=0, shrinkB=0))
            horiz = abs(d[i0]) > abs(d[i1])
            ax.annotate(lab + " mm", (m[i0], m[i1]), xytext=((0, -16) if lab.startswith("d4") else (0, 9)) if horiz else (8, 0), textcoords="offset points",
                        fontsize=8, ha="center" if horiz else "left",
                        bbox=dict(fc="w", ec="none", alpha=.8))
    for k in range(7):
        ax.annotate(f"O{k}", (P[k, i0], P[k, i1]), xytext=(5, 5), textcoords="offset points", fontsize=7, color="0.3")
    ax.set_aspect("equal"); ax.grid(alpha=.3); ax.set_title(ttl)
    ax.set_xlabel(["x0", "y0", "z0"][i0] + " [m]"); ax.set_ylabel("z0 [m]")
    ax.set_xlim(-0.3, 0.3); ax.set_ylim(-0.05, 0.9)
axs[2].axis("off")
rows = [["J1", "base yaw (z0 vertical)", "±360", "180"], ["J2", "shoulder (horizontal)", "±360", "180"],
        ["J3", "elbow (∥ J2)", "±155", "223"], ["J4", "wrist 1 (∥ J2, J3)", "±360", "223"],
        ["J5", "wrist 2 (⊥ J4)", "±360", "223"], ["J6", "wrist 3 / flange (⊥ J5)", "±360", "223"]]
tb = axs[2].table(cellText=rows, colLabels=["Joint", "Axis", "Range [°]", "Speed [°/s]"], loc="upper center",
                  colWidths=[0.14, 0.5, 0.18, 0.2])
tb.auto_set_font_size(False); tb.set_fontsize(8); tb.scale(1, 1.5)
axs[2].text(0.0, 0.42, "Dobot CR3A (6R, UR-type geometry)\nWorking radius 620 mm = |a2|+|a3|+d5\n"
            "Payload 3 kg, repeatability ±0.02 mm\nRed dashed = joint axis in plane,\n⊙ = joint axis normal to plane",
            transform=axs[2].transAxes, va="top", fontsize=9)
plt.suptitle("Dobot CR3A – dimensioned kinematic diagram (lengths in mm)")
plt.tight_layout(); plt.savefig(F+"fig2_dimensions.png"); plt.close()

# =============================================================== 2. FK sample output
R["dh"] = dict(d1=D1, a2=A2, a3=A3, d4=D4, d5=D5, d6=D6)
R["fk_zero"] = np.round(fk(np.zeros(6)), 4).tolist()
R["fk_home"] = np.round(fk(HOME), 4).tolist()
R["fk_demo"] = np.round(fk(q_demo), 4).tolist()
R["q_demo_deg"] = np.rad2deg(q_demo).round(1).tolist()

# =============================================================== 3. Jacobian / singularity
rng = np.random.default_rng(7)
Qr = rng.uniform(-np.pi, np.pi, (300, 6))
R["jacobian_fd_max_abs_diff"] = float(max(np.abs(jacobian(q) - jacobian_fd(q)).max() for q in Qr))
R["detJ_closed_form_max_abs_diff"] = float(max(abs(np.linalg.det(jacobian(q)) - det_jacobian_closed_form(q)[0]) for q in Qr))
J = jacobian(q_demo)
R["J_demo"] = np.round(J, 4).tolist()
qd = np.array([0.2, -0.1, 0.15, 0.0, 0.1, 0.3])
R["qd_demo"] = qd.tolist(); R["twist_demo"] = np.round(J @ qd, 5).tolist()
R["det_demo"] = float(np.linalg.det(J))
# inverse velocity: joint rates for a 0.1 m/s motion along +x0 with fixed orientation
R["qd_for_vx_0p1"] = np.round(np.linalg.solve(J, [0.1, 0, 0, 0, 0, 0]), 4).tolist()

th = np.linspace(-np.pi, np.pi, 721)
def sweep(idx, base):
    d, s = [], []
    for t in th:
        qq = base.copy(); qq[idx] = t
        Jq = jacobian(qq); d.append(np.linalg.det(Jq)); s.append(np.linalg.svd(Jq, compute_uv=False)[-1])
    return np.array(d), np.array(s)
fig, axs = plt.subplots(1, 3, figsize=(12, 3.4))
for ax, idx, nm in zip(axs, [4, 2, 1], ["q5 (wrist)", "q3 (elbow)", "q2 (shoulder)"]):
    d, s = sweep(idx, q_demo.copy())
    dc = [det_jacobian_closed_form(np.r_[q_demo[:idx], t, q_demo[idx+1:]])[0] for t in th]
    ax.plot(np.rad2deg(th), d, label="det J (numeric)"); ax.plot(np.rad2deg(th), dc, "k:", lw=1.5, label="det J (closed form)")
    ax.plot(np.rad2deg(th), s, label="σ_min")
    ax.axhline(0, color="k", lw=.5); ax.set_xlabel(nm + " [deg]"); ax.grid(alpha=.3); ax.legend(fontsize=7)
axs[0].set_title("det J & σ_min vs q5"); axs[1].set_title("vs q3"); axs[2].set_title("vs q2")
plt.tight_layout(); plt.savefig(F+"fig3_singularity.png"); plt.close()

def smin(q): return float(np.linalg.svd(jacobian(q), compute_uv=False)[-1])
sing = {}
for name, qq in [("wrist q5=0", [20, 30, 90, -40, 0, 30]), ("elbow q3=0", [20, 30, 0, -40, -60, 30]),
                 ("regular (q_demo)", np.rad2deg(q_demo))]:
    qq = np.deg2rad(qq); sing[name] = dict(det=float(np.linalg.det(jacobian(qq))), sigma_min=smin(qq))
# shoulder singularity: solve a2 s2 + a3 s23 - d5 s234 = 0 for q2 (other joints as q_demo)
fsh = lambda t: det_jacobian_closed_form(np.r_[q_demo[0], t, q_demo[2:]])[3]
grid = np.linspace(-np.pi, np.pi, 361); vals = [fsh(t) for t in grid]
roots = [brentq(fsh, grid[i], grid[i+1]) for i in range(360) if vals[i]*vals[i+1] < 0]
qsh = np.r_[q_demo[0], roots[0], q_demo[2:]]
wc = fk_all(qsh)[5][:3, 3]   # origin of frame 5 (on J6 axis)
sing["shoulder"] = dict(q2_deg=[float(np.rad2deg(r)) for r in roots], det=float(np.linalg.det(jacobian(qsh))),
                        sigma_min=smin(qsh), note="frame-5 origin lies in the vertical plane through z0 that "
                        "contains the J2 axis (x-distance in arm plane = 0)")
R["singularities"] = sing

# =============================================================== 4. workspace
rng = np.random.default_rng(1)
N = 120000
Qs = rng.uniform(Q_MIN, Q_MAX, (N, 6))
FR = [fk_all(q) for q in Qs]
pts = np.array([f[6][:3, 3] for f in FR]); wpt = np.array([f[5][:3, 3] for f in FR])   # flange, wrist point O5
r = np.hypot(pts[:, 0], pts[:, 1]); rho = np.linalg.norm(pts - [0, 0, D1], axis=1)
R["workspace"] = dict(samples=N, max_radius_m=float(r.max()), z_min_m=float(pts[:, 2].min()), z_max_m=float(pts[:, 2].max()),
                      max_dist_from_shoulder_m=float(rho.max()), min_dist_from_shoulder_m=float(rho.min()),
                      min_radius_m=float(r.min()),
                      max_radius_wrist_point_O5_m=float(np.hypot(wpt[:, 0], wpt[:, 1]).max()),
                      datasheet_working_radius_m=0.620)
fig = plt.figure(figsize=(12, 4.6))
ax = fig.add_subplot(131, projection="3d"); sel = rng.choice(N, 8000, replace=False)
ax.scatter(pts[sel, 0], pts[sel, 1], pts[sel, 2], s=1, c=pts[sel, 2], cmap="viridis"); set_axes(ax, 0.8, (-0.6, 0.9))
ax.set_title("Reachable workspace (flange origin)")
ax = fig.add_subplot(132)
ax.scatter(r, pts[:, 2], s=.3, alpha=.2, c="#1f4e79")
zb = np.linspace(pts[:, 2].min(), pts[:, 2].max(), 60); rb, rin = [], []
for a, b in zip(zb[:-1], zb[1:]):
    m = (pts[:, 2] >= a) & (pts[:, 2] < b); rb.append(r[m].max() if m.any() else 0); rin.append(r[m].min() if m.any() else 0)
zc = (zb[:-1]+zb[1:])/2
ax.plot(rb, zc, "r", lw=2, label="outer boundary"); ax.plot(rin, zc, "orange", lw=1.5, label="inner boundary")
ax.add_patch(plt.Circle((0, D1), abs(A2)+abs(A3)+D5, fill=False, ls="--", color="k", lw=1, label="|a2|+|a3|+d5 sphere"))
ax.set_xlabel("radial distance r = √(x²+y²) [m]"); ax.set_ylabel("z [m]"); ax.set_xlim(0, 0.75); ax.set_aspect("equal"); ax.grid(alpha=.3); ax.legend(fontsize=7)
ax.set_title(f"r–z cross-section ({N//1000}k samples)")
ax = fig.add_subplot(133); m = (np.abs(pts[:, 1]) < 0.01)
ax.scatter(pts[m, 0], pts[m, 2], s=1.5, c="#1f4e79"); ax.set_aspect("equal"); ax.grid(alpha=.3)
ax.set_xlabel("x [m]"); ax.set_ylabel("z [m]"); ax.set_title("Slice |y| < 1 cm (x–z plane)")
plt.tight_layout(); plt.savefig(F+"fig4_workspace.png"); plt.close()

# =============================================================== 5. trajectory module demos
T = 2.0; t = np.linspace(0, T, 400)
fig, axs = plt.subplots(1, 3, figsize=(12, 3.3))
for nm, fn in tj.SCALARS.items():
    s, v, a = fn(t, T)
    for ax, y in zip(axs, (s, v, a)): ax.plot(t, y, label=nm)
for ax, ttl in zip(axs, ["Position s(t)", "Velocity ds/dt [1/s]", "Acceleration d²s/dt² [1/s²]"]):
    ax.set_title(ttl); ax.grid(alpha=.3); ax.set_xlabel("t [s]"); ax.legend()
plt.tight_layout(); plt.savefig(F+"fig5_profiles.png"); plt.close()
R["peak_vel_acc_T2"] = {nm: [float(np.abs(fn(t, T)[1]).max()), float(np.abs(fn(t, T)[2]).max())] for nm, fn in tj.SCALARS.items()}

qa = HOME; qb = np.deg2rad([40, 20, 70, -10, -90, 0]); qc = np.deg2rad([-30, 40, 80, -30, -90, 45])
Tsegs = [tj.min_duration(q1 - q0, SPEED_MARGIN*QD_MAX, QDD_MAX) for q0, q1 in [(qa, qb), (qb, qc)]]
Pq, Vq, Aq, Tq = tj.joint_trajectory([qa, qb, qc], Tsegs, 0.01, "quintic")
R["joint_demo"] = dict(segment_T_s=Tsegs, peak_qd=float(np.abs(Vq).max()), peak_qdd=float(np.abs(Aq).max()),
                       qd_within_limits=bool(np.all(np.abs(Vq) <= QD_MAX + 1e-9)))
fig, axs = plt.subplots(1, 3, figsize=(12, 3.3))
for ax, Y, ttl in zip(axs, (Pq, Vq, Aq), ["Joint positions [rad]", "Joint velocities [rad/s]", "Joint accelerations [rad/s²]"]):
    ax.plot(Tq, Y); ax.set_title(ttl); ax.grid(alpha=.3); ax.set_xlabel("t [s]")
axs[0].legend([f"q{i+1}" for i in range(6)], ncol=2, fontsize=7)
plt.tight_layout(); plt.savefig(F+"fig6_joint_traj.png"); plt.close()

# =============================================================== 6. pick and place
Rd = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1.0]])      # tool z pointing down
def Rz(a): c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
def pose(x, y, z, yaw=0.0):
    T_ = np.eye(4); T_[:3, :3] = Rz(yaw) @ Rd; T_[:3, 3] = [x, y, z]; return T_

PICK = (-0.35, 0.15, 0.06); PLACE = (-0.15, -0.38, 0.06); H = 0.20
wps = {"home": fk(HOME),
       "above_pick": pose(PICK[0], PICK[1], H),
       "pick": pose(*PICK),
       "lift": pose(PICK[0], PICK[1], H),
       "above_place": pose(PLACE[0], PLACE[1], H, np.pi/2),
       "place": pose(*PLACE, np.pi/2),
       "retreat": pose(PLACE[0], PLACE[1], H, np.pi/2),
       "return": fk(HOME)}
names = list(wps); dt = 0.02

def plan_segment(T0, T1, q_start, T_seg):
    seg = tj.cartesian_line(T0, T1, T_seg, dt, "quintic")
    Q, its, tms, pe, re = [], [], [], [], []
    q_cur = q_start
    for Tk in seg["poses"]:
        q_cur, inf = ik_dls(Tk, q_cur, tol_pos=1e-7, tol_rot=1e-7)      # warm start from previous sample
        if not inf["success"]:
            q_cur, inf = ik_dls_robust(Tk, q_cur, tol_pos=1e-7, tol_rot=1e-7)
        e = pose_error(Tk, fk(q_cur))
        Q.append(q_cur.copy()); its.append(inf["iters"]); tms.append(inf["time"])
        pe.append(np.linalg.norm(e[:3])); re.append(np.linalg.norm(e[3:]))
    Q = np.array(Q); Qd = np.gradient(Q, seg["t"], axis=0); Qdd = np.gradient(Qd, seg["t"], axis=0)
    return seg, Q, Qd, Qdd, its, tms, pe, re

# plan every segment, then stretch its duration until joint speed / acceleration limits hold
segs, q_cur, stretch_log = [], HOME.copy(), []
for k in range(len(names) - 1):
    T_seg = 1.0
    for _ in range(8):
        out = plan_segment(wps[names[k]], wps[names[k+1]], q_cur, T_seg)
        ratio = max(np.max(np.abs(out[2]) / (SPEED_MARGIN*QD_MAX)), np.sqrt(np.max(np.abs(out[3]) / QDD_MAX)))
        if ratio <= 1.0: break
        T_seg = np.ceil(T_seg * ratio * 1.05 / dt) * dt
    stretch_log.append(dict(segment=f"{names[k]} -> {names[k+1]}", T_s=float(T_seg), limit_ratio=float(ratio)))
    segs.append(out); q_cur = out[1][-1]

t_off, tt, seg_id = 0.0, [], []
for k, s in enumerate(segs):
    tt.append(s[0]["t"] + t_off); seg_id += [k]*len(s[0]["t"]); t_off += s[0]["t"][-1] + dt
tt = np.concatenate(tt); seg_id = np.array(seg_id)
poses = np.concatenate([s[0]["poses"] for s in segs]); vcmd = np.concatenate([s[0]["v"] for s in segs])
wcmd = np.concatenate([s[0]["w"] for s in segs])
Qpath = np.concatenate([s[1] for s in segs]); Qd = np.concatenate([s[2] for s in segs]); Qdd = np.concatenate([s[3] for s in segs])
iters = np.concatenate([s[4] for s in segs]); times = np.concatenate([s[5] for s in segs])
perr = np.concatenate([s[6] for s in segs]); rerr = np.concatenate([s[7] for s in segs])
# velocity-level check: J(q) qdot must reproduce the commanded TCP twist
tw = np.array([jacobian(q) @ v for q, v in zip(Qpath, Qd)])
inner = np.ones(len(tt), bool)
for k in range(len(segs)): idxk = np.where(seg_id == k)[0]; inner[idxk[[0, -1]]] = False   # skip one-sided FD ends
sig_path = np.array([smin(q) for q in Qpath])
# desired vs FK-reconstructed pose at each waypoint
wp_table = []
for k, nm in enumerate(names):
    i = np.where(seg_id == min(k, len(segs)-1))[0][0 if k < len(segs) else -1]
    Td, Tr = wps[nm], fk(Qpath[i]); e = pose_error(Td, Tr)
    wp_table.append(dict(waypoint=nm, desired_xyz=Td[:3, 3].round(4).tolist(), fk_xyz=Tr[:3, 3].round(7).tolist(),
                         pos_err_m=float(np.linalg.norm(e[:3])), rot_err_rad=float(np.linalg.norm(e[3:])),
                         q_deg=np.rad2deg(Qpath[i]).round(2).tolist()))
R["pick_place"] = dict(n_samples=len(tt), duration_s=float(tt[-1]), segments=stretch_log, waypoints=wp_table,
    max_pos_err_m=float(perr.max()), max_rot_err_rad=float(rerr.max()), rms_pos_err_m=float(np.sqrt(np.mean(perr**2))),
    mean_iters=float(np.mean(iters)), max_iters=int(max(iters)),
    mean_ik_ms=float(1e3*np.mean(times)), max_ik_ms=float(1e3*np.max(times)), total_ik_s=float(np.sum(times)),
    max_joint_step_deg=float(np.rad2deg(np.abs(np.diff(Qpath, axis=0)).max())),
    sigma_min_along_path=float(sig_path.min()), within_limits=bool(all(within_limits(x) for x in Qpath)),
    peak_joint_vel_rad_s=np.abs(Qd).max(axis=0).round(3).tolist(),
    peak_joint_vel_pct_of_limit=(100*np.abs(Qd).max(axis=0)/QD_MAX).round(1).tolist(),
    peak_joint_acc_rad_s2=np.abs(Qdd).max(axis=0).round(3).tolist(),
    twist_check_max_lin_err_m_s=float(np.abs(tw[inner, :3] - vcmd[inner]).max()),
    twist_check_max_ang_err_rad_s=float(np.abs(tw[inner, 3:] - wcmd[inner]).max()),
    peak_tcp_speed_m_s=float(np.linalg.norm(vcmd, axis=1).max()),
    pick=PICK, place=PLACE, approach_height=H)

fig, axs = plt.subplots(2, 3, figsize=(12, 6))
axs[0,0].plot(tt, np.rad2deg(Qpath)); axs[0,0].set_title("Joint angles [deg]"); axs[0,0].legend([f"q{i+1}" for i in range(6)], ncol=3, fontsize=7)
axs[0,1].plot(tt, Qd / QD_MAX * 100); axs[0,1].axhline(100*SPEED_MARGIN, color="r", ls="--", lw=.8); axs[0,1].axhline(-100*SPEED_MARGIN, color="r", ls="--", lw=.8)
axs[0,1].set_title("Joint velocity [% of datasheet limit]")
axs[0,2].plot(tt, Qdd); axs[0,2].set_title("Joint accelerations [rad/s²]")
axs[1,0].plot(tt, np.linalg.norm(vcmd, axis=1), label="commanded |v|")
axs[1,0].plot(tt[inner], np.linalg.norm(tw[inner, :3], axis=1), "--", label="|J(q) q̇|"); axs[1,0].set_title("TCP speed [m/s]"); axs[1,0].legend(fontsize=7)
axs[1,1].semilogy(tt, np.maximum(perr, 1e-16), label="position [m]"); axs[1,1].semilogy(tt, np.maximum(rerr, 1e-16), label="orientation [rad]")
axs[1,1].set_title("IK pose error vs FK (log)"); axs[1,1].legend(fontsize=7)
axs[1,2].plot(tt, iters, label="IK iterations"); ax2 = axs[1,2].twinx(); ax2.plot(tt, sig_path, "g", lw=1); ax2.set_ylabel("σ_min", color="g")
axs[1,2].set_title("IK iterations per sample & σ_min")
for a in axs.ravel(): a.grid(alpha=.3); a.set_xlabel("t [s]")
plt.tight_layout(); plt.savefig(F+"fig7_pickplace_results.png"); plt.close()

tcp = poses[:, :3, 3]
fig = plt.figure(figsize=(6, 5)); ax = fig.add_subplot(111, projection="3d")
ax.plot(tcp[:, 0], tcp[:, 1], tcp[:, 2], "r", lw=1.5, label="TCP path")
for nm in names[:-1]:
    p = wps[nm][:3, 3]; ax.scatter(*p, s=25); ax.text(*p, nm, fontsize=7)
draw_arm(ax, Qpath[0], frames=False, lw=2); set_axes(ax, 0.5, (0, 0.6)); ax.legend()
ax.set_title("Pick-and-place TCP path (arm shown at HOME)")
plt.tight_layout(); plt.savefig(F+"fig8_tcp_path.png"); plt.close()

# animation
fig = plt.figure(figsize=(6.4, 5.4)); ax = fig.add_subplot(111, projection="3d")
carry = lambda k: 2 <= k <= 4
idx = np.arange(0, len(tt), 3)
def upd(n):
    ax.cla(); i = idx[n]; k = seg_id[i]
    draw_arm(ax, Qpath[i], frames=False)
    Tq = fk(Qpath[i]); p, xg, zg = Tq[:3, 3], Tq[:3, 0], Tq[:3, 2]
    w = 0.012 if carry(k) else 0.025                                   # gripper fingers
    for sgn in (-1, 1):
        b = p + sgn*w*xg; ax.plot([b[0], b[0]+0.03*zg[0]], [b[1], b[1]+0.03*zg[1]], [b[2], b[2]+0.03*zg[2]], "k", lw=2)
    ax.plot(tcp[:i+1, 0], tcp[:i+1, 1], tcp[:i+1, 2], "r", lw=1)
    ax.scatter([PLACE[0]], [PLACE[1]], [0.0], marker="s", s=140, c="g", alpha=.4)
    ax.scatter([PICK[0]], [PICK[1]], [0.0], marker="s", s=140, c="orange", alpha=.4)
    if k <= 1: o = np.array([PICK[0], PICK[1], 0.03])
    elif carry(k): o = p + 0.03*zg
    else: o = np.array([PLACE[0], PLACE[1], 0.03])
    ax.scatter([o[0]], [o[1]], [o[2]], marker="s", s=80, c="k")
    set_axes(ax, 0.5, (0, 0.6))
    ax.set_title(f"Dobot CR3A pick & place  t={tt[i]:.1f}s  [{names[k]} -> {names[k+1]}]", fontsize=9)
    return []
ani = FuncAnimation(fig, upd, frames=len(idx), interval=60)
ani.save(F+"pick_place.gif", writer=PillowWriter(fps=16)); plt.close()

# =============================================================== 7. validation
rng = np.random.default_rng(42)
def sample_q():
    return rng.uniform(Q_MIN, Q_MAX) * np.array([1, 1, 1, 1, 1, 1])
targets = [sample_q() for _ in range(300)]
noise = [rng.normal(0, 0.35, 6) for _ in range(300)]

def stats(rows):
    ok = [r_ for r_ in rows if r_["success"]]; bad = [r_ for r_ in rows if not r_["success"]]
    d = dict(n=len(rows), success_pct=100*len(ok)/len(rows))
    if ok:
        d.update(mean_iters=float(np.mean([r_["iters"] for r_ in ok])), median_iters=float(np.median([r_["iters"] for r_ in ok])),
                 p95_iters=float(np.percentile([r_["iters"] for r_ in ok], 95)), max_iters=int(max(r_["iters"] for r_ in ok)),
                 mean_pos_err_m=float(np.mean([r_["pos_err"] for r_ in ok])), max_pos_err_m=float(max(r_["pos_err"] for r_ in ok)),
                 mean_rot_err_rad=float(np.mean([r_["rot_err"] for r_ in ok])), max_rot_err_rad=float(max(r_["rot_err"] for r_ in ok)),
                 mean_time_ms=1e3*float(np.mean([r_["time"] for r_ in ok])), p95_time_ms=1e3*float(np.percentile([r_["time"] for r_ in ok], 95)))
    if bad:
        d.update(failed_median_pos_err_m=float(np.median([r_["pos_err"] for r_ in bad])),
                 failed_median_rot_err_rad=float(np.median([r_["rot_err"] for r_ in bad])))
    return d

def run(solver, starts, **kw):
    out = []
    for qt, q0 in zip(targets, starts):
        Td = fk(qt); q1, inf = solver(Td, q0, **kw); e = pose_error(Td, fk(q1))
        out.append(dict(success=inf["success"], iters=inf["iters"], pos_err=float(np.linalg.norm(e[:3])),
                        rot_err=float(np.linalg.norm(e[3:])), time=inf["time"], history=inf.get("history")))
    return out
near = [np.clip(qt + n_, Q_MIN, Q_MAX) for qt, n_ in zip(targets, noise)]
far = [HOME] * 300
rec_near = run(ik_dls, near); rec_far = run(ik_dls, far)
summ = {"warm_start_near": stats(rec_near), "cold_start_HOME": stats(rec_far)}
rows = []
for k, (qt, q0) in enumerate(zip(targets, far)):
    q1, inf = ik_dls_robust(fk(qt), q0, seed=k); e = pose_error(fk(qt), fk(q1))
    rows.append(dict(success=inf["success"], iters=inf["iters"], pos_err=float(np.linalg.norm(e[:3])),
                     rot_err=float(np.linalg.norm(e[3:])), time=inf["time"], restarts=inf["restarts"]))
summ["cold_start_with_restarts"] = stats(rows); summ["cold_start_with_restarts"]["mean_restarts"] = float(np.mean([r_["restarts"] for r_ in rows]))
# damping-strategy study (warm start): fixed lambda values vs adaptive LM, plus pseudo-inverse baseline
damp = {}
for lam in (1e-3, 0.01, 0.05, 0.2):
    damp[f"fixed_lambda_{lam}"] = stats(run(ik_dls, near, lam0=lam, adaptive=False))
damp["adaptive_LM (submitted)"] = {k: summ["warm_start_near"][k] for k in ("success_pct", "mean_iters", "mean_time_ms")}
pinv_rows = []
for qt, q0 in zip(targets, near):
    q1, inf = ik_pinv_baseline(fk(qt), q0); e = pose_error(fk(qt), fk(q1))
    pinv_rows.append(dict(success=bool(np.linalg.norm(e[:3]) < 1e-6 and np.linalg.norm(e[3:]) < 1e-6), iters=inf["iters"],
                          pos_err=float(np.linalg.norm(e[:3])), rot_err=float(np.linalg.norm(e[3:])), time=0.0))
damp["pinv_baseline"] = {k: v for k, v in stats(pinv_rows).items() if "time" not in k}
summ["damping_study_warm_start"] = {k: {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()
                                        if kk in ("success_pct", "mean_iters", "median_iters", "mean_time_ms")} for k, v in damp.items()}
R["validation"] = summ

fig, axs = plt.subplots(1, 3, figsize=(12, 3.4))
for r_ in [x for x in rec_near if x["success"]][:25]: axs[0].semilogy(np.maximum(r_["history"], 1e-16), lw=.8)
axs[0].set_title("Convergence ‖e‖ vs iteration (warm start)"); axs[0].set_xlabel("iteration"); axs[0].set_ylabel("‖e‖")
for r_ in [x for x in rec_far if x["success"]][:25]: axs[1].semilogy(np.maximum(r_["history"], 1e-16), lw=.8)
for r_ in [x for x in rec_far if not x["success"]][:8]: axs[1].semilogy(np.maximum(r_["history"], 1e-16), "k", lw=.6, alpha=.5)
axs[1].set_title("Cold start from HOME (black = failed)"); axs[1].set_xlabel("iteration")
axs[2].hist([x["iters"] for x in rec_near if x["success"]], bins=np.arange(0, 60, 2), alpha=.7, label="warm start")
axs[2].hist([x["iters"] for x in rec_far if x["success"]], bins=np.arange(0, 60, 2), alpha=.7, label="cold start")
axs[2].set_title("Iterations to converge (successful runs)"); axs[2].legend(); axs[2].set_xlabel("iterations")
for a in axs: a.grid(alpha=.3)
plt.tight_layout(); plt.savefig(F+"fig9_validation.png"); plt.close()

# singular-path test: resolved-rate tracking of a straight line through the wrist singularity (q5 = 0)
qa_ = np.deg2rad([10, 30, 90, -30, 15, 0]); qb_ = np.deg2rad([10, 30, 90, -30, -15, 0])
seg = tj.cartesian_line(fk(qa_), fk(qb_), 2.0, 0.01, "quintic")
def track(step):
    q = qa_.copy(); Qs_, E = [q.copy()], [0.0]
    for Tk in seg["poses"][1:]:
        q = q + step(jacobian(q), pose_error(Tk, fk(q))); Qs_.append(q.copy())
        E.append(np.linalg.norm(pose_error(Tk, fk(q))[:3]))
    Qs_ = np.array(Qs_); return Qs_, np.gradient(Qs_, seg["t"], axis=0), np.array(E)
lam_s = 0.01
Qp, Qdp, Ep = track(lambda J_, e: np.linalg.pinv(J_) @ e)
Qdl, Qdd_, Edl = track(lambda J_, e: J_.T @ np.linalg.solve(J_ @ J_.T + lam_s**2*np.eye(6), e))
sig_line = np.array([smin(q) for q in Qdl])
R["singular_path_test"] = dict(lambda_=lam_s, min_sigma=float(sig_line.min()),
    pinv_peak_qd_rad_s=float(np.abs(Qdp).max()), dls_peak_qd_rad_s=float(np.abs(Qdd_).max()),
    pinv_max_pos_err_m=float(Ep.max()), dls_max_pos_err_m=float(Edl.max()),
    joint_speed_limit_rad_s=float(QD_MAX.max()))
fig, axs = plt.subplots(1, 3, figsize=(12, 3.2))
axs[0].plot(seg["t"], np.rad2deg(Qp[:, [3, 4, 5]]), "--"); axs[0].plot(seg["t"], np.rad2deg(Qdl[:, [3, 4, 5]]))
axs[0].set_title("q4, q5, q6 [deg] (dashed pinv, solid DLS)")
axs[1].semilogy(seg["t"], np.abs(Qdp).max(axis=1) + 1e-9, "--", label="pinv"); axs[1].semilogy(seg["t"], np.abs(Qdd_).max(axis=1) + 1e-9, label=f"DLS λ={lam_s}")
axs[1].axhline(QD_MAX.max(), color="r", lw=.8, label="speed limit"); axs[1].set_title("max |q̇| [rad/s]"); axs[1].legend(fontsize=7)
axs[2].semilogy(seg["t"], Ep + 1e-12, "--", label="pinv"); axs[2].semilogy(seg["t"], Edl + 1e-12, label="DLS"); axs[2].set_title("position tracking error [m]"); axs[2].legend(fontsize=7)
for a in axs: a.grid(alpha=.3); a.set_xlabel("t [s]")
plt.tight_layout(); plt.savefig(F+"fig10_singular_path.png"); plt.close()

json.dump(R, open(os.path.join(HERE, "results.json"), "w"), indent=1)
print(json.dumps({k: R[k] for k in ("singularities", "workspace", "validation", "singular_path_test")}, indent=1))
print(json.dumps({k: v for k, v in R["pick_place"].items() if k != "waypoints"}, indent=1))
print("FD Jacobian check:", R["jacobian_fd_max_abs_diff"], " closed-form det check:", R["detJ_closed_form_max_abs_diff"])
