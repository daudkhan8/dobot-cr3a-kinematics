"""
dobot_model.py  --  Kinematic model of the Dobot CR3A (6-DOF) using Standard DH.
Tasks 1 & 2 (geometry, DH parameters, forward kinematics) and the Jacobian (Task 4).

Link dimensions come from Dobot's official CR3 URDF (Dobot-Arm/TCP-IP-ROS-6AXis,
dobot_description/urdf/cr3_robot.urdf). The CR3A keeps the CR3 arm geometry
(same 620 mm working radius = |a2| + |a3| + d5 = 274 + 230 + 116 mm).
The DH model below reproduces that URDF to < 1e-5 m for random joint vectors, so
q here is the same joint reading as the Dobot controller (zero pose = arm upright).

Joint limits and speeds: Dobot CRA-series datasheet (J3 +-155 deg, others +-360 deg;
J1/J2 180 deg/s, J3-J6 223 deg/s).
Units: metres, radians.
"""
import numpy as np

# ---------------- Link dimensions [m] ----------------
D1 = 0.1283    # base plate to shoulder (J2) axis
A2 = -0.2740   # upper arm (J2 -> J3), negative = DH x-axis points back along the arm
A3 = -0.2300   # forearm   (J3 -> J4)
D4 = 0.1283    # shoulder/elbow lateral offset along the parallel J2-J3-J4 axes
D5 = 0.1160    # wrist 1 -> wrist 2
D6 = 0.1050    # wrist 2 -> tool flange

# Standard DH table, row i = (alpha_i, a_i, d_i, theta_offset_i); theta_i = q_i + offset_i
ALPHA = np.array([np.pi/2, 0.0, 0.0, np.pi/2, -np.pi/2, 0.0])
A     = np.array([0.0, A2, A3, 0.0, 0.0, 0.0])
D     = np.array([D1, 0.0, 0.0, D4, D5, D6])
OFFS  = np.array([0.0, -np.pi/2, 0.0, -np.pi/2, 0.0, 0.0])   # Dobot zero = arm vertical

# Joint limits [rad] and joint speed limits [rad/s] (CR3A datasheet)
Q_MAX = np.deg2rad([360, 360, 155, 360, 360, 360])
Q_MIN = -Q_MAX
QD_MAX = np.deg2rad([180, 180, 223, 223, 223, 223])
HOME  = np.deg2rad([0, 30, 90, -30, -90, 0])   # non-singular "ready" pose, tool pointing down


def dh_matrix(alpha, a, d, theta):
    """Link transform  A = Rz(theta) Tz(d) Tx(a) Rx(alpha)  (standard DH)."""
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([[ct, -st*ca,  st*sa, a*ct],
                     [st,  ct*ca, -ct*sa, a*st],
                     [0.0,    sa,     ca,    d],
                     [0.0,   0.0,    0.0,  1.0]])


def fk_all(q):
    """Return list of 7 frames [T_0^0, T_0^1, ..., T_0^6]."""
    T = np.eye(4)
    frames = [T.copy()]
    for i in range(6):
        T = T @ dh_matrix(ALPHA[i], A[i], D[i], q[i] + OFFS[i])
        frames.append(T.copy())
    return frames


def fk(q):
    """End-effector (flange) homogeneous transform T_0^6."""
    return fk_all(q)[-1]


def jacobian(q):
    """6x6 geometric Jacobian (base frame): [v; w] = J qdot.  All joints revolute:
       J_i = [ z_{i-1} x (p_e - p_{i-1}) ; z_{i-1} ]"""
    F = fk_all(q)
    pe = F[-1][:3, 3]
    J = np.zeros((6, 6))
    for i in range(6):
        z = F[i][:3, 2]
        p = F[i][:3, 3]
        J[:3, i] = np.cross(z, pe - p)
        J[3:, i] = z
    return J


def jacobian_fd(q, h=1e-7):
    """Finite-difference Jacobian of FK (independent check of jacobian())."""
    J = np.zeros((6, 6)); T0 = fk(q)
    for i in range(6):
        dq = np.zeros(6); dq[i] = h
        T1 = fk(q + dq)
        J[:3, i] = (T1[:3, 3] - T0[:3, 3]) / h
        J[3:, i] = rot_error(T1[:3, :3], T0[:3, :3]) / h
    return J


def det_jacobian_closed_form(q):
    """det J = a2 a3 s3 s5 (a2 s2 + a3 s23 - d5 s234)  (derived in symbolic_derivation.py).
       Returns (det, elbow factor s3, wrist factor s5, shoulder factor)."""
    s2, s3, s5 = np.sin(q[1]), np.sin(q[2]), np.sin(q[4])
    sh = A2*s2 + A3*np.sin(q[1]+q[2]) - D5*np.sin(q[1]+q[2]+q[3])
    return A2*A3*s3*s5*sh, s3, s5, sh


def rot_error(R_des, R_cur):
    """Orientation error as rotation vector (axis*angle) of R_des R_cur^T, base frame.
       Uses a quaternion-based log map, which is well defined for every angle incl. 180 deg."""
    Re = R_des @ R_cur.T
    tr = np.trace(Re)
    # quaternion (w, x, y, z) from rotation matrix (Shepperd's method -> numerically safe)
    i = np.argmax([tr, Re[0, 0], Re[1, 1], Re[2, 2]])
    if i == 0:
        w = np.sqrt(max(1 + tr, 0)) / 2
        v = np.array([Re[2, 1]-Re[1, 2], Re[0, 2]-Re[2, 0], Re[1, 0]-Re[0, 1]]) / (4*w)
    else:
        k = i - 1; j, l = (k+1) % 3, (k+2) % 3
        v = np.zeros(3)
        v[k] = np.sqrt(max(1 + 2*Re[k, k] - tr, 0)) / 2
        w = (Re[l, j] - Re[j, l]) / (4*v[k])
        v[j] = (Re[j, k] + Re[k, j]) / (4*v[k])
        v[l] = (Re[l, k] + Re[k, l]) / (4*v[k])
    if w < 0:
        w, v = -w, -v
    s = np.linalg.norm(v)
    if s < 1e-12:
        return 2*v                      # small-angle limit
    return 2*np.arctan2(s, w) * v / s


def pose_error(T_des, T_cur):
    """6-vector [dp; dtheta] between two poses."""
    return np.concatenate([T_des[:3, 3] - T_cur[:3, 3], rot_error(T_des[:3, :3], T_cur[:3, :3])])


def within_limits(q):
    return bool(np.all(q >= Q_MIN - 1e-9) and np.all(q <= Q_MAX + 1e-9))
