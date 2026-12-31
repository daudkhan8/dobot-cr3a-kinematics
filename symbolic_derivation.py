"""
symbolic_derivation.py -- Step-by-step symbolic derivation (SymPy) for Deliverables 2, 3 and 5.
Prints / saves:
  * each DH link transform A_i(q_i) with the CR3A offsets substituted,
  * the closed-form end-effector position p(q) and rotation R(q) of T_0^6,
  * the closed-form determinant of the 6x6 geometric Jacobian, factorised to expose the
    wrist, elbow and shoulder singularity conditions.
Output: derivation.txt (plain text) and derivation.json (LaTeX strings for the report).
Run:  python symbolic_derivation.py      (about 30-60 s; needs sympy)
"""
import json
import sympy as sp

q = sp.symbols("q1:7", real=True)
d1, a2, a3, d4, d5, d6 = sp.symbols("d1 a2 a3 d4 d5 d6", real=True)
pi = sp.pi
# Standard DH rows (alpha_i, a_i, d_i, theta_i) -- identical to dobot_model.py
ROWS = [(pi/2, 0, d1, q[0]),
        (0, a2, 0, q[1] - pi/2),
        (0, a3, 0, q[2]),
        (pi/2, 0, d4, q[3] - pi/2),
        (-pi/2, 0, d5, q[4]),
        (0, 0, d6, q[5])]


def A(alpha, a, d, th):
    return sp.Matrix([[sp.cos(th), -sp.sin(th)*sp.cos(alpha), sp.sin(th)*sp.sin(alpha), a*sp.cos(th)],
                      [sp.sin(th), sp.cos(th)*sp.cos(alpha), -sp.cos(th)*sp.sin(alpha), a*sp.sin(th)],
                      [0, sp.sin(alpha), sp.cos(alpha), d],
                      [0, 0, 0, 1]])


def short(e):
    """Write c1, s1, c23, s234 ... for readability."""
    e = sp.simplify(e)
    rep = {}
    for i in range(6):
        rep[sp.cos(q[i])] = sp.Symbol(f"c{i+1}"); rep[sp.sin(q[i])] = sp.Symbol(f"s{i+1}")
    for idx in [(1, 2), (1, 2, 3), (2, 3)]:
        s = sum(q[k] for k in idx); tag = "".join(str(k+1) for k in idx)
        rep[sp.cos(s)] = sp.Symbol(f"c{tag}"); rep[sp.sin(s)] = sp.Symbol(f"s{tag}")
    return e.subs(rep)


out_txt, out_tex = [], {}
Ai = [sp.simplify(A(*r)) for r in ROWS]
for i, M in enumerate(Ai, 1):
    out_txt.append(f"A{i} =\n{sp.pretty(short(M), use_unicode=True)}\n")
    out_tex[f"A{i}"] = sp.latex(short(M))

T = sp.eye(4)
frames = [T]
for M in Ai:
    T = sp.simplify(T * M); frames.append(T)
T06 = frames[-1]
p = sp.Matrix([sp.simplify(sp.trigsimp(T06[k, 3])) for k in range(3)])
R = T06[:3, :3].applyfunc(lambda e: sp.trigsimp(sp.simplify(e)))
for k, nm in enumerate("xyz"):
    out_txt.append(f"p_{nm} = {short(p[k])}")
    out_tex[f"p{nm}"] = sp.latex(short(p[k]))
for r in range(3):
    for c in range(3):
        out_tex[f"R{r+1}{c+1}"] = sp.latex(short(R[r, c]))
        out_txt.append(f"R{r+1}{c+1} = {short(R[r, c])}")

# geometric Jacobian, symbolic
Jcols = []
for i in range(6):
    z = frames[i][:3, 2]; o = frames[i][:3, 3]
    Jcols.append(sp.Matrix.vstack(z.cross(p - o), z))
J = sp.Matrix.hstack(*Jcols)
detJ = sp.factor(sp.trigsimp(sp.simplify(J.det(method="berkowitz"))))
out_txt.append(f"\ndet J = {short(detJ)}")
out_tex["detJ"] = sp.latex(short(detJ))

open("derivation.txt", "w").write("\n".join(out_txt))
json.dump(out_tex, open("derivation.json", "w"), indent=1)
print("\n".join(out_txt))
