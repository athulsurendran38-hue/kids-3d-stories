"""
3D cartoon characters and world for r3d (the C renderer).
Everything is built from soft rounded shapes: spheres, rounded cones and ellipsoids.

  kunju()  - chubby Kerala toddler      appu() - baby elephant      world() - garden with mango tree
"""
import math
import random

import numpy as np

UP = np.array([0.0, 1.0, 0.0])


def V(*a):
    return np.array(a, dtype=float)


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def basis(yaw_deg):
    t = math.radians(yaw_deg)
    return V(math.cos(t), 0, -math.sin(t)), UP, V(math.sin(t), 0, math.cos(t))    # right, up, forward


class Scene:
    def __init__(self):
        self.rows, self.gid = [], 0

    def group(self, k=0.0):
        self.gid += 1
        return (self.gid, k)

    def _add(self, typ, g, mat, col, p, e=None):
        row = [typ, g[0], g[1], mat, *col] + list(p) + [0.0] * (16 - len(p))
        e = list(e) if e is not None else []
        self.rows.append(row + e + [0.0] * (10 - len(e)))

    def sph(self, g, c, r, col, mat=0, e=None):
        self._add(0, g, mat, col, [*c, r], e)

    def cone(self, g, a, b, r1, r2, col, mat=0):
        if np.linalg.norm(np.asarray(b) - np.asarray(a)) < 1e-4:
            b = np.asarray(b) + V(0, 1e-3, 0)
        self._add(1, g, mat, col, [*a, *b, r1, r2])

    def ell(self, g, c, rad, col, axes=None, mat=0, e=None):
        ax = axes if axes is not None else (V(1, 0, 0), UP, V(0, 0, 1))
        self._add(2, g, mat, col, [*c, *rad, *ax[0], *ax[1], *ax[2]], e)

    def data(self):
        return np.array(self.rows, dtype=np.float32) if self.rows else np.zeros((0, 33), np.float32)


# ---------------------------------------------------------------- Kunju, the toddler
SKIN, SHIRT, SHORTS, SHOE, HAIR = (0.90, 0.66, 0.50), (1.0, 0.78, 0.12), (0.16, 0.42, 0.86), (0.88, 0.14, 0.14), (0.10, 0.07, 0.06)
KUNJU_POSE = dict(thighL=0, thighR=0, kneeL=0, kneeR=0, armL=(0, 12, 10), armR=(0, 12, 10), head_yaw=0, head_pitch=0,
                  mouth=0.0, smile=0.7, brow=0.0, blink=0, jump=0.0, lean=0.0)


def kunju(S, pos, yaw, pose=None):
    P = dict(KUNJU_POSE)
    P.update(pose or {})
    right, up, fwd = basis(yaw)
    legs = []
    for side, key in ((-1, "L"), (1, "R")):
        a, b = math.radians(P["thigh" + key]), math.radians(P["knee" + key])
        hip = V(side * 0.085, 0.27, 0.0)
        knee = hip + 0.12 * V(0, -math.cos(a), math.sin(a))
        ank = knee + 0.12 * V(0, -math.cos(a - b), math.sin(a - b))
        c = a - b
        toe = ank + 0.085 * unit(V(0, math.sin(c) * 0.6, math.cos(c) * 0.8 + 0.4))
        legs.append((hip, knee, ank, toe))
    lift = -min(min(l[2][1], l[3][1]) - 0.056 for l in legs)
    org = np.asarray(pos, float) + up * (lift + P["jump"])
    lean = math.radians(P["lean"])

    def L(v, upper=False):
        v = np.asarray(v, float)
        if upper:                       # lean the upper body forward/back around the hips
            y, z = v[1] - 0.27, v[2]
            v = V(v[0], 0.27 + y * math.cos(lean) - z * math.sin(lean), z * math.cos(lean) + y * math.sin(lean))
        return org + right * v[0] + up * v[1] + fwd * v[2]

    g_leg, g_shoe, g_short, g_body, g_arm = S.group(0.02), S.group(0.015), S.group(0.03), S.group(0.04), S.group(0.02)
    for hip, knee, ank, toe in legs:
        S.cone(g_leg, L(hip), L(knee), 0.072, 0.062, SKIN)
        S.cone(g_leg, L(knee), L(ank), 0.062, 0.052, SKIN)
        S.cone(g_shoe, L(ank + V(0, -0.005, -0.01)), L(toe), 0.058, 0.054, SHOE, mat=3)
        S.sph(g_short, L(hip + V(0, -0.03, 0)), 0.088, SHORTS, mat=4)
    S.ell(g_short, L(V(0, 0.285, 0)), (0.172, 0.10, 0.158), SHORTS, axes=(right, up, fwd), mat=4)
    S.cone(g_body, L(V(0, 0.33, 0), True), L(V(0, 0.50, 0), True), 0.165, 0.125, SHIRT, mat=4)
    hands = []
    for side, key in ((-1, "L"), (1, "R")):
        s, r, e = (math.radians(x) for x in P["arm" + key])
        sh = V(side * 0.150, 0.50, 0)
        du = V(side * math.sin(r), -math.cos(r) * math.cos(s), math.cos(r) * math.sin(s))
        df = unit(V(side * math.sin(r) * 0.5, -math.cos(s + e), math.sin(s + e)))
        el = sh + 0.135 * du
        hand = el + 0.125 * df
        S.sph(g_body, L(sh, True), 0.068, SHIRT, mat=4)
        S.cone(g_arm, L(sh, True), L(el, True), 0.052, 0.046, SKIN)
        S.cone(g_arm, L(el, True), L(hand, True), 0.046, 0.040, SKIN)
        S.sph(g_arm, L(hand, True), 0.052, SKIN)
        hands.append(L(hand, True))

    # head
    hc = L(V(0, 0.765, 0.0), True)
    hy, hp = math.radians(P["head_yaw"]), math.radians(P["head_pitch"])
    hf = unit(math.cos(hp) * (fwd * math.cos(hy) + right * math.sin(hy)) + math.sin(hp) * up)
    hu = unit(up - hf * np.dot(up, hf))
    hr = np.cross(hu, hf)
    g_head, g_hair, g_eye = S.group(0.022), S.group(0.03), S.group(0.0)
    R = 0.24
    S.sph(g_head, hc, R, SKIN, mat=1, e=[*hf, *hu, P["mouth"], P["smile"], P["brow"], 0.30])
    for side in (-1, 1):
        S.sph(g_head, hc + hr * side * 0.235 - hu * 0.01, 0.052, SKIN)
    S.sph(g_head, hc + hf * 0.238 - hu * 0.055, 0.030, SKIN)
    S.sph(g_hair, hc + hu * 0.062 - hf * 0.048, 0.236, HAIR, mat=4)
    S.sph(g_hair, hc + hu * 0.255 + hf * 0.09, 0.055, HAIR, mat=4)
    S.sph(g_hair, hc + hu * 0.285 + hf * 0.03 + hr * 0.03, 0.04, HAIR, mat=4)
    for side in (-1, 1):
        ec = hc + hr * side * 0.092 + hu * 0.012 + hf * 0.178
        gz = unit(hf * 1.0 - hr * side * 0.10)
        S.sph(g_eye, ec, 0.066, SKIN, mat=2, e=[*gz, P["blink"], 0.36, 0.20, 0.10, *hu])
    return dict(hands=hands, head=hc, head_top=hc + hu * 0.30, origin=org)


# ---------------------------------------------------------------- Appu, the baby elephant
EL, EL_D, PINK = (0.60, 0.67, 0.82), (0.50, 0.57, 0.74), (1.0, 0.66, 0.74)
APPU_POSE = dict(walk=0.0, ear=0.0, trunk=0.0, curl=0.0, head_pitch=0, blink=0, jump=0.0)


def appu(S, pos, yaw, pose=None):
    P = dict(APPU_POSE)
    P.update(pose or {})
    right, up, fwd = basis(yaw)
    org = np.asarray(pos, float) + up * P["jump"]

    def L(v):
        return org + right * v[0] + up * v[1] + fwd * v[2]

    g_body, g_ear, g_in, g_eye, g_nail = S.group(0.06), S.group(0.02), S.group(0.0), S.group(0.0), S.group(0.0)
    S.ell(g_body, L(V(0, 0.47, -0.10)), (0.27, 0.25, 0.35), EL, axes=(right, up, fwd))
    w = P["walk"] * 2 * math.pi
    for i, (sx, sz) in enumerate(((-1, 1), (1, 1), (-1, -1), (1, -1))):
        ph = w + (0 if (sx * sz) > 0 else math.pi)
        dz, dy = 0.07 * math.sin(ph) * (1 if P["walk"] else 0), max(0.0, 0.05 * math.cos(ph)) * (1 if P["walk"] else 0)
        top = V(sx * 0.15, 0.34, -0.10 + sz * 0.20)
        foot = V(sx * 0.155, 0.085 + dy, -0.10 + sz * 0.21 + dz)
        S.cone(g_body, L(top), L(foot), 0.095, 0.085, EL)
        for t in (-0.045, 0, 0.045):
            S.sph(g_nail, L(foot + V(t, -0.05, 0.075)), 0.022, (0.96, 0.94, 0.90))
    S.cone(g_body, L(V(0, 0.52, -0.43)), L(V(0.02, 0.36, -0.53)), 0.022, 0.014, EL_D)
    hp = math.radians(P["head_pitch"])
    hf = unit(fwd * math.cos(hp) + up * math.sin(hp))
    hu = unit(up - hf * np.dot(up, hf))
    hr = np.cross(hu, hf)
    hc = L(V(0, 0.68, 0.27))
    S.sph(g_body, hc, 0.25, EL, mat=1, e=[*hf, *hu, 0, 0, 0, 0])
    # trunk: a chain that curls; trunk=1 lifts it up
    p0 = hc + hf * 0.20 - hu * 0.07
    idle, high = (-60, -80, -90, -93, -72, -40), (40, 62, 82, 100, 118, 135)
    tip = p0
    for i in range(6):
        ang = math.radians(idle[i] + (high[i] - idle[i]) * P["trunk"] + P["curl"] * i / 5)
        d = hf * math.cos(ang) + hu * math.sin(ang)
        p1 = p0 + d * 0.078
        S.cone(g_body, p0, p1, 0.078 - i * 0.007, 0.071 - i * 0.007, EL)
        p0, tip = p1, p1
    for side in (-1, 1):
        phi = math.radians(28 + P["ear"])
        wide = unit(hr * side * math.cos(phi) - hf * math.sin(phi))
        nrm = unit(hf * math.cos(phi) + hr * side * math.sin(phi))
        c = hc + wide * 0.30 + hu * 0.05
        S.ell(g_ear, c, (0.19, 0.23, 0.045), EL_D, axes=(wide, hu, nrm))
        S.ell(g_in, c + nrm * 0.032 + wide * 0.01, (0.135, 0.17, 0.022), PINK, axes=(wide, hu, nrm), mat=4)
        ec = hc + hr * side * 0.105 + hu * 0.065 + hf * 0.205
        S.sph(g_eye, ec, 0.054, EL, mat=2, e=[*unit(hf - hr * side * 0.08), P["blink"], 0.20, 0.13, 0.08, *hu])
    return dict(tip=tip, head=hc)


def mango(S, c, wob=0.0):
    g = S.group(0.03)
    c = np.asarray(c, float)
    S.ell(g, c, (0.078, 0.095, 0.072), (1.0, 0.70, 0.10), mat=3)
    S.sph(g, c + V(0.02 + wob * 0.02, -0.045, 0.02), 0.058, (1.0, 0.45, 0.10), mat=3)
    g2 = S.group(0)
    S.cone(g2, c + V(0, 0.09, 0), c + V(0.05, 0.13, 0), 0.012, 0.03, (0.25, 0.60, 0.15), mat=4)


def ball(S, c):
    g = S.group(0.0)
    c = np.asarray(c, float)
    S.sph(g, c, 0.115, (0.95, 0.16, 0.16), mat=3)
    g2 = S.group(0.0)
    for a in range(3):
        d = unit(V(math.cos(a * 2.094), 0.35, math.sin(a * 2.094)))
        S.sph(g2, c + d * 0.045, 0.078, (1.0, 0.85, 0.15) if a % 2 == 0 else (0.2, 0.55, 0.95), mat=3)


def balloon(S, c, anchor):
    g = S.group(0.02)
    c = np.asarray(c, float)
    S.ell(g, c, (0.14, 0.17, 0.14), (1.0, 0.30, 0.55), mat=3)
    S.sph(g, c - V(0, 0.17, 0), 0.025, (1.0, 0.30, 0.55), mat=3)
    g2 = S.group(0.0)
    S.cone(g2, c - V(0, 0.19, 0), np.asarray(anchor, float), 0.006, 0.006, (0.95, 0.95, 0.95), mat=4)


PROPS = {"mango": mango, "ball": ball, "balloon": balloon}


# ---------------------------------------------------------------- the world (static)
def tree(S, x, z, h, s, leaf=(0.20, 0.58, 0.20), fruit=None, seed=0):
    rnd = random.Random(seed)
    g = S.group(0.06)
    S.cone(g, V(x, -0.05, z), V(x, h, z), 0.15 * s, 0.09 * s, (0.50, 0.32, 0.18), mat=4)
    S.cone(g, V(x, h * 0.75, z), V(x - 0.5 * s, h + 0.3 * s, z + 0.2 * s), 0.07 * s, 0.04 * s, (0.50, 0.32, 0.18), mat=4)
    S.cone(g, V(x, h * 0.8, z), V(x + 0.5 * s, h + 0.35 * s, z), 0.07 * s, 0.04 * s, (0.50, 0.32, 0.18), mat=4)
    gf = S.group(0.22 * s)
    blobs = [(0, 0.75, 0, 0.78), (-0.75, 0.55, 0.25, 0.62), (0.72, 0.6, 0.0, 0.62), (0.05, 0.45, 0.45, 0.55), (-0.3, 1.1, -0.2, 0.55), (0.4, 1.05, 0.2, 0.5)]
    for bx, by, bz, br in blobs:
        shade = rnd.uniform(0.88, 1.12)
        S.sph(gf, V(x + bx * s, h + by * s, z + bz * s), br * s, tuple(min(1, c * shade) for c in leaf), mat=4)
    if fruit:
        gm = S.group(0)
        for _ in range(9):
            bx, by, bz, br = rnd.choice(blobs)
            d = unit(V(rnd.uniform(-1, 1), rnd.uniform(-0.9, 0.1), rnd.uniform(0.2, 1)))
            S.sph(gm, V(x + bx * s, h + by * s, z + bz * s) + d * (br * s + 0.02), 0.075, fruit, mat=3)


def world(S, seed=1):
    rnd = random.Random(seed)
    g = S.group(1.5)
    for cx, cz, r in ((-9, -22, 7.0), (2, -26, 8.5), (12, -21, 6.5), (-18, -24, 7.5), (20, -27, 9)):
        S.sph(g, V(cx, -r * 0.55, cz), r, (0.40, 0.72, 0.30), mat=4)
    tree(S, 0.95, -0.75, 1.55, 1.0, leaf=(0.16, 0.55, 0.18), fruit=(1.0, 0.62, 0.08), seed=3)   # the mango tree
    gb = S.group(0.12)
    S.sph(gb, V(-0.2, 2.30, 0.0), 0.45, (0.17, 0.57, 0.19), mat=4)                               # branch over the kids
    S.sph(gb, V(0.45, 2.35, -0.4), 0.5, (0.16, 0.55, 0.18), mat=4)
    for x, z, h, s, sd in ((-3.6, -3.2, 1.7, 1.25, 5), (4.2, -3.6, 1.9, 1.4, 6), (-6.5, -6.5, 2.0, 1.6, 7),
                           (7.5, -7, 2.1, 1.7, 8), (-1.2, -8.5, 2.0, 1.6, 9), (2.8, -9.5, 2.2, 1.7, 10)):
        tree(S, x, z, h, s, leaf=(0.22 + rnd.uniform(-0.03, 0.05), 0.60, 0.22), seed=sd)
    # white picket fence
    for seg in range(6):
        gfence = S.group(0)
        x0 = -7.2 + seg * 2.4
        for i in range(8):
            x = x0 + i * 0.3
            S.cone(gfence, V(x, 0, -2.6), V(x, 0.50, -2.6), 0.045, 0.04, (0.97, 0.97, 0.95), mat=4)
        S.cone(gfence, V(x0 - 0.1, 0.18, -2.6), V(x0 + 2.3, 0.18, -2.6), 0.025, 0.025, (0.95, 0.95, 0.93), mat=4)
        S.cone(gfence, V(x0 - 0.1, 0.38, -2.6), V(x0 + 2.3, 0.38, -2.6), 0.025, 0.025, (0.95, 0.95, 0.93), mat=4)
    for bx, bz, bs in ((-2.6, -1.9, 0.45), (2.9, -1.7, 0.5), (-4.6, -2.2, 0.55), (4.9, -2.3, 0.5), (-1.6, -2.3, 0.35)):
        gbu = S.group(0.12)
        for dx, dy, dz, r in ((0, 0.5, 0, 0.6), (-0.6, 0.35, 0.1, 0.45), (0.6, 0.35, 0.05, 0.45), (0.1, 0.3, 0.45, 0.4)):
            S.sph(gbu, V(bx + dx * bs, dy * bs, bz + dz * bs), r * bs, (0.20, 0.56, 0.24), mat=4)
        gfl = S.group(0)
        for _ in range(7):
            d = unit(V(rnd.uniform(-1, 1), rnd.uniform(0.1, 1), rnd.uniform(0.2, 1)))
            S.sph(gfl, V(bx, 0.45 * bs, bz) + d * 0.62 * bs, 0.05, rnd.choice([(1, 0.35, 0.55), (1, 0.85, 0.2), (1, 1, 1)]), mat=4)
    # flowers, mushrooms and stones in the grass
    for i in range(46):
        x, z = rnd.uniform(-5, 5), rnd.uniform(-2.3, 2.2)
        if abs(z) < 0.55 and abs(x) < 3.2:
            continue
        gfl = S.group(0.0)
        col = rnd.choice([(1.0, 0.35, 0.55), (1.0, 0.85, 0.15), (1.0, 1.0, 1.0), (0.95, 0.45, 0.15), (0.7, 0.5, 1.0)])
        S.cone(gfl, V(x, 0, z), V(x, 0.10, z), 0.008, 0.008, (0.2, 0.6, 0.2), mat=4)
        for a in range(5):
            S.sph(gfl, V(x + 0.032 * math.cos(a * 1.257), 0.11, z + 0.032 * math.sin(a * 1.257)), 0.022, col, mat=4)
        S.sph(gfl, V(x, 0.118, z), 0.018, (1.0, 0.8, 0.1), mat=4)
    for x, z, r in ((-2.2, 0.9, 0.16), (2.5, 1.2, 0.13), (-3.4, -0.9, 0.2), (3.5, -1.0, 0.18)):
        gs = S.group(0.05)
        S.ell(gs, V(x, r * 0.4, z), (r * 1.2, r * 0.7, r), (0.62, 0.62, 0.66))
        S.ell(gs, V(x + r, r * 0.3, z + r * 0.3), (r * 0.7, r * 0.5, r * 0.6), (0.56, 0.56, 0.60))
    for x, z in ((-1.9, 1.5), (1.7, 1.7), (3.0, 0.3)):
        gm = S.group(0.01)
        S.cone(gm, V(x, 0, z), V(x, 0.10, z), 0.03, 0.025, (0.97, 0.94, 0.88))
        gc = S.group(0)
        S.ell(gc, V(x, 0.12, z), (0.085, 0.05, 0.085), (0.90, 0.16, 0.14), mat=3)
