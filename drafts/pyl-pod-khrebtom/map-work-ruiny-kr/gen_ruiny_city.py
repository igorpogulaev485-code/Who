#!/usr/bin/env python3
"""Генератор карты руин береговой крепости, v2 (черновик, не канон).
Метры: x — восток, y — север. Крепость строится в местной рамке (u — к суше/востоку, v — вдоль берега/к северу),
повёрнутой на 10° по часовой (берег и тракт тянутся на ССВ). Не трогает layout.json и build_layout.py.
"""
import json, math, random
from pathlib import Path
import numpy as np
from shapely.geometry import Polygon, LineString, Point, box, MultiPolygon
from shapely.ops import unary_union, nearest_points
from shapely import affinity

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "map-system" / "cities" / "ruiny-beregovoy-kreposti-city.json"
SEED = 23
rnd = random.Random(SEED)

# ---- окно: 420 м по ширине, высота по пропорции поля 1469×1140 ----
XM0, XM1 = -195.0, 225.0
HH = (XM1 - XM0) * 1140 / 1469 / 2
YM0, YM1 = -HH, HH
S = 1469 / (XM1 - XM0)
R_M = 30 / S + 0.5          # радиус диска номера в метрах (+запас)
MIN_D = 66 / S              # межцентровое

ROT = math.radians(-10.0)
X0, Y0 = 0.0, -4.0
def T(u, v):
    x = u * math.cos(ROT) - v * math.sin(ROT)
    y = u * math.sin(ROT) + v * math.cos(ROT)
    return (x + X0, y + Y0)
def TT(pts):
    return [T(u, v) for u, v in pts]
def tpoly(g):
    """полигон в (u,v) -> мир"""
    g = affinity.rotate(g, math.degrees(ROT), origin=(0, 0))
    return affinity.translate(g, X0, Y0)

def fix(g):
    return g if g.is_valid else g.buffer(0)
def polys(g):
    if g is None or g.is_empty: return []
    if g.geom_type == "Polygon": return [g]
    return [q for q in getattr(g, "geoms", []) if q.geom_type == "Polygon"]
def C(pts, nd=2):
    return [[round(x, nd), round(y, nd)] for x, y in pts]
def ring(g):
    if g.geom_type != "Polygon":
        g = max(polys(g), key=lambda q: q.area)
    return C(list(g.exterior.coords))
def hring(g):
    """полигон с дырками: {ext, holes}"""
    return dict(ext=C(list(g.exterior.coords)), holes=[C(list(r.coords)) for r in g.interiors])
def blob(cx, cy, rx, ry, n=12, j=0.2, ang=0.0):
    pts = []
    for i in range(n):
        t = 2 * math.pi * i / n
        k = 1 + rnd.uniform(-j, j)
        x, y = rx * k * math.cos(t), ry * k * math.sin(t)
        ca, sa = math.cos(ang), math.sin(ang)
        pts.append((cx + x * ca - y * sa, cy + x * sa + y * ca))
    return fix(Polygon(pts))

# ---------------- берег ----------------
def coast_u(v):
    u = -122 + 5 * math.sin(v / 37.0) + 3.5 * math.sin(v / 13.0 + 1.0)
    u += 9 * math.exp(-((v + 6) / 26.0) ** 2)          # бухточка у причала (вода ближе к воротам)
    u -= 10 * math.exp(-((v - 128) / 30.0) ** 2)       # каменистый мыс на северо-западе
    return u
coast_pts = [T(coast_u(v), v) for v in np.arange(-260, 261, 4)]
sea = fix(Polygon([(XM0 - 80, YM0 - 80)] + [T(coast_u(v), v) for v in np.arange(-260, 261, 4)] + [(XM0 - 80, YM1 + 80)]))
land_strip = fix(Polygon([T(coast_u(v) + 0.5, v) for v in np.arange(-260, 261, 4)] +
                         [T(coast_u(v) - 26 - 5 * math.sin(v / 31), v) for v in np.arange(260, -261, -4)]))
shoal = land_strip.difference(Polygon(TT([(coast_u(v) + 0.5, v) for v in np.arange(-260, 261, 4)] + [(400, 260), (400, -260)])).buffer(0))
shoal = fix(shoal).intersection(sea)

# ---------------- стены ----------------
U0, U1, V0, V1, VX = -80.0, 70.0, -120.0, 130.0, 50.0
def wall_seg(p0, p1, t0=None):
    """прясло толщиной 5.5–7.5 м с рваными гранями и выкусами на концах"""
    (u0, v0), (u1, v1) = p0, p1
    L = math.hypot(u1 - u0, v1 - v0)
    dx, dy = (u1 - u0) / L, (v1 - v0) / L
    nx, ny = -dy, dx
    t = t0 or rnd.uniform(5.6, 7.4)
    k = max(4, int(L / 5))
    a, b = [], []
    for i in range(k + 1):
        s = L * i / k
        wa = t / 2 * (1 + rnd.uniform(-0.12, 0.12))
        wb = t / 2 * (1 + rnd.uniform(-0.12, 0.12))
        if i in (0, k):
            wa *= rnd.uniform(0.6, 0.9); wb *= rnd.uniform(0.6, 0.9)
        a.append((u0 + dx * s + nx * wa, v0 + dy * s + ny * wa))
        b.append((u0 + dx * s - nx * wb, v0 + dy * s - ny * wb))
    g = fix(Polygon(a + b[::-1]))
    # выкусы на рваных концах
    for (uu, vv) in (p0, p1):
        g = g.difference(blob(uu, vv, rnd.uniform(2.0, 3.6), rnd.uniform(2.0, 3.6), 9, 0.3))
    # 1–2 щербины по внешней грани
    for _ in range(rnd.randint(1, 2)):
        s = rnd.uniform(0.2, 0.8) * L
        g = g.difference(blob(u0 + dx * s + nx * t / 2, v0 + dy * s + ny * t / 2, rnd.uniform(1.4, 2.4), rnd.uniform(1.2, 2.0), 8, 0.3))
    return max(polys(g), key=lambda q: q.area) if polys(g) else g, t

def split_side(p0, p1, gaps):
    """gaps — интервалы в долях отрезка"""
    out, cur = [], 0.0
    for g0, g1 in sorted(gaps):
        if g0 > cur: out.append((cur, g0))
        cur = max(cur, g1)
    if cur < 1: out.append((cur, 1.0))
    (u0, v0), (u1, v1) = p0, p1
    return [((u0 + (u1 - u0) * a, v0 + (v1 - v0) * a), (u0 + (u1 - u0) * b, v0 + (v1 - v0) * b)) for a, b in out]

def frac(a, b, x0, x1):
    return ((x0 - a) / (b - a), (x1 - a) / (b - a))

SIDES = {
    # имя: (p0, p1, [проёмы в координате стороны], тип проёмов)
    "west":  ((U0, V0 + 9), (U0, V1 - 22), [(-31, -15, "sea_gate"), (58, 80, "breach"), (-86, -76, "breach")]),
    "south": ((U0 + 9, V0), (U1 - 9, V0), [(-27, -9, "breach")]),
    "east":  ((U1, V0 + 9), (U1, V1 - 10), [(-49, -29, "land_gate"), (72, 86, "breach")]),
    "north": ((U0 + 20, V1), (U1 - 10, V1), [(14, 34, "breach")]),
    "cross": ((U0 + 4, VX), (U1 - 4, VX), [(-6, 8, "inner_gate"), (38, 50, "breach")]),
}
walls, openings = [], []
for name, (p0, p1, gl) in SIDES.items():
    along_v = abs(p1[0] - p0[0]) < 1e-6
    a, b = (p0[1], p1[1]) if along_v else (p0[0], p1[0])
    gaps = [frac(a, b, g0, g1) for g0, g1, _ in gl]
    for q0, q1 in split_side(p0, p1, gaps):
        g, t = wall_seg(q0, q1)
        walls.append(dict(side=name, poly=ring(tpoly(g)), t=round(t, 2)))
    for g0, g1, kind in gl:
        if along_v:
            c = (p0[0], (g0 + g1) / 2)
        else:
            c = ((g0 + g1) / 2, p0[1])
        openings.append(dict(side=name, kind=kind, c_uv=list(c), c=list(T(*c)), w=g1 - g0))
wall_u = unary_union([Polygon(w["poly"]) for w in walls])

# ---------------- башни ----------------
def round_tower(u, v, r, cut=None):
    outer = blob(u, v, r, r, 18, 0.06)
    inner = Point(u, v).buffer(r - 3.2, 16)
    shell = outer.difference(inner)
    floor = inner
    if cut is not None:          # полуобрушенная: срезаем половину со стороны моря
        ang, keep = cut
        half = Polygon([(u, v)] + [(u + 2 * r * math.cos(math.radians(ang + d)), v + 2 * r * math.sin(math.radians(ang + d))) for d in range(-100, 101, 20)])
        shell = shell.difference(half)
        floor = floor.difference(half)
        for _ in range(3):
            a = math.radians(ang + rnd.uniform(-70, 70)); rr = r * rnd.uniform(0.55, 1.0)
            shell = shell.difference(blob(u + rr * math.cos(a), v + rr * math.sin(a), 2.2, 2.0, 8, 0.3))
    else:
        a = rnd.uniform(0, 2 * math.pi)
        shell = shell.difference(blob(u + r * math.cos(a), v + r * math.sin(a), 2.0, 1.6, 8, 0.3))  # щербина
    return shell, floor

def square_tower(u, v, s, rot=0.0):
    outer = box(u - s / 2, v - s / 2, u + s / 2, v + s / 2)
    inner = box(u - s / 2 + 3, v - s / 2 + 3, u + s / 2 - 3, v + s / 2 - 3)
    shell = outer.difference(inner)
    shell = shell.difference(blob(u + s / 2, v + rnd.uniform(-s / 4, s / 4), 1.8, 2.2, 8, 0.3))
    return shell, inner

towers = []
for name, kind, u, v, r, cut in [
    ("SW", "round", U0, V0, 9.5, None),
    ("SE", "square", U1, V0, 17.0, None),
    ("NE", "round", U1, V1, 10.0, None),
    ("NW", "round", U0, V1, 10.5, (150, True)),   # полуобрушена к морю (запад-северо-запад)
    ("GS", "square", U1 + 1, -55.0, 11.0, None),  # надвратные у сухопутных ворот
    ("GN", "square", U1 + 1, -23.0, 11.0, None),
]:
    if kind == "round":
        sh, fl = round_tower(u, v, r, cut)
    else:
        sh, fl = square_tower(u, v, r)
    towers.append(dict(name=name, kind=kind, half=cut is not None,
                       shell=[hring(q) for q in polys(tpoly(sh))], floor=[ring(tpoly(q)) for q in polys(fl)],
                       c=list(T(u, v)), r=r))
tower_u = unary_union([Polygon(p["ext"], p["holes"]) for t in towers for p in t["shell"]])

# ---------------- донжон 28 м ----------------
DU, DV, DS = -44.0, 12.0, 28.0
d_out = box(DU - DS / 2, DV - DS / 2, DU + DS / 2, DV + DS / 2)
d_in = box(DU - DS / 2 + 3.6, DV - DS / 2 + 3.6, DU + DS / 2 - 3.6, DV + DS / 2 - 3.6)
d_shell = d_out.difference(d_in)
# западная (морская) грань обрушена — пролом с осыпью
d_shell = d_shell.difference(blob(DU - DS / 2 + 0.5, DV + 2, 5.0, 7.5, 12, 0.2))
d_shell = d_shell.difference(blob(DU + DS / 2 - 1, DV - 6, 1.6, 2.4, 8, 0.2))   # вход со двора
parts = []
for g in [box(DU - DS / 2 + 3.6, DV - 1.0, DU - 3.5, DV + 1.0),      # перегородка с запада до прохода
          box(DU + 2.0, DV - 1.0, DU + DS / 2 - 3.6, DV + 1.0),      # и после прохода
          box(DU - 1.0, DV + 1.0, DU + 1.0, DV + DS / 2 - 3.6),      # север: делит на две комнаты
          box(DU + 4.5, DV - DS / 2 + 3.6, DU + 6.3, DV - 5.0)]:     # малая каморка на юго-востоке
    parts.append(g.difference(blob(g.centroid.x, g.centroid.y, 0.9, 0.9, 6, 0.2)) if g.area > 30 else g)
stair = box(DU + 6.5, DV + 5.0, DU + 10.0, DV + 8.5)
d_rubble = [blob(DU + rnd.uniform(-9, 9), DV + rnd.uniform(-9, 9), rnd.uniform(1.2, 2.6), rnd.uniform(1.0, 2.0), 8, 0.3) for _ in range(9)]
d_rubble = [g.difference(stair).intersection(d_in) for g in d_rubble]
donjon = dict(
    outer=ring(tpoly(d_out)),
    shell=[hring(q) for q in polys(tpoly(d_shell))],
    floor=ring(tpoly(d_in)),
    parts=[ring(tpoly(q)) for g in parts for q in polys(g)],
    stair=ring(tpoly(stair)),
    rubble=[ring(tpoly(q)) for g in d_rubble for q in polys(g)],
    c=list(T(DU, DV)), size=DS,
)
donjon_g = tpoly(d_out)

# ---------------- остовы казарм и корпусов ----------------
def shell_building(u0, u1, v0, v1, bites=3, part_at=None):
    o = box(u0, v0, u1, v1)
    sh = o.difference(o.buffer(-1.9, join_style=2))
    for _ in range(bites):
        side = rnd.choice(["s", "n", "w", "e"])
        if side in "sn":
            uu = rnd.uniform(u0 + 3, u1 - 3); vv = v0 if side == "s" else v1
        else:
            vv = rnd.uniform(v0 + 3, v1 - 3); uu = u0 if side == "w" else u1
        sh = sh.difference(blob(uu, vv, rnd.uniform(2.4, 4.5), rnd.uniform(2.4, 4.5), 9, 0.25))
    pp = []
    if part_at:
        for (a0, b0, a1, b1) in part_at:
            g = box(min(a0, a1), min(b0, b1), max(a0, a1), max(b0, b1))
            pp.append(g)
    return sh, pp, o

barracks = []
for (u0, u1, v0, v1, parts_) in [
    (-62, 2, -113, -99, [(-40, -112, -38.8, -100), (-18, -112, -16.8, -104)]),    # казарма у южной стены
    (51, 64, -12, 40, [(51.5, 12, 63.5, 13.2)]),                                 # корпус у восточной стены
    (-8, 46, 100, 123, [(14, 101, 15.2, 122), (30, 101, 31.2, 112)]),            # хозяйственный двор на севере
    (-72, -44, 64, 86, [(-58, 65, -56.8, 80)]),                                  # конюшня / сараи
]:
    sh, pp, o = shell_building(u0, u1, v0, v1, bites=3, part_at=parts_)
    barracks.append(dict(walls=[ring(tpoly(q)) for q in polys(sh)],
                         parts=[ring(tpoly(q)) for q in pp],
                         footprint=ring(tpoly(o)), c=list(T((u0 + u1) / 2, (v0 + v1) / 2))))
barr_u = unary_union([Polygon(p) for b in barracks for p in b["walls"] + b["parts"]])

# ---------------- колодец, провалы, цистерна ----------------
well = dict(c=list(T(14, -42)), r=2.3)
pits = []
for (u, v, r, kind) in [(-30, -70, 4.4, "collapse"), (40, -20, 2.8, "collapse"), (-22, 112, 3.0, "collapse"), (-4, -12, 2.4, "collapse")]:
    g = blob(u, v, r, r * 0.85, 12, 0.18, rnd.uniform(0, 3))
    pits.append(dict(kind=kind, poly=ring(tpoly(g)), c=list(T(u, v)), r=r))
cist = box(26, -82, 34, -75)
pits.append(dict(kind="cistern", poly=ring(tpoly(cist)), c=list(T(30, -78.5)), r=4.0))
pit_u = unary_union([Polygon(p["poly"]) for p in pits])
sealed = dict(c=list(T(DU + DS / 2 + 0.4, DV + 9)), ang=-10.0)  # заложенный проём у основания донжона (снаружи, восток)

# ---------------- осыпи (наружу от проломов и под башнями) ----------------
scree = []
def fan(u, v, du, dv, w, n_st=8, k=1.0):
    L = math.hypot(du, dv); ex, ey = du / L, dv / L; nx, ny = -ey, ex
    pts = [(u + nx * w * 0.35, v + ny * w * 0.35)]
    for i in range(9):
        t = (i / 8 - 0.5) * 2
        r = L * (0.75 + 0.25 * (1 - abs(t))) * rnd.uniform(0.85, 1.1)
        pts.append((u + ex * r + nx * t * w * 0.55, v + ey * r + ny * t * w * 0.55))
    pts.append((u - nx * w * 0.35, v - ny * w * 0.35))
    g = fix(Polygon(pts))
    stones = []
    for _ in range(int(n_st * k)):
        t = rnd.random() ** 0.8; s_ = rnd.uniform(-0.45, 0.45)
        stones.append(dict(c=list(T(u + ex * L * t * 0.9 + nx * s_ * w * t, v + ey * L * t * 0.9 + ny * s_ * w * t)),
                           r=round(rnd.uniform(0.5, 1.7), 2)))
    scree.append(dict(poly=ring(tpoly(g)), stones=stones))
    return g

for o in openings:
    if o["kind"] != "breach": continue
    u, v = o["c_uv"]
    d = {"west": (-1, 0), "east": (1, 0), "south": (0, -1), "north": (0, 1), "cross": (0, 1)}[o["side"]]
    L = o["w"] * 0.95 + 6
    fan(u + d[0] * 2, v + d[1] * 2, d[0] * L, d[1] * L, o["w"] * 1.3, 12)
    fan(u - d[0] * 2, v - d[1] * 2, -d[0] * L * 0.45, -d[1] * L * 0.45, o["w"] * 0.9, 5)
# большая осыпь из полуобрушенной СЗ-башни к морю
fan(U0 - 4, V1 + 2, -26, 6, 30, 22)
# под донжоном (обрушенная западная грань) — внутрь двора и к морю
fan(DU - DS / 2 - 1, DV + 3, -11, 0, 14, 8)
# у подножия башен
for (u, v, du, dv) in [(U0 - 8, V0 - 6, -8, -7), (U1 + 9, V0 - 8, 7, -8), (U1 + 8, V1 + 7, 8, 6)]:
    fan(u, v, du, dv, 10, 6)
# мелкие осыпи по внешней грани куртин
for (u, v, du, dv) in [(U0 - 4, -50, -9, 0), (U0 - 4, 30, -8, 0), (U1 + 4, 20, 8, 0), (U1 + 4, -95, 8, 0),
                       (-40, V0 - 4, 0, -9), (40, V0 - 4, 0, -8), (-30, V1 + 4, 0, 7), (50, V1 + 4, 0, 6)]:
    fan(u, v, du, dv, rnd.uniform(7, 11), 5)

# ---------------- морские ворота, ступени, причал ----------------
SG_V = -23.0
steps = []
for i in range(5):
    u0 = U0 - 3.5 - i * 3.0
    g = box(u0 - 3.0, SG_V - 6 + i * 0.4, u0, SG_V + 6 - i * 0.4)
    g = g.difference(blob(u0 - 1.5, SG_V + rnd.uniform(-5, 5), 1.4, 1.2, 7, 0.3))
    steps.append(ring(tpoly(g)))
# каменный корень причала — по пляжу до уреза, конец разбит
cu = coast_u(SG_V)
stump = Polygon([(U0 - 18, SG_V - 5), (cu - 3, SG_V - 4.5), (cu - 7, SG_V - 2), (cu - 4.5, SG_V + 1.5), (cu - 9, SG_V + 4.8), (U0 - 18, SG_V + 5)])
stump = fix(stump)
# сваи — два ряда, уходят в море, редеют и кренятся
piles = []
for i in range(14):
    du = cu - 10 - i * 4.6 + rnd.uniform(-1, 1)
    for side in (-1, 1):
        if rnd.random() < 0.18 + i * 0.035: continue
        v = SG_V + side * (3.6 + rnd.uniform(-0.6, 0.6)) + i * 0.15
        piles.append(dict(c=list(T(du, v)), r=round(rnd.uniform(0.55, 0.85), 2),
                          tilt=round(rnd.uniform(-25, 25), 1), broken=rnd.random() < 0.35))
# обломки настила в воде вдоль свай и сносимые к югу
deck = []
for i in range(11):
    du = cu - 12 - i * 5.4 + rnd.uniform(-1.5, 1.5)
    dv = SG_V + rnd.uniform(-4, 4) - i * 0.9 * rnd.random()
    w, h = rnd.uniform(3.0, 6.5), rnd.uniform(0.8, 1.3)
    g = affinity.rotate(box(du - w / 2, dv - h / 2, du + w / 2, dv + h / 2), rnd.uniform(-60, 60), origin=(du, dv))
    deck.append(ring(tpoly(g)))
# 2 сохранившихся куска настила на сваях
for (du, w) in [(cu - 14, 9), (cu - 30, 6)]:
    g = affinity.rotate(box(du - w / 2, SG_V - 3.4, du + w / 2, SG_V + 3.4), rnd.uniform(-6, 6), origin=(du, SG_V))
    deck.append(ring(tpoly(g)))
# доски, выброшенные на пляж (№21) — южнее причала
beach_debris = []
DEB_V = -58.0
for i in range(10):
    v = DEB_V + rnd.choice([-1, 1]) * rnd.uniform(9, 20); u = coast_u(v) + rnd.uniform(2, 13)
    w, h = rnd.uniform(3.5, 7.0), rnd.uniform(0.9, 1.4)
    g = affinity.rotate(box(u - w / 2, v - h / 2, u + w / 2, v + h / 2), rnd.uniform(-80, 80), origin=(u, v))
    beach_debris.append(ring(tpoly(g)))
# обломок киля/бочка
barrel = dict(c=list(T(coast_u(DEB_V - 14) + 9, DEB_V - 14)), r=1.1)

# ---------------- береговые камни, мыс №11, соль №22 ----------------
rocks = []
for v in np.arange(-240, 240, 3.3):
    if rnd.random() < 0.55:
        u = coast_u(v) + rnd.uniform(-14, 4)
        rocks.append(dict(c=list(T(u, v)), r=round(rnd.uniform(0.7, 2.4), 2), wet=u < coast_u(v)))
ROCK_V = 118.0      # каменная отмель под мысом
for _ in range(26):
    v = ROCK_V + rnd.uniform(-22, 22); u = coast_u(v) + rnd.uniform(-22, 6)
    rocks.append(dict(c=list(T(u, v)), r=round(rnd.uniform(1.2, 3.6), 2), wet=u < coast_u(v)))
rock_band = []   # тёмные плиты-гряды в прибое
for _ in range(7):
    v = ROCK_V + rnd.uniform(-20, 20); u = coast_u(v) - rnd.uniform(3, 18)
    rock_band.append(ring(tpoly(blob(u, v, rnd.uniform(3, 6), rnd.uniform(1.4, 2.6), 9, 0.3, rnd.uniform(0, 3)))))
SALT_V = -95.0
salt = []
for (u, v, rx, ry) in [(U0 - 3.9, SALT_V + 2, 1.6, 9), (U0 - 3.9, SALT_V - 14, 1.4, 6), (U0 - 11, SALT_V - 4, 5, 3.2),
                       (U0 - 16, SALT_V + 5, 4, 2.6), (U0 - 20, SALT_V - 8, 3.4, 2.2)]:
    salt.append(ring(tpoly(blob(u, v, rx, ry, 10, 0.25))))
salt_rocks = [dict(c=list(T(U0 - rnd.uniform(9, 22), SALT_V + rnd.uniform(-10, 10))), r=round(rnd.uniform(1.0, 2.2), 2)) for _ in range(8)]

# ---------------- прибой ----------------
surf = []
for band in range(4):
    v = -300.0
    while v < 300:
        v += rnd.uniform(5, 12)
        u = coast_u(v) - 2.2 - band * 6.5 - rnd.uniform(0, 2.5)
        if abs(v - ROCK_V) < 24: u -= rnd.uniform(0, 4)
        half = rnd.uniform(3, 8) * (1 - band * 0.12)
        p0 = T(u + rnd.uniform(-0.5, 0.5), v - half); p1 = T(u - rnd.uniform(0.4, 1.6), v); p2 = T(u + rnd.uniform(-0.5, 0.5), v + half * 0.9)
        surf.append(dict(pts=C([p0, p1, p2]), w=round(rnd.uniform(0.8, 1.8) * (1 - band * 0.15), 2)))

# ---------------- тракт и колеи ----------------
TB = math.radians(12.1)
TD = (math.sin(TB), math.cos(TB))
gate_w = T(U1, -39)
TRP = (gate_w[0] + 36, gate_w[1])      # ось тракта в 36 м восточнее ворот
def tract_xy(s):
    bump = 3.0 * math.exp(-(s / 40) ** 2)   # чуть отходит от осыпи у ворот
    return (TRP[0] + TD[0] * s + TD[1] * bump, TRP[1] + TD[1] * s - TD[0] * bump)
tract = [tract_xy(s) for s in np.arange(-260, 261, 8)]
# старые колеи обхода (№19): петля восточнее тракта у ворот, вокруг кучи камня
def off(s, d):
    x, y = tract_xy(s); return (x + TD[1] * d, y - TD[0] * d)
ruts = [[off(s, 6 + 13 * math.exp(-((s + 6) / 26) ** 2)) for s in np.arange(-70, 60, 4)],
        [off(s, 8.5 + 13 * math.exp(-((s + 6) / 26) ** 2)) for s in np.arange(-64, 54, 4)]]
rut_heap = dict(poly=ring(blob(*off(-6, 7.5), 5.5, 4.0, 10, 0.25, 0.3)))   # завал, который объезжают
rut_heap_stones = [dict(c=list(off(-6 + rnd.uniform(-5, 5), 7.5 + rnd.uniform(-3, 3))), r=round(rnd.uniform(0.6, 1.5), 2)) for _ in range(8)]
# подход от ворот к тракту
gate_path = [T(U1 + 6, -39), T(U1 + 16, -40), off(-9, -1)]

# ---------------- тропы, промоины, бурьян, кусты, валуны ----------------
paths = [
    dict(kind="court", pts=C(TT([(U1 - 4, -39), (40, -36), (10, -30), (-18, -22), (-28, -6)]))),
    dict(kind="court", pts=C(TT([(-28, -6), (-50, -14), (-66, -22), (U0 + 4, SG_V)]))),
    dict(kind="court", pts=C(TT([(10, -30), (4, 10), (1, 44), (1, 60), (8, 90)]))),
    dict(kind="trail", pts=C(TT([(coast_u(v) + 9 + 3 * math.sin(v / 20), v) for v in np.arange(-180, 200, 10)]))),   # тропа вдоль пляжа
    dict(kind="trail", pts=C(TT([(24, V1 + 3), (40, 150), (70, 166), (100, 175)]) + [list(off(150, -1))])),            # от северного пролома к тракту
    dict(kind="trail", pts=C(TT([(-18, V0 - 3), (-12, -140), (6, -150)]) + [list(off(-120, -1))])),                    # от южного пролома
    dict(kind="faint", pts=C([off(-95, -1), off(-98, -14), T(30, -142)])),                                             # к старому кострищу
    dict(kind="trail", pts=C([off(40, 2), (TRP[0] + 70, TRP[1] + 55), (TRP[0] + 105, TRP[1] + 70), (XM1 + 5, TRP[1] + 74)])),  # тропа вглубь суши
]
gullies = []
for pts in [
    [(XM1 + 5, -95), (190, -102), (165, -98), (140, -112), off(-70, 6)],
    [(XM1 + 5, 40), (200, 33), (182, 44), (165, 30), (150, 36)],
    [T(-10, -150), T(-40, -146), T(-70, -152), T(-100, -149), T(coast_u(-150) + 1, -150)],
    [(XM1 + 5, 128), (196, 121), (176, 130), (160, 117)],
]:
    gullies.append(C(pts))

weeds = []   # участки бурьяна (№16 — во дворе северного яруса)
WEED16 = (24, 76)
for (u, v, rx, ry, a) in [(24, 76, 15, 9, 0.3), (-12, -55, 12, 7, 1.0), (30, 8, 10, 6, 2.0), (-60, -84, 9, 5, 0.6),
                          (-30, 88, 8, 5, 1.2), (52, -105, 6, 4, 0.2)]:
    weeds.append(dict(poly=ring(tpoly(blob(u, v, rx, ry, 14, 0.22, a))), inside=True))
for (x, y, rx, ry, a) in [(170, 90, 18, 9, 0.5), (190, -40, 16, 8, 1.4), (125, -140, 14, 6, 0.2), (150, 140, 12, 7, 2.2),
                          (-60, -150, 16, 6, 0.1), (100, 150, 9, 5, 0.8), (205, 10, 9, 14, 0.0)]:
    weeds.append(dict(poly=ring(blob(x, y, rx, ry, 14, 0.25, a)), inside=False))

bush_clusters = []
for (x, y, n, rmax) in [(150, 60, 7, 4.2), (185, 95, 5, 3.4), (205, -75, 8, 4.6), (160, -60, 4, 2.8), (130, 120, 5, 3.6),
                        (210, 150, 6, 4.0), (175, -135, 7, 4.4), (140, 15, 3, 2.4), (205, 55, 4, 3.0),
                        (110, -150, 4, 3.2), (85, 145, 3, 2.6), (-110, -150, 5, 3.0), (-100, 150, 4, 2.8),
                        (-35, -152, 4, 2.8), (40, 155, 5, 3.4), (195, -10, 3, 2.2),
                        (100, 100, 4, 3.0), (95, 20, 3, 2.4), (215, -150, 4, 3.2), (165, -10, 5, 3.8), (130, 150, 3, 2.6), (215, 85, 3, 2.6)]:
    bs = []
    for i in range(n):
        a = rnd.uniform(0, 2 * math.pi); d = rnd.uniform(0, rmax * 1.7)
        bs.append(dict(c=[round(x + d * math.cos(a), 2), round(y + d * math.sin(a), 2)], r=round(rnd.uniform(rmax * 0.4, rmax), 2),
                       kind=rnd.choice(["bush", "scrub", "thorn"])))
    bush_clusters.append(bs)
boulders = []
for (x, y, r) in [(175, 75, 3.2), (198, -20, 2.4), (150, -120, 3.6), (120, 85, 2.0), (210, 120, 2.8), (185, -150, 2.2),
                  (95, -95, 1.8), (165, 150, 2.6), (128, -30, 1.6), (210, -110, 3.0), (60, 160, 1.8), (-30, -150, 1.6),
                  (180, 20, 2.2), (140, -80, 2.6), (200, 60, 1.8), (100, 60, 1.6)]:
    boulders.append(dict(c=[x, y], r=r))
    for _ in range(rnd.randint(1, 3)):
        boulders.append(dict(c=[round(x + rnd.uniform(-6, 6), 2), round(y + rnd.uniform(-6, 6), 2)], r=round(r * rnd.uniform(0.3, 0.55), 2)))

# ---------------- следы боя, знаки, гнёзда, кострище ----------------
BATTLE = (50, 80)
shot = [dict(c=list(T(BATTLE[0] + rnd.uniform(-9, 9), BATTLE[1] + rnd.uniform(-8, 8))), r=round(rnd.uniform(0.45, 0.8), 2)) for _ in range(11)]
iron = [dict(c=list(T(BATTLE[0] + rnd.uniform(-8, 8), BATTLE[1] + rnd.uniform(-7, 7))), a=round(rnd.uniform(0, 180), 1), L=round(rnd.uniform(1.4, 2.8), 2)) for _ in range(6)]
scorch = [ring(tpoly(blob(U1 - 4.5, 64, 2.0, 7, 10, 0.25))), ring(tpoly(blob(U1 - 4.5, 92, 1.8, 5, 10, 0.25)))]
shields = [dict(c=list(T(-5, VX - 4.6)), ang=-10.0), dict(c=list(T(8.5, VX - 4.6)), ang=-10.0),
           dict(c=list(T(U1 - 5, -51)), ang=-10.0)]
nests = [dict(c=list(T(U0, V1)), r=1.6), dict(c=list(T(U0 - 5, V1 + 6)), r=1.2), dict(c=list(T(U1, V1)), r=1.4)]
BEAST = (-62, V1 + 12)        # норы и следы в осыпи у СЗ-башни (№17)
burrows = [dict(c=list(T(BEAST[0] + dx, BEAST[1] + dy)), r=0.9) for dx, dy in [(-3, 1), (2, -1.5), (5, 2)]]
tracks = [dict(c=list(T(BEAST[0] + 8 + i * 3.2, BEAST[1] - 2 + (i % 2) * 1.2)), a=-10 + i * 4) for i in range(8)]
CAMP = (30, -142)
camp = dict(fire=list(T(*CAMP)), sack=list(T(CAMP[0] + 4, CAMP[1] + 2.5)), stones=6)

# ---------------- места и маркеры ----------------
hard = unary_union([wall_u, tower_u, donjon_g, barr_u, pit_u, Point(*well["c"]).buffer(well["r"] + 0.4), sea, tpoly(stump)])
frame_ok = box(XM0 + 30 / S + 9, YM0 + 30 / S + 9, XM1 - 30 / S - 9, YM1 - 30 / S - 9)
walls_block = unary_union([wall_u, tower_u, donjon_g, barr_u])

def G(coords):
    return fix(Polygon(coords))
targets = {
    1: (donjon_g, T(DU + 26, DV - 2)),
    2: (Point(*T(22, -8)).buffer(3), T(22, -8)),
    3: (Point(*T(U1, -39)).buffer(4), T(U1 + 17, -39)),
    4: (unary_union([G(w["poly"]) for w in walls if w["side"] == "south"]), T(-48, V0 - 15)),
    5: (unary_union([Polygon(p["ext"], p["holes"]) for t in towers if t["name"] == "SE" for p in t["shell"]]), T(U1 - 20, V0 + 18)),
    6: (Point(*T(U0, SG_V)).buffer(4), T(U0 + 15, SG_V - 12)),
    7: (unary_union([stump] and [tpoly(stump)]), T(cu + 6, SG_V + 17)),
    8: (G(pits[-1]["poly"]), T(30, -93)),
    9: (unary_union([G(p) for p in barracks[0]["walls"]]), T(-30, -86)),
    10: (Point(*well["c"]).buffer(well["r"]), T(14, -56)),
    11: (unary_union([G(p) for p in rock_band]), T(coast_u(ROCK_V) + 4, ROCK_V)),
    12: (G(scree[0]["poly"]) if False else None, None),
    13: (G(pits[0]["poly"]), T(-30, -56)),
    14: (Point(*T(*BATTLE)).buffer(6), T(*BATTLE)),
    15: (Point(*T(1, VX)).buffer(4), T(1, VX - 16)),
    16: (G(weeds[0]["poly"]), T(*WEED16)),
    17: (Point(*T(*BEAST)).buffer(5), T(*BEAST)),
    18: (LineString(tract).buffer(4), off(95, 0)),
    19: (LineString(ruts[0]).buffer(2), off(-6, 19)),
    20: (Point(*T(*CAMP)).buffer(2), T(CAMP[0] - 14, CAMP[1] + 2)),
    21: (unary_union([G(p) for p in beach_debris]), T(coast_u(DEB_V) + 10, DEB_V)),
    22: (unary_union([G(p) for p in salt]), T(U0 - 14, SALT_V)),
}
# №12 — осыпь из западного пролома (58–80): ищем её фан
west_breach = [o for o in openings if o["side"] == "west" and o["kind"] == "breach" and o["c_uv"][1] > 0][0]
wb = Point(*west_breach["c"])
sc12 = min(scree, key=lambda s: G(s["poly"]).centroid.distance(wb) + (0 if G(s["poly"]).centroid.x < wb.x else 99))
targets[12] = (G(sc12["poly"]), G(sc12["poly"]).centroid.coords[0])

ON_OBJECT = {2, 11, 12, 14, 16, 17, 18, 19, 21, 22}   # номер ставится прямо на свой объект на местности
placed = {}
order = [1, 6, 7, 12, 11, 22, 21, 17, 3, 5, 4, 20, 13, 8, 9, 10, 2, 15, 16, 14, 18, 19]
for n in order:
    tgt, seed = targets[n]
    cand = [seed]
    for r in np.arange(1.5, 40, 1.5):
        for a in range(0, 360, 10):
            cand.append((seed[0] + r * math.cos(math.radians(a)), seed[1] + r * math.sin(math.radians(a))))
    best = None
    for (x, y) in cand:
        p = Point(x, y)
        if not frame_ok.contains(p): continue
        disc = p.buffer(R_M)
        if disc.intersects(hard) and disc.intersection(hard).area > 0.05: continue
        if any(math.hypot(x - q[0], y - q[1]) < MIN_D for q in placed.values()): continue
        # выноска: от края диска к ближайшей точке объекта, не через стены (кроме самого объекта)
        d = tgt.distance(p)
        if d > R_M + 9: continue
        if d > R_M + 0.8:
            q = nearest_points(p, tgt)[1]
            seg = LineString([(x + (q.x - x) * R_M / d, y + (q.y - y) * R_M / d), (q.x, q.y)])
            blk = walls_block.difference(tgt.buffer(0.8)) if not tgt.is_empty else walls_block
            if seg.length > 1 and seg.intersects(blk.union(pit_u.difference(tgt.buffer(0.8)))): continue
        best = (round(x, 1), round(y, 1)); break
    if best is None:
        raise SystemExit(f"нет места для №{n}")
    placed[n] = best

NAMES = {1: "Донжон", 2: "Внутренний двор", 3: "Сухопутные ворота", 4: "Куртины (стены)", 5: "Угловые башни",
         6: "Морские ворота / вылаз к воде", 7: "Разрушенный причал", 8: "Подземелья и цистерны",
         9: "Руины казарм и корпусов", 10: "Колодец двора", 11: "Прибой и каменная отмель", 12: "Осыпи и завалы",
         13: "Провалы", 14: "Следы боя", 15: "Сбитые знаки", 16: "Бурьян и трава двора", 17: "Птицы и зверь",
         18: "Береговой тракт", 19: "Колеи и обход", 20: "Свежие следы", 21: "Обломки у воды", 22: "Соль и налёт на камне"}
places = []
for n in range(1, 23):
    tgt = targets[n][0]
    p = Point(*placed[n])
    d = tgt.distance(p)
    anchor = None
    if d > R_M + 0.8:
        q = nearest_points(p, tgt)[1]; anchor = [round(q.x, 2), round(q.y, 2)]
    places.append(dict(n=n, name=NAMES[n], group="places" if n <= 10 else "traces",
                       markers=[list(placed[n])], anchor=anchor, leader_m=round(max(0, d - R_M), 1)))

arrows = [
    dict(name="mol", text="к Драконьему Молу\n~24 км", bearing_deg=4.1, tract_bearing_deg=12.1, ang_math=90 - 12.1,
         at=list(tract_xy((YM1 - 20 - TRP[1]) / TD[1])), label_at=[tract_xy((YM1 - 40 - TRP[1]) / TD[1])[0] + 46, YM1 - 34],
         note="Мол: азимут 4,1°, 24,06 км по layout; древко по тракту 12,1°"),
    dict(name="prichal", text="к Звёздному Причалу\n~28 км", bearing_deg=199.1, tract_bearing_deg=192.1, ang_math=90 - 192.1,
         at=list(tract_xy((YM0 + 20 - TRP[1]) / TD[1])), label_at=[tract_xy((YM0 + 40 - TRP[1]) / TD[1])[0] + 52, YM0 + 30],
         note="Причал: азимут 199,1°, 27,51 км по layout (~28 км на указателе); древко по тракту 192,1°"),
]

data = dict(
    meta=dict(id="ruiny-kr", title="Руины береговой крепости",
              subtitle="бой при высадке · берег между Молом и Причалом\nчерновик кампании «Пыль под Хребтом», не канон",
              extent=[XM0, XM1, YM0, YM1], seed=SEED, version="v2", scale_note="метры, север вверх",
              origin="local (0,0) — середина двора; крепость повёрнута на 10° по часовой вдоль берега; layout ruiny_kr (45.0, 298) не сдвигался",
              fortress_m="куртины 150 × 250 м (с башнями и осыпями ≈ 300 м вдоль берега); главный двор ≈150 × 170 м, северный хозяйственный ярус ≈80 м",
              window_m=f"{XM1 - XM0:.0f} × {YM1 - YM0:.1f} м"),
    color="#5c4a36",
    coast=dict(pts=C(coast_pts), sea=ring(sea), shoal=[ring(q) for q in polys(shoal)]),
    surf=surf, rocks=rocks, rock_band=rock_band, salt=salt, salt_rocks=salt_rocks,
    walls=walls, openings=openings, towers=towers, donjon=donjon, barracks=barracks, well=well, pits=pits, sealed=sealed,
    scree=scree, steps=steps, pier=dict(stump=ring(tpoly(stump)), piles=piles, deck=deck),
    beach_debris=beach_debris, barrel=barrel,
    tract=dict(pts=C(tract), w=7.0), ruts=[C(r) for r in ruts], rut_heap=rut_heap, rut_heap_stones=rut_heap_stones,
    gate_path=C(gate_path), paths=paths, gullies=gullies, weeds=weeds, bush_clusters=bush_clusters, boulders=boulders,
    shot=shot, iron=iron, scorch=scorch, shields=shields, nests=nests, burrows=burrows, tracks=tracks, camp=camp,
    places=places, arrows=arrows,
)
OUT.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"wrote {OUT}  window {XM1-XM0:.0f}×{YM1-YM0:.1f} м  S={S:.3f} px/м  R_M={R_M:.1f} MIN_D={MIN_D:.1f}")
for p in places:
    print(f"  {p['n']:2d} {p['name']:32s} {p['markers'][0]}  выноска {p['leader_m']} м")
