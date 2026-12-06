#!/usr/bin/env python3
"""Генератор карты Якорной Пади (черновик кампании «Пыль под Хребтом», не канон).
Метры: x — восток, y — север; (0; 0) — вершина излома тракта в деревне. Север вверху.
Выход: map-system/cities/yakornaya-pad-city.json. layout.json не читает и не меняет.
Направления сверены с layout (только чтение, 06.12.2026): «Сухой Якорь» 21,26 км, азимут 41,2°;
Полуденка 32,80 км, 142,4°; Лом Эскадры 43,17 км, 256,6° (дороги схемы нет — колея).
"""
import json, math, random
from pathlib import Path
import numpy as np
from shapely.geometry import Polygon, Point, LineString, box
from shapely.ops import unary_union, nearest_points
from shapely import affinity

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "map-system" / "cities" / "yakornaya-pad-city.json"
SEED = 41
rnd = random.Random(SEED)
XM0, XM1 = -200.0, 160.0
HH = (XM1 - XM0) * 1140 / 1469 / 2
YM0, YM1 = -HH, HH
S = 1469 / (XM1 - XM0)
R_M = 30 / S + 0.5
MIN_D = 66 / S

def fix(g): return g if g.is_valid else g.buffer(0)
def C(pts, nd=2): return [[round(float(x), nd), round(float(y), nd)] for x, y in pts]
def polys(g):
    if g.is_empty: return []
    if g.geom_type == "Polygon": return [g]
    return [q for q in g.geoms if q.geom_type == "Polygon"]
def ring(g):
    g = max(polys(g), key=lambda q: q.area) if g.geom_type != "Polygon" else g
    return C(list(g.exterior.coords)[:-1])
def rect(cx, cy, w, l, ang):
    """прямоугольник: l — вдоль оси ang (градусы от востока), w — поперёк"""
    a = math.radians(ang); ux, uy = math.cos(a), math.sin(a); vx, vy = -uy, ux
    return Polygon([(cx + sx * ux * l / 2 + sy * vx * w / 2, cy + sx * uy * l / 2 + sy * vy * w / 2)
                    for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
def blob(cx, cy, rx, ry, n=14, j=0.18, ang=0.0):
    a0 = math.radians(ang); pts = []
    for i in range(n):
        t = 2 * math.pi * i / n; k = 1 + rnd.uniform(-j, j)
        x, y = rx * k * math.cos(t), ry * k * math.sin(t)
        pts.append((cx + x * math.cos(a0) - y * math.sin(a0), cy + x * math.sin(a0) + y * math.cos(a0)))
    return fix(Polygon(pts))

# ---------------- тракт: одна сплошная дорога с изломом ~79° в деревне ----------------
B_NE, B_SE = 41.2, 142.4                     # азимуты плеч тракта от вершины (к «Сухому Якорю» и к Полуденке)
U_NE = (math.sin(math.radians(B_NE)), math.cos(math.radians(B_NE)))
U_SE = (math.sin(math.radians(B_SE)), math.cos(math.radians(B_SE)))
NL_NE = (-U_NE[1], U_NE[0]); NR_NE = (U_NE[1], -U_NE[0])     # СЗ (внешняя) / ЮВ (внутренняя) сторона
NL_SE = (-U_SE[1], U_SE[0]); NR_SE = (U_SE[1], -U_SE[0])     # СВ (внутренняя) / ЮЗ (внешняя)
def arm(u, s, off=0.0, n=None):
    return (u[0] * s + n[0] * off, u[1] * s + n[1] * off) if n else (u[0] * s, u[1] * s)
tract = []
for s in np.arange(215, 14, -6):
    w = 1.2 * math.sin(s / 23.0)
    tract.append((U_NE[0] * s + NL_NE[0] * w, U_NE[1] * s + NL_NE[1] * w))
p0, p2 = arm(U_NE, 14), arm(U_SE, 14); p1 = (-3.0, 0.0)
for t in np.linspace(0, 1, 9):
    tract.append(((1 - t) ** 2 * p0[0] + 2 * t * (1 - t) * p1[0] + t * t * p2[0],
                  (1 - t) ** 2 * p0[1] + 2 * t * (1 - t) * p1[1] + t * t * p2[1]))
for s in np.arange(20, 216, 6):
    w = 1.2 * math.sin(s / 19.0 + 1)
    tract.append((U_SE[0] * s + NL_SE[0] * w, U_SE[1] * s + NL_SE[1] * w))
TRACT_W = 7.0
tract_g = LineString(tract).buffer(TRACT_W / 2)
turn = abs(((B_NE + 180) - B_SE + 180) % 360 - 180)   # курс 221,2° → 142,4°

plaza = blob(-8, -1, 17, 13, j=0.08, ang=-8)
back_street = [(-17, -5), (-30, -8.5), (-43, -11.5), (-56, -14.5)]
back_g = LineString(back_street).buffer(2.4)

# ---------------- разборочный двор (№4), колея к Лому ----------------
YARD = rect(-90, -20, 52, 72, 6)
YARD_W_GATE = (-126.0, -25.0)
YARD_E_GATE = (-55.5, -14.6)
kol = [YARD_W_GATE, (-140, -28.5), (-155, -31.5), (-170, -35.5), (-186, -39.0), (-212, -45.0)]
kol_g = LineString(kol).buffer(2.0)
# возовая дорожка от южных ворот двора к горнам и ямам
cart = [(-92, -46), (-90, -56), (-96, -70), (-108, -84), (-116, -96)]

# ---------------- здания и участки ----------------
roofs = []          # всё, что крыша (жёсткое)
houses = []; plots = []; beds = []; sheds = []
def add_roof(kind, poly, ang, extra=None):
    d = dict(kind=kind, poly=ring(poly), ang=round(ang, 1)); d.update(extra or {}); roofs.append(d); return d

occupied = [tract_g.buffer(1.5), plaza.buffer(1), back_g.buffer(1), YARD.buffer(3)]
def free(g, tol=0.5):
    u = unary_union(occupied)
    return g.intersection(u).area <= tol

def road_house(u, n, s, side_off=12.5, depth=24.0, width=19.0, shallow=False):
    ang = math.degrees(math.atan2(u[1], u[0]))
    cx, cy = arm(u, s, side_off, n)
    hl = rnd.uniform(11.5, 13.5); hw = rnd.uniform(7.6, 8.8)
    h = rect(cx, cy, hw, hl, ang)
    d0 = side_off - hw / 2 - 1.0; d1 = side_off + depth
    pc = arm(u, s, (d0 + d1) / 2, n)
    plot = rect(pc[0], pc[1], d1 - d0, width, ang)
    if not free(plot, 6):
        print("  пропущен двор", round(s, 1), [round(v, 1) for v in (cx, cy)]); return None
    occupied.append(plot)
    houses.append(add_roof("house", h, ang))
    plots.append(dict(poly=ring(plot), ang=round(ang, 1)))
    # сарай в глубине
    sc = arm(u, s + rnd.uniform(-4, 4), side_off + depth * 0.62, n)
    sh = rect(sc[0], sc[1], rnd.uniform(4.0, 5.0), rnd.uniform(5.5, 7.0), ang)
    sheds.append(add_roof("shed", sh, ang))
    # гряды огорода
    if not shallow:
        for k in (-1, 1):
            if rnd.random() < 0.85:
                bc = arm(u, s + k * 4.4, side_off + depth * 0.86, n)
                bed = rect(bc[0], bc[1], 5.6, 4.4, ang)
                if bed.intersects(sh.buffer(0.6)): continue
                beds.append(dict(poly=ring(bed), ang=round(ang + 90, 1)))
    return h

# Плечо к «Сухому Якорю»: внешняя (СЗ) и внутренняя (ЮВ) стороны
for s in (64, 86, 108, 130):
    road_house(U_NE, NL_NE, s + rnd.uniform(-2, 2))
for s in (32, 54, 76, 98, 120):
    road_house(U_NE, NR_NE, s + rnd.uniform(-2, 2), depth=22)
# Плечо к Полуденке: внутренняя (СВ) и внешняя (ЮЗ)
for s in (34, 56, 78, 100, 122):
    road_house(U_SE, NL_SE, s + rnd.uniform(-2, 2), depth=22)
for s in (30, 52, 74, 96, 118, 140):
    road_house(U_SE, NR_SE, s + rnd.uniform(-2, 2))
# задняя улица к разборочному двору: южная сторона
bs_u = (math.cos(math.radians(-166.5)), math.sin(math.radians(-166.5)))
bs_n = (-bs_u[1], bs_u[0])            # к югу от улицы (улица идёт на запад)
for s0, base in ((14, (-17, -5)), (31, (-17, -5))):
    cx, cy = base[0] + bs_u[0] * s0, base[1] + bs_u[1] * s0
    ang = -166.5
    h = rect(cx + bs_n[0] * 9.5, cy + bs_n[1] * 9.5, 7.0, 10.0, ang)
    plot = rect(cx + bs_n[0] * 16, cy + bs_n[1] * 16, 22, 15.5, ang)
    if not free(plot, 6): continue
    occupied.append(plot); houses.append(add_roof("house", h, ang)); plots.append(dict(poly=ring(plot), ang=ang))
    sc = (cx + bs_n[0] * 22, cy + bs_n[1] * 22)
    sheds.append(add_roof("shed", rect(sc[0], sc[1], 4.2, 6.0, ang), ang))
    bc = (cx + bs_u[0] * 4.5 + bs_n[0] * 22.5, cy + bs_u[1] * 4.5 + bs_n[1] * 22.5)
    beds.append(dict(poly=ring(rect(bc[0], bc[1], 4.6, 3.4, ang)), ang=ang + 90))

# общий огород в клине между плечами (гряды рядами)
for i in range(3):
    for j in range(2):
        cx, cy = 36 + i * 7.2, 2 - j * 6.4
        bed = rect(cx, cy, 5.2, 6.2, 90)
        if free(bed, 0.5):
            beds.append(dict(poly=ring(bed), ang=90.0)); occupied.append(bed.buffer(0.6))
# особые здания
ang_ne = math.degrees(math.atan2(U_NE[1], U_NE[0]))
c = arm(U_NE, 39, 14.5, NL_NE)
inn = rect(c[0], c[1], 10.5, 17.0, ang_ne); inn_d = add_roof("inn", inn, ang_ne)
c2 = arm(U_NE, 39, 26, NL_NE)
stable = rect(c2[0], c2[1], 5.5, 13.0, ang_ne); add_roof("stable", stable, ang_ne)
inn_yard = rect(*arm(U_NE, 39, 20.5, NL_NE), 21, 21, ang_ne)
occupied += [inn_yard]
c = arm(U_NE, 15, 13.0, NL_NE)
wh = rect(c[0], c[1], 9.0, 13.5, ang_ne); wh_d = add_roof("warehouse", wh, ang_ne)
occupied.append(wh.buffer(2))
weigh = rect(-29, 5.5, 8.5, 12.0, -8); weigh_d = add_roof("weigh", weigh, -8)
scale_pad = rect(-20.5, 1.0, 4.4, 4.4, -8)          # весовая площадка у дверей
artel_yard = rect(-50, 14, 17, 24, -10)
artel = rect(-47, 17, 8.0, 12.0, -10); artel_d = add_roof("artel", artel, -10)
chest = rect(-60.5, 9.5, 4.0, 5.2, -10); chest_d = add_roof("chest", chest, -10)
occupied += [weigh.buffer(2), artel_yard]
# горны (№5)
forges = []
for (fx, fy, a) in ((-83, -64, 4), (-64, -70, -6)):
    f = rect(fx, fy, 8.0, 11.5, a); forges.append(add_roof("forge", f, a, dict(chimney=[round(fx + 3.2 * math.cos(math.radians(a)), 1), round(fy + 3.2 * math.sin(math.radians(a)), 1)])))
forge_yard = blob(-73, -66, 21, 11, j=0.1, ang=-4)
# навес на дворе разборки
yshed = rect(-66, -31, 7.0, 16.0, 6); add_roof("yard_shed", yshed, 6)
# скотные дворы (№16) и сараи для тягла
cattle = []
for (cx, cy, a) in ((66, 4, 0), (66, -17, 0)):
    yard_c = rect(cx, cy, 16, 22, a)
    barn = rect(cx + 6.5, cy, 13.0, 6.0, a + 90)
    cattle.append(dict(poly=ring(yard_c), barn=add_roof("barn", barn, a + 90)["poly"],
                       hay=[round(cx - 5, 1), round(cy + 3.5, 1)]))
pen = blob(118, 12, 17, 12, n=14, j=0.06, ang=10)
# кладбище (№19), без часовни
cem = rect(-78, 92, 26, 38, 4)
graves = []
for i in range(5):
    for j in range(7):
        if rnd.random() < 0.8:
            gx, gy = -94 + j * 5.2 + rnd.uniform(-0.6, 0.6), 101.5 - i * 4.6 + rnd.uniform(-0.5, 0.5)
            graves.append([round(gx, 1), round(gy, 1)])

# ---------------- пруд, ямы, отвалы, остовы ----------------
pond = blob(-34, -72, 13, 7.5, n=16, j=0.1, ang=15)
coal = []
for (cx, cy, r) in ((-118, -88, 5.4), (-103, -100, 5.0), (-131, -104, 5.6), (-114, -117, 5.0)):
    coal.append(dict(c=[cx, cy], r=r, burning=rnd.random() < 0.6))
woodpile = [ring(rect(-97, -82, 3.0, 9.0, 30)), ring(rect(-93, -87, 3.0, 8.0, 30))]
slag = []
for (cx, cy, rx, ry, a) in ((-62, -102, 10, 6.5, 20), (-45, -112, 8, 5.5, -10), (-78, -118, 9, 5.5, 5), (-58, -124, 6, 4, 30)):
    slag.append(ring(blob(cx, cy, rx, ry, n=13, j=0.22, ang=a)))
weeds = [ring(blob(-26, -106, 18, 11, n=16, j=0.25, ang=-15)), ring(blob(-150, 52, 14, 9, n=14, j=0.25, ang=20)),
         ring(blob(30, -128, 16, 8, n=14, j=0.25)), ring(blob(-6, 112, 15, 8, n=14, j=0.25, ang=8))]
# лежачий остов (№7): морской корпус с килем, шпангоутами и обшивкой
HULL_C, HULL_A, HULL_L, HULL_B = (-150.0, -50.0), -12.0, 34.0, 10.5
def hull_outline(cx, cy, L, B, a, n=20):
    pts = []
    for i in range(n + 1):
        t = -1 + 2 * i / n
        half = B / 2 * (1 - t ** 2) ** 0.55 if t > 0 else B / 2 * (1 - (abs(t) ** 3.2)) ** 0.5
        pts.append((t * L / 2, half))
    pts += [(x, -y) for x, y in reversed(pts)]
    g = Polygon(pts); g = affinity.rotate(g, a, origin=(0, 0)); return fix(affinity.translate(g, cx, cy))
hull_g = hull_outline(*HULL_C, HULL_L, HULL_B, HULL_A)
ribs = []
for t in np.linspace(-0.78, 0.82, 12):
    ca, sa = math.cos(math.radians(HULL_A)), math.sin(math.radians(HULL_A))
    x0 = HULL_C[0] + t * HULL_L / 2 * ca; y0 = HULL_C[1] + t * HULL_L / 2 * sa
    hb = HULL_B / 2 * (1 - abs(t) ** 2.2) ** 0.5 * 0.92
    ribs.append(C([(x0 + sa * hb, y0 - ca * hb), (x0 - sa * hb, y0 + ca * hb)]))
keel = C([(HULL_C[0] - HULL_L / 2 * 0.96 * math.cos(math.radians(HULL_A)), HULL_C[1] - HULL_L / 2 * 0.96 * math.sin(math.radians(HULL_A))),
          (HULL_C[0] + HULL_L / 2 * 0.96 * math.cos(math.radians(HULL_A)), HULL_C[1] + HULL_L / 2 * 0.96 * math.sin(math.radians(HULL_A)))])
# нетронутые секции (№21): обрезки бортов с шпангоутами
sections = []
for (cx, cy, L, B, a) in ((-117, -36, 13, 6, 18), (-165, -76, 16, 7, -30), (-146, -86, 12, 6, 60)):
    g = hull_outline(cx, cy, L, B, a, n=12)
    g = g.intersection(affinity.rotate(box(cx - L / 2, cy - B, cx + L * 0.2, cy + B), a, origin=(cx, cy)))
    sr = []
    for t in np.linspace(-0.85, 0.1, 5):
        ca, sa = math.cos(math.radians(a)), math.sin(math.radians(a))
        x0, y0 = cx + t * L / 2 * ca, cy + t * L / 2 * sa; hb = B / 2 * 0.85 * (1 - abs(t) ** 2) ** 0.5
        sr.append(C([(x0 + sa * hb, y0 - ca * hb), (x0 - sa * hb, y0 + ca * hb)]))
    sections.append(dict(poly=ring(g), ribs=sr))
# штабеля (№8): железо, медь, цепи, доски, якоря
stacks = []
for (cx, cy, w, l, a, kind) in ((-72, -44 + 4, 5, 13, 6, "iron"), (-80, -8, 5, 12, 6, "iron"), (-96, -2, 4.5, 10, 6, "plank"),
                                (-62, -14, 4.5, 9, 96, "copper"), (-109, -12, 4, 8, 96, "chain"), (-100, -40, 5, 11, 6, "plank"),
                                (-84, -40, 4.5, 9, 6, "copper")):
    stacks.append(dict(poly=ring(rect(cx, cy, w, l, a)), kind=kind, ang=a))
anchors = [dict(c=[-58, -2], a=20), dict(c=[-121, -6], a=-35)]
# козлы и катки (№9): А-образные стойки над секцией на катках
gantry = dict(legs=[[-99, -28], [-99, -14]], beam=C([(-99, -30.5), (-99, -11.5)]), span=7.0)
rollers = [C([(-108 + k * 3.4, -26.5), (-108 + k * 3.4, -15.5)]) for k in range(6)]
gantry_sec = ring(hull_outline(-99, -21, 15, 6.5, 2, n=12).intersection(box(-108, -30, -92.5, -12)))
# ряд ветоши, канатов и парусины (№13): вдоль северного края двора
rags = []
for k in range(7):
    x = -121 + k * 4.6; y = 1.5 + 4.6 * math.tan(math.radians(6)) * k * 0 + (k * 0.48)
    rags.append(dict(c=[round(x, 1), round(y - 1.0, 1)], kind=["coil", "canvas", "coil", "rag", "canvas", "coil", "rag"][k]))
rag_line = C([(-124, 3.2), (-90, 6.8)])

# колодцы (№14 у площади, прочие значком)
wells = [dict(c=[-11, -17], r=1.6), dict(c=[44, 32], r=1.4), dict(c=[30, -64], r=1.4), dict(c=[-100, -56], r=1.4)]

roof_tmp = unary_union([fix(Polygon(r_["poly"])) for r_ in roofs])
for w in wells:
    x0, y0 = w["c"]; best = None
    for r in np.arange(0, 14, 0.8):
        for a in range(0, 360, 20):
            x, y = x0 + r * math.cos(math.radians(a)), y0 + r * math.sin(math.radians(a))
            p = Point(x, y)
            if p.distance(roof_tmp) > 3.0 and p.distance(tract_g) > 1.5 and p.distance(back_g) > 1.0:
                best = (round(x, 1), round(y, 1)); break
        if best: break
    w["c"] = list(best)

# ---------------- околица (№20) с воротами ----------------
core = unary_union([fix(Polygon(p["poly"])) for p in plots] + [plaza, inn_yard, wh, weigh, artel_yard] +
                   [fix(Polygon(c_["poly"])) for c_ in cattle])
env = core.buffer(19, join_style=1).buffer(-13, join_style=1)
env = max(polys(env), key=lambda q: q.area).simplify(0.6)
env_line = LineString(list(env.exterior.coords))
gates = []
for name, lg in (("ne", LineString(tract[:30])), ("se", LineString(tract[-30:])), ("back", LineString(back_street + [YARD_E_GATE]))):
    x = env_line.intersection(lg)
    if x.is_empty: continue
    pt = x if x.geom_type == "Point" else list(x.geoms)[0]
    d = env_line.project(pt)
    gates.append(dict(name=name, c=[round(pt.x, 1), round(pt.y, 1)], d=round(d, 1)))
GATE_GAP = 4.8
fence_parts = []
L_env = env_line.length
cuts = sorted(g["d"] for g in gates)
segs = []
start = 0.0
for d in cuts:
    segs.append((start, d - GATE_GAP)); start = d + GATE_GAP
segs.append((start, L_env))
from shapely.ops import substring
for a, b in segs:
    if b - a > 1: fence_parts.append(C(list(substring(env_line, a, b).coords)))
# склейка первого и последнего (кольцо)
if len(fence_parts) > 1 and cuts and cuts[0] - GATE_GAP > 0:
    fence_parts[0] = fence_parts[-1] + fence_parts[0]; fence_parts.pop()
yard_fence = ring(YARD)

# ---------------- деревья, кусты, тропы, стадо ----------------
tree_groups = []
def grove(cx, cy, rx, ry, n, rmin=2.6, rmax=4.6):
    out = []
    for _ in range(n * 6):
        if len(out) >= n: break
        x = cx + rnd.gauss(0, rx / 2); y = cy + rnd.gauss(0, ry / 2)
        r = rnd.uniform(rmin, rmax)
        p = Point(x, y).buffer(r)
        if p.intersects(unary_union(occupied + [tract_g, kol_g, YARD.buffer(4), env.buffer(2), cem.buffer(3), pond.buffer(3)])): continue
        if any(math.hypot(x - q[0], y - q[1]) < (r + q[2]) * 0.72 for q in out): continue
        out.append((round(x, 1), round(y, 1), round(r, 1)))
    return out
for (cx, cy, rx, ry, n) in ((-172, 104, 46, 46, 34), (-120, 128, 40, 18, 14), (-30, 136, 40, 12, 10), (148, 118, 22, 30, 8),
                            (140, -102, 34, 44, 18), (-186, -118, 26, 34, 10), (-60, 60, 18, 12, 5), (110, 60, 14, 12, 5),
                            (-178, 18, 18, 22, 7), (6, -128, 14, 10, 4), (100, -40, 14, 14, 4)):
    tree_groups.append(grove(cx, cy, rx, ry, n))
bushes = []
clus = [(rnd.uniform(XM0 + 8, XM1 - 8), rnd.uniform(YM0 + 8, YM1 - 8)) for _ in range(26)]
for _ in range(600):
    cx_, cy_ = rnd.choice(clus)
    x = cx_ + rnd.gauss(0, 5); y = cy_ + rnd.gauss(0, 4)
    if not (XM0 + 2 < x < XM1 - 2 and YM0 + 2 < y < YM1 - 2): continue
    r = rnd.uniform(1.0, 2.2)
    p = Point(x, y).buffer(r + 1.2)
    if p.intersects(unary_union(occupied + [tract_g, kol_g, YARD.buffer(3), env.buffer(1), cem.buffer(2), pond.buffer(2),
                                            forge_yard, Point(118, 12).buffer(19), hull_g.buffer(2)] +
                                [Point(*c_["c"]).buffer(c_["r"] + 3) for c_ in coal] + [fix(Polygon(s_)) for s_ in slag])): continue
    if len(bushes) and min(math.hypot(x - b[0], y - b[1]) for b in bushes) < 3.2: continue
    bushes.append((round(x, 1), round(y, 1), round(r, 1)))
    if len(bushes) > 95: break
paths = [C([(-6, 12), (-24, 40), (-50, 66), (-70, 78)]),                          # к кладбищу
         C([(48, 24), (70, 18), (92, 16), (106, 15)]),                             # к загону
         C([(-60, -78), (-48, -76), (-40, -74)]),                                 # от горнов к пруду
         C(cart)]
herd = [[round(118 + rnd.uniform(-10, 10), 1), round(12 + rnd.uniform(-6, 6), 1)] for _ in range(5)] + \
       [[round(132 + rnd.uniform(-9, 9), 1), round(36 + rnd.uniform(-8, 8), 1)] for _ in range(4)]
smoke = [f["chimney"] for f in forges] + [c_["c"] for c_ in coal if c_["burning"]]

# ---------------- номера ----------------
roof_u = unary_union([fix(Polygon(r_["poly"])) for r_ in roofs])
coal_u = unary_union([Point(*c_["c"]).buffer(c_["r"]) for c_ in coal])
well_u = unary_union([Point(*w["c"]).buffer(w["r"] + 0.6) for w in wells])
stack_u = unary_union([fix(Polygon(s_["poly"])) for s_ in stacks] + [Point(*a["c"]).buffer(2.2) for a in anchors])
sect_u = unary_union([fix(Polygon(s_["poly"])) for s_ in sections] + [fix(Polygon(gantry_sec))])
hard = unary_union([roof_u, hull_g, pond, coal_u, well_u, stack_u, sect_u])
frame_ok = box(XM0 + 30 / S + 9, YM0 + 30 / S + 9, XM1 - 30 / S - 9, YM1 - 30 / S - 9)
block = unary_union([roof_u, hull_g])
def P_(p): return fix(Polygon(p))
first_house = min(houses, key=lambda h: Point(*P_(h["poly"]).centroid.coords[0]).distance(Point(*arm(U_SE, 74, 12, NR_SE))))
garden_bed = min(beds, key=lambda b: P_(b["poly"]).centroid.distance(Point(*arm(U_NE, 86, 30, NL_NE))))
from shapely.geometry import MultiLineString
fence_all = MultiLineString([LineString(fp) for fp in fence_parts])
_q20 = nearest_points(fence_all, Point(100, -40))[0]
fence_e = fence_all
targets = {
    1: (weigh, (-22, -6)),
    2: (inn, arm(U_NE, 39, 3.5, NR_NE)),
    3: (wh, (8, 9)),
    4: (YARD.buffer(-6), (-84, -24)),
    5: (forges[0] and P_(forges[0]["poly"]), (-74, -54)),
    6: (artel_yard, (-56, 20)),
    7: (hull_g, (HULL_C[0] + 2, HULL_C[1] - 14)),
    8: (P_(stacks[0]["poly"]), (-60, -42)),
    9: (P_(gantry_sec), (-116, -24)),
    10: (Point(*coal[0]["c"]).buffer(coal[0]["r"]), (-118, -76)),
    11: (P_(slag[0]), (-62, -102)),
    12: (chest, (-66, 17)),
    13: (LineString(rag_line).buffer(2.5), (-108, 8.5)),
    14: (Point(*wells[0]["c"]).buffer(wells[0]["r"]), (-11, -29)),
    15: (P_(garden_bed["poly"]), P_(garden_bed["poly"]).centroid.coords[0]),
    16: (P_(cattle[1]["poly"]), (60, -17)),
    17: (pen, (122, 16)),
    18: (P_(first_house["poly"]), P_(first_house["poly"]).centroid.coords[0]),
    19: (cem, (-70, 88)),
    20: (fence_e.buffer(1.0), (_q20.x + 8, _q20.y - 4)),
    21: (P_(sections[1]["poly"]), (-165, -76)),
    22: (pond, (-34, -60)),
    23: (P_(weeds[0]), (-26, -106)),
}
ON_OBJECT = {4, 13, 17, 19, 23}
placed = {}
order = [7, 21, 10, 11, 23, 22, 5, 9, 8, 13, 4, 12, 6, 1, 14, 3, 2, 20, 18, 15, 16, 17, 19]
for n in order:
    tgt, seed = targets[n]
    cand = [tuple(seed)]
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
        d = tgt.distance(p)
        if n in ON_OBJECT and not tgt.contains(p): continue
        if d > R_M + 8: continue
        if d > R_M + 0.8:
            q = nearest_points(p, tgt)[1]
            seg = LineString([(x + (q.x - x) * R_M / d, y + (q.y - y) * R_M / d), (q.x, q.y)])
            if seg.length > 1 and seg.intersects(block.difference(tgt.buffer(0.8))): continue
        best = (round(x, 1), round(y, 1)); break
    if best is None:
        raise SystemExit(f"нет места для №{n}")
    placed[n] = best

NAMES = {1: "Весовая «Ржавый пуд»", 2: "Постоялый двор «Килевая койка»", 3: "Приёмный склад под печатью",
         4: "Разборочный двор", 5: "Горны и кузня", 6: "Артельный двор", 7: "Лежачий остов",
         8: "Сортовые кучи и штабеля", 9: "Подъёмные козлы и катки", 10: "Угольные ямы и дровяник",
         11: "Шлаковые отвалы", 12: "Ларь находок", 13: "Ряд ветоши, канатов и парусины", 14: "Колодцы",
         15: "Огороды", 16: "Скотные дворы", 17: "Малый загон", 18: "Жилые дворы", 19: "Кладбище",
         20: "Околица с воротами", 21: "Нетронутые остовы", 22: "Пруд-отстойник", 23: "Бурьян и пустырь"}
places = []
for n in range(1, 24):
    tgt = targets[n][0]; p = Point(*placed[n]); d = tgt.distance(p); anchor = None
    if d > R_M + 0.8:
        q = nearest_points(p, tgt)[1]; anchor = [round(q.x, 2), round(q.y, 2)]
    places.append(dict(n=n, name=NAMES[n], group="places" if n <= 7 else "traces",
                       markers=[[float(placed[n][0]), float(placed[n][1])]], anchor=anchor, leader_m=round(max(0, d - R_M), 1)))

def tract_at_y(y, arm_u):
    s = abs(y / arm_u[1]); return [round(arm_u[0] * s, 1), round(y, 1)]
kol_ls = LineString(kol)
def kol_at_x(x):
    g = kol_ls.intersection(LineString([(x, YM0), (x, YM1)])); return [round(g.x, 1), round(g.y, 1)]
arrows = [
    dict(name="sukhoy", text="к «Сухому Якорю»\n~21,3 км", bearing_deg=41.2, ang_math=90 - 41.2,
         at=tract_at_y(YM1 - 9.5, U_NE), label_at=[56, YM1 - 14],
         note="«Сухой Якорь»: азимут 41,2°, 21,26 км по layout, по тракту"),
    dict(name="polud", text="к Полуденке\n~32,8 км", bearing_deg=142.4, ang_math=90 - 142.4,
         at=tract_at_y(YM0 + 18, U_SE), label_at=[132, YM0 + 34],
         note="Полуденка: азимут 142,4°, 32,80 км по layout, по тракту"),
    dict(name="lom", text="к Лому Эскадры ~43 км\nколея, не тракт", bearing_deg=256.6, ang_math=90 - 256.6,
         at=kol_at_x(XM0 + 18), label_at=[-160, -12],
         note="Лом Эскадры: азимут 256,6°, 43,17 км по layout; дороги схемы нет, местная колея возов"),
]

data = dict(
    meta=dict(id="yakornaya-pad", title="Якорная Падь",
              subtitle="деревня-артель разборщиков на изломе Берегового тракта\nчерновик кампании «Пыль под Хребтом», не канон",
              extent=[XM0, XM1, YM0, YM1], seed=SEED, version="v1", scale_note="метры, север вверх",
              origin="local (0,0) — вершина излома тракта в деревне; layout yakornaya (88, 232) не сдвигался",
              tract_turn_deg=round(turn, 1), households=len(houses),
              window_m=f"{XM1 - XM0:.0f} × {YM1 - YM0:.1f} м"),
    color="#5a4632",
    tract=dict(pts=C(tract), w=TRACT_W), plaza=ring(plaza), back_street=dict(pts=C(back_street + [YARD_E_GATE]), w=4.6),
    kolea=dict(pts=C(kol), w=3.6), paths=paths,
    yard=dict(poly=ring(YARD), fence=yard_fence, gates=[list(YARD_W_GATE), list(YARD_E_GATE), [-92.0, -46.5]]),
    roofs=roofs, plots=plots, beds=beds, inn_yard=ring(inn_yard), artel_yard=ring(artel_yard), scale_pad=ring(scale_pad),
    forge_yard=ring(forge_yard), cattle=cattle, pen=ring(pen), herd=herd, cemetery=dict(poly=ring(cem), graves=graves),
    pond=ring(pond), coal=coal, woodpile=woodpile, slag=slag, weeds=weeds,
    hull=dict(poly=ring(hull_g), ribs=ribs, keel=keel), sections=sections, stacks=stacks, anchors=anchors,
    gantry=gantry, rollers=rollers, gantry_sec=gantry_sec, rags=rags, rag_line=rag_line, wells=wells,
    okolina=dict(parts=fence_parts, gates=gates), trees=tree_groups, bushes=bushes, smoke=smoke,
    places=places, arrows=arrows,
)
OUT.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"wrote {OUT}  window {XM1-XM0:.0f}×{YM1-YM0:.1f} м  S={S:.3f} px/м  R_M={R_M:.1f} MIN_D={MIN_D:.1f}  дворов {len(houses)}  поворот {turn:.1f}°")
for p in places:
    print(f"  {p['n']:2d} {p['name']:34s} {p['markers'][0]}  выноска {p['leader_m']} м")
