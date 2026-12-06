#!/usr/bin/env python3
"""Генератор карты Мыса Огней (черновик кампании «Пыль под Хребтом», не канон).
Метры: x — восток, y — север; (0; 0) — условная точка листа, вершина излома тракта в V. Север вверху.
Выход: map-system/cities/mys-ogney-city.json. layout.json не меняет.
Направления сверены с layout (только чтение, 06.12.2026): mys (90; 123) → Мёртвая Нить (130; 140): 43,46 км, азимут 67,0°;
mys → Солёный Ряд (138; 94): 56,08 км, азимут 121,1°; поворот тракта у мыса ~126°; урез ~4,9 км ЗЮЗ.
Храм hram_ognei (100; 130) — 12,21 км на СВ, маркер области: на листе храм стоит на пригорке у мыса (решение 2).
"""
import json, math, random
from pathlib import Path
import numpy as np
from shapely.geometry import Polygon, Point, LineString, box, MultiLineString
from shapely.ops import unary_union, nearest_points
from shapely import affinity

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "map-system" / "cities" / "mys-ogney-city.json"
SEED = 17
rnd = random.Random(SEED)
XM0, XM1 = -226.0, 108.0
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
def smooth(pts, n=6):
    arr = np.asarray(pts, float); out = []
    for i in range(len(arr) - 1):
        p0 = arr[max(i - 1, 0)]; p1 = arr[i]; p2 = arr[i + 1]; p3 = arr[min(i + 2, len(arr) - 1)]
        for t in np.linspace(0, 1, n, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    out.append(arr[-1]); return [tuple(p) for p in out]

# ---------------- берег и мыс ----------------
coast_key = [(-118, 175), (-112, 140), (-106, 112), (-100, 86), (-97, 64), (-101, 48),
             (-122, 42), (-142, 37), (-162, 31), (-181, 24), (-196, 14), (-205, 0), (-204, -14),
             (-196, -27), (-181, -36), (-163, -43), (-145, -50), (-128, -57), (-114, -64),
             (-108, -80), (-110, -104), (-116, -130), (-121, -175)]
coast = smooth(coast_key, 5)
cj = []
for i, (x, y) in enumerate(coast):
    j = 1.4 * math.sin(i * 1.7) + rnd.uniform(-0.9, 0.9)
    cj.append((x + j, y + 0.6 * math.cos(i * 2.3)))
coast = cj
sea = fix(Polygon(coast + [(-260, -175), (-260, 175)]))
land = box(XM0 - 5, YM0 - 5, XM1 + 5, YM1 + 5).difference(sea)
coast_line = LineString(coast)
# камни в прибое и каменная гряда у северного берега мыса
rocks = []
for _ in range(700):
    if len(rocks) >= 120: break
    d = coast_line.interpolate(rnd.uniform(0, coast_line.length))
    off = rnd.uniform(1.0, 11.0) if rnd.random() < 0.85 else rnd.uniform(11, 24)
    a = rnd.uniform(0, 2 * math.pi)
    x, y = d.x + off * math.cos(a), d.y + off * math.sin(a)
    if not sea.contains(Point(x, y)): continue
    r = rnd.uniform(0.7, 2.4) * (1.3 if off < 4 else 1.0)
    if any(math.hypot(x - q[0], y - q[1]) < r + q[2] for q in rocks): continue
    rocks.append((round(x, 1), round(y, 1), round(r, 1)))
reef = [ring(blob(-150, 43.5, 13, 4.5, n=12, j=0.3, ang=-12)), ring(blob(-212, -6, 5, 9, n=10, j=0.3, ang=0)),
        ring(blob(-170, -50, 9, 3.6, n=10, j=0.3, ang=15))]
reef_u = unary_union([fix(Polygon(r)) for r in reef]).intersection(sea)
reef = [ring(q) for q in polys(reef_u) if q.area > 4]

# пригорок храма (горизонтали)
KN = (-136.0, -4.0)
knoll = [ring(blob(KN[0], KN[1], rx, ry, n=40, j=0.03, ang=-8).intersection(land).simplify(0.2)) for rx, ry in ((44, 30), (32, 22), (21, 14))]

# ---------------- тракт: одна сплошная дорога с изломом ~126° у мыса ----------------
B_N, B_S = 67.0, 121.1
U_N = (math.sin(math.radians(B_N)), math.cos(math.radians(B_N)))
U_S = (math.sin(math.radians(B_S)), math.cos(math.radians(B_S)))
NL_N = (-U_N[1], U_N[0]); NR_N = (U_N[1], -U_N[0])     # С (внешняя) / Ю (внутренняя)
NL_S = (-U_S[1], U_S[0]); NR_S = (U_S[1], -U_S[0])     # СВ (внутренняя) / ЮЗ (внешняя)
V = (-62.0, 0.0)
def arm(u, s, off=0.0, n=None):
    return (V[0] + u[0] * s + (n[0] * off if n else 0), V[1] + u[1] * s + (n[1] * off if n else 0))
tract = []
for s in np.arange(300, 22, -6):
    w = 1.0 * math.sin(s / 21.0)
    tract.append((V[0] + U_N[0] * s + NL_N[0] * w, V[1] + U_N[1] * s + NL_N[1] * w))
p0, p2 = arm(U_N, 22), arm(U_S, 22); p1 = (V[0] - 2.0, V[1])
for t in np.linspace(0, 1, 15)[1:-1]:
    tract.append(((1 - t) ** 2 * p0[0] + 2 * t * (1 - t) * p1[0] + t * t * p2[0],
                  (1 - t) ** 2 * p0[1] + 2 * t * (1 - t) * p1[1] + t * t * p2[1]))
for s in np.arange(22, 330, 6):
    w = 1.0 * math.sin(s / 17.0 + 1)
    tract.append((V[0] + U_S[0] * s + NL_S[0] * w, V[1] + U_S[1] * s + NL_S[1] * w))
TRACT_W = 7.0
tract_g = LineString(tract).buffer(TRACT_W / 2)
turn = abs(((B_N + 180) - B_S + 180) % 360 - 180)
# улица к храму от излома
lane = smooth([(V[0] + 4, V[1] - 0.3), (-72, -1.0), (-86, -2.2), (-100, -3.0), (-113.5, -3.0)], 6)
LANE_W = 4.2
lane_g = LineString(lane).buffer(LANE_W / 2)
roads_u = unary_union([tract_g, lane_g])

# ---------------- храм на пригорке (№1): зал, пристройка смотрителя сбоку, ограда, цистерна ----------------
roofs = []
def add_roof(kind, poly, ang, extra=None):
    d = dict(kind=kind, poly=ring(poly), ang=round(ang, 1)); d.update(extra or {}); roofs.append(d); return d
HALL_C, HALL_A = (-136.0, -2.0), 0.0
hall = rect(HALL_C[0], HALL_C[1], 12.0, 22.0, HALL_A)
annex = rect(HALL_C[0] + 1.0, HALL_C[1] - 6.0 - 3.6, 7.2, 10.0, HALL_A)      # пристройка сбоку (смотритель жаровен)
porch = rect(HALL_C[0] + 11.0 + 2.0, HALL_C[1], 6.0, 4.0, 0)                 # крыльцо со ступенями (не крыша)
add_roof("temple", hall, HALL_A)
add_roof("temple_annex", annex, HALL_A)
precinct = rect(-136.0, -3.0, 34.0, 44.0, 0)
precinct_gate = (-114.0, -3.0)
cistern = rect(-150.5, 8.5, 5.0, 5.0, 0)
offerings = []
for k in range(14):
    x = -119.5 + rnd.uniform(-2.5, 3.5); y = -3.0 + rnd.uniform(-6.5, 6.5)
    if Point(x, y).distance(fix(porch)) < 0.8 or Point(x, y).distance(hall) < 1.0: continue
    offerings.append(dict(c=[round(x, 1), round(y, 1)], kind=rnd.choice(["bowl", "rag", "lamp", "bowl"])))

# ---------------- жаровни на оконечности (№3), зола (№6), дровяник и смола (№8) ----------------
braziers = [dict(c=[-194.0, 2.5], r=2.9), dict(c=[-196.5, -10.0], r=2.9), dict(c=[-188.0, -19.5], r=2.9)]
ash = [ring(blob(b["c"][0] + rnd.uniform(-0.6, 0.6), b["c"][1] + rnd.uniform(-0.6, 0.6), 7.2, 6.0, n=14, j=0.22).intersection(land.buffer(-0.6)))
       for b in braziers]
pads = [ring(Point(*b["c"]).buffer(b["r"] + 1.9, 8)) for b in braziers]
wood = [ring(rect(-172.0, 11.0, 2.8, 8.5, 12)), ring(rect(-168.5, 13.5, 2.6, 7.0, 12))]
tar = [[-164.5, 9.0], [-163.0, 6.6], [-166.2, 6.8], [-161.2, 8.7]]
brazier_path = smooth([(-158, -3), (-170, -4), (-182, -6), (-192, -8)], 6)
cape_path = smooth([(-114, -3), (-122, -12), (-136, -24), (-150, -22), (-160, -6), (-158, -3)], 6)

# ---------------- тропа к воде по камням (№13) ----------------
trail = smooth([(-140, -25), (-146, -34), (-151, -41), (-154, -46)], 6)
step_stones = []
for t in np.linspace(0.15, 1.0, 9):
    q = LineString(trail).interpolate(t, normalized=True)
    step_stones.append([round(q.x + rnd.uniform(-0.8, 0.8), 1), round(q.y + rnd.uniform(-0.8, 0.8), 1), round(rnd.uniform(1.0, 1.6), 1)])
for k in range(4):
    step_stones.append([round(-155.5 - k * 1.5 + rnd.uniform(-0.5, 0.5), 1), round(-48.5 - k * 2.6, 1), round(rnd.uniform(1.2, 1.8), 1)])

# ---------------- постой «Долгий огонь» (№2) и жилые дворы (№10) ----------------
houses = []; plots = []; beds = []; sheds = []
occupied = [roads_u.buffer(1.5), fix(precinct).buffer(2), sea.buffer(6)]
def free(g, tol=0.3):
    return g.intersection(unary_union(occupied)).area <= tol
def clear_of_roads(g, gap=2.2):
    return unary_union([g, affinity.translate(g, 1.3, -1.3)]).distance(roads_u) >= gap

def yard(u, n, s, kind="house", side_off=13.0, depth=24.0, width=20.0, hl=None, hw=None):
    ang = math.degrees(math.atan2(u[1], u[0]))
    hl = hl or rnd.uniform(11.0, 13.0); hw = hw or rnd.uniform(7.4, 8.4)
    cx, cy = arm(u, s, side_off, n)
    h = rect(cx, cy, hw, hl, ang)
    # пристройка сбоку (по оси дороги), своя крыша
    side = 1 if rnd.random() < 0.5 else -1
    ac = (cx + u[0] * side * (hl / 2 + hw * 0.31 + 0.1), cy + u[1] * side * (hl / 2 + hw * 0.31 + 0.1))
    ann = rect(ac[0] + n[0] * 0.8, ac[1] + n[1] * 0.8, hw * 0.62, 4.8, ang + 90)
    d0 = side_off - hw / 2 - 1.2; d1 = side_off + depth
    pc = arm(u, s, (d0 + d1) / 2, n)
    plot = rect(pc[0], pc[1], d1 - d0, width, ang)
    if not (free(plot) and clear_of_roads(h) and clear_of_roads(ann)):
        print("  пропущен двор", kind, round(s, 1)); return None
    occupied.append(plot)
    houses.append(add_roof(kind, h, ang))
    add_roof("annex", ann, ang + 90)
    plots.append(dict(poly=ring(plot), ang=round(ang, 1)))
    # сарай в глубине
    sc = arm(u, s - side * 3.5, side_off + depth * 0.66, n)
    sh = rect(sc[0], sc[1], 4.2, 5.6, ang)
    if sh.distance(unary_union([fix(Polygon(r_["poly"])) for r_ in roofs])) > 1.0 and plot.buffer(-0.8).contains(sh):
        sheds.append(add_roof("shed", sh, ang))
    return h, plot

# постой — крупный сруб у излома, с конюшней сбоку и двором
inn = yard(U_N, 34, kind="inn", side_off=14.5, depth=30, width=30, hl=20.0, hw=10.5) if False else None
def inn_build():
    u, n, s = U_N, NL_N, 36
    ang = math.degrees(math.atan2(u[1], u[0]))
    c = arm(u, s, 15.0, n); hall_ = rect(c[0], c[1], 10.5, 19.0, ang)
    st = arm(u, s + 14.6, 14.0, n); stable = rect(st[0], st[1], 7.5, 9.0, ang + 90)
    yc = arm(u, s + 2, 21.0, n); iy = rect(yc[0], yc[1], 26.0, 34.0, ang)
    for nm, gg in (("hall", hall_), ("stable", stable)):
        print("  постой", nm, round(unary_union([gg, affinity.translate(gg, 1.3, -1.3)]).distance(roads_u), 2))
    assert clear_of_roads(hall_) and clear_of_roads(stable)
    add_roof("inn", hall_, ang); add_roof("stable", stable, ang + 90)
    occupied.append(iy)
    return iy, ang
inn_yard, inn_ang = inn_build()
plots.append(dict(poly=ring(inn_yard), ang=round(inn_ang, 1), kind="inn"))
# 7 жилых дворов вдоль обоих плеч тракта
for s in (74, 100):
    yard(U_N, NL_N, s + rnd.uniform(-1.5, 1.5))
for s in (82,):
    yard(U_N, NR_N, s + rnd.uniform(-1.5, 1.5), depth=20)
for s in (34, 58, 82):
    yard(U_S, NR_S, s + rnd.uniform(-1.5, 1.5))
for s in (104,):
    yard(U_S, NL_S, s + rnd.uniform(-1.5, 1.5), depth=20)
# по две малые гряды у двух дворов (огородов почти нет)
for p in plots[1:3]:
    g = fix(Polygon(p["poly"])); c = g.centroid
    a = math.radians(p["ang"]); ux, uy = math.cos(a), math.sin(a)
    for k in (-1, 1):
        bed = rect(c.x + ux * k * 3.2 - uy * 6.5, c.y + uy * k * 3.2 + ux * 6.5, 2.4, 5.0, p["ang"] + 90)
        bed = bed if g.buffer(-1).contains(bed) else None
        if bed is not None and bed.distance(unary_union([fix(Polygon(r_["poly"])) for r_ in roofs])) > 0.8:
            beds.append(dict(poly=ring(bed), ang=round(p["ang"], 1)))

# ---------------- становище паломников (№4) ----------------
camp_area = blob(-80, 30, 17, 13, n=14, j=0.15, ang=20)
tents = []
for (cx, cy, a, w, l) in ((-90.0, 36.5, 22, 5.4, 7.6), (-73.5, 39.5, 8, 5.0, 7.2),
                          (-86.5, 22.0, 28, 5.6, 8.0), (-69.5, 26.5, 16, 5.2, 7.0)):
    aw = rect(cx, cy, w, l, a)
    if clear_of_roads(aw) and not aw.intersects(sea.buffer(3)):
        tents.append(dict(poly=ring(aw), ang=round(a, 1)))
fires = [[-80.5, 31.5], [-77.0, 19.0], [-93.5, 27.5]]
tethers = [[-66, 37], [-64.5, 33.5]]
occupied.append(camp_area)

# ---------------- малое кладбище (№5), без часовни ----------------
cem = rect(-80, -44, 16, 22, -6)
graves = []
for i in range(3):
    for j in range(4):
        if rnd.random() < 0.85:
            graves.append([round(-87.5 + j * 5.0 + rnd.uniform(-0.5, 0.5), 1), round(-39.5 - i * 4.6 + rnd.uniform(-0.4, 0.4), 1)])
occupied.append(cem.buffer(2))

# ---------------- колодцы (№7) ----------------
wells = [dict(c=[-50.0, 24.0], r=1.5), dict(c=[-24.0, -27.0], r=1.4), dict(c=[30.0, 2.0], r=1.4)]
roof_tmp = unary_union([fix(Polygon(r_["poly"])) for r_ in roofs])
for w in wells:
    x0, y0 = w["c"]; best = None
    for r in np.arange(0, 16, 0.8):
        for a in range(0, 360, 20):
            x, y = x0 + r * math.cos(math.radians(a)), y0 + r * math.sin(math.radians(a))
            p = Point(x, y)
            if p.distance(roof_tmp) > 3.0 and p.distance(roads_u) > 2.0 and not sea.buffer(3).contains(p):
                best = (round(x, 1), round(y, 1)); break
        if best: break
    w["c"] = list(best)

# ---------------- колючий кустарник (№14), трава, редкие деревья, валуны ----------------
thorn = []
for (cx, cy, rx, ry, a) in ((-170, -30, 11, 6, 20), (-120, 28, 12, 6, -10), (-28, 58, 16, 9, 30), (60, -70, 18, 10, -20),
                            (-150, 18, 9, 5, 10), (95, 90, 16, 9, 0), (-95, -78, 10, 6, 0), (20, -120, 14, 8, 15),
                            (70, 8, 16, 10, -18), (78, -78, 15, 9, 12), (62, 108, 14, 8, 8)):
    g = blob(cx, cy, rx, ry, n=14, j=0.3, ang=a).intersection(land.buffer(-3)).difference(roads_u.buffer(2))
    if not g.is_empty and g.area > 20:
        thorn.append(ring(g))
thorn_u = unary_union([fix(Polygon(t)) for t in thorn])
bushes = []
for _ in range(900):
    if len(bushes) > 190: break
    t = rnd.random()
    if t < 0.86 and thorn:
        q = fix(Polygon(rnd.choice(thorn))); minx, miny, maxx, maxy = q.bounds
        x, y = rnd.uniform(minx, maxx), rnd.uniform(miny, maxy)
        if not q.contains(Point(x, y)): continue
    else:
        x, y = rnd.uniform(XM0 + 2, XM1 - 2), rnd.uniform(YM0 + 2, YM1 - 2)
    r = rnd.uniform(0.9, 1.9)
    p = Point(x, y).buffer(r + 1.0)
    if not land.buffer(-2).contains(p): continue
    if p.intersects(unary_union(occupied[:2] + [lane_g.buffer(2), fix(precinct).buffer(1), camp_area, cem.buffer(1)]
                                + [fix(Polygon(pl["poly"])) for pl in plots] + [Point(*b["c"]).buffer(8) for b in braziers])): continue
    if bushes and min(math.hypot(x - b[0], y - b[1]) for b in bushes) < 2.6: continue
    bushes.append((round(x, 1), round(y, 1), round(r, 1)))
trees = []
for (cx, cy, n) in ((120, 140, 8), (140, -40, 6), (40, 120, 5), (-10, -140, 5), (85, 40, 4)):
    for _ in range(n * 6):
        if sum(1 for t_ in trees if math.hypot(t_[0] - cx, t_[1] - cy) < 40) >= n: break
        x, y = cx + rnd.gauss(0, 14), cy + rnd.gauss(0, 11); r = rnd.uniform(2.6, 4.2)
        p = Point(x, y).buffer(r + 1)
        if not land.contains(p) or p.intersects(roads_u.buffer(3)) or p.intersects(unary_union([fix(Polygon(pl["poly"])) for pl in plots])): continue
        if any(math.hypot(x - t_[0], y - t_[1]) < (r + t_[2]) * 0.8 for t_ in trees): continue
        trees.append((round(x, 1), round(y, 1), round(r, 1)))
boulders = []
for _ in range(400):
    if len(boulders) >= 34: break
    if rnd.random() < 0.6:
        d = coast_line.interpolate(rnd.uniform(0, coast_line.length)); x, y = d.x + rnd.uniform(-14, 14), d.y + rnd.uniform(-14, 14)
    else:
        x, y = rnd.uniform(XM0, XM1), rnd.uniform(YM0, YM1)
    r = rnd.uniform(1.0, 2.6); p = Point(x, y).buffer(r + 1.5)
    if not land.buffer(-1).contains(p): continue
    if p.intersects(unary_union([roads_u.buffer(2), fix(precinct).buffer(2), camp_area, cem.buffer(2)] + [fix(Polygon(pl["poly"])) for pl in plots]
                                + [Point(*b["c"]).buffer(7) for b in braziers] + [LineString(trail).buffer(3), LineString(brazier_path).buffer(2)])): continue
    if any(math.hypot(x - b[0], y - b[1]) < r + b[2] + 2 for b in boulders): continue
    boulders.append((round(x, 1), round(y, 1), round(r, 1)))
paths = [C(smooth([(-70, 26), (-86, 14), (-100, 4), (-108, 0)], 5)),       # от становища к улице храма
         C(cape_path), C(brazier_path),
         C(smooth([(-40, -8), (-52, -26), (-66, -38), (-74, -40)], 5)),       # к кладбищу
         C(smooth([(-48, 8), (-58, 10), (-68, 20), (-76, 28)], 5))]  # с тракта у излома к становищу, западнее постоя

# ---------------- восток листа: пустошь, низины, рельеф, следы, межа (без новых номеров) ----------------
plot_gs = [fix(Polygon(pl["poly"])) for pl in plots]
plot_block = unary_union(plot_gs) if plot_gs else Polygon()
avoid = unary_union([roads_u.buffer(3), plot_block.buffer(2), camp_area.buffer(2), cem.buffer(2),
                     fix(precinct).buffer(2), sea.buffer(2)] + [Point(*w["c"]).buffer(4) for w in wells])
hollows, rises = [], []
for (cx, cy, rx, ry, a, kind) in (
        (68, 6, 24, 15, -18, "hollow"), (76, -76, 20, 13, 14, "hollow"), (58, 108, 18, 12, 10, "hollow"),
        (88, -28, 16, 11, -8, "rise"), (48, 78, 15, 10, 22, "rise")):
    g = blob(cx, cy, rx, ry, n=22, j=0.08, ang=a).intersection(land.buffer(-2)).difference(avoid)
    if g.is_empty or (g.area if g.geom_type == "Polygon" else sum(q.area for q in g.geoms if q.geom_type == "Polygon")) < 40:
        continue
    (hollows if kind == "hollow" else rises).append(ring(max(polys(g), key=lambda q: q.area)))
# каменистые пятна (валуны кучками, не горохом)
for (cx, cy, n, spread) in ((66, 4, 5, 6.5), (74, -74, 5, 6.0), (86, -30, 4, 5.5),
                            (50, 110, 4, 5.5), (92, 48, 4, 5.0), (18, -100, 3, 4.5)):
    placed_b = 0
    for _ in range(n * 10):
        if placed_b >= n: break
        x, y = cx + rnd.gauss(0, spread * 0.45), cy + rnd.gauss(0, spread * 0.35)
        r = rnd.uniform(1.3, 2.8); p = Point(x, y).buffer(r + 1.0)
        if not land.buffer(-1).contains(p) or p.intersects(avoid): continue
        if any(math.hypot(x - b[0], y - b[1]) < r + b[2] + 1.2 for b in boulders): continue
        boulders.append((round(x, 1), round(y, 1), round(r, 1))); placed_b += 1
# следы колёс в клине тракта (коридор между внутренними дворами), гаснут к излому
ruts = []
well_u_tmp = unary_union([Point(*w["c"]).buffer(3.5) for w in wells])
roof_now = unary_union([fix(Polygon(r_["poly"])) for r_ in roofs])
for cand in (
        [(98, -13), (78, -13), (58, -12), (40, -13), (24, -12), (6, -9), (-12, -4), (-30, 2)],
        [(90, -14), (70, -14), (50, -14), (30, -13), (12, -10), (-6, -5)]):
    rut_pts = smooth(cand, 5)
    rut_ls = LineString(rut_pts)
    if (rut_ls.distance(plot_block) >= 2.2 and rut_ls.distance(roads_u) >= 2.2
            and rut_ls.distance(well_u_tmp) >= 2.0):
        ruts.append(C(rut_pts)); break
# межевые камни у восточных углов крайних дворов; копна — в дворе без колодца
edge = sorted([pl for pl in plots if pl.get("kind") != "inn"],
              key=lambda pl: max(pt[0] for pt in pl["poly"]))[-2:]
boundary_stones, haystacks = [], []
for pl in edge:
    g = fix(Polygon(pl["poly"]))
    east = max(list(g.exterior.coords), key=lambda q: q[0] + 0.15 * abs(q[1]))
    c = g.centroid
    dx, dy = east[0] - c.x, east[1] - c.y
    L = math.hypot(dx, dy) or 1
    sx, sy = east[0] + dx / L * 2.4, east[1] + dy / L * 2.4
    sp = Point(sx, sy)
    if land.contains(sp) and sp.distance(roads_u) > 3 and sp.distance(roof_now) > 2:
        boundary_stones.append([round(sx, 1), round(sy, 1), 1.7, round(math.degrees(math.atan2(dy, dx)), 1)])
hay_plots = [pl for pl in plots if pl.get("kind") != "inn"]
hay_plots.sort(key=lambda pl: (
    0 if all(Point(*w["c"]).distance(fix(Polygon(pl["poly"]))) > 4 for w in wells) else 1,
    -max(pt[0] for pt in pl["poly"])))
for pl in hay_plots:
    g = fix(Polygon(pl["poly"]))
    c = g.centroid
    best = None
    minx, miny, maxx, maxy = g.bounds
    for _ in range(80):
        x, y = rnd.uniform(minx, maxx), rnd.uniform(miny, maxy)
        qq = Point(x, y)
        if (g.buffer(-2.0).contains(qq) and qq.distance(roof_now) > 2.6
                and qq.distance(roads_u) > 5
                and all(qq.distance(Point(*w["c"])) > 5 for w in wells)):
            best = qq; break
    if best is not None:
        haystacks.append([round(best.x, 1), round(best.y, 1), 2.4, round(pl["ang"], 1)])
        break

# ---------------- номера ----------------
roof_u = unary_union([fix(Polygon(r_["poly"])) for r_ in roofs])
tent_u = unary_union([fix(Polygon(t["poly"])) for t in tents]) if tents else Polygon()
braz_u = unary_union([Point(*b["c"]).buffer(b["r"] + 1.6) for b in braziers])
well_u = unary_union([Point(*w["c"]).buffer(w["r"] + 0.6) for w in wells])
cist_g = fix(cistern)
hard = unary_union([roof_u, braz_u, well_u, cist_g, sea, tent_u])
frame_ok = box(XM0 + 30 / S + 9, YM0 + 30 / S + 9, XM1 - 30 / S - 9, YM1 - 30 / S - 9)
block = roof_u
def P_(p): return fix(Polygon(p))
house_one = min([r_ for r_ in roofs if r_["kind"] == "house"], key=lambda r_: P_(r_["poly"]).centroid.distance(Point(*arm(U_S, 58, 13, NR_S))))
reef_one = max(reef, key=lambda r_: P_(r_).area)
targets = {
    1: (hall, (-136, 14)),
    2: (P_([r_ for r_ in roofs if r_["kind"] == "inn"][0]["poly"]), arm(U_N, 30, 2.0, NR_N)),
    3: (braz_u, (-186, -6)),
    4: (camp_area, (-80, 30)),
    5: (cem, (-80, -44)),
    6: (unary_union([P_(a) for a in ash]), (-184, -14)),
    7: (Point(*wells[0]["c"]).buffer(wells[0]["r"]), (wells[0]["c"][0] + 10, wells[0]["c"][1])),
    8: (unary_union([P_(w) for w in wood]), (-166, 20)),
    9: (unary_union([Point(*o["c"]).buffer(0.8) for o in offerings]), (-118, -14)),
    10: (P_(house_one["poly"]), P_(house_one["poly"]).centroid.coords[0]),
    11: (P_(reef_one), (-150, 24)),
    12: (tract_g, arm(U_N, 58)),
    13: (LineString(trail).buffer(1.5), (-140, -40)),
    14: (P_(thorn[0]), P_(thorn[0]).centroid.coords[0]),
}
ON_OBJECT = {5, 12, 14}
placed = {}
order = [3, 6, 8, 1, 9, 13, 11, 14, 4, 5, 2, 7, 10, 12]
for n in order:
    tgt, seed = targets[n]
    cand = [tuple(seed)]
    for r in np.arange(1.5, 44, 1.5):
        for a in range(0, 360, 10):
            cand.append((seed[0] + r * math.cos(math.radians(a)), seed[1] + r * math.sin(math.radians(a))))
    best = None
    for (x, y) in cand:
        p = Point(x, y)
        if not frame_ok.contains(p): continue
        disc = p.buffer(R_M)
        if disc.intersects(hard) and disc.intersection(hard).area > 0.05: continue
        if any(math.hypot(x - q[0], y - q[1]) < MIN_D for q in placed.values()): continue
        if n in ON_OBJECT and not tgt.contains(p): continue
        d = tgt.distance(p)
        if d > R_M + (14 if n == 11 else 8): continue
        if d > R_M + 0.8:
            q = nearest_points(p, tgt)[1]
            seg = LineString([(x + (q.x - x) * R_M / d, y + (q.y - y) * R_M / d), (q.x, q.y)])
            if seg.length > 1 and seg.intersects(block.difference(tgt.buffer(0.8))): continue
        best = (round(x, 1), round(y, 1)); break
    if best is None:
        raise SystemExit(f"нет места для №{n}")
    placed[n] = best

NAMES = {1: "Храм Упавших Огней", 2: "Странноприимный двор «Долгий огонь»", 3: "Жаровни на оконечности",
         4: "Становище паломников", 5: "Малое кладбище", 6: "Зола жаровен", 7: "Колодцы и цистерна",
         8: "Дровяник и запас смолы", 9: "Подношения у храма", 10: "Жилые дворы", 11: "Скалы и прибой",
         12: "Береговой тракт", 13: "Тропа к воде по камням", 14: "Колючий кустарник"}
places = []
for n in range(1, 15):
    tgt = targets[n][0]; p = Point(*placed[n]); d = tgt.distance(p); anchor = None
    if d > R_M + 0.8:
        q = nearest_points(p, tgt)[1]; anchor = [round(q.x, 2), round(q.y, 2)]
    places.append(dict(n=n, name=NAMES[n], group="places" if n <= 3 else "traces",
                       markers=[[float(placed[n][0]), float(placed[n][1])]], anchor=anchor, leader_m=round(max(0, d - R_M), 1)))

def tract_at_x(x, u):
    s = (x - V[0]) / u[0]; return [round(V[0] + u[0] * s, 1), round(V[1] + u[1] * s, 1)]
def tract_at_x(x, u):
    s = (x - V[0]) / u[0]; return [round(V[0] + u[0] * s, 1), round(V[1] + u[1] * s, 1)]
_an = tract_at_x(XM1 - 12, U_N)
_as = tract_at_x(XM1 - 12, U_S)
if _as[1] < YM0 + 14:
    _as = [round(V[0] + U_S[0] * ((YM0 + 14 - V[1]) / U_S[1]), 1), round(YM0 + 14, 1)]
arrows = [
    dict(name="nit", text="к Мёртвой Нити\n~43 км", bearing_deg=67.0, ang_math=90 - 67.0,
         at=_an, label_at=[_an[0] - 26, _an[1] - 24],
         note="Мёртвая Нить: азимут 67,0°, 43,46 км по layout, по тракту"),
    dict(name="ryad", text="к Солёному Ряду\n~56 км", bearing_deg=121.1, ang_math=90 - 121.1,
         at=_as, label_at=[_as[0] - 50, _as[1] - 4],
         note="Солёный Ряд: азимут 121,1°, 56,08 км по layout, по тракту"),
]

data = dict(
    meta=dict(id="mys-ogney", title="Мыс Огней",
              subtitle="храм Упавших Огней и постой на изломе Берегового тракта\nчерновик кампании «Пыль под Хребтом», не канон",
              extent=[XM0, XM1, YM0, YM1], seed=SEED, version="v1", scale_note="метры, север вверх",
              origin="local: вершина излома тракта в V=(-62; 0); layout mys (90, 123) и hram_ognei (100, 130) не сдвигались",
              tract_turn_deg=round(turn, 1), households=len([r_ for r_ in roofs if r_["kind"] == "house"]),
              window_m=f"{XM1 - XM0:.0f} × {YM1 - YM0:.1f} м"),
    color="#5a4632",
    sea=ring(sea.intersection(box(XM0 - 5, YM0 - 5, XM1 + 5, YM1 + 5))), coast=C(coast), rocks=rocks, reef=reef, knoll=knoll,
    tract=dict(pts=C(tract), w=TRACT_W), lane=dict(pts=C(lane), w=LANE_W), paths=paths,
    roofs=roofs, plots=plots, beds=beds, precinct=dict(poly=ring(precinct), gate=list(precinct_gate)), porch=ring(porch),
    cistern=ring(cistern), offerings=offerings, braziers=braziers, pads=pads, ash=ash, wood=wood, tar=tar,
    trail=C(trail), step_stones=step_stones, camp=dict(area=ring(camp_area), fires=fires, tethers=tethers, tents=tents),
    cemetery=dict(poly=ring(cem), graves=graves), wells=wells, thorn=thorn, bushes=bushes, trees=trees, boulders=boulders,
    hollows=hollows, rises=rises, ruts=ruts, boundary_stones=boundary_stones, haystacks=haystacks,
    places=places, arrows=arrows,
)
OUT.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"wrote {OUT}  window {XM1-XM0:.0f}×{YM1-YM0:.1f} м  S={S:.3f} px/м  R_M={R_M:.1f} MIN_D={MIN_D:.1f}  дворов {data['meta']['households']}  поворот {turn:.1f}°")
for p in places:
    print(f"  {p['n']:2d} {p['name']:38s} {p['markers'][0]}  выноска {p['leader_m']} м")
