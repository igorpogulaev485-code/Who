#!/usr/bin/env python3
"""Генератор карты постоялого двора «Сухой Якорь» (черновик кампании «Пыль под Хребтом», не канон).
Метры: x — восток, y — север; вершина излома тракта в V. Север вверху.
Выход: map-system/cities/sukhoy-yakor-city.json. layout.json не меняет.
Направления сверены с layout (только чтение, 06.12.2026): sukhoy (102; 248);
к Причалу по тракту 70,23 км, азимут плеча к безымянному сгибу (66; 261) = 289,9°;
к Якорной Пади по тракту 21,26 км, азимут 221,2°; поворот тракта у двора ~111°.
"""
import json, math, random
from pathlib import Path
import numpy as np
from shapely.geometry import Polygon, Point, LineString, box, MultiLineString
from shapely.ops import unary_union, nearest_points
from shapely import affinity

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "map-system" / "cities" / "sukhoy-yakor-city.json"
SEED = 29
rnd = random.Random(SEED)
XM0, XM1 = -110.0, 90.0
HH = (XM1 - XM0) * 1140 / 1469 / 2
YM0, YM1 = -HH, HH
S = 1469 / (XM1 - XM0)
R_M = 30 / S + 0.5
MIN_D = 66 / S

def fix(g):
    return g if g.is_valid else g.buffer(0)
def C(pts, nd=2):
    return [[round(float(x), nd), round(float(y), nd)] for x, y in pts]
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

# ---------------- тракт: излом ~111° у двора ----------------
B_PR, B_PAD = 289.855, 221.186
U_PR = (math.sin(math.radians(B_PR)), math.cos(math.radians(B_PR)))
U_PAD = (math.sin(math.radians(B_PAD)), math.cos(math.radians(B_PAD)))
V = (28.0, 0.0)
def arm(u, s, off=0.0, n=(0.0, 0.0)):
    return (V[0] + u[0] * s + n[0] * off, V[1] + u[1] * s + n[1] * off)

# внутренняя нормаль в клин (острый угол между плечами, к ЗЮЗ)
# биссектриса клина
B_BIS = (B_PR + B_PAD) / 2  # 255.52
U_B = (math.sin(math.radians(B_BIS)), math.cos(math.radians(B_BIS)))  # вглубь клина от V
# нормаль «налево», если смотреть к дороге (на V): почти север
N_L = (-U_B[1], U_B[0])  # (-cos, sin) wait: rotate U_B 90 CCW = (-U_B[1], U_B[0])
# U_B is into wedge (away from V). Facing the road is -U_B. Left of facing the road:
# rotate -U_B by 90 CCW: (-(-U_B[1]), -U_B[0]) = (U_B[1], -U_B[0])
N_FRONT_LEFT = (U_B[1], -U_B[0])

tract = []
# плечо к Причалу (на ЗСЗ), затем излом, затем плечо к Пади (на ЮЗ)
for s in np.arange(320, 16, -6):
    w = 0.8 * math.sin(s / 19.0)
    n = (-U_PR[1], U_PR[0])
    tract.append((V[0] + U_PR[0] * s + n[0] * w, V[1] + U_PR[1] * s + n[1] * w))
p0, p2 = arm(U_PR, 16), arm(U_PAD, 16)
p1 = (V[0] - U_B[0] * 1.2, V[1] - U_B[1] * 1.2)  # чуть наружу, без петли и без среза двора
for t in np.linspace(0, 1, 15)[1:-1]:
    tract.append(((1 - t) ** 2 * p0[0] + 2 * t * (1 - t) * p1[0] + t * t * p2[0],
                  (1 - t) ** 2 * p0[1] + 2 * t * (1 - t) * p1[1] + t * t * p2[1]))
for s in np.arange(16, 340, 6):
    w = 0.8 * math.sin(s / 17.0 + 1)
    n = (-U_PAD[1], U_PAD[0])
    tract.append((V[0] + U_PAD[0] * s + n[0] * w, V[1] + U_PAD[1] * s + n[1] * w))
TRACT_W = 7.0
tract_g = LineString(tract).buffer(TRACT_W / 2)
turn = abs(((B_PR + 180) - B_PAD + 180) % 360 - 180)
roads_u = tract_g
land = box(XM0 - 8, YM0 - 8, XM1 + 8, YM1 + 8)

def clear_of_roads(g, gap=2.2):
    return unary_union([g, affinity.translate(g, 1.3, -1.3)]).distance(roads_u) >= gap

# ---------------- постройки: дом, конюшня, сарай, сенник (2–3 служебных) ----------------
roofs = []
def add_roof(kind, poly, ang, extra=None):
    d = dict(kind=kind, poly=ring(poly), ang=round(ang, 1)); d.update(extra or {}); roofs.append(d); return d

# дом дальше от излома: перед фасадом клина уже достаточно ширины для прямоугольного двора
ANG_FRONT = math.degrees(math.atan2(-U_B[1], -U_B[0]))  # к дороге
ANG_LONG = ANG_FRONT + 90  # вдоль фасада = N_FRONT_LEFT
HALL_S = 62.0
HALL_C = arm(U_B, HALL_S)
hall = rect(HALL_C[0], HALL_C[1], 11.0, 22.0, ANG_LONG)
ux, uy = math.cos(math.radians(ANG_LONG)), math.sin(math.radians(ANG_LONG))
# пристройка-кухня сбоку (южный торец), чуть назад от фасада — дальше от плеча Пади
side = -1
ac = (HALL_C[0] + ux * side * (11.0 + 4.2 + 0.2) + U_B[0] * 2.2,
      HALL_C[1] + uy * side * (11.0 + 4.2 + 0.2) + U_B[1] * 2.2)
annex = rect(ac[0], ac[1], 7.0, 8.4, ANG_LONG)
assert clear_of_roads(hall, 2.5) and clear_of_roads(annex, 2.5), (
    "дом/пристройка близко к тракту: "
    f"{unary_union([annex, affinity.translate(annex,1.3,-1.3)]).distance(roads_u):.2f}")

add_roof("inn", hall, ANG_LONG)
add_roof("annex", annex, ANG_LONG)

# двор для телег — прямоугольник ПЕРЕД фасадом, не в узком острие клина
# полоса 5 м между фасадом и двором под навес; сам двор 16×20 м
YARD_E, YARD_N = 16.0, 20.0  # глубина к тракту, длина вдоль фасада
GAP_FACADE = 5.0
yard_c = (HALL_C[0] - U_B[0] * (5.5 + GAP_FACADE + YARD_E / 2),
          HALL_C[1] - U_B[1] * (5.5 + GAP_FACADE + YARD_E / 2))
cart_yard = rect(yard_c[0], yard_c[1], YARD_E, YARD_N, ANG_LONG)
assert not cart_yard.intersects(hall.buffer(1.0)), "двор на доме"
assert cart_yard.distance(roads_u) >= 2.5, f"двор близко к тракту {cart_yard.distance(roads_u):.2f}"
print("  двор area", round(cart_yard.area, 1),
      "зазор до тракта", round(cart_yard.distance(roads_u), 2),
      "до дома", round(cart_yard.distance(hall), 2))

# ворота — середина восточной (к излому) стороны
gate = (yard_c[0] - U_B[0] * (YARD_E / 2), yard_c[1] - U_B[1] * (YARD_E / 2))
gate = (round(gate[0], 2), round(gate[1], 2))
# столбы ворот по обе стороны проёма
gate_posts = [
    (gate[0] + N_FRONT_LEFT[0] * 2.6, gate[1] + N_FRONT_LEFT[1] * 2.6),
    (gate[0] - N_FRONT_LEFT[0] * 2.6, gate[1] - N_FRONT_LEFT[1] * 2.6),
]

# конюшня — севернее дома, не на дворе (чуть вглубь, к западу)
st_c = (HALL_C[0] + N_FRONT_LEFT[0] * 24.0 + U_B[0] * 8.0,
        HALL_C[1] + N_FRONT_LEFT[1] * 24.0 + U_B[1] * 8.0)
stable = rect(st_c[0], st_c[1], 8.4, 16.0, ANG_LONG)
assert clear_of_roads(stable, 2.5), "конюшня близко к тракту"
assert stable.distance(cart_yard) >= 1.5, f"конюшня на дворе {stable.distance(cart_yard):.2f}"
add_roof("stable", stable, ANG_LONG)

# сарай хозяина — за домом
sh_c = (HALL_C[0] + U_B[0] * 16.5 - N_FRONT_LEFT[0] * 5.0,
        HALL_C[1] + U_B[1] * 16.5 - N_FRONT_LEFT[1] * 5.0)
shed = rect(sh_c[0], sh_c[1], 6.2, 9.5, ANG_LONG + 8)
assert clear_of_roads(shed)
add_roof("shed", shed, ANG_LONG + 8)

# сенник — третье служебное, у конюшни
hn_c = (st_c[0] + U_B[0] * 12.0 + N_FRONT_LEFT[0] * 1.5,
        st_c[1] + U_B[1] * 12.0 + N_FRONT_LEFT[1] * 1.5)
haybarn = rect(hn_c[0], hn_c[1], 5.6, 8.0, ANG_LONG - 6)
assert clear_of_roads(haybarn)
add_roof("shed", haybarn, ANG_LONG - 6)

roof_now = unary_union([hall, annex, stable, shed, haybarn])

# навес и скамьи — в полосе между фасадом и двором (читаемый вход, не внутри площадки телег)
porch_c = (HALL_C[0] - U_B[0] * (5.5 + 2.5),
           HALL_C[1] - U_B[1] * (5.5 + 2.5))
awning = rect(porch_c[0], porch_c[1], 4.6, 8.4, ANG_LONG)
assert awning.distance(hall) < 1.2, "навес отошёл от фасада"
benches = [
    [round(porch_c[0] - U_B[0] * 0.3 + N_FRONT_LEFT[0] * k, 1),
     round(porch_c[1] - U_B[1] * 0.3 + N_FRONT_LEFT[1] * k, 1), round(ANG_LONG, 1)]
    for k in (-2.4, 2.4)
]

# колодец и водопойная колода — СЗ угол двора, открыто, не под навесом
well_c = (yard_c[0] + N_FRONT_LEFT[0] * (YARD_N / 2 - 3.6) + U_B[0] * (YARD_E / 2 - 3.4),
          yard_c[1] + N_FRONT_LEFT[1] * (YARD_N / 2 - 3.6) + U_B[1] * (YARD_E / 2 - 3.4))
assert cart_yard.buffer(-1.2).contains(Point(*well_c)), "колодец вне двора"
assert Point(*well_c).distance(awning) >= 3.0, "колодец под навесом"
well = dict(c=[round(well_c[0], 1), round(well_c[1], 1)], r=1.6)
# колода восточнее колодца, в сторону площадки
trough = rect(well_c[0] - U_B[0] * 3.0 + N_FRONT_LEFT[0] * 0.2,
              well_c[1] - U_B[1] * 3.0 + N_FRONT_LEFT[1] * 0.2, 1.3, 3.4, ANG_LONG)
print("  колодец", well["c"], "до тракта", round(Point(*well["c"]).distance(roads_u), 2),
      "до навеса", round(Point(*well["c"]).distance(awning), 2))

# привязь — ЮВ угол двора, у ворот, в стороне от колодца и телег
tethers = [
    [round(yard_c[0] - N_FRONT_LEFT[0] * 7.2 - U_B[0] * 5.6, 1),
     round(yard_c[1] - N_FRONT_LEFT[1] * 7.2 - U_B[1] * 5.6, 1)],
    [round(yard_c[0] - N_FRONT_LEFT[0] * 5.0 - U_B[0] * 5.6, 1),
     round(yard_c[1] - N_FRONT_LEFT[1] * 5.0 - U_B[1] * 5.6, 1)],
]
assert all(cart_yard.buffer(-0.8).contains(Point(*t)) for t in tethers)
assert min(math.hypot(t[0] - well["c"][0], t[1] - well["c"][1]) for t in tethers) > 8

# две телеги на открытой восточной половине двора
def wagon_ok(c):
    p = Point(*c)
    return (cart_yard.buffer(-2.2).contains(p)
            and p.distance(Point(*well["c"])) >= 5.0
            and p.distance(awning) >= 3.5
            and min(math.hypot(c[0] - t[0], c[1] - t[1]) for t in tethers) >= 3.8)

# две телеги: восточнее центра и в юго-западной половине, в стороне от колодца и привязи
wagons, seen_w = [], []
for dc in ((3.2, 2.0), (-1.5, -4.8), (3.8, 5.0), (0.6, -6.2), (2.0, -1.2), (4.0, 0.2)):
    c = (yard_c[0] - U_B[0] * dc[0] + N_FRONT_LEFT[0] * dc[1],
         yard_c[1] - U_B[1] * dc[0] + N_FRONT_LEFT[1] * dc[1])
    if not wagon_ok(c):
        continue
    if seen_w and min(math.hypot(c[0] - q[0], c[1] - q[1]) for q in seen_w) < 7.0:
        continue
    ang = ANG_FRONT + (8 if len(wagons) == 0 else -14)
    wagons.append(dict(c=[round(c[0], 1), round(c[1], 1)], ang=round(ang, 1), body=[2.2, 4.6]))
    seen_w.append(c)
    if len(wagons) >= 2:
        break
assert len(wagons) >= 2, wagons
print("  телеги", [w["c"] for w in wagons])

# вывеска и указатели в v3 не ставим (решение Игоря 06.12, 21:53)

# погреб — люк между домом и сараем, крупнее и отдельно от сруба
cellar_c = (HALL_C[0] + U_B[0] * 9.0 - N_FRONT_LEFT[0] * 2.0,
            HALL_C[1] + U_B[1] * 9.0 - N_FRONT_LEFT[1] * 2.0)
cellar = rect(cellar_c[0], cellar_c[1], 3.6, 3.8, ANG_LONG + 4)
if cellar.intersects(roof_now.buffer(0.8)) or cellar.intersects(cart_yard):
    cellar_c = (sh_c[0] - U_B[0] * 7.0 + N_FRONT_LEFT[0] * 2.0,
                sh_c[1] - U_B[1] * 7.0 + N_FRONT_LEFT[1] * 2.0)
    cellar = rect(cellar_c[0], cellar_c[1], 3.6, 3.8, ANG_LONG + 4)
assert cellar.distance(roof_now) >= 0.7

# огород за сараем
garden = rect(HALL_C[0] + U_B[0] * 24.0 - N_FRONT_LEFT[0] * 16.0,
              HALL_C[1] + U_B[1] * 24.0 - N_FRONT_LEFT[1] * 16.0, 16.0, 20.0, ANG_LONG + 6)
if garden.intersects(roof_now.buffer(1.5)) or garden.distance(roads_u) < 3:
    garden = rect(HALL_C[0] + U_B[0] * 28.0 - N_FRONT_LEFT[0] * 18.0,
                  HALL_C[1] + U_B[1] * 28.0 - N_FRONT_LEFT[1] * 18.0, 15.0, 18.0, ANG_LONG + 8)
beds = []
gc = garden.centroid
ga = math.radians(ANG_LONG + 6)
gux, guy = math.cos(ga), math.sin(ga)
for i, k in enumerate((-4.5, -1.5, 1.5, 4.5)):
    bed = rect(gc.x + gux * k - guy * 0.5, gc.y + guy * k + gux * 0.5, 2.2, 9.0, ANG_LONG + 96)
    if garden.buffer(-0.8).contains(bed):
        beds.append(dict(poly=ring(bed), ang=round(ANG_LONG + 96, 1)))

# поленница у сарая
wood = [ring(rect(sh_c[0] + N_FRONT_LEFT[0] * 7.2, sh_c[1] + N_FRONT_LEFT[1] * 7.2, 2.6, 6.5, ANG_LONG + 8))]

# навозная и помойная яма за конюшней — крупнее, чтобы читалась
manure = blob(st_c[0] + U_B[0] * 15.0 + N_FRONT_LEFT[0] * 8.0,
              st_c[1] + U_B[1] * 15.0 + N_FRONT_LEFT[1] * 8.0, 4.4, 3.4, n=12, j=0.16, ang=ANG_LONG)
refuse = blob(st_c[0] + U_B[0] * 18.0 + N_FRONT_LEFT[0] * 3.8,
              st_c[1] + U_B[1] * 18.0 + N_FRONT_LEFT[1] * 3.8, 2.6, 2.2, n=9, j=0.2)


# свежие следы обоза: с тракта в ворота и внутрь двора
near_road = nearest_points(Point(*gate), LineString(tract))[1]
in_yard = (gate[0] + U_B[0] * 5.0, gate[1] + U_B[1] * 5.0)
tracks = [C(smooth([(near_road.x, near_road.y),
                    ((near_road.x + gate[0]) / 2, (near_road.y + gate[1]) / 2),
                    (gate[0], gate[1]),
                    in_yard], 5))]

ditch_off = TRACT_W / 2 + 1.6

# ---------------- куртины, валуны, чахлые деревья, сушь ----------------
wagon_gs = [rect(w["c"][0], w["c"][1], w["body"][0], w["body"][1], w["ang"]) for w in wagons]
occupied = unary_union([roads_u.buffer(2.5), cart_yard.buffer(1.5), garden.buffer(1.5),
                        roof_now.buffer(2.5), manure.buffer(2), refuse.buffer(1.5),
                        Point(*well["c"]).buffer(4), awning.buffer(1), cellar.buffer(1.5),
                        unary_union(wagon_gs).buffer(1)])
thickets = []
for (cx, cy, rx, ry, a) in (
        (90, 70, 18, 11, 20), (75, -55, 16, 10, -15), (95, 5, 14, 9, 0),
        (-40, 85, 17, 10, 25), (-90, 40, 15, 9, -10), (-70, -80, 18, 11, 15),
        (-130, 20, 14, 8, 0), (20, -95, 16, 9, -20), (50, 95, 13, 8, 10),
        (-20, -70, 12, 7, 5), (85, -90, 12, 8, 0),
        # внутри окна 200 м: восток за изломом и западная пустошь
        (52, 8, 13, 8, 15), (58, -25, 12, 8, -20), (-82, -38, 14, 9, 8),
        (42, 45, 11, 7, 5)):
    g = blob(cx, cy, rx, ry, n=16, j=0.22, ang=a).intersection(land).difference(occupied)
    if not g.is_empty and (g.area if g.geom_type == "Polygon" else sum(q.area for q in polys(g))) > 30:
        thickets.append(ring(max(polys(g), key=lambda q: q.area)))
thorn_u = unary_union([fix(Polygon(t)) for t in thickets]) if thickets else Polygon()
bushes = []
for _ in range(800):
    if len(bushes) >= 140: break
    if thickets and rnd.random() < 0.82:
        q = fix(Polygon(rnd.choice(thickets))); minx, miny, maxx, maxy = q.bounds
        x, y = rnd.uniform(minx, maxx), rnd.uniform(miny, maxy)
        if not q.contains(Point(x, y)): continue
    else:
        continue  # не горох по полю
    r = rnd.uniform(0.9, 1.9)
    p = Point(x, y).buffer(r + 0.8)
    if p.intersects(occupied): continue
    if bushes and min(math.hypot(x - b[0], y - b[1]) for b in bushes) < 2.4: continue
    bushes.append((round(x, 1), round(y, 1), round(r, 1)))
trees = []
for (cx, cy, n, spr) in ((88, 78, 5, 12), (-45, 92, 4, 11), (-125, 35, 4, 10),
                         (25, -100, 5, 12), (80, -88, 4, 10), (-75, -90, 4, 11),
                         (52, 14, 4, 9), (60, -22, 3, 8), (-80, -32, 3, 8)):
    for _ in range(n * 8):
        if sum(1 for t_ in trees if math.hypot(t_[0] - cx, t_[1] - cy) < 36) >= n: break
        x, y = cx + rnd.gauss(0, spr), cy + rnd.gauss(0, spr * 0.8); r = rnd.uniform(2.2, 3.6)
        p = Point(x, y).buffer(r + 1)
        if not land.contains(p) or p.intersects(occupied) or p.intersects(roads_u.buffer(4)): continue
        if any(math.hypot(x - t_[0], y - t_[1]) < (r + t_[2]) * 0.85 for t_ in trees): continue
        trees.append((round(x, 1), round(y, 1), round(r, 1)))
# чахлые одиночные у дороги — sparingly, only a few
for s, u, nrm, side in ((55, U_PR, (-U_PR[1], U_PR[0]), 1), (90, U_PR, (-U_PR[1], U_PR[0]), -1),
                        (40, U_PAD, (-U_PAD[1], U_PAD[0]), 1), (80, U_PAD, (-U_PAD[1], U_PAD[0]), -1)):
    x, y = arm(u, s, 9.0 * side, nrm)
    p = Point(x, y).buffer(3)
    if land.contains(p) and not p.intersects(occupied) and p.distance(roads_u) > 5:
        trees.append((round(x, 1), round(y, 1), round(rnd.uniform(1.8, 2.6), 1)))
boulders = []
for (cx, cy, n, spr) in ((92, 20, 5, 7), (70, 85, 4, 6), (40, -85, 4, 6),
                         (-110, 55, 4, 6), (-40, -95, 5, 6.5), (100, -40, 4, 5.5),
                         (-140, -15, 3, 5), (55, 50, 3, 5),
                         (50, 20, 4, 6), (62, -8, 4, 5.5), (45, -35, 3, 5),
                         (-88, -20, 3, 5)):
    placed = 0
    for _ in range(n * 10):
        if placed >= n: break
        x, y = cx + rnd.gauss(0, spr * 0.45), cy + rnd.gauss(0, spr * 0.35)
        r = rnd.uniform(1.2, 2.6); p = Point(x, y).buffer(r + 1)
        if not land.buffer(-1).contains(p) or p.intersects(occupied): continue
        if any(math.hypot(x - b[0], y - b[1]) < r + b[2] + 1.3 for b in boulders): continue
        boulders.append((round(x, 1), round(y, 1), round(r, 1))); placed += 1

# низины / лёгкий рельеф
hollows, rises = [], []
avoid2 = occupied.buffer(2)
for (cx, cy, rx, ry, a, kind) in (
        (88, 12, 20, 13, -12, "hollow"), (60, -70, 16, 11, 10, "hollow"),
        (-120, 8, 16, 10, 0, "hollow"), (70, 60, 14, 10, 18, "rise"),
        (-30, 100, 13, 9, 8, "rise"), (15, -80, 13, 9, -15, "rise"),
        (54, 28, 15, 10, 10, "hollow"), (-78, -18, 13, 9, 0, "rise")):
    g = blob(cx, cy, rx, ry, n=20, j=0.08, ang=a).intersection(land.buffer(-2)).difference(avoid2)
    if g.is_empty: continue
    gg = max(polys(g), key=lambda q: q.area) if polys(g) else None
    if gg is not None and gg.area > 40:
        (hollows if kind == "hollow" else rises).append(ring(gg))

# ---------------- номера ----------------
roof_u = unary_union([fix(Polygon(r_["poly"])) for r_ in roofs])
well_u = Point(*well["c"]).buffer(well["r"] + 0.6)
cist_g = fix(cellar)  # люк погреба — не ставить маркер сверху
hard = unary_union([roof_u, well_u, cist_g, tract_g.buffer(0.15)])
frame_ok = box(XM0 + 30 / S + 9, YM0 + 30 / S + 9, XM1 - 30 / S - 9, YM1 - 30 / S - 9)
block = roof_u
# диски не должны закрывать двор, колодец, навес, привязь, телеги, яму, погреб
keep_clear = unary_union([
    cart_yard.buffer(-0.3),
    well_u, fix(trough), awning, unary_union([Point(*t).buffer(0.8) for t in tethers]),
    unary_union(wagon_gs).buffer(0.4),
    manure, refuse, cist_g,
])

def P_(p):
    return fix(Polygon(p))

# цели и семена маркеров — только игровые места №1–6
targets = {
    1: (hall, (HALL_C[0] + N_FRONT_LEFT[0] * 18, HALL_C[1] + N_FRONT_LEFT[1] * 18)),
    2: (stable, (st_c[0] + N_FRONT_LEFT[0] * 16, st_c[1] + N_FRONT_LEFT[1] * 16)),
    3: (cart_yard, (yard_c[0] - N_FRONT_LEFT[0] * 16 - U_B[0] * 2, yard_c[1] - N_FRONT_LEFT[1] * 16 - U_B[1] * 2)),
    4: (tract_g, arm(U_PR, 70)),
    5: (Point(*well["c"]).buffer(well["r"]), (well["c"][0] + N_FRONT_LEFT[0] * 12, well["c"][1] + N_FRONT_LEFT[1] * 12)),
    6: (unary_union([shed, cellar]), (sh_c[0] + U_B[0] * 14, sh_c[1] + U_B[1] * 14)),
}
ON_OBJECT = {4}
# точки как в принятом v2 (двор снаружи ограды, колодец и погреб не под диском)
PLANNED = {
    1: (-31.8, 1.1),
    2: (-51.0, 17.8),
    3: (-13.6, 5.4),
    4: (-37.8, 23.8),
    5: (-22.6, 2.3),
    6: (-44.0, -11.8),
}
placed = {}
order = [1, 2, 6, 5, 3, 4]
for n in order:
    tgt, seed = targets[n]
    centres = ([PLANNED[n]] if n in PLANNED else []) + [seed]
    cand = [tuple(c) for c in centres]
    for centre in centres:
        for r in np.arange(1.2, 28, 1.2):
            for a in range(0, 360, 10):
                cand.append((centre[0] + r * math.cos(math.radians(a)), centre[1] + r * math.sin(math.radians(a))))
    if n in (3, 5):
        ring_y = cart_yard.exterior
        for t in np.linspace(0, 1, 40, endpoint=False):
            q = ring_y.interpolate(t, normalized=True)
            q2 = ring_y.interpolate((t + 0.02) % 1.0, normalized=True)
            dx, dy = q2.x - q.x, q2.y - q.y
            L = math.hypot(dx, dy) or 1
            nx, ny = dy / L, -dx / L
            for off in (R_M + 1.0, R_M + 2.4, R_M + 3.8, R_M + 5.5, R_M + 7.5):
                cand.append((q.x + nx * off, q.y + ny * off))
    if n == 4:
        ls = LineString(tract)
        for t in np.linspace(0.1, 0.95, 24):
            q = ls.interpolate(t, normalized=True)
            cand.append((q.x, q.y))
            if t < 0.99:
                q2 = ls.interpolate(min(1, t + 0.02), normalized=True)
                dx, dy = q2.x - q.x, q2.y - q.y
                L = math.hypot(dx, dy) or 1
                nx, ny = -dy / L, dx / L
                for off in (4, 6, 8, 10, -4, -6, -8, -10):
                    cand.append((q.x + nx * off, q.y + ny * off))
    best = None
    lead_lim = R_M + 11.8
    stats = dict(frame=0, side=0, hit=0, on=0, dist=0, lead=0, roof=0, ok=0)
    for (x, y) in cand:
        p = Point(x, y)
        if not frame_ok.contains(p): continue
        if n == 1 and ((x - HALL_C[0]) * N_FRONT_LEFT[0] + (y - HALL_C[1]) * N_FRONT_LEFT[1]) < 16:
            continue
        if p.distance(roof_u) < R_M + 0.4:
            continue
        if n not in ON_OBJECT and p.distance(roads_u) < R_M + 0.25:
            continue
        disc = p.buffer(R_M)
        if disc.intersection(keep_clear).area > 0.12:
            continue
        if n in (1, 2, 6):
            hit = hard
            if p.distance(roof_u) < R_M + 0.3:
                continue
        else:
            hit = hard.difference(tgt.buffer(0.6))
        if n in ON_OBJECT:
            if tgt.distance(p) > 0.8 or disc.intersection(hit).area > 0.15:
                continue
        else:
            if disc.intersection(hit).area > 0.15:
                continue
        ok = True
        for m, (mx, my) in placed.items():
            if math.hypot(x - mx, y - my) < MIN_D:
                ok = False; break
        if not ok: continue
        d = tgt.distance(p)
        if d > R_M + 0.8:
            q = nearest_points(p, tgt)[1]
            ln = LineString([(x, y), (q.x, q.y)])
            core_len = max(0, ln.length - 1.0)
            if core_len > 0.5:
                core = LineString([ln.interpolate(0).coords[0], ln.interpolate(core_len).coords[0]])
                if core.intersects(roof_u.buffer(-0.2)):
                    continue
        if d > lead_lim and n not in ON_OBJECT:
            continue
        is_planned = n in PLANNED and (round(x, 1), round(y, 1)) == (round(PLANNED[n][0], 1), round(PLANNED[n][1], 1))
        score = d + (8 if not land.contains(p) else 0) - (40 if is_planned else 0)
        if best is None or score < best[0]:
            best = (score, x, y)
    if best is None:
        print("  нет места №", n, "stats", stats, "tgt area", getattr(tgt,"area",None), "seed", seed, "lead", lead_lim)
        raise SystemExit("placement failed")
    else:
        placed[n] = (round(best[1], 1), round(best[2], 1))

NAMES = {
    1: "Постоялый двор «Сухой Якорь»",
    2: "Конюшня",
    3: "Двор для телег",
    4: "Береговой тракт",
    5: "Колодец и водопой",
    6: "Погреб и сарай хозяина",
}
places = []
for n in range(1, 7):
    tgt = targets[n][0]; pnt = Point(*placed[n]); d = tgt.distance(pnt); anchor = None
    if d > R_M + 0.8:
        q = nearest_points(pnt, tgt)[1]; anchor = [round(q.x, 2), round(q.y, 2)]
    places.append(dict(n=n, name=NAMES[n], group="places",
                       markers=[[float(placed[n][0]), float(placed[n][1])]],
                       anchor=anchor, leader_m=round(max(0, d - R_M), 1)))

def tract_at_box(u, margin=16):
    """точка плеча у рамки окна"""
    hits = []
    for t in (0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.9, 1.2, 1.5, 2.0, 2.5):
        s = t * 200
        x, y = arm(u, s)
        if XM0 + margin <= x <= XM1 - margin and YM0 + margin <= y <= YM1 - margin:
            hits.append((x, y, s))
        else:
            # последняя внутри + чуть к краю
            if hits:
                # приблизим к рамке
                lo, hi = hits[-1][2], s
                for _ in range(18):
                    mid = (lo + hi) / 2
                    xx, yy = arm(u, mid)
                    if XM0 + margin <= xx <= XM1 - margin and YM0 + margin <= yy <= YM1 - margin:
                        lo = mid
                    else:
                        hi = mid
                x, y = arm(u, lo)
                return [round(x, 1), round(y, 1)]
            break
    if hits:
        return [round(hits[-1][0], 1), round(hits[-1][1], 1)]
    return [round(arm(u, 80)[0], 1), round(arm(u, 80)[1], 1)]

_ap = tract_at_box(U_PR, 14)
_ad = tract_at_box(U_PAD, 14)
# подписи — с внутренней стороны плеча (в клин), не на домах
def label_off(at, u):
    # от острия назад к V (внутрь листа) и в сторону от полотна, оставаясь в рамке
    cands = []
    n1 = (-u[1], u[0]); n2 = (u[1], -u[0])
    for back in (18, 26, 34, 42):
        for n, off in ((n1, 14), (n2, 14), (n1, 22), (n2, 22), (n1, 8), (n2, 8)):
            x, y = at[0] - u[0] * back + n[0] * off, at[1] - u[1] * back + n[1] * off
            if XM0 + 22 <= x <= XM1 - 22 and YM0 + 16 <= y <= YM1 - 16:
                if Point(x, y).distance(roads_u) >= 8 and Point(x, y).distance(roof_u) >= 14:
                    if all(Point(x, y).distance(Point(*placed[n])) >= 26 for n in placed):
                        cands.append((back, -Point(x, y).distance(roads_u), x, y))
    if cands:
        cands.sort()  # ближе к острию, затем дальше от полотна
        return [round(cands[0][2], 1), round(cands[0][3], 1)]
    return [round(max(XM0+24, min(XM1-24, at[0] - u[0]*24)), 1),
            round(max(YM0+18, min(YM1-18, at[1] - u[1]*24)), 1)]

arrows = [
    dict(name="prichal", text="к Причалу\n~70 км", bearing_deg=round(B_PR, 1), ang_math=90 - B_PR,
         at=_ap, label_at=label_off(_ap, U_PR),
         note="Звёздный Причал: азимут плеча 289,9°, 70,23 км по тракту"),
    dict(name="pad", text="к Якорной Пади\n~21 км", bearing_deg=round(B_PAD, 1), ang_math=90 - B_PAD,
         at=_ad, label_at=label_off(_ad, U_PAD),
         note="Якорная Падь: азимут 221,2°, 21,26 км по тракту"),
]

data = dict(
    meta=dict(id="sukhoy-yakor", title="«Сухой Якорь»",
              subtitle="постоялый двор на Береговом тракте\nчерновик кампании «Пыль под Хребтом», не канон",
              extent=[XM0, XM1, YM0, YM1], seed=SEED, version="v3", scale_note="метры, север вверх",
              origin="local: вершина излома тракта в V; layout sukhoy (102, 248) не сдвигалась",
              tract_turn_deg=round(turn, 1), households=0,
              window_m=f"{XM1 - XM0:.0f} × {YM1 - YM0:.1f} м"),
    color="#5a4632",
    tract=dict(pts=C(tract), w=TRACT_W),
    roofs=roofs,
    plots=[dict(poly=ring(cart_yard), ang=round(ANG_LONG, 1), kind="cart")],
    garden=dict(poly=ring(garden), ang=round(ANG_LONG + 6, 1)),
    beds=beds,
    awning=dict(poly=ring(awning), ang=round(ANG_LONG, 1)),
    benches=benches,
    cistern=ring(cellar),
    well=well, trough=ring(trough),
    wood=wood, tar=[],
    camp=dict(area=ring(blob(0, 0, 1, 1)), fires=[], tethers=tethers),  # tethers only
    manure=ring(manure), refuse=ring(refuse),
    tracks=tracks,
    paths=[],
    hollows=hollows, rises=rises,
    thorn=thickets, bushes=bushes, trees=trees, boulders=boulders,
    gate=list(gate),
    gate_posts=[[round(x, 2), round(y, 2)] for x, y in gate_posts],
    wagons=wagons,
    places=places, arrows=arrows,
)
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"wrote {OUT}  window {XM1-XM0:.0f}×{YM1-YM0:.1f} м  S={S:.3f} px/м  R_M={R_M:.1f} MIN_D={MIN_D:.1f}  поворот {turn:.1f}°")
print(f"  зазоры: дом {unary_union([hall, affinity.translate(hall,1.3,-1.3)]).distance(roads_u):.2f}  "
      f"пристройка {unary_union([annex, affinity.translate(annex,1.3,-1.3)]).distance(roads_u):.2f}  "
      f"конюшня {unary_union([stable, affinity.translate(stable,1.3,-1.3)]).distance(roads_u):.2f}  "
      f"сарай {unary_union([shed, affinity.translate(shed,1.3,-1.3)]).distance(roads_u):.2f}  "
      f"сенник {unary_union([haybarn, affinity.translate(haybarn,1.3,-1.3)]).distance(roads_u):.2f}  "
      f"двор {cart_yard.distance(roads_u):.2f}")
for p in places:
    print(f"  {p['n']:2d} {p['name']:38s} {p['markers'][0]}  выноска {p['leader_m']} м")
print("  arrows", arrows[0]['at'], arrows[0]['label_at'], arrows[1]['at'], arrows[1]['label_at'])
