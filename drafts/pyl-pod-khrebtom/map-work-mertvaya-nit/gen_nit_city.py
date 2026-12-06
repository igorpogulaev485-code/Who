#!/usr/bin/env python3
"""Генератор карты Мёртвой Нити (черновик кампании «Пыль под Хребтом», не канон).
Метры: x — восток, y — север; (0; 0) — условный угол листа; вершина излома тракта V=(150; 8). Север вверху.
Выход: map-system/cities/mertvaya-nit-city.json. layout.json не меняет, build_layout.py не запускает.
Направления сверены с layout (только чтение, 06.12.2026): nit (130; 140) → Грибные Ямы (116; 160): 24,41 км, азимут 325,0°;
nit → Мыс Огней (90; 123): 43,46 км, азимут 247,0°; поворот тракта у Нити ~102°.
Кромка плато в схеме ~12,1 км к востоку от точки nit — маркер области (решение 2): лист стоит у самой кромки.
Решения 06.12.2026: машина мертва (путь — тропа по стене и канаты), дворов нет (только укрытие проводника),
Хребта и следа запечатывания нет, без отдельного ночлега, без святилища.
"""
import json, math, random
from pathlib import Path
import numpy as np
from shapely.geometry import Polygon, Point, LineString, box
from shapely.ops import unary_union

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "map-system" / "cities" / "mertvaya-nit-city.json"
SEED = 23
rnd = random.Random(SEED)
XM0, XM1 = 70.0, 310.0
HH = (XM1 - XM0) * 1140 / 1469 / 2
YM0, YM1 = -HH, HH
S = 1469 / (XM1 - XM0)
R_M = 30 / S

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
def bdir(bearing):
    a = math.radians(bearing); return math.sin(a), math.cos(a)

# ---------------- стена обрыва: кромка (верх) и подножие ----------------
def top_x(y): return 262 + 7.0 * math.sin(y / 31.0) + 3.0 * math.sin(y / 9.0 + 0.7) + 1.2 * math.sin(y / 3.1)
def foot_x(y): return top_x(y) - (32 + 7.0 * math.sin(y / 19.0 + 1.0) + 2.0 * math.sin(y / 5.0) + 1.4 * math.sin(y / 1.9 + 0.3))
ys = np.arange(YM1 + 8, YM0 - 8.1, -1.5)
top_line = [(top_x(y), y) for y in ys]
foot_line = [(foot_x(y), y) for y in ys]
wall = fix(Polygon(top_line + foot_line[::-1]))
plateau = fix(Polygon(top_line + [(XM1 + 10, YM0 - 8), (XM1 + 10, YM1 + 8)][::-1][::-1]))
plateau = fix(Polygon(top_line + [(XM1 + 10, ys[-1]), (XM1 + 10, ys[0])]))
lower = box(XM0 - 10, YM0 - 10, XM1 + 10, YM1 + 10).difference(unary_union([wall, plateau]))

# ---------------- тракт: с СЗ (от Ям) к вершине V и на ЗЮЗ (к Мысу) ----------------
V = (150.0, 8.0)
B_YAMY, B_MYS = 325.0, 247.0
dn = bdir(B_YAMY); dw = bdir(B_MYS)
turn = 180 - abs(((B_YAMY - B_MYS) + 180) % 360 - 180)
turn = abs(((B_YAMY + 180) % 360) - B_MYS)    # курс прихода (145°) → курс ухода (247°)
FIL = 20.0
A0 = (V[0] + dn[0] * 190, V[1] + dn[1] * 190); A1 = (V[0] + dn[0] * FIL, V[1] + dn[1] * FIL)
B1 = (V[0] + dw[0] * FIL, V[1] + dw[1] * FIL); B0 = (V[0] + dw[0] * 200, V[1] + dw[1] * 200)
tract = []
for t in np.linspace(0, 1, 34, endpoint=False):
    tract.append((A0[0] + (A1[0] - A0[0]) * t, A0[1] + (A1[1] - A0[1]) * t))
for t in np.linspace(0, 1, 14, endpoint=False):
    q = ((1 - t) ** 2 * A1[0] + 2 * (1 - t) * t * V[0] + t * t * B1[0], (1 - t) ** 2 * A1[1] + 2 * (1 - t) * t * V[1] + t * t * B1[1])
    tract.append(q)
for t in np.linspace(0, 1, 36):
    tract.append((B1[0] + (B0[0] - B1[0]) * t, B1[1] + (B0[1] - B1[1]) * t))
TRACT_W = 7.0
tract_g = LineString(tract).buffer(TRACT_W / 2)
apex = max(tract, key=lambda p: p[0])

# ---------------- нижняя площадка (№1) с барабаном ----------------
DECK_C = (199.0, 6.0); DECK_ANG = -3.0
deck = rect(DECK_C[0], DECK_C[1], 11.0, 17.0, DECK_ANG)
drum = dict(c=[204.5, 5.7], r=2.3, ang=DECK_ANG)
posts = C([(204.5, 2.4), (204.5, 9.0), (208.6, 2.2), (208.6, 8.8)])
# подъездная дорожка от излома тракта к площадке, с колеёй
LANE_W = 3.2
lane = smooth([(apex[0] - 1.0, apex[1]), (165, 7.2), (178, 6.6), (DECK_C[0] - 8.6, 6.4)], 6)
lane_g = LineString(lane).buffer(LANE_W / 2)
ruts = [C([(x, y + o) for x, y in lane[2:]]) for o in (-0.7, 0.7)]

# ---------------- верхняя площадка (№3) на кромке ----------------
UP_C = (top_x(2.0) + 4.0, 2.0)
up_deck = rect(UP_C[0], UP_C[1], 9.0, 12.0, -4.0)
up_frame = C([(UP_C[0] - 3.5, -1.2), (UP_C[0] - 3.5, 5.0), (UP_C[0] + 1.5, -1.4), (UP_C[0] + 1.5, 4.8)])

# ---------------- канаты Нити (№2): дуга провиса читается в плане ----------------
CAB0 = (drum["c"][0] + 1.4, drum["c"][1])
CAB1 = (UP_C[0] - 4.6, UP_C[1] + 0.4)          # уходит в блоки на верхней площадке
def cable(off, sag, n=56):
    pts = []
    for t in np.linspace(0, 1, n):
        x = CAB0[0] + (CAB1[0] - CAB0[0]) * t
        y = CAB0[1] + (CAB1[1] - CAB0[1]) * t + off
        y -= sag * 4 * t * (1 - t)             # парабола на юг — провис в плане
        pts.append((x, y))
    return pts
cab_a = cable(1.2, 11.5)                       # целый, провис ~11,5 м
ia = max(range(len(cab_a)), key=lambda i: -cab_a[i][1])
sag_pt = cab_a[ia]
# клеть ниже линии каната (южнее дуги), короткий подвес
idx_c = int(0.54 * (len(cab_a) - 1))
pc = cab_a[idx_c]
cage_hang_c = (pc[0] + 0.15, pc[1] - 3.6)
cage_hang = rect(cage_hang_c[0], cage_hang_c[1], 3.2, 3.8, -8.0)
hanger = [pc, (cage_hang_c[0], cage_hang_c[1] + 1.7)]
# рваный — сильнее провисает, разрыв посредине
# рваный идёт от южного блока, сильнее провисает
def cable_to(p0, p1, off, sag, n=56):
    pts = []
    for t in np.linspace(0, 1, n):
        x = p0[0] + (p1[0] - p0[0]) * t
        y = p0[1] + (p1[1] - p0[1]) * t + off
        y -= sag * 4 * t * (1 - t)
        pts.append((x, y))
    return pts
CAB0b = (drum["c"][0] + 1.2, drum["c"][1] - 1.4)
CAB1b = (UP_C[0] - 4.5, UP_C[1] - 1.5)         # южный блок
cab_b_full = cable_to(CAB0b, CAB1b, 0.0, 14.5)
# верхний обрывок: от блока к разрыву, затем свисает вниз по стене (без хода туда-обратно)
cab_b_up = [p for p in cab_b_full if p[0] >= 248.0]
cab_b_up = list(reversed(cab_b_up))            # блок → разрыв
cut = cab_b_up[-1]
cab_b_up_hang = smooth([cut, (cut[0] - 2.2, cut[1] - 4.5), (cut[0] - 5.0, cut[1] - 7.8),
                        (cut[0] - 6.4, cut[1] - 8.6), (cut[0] - 7.2, cut[1] - 7.4)], 5)
cab_b_low = [p for p in cab_b_full if p[0] <= 218.5]
lc = cab_b_low[-1]
cab_b_low += smooth([lc, (lc[0] + 4.0, lc[1] - 4.2), (lc[0] + 2.2, lc[1] - 8.8),
                     (lc[0] - 3.5, lc[1] - 9.4), (lc[0] - 5.2, lc[1] - 5.8), (lc[0] - 2.0, lc[1] - 3.6)], 5)[1:]
cables = dict(a=C(cab_a), b_up=C(cab_b_up + cab_b_up_hang[1:]), b_low=C(cab_b_low),
              sag_pt=[round(sag_pt[0], 2), round(sag_pt[1], 2)], hanger=C(hanger))

# рама, ворот и рукояти на нижней площадке (не отдельные места)
winch_frame = rect(204.4, 5.7, 6.6, 8.4, DECK_ANG)
axle_ang = DECK_ANG + 90
handles = []
aa = math.radians(axle_ang)
for sgn, reach in ((-1, 4.6), (1, 4.6)):
    hx = drum["c"][0] + math.cos(aa) * sgn * reach
    hy = drum["c"][1] + math.sin(aa) * sgn * reach
    handles.append(C([(drum["c"][0] + math.cos(aa) * sgn * 2.6, drum["c"][1] + math.sin(aa) * sgn * 2.6),
                      (hx, hy),
                      (hx - math.sin(aa) * 1.5, hy + math.cos(aa) * 1.5)]))

# блоки и упоры на верхней площадке
blocks = [dict(c=[round(UP_C[0] - 4.5, 2), round(UP_C[1] + 1.7, 2)], r=1.15),
          dict(c=[round(UP_C[0] - 4.5, 2), round(UP_C[1] - 1.5, 2)], r=1.15)]
stops = [ring(rect(UP_C[0] - 5.2, UP_C[1] + 3.4, 1.0, 2.2, -4.0)),
         ring(rect(UP_C[0] - 5.2, UP_C[1] - 3.2, 1.0, 2.2, -4.0))]

# ---------------- упавшая клеть (№7) у подножия, в осыпи ----------------
FC = (foot_x(-24) - 7.0, -24.0)
cage_fall = fix(Polygon([(FC[0] - 2.1, FC[1] - 1.4), (FC[0] + 1.9, FC[1] - 2.2), (FC[0] + 2.6, FC[1] + 1.2),
                         (FC[0] - 0.4, FC[1] + 2.4), (FC[0] - 2.6, FC[1] + 1.0)]))
cage_debris = C([(FC[0] + 3.8, FC[1] - 3.0), (FC[0] - 4.0, FC[1] + 2.8), (FC[0] + 4.5, FC[1] + 3.2), (FC[0] - 3.4, FC[1] - 3.6)])

# ---------------- рваные канаты на земле (№6) ----------------
torn = []
for (cx, cy, L, a0, s) in ((214, 24, 9, 20, 1), (219, 30, 7, -30, 2), (211, 31, 6, 70, 3)):
    rr = random.Random(400 + s); pts = []
    for k in range(9):
        t = k / 8; a = math.radians(a0 + 140 * t)
        pts.append((cx + math.cos(a) * L * (0.4 + 0.6 * t) * 0.6, cy + math.sin(a) * L * (0.4 + 0.6 * t) * 0.45 + rr.uniform(-0.4, 0.4)))
    torn.append(C(smooth(pts, 4)))

# ---------------- укрытие проводника (№4), цистерна (№11) ----------------
SH_C = (176.0, 31.0)
shelter = rect(SH_C[0], SH_C[1], 6.4, 9.2, 12.0)
woodpile = rect(SH_C[0] + 6.6, SH_C[1] - 1.0, 1.4, 4.0, 102.0)
yard = blob(SH_C[0] + 1.0, SH_C[1] - 1.0, 10.5, 8.5, n=16, j=0.12, ang=12)
CIS_C = (191.0, 36.0)
cistern = Point(*CIS_C).buffer(2.5, 20)
path_sh = smooth([(SH_C[0] + 0.5, SH_C[1] - 4.5), (175.5, 19), (174.0, 9.6)], 6)
path_cis = smooth([(SH_C[0] + 4.6, SH_C[1] + 0.8), (184, 34.5), (CIS_C[0] - 2.8, CIS_C[1] - 0.2)], 6)

# ---------------- тропа по стене (№8): серпантин ----------------
def wall_pt(y, f): return (foot_x(y) + f * (top_x(y) - foot_x(y)), y)
trail = [(DECK_C[0] + 8.6, 1.0), (214, -10), (foot_x(-40) - 3.0, -40.0)]
zig = [(-46, 0.04), (-30, 0.18), (-50, 0.32), (-32, 0.47), (-52, 0.62), (-34, 0.77), (-48, 0.92)]
trail += [wall_pt(y, f) for y, f in zig]
trail += [(top_x(-47) + 6, -45.0), (top_x(-30) + 9, -28.0), (top_x(-12) + 9.0, -10.0), (UP_C[0] + 2.0, UP_C[1] - 4.8)]
trail_s = smooth(trail[:3], 5)[:-1] + [tuple(p) for p in trail[3:3 + len(zig)]] + smooth(trail[3 + len(zig) - 1:], 5)[1:]
up_path = smooth([(UP_C[0] + 6.0, 2.6), (300, 6.0), (322, 12.0), (XM1 + 6, 16.0)], 6)   # тропа на плато, без подписи

# ---------------- свежие следы и тайники (№10) ----------------
cache = dict(c=[foot_x(-38) + 1.2, -38.0], r=1.3)
cache2 = dict(c=[top_x(-46) + 3.0, -44.0], r=1.1)
steps = []
fl = LineString(smooth([(DECK_C[0] + 7.5, -1.5), (213, -12), (foot_x(-36) - 2.0, -36.0)], 6))
for k, d in enumerate(np.arange(1.0, fl.length - 0.5, 1.6)):
    q = fl.interpolate(d); q2 = fl.interpolate(min(fl.length, d + 0.5))
    a = math.atan2(q2.y - q.y, q2.x - q.x); side = 0.45 if k % 2 else -0.45
    steps.append([round(q.x - math.sin(a) * side, 2), round(q.y + math.cos(a) * side, 2), round(math.degrees(a), 1)])
campfire = [173.0, 19.0]

# ---------------- ветреный карниз (№12): уступ у самой кромки на севере ----------------
ledge_pts = [wall_pt(y, 0.70) for y in np.arange(58, 84.1, 2)] + [wall_pt(y, 0.86) for y in np.arange(84, 57.9, -2)]
ledge = fix(Polygon(ledge_pts))
nests = C([wall_pt(62, 0.78), wall_pt(69, 0.79), wall_pt(77, 0.77), wall_pt(81, 0.79)])
wind = []
for k, y0 in enumerate((52, 60, 68, 76, 84, 92)):
    x0 = top_x(y0) + 8 + (k % 3) * 5
    wind.append(C([(x0 + i * 2.4, y0 + 1.0 * math.sin(i * 0.9 + k)) for i in range(7)]))

# ---------------- осыпь (№5): конусы у подножия ----------------
scree = []
for y0, rx, ry in ((80, 6, 9), (58, 7, 10), (36, 8, 10), (18, 5, 7), (-20, 9, 12), (-75, 8, 11), (-50, 7, 9)):
    fx = foot_x(y0)
    g = blob(fx - rx * 0.55, y0, rx, ry, n=14, j=0.16).difference(wall.buffer(-0.3))
    g = g.difference(lane_g.buffer(2)).difference(deck.buffer(2))
    if not g.is_empty: scree.append(ring(g))
scree_u = unary_union([fix(Polygon(s)) for s in scree])

# ---------------- валуны, куртины кустов, трава ----------------
occupied = unary_union([tract_g.buffer(3), lane_g.buffer(2), deck.buffer(3), yard.buffer(2), cistern.buffer(3),
                        wall.buffer(1.0), up_deck.buffer(3), Point(*FC).buffer(6), LineString(trail_s).buffer(2.5)])
_tn0 = (YM1 - V[1]) / dn[1] - 12.0; _tw0 = (V[0] - XM0) / -dw[0] - 11.0
LABELS = [(V[0] + dn[0] * _tn0 + 30, V[1] + dn[1] * _tn0 - 4), (V[0] + dw[0] * _tw0 + 14, V[1] + dw[1] * _tw0 - 20)]
boulders = []
for _ in range(400):
    if len(boulders) >= 30: break
    x, y = rnd.uniform(XM0 + 5, XM1 - 5), rnd.uniform(YM0 + 5, YM1 - 5)
    p = Point(x, y)
    near_foot = lower.contains(p) and wall.distance(p) < 26
    on_pl = plateau.contains(p) and wall.distance(p) > 4
    if not (near_foot or on_pl or rnd.random() < 0.25): continue
    if occupied.distance(p) < 2 or any(math.hypot(x - b[0], y - b[1]) < 6 for b in boulders): continue
    if any(math.hypot(x - lx, y - ly) < 16 for lx, ly in LABELS): continue
    boulders.append([round(x, 2), round(y, 2), round(rnd.uniform(0.9, 2.2), 2)])
# ещё валуны на юго-западе, кучками, не в подписи стрелки и не на тракте
sw_box = box(XM0 + 4, YM0 + 4, 168, -14)
for _ in range(500):
    if sum(1 for b in boulders if sw_box.contains(Point(b[0], b[1]))) >= 22: break
    x, y = rnd.uniform(XM0 + 6, 165), rnd.uniform(YM0 + 6, -16)
    p = Point(x, y)
    if not sw_box.contains(p): continue
    if occupied.distance(p) < 3 or tract_g.distance(p) < 4: continue
    if any(math.hypot(x - b[0], y - b[1]) < 5.5 for b in boulders): continue
    if any(math.hypot(x - lx, y - ly) < 18 for lx, ly in LABELS): continue
    boulders.append([round(x, 2), round(y, 2), round(rnd.uniform(1.0, 2.6), 2)])

clumps = []
for (cx, cy, n) in ((96, 52, 4), (104, -62, 4), (150, -78, 3), (296, 62, 3), (294, -76, 3),
                    (92, -36, 5), (118, -86, 4), (138, -52, 4), (86, -78, 4), (156, -32, 3),
                    (108, -48, 3)):
    for _ in range(n):
        x, y = cx + rnd.uniform(-2.4, 2.4), cy + rnd.uniform(-1.9, 1.9)
        if occupied.distance(Point(x, y)) < 3 or tract_g.distance(Point(x, y)) < 4: continue
        if any(math.hypot(x - lx, y - ly) < 16 for lx, ly in LABELS): continue
        clumps.append([round(x, 2), round(y, 2), round(rnd.uniform(1.6, 2.7), 2)])

# куртины колючки (полигоны) и пригорки / низина — только пейзаж, без новых номеров
thorn, rises, hollows = [], [], []
for (cx, cy, rx, ry, ang) in ((94, -38, 7.5, 5.5, 20), (116, -86, 6.8, 5.0, -10),
                              (138, -54, 6.5, 4.8, 40), (86, -80, 6.0, 4.6, 8)):
    g = blob(cx, cy, rx, ry, n=12, j=0.16, ang=ang)
    if g.distance(tract_g) > 4 and all(g.distance(Point(lx, ly)) > 14 for lx, ly in LABELS):
        thorn.append(ring(g))
rises = []
for (cx, cy, rx, ry, ang) in ((114, -68, 22, 15, 15), (90, -42, 16, 11, -25)):
    g = blob(cx, cy, rx, ry, n=16, j=0.10, ang=ang)
    if g.distance(tract_g) > 3:
        rises.append(ring(g))
hollows = []
g = blob(148, -80, 13, 9, n=14, j=0.12, ang=25)
if g.distance(tract_g) > 4 and g.distance(wall) > 8:
    hollows.append(ring(g))

# старая колея: брошенный след от тракта на ЮЗ, затухает, не дорога
old_key = [(128, -18), (122, -32), (114, -48), (106, -64), (98, -80), (94, -90)]
# старт чуть южнее тракта, не пересекая полосу
old_ruts = []
base = smooth(old_key, 6)
for off in (-0.7, 0.7):
    ln = LineString(base)
    o = ln.parallel_offset(off, "left", join_style=1)
    if o.geom_type == "LineString" and o.length > 8:
        old_ruts.append(C(list(o.coords)))

# ---------------- номера ----------------
def lead(m, a): return round(max(0.0, math.hypot(a[0] - m[0], a[1] - m[1]) - (R_M + 2 / S)), 1)
places = []
def add(n, name, group, m, anchor=None):
    rec = dict(n=n, name=name, group=group, markers=[[round(m[0], 2), round(m[1], 2)]])
    if anchor is not None:
        rec["anchor"] = [round(anchor[0], 2), round(anchor[1], 2)]; rec["leader_m"] = lead(m, anchor)
    else:
        rec["leader_m"] = 0.0
    places.append(rec)
add(1, "Нижняя площадка с барабаном", "places", (193.5, -6.0), (195.0, 0.9))
_m2 = (foot_x(-6) - 6.5, -6.0)
_a2 = (229.0, -9.0)   # к спуску целого каната, не на канате и не на клети
add(2, "Нить: канаты и клети", "places", _m2, _a2)
add(3, "Верхняя площадка на кромке", "places", (UP_C[0] + 13.0, 12.0), (UP_C[0] + 4.5, 5.0))
add(4, "Укрытие проводника", "places", (165.0, 40.0), (172.6, 35.0))
add(5, "Обрыв и осыпь", "traces", (foot_x(-70) - 7.0, -70.0), (foot_x(-70) + 3.0, -70.0))
add(6, "Рваные канаты", "traces", (205.0, 31.0), (211.0, 28.6))
add(7, "Упавшая клеть", "traces", (FC[0] - 10.5, FC[1] - 4.0), (FC[0] - 2.4, FC[1] - 1.0))
_z0 = wall_pt(-48, 0.92); _z1 = (top_x(-47) + 6, -45.0)
add(8, "Тропа по стене", "traces", (top_x(-57) + 8.0, -57.5), ((_z0[0] + _z1[0]) / 2, (_z0[1] + _z1[1]) / 2))
add(9, "Береговой тракт", "traces", (V[0] + dw[0] * 45, V[1] + dw[1] * 45))
add(10, "Свежие следы и тайники", "traces", (foot_x(-46) - 7.0, -46.0), (cache["c"][0] - 1.2, -39.0))
add(11, "Цистерна", "traces", (197.0, 45.0), (CIS_C[0] + 1.5, CIS_C[1] + 1.9))
add(12, "Ветреный карниз", "traces", (top_x(70) + 8.0, 70.0), (wall_pt(70, 0.80)[0], 70.0))

# ---------------- стрелки к соседям ----------------
_tn = (YM1 - V[1]) / dn[1] - 12.0
_tw = (V[0] - XM0) / -dw[0] - 11.0
_an = (V[0] + dn[0] * _tn, V[1] + dn[1] * _tn)
_aw = (V[0] + dw[0] * _tw, V[1] + dw[1] * _tw)
arrows = [
    dict(name="yamy", text="к Грибным Ямам\n~24 км", bearing_deg=B_YAMY, ang_math=90 - B_YAMY,
         at=[round(_an[0], 2), round(_an[1], 2)], label_at=[round(_an[0] + 30, 2), round(_an[1] - 4, 2)],
         note="Грибные Ямы: азимут 325,0°, 24,41 км по layout, по тракту"),
    dict(name="mys", text="к Мысу Огней\n~43 км", bearing_deg=B_MYS, ang_math=90 - B_MYS,
         at=[round(_aw[0], 2), round(_aw[1], 2)], label_at=[round(_aw[0] + 14, 2), round(_aw[1] - 20, 2)],
         note="Мыс Огней: азимут 247,0°, 43,46 км по layout, по тракту"),
]

data = dict(
    meta=dict(id="mertvaya-nit", title="Мёртвая Нить",
              subtitle="заброшенный подъёмник у кромки плато на Береговом тракте\nчерновик кампании «Пыль под Хребтом», не канон",
              extent=[XM0, XM1, YM0, YM1], seed=SEED, version="v1", scale_note="метры, север вверх",
              origin="local: вершина излома тракта V=(150; 8); layout nit (130; 140) не сдвигался; кромка 12,1 км в схеме — маркер области",
              tract_turn_deg=round(turn, 1), households=0, window_m=f"{XM1 - XM0:.0f} × {YM1 - YM0:.1f} м",
              wall_width_m=f"{min(top_x(y) - foot_x(y) for y in ys):.0f}–{max(top_x(y) - foot_x(y) for y in ys):.0f} (условно, вид сверху)"),
    color="#4e4a44",
    top_line=C(top_line), foot_line=C(foot_line), wall=ring(wall), plateau=ring(plateau.intersection(box(XM0 - 5, YM0 - 5, XM1 + 5, YM1 + 5))),
    scree=scree, tract=dict(pts=C(tract), w=TRACT_W), lane=dict(pts=C(lane), w=LANE_W), ruts=ruts,
    deck=ring(deck), drum=drum, posts=posts, up_deck=ring(up_deck), up_frame=up_frame, cables=cables,
    winch_frame=ring(winch_frame), handles=handles, blocks=blocks, stops=stops,
    cage_hang=ring(cage_hang), cage_hang_ang=-8.0, cage_fall=ring(cage_fall), cage_fall_ang=-22.0,
    cage_debris=cage_debris, torn=torn,
    roofs=[dict(kind="shelter", poly=ring(shelter), ang=12.0)], woodpile=ring(woodpile), yard=ring(yard),
    cistern=dict(c=list(CIS_C), r=2.5), paths=[C(path_sh), C(path_cis)],
    trail=C(trail_s), up_path=C(up_path), caches=[cache, cache2], steps=steps, campfire=campfire,
    ledge=ring(ledge), nests=nests, wind=wind, boulders=boulders, clumps=clumps,
    thorn=thorn, rises=rises, hollows=hollows, old_ruts=old_ruts,
    places=places, arrows=arrows,
)
OUT.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"wrote {OUT}  window {XM1-XM0:.0f}×{YM1-YM0:.1f} м  S={S:.3f} px/м  R_M={R_M:.1f}  поворот {turn:.1f}°  apex {apex}")
ms = [(p["n"], p["markers"][0]) for p in places]
for i in range(len(ms)):
    for j in range(i + 1, len(ms)):
        d = math.dist(ms[i][1], ms[j][1])
        if d < 66 / S: print(f"  !! близко №{ms[i][0]}–№{ms[j][0]}: {d:.1f} м")
for p in places:
    print(f"  {p['n']:2d} {p['name']:32s} {p['markers'][0]}  выноска {p['leader_m']} м")
