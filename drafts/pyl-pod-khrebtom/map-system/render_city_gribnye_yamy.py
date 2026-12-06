#!/usr/bin/env python3
"""Карта Грибных Ям (черновик, не канон).
Данные: cities/gribnye-yamy-city.json (метры, x — восток, y — север; оси как в layout, без поворота).
Выход: city-art/gribnye-yamy.png (высота 1332), gribnye-yamy-full.jpg (q90), gribnye-yamy-preview.jpg;
       overlap-check/report-city-gribnye-yamy.txt
  python render_city_gribnye_yamy.py [--audit]
Не меняет другие render_city_*.py, build_layout.py и layout.json.
"""
import json, math, os, sys, random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MPoly, Circle, Rectangle, FancyBboxPatch, Ellipse, FancyArrowPatch, PathPatch
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.font_manager import FontProperties
from matplotlib.path import Path as MPath
import matplotlib.patheffects as pe
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, distance_transform_edt
from shapely.geometry import Polygon, LineString, Point, box, MultiPolygon, MultiLineString, LinearRing
from shapely.ops import unary_union, nearest_points, split as shp_split
from shapely import affinity

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import overlap_check as OC

G = "/usr/share/fonts/truetype/sand-box/google/"
F_TITLE = G + "Cormorant SC/CormorantSC-Bold.ttf"
F_B = G + "Philosopher/Philosopher-Bold.ttf"
F_BI = G + "Philosopher/Philosopher-BoldItalic.ttf"
F_I = G + "Philosopher/Philosopher-Italic.ttf"
F_R = G + "Philosopher/Philosopher-Regular.ttf"
F_CAPS = G + "Alegreya SC/AlegreyaSC-Bold.ttf"
def FP(f, px): return FontProperties(fname=f, size=px * 0.72)
_pf = {}
def measure(t, f, px):
    k = (f, px)
    if k not in _pf: _pf[k] = ImageFont.truetype(f, px)
    ws, hs = [], []
    for line in t.split("\n"):
        b = _pf[k].getbbox(line or " ")
        ws.append(b[2] - b[0]); hs.append(px * 1.18)
    return max(ws), sum(hs)

D = json.load(open(os.path.join(HERE, "cities", "gribnye-yamy-city.json")))
XM0, XM1, YM0, YM1 = D["meta"]["extent"]
M = 96
H = 1332
MH = H - 2 * M
S = MH / (YM1 - YM0)          # px на метр; высота полотна строго 1332
LEG_W = 1120
MW = int(round((XM1 - XM0) * S))
W = M + MW + 44 + LEG_W + M
MAP_RECT = (M, M, M + MW, M + MH)
def P(x, y): return (M + (x - XM0) * S, M + (y - YM0) * S)
def PP(pts): return [P(x, y) for x, y in pts]
INK = "#2a1a0c"
COL = D.get("color") or "#6b4524"
rnd = random.Random(21)
R_NUM = 28
map_box = box(XM0, YM0, XM1, YM1)

def _rotbox(cx, cy, w, h, ang):
    g = box(-w / 2, -h / 2, w / 2, h / 2)
    return affinity.translate(affinity.rotate(g, ang, origin=(0, 0)), cx, cy)

def catmull_rom_line(pts, n_per_seg=28, alpha=0.5):
    arr = [np.asarray(p, dtype=float) for p in pts]
    if len(arr) < 3:
        return LineString([(float(p[0]), float(p[1])) for p in arr])
    ext = [arr[0]] + arr + [arr[-1]]
    out = []
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
        def t_next(t, pa, pb):
            d = max(float(np.linalg.norm(pb - pa)), 1e-6)
            return t + d ** alpha
        t0 = 0.0
        t1 = t_next(t0, p0, p1)
        t2 = t_next(t1, p1, p2)
        t3 = t_next(t2, p2, p3)
        if abs(t2 - t1) < 1e-9 or abs(t2 - t0) < 1e-9 or abs(t3 - t1) < 1e-9:
            continue
        for t in np.linspace(t1, t2, n_per_seg, endpoint=False):
            A1 = p0 * (t1 - t) / (t1 - t0) + p1 * (t - t0) / (t1 - t0)
            A2 = p1 * (t2 - t) / (t2 - t1) + p2 * (t - t1) / (t2 - t1)
            A3 = p2 * (t3 - t) / (t3 - t2) + p3 * (t - t2) / (t3 - t2)
            B1 = A1 * (t2 - t) / (t2 - t0) + A2 * (t - t0) / (t2 - t0)
            B2 = A2 * (t3 - t) / (t3 - t1) + A3 * (t - t1) / (t3 - t1)
            C = B1 * (t2 - t) / (t2 - t1) + B2 * (t - t1) / (t2 - t1)
            out.append((float(C[0]), float(C[1])))
    out.append((float(arr[-1][0]), float(arr[-1][1])))
    return LineString(out)

def as_polys(g):
    if g is None or g.is_empty:
        return []
    if g.geom_type == "Polygon":
        return [g]
    if hasattr(g, "geoms"):
        return [q for q in g.geoms if q.geom_type == "Polygon" and q.area > 0.4]
    return []

def as_lines(g):
    if g is None or g.is_empty:
        return []
    if g.geom_type == "LineString":
        return [g]
    if g.geom_type == "MultiLineString":
        return list(g.geoms)
    if g.geom_type == "Polygon":
        return [LineString(g.exterior.coords)]
    if hasattr(g, "geoms"):
        out = []
        for q in g.geoms:
            out += as_lines(q)
        return out
    return []

def load_poly(pts):
    if not pts:
        return Polygon()
    g = Polygon(pts).buffer(0)
    if g.geom_type == "MultiPolygon":
        g = max(g.geoms, key=lambda q: q.area)
    return g

# --- data
tract_ln = catmull_rom_line(D["tract"]["pts"]).intersection(map_box.buffer(20))
if tract_ln.is_empty:
    tract_ln = LineString(D["tract"]["pts"])
TRACT_W = float(D["tract"].get("w") or 8)
tract_g = tract_ln.buffer(TRACT_W / 2, cap_style=2, join_style=2).intersection(map_box)

field_roads_ln = []
for r in D.get("field_roads") or []:
    ln = catmull_rom_line(r["pts"])
    field_roads_ln.append((r, ln))

fields = []
for f in D.get("fields") or []:
    g = load_poly(f["poly"]).intersection(map_box).buffer(0)
    if not g.is_empty:
        fields.append((f["kind"], g, float(f.get("angle") if f.get("angle") is not None else 0),
                       int(f.get("color") or 0), bool(f.get("hatch"))))
plazas = [load_poly(pl).intersection(map_box).buffer(0) for pl in (D.get("plazas") or [])]
pasture_shrubs = D.get("pasture_shrubs") or []
mezh_shrubs = D.get("mezh_shrubs") or []
cattle_paths = D.get("cattle_paths") or []

pasture = load_poly(D.get("pasture") or []).intersection(map_box).buffer(0)
pond = load_poly(D.get("pond") or []).intersection(map_box).buffer(0)
okolina = load_poly((D.get("okolina") or {}).get("pts") or []).buffer(0)
gates = (D.get("okolina") or {}).get("gates") or []
yards = D.get("yards") or []
yard_g = [load_poly(y["poly"]) for y in yards]
garden_g = [load_poly(g["poly"] if isinstance(g, dict) else g) for g in (D.get("gardens") or [])]
if not garden_g:
    garden_g = [load_poly(y["garden"]) for y in yards if y.get("garden")]
house_g = [load_poly(y["house"]) for y in yards]
shed_g = [load_poly(y["shed"]) for y in yards if y.get("shed")]

# колодцы, оказавшиеся под корпусом, выносим к улице — иначе значок не читается
_wells_raw = D.get("wells") or []
wells = []
for w in _wells_raw:
    if isinstance(w, dict):
        wells.append(tuple(w.get("c") or w.get("at") or (0, 0)))
    else:
        wells.append(tuple(w))
_roofs0 = unary_union([g for g in house_g + shed_g if g is not None and not g.is_empty])
def _nudge_well(wx, wy):
    p = Point(wx, wy)
    if p.distance(_roofs0) >= 3.0:
        return (wx, wy)
    s = tract_ln.project(p)
    tp = tract_ln.interpolate(s)
    vx, vy = tp.x - wx, tp.y - wy
    L = math.hypot(vx, vy) or 1
    for dist in [1.5 * i for i in range(1, 20)]:
        q = Point(wx + vx / L * dist, wy + vy / L * dist)
        if q.distance(_roofs0) >= 3.2 and map_box.contains(q):
            return (q.x, q.y)
    return (wx, wy)
wells = [_nudge_well(wx, wy) for wx, wy in wells]
well_keep = [Point(wx, wy).buffer(3.2) for wx, wy in wells]

def enlarge_in_plot(bldg, yard, others=None, factor=1.42, margin=1.0):
    """Масштаб ~1.3–1.5×, чуть вытянуть по длинной оси (чтобы читался фронтон).
    Если корпус стоит на меже, сдвигаем его в глубь двора. Дворы не трогаем."""
    if bldg is None or bldg.is_empty or yard is None or yard.is_empty:
        return bldg
    inner = yard.buffer(-margin)
    if inner.is_empty:
        inner = yard.buffer(-0.4)
    if inner.is_empty:
        inner = yard
    c = bldg.centroid
    rr = bldg.minimum_rotated_rectangle
    if rr.geom_type != "Polygon":
        ang = 0.0
    else:
        coords = list(rr.exterior.coords)
        e1 = math.dist(coords[0], coords[1]); e2 = math.dist(coords[1], coords[2])
        if e1 >= e2:
            ang = math.atan2(coords[1][1] - coords[0][1], coords[1][0] - coords[0][0])
        else:
            ang = math.atan2(coords[2][1] - coords[1][1], coords[2][0] - coords[1][0])

    def collide(g):
        if others:
            for o in others:
                if o is not None and not o.is_empty and g.intersects(o.buffer(0.7)):
                    return True
        return False

    def make(fu, f_long=1.0, f_short=1.0):
        g = affinity.scale(bldg, fu, fu, origin=c)
        if abs(f_long - 1) > 1e-3 or abs(f_short - 1) > 1e-3:
            g = affinity.rotate(g, -math.degrees(ang), origin=c)
            g = affinity.scale(g, f_long, f_short, origin=c)
            g = affinity.rotate(g, math.degrees(ang), origin=c)
        return g

    def nest(g):
        if g is None or g.is_empty:
            return None
        yc = inner.centroid
        gx, gy = g.centroid.x, g.centroid.y
        vx, vy = yc.x - gx, yc.y - gy
        L = math.hypot(vx, vy) or 1
        # включая нулевой сдвиг (если и так внутри)
        ux, uy = vx / L, vy / L
        px, py = -uy, ux
        for dist in [0.0] + [0.6 * i for i in range(1, 28)]:
            for lat in (0, 1.2, -1.2, 2.4, -2.4, 3.6, -3.6, 5.0, -5.0, 7.0, -7.0):
                g2 = affinity.translate(g, ux * dist + px * lat, uy * dist + py * lat)
                if inner.contains(g2) and not collide(g2):
                    return g2
        return None

    attempts = [
        (1.40, 1.12, 0.97),  # линейный ~1.46
        (1.38, 1.10, 0.98),
        (1.36, 1.08, 1.00),
        (1.34, 1.06, 1.00),
        (1.32, 1.04, 1.00),
        (1.30, 1.00, 1.00),
        (1.26, 1.00, 1.00),
        (1.22, 1.00, 1.00),
        (1.18, 1.00, 1.00),
        (1.12, 1.00, 1.00),
        (1.08, 1.00, 1.00),
    ]
    best_std, best_s = None, 0.0
    for fu, fl, fs in attempts:
        placed = nest(make(fu, fl, fs))
        if placed is not None:
            s = (placed.area / max(bldg.area, 1e-6)) ** 0.5
            if s >= 1.28:
                return placed
            if s > best_s:
                best_std, best_s = placed, s
    # узкий двор: выровнять корпус по длинной оси участка и вытянуть вдоль,
    # если обычное увеличение дало меньше ~1,28×
    yrr = yard.minimum_rotated_rectangle
    if yrr.geom_type == "Polygon":
        yc = list(yrr.exterior.coords)
        ye1 = math.dist(yc[0], yc[1]); ye2 = math.dist(yc[1], yc[2])
        if ye1 >= ye2:
            yang = math.atan2(yc[1][1] - yc[0][1], yc[1][0] - yc[0][0])
            ylen, ywid = ye1, ye2
        else:
            yang = math.atan2(yc[2][1] - yc[1][1], yc[2][0] - yc[1][0])
            ylen, ywid = ye2, ye1
        # текущие размеры дома
        brr = bldg.minimum_rotated_rectangle
        if brr.geom_type == "Polygon":
            bc = list(brr.exterior.coords)
            be1 = math.dist(bc[0], bc[1]); be2 = math.dist(bc[1], bc[2])
            blen, bwid = (be1, be2) if be1 >= be2 else (be2, be1)
            tight = yard.buffer(-0.7)
            if tight.is_empty:
                tight = inner
            # повернуть к оси двора, затем масштабировать
            rot = affinity.rotate(bldg, math.degrees(yang) - math.degrees(ang), origin=c)
            max_short = max(0.9, (ywid - 1.6) / max(bwid, 0.1))
            max_long = max(0.9, (ylen - 2.0) / max(blen, 0.1))
            for flong, fshort in (
                (min(1.50, max_long), min(1.35, max_short)),
                (min(1.42, max_long), min(1.28, max_short)),
                (min(1.35, max_long), min(1.22, max_short)),
                (min(1.30, max_long), min(1.15, max_short)),
                (min(1.26, max_long), min(1.10, max_short)),
            ):
                if flong < 1.18 and fshort < 1.12:
                    continue
                g = affinity.rotate(rot, -math.degrees(yang), origin=c)
                g = affinity.scale(g, flong, fshort, origin=c)
                g = affinity.rotate(g, math.degrees(yang), origin=c)
                placed = nest(g)
                # nest uses inner (margin 1.0); for narrow yard also try tight
                if placed is None:
                    old_inner, inner_backup = None, inner
                    # temporarily try tighter nest by local search
                    yc2 = tight.centroid
                    gx, gy = g.centroid.x, g.centroid.y
                    vx, vy = yc2.x - gx, yc2.y - gy
                    L = math.hypot(vx, vy) or 1
                    ux, uy = vx / L, vy / L
                    px, py = -uy, ux
                    for dist in [0.0] + [0.5 * i for i in range(1, 30)]:
                        for lat in (0, 1.0, -1.0, 2.0, -2.0, 3.5, -3.5, 5.0, -5.0):
                            g2 = affinity.translate(g, ux * dist + px * lat, uy * dist + py * lat)
                            if tight.contains(g2) and not collide(g2):
                                placed = g2
                                break
                        if placed is not None:
                            break
                if placed is not None:
                    return placed
    # хотя бы лучшее из обычных попыток или затянуть исходный корпус внутрь межи
    return best_std or nest(bldg) or bldg

_new_houses = []
for g, yg in zip(house_g, yard_g):
    _new_houses.append(enlarge_in_plot(g, yg, others=well_keep))
for _pass in range(4):
    bumped = False
    for i in range(len(_new_houses)):
        for j in range(i + 1, len(_new_houses)):
            a, b = _new_houses[i], _new_houses[j]
            if a is None or b is None or a.is_empty or b.is_empty:
                continue
            if a.intersects(b.buffer(0.6)):
                _new_houses[i] = enlarge_in_plot(house_g[i], yard_g[i], others=[_new_houses[j]] + well_keep, factor=1.25)
                _new_houses[j] = enlarge_in_plot(house_g[j], yard_g[j], others=[_new_houses[i]] + well_keep, factor=1.25)
                bumped = True
    if not bumped:
        break
house_g = _new_houses
_new_sheds, _si = [], 0
for yi, y in enumerate(yards):
    if not y.get("shed"):
        continue
    others = [house_g[yi]] + _new_sheds + well_keep
    _new_sheds.append(enlarge_in_plot(shed_g[_si], yard_g[yi], others=others, factor=1.38))
    _si += 1
shed_g = _new_sheds

extra_yards = D.get("extra_yards") or []
extra_yard_g = [load_poly(y["poly"]) for y in extra_yards]
extra_shed_g = [load_poly(y["shed"]) for y in extra_yards if y.get("shed")]
shed_g = list(shed_g) + [g for g in extra_shed_g if g is not None and not g.is_empty]

_lms_raw = D.get("landmarks") or []
lms = []
if isinstance(_lms_raw, dict):
    for k, v in _lms_raw.items():
        if k == "plaza":
            continue
        rec = dict(v) if isinstance(v, dict) else {"poly": v}
        rec["kind"] = k
        lms.append(rec)
    if "plaza" in _lms_raw and _lms_raw["plaza"].get("poly"):
        plazas = [load_poly(_lms_raw["plaza"]["poly"]).intersection(map_box).buffer(0)]
else:
    lms = list(_lms_raw)
lm_g = []
for l in lms:
    if l.get("poly"):
        lm_g.append((l, load_poly(l["poly"])))
    elif l.get("kind") == "mill" and l.get("c"):
        lm_g.append((l, Point(*l["c"]).buffer(l.get("r") or 5)))

cattle = [load_poly(p["poly"] if isinstance(p, dict) else p)
          for p in (D.get("cattle_pens") or D.get("cattle_yards") or [])]
sheep = D.get("sheepfold") or {}
sheep_g = load_poly(sheep.get("poly") or [])
sheep_in = load_poly(sheep.get("inner") or [])
pig_g = load_poly(D.get("pigsty") or [])
gumna = [(g["kind"], load_poly(g["poly"])) for g in D.get("gumna") or []]
barns = [(g["kind"], load_poly(g["poly"])) for g in D.get("barns") or []]
berry = load_poly(D.get("berry") or [])
apiary = D.get("apiary") or []
cemetery = D.get("cemetery") or {}
cem_g = load_poly(cemetery.get("poly") or [])
knoll = D.get("knoll") or {}

# Yamy-specific layers (empty on other JSONs)
pits = D.get("pits") or []
pit_fields = [load_poly(f["poly"]).intersection(map_box).buffer(0) for f in (D.get("pit_fields") or [])]
old_pits = D.get("old_pits") or []
ravine = load_poly((D.get("ravine") or {}).get("poly") or []).intersection(map_box).buffer(0)
spring = D.get("spring") or {}
compost_g = [load_poly(c["poly"]) for c in (D.get("compost") or [])]
cellars = D.get("cellars") or []
woodpiles = D.get("woodpiles") or []
yard_dryers = D.get("yard_dryers") or []
extra_vents = D.get("extra_vents") or []
copse_g = [load_poly(c["poly"]) for c in (D.get("copse") or [])]
garden_patches_g = [load_poly(g["poly"]) for g in (D.get("garden_patches") or [])]
garden_g = list(garden_g) + garden_patches_g
paths = D.get("paths") or []
distant_old = D.get("distant_old") or []
old_pits = list(old_pits) + list(distant_old)
pit_mouths_g = [load_poly(r.get("poly") or []).buffer(0) for r in pits]
pit_roofs_g = [load_poly(r["roof"]).buffer(0) for r in pits if r.get("roof")]
paddock = load_poly((D.get("paddock") or {}).get("poly") or []).intersection(map_box).buffer(0)
if (paddock is not None) and (not paddock.is_empty) and (pasture is None or pasture.is_empty):
    pasture = paddock


build_u = unary_union([g for g in house_g + shed_g + [gg for _, gg in lm_g] if g is not None and not g.is_empty])
land = map_box  # inland village, no sea

def ridge_of(g):
    rr = g.minimum_rotated_rectangle
    if rr.geom_type != "Polygon":
        return None
    c = list(rr.exterior.coords)
    e1 = math.dist(c[0], c[1]); e2 = math.dist(c[1], c[2])
    if e1 >= e2:
        return ((c[1][0] + c[2][0]) / 2, (c[1][1] + c[2][1]) / 2), ((c[3][0] + c[0][0]) / 2, (c[3][1] + c[0][1]) / 2)
    return ((c[0][0] + c[1][0]) / 2, (c[0][1] + c[1][1]) / 2), ((c[2][0] + c[3][0]) / 2, (c[2][1] + c[3][1]) / 2)

def halo(c="#f6ecd0", w=7):
    return [pe.withStroke(linewidth=w, foreground=c)]

def text_box(cx, cy, t, f, px, pad=4):
    w, h = measure(t, f, px)
    return (cx - w / 2 - pad, cy - h / 2 - pad, cx + w / 2 + pad, cy + h / 2 + pad)

def draw_poly(ax, pts, **kw):
    ax.add_patch(MPoly(pts, closed=True, **kw))

def draw_ze(ax, x, y, px, color="#2a1608", z=33):
    """Кириллическая З тем же шрифтом, весом и размером, что С/В/Ю — как на Щели и маяке."""
    ax.text(x, y, "З", fontproperties=FP(F_B, px), color=color,
            ha="center", va="center", zorder=z, path_effects=halo("#f6ecd0", 7))

def arrow_glyph(ax, x, y, ang, col="#3a2410", L=90, tail=1.35):
    a = math.radians(ang); dx, dy = math.cos(a), math.sin(a); nx, ny = -dy, dx
    tip = (x, y); base = (x - dx * L, y - dy * L)
    pts = [tip, (base[0] + nx * 26, base[1] + ny * 26), (x - dx * L * 0.72, y - dy * L * 0.72), (base[0] - nx * 26, base[1] - ny * 26)]
    ax.add_patch(MPoly(pts, closed=True, fc="#f3e3bd", ec=col, lw=2.6, zorder=40))
    ax.plot([x - dx * L * 0.72, x - dx * L * tail], [y - dy * L * 0.72, y - dy * L * tail],
            color=col, lw=3, zorder=39, ls=(0, (6, 4)))

def raster_base():
    """Приглушённый серо-зелёный пергамент, чуть сырее и темнее к западу (к ямам)."""
    rs = np.random.RandomState(11)
    img = np.zeros((H, W, 3), np.float32)
    par = np.array([236, 222, 186], np.float32)
    n = gaussian_filter(rs.randn((H + 7)//4, (W + 7)//4), 6); n = np.kron(n, np.ones((4, 4)))[:H, :W]
    n2 = gaussian_filter(rs.randn((H + 3)//2, (W + 3)//2), 1.2); n2 = np.kron(n2, np.ones((2, 2)))[:H, :W]
    img[:] = par
    img += (n * 90 + n2 * 10)[..., None] * np.array([1.0, 0.9, 0.7])
    def toimg(pts): return [(x_, H - y_) for x_, y_ in pts]
    def fill_g(draw, g, fill=255):
        if g is None or g.is_empty:
            return
        for q in as_polys(g):
            draw.polygon(toimg(PP(list(q.exterior.coords))), fill=fill)
    mk = Image.new("L", (W, H), 0); d = ImageDraw.Draw(mk)
    fill_g(d, map_box)
    landm = np.asarray(mk, np.float32) / 255.0
    # muted shade-green land
    east = np.linspace(0, 1, W)[None, :].repeat(H, 0)
    # only inside the map window
    mx0, my0, mx1, my1 = MAP_RECT
    # rows in image: y_img = H - y_ax, map y at top is YM1
    shade = np.array([168, 166, 140], np.float32)
    sun = np.array([186, 182, 150], np.float32)
    # darker to the east (right on the map)
    t = np.zeros((H, W), np.float32)
    for iy in range(H):
        pass
    # vectorized: x_ax = pixel x, map-x increases with x
    xs = np.arange(W, dtype=np.float32)
    t = np.clip((xs - mx0) / max(1, (mx1 - mx0)), 0, 1)
    landc = sun[None, None, :] * (1 - t[None, :, None] * 0.55) + shade[None, None, :] * (t[None, :, None] * 0.55)
    # fix broadcast: t is (W,), want (H,W,1)
    t2 = t[None, :, None]
    landc = sun * (1 - t2 * 0.50) + shade * (t2 * 0.50)
    landc = np.broadcast_to(landc, (H, W, 3)).copy() if landc.shape[0]==1 else landc
    if landc.shape[0] == 1:
        landc = np.repeat(landc, H, 0)
    landc = landc + (n * 36 + n2 * 10)[..., None] * np.array([0.9, 0.95, 0.7])
    win = np.zeros((H, W), np.float32)
    win[H - my1: H - my0, mx0:mx1] = 1.0  # careful with y flip
    # MAP_RECT y: my0 is bottom of map in axes (small y), my1 top (large y)
    # image row 0 is top (y_ax = H). So axes y=my1 → row H-my1, axes y=my0 → row H-my0
    win = np.zeros((H, W), np.float32)
    r0 = int(round(H - my1)); r1 = int(round(H - my0))
    c0, c1 = int(mx0), int(mx1)
    r0 = max(0, r0); r1 = min(H, r1); c0 = max(0, c0); c1 = min(W, c1)
    win[r0:r1, c0:c1] = 1.0
    win = gaussian_filter(win, 0.6)[..., None]
    img = img * (1 - win) + landc * win
    return np.clip(img, 0, 255).astype(np.uint8)

def num_positions(reserved_geoms, items):
    reserved_geoms = list(reserved_geoms)
    ok_map = map_box.buffer(-R_NUM / S - 4)
    def _in(poly, p):
        return (poly is not None) and (not poly.is_empty) and poly.contains(p)
    for it in range(350):
        moved = False
        for a in items:
            fx = fy = 0.0
            for b in items:
                if a is b: continue
                dx, dy = a["x"] - b["x"], a["y"] - b["y"]; d = math.hypot(dx, dy)
                need = 2 * (R_NUM / S) + 6
                if d < need:
                    if d < 1e-6: dx, dy, d = 1.0, 0.3, 1.04
                    f = (need - d) / 2 + 0.4
                    fx += dx / d * f; fy += dy / d * f
            cg = Point(a["x"], a["y"]).buffer(R_NUM / S + 1.6)
            for g in reserved_geoms:
                if g is None or g.is_empty:
                    continue
                if cg.intersects(g):
                    pnow = Point(a["x"], a["y"])
                    if g.contains(pnow) or g.buffer(0.2).contains(pnow):
                        vx, vy = a["x"] - g.centroid.x, a["y"] - g.centroid.y
                        vd = math.hypot(vx, vy) or 1
                        fx += vx / vd * 9; fy += vy / vd * 9
                    else:
                        try:
                            nb = nearest_points(g, pnow)[0]
                        except Exception:
                            nb = g.centroid
                        vx, vy = a["x"] - nb.x, a["y"] - nb.y; vd = math.hypot(vx, vy) or 1
                        fx += vx / vd * 8; fy += vy / vd * 8
            if not _in(ok_map, Point(a["x"], a["y"])):
                nb = nearest_points(ok_map if not ok_map.is_empty else map_box, Point(a["x"], a["y"]))[0]
                fx += (nb.x - a["x"]) + 1.5; fy += (nb.y - a["y"])
            fx += (a["tx"] - a["x"]) * 0.14; fy += (a["ty"] - a["y"]) * 0.14
            if abs(fx) + abs(fy) > 0.3:
                a["x"] += max(-7, min(7, fx)); a["y"] += max(-7, min(7, fy)); moved = True
        if not moved:
            break
    return items

def render(do_audit=False):
    dpi = 100
    fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi, facecolor="#ece0c0")
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    base = raster_base()
    ax.imshow(base, extent=(0, W, 0, H), origin="upper", zorder=0, interpolation="bilinear")
    clip = Rectangle((MAP_RECT[0], MAP_RECT[1]), MW, MH, transform=ax.transData)
    def clipit(a):
        a.set_clip_path(clip); return a
    def add_g(g, fc, ec, lw, z, alpha=1.0):
        if g is None or g.is_empty:
            return
        for q in as_polys(g):
            patch = MPoly(PP(list(q.exterior.coords)), closed=True, fc=fc, ec=ec, lw=lw,
                          alpha=alpha, zorder=z)
            clipit(ax.add_patch(patch))
            for ring in q.interiors:
                hole = MPoly(PP(list(ring.coords)), closed=True, fc="none", ec=ec, lw=max(0.4, lw*0.7), zorder=z+0.01)
                clipit(ax.add_patch(hole))
    def clip_line(line):
        line.set_clip_path(clip); line.set_clip_on(True)
    def draw_roof(ax, g, dark="#5c4e44", light="#7a6a5c", ridge="#2a1e14", edge="#2a1e14", z=5.45, shadow=True):
        if g is None or g.is_empty or g.geom_type != "Polygon":
            return
        if shadow:
            draw_poly(ax, PP(affinity.translate(g, 2.0, -1.8).exterior.coords), fc="#2b1a0c", ec="none", alpha=.25, zorder=z-0.03)
        rb = ridge_of(g)
        split_ok = False
        if rb:
            (x1, y1), (x2, y2) = rb
            vx, vy = x2 - x1, y2 - y1
            L = math.hypot(vx, vy) or 1
            ux, uy = vx / L, vy / L
            cutter = LineString([(x1 - ux * 40, y1 - uy * 40), (x2 + ux * 40, y2 + uy * 40)])
            try:
                parts = shp_split(g, cutter)
                polys = [q for q in (parts.geoms if hasattr(parts, "geoms") else [parts])
                         if q.geom_type == "Polygon" and q.area > 0.3]
                if len(polys) >= 2:
                    polys = sorted(polys, key=lambda q: q.area, reverse=True)
                    draw_poly(ax, PP(list(polys[0].exterior.coords)), fc=dark, ec=edge, lw=1.1, zorder=z)
                    draw_poly(ax, PP(list(polys[1].exterior.coords)), fc=light, ec=edge, lw=1.1, zorder=z)
                    split_ok = True
            except Exception:
                split_ok = False
        if not split_ok:
            draw_poly(ax, PP(list(g.exterior.coords)), fc=dark, ec=edge, lw=1.1, zorder=z)
        if rb:
            ax.plot(*zip(P(*rb[0]), P(*rb[1])), color=ridge, lw=1.7, zorder=z + 0.06)

    def stroke_line(ln, color, lw, z, ls=None, cap="butt"):
        for q in as_lines(ln.intersection(map_box) if hasattr(ln, "intersection") else ln):
            if q.length < 1:
                continue
            kw = dict(color=color, lw=lw, zorder=z, solid_capstyle=cap, solid_joinstyle="round")
            if ls is not None:
                kw["ls"] = ls
            line, = ax.plot(*zip(*PP(list(q.coords))), **kw)
            clip_line(line)

    def stroke_ring(g, color, lw, z, dashes=None):
        for q in as_polys(g):
            stroke_line(LineString(q.exterior.coords), color, lw, z, ls=dashes)
            for r in q.interiors:
                stroke_line(LineString(r.coords), color, lw, z, ls=dashes)

    # knoll from irregular rings (fallback: ellipse)
    knoll_rings_g = [load_poly(r) for r in (knoll.get("rings") or [])]
    knoll_g = knoll_rings_g[0] if knoll_rings_g else Polygon()
    if knoll_g.is_empty and knoll.get("center"):
        kx, ky = knoll["center"]
        knoll_g = Point(kx, ky).buffer(70)

    # clip grain/fallow off knoll, village, farmyards (no fields under barns/cattle)
    clip_off = [knoll_g.buffer(2) if not knoll_g.is_empty else None,
                okolina.buffer(2) if not okolina.is_empty else None]
    clip_off += list(cattle)
    clip_off += [g for _, g in barns]
    clip_off += [g for _, g in gumna]
    clip_u = unary_union([g for g in clip_off if g is not None and not g.is_empty])
    if not clip_u.is_empty:
        nf = []
        for item in fields:
            kind, g, ang, col, hatch = item
            g2 = g.difference(clip_u).buffer(0)
            if g2 is not None and not g2.is_empty:
                nf.append((kind, g2, ang, col, hatch))
        fields[:] = nf

    # живая земля на всём листе (не гладкий оливковый «вырез» вокруг околицы)
    pasture_draw = pasture
    add_g(map_box, "#c6c6a6", "none", 0, 1.08)
    # мягкие неровные пятна травы, без «горошка»
    rs_e = random.Random(11)
    GRASS_COLS = ["#cdcdaa", "#bec2a0", "#c4c0a4", "#c8c4a8", "#bab89a"]
    for _ in range(36):
        x = rs_e.uniform(XM0, XM1); y = rs_e.uniform(YM0, YM1)
        rx, ry = rs_e.uniform(20, 48), rs_e.uniform(16, 36)
        pts = []
        n = rs_e.randint(7, 11)
        for i in range(n):
            a = 2 * math.pi * i / n
            k = 1 + rs_e.uniform(-0.42, 0.42)
            pts.append((x + math.cos(a) * rx * k, y + math.sin(a) * ry * k))
        blob = Polygon(pts).buffer(3).buffer(-3).intersection(map_box)
        add_g(blob, rs_e.choice(GRASS_COLS), "none", 0, 1.09, alpha=0.32)

    # --- pasture: grass, shrubs, cattle trails — not a flat empty contour
    if not pasture_draw.is_empty:
        add_g(pasture_draw, "#a8aa86", "#8a8c6e", 0.55, 1.2)
        minx, miny, maxx, maxy = pasture_draw.bounds
        rs = random.Random(17)
        for _ in range(12):
            x, y = rs.uniform(minx, maxx), rs.uniform(miny, maxy)
            if pasture_draw.contains(Point(x, y)):
                blob = Point(x, y).buffer(rs.uniform(8, 16)).intersection(pasture_draw)
                add_g(blob, "#b2b490" if rs.random() < 0.5 else "#9ea280", "none", 0, 1.21)
        tufts = []
        for _ in range(int(pasture_draw.area / 18)):
            x, y = rs.uniform(minx, maxx), rs.uniform(miny, maxy)
            if pasture_draw.contains(Point(x, y)):
                a = math.radians(rs.uniform(-70, 70) + 90)
                L = rs.uniform(1.8, 3.4)
                tufts.append([P(x, y), P(x + L*math.cos(a)*0.3, y + L*math.sin(a))])
        if tufts:
            lc = LineCollection(tufts, colors="#7a7c64", linewidths=0.55, alpha=0.45, zorder=1.22)
            clipit(ax.add_collection(lc))
        for sh in pasture_shrubs:
            c, r = sh.get("c"), float(sh.get("r") or 2) * 1.15
            if c and pasture_draw.contains(Point(*c)):
                blob = Point(*c).buffer(r)
                add_g(blob, "#6e7258", "#4a4e3a", 0.4, 1.25)
                add_g(Point(c[0]+r*0.2, c[1]+r*0.15).buffer(r*0.5), "#8a8e70", "none", 0, 1.26)
        for pts in cattle_paths:
            if len(pts) < 2:
                continue
            ln = catmull_rom_line(pts).intersection(pasture_draw)
            for q in as_lines(ln):
                if q.length > 4:
                    stroke_line(q, "#c4b894", 3.4, 1.23, cap="round")
                    stroke_line(q, "#a89468", 1.3, 1.24, cap="round")

    # --- fields: muted quilt of organic plots, calm background for the village
    GRAIN_COLS = ["#e0d4b4", "#c6bba0", "#d8c8a4", "#c8c2a8", "#d4ccb4", "#c4b494"]
    FALLOW_COLS = ["#d2b490", "#c8a882", "#d6bc98"]
    hatch_segs = []
    for kind, g, fang, col, hatch in fields:
        for q in as_polys(g):
            if kind == "grain":
                fc = GRAIN_COLS[col % len(GRAIN_COLS)]
                add_g(q, fc, "none", 0, 1.3)
                if hatch:
                    rr = q.minimum_rotated_rectangle
                    if rr.geom_type == "Polygon":
                        cc = list(rr.exterior.coords)
                        e1 = math.dist(cc[0], cc[1]); e2 = math.dist(cc[1], cc[2])
                        if e1 >= e2:
                            ang = math.atan2(cc[1][1]-cc[0][1], cc[1][0]-cc[0][0])
                        else:
                            ang = math.atan2(cc[2][1]-cc[1][1], cc[2][0]-cc[1][0])
                    else:
                        ang = math.radians(fang or 0)
                    dx, dy = math.cos(ang), math.sin(ang)
                    nx, ny = -dy, dx
                    minx, miny, maxx, maxy = q.bounds
                    span = math.hypot(maxx-minx, maxy-miny) + 40
                    cx, cy = (minx+maxx)/2, (miny+maxy)/2
                    spacing = 14.0
                    n = int(span / spacing) + 2
                    for i in range(-n, n+1):
                        ox, oy = nx * i * spacing, ny * i * spacing
                        aa = (cx + ox - dx*span, cy + oy - dy*span)
                        bb = (cx + ox + dx*span, cy + oy + dy*span)
                        ln = LineString([aa, bb]).intersection(q)
                        for s in as_lines(ln):
                            if s.length > 6:
                                hatch_segs.append([P(*s.coords[0]), P(*s.coords[-1])])
            else:
                fc = FALLOW_COLS[col % len(FALLOW_COLS)]
                add_g(q, fc, "none", 0, 1.32)
    for kind, g, fang, col, hatch in fields:
        stroke_ring(g, "#5a5040", 0.85, 1.46)
    if hatch_segs:
        lc = LineCollection(hatch_segs, colors="#9a8e70", linewidths=0.4,
                            alpha=0.28, zorder=1.42, linestyles=(0, (3, 5)))
        clipit(ax.add_collection(lc))
    # кусты / деревца — неровные кроны, не кружки
    def _shrub_poly(cx, cy, r, seed):
        rr = random.Random(int(abs(cx * 13 + cy * 7 + seed)) % 10**9)
        pts = []
        n = 7
        for i in range(n):
            a = 2 * math.pi * i / n
            k = 1 + rr.uniform(-0.35, 0.35)
            pts.append((cx + math.cos(a) * r * k, cy + math.sin(a) * r * k * 0.85))
        g = Polygon(pts).buffer(0.4)
        if g.geom_type == "MultiPolygon":
            g = max(g.geoms, key=lambda q: q.area)
        return g
    for si, sh in enumerate(mezh_shrubs):
        c, r = sh.get("c"), float(sh.get("r") or 2)
        if not c or not map_box.contains(Point(*c)):
            continue
        kind_sh = sh.get("kind") or "bush"
        sg = _shrub_poly(c[0], c[1], r * (1.15 if kind_sh == "tree" else 1.0), si)
        if kind_sh == "tree":
            add_g(sg, "#6e7258", "#4a4e3a", 0.35, 1.5)
            add_g(_shrub_poly(c[0] + r * 0.15, c[1] + r * 0.15, r * 0.5, si + 99), "#8a8e70", "none", 0, 1.51)
        else:
            add_g(sg, "#7a7c64", "#5a5c48", 0.3, 1.5)

    # berry patch
    if not berry.is_empty:
        add_g(berry, "#9aa080", "#6a6e58", 0.5, 1.5, alpha=0.95)
        # a few bush blobs
        c = berry.centroid
        rs = random.Random(9)
        for _ in range(14):
            ang = rs.uniform(0, 360); r = rs.uniform(1.5, 9)
            x = c.x + r*math.cos(math.radians(ang))*0.8
            y = c.y + r*math.sin(math.radians(ang))*0.6
            if berry.contains(Point(x, y)):
                add_g(Point(x, y).buffer(rs.uniform(1.3, 2.2)), "#7a7e64", "#5a5e48", 0.35, 1.52)

    # --- knoll contours (irregular rings from data)
    if knoll_rings_g:
        add_g(knoll_g.intersection(map_box), "#c4bc9a", "none", 0, 1.16)
        for i, rg in enumerate(knoll_rings_g):
            stroke_ring(rg, "#5a4a32", 1.35 if i==0 else 1.0, 1.55)
    elif knoll.get("center"):
        add_g(knoll_g.intersection(map_box), "#c4bc9a", "none", 0, 1.16)

    # --- pond
    if not pond.is_empty:
        # shore ring
        add_g(pond.buffer(2.2).difference(pond), "#c8be9a", "none", 0, 2.0)
        add_g(pond, "#4a7a86", "#2a4a54", 1.1, 2.05)
        inner = pond.buffer(-3.5)
        if not inner.is_empty:
            add_g(inner, "#3a6574", "none", 0, 2.06, alpha=0.85)
        # tiny highlight
        c = pond.centroid
        add_g(Point(c.x - 4, c.y + 3).buffer(3.5), "#8eb8c0", "none", 0, 2.07, alpha=0.35)


    # тропинки к загону, лоскутам, поросли
    for rec in paths:
        pts = rec.get("pts") or []
        if len(pts) < 2:
            continue
        ln = catmull_rom_line(pts).intersection(map_box)
        for q in as_lines(ln):
            if q.length > 4:
                stroke_line(q, "#c4b894", 3.2, 1.55, cap="round")
                stroke_line(q, "#a89468", 1.25, 1.56, cap="round")

    # --- поля ям (аналог лоскутов Полуденки) + овраг с бергштрихами + родник
    PIT_FIELD_COLS = ["#d6c8a8", "#cbb894", "#d2c0a0"]
    for i, g in enumerate(pit_fields):
        if g is None or g.is_empty:
            continue
        add_g(g, PIT_FIELD_COLS[i % len(PIT_FIELD_COLS)], "none", 0, 1.33)
        stroke_ring(g, "#6a5a40", 0.9, 1.46)
        # лёгкая «субстратная» штриховка
        minx, miny, maxx, maxy = g.bounds
        segs = []
        ang = math.radians(18 + i * 25)
        dx, dy = math.cos(ang), math.sin(ang)
        nx, ny = -dy, dx
        cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
        span = math.hypot(maxx - minx, maxy - miny) + 20
        for k in range(-12, 13):
            aa = (cx + nx * k * 7 - dx * span, cy + ny * k * 7 - dy * span)
            bb = (cx + nx * k * 7 + dx * span, cy + ny * k * 7 + dy * span)
            ln = LineString([aa, bb]).intersection(g)
            for s in as_lines(ln):
                if s.length > 5:
                    segs.append([P(*s.coords[0]), P(*s.coords[-1])])
        if segs:
            lc = LineCollection(segs, colors="#9a8a70", linewidths=0.4, alpha=0.28, zorder=1.42,
                                linestyles=(0, (3, 5)))
            clipit(ax.add_collection(lc))

    if ravine is not None and not ravine.is_empty:
        # уступ: светлая бровка, пологая штриховка склона вниз, дно не сплошная лента
        lip = ravine.buffer(12).difference(ravine)
        add_g(lip, "#ccc8b0", "none", 0, 1.16, alpha=0.5)
        add_g(ravine, "#c2ba9c", "#8a846c", 0.4, 1.19)
        inner_r = ravine.buffer(-6)
        if not inner_r.is_empty:
            add_g(inner_r, "#a89e80", "none", 0, 1.20, alpha=0.45)
        # бергштрихи: короткие чёрточки с бровки вниз по склону (к центру оврага)
        rc = ravine.centroid
        hach = []
        ring = LineString(ravine.exterior.coords)
        n_h = max(36, int(ring.length / 3.8))
        for i in range(n_h):
            p = ring.interpolate(i / n_h, normalized=True)
            vx, vy = rc.x - p.x, rc.y - p.y
            L = math.hypot(vx, vy) or 1
            # только с верхней (восточной / деревенской) бровки — где склон читается
            # берём все, но короче с нижней стороны
            down = 1 if (p.x > rc.x - 4) else 0.7
            Lh = 8.5 * down
            q = (p.x + vx / L * Lh, p.y + vy / L * Lh)
            if ravine.contains(Point(*q)) or ravine.buffer(1).contains(Point(*q)):
                hach.append([P(p.x, p.y), P(*q)])
        if hach:
            lc = LineCollection(hach, colors="#4a4434", linewidths=0.85, alpha=0.75, zorder=1.27)
            clipit(ax.add_collection(lc))
        stroke_ring(ravine, "#5a5440", 0.7, 1.28)

    # пещерный родник и ручей вниз по оврагу
    if spring and spring.get("c"):
        scx, scy = spring["c"]
        sr = float(spring.get("r") or 3.2)
        cave = Point(scx - 3.0, scy + 1.4).buffer(3.8)
        add_g(cave, "#3a3834", "#1a1814", 0.6, 2.18)
        add_g(Point(scx, scy).buffer(sr + 1.4), "#8eb0b0", "none", 0, 2.19, alpha=0.4)
        add_g(Point(scx, scy).buffer(sr), "#4a7a86", "#2a4a54", 1.05, 2.20)
        add_g(Point(scx - 0.8, scy + 0.8).buffer(sr * 0.42), "#8eb8c0", "none", 0, 2.21, alpha=0.45)
        stream = spring.get("stream") or spring.get("seep") or []
        if len(stream) >= 2:
            ln = LineString(stream)
            add_g(ln.buffer(3.8), "#7aadb0", "none", 0, 2.19, alpha=0.4)
            add_g(ln.buffer(2.2), "#4a7a86", "none", 0, 2.21, alpha=0.95)
            stroke_line(ln, "#2a4a54", 1.4, 2.22)

    # старые ямы — тихий намёк, заросшие, без крыш
    for rec in old_pits:
        g = load_poly(rec.get("poly") or []).buffer(0)
        if g.is_empty:
            continue
        add_g(g.buffer(3.2), "#8a8c70", "none", 0, 1.28, alpha=0.45)
        add_g(g, "#4a483c", "#2a2820", 0.5, 1.30)
        inn = g.buffer(-1.5)
        if not inn.is_empty:
            add_g(inn, "#2c2a24", "none", 0, 1.31)
        if rec is old_pits[0] or rec is old_pits[2]:
            c = g.centroid
            stroke_line(LineString([(c.x - 3.5, c.y + 0.8), (c.x + 2.8, c.y - 0.4)]), "#5a5040", 1.2, 1.32)

    # рабочие грибные ямы: чёткие овальные/прямоугольные углубления, тень внутрь, навес, продух
    for rec in pits:
        mouth = load_poly(rec.get("poly") or []).buffer(0)
        if mouth.is_empty:
            continue
        # земляной бортик
        lip = mouth.buffer(1.8).difference(mouth)
        add_g(lip, "#c4b494", "#6a5a40", 0.7, 2.26)
        # тёмное дно
        add_g(mouth, "#3a3228", "#1a1612", 0.45, 2.28)
        inn = mouth.buffer(-1.3)
        if not inn.is_empty:
            add_g(inn, "#241e18", "none", 0, 2.29)
        # тень внутрь (смещение к ЮВ)
        sh = affinity.translate(mouth, 1.4, -1.6).intersection(mouth)
        if not sh.is_empty:
            add_g(sh, "#14110c", "none", 0, 2.295, alpha=0.55)
        # деревянная рама
        stroke_ring(mouth, "#5a4430", 1.7, 2.32)
        # навес / дерновая кровля закрывает часть устья, дно остаётся видно
        if rec.get("roof"):
            rg = load_poly(rec["roof"]).buffer(0)
            if not rg.is_empty:
                kind = rec.get("roof_kind") or "lean"
                if kind == "turf":
                    add_g(rg, "#7a7a58", "#4a4a38", 0.8, 2.40)
                    inn2 = rg.buffer(-1.2)
                    if not inn2.is_empty:
                        add_g(inn2, "#8a8a66", "none", 0, 2.41, alpha=0.5)
                    rb = ridge_of(rg)
                    if rb:
                        stroke_line(LineString(rb), "#3a3a28", 1.1, 2.42)
                else:
                    draw_roof(ax, rg, dark="#5a4a3a", light="#8a7a64", ridge="#1a120c", z=2.40, shadow=True)
        if rec.get("vent"):
            vx, vy = rec["vent"]
            px, py = P(vx, vy)
            clipit(ax.add_patch(Circle((px, py), 2.3, fc="#5a5040", ec="#2a1c10", lw=0.7, zorder=2.46)))
            clipit(ax.add_patch(Circle((px, py), 0.9, fc="#2a261c", ec="none", zorder=2.47)))
            ax.plot([px, px], [py + 2.0, py + 7.0], color="#3a2a16", lw=1.5, zorder=2.48,
                    solid_capstyle="round", clip_path=clip, clip_on=True)
            clipit(ax.add_patch(Ellipse((px, py + 7.2), 6.0, 2.2, fc="#6a6050", ec="#2a1c10",
                                        lw=0.6, zorder=2.49)))

    # compost heaps
    for g in compost_g:
        if g is None or g.is_empty:
            continue
        add_g(g.buffer(1.2), "#6a5a3c", "none", 0, 2.12, alpha=0.4)
        add_g(g, "#6a5840", "#3a2e1c", 0.6, 2.13)
        inn = g.buffer(-1.5)
        if not inn.is_empty:
            add_g(inn, "#8a6a44", "none", 0, 2.14, alpha=0.5)

    # cellars — low earth mounds / trapdoors
    for rec in cellars:
        g = load_poly(rec.get("poly") or []).buffer(0)
        if g.is_empty:
            continue
        add_g(g, "#8a7a60", "#4a4030", 0.7, 2.16)
        c = g.centroid
        clipit(ax.add_patch(Rectangle(
            (P(c.x - 1.1, c.y - 0.7)[0], P(c.x - 1.1, c.y - 0.7)[1]),
            2.2 * S, 1.4 * S, fc="#3a3024", ec="#2a2014", lw=0.5, zorder=2.17,
            transform=ax.transData)))

    # woodpiles
    for rec in woodpiles:
        g = load_poly(rec.get("poly") or []).buffer(0)
        if g.is_empty:
            continue
        add_g(g, "#6a5038", "#3a2a1c", 0.6, 2.15)
        # a few log strokes
        c = g.centroid
        rr = g.minimum_rotated_rectangle
        if rr.geom_type == "Polygon":
            cs = list(rr.exterior.coords)
            e1 = math.dist(cs[0], cs[1]); e2 = math.dist(cs[1], cs[2])
            if e1 >= e2:
                axd, ayd = cs[1][0]-cs[0][0], cs[1][1]-cs[0][1]
                nsteps = 3
            else:
                axd, ayd = cs[2][0]-cs[1][0], cs[2][1]-cs[1][1]
                nsteps = 3
            L = math.hypot(axd, ayd) or 1
            px, py = -ayd / L * 1.1, axd / L * 1.1
            for k in (-1, 0, 1):
                stroke_line(LineString([
                    (c.x + px * k - axd * 0.25, c.y + py * k - ayd * 0.25),
                    (c.x + px * k + axd * 0.25, c.y + py * k + ayd * 0.25)
                ]), "#d8c4a0", 1.3, 2.155)

    # yard dryers / smokehouses (small lean-tos, not the common dryer)
    for rec in yard_dryers:
        g = load_poly(rec.get("poly") or []).buffer(0)
        if g.is_empty:
            continue
        draw_roof(ax, g, dark="#4a3e32", light="#6e6050", ridge="#1a120c", z=5.2, shadow=False)

    # copse
    for g in copse_g:
        if g is None or g.is_empty:
            continue
        add_g(g, "#6a7a58", "#4a5a3c", 0.5, 1.35, alpha=0.85)
        inn = g.buffer(-3)
        if not inn.is_empty:
            add_g(inn, "#5a6a48", "none", 0, 1.36, alpha=0.5)
        # a handful of tree crowns
        c = g.centroid
        rngt = random.Random(int(abs(c.x * 7 + c.y)))
        minx, miny, maxx, maxy = g.bounds
        for _ in range(9):
            tx = rngt.uniform(minx, maxx); ty = rngt.uniform(miny, maxy)
            if g.contains(Point(tx, ty)):
                rad = rngt.uniform(2.4, 4.2)
                add_g(Point(tx, ty).buffer(rad), "#4a5a38", "#2a3a24", 0.4, 1.38, alpha=0.9)

    # extra vents (conventional signs, unnumbered except the one place marker)
    for rec in extra_vents:
        c = rec.get("c")
        if not c:
            continue
        vx, vy = c
        clipit(ax.add_patch(Circle(P(vx, vy), 2.4, fc="#5a5040", ec="#2a1c10", lw=0.7, zorder=5.7)))
        clipit(ax.add_patch(Circle(P(vx, vy), 1.0, fc="#2a261c", ec="none", zorder=5.71)))
        # short cap
        px, py = P(vx, vy)
        ax.plot([px, px], [py + 2.0, py + 7.5], color="#3a2a16", lw=1.4, zorder=5.72,
                solid_capstyle="round", clip_path=clip, clip_on=True)

    # packed-earth plazas (market, chapel) under the tract
    for pl in plazas:
        add_g(pl, "#d8c6a0", "#8a7a58", 0.6, 2.15)

    # --- tract (continuous, distinct from fences)
    # shoulders then packed earth
    add_g(tract_g.buffer(0.6), "#5a4630", "none", 0, 2.2)
    add_g(tract_g, "#d4c29a", "none", 0, 2.22)
    stroke_line(tract_ln, "#6a5230", 1.4, 2.24)
    # two wheel ruts
    # skip ruts if they clutter; a center light line is enough
    stroke_line(tract_ln, "#e8dcb8", 1.0, 2.25, ls=(0, (8, 10)))

    # field roads — thinner, same family, not as wide as tract
    for r, ln in field_roads_ln:
        w = float(r.get("w") or 3)
        gg = ln.buffer(w / 2, cap_style=2, join_style=2).intersection(map_box)
        add_g(gg, "#cbb892", "#6a5230", 0.8, 2.18)

    # --- yard fills and gardens
    for y, g in zip(yards, yard_g):
        add_g(g, "#d8cba8", "#8a7a58", 0.0, 2.4, alpha=0.55)
    for g in extra_yard_g:
        if g is not None and not g.is_empty:
            add_g(g, "#d8cba8", "#8a7a58", 0.0, 2.4, alpha=0.55)
    for g in garden_g:
        add_g(g, "#d0d4b0", "#7a7c58", 0.7, 2.45, alpha=0.95)
        # грядки — у лоскутов чётче, с читаемой межой
        if g.is_empty or g.geom_type != "Polygon":
            continue
        rr = g.minimum_rotated_rectangle
        c = list(rr.exterior.coords)
        e1 = math.dist(c[0], c[1]); e2 = math.dist(c[1], c[2])
        if e1 >= e2:
            a1, a2, b1, b2 = c[0], c[1], c[3], c[2]; long, short = e1, e2
        else:
            a1, a2, b1, b2 = c[1], c[2], c[0], c[3]; long, short = e2, e1
        patch = g.area > 180
        step = 2.5 if patch else 3.4
        nbed = max(2, int(short / step))
        segs = []
        for i in range(1, nbed):
            tt = i / nbed
            p1 = (a1[0] + (b1[0]-a1[0])*tt, a1[1] + (b1[1]-a1[1])*tt)
            p2 = (a2[0] + (b2[0]-a2[0])*tt, a2[1] + (b2[1]-a2[1])*tt)
            ln = LineString([p1, p2]).intersection(g)
            for q in as_lines(ln):
                if q.length > 1:
                    segs.append([P(*q.coords[0]), P(*q.coords[-1])])
        if segs:
            lc = LineCollection(segs, colors="#6a6c50" if patch else "#8a8c70",
                                linewidths=0.7 if patch else 0.35,
                                alpha=0.85 if patch else 0.55, zorder=2.46)
            clipit(ax.add_collection(lc))

    # cattle / sheep / pig pens
    for g in cattle:
        add_g(g, "#c8b894", "#4a3820", 0.0, 2.5, alpha=0.7)
        stroke_ring(g, "#3a2a16", 1.35, 2.85)
    if not sheep_g.is_empty:
        add_g(sheep_g, "#c8b894", "none", 0, 2.5, alpha=0.7)
        stroke_ring(sheep_g, "#3a2a16", 1.35, 2.85)
        if not sheep_in.is_empty:
            stroke_ring(sheep_in, "#3a2a16", 1.0, 2.86)
    if not pig_g.is_empty:
        add_g(pig_g, "#c0b08c", "none", 0, 2.5, alpha=0.7)
        stroke_ring(pig_g, "#3a2a16", 1.35, 2.85)
        # small sty shed
        c = pig_g.centroid
        sty = _rotbox(c.x - 3, c.y, 6.5, 5.0, -20)
        draw_roof(ax, sty, dark="#5a4a3c", light="#74685a", z=5.4)

    # --- fences of yards (thin, distinct from roads)
    def fence_posts(g, step=5.0, z=2.88):
        if g is None or g.is_empty:
            return
        ring = LineString(g.exterior.coords)
        n = max(4, int(ring.length / step))
        for i in range(n):
            p = ring.interpolate(i / n, normalized=True)
            clipit(ax.add_patch(Circle(P(p.x, p.y), 1.05, fc="#3a2a16", ec="none", zorder=z)))

    for g in yard_g:
        stroke_ring(g, "#3a2a16", 1.05, 2.8)
        fence_posts(g, 5.5)
    for g in extra_yard_g:
        if g is not None and not g.is_empty:
            stroke_ring(g, "#3a2a16", 1.05, 2.8)
            fence_posts(g, 5.5)
    # civic yards
    for l, g in lm_g:
        yd = l.get("yard")
        if yd:
            gy = load_poly(yd)
            stroke_ring(gy, "#3a2a16", 1.05, 2.8)
            fence_posts(gy, 5.5)
            # tok
            if l.get("tok"):
                tok = load_poly(l["tok"])
                add_g(tok, "#c8b888", "#7a6a48", 0.7, 2.55)

    # okolina with gate gaps
    gate_sign_g = []
    if not okolina.is_empty:
        ring = LineString(okolina.exterior.coords)
        # cut gaps where tract crosses
        gap_bufs = []
        for gt in gates:
            at = gt.get("at") or gt.get("c")
            if at:
                gap_bufs.append(Point(*at).buffer(7.5))
        # also cut wherever tract intersects the ring
        inter = ring.intersection(tract_g.buffer(1.0))
        for q in (list(inter.geoms) if hasattr(inter, "geoms") else [inter]):
            if not q.is_empty:
                gap_bufs.append(q.buffer(6.0))
        gaps = unary_union(gap_bufs) if gap_bufs else Polygon()
        drawn = ring.difference(gaps) if not gaps.is_empty else ring
        stroke_line(drawn, "#2a1c10", 1.8, 2.9)
        # palisade ticks on remaining ring
        for q in as_lines(drawn):
            n = max(2, int(q.length / 3.2))
            ticks = []
            for i in range(n):
                p0 = q.interpolate(max(0, i/n*q.length - 0.4))
                p1 = q.interpolate(min(q.length, i/n*q.length + 0.4))
                p = q.interpolate(i/n, normalized=True)
                tx, ty = p1.x-p0.x, p1.y-p0.y
                L = math.hypot(tx, ty) or 1
                nx, ny = -ty/L, tx/L
                # inward
                mid = Point(p.x + nx*1.6, p.y + ny*1.6)
                if okolina.contains(mid):
                    a, b = (p.x, p.y), (p.x + nx*1.8, p.y + ny*1.8)
                else:
                    a, b = (p.x, p.y), (p.x - nx*1.8, p.y - ny*1.8)
                ticks.append([P(*a), P(*b)])
            if ticks:
                lc = LineCollection(ticks, colors="#2a1c10", linewidths=0.9, zorder=2.92)
                clipit(ax.add_collection(lc))
        # gate posts
        for gt in gates:
            at = gt.get("at") or gt.get("c")
            if not at:
                continue
            # two posts either side of tract
            # offset perpendicular to tract
            s = tract_ln.project(Point(*at))
            p0 = tract_ln.interpolate(max(0, s-1))
            p1 = tract_ln.interpolate(min(tract_ln.length, s+1))
            tx, ty = p1.x-p0.x, p1.y-p0.y
            L = math.hypot(tx, ty) or 1
            nx, ny = -ty/L, tx/L
            for sign in (-1, 1):
                px, py = at[0] + sign*nx*(TRACT_W/2 + 1.2), at[1] + sign*ny*(TRACT_W/2 + 1.2)
                clipit(ax.add_patch(Circle(P(px, py), 3.2, fc="#3a2a16", ec="#1a1208", lw=0.7, zorder=2.95)))
            # значок ворот — фронтончик в траве сбоку от проёма (не на тракте и не под стрелкой)
            oc = okolina.centroid
            if (at[0] - oc.x) * nx + (at[1] - oc.y) * ny < 0:
                nx, ny = -nx, -ny
            ux, uy = tx / L, ty / L
            # строго у проёма, в траве сбоку от столбов (не утаскивать в глубь деревни)
            side = TRACT_W / 2 + 7.5
            cands = []
            for along in (side, -side, side + 2.5, -(side + 2.5)):
                for out in (3.5, -3.5, 5.5, -5.5, 2.0, -2.0, 7.5, -7.5):
                    cands.append((at[0] + ux * along + nx * out, at[1] + uy * along + ny * out))
            cx = cy = None
            best = -1e9
            gate_pt = Point(*at)
            for qx, qy in cands:
                q = Point(qx, qy)
                if q.distance(gate_pt) > 16:
                    continue
                if not map_box.buffer(-5).contains(q):
                    continue
                if tract_g.contains(q):
                    continue
                if (not build_u.is_empty) and q.distance(build_u) < 2.0:
                    continue
                # не сажать значок на стрелку «к Якорной Пади / к Тенистому Броду»
                arr_d = min((q.distance(Point(*a["at"])) for a in D.get("arrows") or []), default=99)
                if arr_d < 16:
                    continue
                # ближе к проёму лучше; чуть подальше от рамки и стрелок
                score = -q.distance(gate_pt) + 0.15 * q.distance(map_box.exterior) + 0.25 * arr_d
                if score > best:
                    best, cx, cy = score, qx, qy
            if cx is None:
                for along in (side, -side):
                    for out in (4.0, -4.0, 8.0, -8.0):
                        qx, qy = at[0] + ux * along + nx * out, at[1] + uy * along + ny * out
                        if map_box.buffer(-3).contains(Point(qx, qy)) and not tract_g.contains(Point(qx, qy)):
                            cx, cy = qx, qy
                            break
                    if cx is not None:
                        break
            if cx is None:
                cx, cy = at[0] + ux * side + nx * 4, at[1] + uy * side + ny * 4
            # если всё же сели на ось тракта (стрелка, полотно) — отодвинуть в траву
            p0 = Point(cx, cy)
            dline = p0.distance(tract_ln)
            if dline < 11:
                pr = tract_ln.interpolate(tract_ln.project(p0))
                vx, vy = cx - pr.x, cy - pr.y
                L = math.hypot(vx, vy) or 1
                for extra in (8, 11, 14, 17, 20):
                    qx, qy = pr.x + vx / L * (dline + extra), pr.y + vy / L * (dline + extra)
                    q = Point(qx, qy)
                    if not map_box.buffer(-5).contains(q):
                        continue
                    if (not build_u.is_empty) and q.distance(build_u) < 2.0:
                        continue
                    cx, cy = qx, qy
                    break
            if (gt.get("side") or "").upper() == "SE":
                # у самого проёма, с западной стороны столбов (не в поле и не на часовне)
                # outward для SE после flip указывает примерно на СВ; запад = −outward
                wx_, wy_ = -nx, -ny
                cx = at[0] + wx_ * (TRACT_W / 2 + 8.5)
                cy = at[1] + wy_ * (TRACT_W / 2 + 8.5)
                # чуть вдоль тракта внутрь деревни, чтобы не сесть на стрелку у рамки
                cx += ux * (-3.5)
                cy += uy * (-3.5)
            # рисуем значок в пикселях, как в легенде: всегда одного размера и читаемый
            px, py = P(cx, cy)
            s = 1.7
            z = 5.95
            # светлый кружок-подложка, чтобы не сливался с околицей
            clipit(ax.add_patch(Circle((px, py), 16 * s, fc="#f6ebcc", ec="#2a1c10", lw=1.1, zorder=z, alpha=0.92)))
            for dx in (-7 * s, 7 * s):
                clipit(ax.add_patch(Rectangle((px + dx - 1.6 * s, py - 8 * s), 3.2 * s, 14 * s,
                                              fc="#5a4030", ec="#2a1c10", lw=0.9, zorder=z + 0.1)))
            clipit(ax.add_patch(Rectangle((px - 8.6 * s, py + 5 * s), 17.2 * s, 2.4 * s,
                                          fc="#6a5040", ec="#2a1c10", lw=0.9, zorder=z + 0.11)))
            clipit(ax.add_patch(MPoly([(px - 10.5 * s, py + 7.2 * s), (px + 10.5 * s, py + 7.2 * s), (px, py + 14 * s)],
                                      fc="#7a5a40", ec="#2a1c10", lw=0.9, zorder=z + 0.12)))
            gate_sign_g.append(Point(cx, cy).buffer(16 * s / S))

    # cemetery
    if not cem_g.is_empty:
        add_g(cem_g, "#c8c0a8", "#5a5440", 0.8, 2.6, alpha=0.8)
        stroke_ring(cem_g, "#4a4434", 1.1, 2.84)
        for st in cemetery.get("stones") or []:
            sg = load_poly(st)
            add_g(sg, "#8a8680", "#3a3834", 0.5, 2.7)

    # малый загон — изгородь, чтобы не читался как простое пятно
    if paddock is not None and not paddock.is_empty:
        stroke_ring(paddock, "#4a4434", 1.25, 2.55)
        # редкие столбики
        ring = LineString(paddock.exterior.coords)
        n = max(6, int(ring.length / 5.5))
        for i in range(n):
            p = ring.interpolate(i / n, normalized=True)
            clipit(ax.add_patch(Circle(P(p.x, p.y), 1.4, fc="#3a2a16", ec="#1a1208", lw=0.4, zorder=2.56)))

    # gumna / ovins / riga
    for kind, g in gumna:
        if kind in ("ovin", "riga"):
            draw_roof(ax, g, dark="#6a5848", light="#8a7460", ridge="#2a1c10", z=5.3)
        else:
            add_g(g, "#c8b888", "#7a6a48", 0.7, 2.55)

    # barns, haylofts, stacks
    for kind, g in barns:
        if kind == "stack":
            # условный значок стога: конус с овальным основанием
            add_g(affinity.translate(g, 1.4, -1.2), "#2b1a0c", "none", 0, 4.2, alpha=0.22)
            c = g.centroid
            minx, miny, maxx, maxy = g.bounds
            w_m = max(maxx - minx, maxy - miny, 5.0)
            h = w_m * 1.08
            bw = w_m * 0.88
            tip = (c.x, c.y + h * 0.55)
            left = (c.x - bw / 2, c.y - h * 0.32)
            right = (c.x + bw / 2, c.y - h * 0.32)
            shadow = affinity.translate(Polygon([tip, left, right]), 1.3, -1.1)
            add_g(shadow, "#2b1a0c", "none", 0, 4.21, alpha=0.22)
            add_g(Polygon([tip, left, right]), "#c8a46a", "#6a5028", 0.9, 4.25)
            clipit(ax.add_patch(Ellipse(P(c.x, c.y - h * 0.32), bw * S, max(2.8, 0.38 * bw) * S,
                                        fc="#d8b878", ec="#6a5028", lw=0.8, zorder=4.26)))
            # блик по оси конуса
            ax.plot(*zip(P(c.x, c.y - h * 0.22), P(c.x, c.y + h * 0.35)),
                    color="#ead4a0", lw=1.3, zorder=4.27, solid_capstyle="round")
        elif kind == "hayloft":
            draw_roof(ax, g, dark="#7a6a48", light="#9a8860", z=5.32)
        else:
            draw_roof(ax, g, dark="#5a4a3c", light="#74685a", z=5.32)

    # --- buildings (houses, civic)
    for g in house_g:
        draw_roof(ax, g, dark="#46382e", light="#8e7e6c", ridge="#1a120c", z=5.45)
    for g in shed_g:
        draw_roof(ax, g, dark="#3e342c", light="#7a6c5c", ridge="#18120c", z=5.46, shadow=False)

    kind_roof = {
        "inn": ("#6a3e2a", "#8a5a40"),
        "market": ("#5a4e3a", "#7a6c50"),
        "granary": ("#4a4034", "#6a5e50"),
        "forge": ("#4a3a30", "#6a5244"),
        "starosta": ("#5a4234", "#7a5e4c"),
        "chapel": ("#4a4a48", "#6a6a66"),
        "oven": ("#5a4030", "#7a5a44"),
        "warehouse": ("#4a4034", "#6a5e50"),
        "dryer": ("#5a4e3a", "#7a6c52"),
        "pit_yard": ("#4a4236", "#6a5e4c"),
    }
    for l, g in lm_g:
        k = l.get("kind")
        if k == "mill":
            continue
        if k == "oven":
            # bakehouse + dome
            draw_roof(ax, g, dark=kind_roof[k][0], light=kind_roof[k][1], z=5.55)
            c = g.centroid
            clipit(ax.add_patch(Circle(P(c.x, c.y), 3.6, fc="#8a6a50", ec="#3a2414", lw=1.0, zorder=5.57)))
            clipit(ax.add_patch(Circle(P(c.x, c.y), 1.6, fc="#c4a070", ec="none", zorder=5.58)))
            continue
        if k == "chapel":
            draw_roof(ax, g, dark=kind_roof[k][0], light=kind_roof[k][1], ridge="#1a1814", z=5.6)
            # tiny ridge cross as a short post, not a religious decision — skip cross, just a modest ridge lantern
            c = g.centroid
            rb = ridge_of(g)
            if rb:
                mx = (rb[0][0]+rb[1][0])/2; my = (rb[0][1]+rb[1][1])/2
                clipit(ax.add_patch(Circle(P(mx, my), 2.0, fc="#d8d0b8", ec="#3a3828", lw=0.6, zorder=5.62)))
            continue
        cols = kind_roof.get(k, ("#5c4e44", "#7a6a5c"))
        draw_roof(ax, g, dark=cols[0], light=cols[1], z=5.55)
        if l.get("shed"):
            draw_roof(ax, load_poly(l["shed"]), dark="#4a4038", light="#6a5e54", z=5.5, shadow=False)
        if k == "forge":
            # dark yard patch / ember
            c = g.centroid
            clipit(ax.add_patch(Circle(P(c.x + 1, c.y - 1), 2.2, fc="#c45a30", ec="#5a2010", lw=0.5, zorder=5.56, alpha=0.7)))

    # --- windmill
    mill = next((l for l in lms if l.get("kind")=="mill"), None)
    if mill and mill.get("c"):
        mx, my = mill["c"]
        r = float(mill.get("r") or 5.2)
        vl = float(mill.get("vane_len") or 16)
        va = math.radians(float(mill.get("vane_ang") or 28))
        # shadow
        clipit(ax.add_patch(Circle(P(mx+3.2, my-2.8), r*S*0.95, fc="#2b1a0c", alpha=.28, ec="none", zorder=5.7)))
        # vanes first (under hub, over ground)
        vw = 2.15
        for k in range(4):
            a = va + k * math.pi/2
            # elongated vane from hub outward
            tip = (mx + math.cos(a)*vl, my + math.sin(a)*vl)
            nx, ny = -math.sin(a), math.cos(a)
            base = (mx + math.cos(a)*r*0.6, my + math.sin(a)*r*0.6)
            midw, tipw = 2.4, 1.1
            pts = [
                (base[0]+nx*midw, base[1]+ny*midw),
                (tip[0]+nx*tipw, tip[1]+ny*tipw),
                (tip[0]-nx*tipw, tip[1]-ny*tipw),
                (base[0]-nx*midw, base[1]-ny*midw),
            ]
            patch = MPoly(PP(pts), closed=True, fc="#d8c8a0", ec="#2a1c10", lw=1.15, zorder=5.72)
            clipit(ax.add_patch(patch))
            # mid rib
            line, = ax.plot(*zip(P(*base), P(*tip)), color="#3a2a16", lw=1.0, zorder=5.73)
            clip_line(line)
        # tower
        clipit(ax.add_patch(Circle(P(mx, my), r*S, fc="#8a8478", ec="#2a241c", lw=1.6, zorder=5.74)))
        clipit(ax.add_patch(Circle(P(mx, my), r*S*0.62, fc="#6a6458", ec="none", zorder=5.75)))
        # hub
        clipit(ax.add_patch(Circle(P(mx, my), 4.6, fc="#3a2a16", ec="#1a1208", lw=0.8, zorder=5.76)))
        clipit(ax.add_patch(Circle(P(mx, my), 2.0, fc="#d8c090", ec="none", zorder=5.77)))

    # wells: кружок с журавлём (номер только у одного, остальные читаются по значку)
    def draw_well_crane(wx, wy, z=5.88):
        px, py = P(wx, wy)
        # значок крупнее (~9–10 м / 24 px), над кровлями, чтобы журавль читался на preview
        clipit(ax.add_patch(Circle((px, py), 7.2, fc="#9a968c", ec="#2a2218", lw=1.4, zorder=z)))
        clipit(ax.add_patch(Circle((px, py), 4.0, fc="#243038", ec="none", zorder=z + 0.01)))
        clipit(ax.add_patch(Circle((px - 0.9, py + 0.8), 1.5, fc="#7a949c", ec="none", zorder=z + 0.02)))
        post_x = px + 9.0
        line, = ax.plot([post_x, post_x], [py - 6, py + 18], color="#2a1c10", lw=2.6,
                        zorder=z + 0.04, solid_capstyle="round")
        clip_line(line)
        line, = ax.plot([post_x, px - 8.0], [py + 18, py + 5.0], color="#2a1c10", lw=2.15,
                        zorder=z + 0.04, solid_capstyle="round")
        clip_line(line)
        clipit(ax.add_patch(Circle((post_x, py + 18), 2.3, fc="#4a3420", ec="#2a1c10", lw=0.7, zorder=z + 0.05)))
        line, = ax.plot([px - 8.0, px - 8.0], [py + 5.0, py + 1.6], color="#2a1c10", lw=1.1, zorder=z + 0.04)
        clip_line(line)
        clipit(ax.add_patch(Circle((px - 8.0, py + 1.2), 3.1, fc="#6a5a40", ec="#2a1c10", lw=0.8, zorder=z + 0.05)))

    for wx, wy in wells:
        draw_well_crane(wx, wy)

    # apiary hives
    for h in apiary:
        c = h["c"]; w, hh, ang = h.get("w", 1.6), h.get("h", 1.2), h.get("ang", 0)
        g = _rotbox(c[0], c[1], w, hh, ang)
        add_g(g, "#d2b46a", "#4a3a18", 0.6, 5.15)

    # --- arrows
    names = []
    reserved_map = []
    ANG = {"N": 90, "S": -90, "E": 0, "NE": 45, "SE": -45, "NW": 135, "W": 180,
           "ESE": -22, "SW": -135, "NNW": 158, "WSW": -158, "SSE": -68}
    for a in D["arrows"]:
        x, y = a["at"]; cx, cy = P(x, y)
        side = a.get("side") or ""
        if "ang_math" in a:
            ang = float(a["ang_math"])
        else:
            ang = ANG.get(side, 0)
        tip = (min(max(cx, MAP_RECT[0] + 40), MAP_RECT[2] - 40),
               min(max(cy, MAP_RECT[1] + 40), MAP_RECT[3] - 40))
        arrow_glyph(ax, tip[0], tip[1], ang, tail=1.15)
        label = a.get("label") or a.get("text") or ""
        fpx = 26
        w_, h_ = measure(label, F_BI, fpx)
        if a.get("label_at"):
            tx, ty = P(*a["label_at"])
        else:
            # рядом со древком, внутрь листа
            inward_x = 1 if tip[0] < (MAP_RECT[0] + MAP_RECT[2]) / 2 else -1
            inward_y = 1 if tip[1] < (MAP_RECT[1] + MAP_RECT[3]) / 2 else -1
            tx = tip[0] + inward_x * (w_ / 2 + 28)
            ty = tip[1] + inward_y * (h_ / 2 + 16)
        pad = 16
        tx = min(max(tx, MAP_RECT[0] + w_ / 2 + pad), MAP_RECT[2] - w_ / 2 - pad)
        ty = min(max(ty, MAP_RECT[1] + h_ / 2 + pad), MAP_RECT[3] - h_ / 2 - pad)
        ax.text(tx, ty, label, fontproperties=FP(F_BI, fpx), color="#2a170a",
                ha="center", va="center", zorder=41, linespacing=1.08, path_effects=halo("#f6ecd0", 8))
        r = text_box(tx, ty, label, F_BI, fpx, 4)
        names.append(dict(text=a["text"], rect=r, leader=None, pad=(0, 0)))
        reserved_map.append(box(*r))
        reserved_map.append(Point(tip).buffer(90))

    title = D["meta"]["title"]
    sub = D["meta"]["subtitle"]

    # numbers
    def px2m(g):
        return affinity.translate(affinity.scale(g, 1 / S, 1 / S, origin=(0, 0)), XM0 - M / S, YM0 - M / S)
    reserved_m = [px2m(g) for g in reserved_map]
    reserved_m.append(build_u.buffer(0.4))
    # диск маркера (r ≈ R_NUM/S) не должен пересекать кровли и ямы
    reserved_m += [g for g in house_g + shed_g if g is not None and not g.is_empty]
    reserved_m += [g for l, g in lm_g if g is not None and not g.is_empty and l.get("kind") != "mill"]
    reserved_m += [g for _, g in barns if g is not None and not g.is_empty]
    reserved_m += [g for _, g in gumna if g is not None and not g.is_empty]
    reserved_m += [g for g in pit_mouths_g + pit_roofs_g if g is not None and not g.is_empty]
    reserved_m.append(pond.buffer(1.0))
    reserved_m += [Point(wx, wy).buffer(8.5) for wx, wy in wells]
    reserved_m += [g.buffer(2.0) for g in gate_sign_g if g is not None and not g.is_empty]
    items = []
    k = 0
    seen_n = set()
    for rec in D["places"]:
        # ровно один маркер на номер: берём первый (главный) экземпляр
        if rec["n"] in seen_n:
            continue
        marks = rec.get("markers") or []
        if not marks:
            continue
        m = marks[0]
        items.append(dict(n=rec["n"], name=rec["name"], tx=m[0], ty=m[1], x=m[0], y=m[1], k=k, group=rec.get("group")))
        seen_n.add(rec["n"])
        k += 1
    items = num_positions(reserved_m, items)
    # добивка: иконки не должны даже касаться (audit считает касание конфликтом)
    min_d = (2 * (R_NUM + 2) + 7) / S
    pad = (R_NUM + 4) / S
    for _ in range(16):
        moved = False
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                dx = items[j]["x"] - items[i]["x"]
                dy = items[j]["y"] - items[i]["y"]
                d = math.hypot(dx, dy) or 1e-6
                if d >= min_d:
                    continue
                push = (min_d - d) / 2 + 0.15
                ux_, uy_ = dx / d, dy / d
                items[i]["x"] -= ux_ * push
                items[i]["y"] -= uy_ * push
                items[j]["x"] += ux_ * push
                items[j]["y"] += uy_ * push
                moved = True
        for it in items:
            it["x"] = min(max(it["x"], XM0 + pad), XM1 - pad)
            it["y"] = min(max(it["y"], YM0 + pad), YM1 - pad)
        if not moved:
            break
    # добивка: диск маркера не на кровле и не на яме
    _block = unary_union([g for g in (
        house_g + shed_g + [gg for _, gg in lm_g] + pit_mouths_g + pit_roofs_g
    ) if g is not None and not g.is_empty])
    ir = (R_NUM + 2) / S
    for _ in range(20):
        moved = False
        for it in items:
            disc = Point(it["x"], it["y"]).buffer(ir)
            if _block.is_empty or not disc.intersects(_block):
                continue
            # оттолкнуть от ближайшей точки препятствия
            try:
                nb = nearest_points(_block, Point(it["x"], it["y"]))[0]
            except Exception:
                continue
            vx, vy = it["x"] - nb.x, it["y"] - nb.y
            L = math.hypot(vx, vy) or 1
            need = ir + 0.8 - (L if not _block.contains(Point(it["x"], it["y"])) else 0)
            it["x"] += vx / L * max(need, 1.5)
            it["y"] += vy / L * max(need, 1.5)
            it["x"] = min(max(it["x"], XM0 + pad), XM1 - pad)
            it["y"] = min(max(it["y"], YM0 + pad), YM1 - pad)
            moved = True
        if not moved:
            break
    # повторно развести маркеры, не заезжая на кровли и ямы
    def _ok_pos(x, y):
        if not (XM0 + pad <= x <= XM1 - pad and YM0 + pad <= y <= YM1 - pad):
            return False
        if (not _block.is_empty) and Point(x, y).buffer(ir).intersects(_block):
            return False
        return True
    for _ in range(36):
        moved = False
        for i, a in enumerate(items):
            for b in items[i + 1:]:
                d = math.hypot(a["x"] - b["x"], a["y"] - b["y"])
                if d >= min_d:
                    continue
                ux, uy = a["x"] - b["x"], a["y"] - b["y"]
                L = math.hypot(ux, uy) or 1
                push = (min_d - d) / 2 + 0.2
                cands = []
                for sign, it in ((1, a), (-1, b)):
                    nx = it["x"] + sign * ux / L * push
                    ny = it["y"] + sign * uy / L * push
                    cands.append((it, nx, ny))
                    # перпендикуляр, если прямо по оси упираемся в кровлю
                    nx2 = it["x"] + sign * (-uy) / L * push
                    ny2 = it["y"] + sign * ux / L * push
                    cands.append((it, nx2, ny2))
                for it, nx, ny in cands:
                    if _ok_pos(nx, ny):
                        it["x"], it["y"] = nx, ny
                        moved = True
                    elif _ok_pos(it["x"], it["y"]):
                        pass
                    else:
                        # слегка отойти от кровли
                        for dist in (2, 4, 6, 8, 10, 14, 18, 22, 28, 34):
                            found = False
                            for ang in range(0, 360, 20):
                                tx = it["x"] + dist * math.cos(math.radians(ang))
                                ty = it["y"] + dist * math.sin(math.radians(ang))
                                if _ok_pos(tx, ty):
                                    it["x"], it["y"] = tx, ty
                                    moved = True
                                    found = True
                                    break
                            if found:
                                break
        if not moved:
            break
    icons = []
    for it in items:
        cx, cy = P(it["x"], it["y"]); tx, ty = P(it["tx"], it["ty"])
        if math.hypot(cx - tx, cy - ty) > R_NUM * 0.8:
            ax.plot([tx, cx], [ty, cy], color="#1e1208", lw=2.0, zorder=49)
            ax.add_patch(Circle((tx, ty), 5, fc="#1e1208", ec="#f6ecd0", lw=1.2, zorder=49.5))
        ax.add_patch(Circle((cx + 2.4, cy - 2.4), R_NUM + 2, fc="#1a1006", alpha=.4, ec="none", zorder=49.6))
        ax.add_patch(Circle((cx, cy), R_NUM + 2, fc="#fbf3dc", ec="#1e1208", lw=2.0, zorder=50))
        ax.add_patch(Circle((cx, cy), R_NUM - 3, fc=COL, ec="none", zorder=50.5))
        ax.text(cx, cy - 1, str(it["n"]), fontproperties=FP(F_B, 24 if it["n"]>=10 else 26),
                color="white", ha="center", va="center", zorder=51)
        icons.append(dict(id=f"n{it['k']}", name=f"№{it['n']} {it['name']}",
                          geom=Point(cx, cy).buffer(R_NUM + 2, 24), m=(it["x"], it["y"]), n=it["n"]))

    # ---------------- legend panel ----------------
    def wrap_lab(s, f, px, maxw):
        words, lines, cur = s.split(), [], ""
        for w_ in words:
            trial = (cur + " " + w_).strip()
            if measure(trial, f, px)[0] <= maxw or not cur:
                cur = trial
            else:
                lines.append(cur); cur = w_
        if cur:
            lines.append(cur)
        return "\n".join(lines)

    lx0 = M + MW + 44
    lx1 = W - M
    ly0 = M
    ly1 = M + MH
    LEG_RECT = (lx0, ly0, lx1, ly1)

    ax.add_patch(FancyBboxPatch((lx0 + 10, ly0 - 10), lx1 - lx0, ly1 - ly0, boxstyle="round,pad=0,rounding_size=18",
                                fc="#1a1208", alpha=.28, ec="none", zorder=20))
    ax.add_patch(FancyBboxPatch((lx0, ly0), lx1 - lx0, ly1 - ly0, boxstyle="round,pad=0,rounding_size=18",
                                fc="#f7ebc9", ec=INK, lw=3.4, zorder=21))
    ax.add_patch(FancyBboxPatch((lx0 + 12, ly0 + 12), lx1 - lx0 - 24, ly1 - ly0 - 24, boxstyle="round,pad=0,rounding_size=12",
                                fc="none", ec="#8a5a2a", lw=1.5, zorder=22))

    # compass + scale at the BOTTOM of the panel so the long list has room
    rr = 84
    rx = lx0 + (lx1-lx0)*0.32
    ry = ly0 + 22 + rr * 1.28
    scale_m = 100
    Lbar = scale_m * S
    sx0 = rx + rr * 1.45
    sy0 = ry - 54
    sw = min(lx1 - 36 - sx0, Lbar + 100)
    sh = 112

    _, sub_h = measure(sub, F_I, 24)
    ax.text((lx0 + lx1) / 2, ly1 - 42, title, fontproperties=FP(F_TITLE, 64),
            color="#2a1608", ha="center", va="center", zorder=23)
    ax.text((lx0 + lx1) / 2, ly1 - 42 - 34 - sub_h / 2, sub, fontproperties=FP(F_I, 23),
            color="#4a2c14", ha="center", va="center", zorder=23, linespacing=1.15)
    head_end = ly1 - 42 - 34 - sub_h - 8
    ax.plot([lx0 + 50, lx1 - 50], [head_end, head_end], color="#8a5a2a", lw=1.6, zorder=23)

    places_leg = [p for p in D["places"] if p.get("group") == "places"]
    farm_leg = [p for p in D["places"] if p.get("group") == "farm"]
    name_fpx = 28
    maxw_col = (lx1 - lx0) / 2 - 90
    col_w = (lx1 - lx0) / 2

    def draw_num_item(kx, ky, n, lab, r=20, fpx=None, n_fpx=None):
        fpx = fpx or name_fpx
        n_fpx = n_fpx or (22 if n >= 10 else 24)
        ax.add_patch(Circle((kx + r, ky), r, fc="#fbf3dc", ec="#1e1208", lw=1.5, zorder=23))
        ax.add_patch(Circle((kx + r, ky), r - 3.4, fc=COL, ec="none", zorder=23.5))
        ax.text(kx + r, ky - 1, str(n), fontproperties=FP(F_B, n_fpx), color="white",
                ha="center", va="center", zorder=24)
        ax.text(kx + r * 2 + 10, ky, lab, fontproperties=FP(F_R, fpx), color="#24130a",
                ha="left", va="center", zorder=24, linespacing=1.05)

    # pack lists so they fill the panel down to the rose (no hole in the middle)
    # «Места» и «Хозяйство» — одинаковая схема: линия, заголовок, отступ, список
    compass_top = ry + rr * 1.22 + 28
    SYM_H = 62
    ax.text((lx0 + lx1) / 2, head_end - 22, "Места", fontproperties=FP(F_TITLE, 36),
            color="#2a1608", ha="center", va="center", zorder=23)
    n_prows = max(1, (len(places_leg) + 1) // 2)
    n_frows = max(1, (len(farm_leg) + 1) // 2)
    y_top = head_end - 22
    title_h = 46
    gap_after_places, title_below_line = 16, 22
    div_space = gap_after_places + title_below_line + title_h
    y_bot = compass_top + 14 + SYM_H
    avail = (y_top - title_h - div_space) - y_bot
    rowh_p = avail * 0.36 / max(1, n_prows - 1)
    rowh_f = avail * 0.64 / max(1, n_frows - 1)
    yplaces = y_top - title_h
    for ki, rec in enumerate(places_leg):
        n, name = rec["n"], rec["name"]
        lab = wrap_lab(name, F_R, name_fpx, maxw_col)
        kx = lx0 + 28 + (ki % 2) * col_w
        ky = yplaces - (ki // 2) * rowh_p
        draw_num_item(kx, ky, n, lab, r=20, fpx=name_fpx, n_fpx=24)
    last_p = yplaces - (n_prows - 1) * rowh_p
    ydiv = last_p - gap_after_places
    ax.plot([lx0 + 50, lx1 - 50], [ydiv, ydiv], color="#8a5a2a", lw=1.2, zorder=23)
    ax.text((lx0 + lx1) / 2, ydiv - title_below_line, "Хозяйство", fontproperties=FP(F_TITLE, 36),
            color="#2a1608", ha="center", va="center", zorder=23)
    ycol = (ydiv - title_below_line) - title_h
    for ki, rec in enumerate(farm_leg):
        n, name = rec["n"], rec["name"]
        lab = wrap_lab(name, F_R, 26, maxw_col)
        kx = lx0 + 28 + (ki % 2) * col_w
        ky = ycol - (ki // 2) * rowh_f
        draw_num_item(kx, ky, n, lab, r=18, fpx=26, n_fpx=22)
    last_f = ycol - (n_frows - 1) * rowh_f
    leg_bottom = last_f - 8

    # компактный блок «Условные знаки» между списком хозяйства и розой
    def glyph_well(ax, x, y, s=1.0, z=32):
        ax.add_patch(Circle((x, y - 2 * s), 6.2 * s, fc="#8a8680", ec="#3a3834", lw=1.0, zorder=z))
        ax.add_patch(Circle((x, y - 2 * s), 3.2 * s, fc="#2a3034", ec="none", zorder=z + 0.1))
        ax.plot([x + 6.6 * s, x + 6.6 * s], [y - 6 * s, y + 10 * s], color="#3a2a16",
                lw=2.0 * s, zorder=z + 0.2, solid_capstyle="round")
        ax.plot([x + 6.6 * s, x - 5.8 * s], [y + 10 * s, y + 2.2 * s], color="#3a2a16",
                lw=1.6 * s, zorder=z + 0.2, solid_capstyle="round")
        ax.add_patch(Circle((x + 6.6 * s, y + 10 * s), 1.6 * s, fc="#4a3420", ec="#2a1c10", lw=0.5, zorder=z + 0.3))
        ax.add_patch(Circle((x - 5.8 * s, y + 0.4 * s), 2.1 * s, fc="#6a5a40", ec="#3a2a16", lw=0.6, zorder=z + 0.3))

    def glyph_vent(ax, x, y, s=1.0, z=32):
        ax.add_patch(Ellipse((x, y - 2 * s), 15 * s, 9 * s, fc="#3a3428", ec="#2a2218", lw=1.1, zorder=z))
        ax.add_patch(Ellipse((x, y - 2 * s), 8.5 * s, 4.8 * s, fc="#2a261c", ec="none", zorder=z + 0.1))
        ax.add_patch(Rectangle((x - 1.5 * s, y + 1 * s), 3.0 * s, 8 * s,
                               fc="#5a5040", ec="#2a1c10", lw=0.7, zorder=z + 0.2))
        ax.add_patch(Ellipse((x, y + 9.2 * s), 6.4 * s, 2.4 * s, fc="#6a6050", ec="#2a1c10", lw=0.7, zorder=z + 0.3))

    def glyph_gate(ax, x, y, s=1.0, z=32):
        for dx in (-7 * s, 7 * s):
            ax.add_patch(Rectangle((x + dx - 1.5 * s, y - 8 * s), 3.0 * s, 14 * s,
                                   fc="#5a4030", ec="#2a1c10", lw=0.8, zorder=z))
        ax.add_patch(Rectangle((x - 8.4 * s, y + 5 * s), 16.8 * s, 2.3 * s,
                               fc="#6a5040", ec="#2a1c10", lw=0.8, zorder=z + 0.1))
        ax.add_patch(MPoly([(x - 10 * s, y + 7.2 * s), (x + 10 * s, y + 7.2 * s), (x, y + 13 * s)],
                           fc="#7a5a40", ec="#2a1c10", lw=0.8, zorder=z + 0.2))

    last_f_gap = 16
    leg_bottom = last_f - last_f_gap
    sym_y = (leg_bottom + compass_top) / 2
    ax.plot([lx0 + 50, lx1 - 50], [leg_bottom - 2, leg_bottom - 2], color="#8a5a2a", lw=1.0, zorder=23)
    ax.text(lx0 + 36, sym_y, "Условные знаки", fontproperties=FP(F_TITLE, 24),
            color="#2a1608", ha="left", va="center", zorder=32)
    tw = measure("Условные знаки", F_TITLE, 24)[0]
    gx0 = lx0 + 36 + tw + 28
    gap_x = (lx1 - 40 - gx0) / 3.0
    labels_g = (("колодец", glyph_well), ("продух", glyph_vent), ("ворота", glyph_gate))
    for i, (lab, fn) in enumerate(labels_g):
        gx = gx0 + i * gap_x + 20
        fn(ax, gx, sym_y, s=1.55, z=32)
        ax.text(gx + 26, sym_y, lab, fontproperties=FP(F_R, 22),
                color="#24130a", ha="left", va="center", zorder=32)

    # compass stays at the foot of the panel (as on Щель / маяк)
    ax.add_patch(Circle((rx, ry), rr * 1.08, fc="#f6ebcc", ec=INK, lw=2.6, alpha=.95, zorder=30))
    ax.add_patch(Circle((rx, ry), rr * 0.9, fc="none", ec="#8a5a2a", lw=1.2, zorder=31))
    for i in range(8):
        a = math.radians(90 - i * 45); L_ = rr * (0.95 if i % 2 == 0 else 0.6); wd = rr * 0.13
        tipc = (rx + math.cos(a) * L_, ry + math.sin(a) * L_)
        l1 = (rx + math.cos(a + 1.5708) * wd, ry + math.sin(a + 1.5708) * wd)
        l2 = (rx + math.cos(a - 1.5708) * wd, ry + math.sin(a - 1.5708) * wd)
        ax.add_patch(MPoly([tipc, l1, (rx, ry)], fc="#2a1608", ec=INK, lw=1, zorder=32))
        ax.add_patch(MPoly([tipc, l2, (rx, ry)], fc="#d8b46a", ec=INK, lw=1, zorder=32))
    for tlab, a in (("С", 90), ("В", 0), ("Ю", -90), ("З", 180)):
        lx = rx + math.cos(math.radians(a)) * rr * 1.22
        ly = ry + math.sin(math.radians(a)) * rr * 1.22
        if tlab == "З":
            draw_ze(ax, lx, ly, 40, color="#2a1608", z=33)
        else:
            ax.text(lx, ly, tlab, fontproperties=FP(F_B, 40), color="#2a1608",
                    ha="center", va="center", zorder=33, path_effects=halo("#f6ecd0", 7))

    ax.add_patch(FancyBboxPatch((sx0, sy0), sw, sh, boxstyle="round,pad=0,rounding_size=14",
                                fc="#f6ebcc", ec=INK, lw=2.6, zorder=30, alpha=.96))
    bx = sx0 + 28; byy = sy0 + 58
    for i in range(4):
        ax.add_patch(Rectangle((bx + i * Lbar / 4, byy - 8), Lbar / 4, 16,
                               fc=INK if i % 2 == 0 else "#f8efd4", ec=INK, lw=1.8, zorder=31))
    labs = ["0", "25", "50", "75", "100 м"]
    for i in range(5):
        ax.text(bx + i * Lbar / 4, byy + 26, labs[i], fontproperties=FP(F_B, 22),
                color="#24130a", ha="center", va="center", zorder=32)
    ax.text(bx + Lbar / 2, sy0 + 18, "метры, север вверх", fontproperties=FP(F_I, 20),
            color="#4a2c14", ha="center", va="center", zorder=32)

    # frame
    ax.add_patch(Rectangle((MAP_RECT[0], MAP_RECT[1]), MW, MH, fc="none", ec=INK, lw=4, zorder=60))
    t = 30; sq = 60
    for (x0r, y0r, x1r, y1r) in [(M - t - 18, M - t - 18, W - M + t + 18, M - 18),
                                  (M - t - 18, H - M + 18, W - M + t + 18, H - M + t + 18)]:
        for i, xx in enumerate(np.arange(x0r, x1r, sq)):
            ax.add_patch(Rectangle((xx, y0r), min(sq, x1r - xx), y1r - y0r,
                                   fc="#c9a24e" if i % 2 else "#3a2614", ec="none", zorder=61))
    for (x0r, y0r, x1r, y1r) in [(M - t - 18, M - 18, M - 18, H - M + 18),
                                  (W - M + 18, M - 18, W - M + t + 18, H - M + 18)]:
        for i, yy in enumerate(np.arange(y0r, y1r, sq)):
            ax.add_patch(Rectangle((x0r, yy), x1r - x0r, min(sq, y1r - yy),
                                   fc="#c9a24e" if i % 2 else "#3a2614", ec="none", zorder=61))
    ax.add_patch(Rectangle((M - t - 18, M - t - 18), W - 2 * (M - t - 18), H - 2 * (M - t - 18),
                           fc="none", ec=INK, lw=3, zorder=62))
    ax.add_patch(Rectangle((M - 18, M - 18), W - 2 * (M - 18), H - 2 * (M - 18),
                           fc="none", ec=INK, lw=2, zorder=62))

    # audit
    conf = OC.audit(icons, names, obstacles=[], frame_rect=MAP_RECT,
                    reserved=[("картуш", box(*LEG_RECT)), ("легенда", box(*LEG_RECT))])
    # те же границы, что в раскладке (не завышать верх розы)
    if last_f - 8 < compass_top + SYM_H:
        conf.append(dict(kind="легенда-на-знаки/розу", a="легенда", b="условные знаки/роза",
                         area=round((compass_top + SYM_H) - (last_f - 8), 1)))
    from collections import Counter
    cnt = Counter(ic["n"] for ic in icons)
    for n, c in sorted(cnt.items()):
        if c != 1:
            conf.append(dict(kind="дубль-номера", a=f"№{n}", b=f"{c} раз", area=0))
    for n in range(1, 24):
        if cnt.get(n, 0) == 0:
            conf.append(dict(kind="нет-номера", a=f"№{n}", b="карта", area=0))
    for ic in icons:
        c = ic["geom"].centroid
        if not (MAP_RECT[0] < c.x < MAP_RECT[2] and MAP_RECT[1] < c.y < MAP_RECT[3]):
            conf.append(dict(kind="номер-вне-рамки", a=ic["name"], b="рамка", area=0))
    # маркеры не должны наезжать на кровли и ямы
    _hit = unary_union([g for g in (
        house_g + shed_g + [gg for _, gg in lm_g] + pit_mouths_g + pit_roofs_g
    ) if g is not None and not g.is_empty])
    ir = (R_NUM + 2) / S
    if not _hit.is_empty:
        for ic in icons:
            mx, my = ic["m"]
            disc = Point(mx, my).buffer(ir)
            if disc.intersects(_hit):
                inter = disc.intersection(_hit)
                area = float(inter.area) if not inter.is_empty else 0
                if area > 0.15:
                    conf.append(dict(kind="маркер-на-здание/яму", a=ic["name"], b="кровля/яма",
                                     area=round(area, 2)))
    legend_over = (ry - rr * 1.4) < ly0 + 8 or (sy0) < ly0 + 4
    if legend_over:
        conf.append(dict(kind="легенда-переполнена", a="легенда", b="низ панели", area=0))

    nconf = len(conf)
    txt = f"== карта Грибных Ям: конфликтов {nconf} =="
    if conf:
        for c in conf:
            txt += f"\n- {c['kind']}: {c.get('a')} × {c.get('b')}  area={c.get('area')}"
    os.makedirs(os.path.join(HERE, "overlap-check"), exist_ok=True)
    open(os.path.join(HERE, "overlap-check", "report-city-gribnye-yamy.txt"), "w").write(txt + "\n")
    print(txt)
    print(f"panel list_bottom={leg_bottom:.0f} compass_top={compass_top:.0f} gap={leg_bottom-compass_top:.0f}")

    out = os.path.join(HERE, "city-art")
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "gribnye-yamy.png"), dpi=dpi)
    plt.close(fig)
    im = Image.open(os.path.join(out, "gribnye-yamy.png")).convert("RGB")
    im.save(os.path.join(out, "gribnye-yamy.png"))
    im.save(os.path.join(out, "gribnye-yamy-full.jpg"), quality=90)
    pv = im.resize((2000, int(2000 * im.size[1] / im.size[0])), Image.LANCZOS)
    pv.save(os.path.join(out, "gribnye-yamy-preview.jpg"), quality=90)
    print(f"wrote {im.size[0]}×{im.size[1]}  S={S:.3f} px/m  panel {int(ly1-ly0)}px  conflicts={nconf}")
    return conf

if __name__ == "__main__":
    render(do_audit="--audit" in sys.argv)
