#!/usr/bin/env python3
"""Карта Лагеря Ничьих (черновик, не канон).
Данные: cities/lager-city.json (метры, x — восток, y — север; оси как в layout, без поворота).
Выход: city-art/lager.png, lager-full.jpg (q90), lager-preview.jpg;
       overlap-check/report-city-lager.txt
  python render_city_lager.py [--audit]
Не меняет render_city_prichal.py, render_city_mol.py, render_city_ryad.py и layout.json.
"""
import json, math, os, sys, random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MPoly, Circle, Rectangle, FancyBboxPatch, FancyArrowPatch, PathPatch
from matplotlib.collections import PatchCollection, LineCollection
from matplotlib.font_manager import FontProperties
import matplotlib.patheffects as pe
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter
from shapely.geometry import Polygon, LineString, Point, box, MultiPolygon
from shapely.ops import unary_union, nearest_points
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

D = json.load(open(os.path.join(HERE, "cities", "lager-city.json")))
XM0, XM1, YM0, YM1 = D["meta"]["extent"]
S = 2.20                      # px на метр (лагерь ~0,6 км, лист 0,9×0,9 км)
M = 96
LEG_W = 1120
MW, MH = int((XM1 - XM0) * S), int((YM1 - YM0) * S)
W = M + MW + 44 + LEG_W + M
H = M + MH + M
MAP_RECT = (M, M, M + MW, M + MH)
# легенда — компактная панель по верху правой колонки, без пустого поля
# высоту подгоняем после оценки содержимого; пока верх совпадает с картой
LEG_TOP = M + MH
def P(x, y): return (M + (x - XM0) * S, M + (y - YM0) * S)
def PP(pts): return [P(x, y) for x, y in pts]
INK = "#2a1a0c"
COL = D.get("color") or "#6b4524"
rnd = random.Random(11)

camp = Polygon(D["camp_outline"]).buffer(0)
road_ln = LineString(D["road"]["pts"])
road_g = road_ln.buffer(D["road"]["w"] / 2, cap_style=2, join_style=2)
paths = [(p, LineString(p["pts"])) for p in D["paths"]]
path_u = unary_union([ln.buffer(p["w"] / 2, cap_style=2, join_style=2) for p, ln in paths])
square = Polygon(D["square"]["poly"])
gate_yard = Polygon(D["gate_yard"])
inn_yard = Polygon(D["inn_yard"])
shrine_yard = Polygon(D["shrine_yard"])
pot_yard = Polygon(D["pot_yard"])
wells = [Point(x, y) for x, y in D["wells"]]
lms = [(l, Polygon(l["poly"])) for l in D["landmarks"]]
lm_u = unary_union([g.buffer(4) for _, g in lms])
street_u = unary_union([road_g, path_u])
open_yards = unary_union([square, gate_yard, inn_yard, shrine_yard, pot_yard])

def _rotbox(cx, cy, w, h, ang):
    g = box(-w / 2, -h / 2, w / 2, h / 2)
    return affinity.translate(affinity.rotate(g, ang, origin=(0, 0)), cx, cy)

def raster_base():
    """Пергамент + сухая суша, без моря. Внутри лагеря — убитая пыль."""
    rs = np.random.RandomState(5)
    img = np.zeros((H, W, 3), np.float32)
    par = np.array([236, 222, 186], np.float32)
    n = gaussian_filter(rs.randn((H + 7)//4, (W + 7)//4), 6); n = np.kron(n, np.ones((4, 4)))[:H, :W]
    n2 = gaussian_filter(rs.randn((H + 3)//2, (W + 3)//2), 1.2); n2 = np.kron(n2, np.ones((2, 2)))[:H, :W]
    img[:] = par
    img += (n * 90 + n2 * 10)[..., None] * np.array([1.0, 0.9, 0.7])
    def toimg(pts): return [(x_, H - y_) for x_, y_ in pts]
    # всё окно карты — суша
    field = np.array([186, 176, 118], np.float32)
    dust = np.array([210, 192, 150], np.float32)
    mk = Image.new("L", (W, H), 0); d = ImageDraw.Draw(mk)
    d.polygon(toimg(PP(list(camp.exterior.coords))), fill=255)
    campm = gaussian_filter(np.asarray(mk, np.float32) / 255.0, 5)[..., None]
    landcol = field * (1 - campm) + dust * campm
    landcol += (n * 70 + n2 * 14)[..., None] * np.array([1.0, 0.95, 0.75])
    x0, y0, x1, y1 = MAP_RECT
    win = np.zeros((H, W, 1), np.float32); win[H - y1:H - y0, x0:x1] = 1
    img = img * (1 - win) + landcol * win
    return np.clip(img, 0, 255).astype(np.uint8)

def zone_of(x, y):
    p = Point(x, y)
    if not camp.contains(p):
        return "out"
    # палаточный край: южная и юго-восточная кромка
    edge = camp.exterior.distance(p)
    if (y < -80 or x > 200) and edge < 70 and not square.buffer(20).contains(p) and not shrine_yard.buffer(8).contains(p):
        return "tents"
    if pot_yard.buffer(12).contains(p) or (y < -140 and x > 40 and edge > 50):
        return "yards"
    if gate_yard.buffer(8).contains(p) or inn_yard.buffer(6).contains(p):
        return "gate"
    if shrine_yard.buffer(8).contains(p):
        return "shrine"
    return "mix"

def make_huts():
    """Плотные хаотичные хибары; палатки — отдельно."""
    huts, tents = [], []
    reserved = unary_union([
        street_u.buffer(2),
        square.buffer(6),
        gate_yard.buffer(2),
        inn_yard.buffer(2),
        shrine_yard.buffer(4),
        pot_yard.buffer(3),
        lm_u,
        unary_union([w.buffer(10) for w in wells]),
        unary_union([Point(p[2], p[3]).buffer(16) for p in D["places"]]),
    ])
    free = camp.difference(reserved).buffer(-2)
    if free.is_empty:
        return huts, tents
    # хибары: нерегулярная решётка с сильным поворотом
    seen = set()
    for gx in np.arange(XM0, XM1, 16):
        for gy in np.arange(YM0, YM1, 16):
            z = zone_of(gx + 8, gy + 8)
            if z in ("out", "tents", "gate", "shrine"):
                continue
            cell = 22 if z == "yards" else 26
            gx2 = XM0 + int((gx - XM0) // cell) * cell
            gy2 = YM0 + int((gy - YM0) // cell) * cell
            key = (gx2, gy2, z)
            if key in seen:
                continue
            seen.add(key)
            if rnd.random() < (0.10 if z == "yards" else 0.22):
                continue
            cx = gx2 + cell * 0.5 + rnd.uniform(-4, 4)
            cy = gy2 + cell * 0.5 + rnd.uniform(-4, 4)
            if not free.contains(Point(cx, cy)):
                continue
            rsz = rnd.random()
            if rsz < 0.12:
                w, h = rnd.uniform(16, 24), rnd.uniform(7, 10)
            elif rsz < 0.24:
                w, h = rnd.uniform(5.5, 7.5), rnd.uniform(5.0, 7.0)
            elif z == "yards":
                w, h = rnd.uniform(9, 16), rnd.uniform(7, 13)
            else:
                w, h = rnd.uniform(7, 13), rnd.uniform(6, 11)
            ang = rnd.uniform(-42, 42)
            b = _rotbox(cx, cy, w, h, ang)
            got = free.intersection(b)
            for q in (got.geoms if hasattr(got, "geoms") else [got]):
                if q.geom_type == "Polygon" and q.area > 40:
                    huts.append(q)
    # палатки по кромке
    tries = 0
    while len(tents) < 130 and tries < 4000:
        tries += 1
        x = rnd.uniform(-160, 370)
        y = rnd.uniform(-330, 80)
        if zone_of(x, y) != "tents":
            continue
        if not free.contains(Point(x, y)):
            continue
        if any(math.hypot(x - tx, y - ty) < 11 for tx, ty, *_ in tents):
            continue
        ang = rnd.uniform(-40, 40)
        L = rnd.uniform(11, 17)
        tents.append((x, y, ang, L))
    return huts, tents

def make_stalls():
    """Ряды прилавков по краю базарной площади."""
    out = []
    ring = square.buffer(2).difference(square.buffer(-9))
    if ring.is_empty:
        return out
    # точки вдоль внешней границы площади, чуть внутрь
    ring_ln = square.exterior
    for d in np.arange(4, ring_ln.length - 4, 11):
        q = ring_ln.interpolate(d)
        nrm = ring_ln.interpolate(min(ring_ln.length, d + 1))
        ang = math.degrees(math.atan2(nrm.y - q.y, nrm.x - q.x))
        # сдвиг внутрь площади
        nxt = ring_ln.interpolate(min(ring_ln.length, d + 0.5))
        prv = ring_ln.interpolate(max(0, d - 0.5))
        tx, ty = nxt.x - prv.x, nxt.y - prv.y
        L = math.hypot(tx, ty) or 1
        # нормаль внутрь
        nx, ny = -ty / L, tx / L
        # проверить направление
        mid = Point(q.x + nx * 6, q.y + ny * 6)
        if not square.contains(mid):
            nx, ny = -nx, -ny
            mid = Point(q.x + nx * 6, q.y + ny * 6)
        if not square.contains(mid):
            continue
        if Point(mid.x, mid.y).distance(unary_union([Point(p[2], p[3]) for p in D["places"] if p[0] in (4, 5)])) < 18:
            continue
        b = _rotbox(mid.x, mid.y, 8.5, 4.2, ang)
        if square.buffer(1).contains(b.centroid):
            out.append(b)
    return out

def fields():
    """Сухие поля: нерегулярные четырёхугольники, не сетка одинаковых прямоугольников."""
    out = []
    map_box = box(XM0, YM0, XM1, YM1)
    zone = map_box.difference(camp.buffer(40)).difference(road_g.buffer(28))
    tries, target = 0, 22
    while len(out) < target and tries < 400:
        tries += 1
        w = rnd.uniform(70, 175)
        h = rnd.uniform(48, 140)
        x = rnd.uniform(XM0 - 20, XM1 - 40)
        y = rnd.uniform(YM0 - 20, YM1 - 40)
        ang = rnd.uniform(-34, 36)
        pts = []
        for sx, sy in ((0, 0), (1, 0), (1, 1), (0, 1)):
            pts.append((sx * w + rnd.uniform(-16, 16), sy * h + rnd.uniform(-14, 14)))
        poly = Polygon(pts)
        if poly.area < 2500 or not poly.is_valid:
            continue
        poly = affinity.rotate(affinity.translate(poly, x, y), ang, origin="centroid")
        poly = poly.intersection(map_box).buffer(0)
        if poly.is_empty or poly.geom_type not in ("Polygon", "MultiPolygon"):
            continue
        # берём крупнейший кусок, если клип разрезал
        cands = [poly] if poly.geom_type == "Polygon" else list(poly.geoms)
        cands = [q for q in cands if q.geom_type == "Polygon" and q.area > 2500]
        if not cands:
            continue
        q = max(cands, key=lambda g: g.area)
        if zone.contains(q) or (zone.intersection(q).area > 0.85 * q.area and q.distance(camp) > 30):
            # не наезжать на уже поставленные
            if any(q.distance(p) < 12 for p in out):
                continue
            out.append(q)
    return out

def trees(n=220, field_u=None):
    zone = box(XM0 + 30, YM0 + 30, XM1 - 30, YM1 - 30).difference(camp.buffer(16)).difference(road_g.buffer(22))
    if field_u is not None and not field_u.is_empty:
        zone = zone.difference(field_u.buffer(-10))  # внутри поля не ставим, по кромке можно
    pts = []
    b = zone.bounds
    tries = 0
    while len(pts) < n and tries < n * 40:
        tries += 1
        x = rnd.uniform(b[0], b[2]); y = rnd.uniform(b[1], b[3])
        if rnd.random() < 0.55 and pts:
            px_, py_ = rnd.choice(pts)
            x, y = px_ + rnd.gauss(0, 28), py_ + rnd.gauss(0, 28)
        if zone.contains(Point(x, y).buffer(14)):
            pts.append((x, y))
    # редкие деревья у святилища и по кромке дворов
    zi = camp.difference(street_u).difference(square).difference(lm_u).difference(gate_yard)
    t = 0
    while t < 40:
        t += 1
        x = rnd.uniform(200, 350); y = rnd.uniform(-20, 120)
        if zi.contains(Point(x, y).buffer(8)):
            pts.append((x, y))
    return pts

R_NUM = 36
def num_positions(reserved_geoms):
    items = []
    for i, rec in enumerate(D["places"]):
        n, name, x, y = rec
        items.append(dict(n=n, name=name, tx=x, ty=y, x=x, y=y, k=i))
    # здания: небольшой запас; радиус кружка уже учитывается в cg
    reserved_geoms = list(reserved_geoms) + [g.buffer(3) for _, g in lms]
    ok = camp.buffer(-R_NUM / S - 4)
    def _ok_has(p):
        return (not ok.is_empty) and ok.contains(p)
    for it in range(400):
        moved = False
        for a in items:
            fx = fy = 0.0
            for b in items:
                if a is b: continue
                dx, dy = a["x"] - b["x"], a["y"] - b["y"]; d = math.hypot(dx, dy)
                need = 2 * (R_NUM / S) + 8
                if d < need:
                    if d < 1e-6: dx, dy, d = 1.0, 0.3, 1.04
                    f = (need - d) / 2 + 0.5
                    fx += dx / d * f; fy += dy / d * f
            cg = Point(a["x"], a["y"]).buffer(R_NUM / S + 3)
            for g in reserved_geoms:
                if cg.intersects(g):
                    try:
                        nb = nearest_points(g, Point(a["x"], a["y"]))[0]
                    except Exception:
                        nb = g.centroid
                    vx, vy = a["x"] - nb.x, a["y"] - nb.y; vd = math.hypot(vx, vy) or 1
                    if g.contains(Point(a["x"], a["y"])):
                        vx, vy = -vx, -vy
                    fx += vx / vd * 8; fy += vy / vd * 8
            if not _ok_has(Point(a["x"], a["y"])):
                nb = nearest_points(ok if not ok.is_empty else camp, Point(a["x"], a["y"]))[0]
                fx += (nb.x - a["x"]) + 2; fy += (nb.y - a["y"])
            fx += (a["tx"] - a["x"]) * 0.02; fy += (a["ty"] - a["y"]) * 0.02
            if abs(fx) + abs(fy) > 0.3:
                a["x"] += max(-10, min(10, fx)); a["y"] += max(-10, min(10, fy)); moved = True
        if not moved:
            break
    return items

def text_box(cx, cy, t, f, px, pad=4):
    w, h = measure(t, f, px)
    return (cx - w / 2 - pad, cy - h / 2 - pad, cx + w / 2 + pad, cy + h / 2 + pad)

def draw_poly(ax, pts, **kw):
    ax.add_patch(MPoly(pts, closed=True, **kw))

def halo(c="#f6ecd0", w=7):
    return [pe.withStroke(linewidth=w, foreground=c)]

def arrow_glyph(ax, x, y, ang, col="#3a2410", L=90, tail=1.35):
    a = math.radians(ang); dx, dy = math.cos(a), math.sin(a); nx, ny = -dy, dx
    tip = (x, y); base = (x - dx * L, y - dy * L)
    pts = [tip, (base[0] + nx * 26, base[1] + ny * 26), (x - dx * L * 0.72, y - dy * L * 0.72), (base[0] - nx * 26, base[1] - ny * 26)]
    ax.add_patch(MPoly(pts, closed=True, fc="#f3e3bd", ec=col, lw=2.6, zorder=40))
    ax.plot([x - dx * L * 0.72, x - dx * L * tail], [y - dy * L * 0.72, y - dy * L * tail], color=col, lw=3, zorder=39, ls=(0, (6, 4)))


def draw_ze(ax, x, y, px, color="#2a1608", z=33):
    """Кириллическая З тем же шрифтом, весом и размером, что С/В/Ю — без декоративных штрихов."""
    ax.text(x, y, "З", fontproperties=FP(F_B, px), color=color,
            ha="center", va="center", zorder=z, path_effects=halo("#f6ecd0", 7))




def render(do_audit=False):
    dpi = 100
    fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi, facecolor="#ece0c0")
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    base = raster_base()
    ax.imshow(base, extent=(0, W, 0, H), origin="upper", zorder=0, interpolation="bilinear")
    clip = Rectangle((MAP_RECT[0], MAP_RECT[1]), MW, MH, transform=ax.transData)
    def clipit(a):
        a.set_clip_path(clip); return a

    # поля за лагерем
    flds = fields()
    fp, ffc = [], []
    for g in flds:
        fp.append(MPoly(PP(g.exterior.coords), closed=True))
        ffc.append(rnd.choice(["#c4b878", "#d0c48a", "#b8ac70", "#c8be84"]))
    if fp:
        clipit(ax.add_collection(PatchCollection(fp, facecolors=ffc, edgecolors="#8a7a48", linewidths=0.7, alpha=.55, zorder=1.2)))
        # лёгкие борозды
        fur = []
        for g in flds:
            rr = g.minimum_rotated_rectangle
            if rr.geom_type != "Polygon":
                continue
            c = list(rr.exterior.coords)
            e1 = math.dist(c[0], c[1]); e2 = math.dist(c[1], c[2])
            if e1 >= e2:
                along = (c[1][0] - c[0][0], c[1][1] - c[0][1])
                across = (c[2][0] - c[1][0], c[2][1] - c[1][1])
                o = c[0]
            else:
                along = (c[2][0] - c[1][0], c[2][1] - c[1][1])
                across = (c[1][0] - c[0][0], c[1][1] - c[0][1])
                o = c[0]
            al = math.hypot(*along) or 1; ac = math.hypot(*across) or 1
            for i in range(1, 5):
                t = i / 5
                a = (o[0] + across[0] * t + along[0] * 0.08, o[1] + across[1] * t + along[1] * 0.08)
                bpt = (o[0] + across[0] * t + along[0] * 0.92, o[1] + across[1] * t + along[1] * 0.92)
                fur.append([P(*a), P(*bpt)])
        if fur:
            clipit(ax.add_collection(LineCollection(fur, colors="#8a7a48", linewidths=0.5, alpha=.35, zorder=1.25)))

    # убитая земля внутри лагеря — чуть темнее контур
    draw_poly(ax, PP(list(camp.exterior.coords)), fc="#c9b38a", ec="none", alpha=.35, zorder=1.4)
    # открытые дворы и площадь
    for g, col in ((gate_yard, "#c4b080"), (inn_yard, "#c8b48a"), (shrine_yard, "#cbb890"),
                   (pot_yard, "#c0a878"), (square, "#d2c094")):
        draw_poly(ax, PP(list(g.exterior.coords)), fc=col, ec="#8a6a40", lw=0.8, alpha=.8, zorder=2.0)

    # дорога на Причал — до края полотна, строго внутри внутренней рамки (не на декоративную)
    rw = D["road"]["w"]
    map_box = box(XM0, YM0, XM1, YM1)

    def add_g(g, fc, ec, lw, z, alpha=1.0):
        if g is None or g.is_empty:
            return
        geoms = [g] if g.geom_type == "Polygon" else (list(g.geoms) if hasattr(g, "geoms") else [])
        for q in geoms:
            if q.geom_type != "Polygon" or q.area < 0.5:
                continue
            patch = MPoly(PP(list(q.exterior.coords)), closed=True, fc=fc, ec=ec, lw=lw,
                          alpha=alpha, zorder=z, joinstyle="round")
            clipit(ax.add_patch(patch))

    def clip_line(line):
        line.set_clip_path(clip)
        line.set_clip_on(True)
        return line

    road_clip = road_g.intersection(map_box).buffer(0)
    road_inner = road_ln.buffer(max(0.8, rw / 2 - 1.1), cap_style=2, join_style=2).intersection(map_box).buffer(0)
    add_g(road_clip, "#6d5332", "none", 0, 2.4)
    add_g(road_inner, "#d8c394", "none", 0, 2.5)
    # две колеи, обрезанные по полотну
    def _offset_pts(pts, off):
        out = []
        for i, (x, y) in enumerate(pts):
            if i == 0:
                x2, y2 = pts[1]
                tx, ty = x2 - x, y2 - y
            elif i == len(pts) - 1:
                x0, y0 = pts[i - 1]
                tx, ty = x - x0, y - y0
            else:
                x0, y0 = pts[i - 1]; x2, y2 = pts[i + 1]
                tx, ty = x2 - x0, y2 - y0
            L = math.hypot(tx, ty) or 1
            out.append((x - ty / L * off, y + tx / L * off))
        return out
    for off in (-2.6, 2.6):
        rp = _offset_pts(D["road"]["pts"], off)
        rut = LineString(rp).intersection(map_box)
        parts = [rut] if rut.geom_type == "LineString" else list(getattr(rut, "geoms", []))
        for part in parts:
            if part.is_empty or part.geom_type != "LineString" or part.length < 2:
                continue
            line, = ax.plot(*zip(*PP(list(part.coords))), color="#a88858", lw=1.8,
                            solid_capstyle="butt", solid_joinstyle="round", zorder=2.55, alpha=.8)
            clip_line(line)

    # кривые проходы (тоже клип по рамке)
    for pth, ln in paths:
        outer = ln.buffer(pth["w"] / 2 + 0.7, cap_style=2, join_style=2).intersection(map_box)
        inner = ln.buffer(pth["w"] / 2, cap_style=2, join_style=2).intersection(map_box)
        add_g(outer, "#6a5230", "none", 0, 2.6)
        add_g(inner, "#d4c29a", "none", 0, 2.7)

    # деревья (до домов, тень)
    fld_u = unary_union(flds) if flds else Polygon()
    tp = trees(field_u=fld_u)
    for x, y in tp:
        clipit(ax.add_patch(Circle(P(x + 5, y - 6), 13, fc="#203214", ec="none", alpha=.32, zorder=3.1)))
    clipit(ax.add_collection(PatchCollection(
        [Circle(P(x, y), rnd.uniform(10, 16)) for x, y in tp],
        facecolors=[rnd.choice(["#4f7a35", "#5f8a3c", "#3f6a2c", "#6e9346"]) for _ in tp],
        edgecolors="#23361a", linewidths=0.9, zorder=3.2)))

    # хибары и палатки
    hs, tents = make_huts()
    roofs = ["#8a5a40", "#7a4e38", "#6a4a38", "#9a7a58", "#7f6a58", "#8a6a50",
             "#6a5040", "#a08060", "#74503a", "#8e6a48", "#b08a68", "#5a4030"]
    if hs:
        shadow = [MPoly(PP(affinity.translate(h, 4, -4).exterior.coords), closed=True) for h in hs]
        ax.add_collection(PatchCollection(shadow, facecolors="#2b1a0c", edgecolors="none", alpha=.28, zorder=5.4))
        ax.add_collection(PatchCollection(
            [MPoly(PP(h.exterior.coords), closed=True) for h in hs],
            facecolors=[rnd.choice(roofs) for _ in hs], edgecolors="#3a2212", linewidths=0.8, zorder=5.5))
        rl = []
        for h in hs:
            b = h.minimum_rotated_rectangle
            if b.geom_type != "Polygon":
                continue
            c = list(b.exterior.coords)
            e1 = math.dist(c[0], c[1]); e2 = math.dist(c[1], c[2])
            if e1 >= e2:
                a_, b_ = ((c[1][0] + c[2][0]) / 2, (c[1][1] + c[2][1]) / 2), ((c[3][0] + c[0][0]) / 2, (c[3][1] + c[0][1]) / 2)
            else:
                a_, b_ = ((c[0][0] + c[1][0]) / 2, (c[0][1] + c[1][1]) / 2), ((c[2][0] + c[3][0]) / 2, (c[2][1] + c[3][1]) / 2)
            rl.append([P(*a_), P(*b_)])
        ax.add_collection(LineCollection(rl, colors="#e8d0b0", linewidths=0.7, alpha=.45, zorder=5.6))

    # палатки: холщовые «миндалины» с шестом
    for x, y, ang, L in tents:
        a = math.radians(ang)
        dx, dy = math.cos(a), math.sin(a)
        nx, ny = -dy, dx
        # тень
        sh = [(x + dx * L * 0.55 + 2, y + dy * L * 0.55 - 2),
              (x + nx * L * 0.36 + 2, y + ny * L * 0.36 - 2),
              (x - dx * L * 0.50 + 2, y - dy * L * 0.50 - 2),
              (x - nx * L * 0.36 + 2, y - ny * L * 0.36 - 2)]
        draw_poly(ax, PP(sh), fc="#2b1a0c", ec="none", alpha=.25, zorder=5.64)
        # холщовый ромб, темнее пыли дворов
        pts = [
            (x + dx * L * 0.55, y + dy * L * 0.55),
            (x + nx * L * 0.34, y + ny * L * 0.34),
            (x - dx * L * 0.48, y - dy * L * 0.48),
            (x - nx * L * 0.34, y - ny * L * 0.34),
        ]
        col = rnd.choice(["#c4a060", "#b89458", "#d0ac70", "#a88850", "#c8a068", "#b0894a"])
        draw_poly(ax, PP(pts), fc=col, ec="#3a2410", lw=1.3, zorder=5.65)
        # конёк и шест
        ax.plot(*zip(P(x - dx * L * 0.40, y - dy * L * 0.40), P(x + dx * L * 0.50, y + dy * L * 0.50)),
                color="#5a3a18", lw=1.5, zorder=5.66)
        ax.add_patch(Circle(P(x + dx * L * 0.08, y + dy * L * 0.08), 1.6, fc="#3a2a18", ec="none", zorder=5.67))

    # прилавки базара
    stalls = make_stalls()
    stall_cols = ["#b9553a", "#d1a043", "#7a8a5a", "#c9c0a8", "#a87848", "#8a6a40"]
    for st in stalls:
        draw_poly(ax, PP(list(st.exterior.coords)), fc=rnd.choice(stall_cols), ec="#3a2410", lw=0.8, zorder=5.7)

    # важные здания
    kind_col = {
        "watch": "#7a5230", "cage": "#5a4a3a", "inn": "#8a5a38",
        "office": "#7a6a50", "cashier": "#8a7a48", "tavern": "#8a4830",
        "shrine": "#d8c9a4", "infirmary": "#c4b090", "scribe": "#7a6e58",
    }
    for l, g in lms:
        k = l["kind"]
        draw_poly(ax, PP(affinity.translate(g, 5, -5).exterior.coords), fc="#2b1a0c", ec="none", alpha=.30, zorder=5.75)
        draw_poly(ax, PP(list(g.exterior.coords)), fc=kind_col.get(k, "#8a6a48"), ec=INK, lw=1.8, zorder=5.8)
        b = g.bounds
        # конёк
        rr = g.minimum_rotated_rectangle
        if rr.geom_type == "Polygon":
            c = list(rr.exterior.coords)
            e1 = math.dist(c[0], c[1]); e2 = math.dist(c[1], c[2])
            if e1 >= e2:
                a_, b_ = ((c[1][0] + c[2][0]) / 2, (c[1][1] + c[2][1]) / 2), ((c[3][0] + c[0][0]) / 2, (c[3][1] + c[0][1]) / 2)
            else:
                a_, b_ = ((c[0][0] + c[1][0]) / 2, (c[0][1] + c[1][1]) / 2), ((c[2][0] + c[3][0]) / 2, (c[2][1] + c[3][1]) / 2)
            ridge = "#f0dcc0" if k in ("shrine", "infirmary") else "#e0c090"
            ax.plot(*zip(P(*a_), P(*b_)), color=ridge, lw=1.4, zorder=5.85)
        if k == "cage":
            # решётка
            for i in range(1, 4):
                t = i / 4
                x0 = b[0] + t * (b[2] - b[0]); y0 = b[1]; x1 = x0; y1 = b[3]
                ax.plot(*zip(P(x0, y0), P(x1, y1)), color="#2a1a0c", lw=1.1, zorder=5.9)
        if k == "shrine":
            # простой щипец и чаша-намёк: маленький кружок у входа
            cx, cy = g.centroid.x, g.centroid.y
            ax.add_patch(Circle(P(cx, cy), 5, fc="#efe6d0", ec=INK, lw=1.0, zorder=5.92))
        if k == "tavern":
            # намёк на заднюю комнату — внутренний шов
            cx = (b[0] + b[2]) / 2
            ax.plot(*zip(P(cx, b[1] + 4), P(cx, b[3] - 4)), color="#5a2e1c", lw=1.2, zorder=5.88)

    # телеги во дворе «Девятнадцатой»
    for wg in D.get("wagons") or []:
        g = _rotbox(wg["c"][0], wg["c"][1], wg["L"], wg["L"] * 0.42, wg["ang"])
        draw_poly(ax, PP(list(g.exterior.coords)), fc="#6a4a30", ec="#2a170a", lw=1.0, zorder=5.86)
        # колёса
        a = math.radians(wg["ang"])
        dx, dy = math.cos(a), math.sin(a)
        nx, ny = -dy, dx
        L = wg["L"]
        for sx, sy in ((-0.32, 0.28), (0.32, 0.28), (-0.32, -0.28), (0.32, -0.28)):
            wx = wg["c"][0] + dx * (sx * L) + nx * (sy * L)
            wy = wg["c"][1] + dy * (sx * L) + ny * (sy * L)
            ax.add_patch(Circle(P(wx, wy), 3.2, fc="#3a2a18", ec="#1e1208", lw=0.6, zorder=5.87))

    # общий котёл — очаг во дворе
    pc = pot_yard.centroid
    ax.add_patch(Circle(P(pc.x + 2, pc.y - 2), 9, fc="#2b1a0c", alpha=.3, zorder=5.9))
    ax.add_patch(Circle(P(pc.x, pc.y), 8, fc="#5a4030", ec=INK, lw=1.6, zorder=5.92))
    ax.add_patch(Circle(P(pc.x, pc.y), 4.5, fc="#3a2a20", ec="#1e1208", lw=1.0, zorder=5.93))

    # колодцы
    for w in wells:
        cx, cy = P(w.x, w.y)
        ax.add_patch(Circle((cx + 3, cy - 3), 11, fc="#2b1a0c", alpha=.3, zorder=5.9))
        ax.add_patch(Circle((cx, cy), 10, fc="#8a7a60", ec=INK, lw=1.8, zorder=5.94))
        ax.add_patch(Circle((cx, cy), 6, fc="#6a8a8c", ec="#2a1a0c", lw=1.2, zorder=5.95))
        ax.plot([cx - 7, cx + 7], [cy, cy], color="#3a2410", lw=2.0, zorder=5.96)

    # плетни у ворот (разрозненные, не стена)
    for seg in D.get("wattles") or []:
        ax.plot(*zip(*PP(seg)), color="#4a3218", lw=4.0, zorder=6.2, solid_joinstyle="round", solid_capstyle="round")
        ax.plot(*zip(*PP(seg)), color="#7a5a30", lw=2.2, zorder=6.25, solid_joinstyle="round", solid_capstyle="round")
        ln = LineString(seg)
        for d in np.arange(0, ln.length, 4.5):
            q = ln.interpolate(d)
            ax.add_patch(Circle(P(q.x, q.y), 2.2, fc="#4a2e16", ec="#1e1208", lw=0.5, zorder=6.3))

    # рогатки
    for ch in D.get("chevaux") or []:
        cx, cy = ch["c"]; ang = ch["ang"]
        a = math.radians(ang)
        for da in (0, 70):
            aa = a + math.radians(da)
            dx, dy = math.cos(aa) * 7, math.sin(aa) * 7
            ax.plot(*zip(P(cx - dx, cy - dy), P(cx + dx, cy + dy)), color="#3a2410", lw=2.4, zorder=6.35)
        ax.add_patch(Circle(P(cx, cy), 2.4, fc="#4a2e16", ec="#1e1208", lw=0.6, zorder=6.36))

    # ---------------- указатель
    names = []
    reserved_map = []
    for a in D["arrows"]:
        x, y = a["at"]; cx, cy = P(x, y)
        side = a["side"]
        ang = {"N": 90, "S": -90, "E": 0, "SE": -42, "NW": 135, "W": 180}[side]
        tip = (min(max(cx, MAP_RECT[0] + 40), MAP_RECT[2] - 40),
               min(max(cy, MAP_RECT[1] + 40), MAP_RECT[3] - 40))
        arrow_glyph(ax, tip[0], tip[1], ang, tail=1.15)
        # те же слова, три короткие строки — в западной полосе, не на дороге
        if side == "NW":
            label = "к Звёздному\nПричалу\n~19,8 км"
            fpx = 32
            w_, h_ = measure(label, F_BI, fpx)
            ty = tip[1] - 36 - h_ / 2
            my = (ty - M) / S + YM0
            road_x = 40 - my  # центр дороги (x + y = 40)
            road_px = M + (road_x - XM0) * S
            left = MAP_RECT[0] + 10
            right = road_px - D["road"]["w"] / 2 * S - 10
            while w_ > (right - left) - 6 and fpx > 24:
                fpx -= 1
                w_, h_ = measure(label, F_BI, fpx)
                ty = tip[1] - 36 - h_ / 2
            tx = (left + right) / 2
            tx = min(max(tx, left + w_ / 2 + 2), right - w_ / 2 - 2)
        else:
            label = a["text"]
            fpx = 36
            w_, h_ = measure(label, F_BI, fpx)
            tx, ty = tip[0] - 80 - w_ / 2, tip[1] + 40
        ax.text(tx, ty, label, fontproperties=FP(F_BI, fpx), color="#2a170a",
                ha="center", va="center", zorder=41, linespacing=1.08, path_effects=halo("#f6ecd0", 8))
        r = text_box(tx, ty, label, F_BI, fpx, 4)
        names.append(dict(text=a["text"], rect=r, leader=None, pad=(0, 0)))
        reserved_map.append(box(*r))
        reserved_map.append(Point(tip).buffer(110))

    # картуш перенесён под легенду (правая колонка), на карте его нет
    title = D["meta"]["title"]
    sub = D["meta"]["subtitle"].replace(" · ", "\n")

    # номера
    reserved_px = list(reserved_map)
    def px2m(g):
        return affinity.translate(affinity.scale(g, 1 / S, 1 / S, origin=(0, 0)), XM0 - M / S, YM0 - M / S)
    reserved_m = [px2m(g) for g in reserved_px]
    items = num_positions(reserved_m)
    icons = []
    for it in items:
        cx, cy = P(it["x"], it["y"]); tx, ty = P(it["tx"], it["ty"])
        if math.hypot(cx - tx, cy - ty) > R_NUM * 0.8:
            ax.plot([tx, cx], [ty, cy], color="#1e1208", lw=2.2, zorder=49)
            ax.add_patch(Circle((tx, ty), 6, fc="#1e1208", ec="#f6ecd0", lw=1.4, zorder=49.5))
        ax.add_patch(Circle((cx + 3, cy - 3), R_NUM + 3, fc="#1a1006", alpha=.4, ec="none", zorder=49.6))
        ax.add_patch(Circle((cx, cy), R_NUM + 3, fc="#fbf3dc", ec="#1e1208", lw=2.2, zorder=50))
        ax.add_patch(Circle((cx, cy), R_NUM - 2, fc=COL, ec="none", zorder=50.5))
        ax.text(cx, cy - 1, str(it["n"]), fontproperties=FP(F_B, 40), color="white",
                ha="center", va="center", zorder=51)
        icons.append(dict(id=f"n{it['k']}", name=f"№{it['n']} {it['name']}",
                          geom=Point(cx, cy).buffer(R_NUM + 3, 24), m=(it["x"], it["y"]), n=it["n"]))

    # ---------------- легенда (компактная, одна колонка, без пустого поля)
    def wrap_lab(s, f, px, maxw):
        if measure(s, f, px)[0] <= maxw:
            return s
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

    keys = [
        ("road", "Дорога на Причал"),
        ("path", "Кривой проход"),
        ("hut", "Хибара / двор"),
        ("tent", "Палатка"),
        ("well", "Колодец"),
        ("wattle", "Плетень / рогатка у ворот"),
        ("arrow", "Указатель к месту за листом"),
    ]
    name_fpx = 40
    maxw = LEG_W - 160
    rr = 112
    scale_h = 150
    nkey_rows = (len(keys) + 1) // 2
    # одна панель на всю высоту карты: заголовок (картуш), места, ключ, роза и линейка
    lx0 = M + MW + 44
    lx1 = W - M
    ly0 = M
    ly1 = M + MH
    LEG_RECT = (lx0, ly0, lx1, ly1)
    cart = LEG_RECT

    ax.add_patch(FancyBboxPatch((lx0 + 10, ly0 - 10), lx1 - lx0, ly1 - ly0, boxstyle="round,pad=0,rounding_size=18",
                                fc="#1a1208", alpha=.28, ec="none", zorder=20))
    ax.add_patch(FancyBboxPatch((lx0, ly0), lx1 - lx0, ly1 - ly0, boxstyle="round,pad=0,rounding_size=18",
                                fc="#f7ebc9", ec=INK, lw=3.4, zorder=21))
    ax.add_patch(FancyBboxPatch((lx0 + 12, ly0 + 12), lx1 - lx0 - 24, ly1 - ly0 - 24, boxstyle="round,pad=0,rounding_size=12",
                                fc="none", ec="#8a5a2a", lw=1.5, zorder=22))

    # заголовок — бывший картуш, сверху, плотно
    _, sub_h = measure(sub, F_I, 26)
    ax.text((lx0 + lx1) / 2, ly1 - 62, title, fontproperties=FP(F_TITLE, 80),
            color="#2a1608", ha="center", va="center", zorder=23)
    ax.text((lx0 + lx1) / 2, ly1 - 62 - 50 - sub_h / 2, sub, fontproperties=FP(F_I, 26),
            color="#4a2c14", ha="center", va="center", zorder=23, linespacing=1.2)
    head_end = ly1 - 62 - 50 - sub_h - 16
    ax.plot([lx0 + 50, lx1 - 50], [head_end, head_end], color="#8a5a2a", lw=1.6, zorder=23)
    ax.text((lx0 + lx1) / 2, head_end - 36, "Места лагеря", fontproperties=FP(F_TITLE, 52),
            color="#2a1608", ha="center", va="center", zorder=23)
    list_top = head_end - 108

    # роза и линейка — у низа панели, заранее, чтобы растянуть список
    rx = lx0 + 250
    ry = ly0 + 56 + rr * 1.45
    compass_top = ry + rr * 1.40 + 10
    key_h = 24 + nkey_rows * 52 + 16
    key_top = compass_top + key_h

    # шаг строк списка — заполняет место между заголовком и ключом, без пустого поля
    extras = 0
    for rec in D["places"]:
        lab = wrap_lab(rec[1], F_R, name_fpx, maxw)
        extras += lab.count("\n") * (name_fpx * 0.9)
    npl = len(D["places"])
    rowh = (list_top - key_top - 10 - extras) / max(1, npl)
    rowh = max(68, min(126, rowh))

    y = list_top
    x0 = lx0 + 40
    for rec in D["places"]:
        n, name = rec[0], rec[1]
        lab = wrap_lab(name, F_R, name_fpx, maxw)
        extra = lab.count("\n")
        if extra:
            y -= 6
        cx = x0 + 28
        ax.add_patch(Circle((cx, y), 28, fc="#fbf3dc", ec="#1e1208", lw=1.8, zorder=23))
        ax.add_patch(Circle((cx, y), 24, fc=COL, ec="none", zorder=23.5))
        ax.text(cx, y - 1, str(n), fontproperties=FP(F_B, 30), color="white",
                ha="center", va="center", zorder=24)
        ax.text(x0 + 66, y, lab, fontproperties=FP(F_R, name_fpx), color="#24130a",
                ha="left", va="center", zorder=24, linespacing=1.05)
        y -= rowh + extra * (name_fpx * 0.9)

    y -= 8
    # ключ сразу над розой, без дыры и без наезда
    y = min(y, key_top)
    ax.plot([lx0 + 50, lx1 - 50], [y + 22, y + 22], color="#8a5a2a", lw=1.2, zorder=23)
    y -= 28
    ycol = y
    for ki, (kind, lab) in enumerate(keys):
        kx = lx0 + 46 + (ki % 2) * ((lx1 - lx0) / 2 - 10)
        ky = ycol - (ki // 2) * 52
        if kind == "road":
            ax.plot([kx, kx + 58], [ky, ky], color="#6d5332", lw=14, zorder=23)
            ax.plot([kx, kx + 58], [ky, ky], color="#d8c394", lw=10, zorder=23.2)
        elif kind == "path":
            ax.plot([kx, kx + 58], [ky, ky], color="#6a5230", lw=8, zorder=23)
            ax.plot([kx, kx + 58], [ky, ky], color="#d4c29a", lw=5, zorder=23.2)
        elif kind == "hut":
            ax.add_patch(Rectangle((kx + 8, ky - 10), 40, 20, fc="#8a5a40", ec="#3a2212", lw=1.2, zorder=23))
        elif kind == "tent":
            ax.add_patch(MPoly([(kx + 4, ky - 8), (kx + 30, ky + 12), (kx + 56, ky - 8)],
                               fc="#c4a060", ec="#3a2410", lw=1.3, zorder=23))
        elif kind == "well":
            ax.add_patch(Circle((kx + 30, ky), 11, fc="#8a7a60", ec=INK, lw=1.4, zorder=23))
            ax.add_patch(Circle((kx + 30, ky), 6, fc="#6a8a8c", ec="#2a1a0c", lw=1.0, zorder=23.2))
        elif kind == "wattle":
            ax.plot([kx, kx + 58], [ky, ky], color="#4a3218", lw=4.0, zorder=23)
            ax.plot([kx + 12, kx + 24], [ky - 8, ky + 8], color="#3a2410", lw=2.0, zorder=23.2)
            ax.plot([kx + 24, kx + 36], [ky + 8, ky - 8], color="#3a2410", lw=2.0, zorder=23.2)
        elif kind == "arrow":
            ax.add_patch(MPoly([(kx + 58, ky), (kx + 26, ky + 14), (kx + 34, ky), (kx + 26, ky - 14)],
                               fc="#f3e3bd", ec="#3a2410", lw=2, zorder=23))
        ax.text(kx + 70, ky, lab, fontproperties=FP(F_R, 28), color="#24130a",
                ha="left", va="center", zorder=24)
    n_rows = (len(keys) + 1) // 2
    leg_bottom = ycol - (n_rows - 1) * 52 - 28

    # роза и линейка — внизу панели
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
            draw_ze(ax, lx, ly, 44, color="#2a1608", z=33)
        else:
            ax.text(lx, ly, tlab, fontproperties=FP(F_B, 44), color="#2a1608",
                    ha="center", va="center", zorder=33, path_effects=halo("#f6ecd0", 7))

    scale_m = 200
    Lbar = scale_m * S
    sx0 = rx + rr * 1.55
    sy0 = ry - 70
    sw = min(lx1 - 36 - sx0, Lbar + 140)
    sh = 140
    ax.add_patch(FancyBboxPatch((sx0, sy0), sw, sh, boxstyle="round,pad=0,rounding_size=14",
                                fc="#f6ebcc", ec=INK, lw=2.6, zorder=30, alpha=.96))
    bx = sx0 + 50; byy = sy0 + 72
    for i in range(4):
        ax.add_patch(Rectangle((bx + i * Lbar / 4, byy - 9), Lbar / 4, 18,
                               fc=INK if i % 2 == 0 else "#f8efd4", ec=INK, lw=2, zorder=31))
    labs = ["0", "50", "100", "150", "200 м"]
    for i in range(5):
        ax.text(bx + i * Lbar / 4, byy + 30, labs[i], fontproperties=FP(F_B, 24),
                color="#24130a", ha="center", va="center", zorder=32)
    ax.text(bx + Lbar / 2, sy0 + 22, "лагерь ~ 0,6 км в поперечнике", fontproperties=FP(F_I, 24),
            color="#4a2c14", ha="center", va="center", zorder=32)

    # рамка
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

    # аудит
    conf = OC.audit(icons, names, obstacles=[], frame_rect=MAP_RECT,
                    reserved=[("картуш", box(*cart)), ("легенда", box(*LEG_RECT))])
    # легенда не наезжает на розу/линейку
    if leg_bottom < ry + rr * 1.5 + 16:
        conf.append(dict(kind="легенда-на-розу/линейку", a="легенда", b="роза/линейка",
                         area=round(ry + rr * 1.5 + 16 - leg_bottom, 1)))
    # номера должны оставаться в окне карты и в лагере (или на его кромке)
    for ic in icons:
        c = ic["geom"].centroid
        if not (MAP_RECT[0] < c.x < MAP_RECT[2] and MAP_RECT[1] < c.y < MAP_RECT[3]):
            conf.append(dict(kind="номер-вне-рамки", a=ic["name"], b="рамка", area=0))
    legend_over = (ry - rr * 1.4) < ly0 + 8 or (sy0) < ly0 + 4
    if legend_over:
        conf.append(dict(kind="легенда-переполнена", a="легенда", b="низ панели", area=0))

    nconf = len(conf)
    txt = f"== карта Лагеря Ничьих: конфликтов {nconf} =="
    if conf:
        for c in conf:
            txt += f"\n- {c['kind']}: {c.get('a')} × {c.get('b')}  area={c.get('area')}"
    os.makedirs(os.path.join(HERE, "overlap-check"), exist_ok=True)
    open(os.path.join(HERE, "overlap-check", "report-city-lager.txt"), "w").write(txt + "\n")
    print(txt)

    out = os.path.join(HERE, "city-art")
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "lager.png"), dpi=dpi)
    plt.close(fig)
    im = Image.open(os.path.join(out, "lager.png")).convert("RGB")
    im.save(os.path.join(out, "lager.png"))  # без альфы, как у других городов
    im.save(os.path.join(out, "lager-full.jpg"), quality=90)
    pv = im.resize((2000, int(2000 * im.size[1] / im.size[0])), Image.LANCZOS)
    pv.save(os.path.join(out, "lager-preview.jpg"), quality=90)
    print(f"wrote {im.size[0]}×{im.size[1]}  panel {int(ly1-ly0)}px  conflicts={nconf}")
    if do_audit:
        return conf
    return conf

if __name__ == "__main__":
    render(do_audit="--audit" in sys.argv)
