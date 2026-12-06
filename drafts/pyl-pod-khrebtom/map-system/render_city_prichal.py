#!/usr/bin/env python3
"""Карта города Звёздный Причал (черновик, не канон).
Данные: cities/prichal-city.json (метры от центра города, x — восток, y — север).
Выход: city-art/prichal.png, prichal-full.jpg (q90), prichal-preview.jpg; отчёт аудита overlap-check/report-city-prichal.txt
  python render_city_prichal.py [--audit]
"""
import json, math, os, sys, random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MPoly, Circle, Rectangle, FancyBboxPatch, PathPatch
from matplotlib.collections import PatchCollection, LineCollection
from matplotlib.font_manager import FontProperties
import matplotlib.patheffects as pe
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.ndimage import distance_transform_edt, gaussian_filter
from shapely.geometry import Polygon, LineString, Point, box, MultiPolygon
from shapely.ops import unary_union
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
def FP(f, px): return FontProperties(fname=f, size=px * 0.72)   # px -> pt при dpi=100
_pf = {}
def measure(t, f, px):
    k = (f, px)
    if k not in _pf: _pf[k] = ImageFont.truetype(f, px)
    ws, hs = [], []
    for line in t.split("\n"):
        b = _pf[k].getbbox(line or " ")
        ws.append(b[2] - b[0]); hs.append(px * 1.18)
    return max(ws), sum(hs)

D = json.load(open(os.path.join(HERE, "cities", "prichal-city.json")))
XM0, XM1, YM0, YM1 = D["meta"]["extent"]
S = 1.0                       # px на метр
M = 96                        # поле рамки
LEG_W = 1700
MW, MH = int((XM1 - XM0) * S), int((YM1 - YM0) * S)
W = M + MW + 44 + LEG_W + M
H = M + MH + M
MAP_RECT = (M, M, M + MW, M + MH)            # в px, y вверх (matplotlib)
LEG_RECT = (M + MW + 44, M, W - M, M + MH)
def P(x, y): return (M + (x - XM0) * S, M + (y - YM0) * S)
def PP(pts): return [P(x, y) for x, y in pts]
INK = "#2a1a0c"
rnd = random.Random(7)

# ------------------------------------------------------------------ геометрия
coast = D["coast"]
land = Polygon([(x, y) for x, y in coast] + [(XM1 + 50, YM1 + 50), (XM1 + 50, YM0 - 50)]).buffer(0)
land = land.intersection(box(XM0 - 50, YM0 - 50, XM1 + 50, YM1 + 50))
wall_line = LineString(D["wall"])
inside = Polygon(D["wall"] + [(x, y) for x, y in reversed(coast) if D["wall"][-1][1] <= y <= D["wall"][0][1]]).buffer(0).intersection(land)
streets = [(s, LineString(s["pts"])) for s in D["streets"]]
street_u = unary_union([ln.buffer(s["w"] / 2 + 6, cap_style=2) for s, ln in streets])
squares = [Polygon(q["poly"]) for q in D["squares"]]
lms = []
for l in D["landmarks"]:
    g = Point(l["c"]).buffer(l["r"]) if l["kind"] == "temple" else Polygon(l["poly"])
    lms.append((l, g))
lm_u = unary_union([g.buffer(14) for _, g in lms])
mole_g = unary_union([LineString(m).buffer(14) for m in D["moles"]])
pier_g = unary_union([LineString([a, b]).buffer(w / 2, cap_style=2) for a, b, w in D["piers"]])
stream = LineString(D["stream"])
gardens = [Polygon(g["poly"]) for g in D.get("gardens", [])]
garden_u = unary_union(gardens) if gardens else Polygon()
# каменная набережная: полоса ~100 м от уреза вдоль городского берега
quay = land.difference(land.buffer(-102)).intersection(inside.buffer(80))
if quay.is_empty: quay = Polygon()

DCOL = {k: v["color"] for k, v in D["districts"].items()}

# ------------------------------------------------------------------ растр: пергамент, море, суша
def raster_base():
    rs = np.random.RandomState(3)
    img = np.zeros((H, W, 3), np.float32)
    par = np.array([236, 222, 186], np.float32)
    n = gaussian_filter(rs.randn(H // 4, W // 4), 6); n = np.kron(n, np.ones((4, 4)))[:H, :W]
    n2 = gaussian_filter(rs.randn(H // 2, W // 2), 1.2); n2 = np.kron(n2, np.ones((2, 2)))[:H, :W]
    img[:] = par
    img += (n * 90 + n2 * 10)[..., None] * np.array([1.0, 0.9, 0.7])
    # маска суши в px (y вниз для PIL)
    def toimg(pts): return [(x_, H - y_) for x_, y_ in pts]
    mk = Image.new("L", (W, H), 0); d = ImageDraw.Draw(mk)
    geoms = land.geoms if land.geom_type == "MultiPolygon" else [land]
    for g in geoms: d.polygon(toimg(PP(g.exterior.coords)), fill=255)
    for m in D["moles"]: d.line(toimg(PP(m)), fill=255, width=int(24 * S))
    landm = np.asarray(mk, np.float32) / 255.0
    sea = 1 - landm
    dist = distance_transform_edt(sea > 0.5)
    t = np.clip(dist / 600.0, 0, 1)[..., None]
    shallow = np.array([118, 182, 196], np.float32); deep = np.array([34, 92, 128], np.float32)
    seacol = shallow * (1 - t) + deep * t
    seacol += (n * 60)[..., None] * np.array([0.5, 0.8, 1.0])
    foam = np.exp(-dist / 7.0)[..., None] * 0.7
    seacol = seacol * (1 - foam) + np.array([232, 244, 240]) * foam
    # суша
    ins = Image.new("L", (W, H), 0); d2 = ImageDraw.Draw(ins)
    d2.polygon(toimg(PP(inside.exterior.coords)), fill=255)
    insm = gaussian_filter(np.asarray(ins, np.float32) / 255.0, 6)[..., None]
    green = np.array([168, 176, 112], np.float32); town = np.array([214, 198, 158], np.float32)
    landcol = green * (1 - insm) + town * insm
    landcol += (n * 70 + n2 * 14)[..., None] * np.array([1.0, 0.95, 0.75])
    lm3 = gaussian_filter(landm, 1.0)[..., None]
    mapcol = landcol * lm3 + seacol * (1 - lm3)
    # окно карты
    x0, y0, x1, y1 = MAP_RECT
    win = np.zeros((H, W, 1), np.float32); win[H - y1:H - y0, x0:x1] = 1
    img = img * (1 - win) + mapcol * win
    return np.clip(img, 0, 255).astype(np.uint8), dist

# ------------------------------------------------------------------ кварталы
def zone_of(x, y):
    if x < -200 and y < -900: return "tikhaya"
    if -900 < x < 80 and 80 < y < 1200: return "rospis"
    if -900 < x < 80 and -900 < y < 80: return "market"
    if 50 < x < 1500 and -1200 < y < -40: return "nposad"
    if x < -700: return "port"
    return "posad"

ZPAR = {
    "tikhaya": dict(cell=96, skip=0.50, ks=(1, 1, 1, 2), gap=12, rot=16),
    "rospis":  dict(cell=90, skip=0.42, ks=(1, 1, 2),    gap=11, rot=14),
    "market":  dict(cell=62, skip=0.16, ks=(1, 2, 2),    gap=5,  rot=8),
    "nposad":  dict(cell=40, skip=0.03, ks=(2, 2, 3, 3), gap=2,  rot=5),
    "port":    dict(cell=70, skip=0.20, ks=(1, 2, 2),    gap=7,  rot=10),
    "posad":   dict(cell=66, skip=0.20, ks=(1, 2, 2, 3), gap=6,  rot=10),
}

def make_blocks():
    """Кварталы разной формы и плотности: просторнее у Росписи и Тихой Воды, теснее в Нижнем посаде; дворы, сады."""
    out, courtyards, extra_gardens = [], [], []
    free = inside.difference(street_u).difference(unary_union([q.buffer(10) for q in squares])).difference(lm_u)
    free = free.difference(stream.buffer(40)).difference(quay).difference(garden_u.buffer(4)).buffer(-4)
    seen = set()
    for gx in np.arange(XM0, XM1, 20):
        for gy in np.arange(YM0, YM1, 20):
            z = zone_of(gx + 10, gy + 10)
            cell = ZPAR[z]["cell"]
            gx2 = XM0 + int((gx - XM0) // cell) * cell
            gy2 = YM0 + int((gy - YM0) // cell) * cell
            key = (gx2, gy2, z)
            if key in seen: continue
            seen.add(key)
            c = box(gx2, gy2, gx2 + cell, gy2 + cell)
            if not free.intersects(c): continue
            cc = free.intersection(c)
            if cc.is_empty or cc.area < (280 if z == "nposad" else 520): continue
            par = ZPAR[z]
            if rnd.random() < par["skip"]:
                # сад / сквер вместо застройки
                g = cc.buffer(-6)
                if g.geom_type == "Polygon" and g.area > 400:
                    extra_gardens.append(g)
                continue
            # редкий внутренний двор (кольцо корпусов)
            if z in ("rospis", "tikhaya", "posad") and cc.area > 3500 and rnd.random() < 0.28:
                outer = cc.buffer(-par["gap"])
                if outer.geom_type == "Polygon" and outer.area > 800:
                    cx, cy = outer.centroid.x, outer.centroid.y
                    hole = box(cx - cell * 0.18, cy - cell * 0.16, cx + cell * 0.18, cy + cell * 0.16)
                    ring = outer.difference(hole)
                    for q in (ring.geoms if hasattr(ring, "geoms") else [ring]):
                        if q.geom_type == "Polygon" and q.area > 220:
                            courtyards.append(q); out.append(q)
                    if not hole.is_empty and cc.contains(hole.centroid):
                        extra_gardens.append(hole)
                    continue
            k = rnd.choice(par["ks"])
            parts = []
            if k == 1:
                parts = [cc.buffer(-par["gap"])]
            else:
                horizontal = rnd.random() < 0.55
                for i in range(k):
                    pad = par["gap"]
                    if horizontal:
                        b = box(gx2 + i * cell / k + pad, gy2 + pad, gx2 + (i + 1) * cell / k - pad, gy2 + cell - pad)
                    else:
                        b = box(gx2 + pad, gy2 + i * cell / k + pad, gx2 + cell - pad, gy2 + (i + 1) * cell / k - pad)
                    # лёгкий сдвиг и поворот, чтобы кварталы не были одной сеткой
                    ox, oy = rnd.uniform(-4, 4), rnd.uniform(-4, 4)
                    b = affinity.translate(b, ox, oy)
                    if par["rot"] and rnd.random() < 0.45:
                        b = affinity.rotate(b, rnd.uniform(-par["rot"], par["rot"]), origin=b.centroid)
                    parts.append(cc.intersection(b))
            for pg in parts:
                for q in (pg.geoms if hasattr(pg, "geoms") else [pg]):
                    if q.geom_type == "Polygon" and q.area > (180 if z == "nposad" else 240):
                        out.append(q)
    # предместья вне стены: редкие дома вдоль дорог
    outside = land.difference(inside.buffer(30)).difference(street_u)
    for s, ln in streets:
        if s["name"] not in ("Северный тракт", "Южный тракт", "Станционная улица", "Дорога к Ничьим"): continue
        L = ln.length
        for d_ in np.arange(0, L, 70):
            p = ln.interpolate(d_)
            for side in (-1, 1):
                if rnd.random() < 0.45: continue
                q = ln.interpolate(min(L, d_ + 1)); dx, dy = q.x - p.x, q.y - p.y; nn = math.hypot(dx, dy) or 1
                ox, oy = -dy / nn * side * (s["w"] / 2 + 34), dx / nn * side * (s["w"] / 2 + 34)
                h = box(-22, -15, 22, 15); h = affinity.rotate(h, math.degrees(math.atan2(dy, dx)), origin=(0, 0))
                h = affinity.translate(h, p.x + ox, p.y + oy)
                if outside.contains(h) and not h.intersects(stream.buffer(30)): out.append(h)
    return out, extra_gardens

def fields():
    out = []
    zone = land.difference(inside.buffer(70)).difference(street_u.buffer(20)).difference(stream.buffer(40))
    for gx in np.arange(XM0, XM1, 150):
        for gy in np.arange(YM0, YM1, 120):
            c = affinity.rotate(box(gx, gy, gx + 140, gy + 108), 12, origin=(gx, gy))
            if zone.contains(c) and rnd.random() < 0.7:
                out.append(c)
    return out

def trees(n=900, extra_gardens=()):
    zone = land.difference(inside.buffer(40)).difference(street_u.buffer(15))
    pts = []
    b = zone.bounds
    tries = 0
    while len(pts) < n and tries < n * 30:
        tries += 1
        x = rnd.uniform(b[0], b[2]); y = rnd.uniform(b[1], b[3])
        if rnd.random() < 0.7 and pts:
            px_, py_ = rnd.choice(pts)
            x, y = px_ + rnd.gauss(0, 40), py_ + rnd.gauss(0, 40)
        if zone.contains(Point(x, y).buffer(16)): pts.append((x, y))
    # сады внутри стены: гуще у Росписи и Тихой Воды, почти нет в Нижнем посаде
    zi = inside.difference(street_u).difference(lm_u).difference(quay)
    def n_in_zone(cond, count, rad=16):
        t = 0
        while count > 0 and t < 800:
            t += 1
            x = rnd.uniform(-1100, 1500); y = rnd.uniform(-1600, 1400)
            if not cond(x, y): continue
            if zi.contains(Point(x, y).buffer(rad)):
                pts.append((x, y)); count -= 1
    n_in_zone(lambda x, y: zone_of(x, y) == "rospis", 140, 12)
    n_in_zone(lambda x, y: zone_of(x, y) == "tikhaya", 160, 12)
    n_in_zone(lambda x, y: zone_of(x, y) in ("posad", "market", "port"), 50, 12)
    n_in_zone(lambda x, y: zone_of(x, y) == "nposad", 12, 10)
    for g in list(gardens) + list(extra_gardens):
        if g.is_empty: continue
        bb = g.bounds
        for _ in range(max(3, int(g.area / 900))):
            x = rnd.uniform(bb[0], bb[2]); y = rnd.uniform(bb[1], bb[3])
            if g.buffer(-8).contains(Point(x, y)): pts.append((x, y))
    return pts

# ------------------------------------------------------------------ номера: размещение и аудит
R_NUM = 36
def num_positions(reserved_geoms):
    """Кружки номеров: стоят на точке; если тесно — смещаются (с выноской к точке). Все на суше, кроме №1."""
    items = []
    for i, (n, dk, name, x, y) in enumerate(D["places"]):
        items.append(dict(n=n, dk=dk, name=name, tx=x, ty=y, x=x, y=y, k=i))
    landin = land.buffer(-R_NUM - 6)
    for it in range(400):
        moved = False
        for a in items:
            fx = fy = 0.0
            for b in items:
                if a is b: continue
                dx, dy = a["x"] - b["x"], a["y"] - b["y"]; d = math.hypot(dx, dy)
                need = 2 * R_NUM + 12
                if d < need:
                    if d < 1e-6: dx, dy, d = 1.0, 0.3, 1.04
                    f = (need - d) / 2 + 0.5
                    fx += dx / d * f; fy += dy / d * f
            cg = Point(a["x"], a["y"]).buffer(R_NUM + 6)
            for g in reserved_geoms:
                if cg.intersects(g):
                    c0 = g.centroid; dx, dy = a["x"] - c0.x, a["y"] - c0.y; d = math.hypot(dx, dy) or 1
                    # выталкиваем по кратчайшему направлению: к ближайшей границе
                    nb = g.exterior.interpolate(g.exterior.project(Point(a["x"], a["y"])))
                    vx, vy = a["x"] - nb.x, a["y"] - nb.y; vd = math.hypot(vx, vy) or 1
                    if g.contains(Point(a["x"], a["y"])): vx, vy = -vx, -vy
                    fx += vx / vd * 8; fy += vy / vd * 8
            if a["n"] != 1 and not landin.contains(Point(a["x"], a["y"])):
                nb = landin.exterior.interpolate(landin.exterior.project(Point(a["x"], a["y"])))
                fx += (nb.x - a["x"]) + 2; fy += (nb.y - a["y"])
            # пружина к точке
            fx += (a["tx"] - a["x"]) * 0.02; fy += (a["ty"] - a["y"]) * 0.02
            if abs(fx) + abs(fy) > 0.3:
                a["x"] += max(-12, min(12, fx)); a["y"] += max(-12, min(12, fy)); moved = True
        if not moved: break
    return items

def text_box(cx, cy, t, f, px, pad=4):
    w, h = measure(t, f, px)
    return (cx - w / 2 - pad, cy - h / 2 - pad, cx + w / 2 + pad, cy + h / 2 + pad)

def spaced(t): return "\u2009".join(" ".join(t).split("   ")).replace(" ", " ") if False else " ".join(list(t)).replace("   ", "     ")

# ------------------------------------------------------------------ рисование
def draw_poly(ax, pts, **kw): ax.add_patch(MPoly(pts, closed=True, **kw))

def halo(c="#f6ecd0", w=7): return [pe.withStroke(linewidth=w, foreground=c)]

def arrow_glyph(ax, x, y, ang, col="#3a2410", L=90):
    a = math.radians(ang); dx, dy = math.cos(a), math.sin(a); nx, ny = -dy, dx
    tip = (x, y); base = (x - dx * L, y - dy * L)
    pts = [tip, (base[0] + nx * 26, base[1] + ny * 26), (x - dx * L * 0.72, y - dy * L * 0.72), (base[0] - nx * 26, base[1] - ny * 26)]
    ax.add_patch(MPoly(pts, closed=True, fc="#f3e3bd", ec=col, lw=2.6, zorder=40))
    ax.plot([x - dx * L * 0.72, x - dx * L * 1.9], [y - dy * L * 0.72, y - dy * L * 1.9], color=col, lw=3, zorder=39, ls=(0, (6, 4)))

def render(do_audit=False):
    dpi = 100
    fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    base, sea_dist = raster_base()
    ax.imshow(base, extent=(0, W, 0, H), origin="upper", zorder=0, interpolation="bilinear")
    clip = Rectangle((MAP_RECT[0], MAP_RECT[1]), MW, MH, transform=ax.transData)
    def clipit(a): a.set_clip_path(clip); return a
    rs = np.random.RandomState(11)
    # рябь
    segs = []
    for _ in range(1400):
        x = rs.uniform(XM0, XM1); y = rs.uniform(YM0, YM1)
        if land.buffer(40).contains(Point(x, y)) or mole_g.buffer(30).contains(Point(x, y)): continue
        w_ = rs.uniform(14, 30)
        xs = np.linspace(-w_, w_, 7); ys = np.sin(xs / w_ * math.pi) * 4
        segs.append([P(x + a_, y + b_) for a_, b_ in zip(xs, ys)])
    clipit(ax.add_collection(LineCollection(segs, colors="#e6f3f3", linewidths=1.6, alpha=0.55, zorder=2)))
    # береговые линии-отбивки
    for k, al in ((26, .35), (54, .22), (90, .14)):
        g = land.buffer(k).exterior if land.geom_type == "Polygon" else None
        if g is not None:
            clipit(ax.add_collection(LineCollection([PP(g.coords)], colors="#f2fbfa", linewidths=1.6, alpha=al, zorder=2, linestyles=(0, (10, 7)))))
    # поля и деревья
    fc = ["#c8c27a", "#b9b36a", "#d2c58a", "#a9a862", "#c7b979"]
    patches = [MPoly(PP(f.exterior.coords), closed=True) for f in fields()]
    clipit(ax.add_collection(PatchCollection(patches, facecolors=[rnd.choice(fc) for _ in patches], edgecolors="#7d7340", linewidths=0.8, alpha=.75, zorder=3)))
    # ручей и мостик
    clipit(ax.add_collection(LineCollection([PP(stream.coords)], colors="#2c6d8c", linewidths=9, zorder=3.5)))
    clipit(ax.add_collection(LineCollection([PP(stream.coords)], colors="#8cc6d4", linewidths=4, zorder=3.6)))
    # каменная набережная (полоса между урезом и улицей «Набережная»)
    qgs = [quay] if quay.geom_type == "Polygon" else list(getattr(quay, "geoms", []))
    qp = [MPoly(PP(g.exterior.coords), closed=True) for g in qgs if g.geom_type == "Polygon" and g.area > 80]
    if qp:
        clipit(ax.add_collection(PatchCollection(qp, facecolors="#c5bba8", edgecolors="none", alpha=.95, zorder=3.4)))
    # шов мощения
    for g in qgs:
        if g.geom_type != "Polygon": continue
        inner = g.buffer(-28)
        if not inner.is_empty:
            ig = inner.geoms if hasattr(inner, "geoms") else [inner]
            clipit(ax.add_collection(LineCollection([PP(q.exterior.coords) for q in ig if q.geom_type == "Polygon"], colors="#9a9180", linewidths=1.0, alpha=.55, zorder=3.45)))
    # улицы
    for s, ln in streets:
        lwp = s["w"] * S * 0.72 * 1.39
        clipit(ax.plot(*zip(*PP(ln.coords)), color="#6d5332", lw=lwp * 0.72 + 3.2, solid_capstyle="round", zorder=4)[0])
    for s, ln in streets:
        lwp = s["w"] * S * 0.72 * 1.39
        clipit(ax.plot(*zip(*PP(ln.coords)), color="#ead9ae", lw=lwp * 0.72, solid_capstyle="round", zorder=4.1)[0])
    # мостик на Дороге к Ничьим
    br = stream.intersection(LineString(D["streets"][4]["pts"]))
    if not br.is_empty:
        bp = br if br.geom_type == "Point" else list(br.geoms)[0]
        bx, by = P(bp.x, bp.y)
        ax.add_patch(Rectangle((bx - 14, by - 34), 28, 68, angle=-30, rotation_point="center", fc="#9a7446", ec=INK, lw=1.6, zorder=4.3))
    # площади
    for q in squares:
        draw_poly(ax, PP(q.exterior.coords), fc="#e6d3a3", ec="#6d5332", lw=2.2, zorder=4.2)
        c = q.centroid
        for _ in range(int(q.area / 1600)):    # лотки/навесы
            x = rnd.uniform(q.bounds[0] + 20, q.bounds[2] - 20); y = rnd.uniform(q.bounds[1] + 20, q.bounds[3] - 20)
            if q.buffer(-14).contains(Point(x, y)):
                ax.add_patch(Rectangle(P(x - 9, y - 6), 18, 12, fc=rnd.choice(["#b9553a", "#d1a043", "#7a8a5a", "#c9c0a8"]), ec=INK, lw=0.8, zorder=4.3))
    # набережная: широкая каменная кромка у уреза, явно отделена от улицы
    qe = land.exterior.intersection(inside.buffer(30).union(quay.buffer(8)))
    for g in (qe.geoms if hasattr(qe, "geoms") else [qe]):
        if g.length > 10:
            clipit(ax.plot(*zip(*PP(g.coords)), color="#4a4740", lw=18, zorder=4.4, solid_capstyle="butt")[0])
            clipit(ax.plot(*zip(*PP(g.coords)), color="#cfc7b6", lw=10, zorder=4.5, solid_capstyle="butt")[0])
            clipit(ax.plot(*zip(*PP(g.coords)), color="#8a8476", lw=3.2, zorder=4.55, solid_capstyle="butt")[0])
    # молы
    for m in D["moles"]:
        ax.plot(*zip(*PP(m)), color="#4f4b44", lw=24, zorder=4.6, solid_capstyle="round")
        ax.plot(*zip(*PP(m)), color="#a59e8e", lw=17, zorder=4.7, solid_capstyle="round")
        tx, ty = P(*m[-1])
        ax.add_patch(Circle((tx, ty), 13, fc="#e9e1cf", ec=INK, lw=2, zorder=4.8))
        ax.add_patch(Circle((tx, ty), 5, fc="#ffcc4d", ec="none", zorder=4.9))
    # пирсы
    for a, b, w in D["piers"]:
        g = LineString([a, b]).buffer(w / 2, cap_style=2)
        draw_poly(ax, PP(g.exterior.coords), fc="#9b7448", ec="#3b2414", lw=1.6, zorder=4.8)
        L_ = math.hypot(b[0] - a[0], b[1] - a[1])
        for t in np.arange(10, L_, 14):
            p1 = (a[0] + (b[0] - a[0]) * t / L_, a[1] + (b[1] - a[1]) * t / L_)
            dx, dy = (b[0] - a[0]) / L_, (b[1] - a[1]) / L_
            ax.plot(*zip(P(p1[0] - dy * w / 2, p1[1] + dx * w / 2), P(p1[0] + dy * w / 2, p1[1] - dx * w / 2)), color="#5e4128", lw=0.8, zorder=4.85)
    # лодки и суда
    def boat(x, y, ang, L=46, sail=False):
        h = Polygon([(-L / 2, -L * 0.17), (L * 0.32, -L * 0.17), (L / 2, 0), (L * 0.32, L * 0.17), (-L / 2, L * 0.17)])
        h = affinity.translate(affinity.rotate(h, ang, origin=(0, 0)), x, y)
        draw_poly(ax, PP(h.exterior.coords), fc="#7a4f2a", ec="#2a170a", lw=1.4, zorder=5)
        if sail:
            sp = affinity.translate(affinity.rotate(Polygon([(-L * 0.1, -L * 0.3), (L * 0.18, 0), (-L * 0.1, L * 0.3)]), ang, origin=(0, 0)), x, y)
            draw_poly(ax, PP(sp.exterior.coords), fc="#f4ecd8", ec="#2a170a", lw=1.2, zorder=5.1)
    for (x, y, a, L, s) in [(-1180, 90, 0, 60, True), (-1240, -10, 0, 54, True), (-1150, 360, 8, 40, False), (-1190, -360, -6, 40, False),
                            (-1320, 200, 30, 36, False), (-2100, 160, 100, 90, True), (-2230, -90, 80, 80, True), (-1360, -540, 20, 34, False),
                            (-1520, -1020, -40, 32, False), (-1140, 1150, 180, 50, False), (-1700, 880, 60, 44, True)]:
        if not land.contains(Point(x, y)): boat(x, y, a, L, s)
    # стапели верфи
    for k in range(3):
        y = 1110 + k * 50
        x0 = [pp for pp in coast if abs(pp[1] - y) < 11][0][0]
        draw_poly(ax, PP([(x0 - 70, y - 12), (x0 + 60, y - 12), (x0 + 60, y + 12), (x0 - 70, y + 12)]), fc="#b69466", ec=INK, lw=1.2, zorder=4.9)
    # сады и скверы (до домов)
    all_gardens = list(gardens)
    # деревья и дома считаем после, extra_gardens из make_blocks
    # --- временно: make_blocks раньше деревьев
    hs, extra_gardens = make_blocks()
    all_gardens += [g for g in extra_gardens if g.geom_type == "Polygon" and g.area > 300]
    gp = []
    gfc = []
    for g in all_gardens:
        for q in (g.geoms if hasattr(g, "geoms") else [g]):
            if q.geom_type != "Polygon" or q.area < 200: continue
            gp.append(MPoly(PP(q.exterior.coords), closed=True))
            gfc.append(rnd.choice(["#9aaa62", "#b3c074", "#8a9a54", "#c0c888"]))
    if gp:
        clipit(ax.add_collection(PatchCollection(gp, facecolors=gfc, edgecolors="#6a7840", linewidths=0.9, alpha=.85, zorder=5.15)))
    # деревья
    tp = trees(extra_gardens=extra_gardens)
    for x, y in tp:
        ax.add_patch(Circle(P(x + 5, y - 6), 15, fc="#203214", ec="none", alpha=.35, zorder=5.2))
    clipit(ax.add_collection(PatchCollection([Circle(P(x, y), rnd.uniform(12, 18)) for x, y in tp],
                                             facecolors=[rnd.choice(["#4f7a35", "#5f8a3c", "#3f6a2c", "#6e9346"]) for _ in tp], edgecolors="#23361a", linewidths=1.0, zorder=5.3)))
    # дома
    roofs = ["#a4553a", "#b86b45", "#8e4a32", "#a8825a", "#7f6a58", "#b5764f", "#94583a"]
    shadow = [MPoly(PP(affinity.translate(h, 6, -6).exterior.coords), closed=True) for h in hs]
    ax.add_collection(PatchCollection(shadow, facecolors="#2b1a0c", edgecolors="none", alpha=.30, zorder=5.4))
    ax.add_collection(PatchCollection([MPoly(PP(h.exterior.coords), closed=True) for h in hs],
                                      facecolors=[rnd.choice(roofs) for _ in hs], edgecolors="#3a2212", linewidths=1.0, zorder=5.5))
    # коньки крыш
    rl = []
    for h in hs:
        b = h.minimum_rotated_rectangle
        if b.geom_type != "Polygon": continue
        c = list(b.exterior.coords)
        e1 = math.dist(c[0], c[1]); e2 = math.dist(c[1], c[2])
        if e1 >= e2: a_, b_ = ((c[1][0] + c[2][0]) / 2, (c[1][1] + c[2][1]) / 2), ((c[3][0] + c[0][0]) / 2, (c[3][1] + c[0][1]) / 2)
        else: a_, b_ = ((c[0][0] + c[1][0]) / 2, (c[0][1] + c[1][1]) / 2), ((c[2][0] + c[3][0]) / 2, (c[2][1] + c[3][1]) / 2)
        rl.append([P(*a_), P(*b_)])
    ax.add_collection(LineCollection(rl, colors="#f0c9a0", linewidths=0.9, alpha=.55, zorder=5.6))
    # важные здания
    for l, g in lms:
        k = l["kind"]
        if k == "temple":
            cx, cy = P(*l["c"]); r = l["r"]
            ax.add_patch(Circle((cx + 8, cy - 8), r, fc="#2b1a0c", alpha=.35, zorder=5.7))
            ax.add_patch(Circle((cx, cy), r, fc="#dfe6e8", ec=INK, lw=2.4, zorder=5.8))
            ax.add_patch(Circle((cx, cy), r * 0.62, fc="#8fb3c6", ec=INK, lw=1.8, zorder=5.9))
            for a_ in range(0, 360, 45):
                ax.plot([cx + math.cos(math.radians(a_)) * r * 0.62, cx + math.cos(math.radians(a_)) * r], [cy + math.sin(math.radians(a_)) * r * 0.62, cy + math.sin(math.radians(a_)) * r], color=INK, lw=1.2, zorder=5.95)
            continue
        col = {"rospis": "#6f7f8c", "keep": "#5b5550", "barracks": "#7d6f5c", "arsenal": "#57524b", "granary": "#c8a24d", "stone": "#8b8a86", "yard": "#a8825a"}[k]
        pts = PP(g.exterior.coords)
        draw_poly(ax, PP(affinity.translate(g, 9, -9).exterior.coords), fc="#2b1a0c", ec="none", alpha=.35, zorder=5.7)
        draw_poly(ax, pts, fc=col, ec=INK, lw=2.6, zorder=5.8)
        b = g.bounds
        if k in ("rospis", "keep", "arsenal"):
            inner = box(b[0] + 36, b[1] + 36, b[2] - 36, b[3] - 36)
            draw_poly(ax, PP(inner.exterior.coords), fc="#d9c9a0", ec=INK, lw=1.8, zorder=5.9)
        if k in ("keep", "arsenal"):
            for cx_, cy_ in [(b[0], b[1]), (b[2], b[1]), (b[2], b[3]), (b[0], b[3])]:
                ax.add_patch(Rectangle(P(cx_ - 18, cy_ - 18), 36, 36, fc="#46413c", ec=INK, lw=1.8, zorder=5.95))
        if k == "barracks":
            for i in range(3):
                y = b[1] + 18 + i * 38
                ax.plot(*zip(P(b[0] + 10, y + 10), P(b[2] - 10, y + 10)), color="#3a2a1a", lw=1.2, zorder=5.9)
        if k == "granary":
            for i in range(1, 4):
                y = b[1] + i * (b[3] - b[1]) / 4
                ax.plot(*zip(P(b[0], y), P(b[2], y)), color=INK, lw=1.6, zorder=5.9)
        if k == "yard":
            draw_poly(ax, PP(box(b[0] + 20, b[1] + 20, b[2] - 20, b[3] - 20).exterior.coords), fc="#c9b083", ec=INK, lw=1.2, zorder=5.9)
    # коллекторы: решётки у воды и в посаде
    def grate(x, y):
        cx, cy = P(x, y)
        ax.add_patch(Rectangle((cx - 11, cy - 11), 22, 22, fc="#3b3a37", ec="#d8d0bd", lw=1.4, zorder=6))
        for k in (-5, 0, 5): ax.plot([cx + k, cx + k], [cy - 9, cy + 9], color="#d8d0bd", lw=1.1, zorder=6.1)
    for x, y in [(300, -800)] + [(min(pp[0] for pp in coast if abs(pp[1] - yy) < 11) + 70, yy) for yy in (-460, 980, -1000)]: grate(x, y)
    # стена (концы у уреза продолжаются в воду)
    wl = PP(D["wall"])
    ax.plot(*zip(*wl), color="#3e352c", lw=17, zorder=6.2, solid_joinstyle="round")
    ax.plot(*zip(*wl), color="#a89c86", lw=10, zorder=6.3, solid_joinstyle="round")
    for seg in D.get("wall_sea", []):
        ax.plot(*zip(*PP(seg)), color="#3e352c", lw=17, zorder=6.2, solid_capstyle="round")
        ax.plot(*zip(*PP(seg)), color="#a89c86", lw=10, zorder=6.3, solid_capstyle="round")
        ex, ey = P(*seg[-1])
        ax.add_patch(Circle((ex, ey), 13, fc="#8f8573", ec="#3e352c", lw=2.2, zorder=6.45))  # небольшая головка в воде
    for i, (x, y) in enumerate(D["wall"]):
        cx, cy = P(x, y)
        r = 22 if i in (0, len(D["wall"]) - 1) else 17   # башни на урезе крупнее
        ax.add_patch(Circle((cx, cy), r, fc="#8f8573", ec="#3e352c", lw=2.6, zorder=6.4))
        if i in (0, len(D["wall"]) - 1):
            ax.add_patch(Circle((cx, cy), 7, fc="#d8d0bd", ec="#3e352c", lw=1.4, zorder=6.42))
    # ворота: разрыв + две башни
    for n, gx, gy, nm in D["gates"]:
        d_ = wall_line.project(Point(gx, gy)); a = wall_line.interpolate(max(0, d_ - 26)); b = wall_line.interpolate(d_ + 26)
        ax.plot(*zip(P(a.x, a.y), P(b.x, b.y)), color="#ead9ae", lw=13, zorder=6.35)
        for q in (wall_line.interpolate(max(0, d_ - 34)), wall_line.interpolate(d_ + 34)):
            cx, cy = P(q.x, q.y)
            ax.add_patch(Rectangle((cx - 16, cy - 16), 32, 32, fc="#8f8573", ec="#3e352c", lw=2.4, zorder=6.45))
    # ---------------- надписи районов (разрядка), стрелки-указатели
    names = []
    reserved_map = []
    for k, d in D["districts"].items():
        if not d["label"]: continue
        x, y = d["label"]; t = spaced(d["label_text"]); cx, cy = P(x, y)
        fpx = 104 if len(d["label_text"]) <= 6 else 92
        ax.text(cx, cy, t, fontproperties=FP(F_TITLE, fpx), color="#3b1f0c", alpha=.92, ha="center", va="center", zorder=8, path_effects=halo("#f4e8c6", 18))
        r = text_box(cx, cy, t, F_TITLE, fpx, 4)
        names.append(dict(text=t, rect=r, leader=None, pad=(0, 0)))
        reserved_map.append(box(*r))
    for a in D["arrows"]:
        x, y = a["at"]; cx, cy = P(x, y)
        side = a["side"]
        ang = {"N": 90, "S": -90, "E": 0, "SE": -35}[side]
        tip = (min(max(cx, MAP_RECT[0] + 30), MAP_RECT[2] - 30), min(max(cy, MAP_RECT[1] + 30), MAP_RECT[3] - 30))
        arrow_glyph(ax, tip[0], tip[1], ang)
        fpx = 40
        w_, h_ = measure(a["text"], F_BI, fpx)
        ra = math.radians(ang)
        if side == "N": tx, ty, ha = tip[0] + 60 + w_ / 2, tip[1] - 70, "center"
        elif side == "S": tx, ty, ha = tip[0] + 60 + w_ / 2, tip[1] + 70, "center"
        elif side == "E": tx, ty, ha = tip[0] - 30 - w_ / 2, tip[1] + 60 + h_ / 2, "center"
        else: tx, ty, ha = tip[0] - 80 - w_ / 2, tip[1] - 10 + h_ / 2 + 50, "center"
        ax.text(tx, ty, a["text"], fontproperties=FP(F_BI, fpx), color="#2a170a", ha="center", va="center", zorder=41, linespacing=1.05, path_effects=halo("#f6ecd0", 8))
        r = text_box(tx, ty, a["text"], F_BI, fpx, 4)
        names.append(dict(text=a["text"], rect=r, leader=None, pad=(0, 0)))
        reserved_map.append(box(*r))
        ab = Point(tip).buffer(110)
        reserved_map.append(ab)
    # картуш (над морем, слева сверху), роза, линейка
    cx0, cy1 = MAP_RECT[0] + 40, MAP_RECT[3] - 40
    cw, ch = 1260, 250
    cart = (cx0, cy1 - ch, cx0 + cw, cy1)
    ax.add_patch(FancyBboxPatch((cart[0] + 10, cart[1] - 10), cw, ch, boxstyle="round,pad=0,rounding_size=22", fc="#1a1208", alpha=.3, ec="none", zorder=30))
    ax.add_patch(FancyBboxPatch((cart[0], cart[1]), cw, ch, boxstyle="round,pad=0,rounding_size=22", fc="#f6ebcc", ec=INK, lw=3.4, zorder=31))
    ax.add_patch(FancyBboxPatch((cart[0] + 12, cart[1] + 12), cw - 24, ch - 24, boxstyle="round,pad=0,rounding_size=14", fc="none", ec="#8a5a2a", lw=1.6, zorder=32))
    ax.text(cart[0] + cw / 2, cart[3] - 100, "Звёздный Причал", fontproperties=FP(F_TITLE, 120), color="#2a1608", ha="center", va="center", zorder=33)
    ax.text(cart[0] + cw / 2, cart[1] + 58, D["meta"]["subtitle"], fontproperties=FP(F_I, 36), color="#4a2c14", ha="center", va="center", zorder=33)
    # ---------------- номера
    reserved_px = [box(*cart).buffer(10)] + reserved_map
    # в метры: px -> m
    def px2m(g): return affinity.translate(affinity.scale(g, 1 / S, 1 / S, origin=(0, 0)), XM0 - M / S, YM0 - M / S)
    reserved_m = [px2m(g) for g in reserved_px]
    items = num_positions(reserved_m)
    icons = []
    for it in items:
        cx, cy = P(it["x"], it["y"]); tx, ty = P(it["tx"], it["ty"])
        col = DCOL[it["dk"]]
        if math.hypot(cx - tx, cy - ty) > R_NUM * 0.8:
            ax.plot([tx, cx], [ty, cy], color="#1e1208", lw=2.2, zorder=49)
            ax.add_patch(Circle((tx, ty), 6, fc="#1e1208", ec="#f6ecd0", lw=1.4, zorder=49.5))
        ax.add_patch(Circle((cx + 3, cy - 3), R_NUM + 3, fc="#1a1006", alpha=.4, ec="none", zorder=49.6))
        ax.add_patch(Circle((cx, cy), R_NUM + 3, fc="#fbf3dc", ec="#1e1208", lw=2.2, zorder=50))
        ax.add_patch(Circle((cx, cy), R_NUM - 2, fc=col, ec="none", zorder=50.5))
        ax.text(cx, cy - 1, str(it["n"]), fontproperties=FP(F_B, 40 if it["n"] < 10 else 36), color="white", ha="center", va="center", zorder=51)
        icons.append(dict(id=f"n{it['k']}", name=f"№{it['n']} {it['name']}" + (" (2)" if it["k"] == 29 else ""), geom=Point(cx, cy).buffer(R_NUM + 3, 24), m=(it["x"], it["y"]), n=it["n"]))
    # ---------------- легенда
    lx0, ly0, lx1, ly1 = LEG_RECT
    ax.add_patch(FancyBboxPatch((lx0 + 10, ly0 - 10), lx1 - lx0, ly1 - ly0, boxstyle="round,pad=0,rounding_size=18", fc="#1a1208", alpha=.28, ec="none", zorder=20))
    ax.add_patch(FancyBboxPatch((lx0, ly0), lx1 - lx0, ly1 - ly0, boxstyle="round,pad=0,rounding_size=18", fc="#f7ebc9", ec=INK, lw=3.4, zorder=21))
    ax.add_patch(FancyBboxPatch((lx0 + 12, ly0 + 12), lx1 - lx0 - 24, ly1 - ly0 - 24, boxstyle="round,pad=0,rounding_size=12", fc="none", ec="#8a5a2a", lw=1.5, zorder=22))
    ax.text((lx0 + lx1) / 2, ly1 - 66, "Места города", fontproperties=FP(F_TITLE, 70), color="#2a1608", ha="center", va="center", zorder=23)
    ax.plot([lx0 + 50, lx1 - 50], [ly1 - 116, ly1 - 116], color="#8a5a2a", lw=1.6, zorder=23)
    groups = []
    for k, d in D["districts"].items():
        groups.append((k, d, [p for p in D["places"] if p[1] == k]))
    col_w = (lx1 - lx0 - 80) / 2
    col_x = [lx0 + 36, lx0 + 36 + col_w + 8]
    # левая колонка: А, Б, В; правая: Г, Д, Е — заполняет ширину панели
    split = 3
    rowh, headh = 92, 102
    y_top = ly1 - 170
    ycols = [y_top, y_top]

    def wrap_lab(s, f, px, maxw):
        if measure(s, f, px)[0] <= maxw: return s
        # перенос по пробелу / «
        for sep in (" «", ": ", " и ", " "):
            if sep.strip() and sep in s:
                i = s.rfind(sep, 0, max(1, len(s) * 2 // 3 + 1))
                if i < 4: i = s.find(sep)
                if i >= 4:
                    a, b = s[:i].strip(), s[i:].strip()
                    if measure(a, f, px)[0] <= maxw and measure(b, f, px)[0] <= maxw:
                        return a + "\n" + b
        # принудительно по словам
        words, lines, cur = s.split(), [], ""
        for w_ in words:
            trial = (cur + " " + w_).strip()
            if measure(trial, f, px)[0] <= maxw or not cur:
                cur = trial
            else:
                lines.append(cur); cur = w_
        if cur: lines.append(cur)
        return "\n".join(lines)

    for ci, chunk in enumerate((groups[:split], groups[split:])):
        y = ycols[ci]; x0 = col_x[ci]
        seen = set()
        for k, d, ps in chunk:
            ax.text(x0 + 8, y, f"{k}. {d['name']}", fontproperties=FP(F_B, 46), color=d["color"], ha="left", va="center", zorder=23, path_effects=halo("#f7ebc9", 3))
            y -= headh
            for n, dk, name, *_ in ps:
                if n in seen: continue
                seen.add(n)
                cx = x0 + 36
                ax.add_patch(Circle((cx, y), 30, fc="#fbf3dc", ec="#1e1208", lw=1.8, zorder=23))
                ax.add_patch(Circle((cx, y), 26, fc=d["color"], ec="none", zorder=23.5))
                ax.text(cx, y - 1, str(n), fontproperties=FP(F_B, 32), color="white", ha="center", va="center", zorder=24)
                lab = name + (" (север и юго-восток)" if n == 29 else "")
                fpx = 40
                maxw = col_w - 100
                while measure(lab, F_R, fpx)[0] > maxw * 1.6 and fpx > 28: fpx -= 1
                lab = wrap_lab(lab, F_R, fpx, maxw)
                extra = lab.count("\n")
                if extra:
                    y -= 8
                ax.text(x0 + 72, y, lab, fontproperties=FP(F_R, fpx), color="#24130a", ha="left", va="center", zorder=24, linespacing=1.05)
                y -= rowh + extra * (fpx * 0.9)
            y -= 8
        ycols[ci] = y
    y = min(ycols)
    # ключ знаков
    y -= 6
    ax.plot([lx0 + 50, lx1 - 50], [y + 22, y + 22], color="#8a5a2a", lw=1.2, zorder=23)
    keys = [("wall", "Городская стена, башни и ворота"), ("street", "Улица / тракт"), ("pier", "Пирс; мол с огнём"), ("grate", "Решётка коллектора"), ("arrow", "Указатель к месту за листом")]
    y -= 30
    ycol = y
    for ki, (kind, lab) in enumerate(keys):
        x0 = lx0 + 46 + (ki // 3) * 800
        y = ycol - (ki % 3) * 52
        if kind == "wall":
            ax.plot([x0, x0 + 66], [y, y], color="#3e352c", lw=14, zorder=23); ax.plot([x0, x0 + 66], [y, y], color="#a89c86", lw=8, zorder=23.2)
        elif kind == "street":
            ax.plot([x0, x0 + 66], [y, y], color="#6d5332", lw=16, zorder=23); ax.plot([x0, x0 + 66], [y, y], color="#ead9ae", lw=12, zorder=23.2)
        elif kind == "pier":
            ax.add_patch(Rectangle((x0, y - 9), 66, 18, fc="#9b7448", ec="#3b2414", lw=1.4, zorder=23))
        elif kind == "grate":
            ax.add_patch(Rectangle((x0 + 22, y - 11), 22, 22, fc="#3b3a37", ec="#7d7466", lw=1.4, zorder=23))
        elif kind == "arrow":
            ax.add_patch(MPoly([(x0 + 66, y), (x0 + 30, y + 16), (x0 + 38, y), (x0 + 30, y - 16)], fc="#f3e3bd", ec="#3a2410", lw=2, zorder=23))
        ax.text(x0 + 80, y, lab, fontproperties=FP(F_R, 32), color="#24130a", ha="left", va="center", zorder=24)
    leg_bottom = ycol - 2 * 52 - 30
    # роза и линейка — сразу под ключом, без пустого поля
    rx, ry, rr = lx0 + 250, ly0 + 250, 130
    sx0, sy0 = rx + 190, ry - 85
    sw, sh = min(1160, lx1 - 40 - (rx + 190)), 160
    # --- compass + scale (moved) ---
    # роза ветров
    ax.add_patch(Circle((rx, ry), rr * 1.08, fc="#f6ebcc", ec=INK, lw=2.6, alpha=.95, zorder=30))
    ax.add_patch(Circle((rx, ry), rr * 0.9, fc="none", ec="#8a5a2a", lw=1.2, zorder=31))
    for i in range(8):
        a = math.radians(90 - i * 45); L_ = rr * (0.95 if i % 2 == 0 else 0.6); wd = rr * 0.13
        tip = (rx + math.cos(a) * L_, ry + math.sin(a) * L_)
        l1 = (rx + math.cos(a + 1.5708) * wd, ry + math.sin(a + 1.5708) * wd); l2 = (rx + math.cos(a - 1.5708) * wd, ry + math.sin(a - 1.5708) * wd)
        ax.add_patch(MPoly([tip, l1, (rx, ry)], fc="#2a1608", ec=INK, lw=1, zorder=32))
        ax.add_patch(MPoly([tip, l2, (rx, ry)], fc="#d8b46a", ec=INK, lw=1, zorder=32))
    for t, a in (("С", 90), ("В", 0), ("Ю", -90), ("З", 180)):
        ax.text(rx + math.cos(math.radians(a)) * rr * 1.32, ry + math.sin(math.radians(a)) * rr * 1.32, t, fontproperties=FP(F_TITLE, 46), color="#2a1608",
                ha="center", va="center", zorder=33, path_effects=halo("#f6ecd0", 7))
    compass = Point(rx, ry).buffer(rr * 1.5)
    # линейка
    ax.add_patch(FancyBboxPatch((sx0, sy0), sw, sh, boxstyle="round,pad=0,rounding_size=14", fc="#f6ebcc", ec=INK, lw=2.6, zorder=30, alpha=.96))
    bx = sx0 + 60; byy = sy0 + 78; L_ = 1000 * S
    for i in range(4):
        ax.add_patch(Rectangle((bx + i * L_ / 4, byy - 9), L_ / 4, 18, fc=INK if i % 2 == 0 else "#f8efd4", ec=INK, lw=2, zorder=31))
    for i in range(5):
        ax.text(bx + i * L_ / 4, byy + 34, ["0", "250", "500", "750", "1000 м"][i], fontproperties=FP(F_B, 30), color="#24130a", ha="center", va="center", zorder=32)
    ax.text(bx + L_ / 2, sy0 + 26, "город ~3,5 км поперёк · пешком насквозь ~45 мин", fontproperties=FP(F_I, 28), color="#4a2c14", ha="center", va="center", zorder=32)
    scale_r = box(sx0, sy0, sx0 + sw, sy0 + sh)
    # ---------------- рамка
    ax.add_patch(Rectangle((MAP_RECT[0], MAP_RECT[1]), MW, MH, fc="none", ec=INK, lw=4, zorder=60))
    t = 30; sq = 60
    for (x0, y0, x1, y1) in [(M - t - 18, M - t - 18, W - M + t + 18, M - 18), (M - t - 18, H - M + 18, W - M + t + 18, H - M + t + 18)]:
        for i, xx in enumerate(np.arange(x0, x1, sq)):
            ax.add_patch(Rectangle((xx, y0), min(sq, x1 - xx), y1 - y0, fc="#c9a24e" if i % 2 else "#3a2614", ec="none", zorder=61))
    for (x0, y0, x1, y1) in [(M - t - 18, M - 18, M - 18, H - M + 18), (W - M + 18, M - 18, W - M + t + 18, H - M + 18)]:
        for i, yy in enumerate(np.arange(y0, y1, sq)):
            ax.add_patch(Rectangle((x0, yy), x1 - x0, min(sq, y1 - yy), fc="#c9a24e" if i % 2 else "#3a2614", ec="none", zorder=61))
    ax.add_patch(Rectangle((M - t - 18, M - t - 18), W - 2 * (M - t - 18), H - 2 * (M - t - 18), fc="none", ec=INK, lw=3, zorder=62))
    ax.add_patch(Rectangle((M - 18, M - 18), W - 2 * (M - 18), H - 2 * (M - 18), fc="none", ec=INK, lw=2, zorder=62))
    # ---------------- аудит
    conf = OC.audit(icons, names, obstacles=[], frame_rect=MAP_RECT,
                    reserved=[("картуш", box(*cart)), ("легенда", box(*LEG_RECT))])
    if leg_bottom < ry + rr * 1.5 + 20:
        conf.append(dict(kind="легенда-на-розу/линейку", a="легенда", b="роза/линейка", area=round(ry + rr * 1.5 + 20 - leg_bottom, 1)))
    # номера на суше (кроме №1); номер не на стене/воротах не проверяем — допустимо
    land_px = affinity.translate(affinity.scale(land, S, S, origin=(0, 0)), M - XM0 * S, M - YM0 * S)
    for ic in icons:
        if ic["n"] == 1: continue
        if not land_px.contains(Point(ic["geom"].centroid)):
            conf.append(dict(kind="номер-в-море", a=ic["name"], b="вода", area=0))
    legend_over = leg_bottom < LEG_RECT[1] + 20
    if legend_over: conf.append(dict(kind="легенда-переполнена", a="легенда", b="низ панели", area=round(LEG_RECT[1] + 20 - leg_bottom, 1)))
    txt = OC.format_report(conf, "карта города Звёздный Причал")
    print(txt, flush=True)
    os.makedirs(os.path.join(HERE, "overlap-check"), exist_ok=True)
    open(os.path.join(HERE, "overlap-check", "report-city-prichal.txt"), "w").write(txt + "\n")
    moved = [(it["n"], round(math.hypot(it["x"] - it["tx"], it["y"] - it["ty"]))) for it in items if math.hypot(it["x"] - it["tx"], it["y"] - it["ty"]) > 5]
    print("смещены (№, м):", moved)
    if do_audit:
        plt.close(fig); return conf
    out = os.path.join(HERE, "city-art")
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "prichal.png"), dpi=dpi)
    plt.close(fig)
    im = Image.open(os.path.join(out, "prichal.png")).convert("RGB")
    im.save(os.path.join(out, "prichal-full.jpg"), quality=90)
    pv = im.resize((2000, int(2000 * im.size[1] / im.size[0])), Image.LANCZOS); pv.save(os.path.join(out, "prichal-preview.jpg"), quality=90)
    print("готово", im.size)
    return conf

if __name__ == "__main__":
    render(do_audit="--audit" in sys.argv)
