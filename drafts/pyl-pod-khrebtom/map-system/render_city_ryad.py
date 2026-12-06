#!/usr/bin/env python3
"""Карта города Солёный Ряд (черновик, не канон).
Данные: cities/ryad-city.json (метры, x — восток, y — север; оси как в layout, без поворота).
Выход: city-art/ryad.png, ryad-full.jpg (q90), ryad-preview.jpg; отчёт overlap-check/report-city-ryad.txt
  python render_city_ryad.py [--audit]
Не меняет render_city_prichal.py и render_city_mol.py.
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

D = json.load(open(os.path.join(HERE, "cities", "ryad-city.json")))
XM0, XM1, YM0, YM1 = D["meta"]["extent"]
S = 1.20                      # px на метр (город ~1,7 км, лист 3×3 км)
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
TX = D["meta"]["axes"]["TX"]; TY = D["meta"]["axes"]["TY"]
NX = D["meta"]["axes"]["NX"]; NY = D["meta"]["axes"]["NY"]
def SN(s, n):
    return (s * TX + n * NX, s * TY + n * NY)
def xy_to_sn(x, y):
    return (x * TX + y * TY, x * NX + y * NY)

coast = D["coast"]
# суша на СВ от берега: берег ЮВ→СЗ, замыкаем через СЗ и В края листа (не только восток — иначе пропадает тракт)
land = Polygon([(x, y) for x, y in coast] + [(XM0 - 80, YM1 + 80), (XM1 + 80, YM1 + 80), (XM1 + 80, YM0 - 80)]).buffer(0)
land = land.intersection(box(XM0 - 50, YM0 - 50, XM1 + 50, YM1 + 50))
wall_pts = D.get("palisade") or D["wall"]
wall_line = LineString(wall_pts)
def _nearest_coast_i(pt):
    return min(range(len(coast)), key=lambda i: math.hypot(coast[i][0] - pt[0], coast[i][1] - pt[1]))
_i0, _i1 = _nearest_coast_i(wall_pts[0]), _nearest_coast_i(wall_pts[-1])
if _i0 > _i1: _i0, _i1 = _i1, _i0
inside = Polygon(wall_pts + list(reversed(coast[_i0:_i1 + 1]))).buffer(0).intersection(land)
streets = [(s, LineString(s["pts"])) for s in D["streets"]]
street_u = unary_union([ln.buffer(s["w"] / 2 + 6, cap_style=2) for s, ln in streets])
squares = [Polygon(q["poly"]) for q in D["squares"]]
lms = []
for l in D["landmarks"]:
    g = Point(l["c"]).buffer(l["r"]) if l["kind"] == "temple" else Polygon(l["poly"])
    lms.append((l, g))
lm_u = unary_union([g.buffer(14) for _, g in lms])
MOLE_HW = 20
mole_parts = []
for m in (D.get("moles") or []):
    mole_parts.append(LineString(m).buffer(MOLE_HW, cap_style=1, join_style=1))
    mole_parts.append(Point(*m[-1]).buffer(44))
mole_g = unary_union(mole_parts) if mole_parts else Polygon()
pier_g = unary_union([LineString([a, b]).buffer(w / 2, cap_style=2) for a, b, w in D["piers"]]) if D.get("piers") else Polygon()
stilts = [Polygon(p) for p in (D.get("stilt_platforms") or [])]
for l in D["landmarks"]:
    if l.get("kind") == "stilts":
        stilts.append(Polygon(l["poly"]))
stilt_u = unary_union(stilts) if stilts else Polygon()
salt_pans = [Polygon(p) for p in (D.get("salt_pans") or [])]
salt_u = unary_union(salt_pans) if salt_pans else Polygon()
walk_wood = unary_union([g for g in (pier_g, stilt_u, mole_g) if g is not None and not g.is_empty])
stream = LineString(D["stream"]) if len(D.get("stream") or []) >= 2 else LineString()
gardens = [Polygon(g["poly"]) for g in D.get("gardens", [])]
garden_u = unary_union(gardens) if gardens else Polygon()
# узкий деревянный настил у уреза (не каменная стометровая набережная)
quay = land.difference(land.buffer(-6)).intersection(inside.buffer(16))
if not salt_u.is_empty:
    quay = quay.difference(salt_u.buffer(4))
if quay.is_empty: quay = Polygon()
citadel = Polygon(D["citadel_wall"]).buffer(0) if D.get("citadel_wall") else Polygon()
nest = D.get("nest") or {}
# предместье за Северными воротами, вдоль тракта на СЗ; не дальше указателя (~s=1150)
SUBURB_ZONE = Polygon([SN(820, 380), SN(1080, 380), SN(1080, 740), SN(820, 740)])

DCOL = {k: v["color"] for k, v in D["districts"].items()}

# ------------------------------------------------------------------ растр: пергамент, море, суша
def raster_base():
    rs = np.random.RandomState(3)
    img = np.zeros((H, W, 3), np.float32)
    par = np.array([236, 222, 186], np.float32)
    n = gaussian_filter(rs.randn((H + 7)//4, (W + 7)//4), 6); n = np.kron(n, np.ones((4, 4)))[:H, :W]
    n2 = gaussian_filter(rs.randn((H + 3)//2, (W + 3)//2), 1.2); n2 = np.kron(n2, np.ones((2, 2)))[:H, :W]
    img[:] = par
    img += (n * 90 + n2 * 10)[..., None] * np.array([1.0, 0.9, 0.7])
    # маска суши в px (y вниз для PIL)
    def toimg(pts): return [(x_, H - y_) for x_, y_ in pts]
    mk = Image.new("L", (W, H), 0); d = ImageDraw.Draw(mk)
    geoms = land.geoms if land.geom_type == "MultiPolygon" else [land]
    for g in geoms: d.polygon(toimg(PP(g.exterior.coords)), fill=255)
    def _fill_g(draw, g, fill=255):
        for q in (g.geoms if hasattr(g, "geoms") else [g]):
            if q.is_empty or q.geom_type != "Polygon":
                continue
            draw.polygon(toimg(PP(q.exterior.coords)), fill=fill)
    _fill_g(d, mole_g)
    _fill_g(d, pier_g)
    _fill_g(d, stilt_u)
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
    mk_st = Image.new("L", (W, H), 0); ds = ImageDraw.Draw(mk_st)
    _fill_g(ds, mole_g); _fill_g(ds, pier_g); _fill_g(ds, stilt_u)
    stm = gaussian_filter(np.asarray(mk_st, np.float32) / 255.0, 0.8)[..., None]
    wood = np.array([168, 126, 78], np.float32)
    mapcol = mapcol * (1 - stm) + (wood + (n * 40 + n2 * 8)[..., None] * np.array([1.0, 0.95, 0.85])) * stm
    # окно карты
    x0, y0, x1, y1 = MAP_RECT
    win = np.zeros((H, W, 1), np.float32); win[H - y1:H - y0, x0:x1] = 1
    img = img * (1 - win) + mapcol * win
    return np.clip(img, 0, 255).astype(np.uint8), dist

# ------------------------------------------------------------------ кварталы
def zone_of(x, y):
    s, n = xy_to_sn(x, y)
    if (not salt_u.is_empty and salt_u.buffer(6).contains(Point(x, y))) or (s < -300 and n < 180):
        return "salt"
    if n < 140:
        return "tonya"
    if s > 500 and n > 350:
        return "gates"
    if -80 <= s <= 360 and 160 <= n <= 460:
        return "wet"
    return "posad"

ZPAR = {
    "salt":    dict(cell=90, skip=0.88, ks=(1,),          gap=14, rot=8),
    "tonya":   dict(cell=68, skip=0.38, ks=(1, 1, 2),     gap=8,  rot=16),
    "wet":     dict(cell=46, skip=0.06, ks=(1, 2, 2, 3),  gap=3,  rot=22),
    "posad":   dict(cell=58, skip=0.22, ks=(1, 2, 2),     gap=6,  rot=12),
    "gates":   dict(cell=70, skip=0.40, ks=(1, 1, 2),     gap=10, rot=8),
}

def make_blocks():
    """Кварталы: тесные кривые Мокрые дворы, беднее Тоня, почти пустые соляные чеки, посад у храма."""
    out, courtyards, extra_gardens = [], [], []
    free = inside.difference(street_u).difference(unary_union([q.buffer(10) for q in squares])).difference(lm_u)
    free = free.difference(stream.buffer(40) if not stream.is_empty else Polygon()).difference(quay).difference(garden_u.buffer(4)).difference(citadel.buffer(10)).difference(salt_u.buffer(8) if not salt_u.is_empty else Polygon()).difference(stilt_u.buffer(6) if not stilt_u.is_empty else Polygon()).buffer(-4)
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
            if z in ("wet", "posad") and cc.area > 2800 and rnd.random() < (0.36 if z == "wet" else 0.24):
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
    # предместье у Северного тракта рисуется отдельно (make_suburb)
    return out, extra_gardens

def _rotbox(cx, cy, w, h, ang):
    g = box(-w / 2, -h / 2, w / 2, h / 2)
    return affinity.translate(affinity.rotate(g, ang, origin=(0, 0)), cx, cy)

def make_suburb():
    """Небольшое предместье за Северными воротами, вдоль тракта на СЗ (не до указателя)."""
    houses, yards, sheds, hitches = [], [], [], []
    hang0 = math.degrees(math.atan2(TY, TX))  # направление тракта (+s, СЗ)

    def tract_n(s):
        return 500 + (s - 760) * (120 / 490.0)

    def at(s, dn):
        return SN(s, tract_n(s) + dn)

    for s, dn, w, h, dang in (
        (850, 75, 46, 30, 8),
        (910, 90, 42, 28, -6),
        (970, 80, 44, 30, 10),
        (850, -75, 48, 32, -8),
        (920, -88, 42, 28, 7),
        (980, -70, 44, 30, -10),
    ):
        cx, cy = at(s, dn)
        houses.append(_rotbox(cx, cy, w, h, hang0 + dang))
    for s, dn, ww, hh in ((880, 55, 70, 48), (940, -50, 68, 46)):
        cx, cy = at(s, dn)
        yards.append(_rotbox(cx, cy, ww, hh, hang0))
    for s, dn, dang in ((960, 100, 6), (960, -95, -5)):
        cx, cy = at(s, dn)
        sheds.append(_rotbox(cx, cy, 26, 16, hang0 + dang))
    # коновязи сразу за воротами
    for dn in (40, -40):
        cx, cy = at(820, dn)
        hitches.append((cx, cy, hang0))
    return houses, yards, sheds, hitches

def fields():
    out = []
    zone = land.difference(inside.buffer(70)).difference(street_u.buffer(20)).difference(stream.buffer(40)).difference(SUBURB_ZONE)
    for gx in np.arange(XM0, XM1, 150):
        for gy in np.arange(YM0, YM1, 120):
            c = affinity.rotate(box(gx, gy, gx + 140, gy + 108), 12, origin=(gx, gy))
            if zone.contains(c) and rnd.random() < 0.7:
                out.append(c)
    return out

def trees(n=900, extra_gardens=()):
    zone = land.difference(inside.buffer(40)).difference(street_u.buffer(15)).difference(SUBURB_ZONE.buffer(-20))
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
    # сады внутри частокола: чуть гуще у посада, почти нет на Тоне и чеках
    zi = inside.difference(street_u).difference(lm_u).difference(quay).difference(salt_u)
    def n_in_zone(cond, count, rad=16):
        t = 0
        while count > 0 and t < 800:
            t += 1
            x = rnd.uniform(XM0, XM1); y = rnd.uniform(YM0, YM1)
            if not cond(x, y): continue
            if zi.contains(Point(x, y).buffer(rad)):
                pts.append((x, y)); count -= 1
    n_in_zone(lambda x, y: zone_of(x, y) == "posad", 70, 12)
    n_in_zone(lambda x, y: zone_of(x, y) == "wet", 40, 10)
    n_in_zone(lambda x, y: zone_of(x, y) == "gates", 12, 12)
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
    """Кружки номеров: стоят на точке; если тесно — смещаются (с выноской к точке). На суше, пирсах и мостках."""
    items = []
    for i, (n, dk, name, x, y) in enumerate(D["places"]):
        items.append(dict(n=n, dk=dk, name=name, tx=x, ty=y, x=x, y=y, k=i))
    landin = land.buffer(-R_NUM - 6)
    def _shrink(g, d):
        if g is None or g.is_empty: return Polygon()
        s = g.buffer(-d)
        return s if not s.is_empty else g
    ok = unary_union([g for g in (landin, pier_g.buffer(10) if not pier_g.is_empty else Polygon(), stilt_u.buffer(8) if not stilt_u.is_empty else Polygon()) if g is not None and not g.is_empty])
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
                    try:
                        nb = nearest_points(g, Point(a["x"], a["y"]))[0]
                    except Exception:
                        nb = Point(c0.x, c0.y)
                    vx, vy = a["x"] - nb.x, a["y"] - nb.y; vd = math.hypot(vx, vy) or 1
                    if g.contains(Point(a["x"], a["y"])): vx, vy = -vx, -vy
                    fx += vx / vd * 8; fy += vy / vd * 8
            if not ok.contains(Point(a["x"], a["y"])):
                nb = nearest_points(ok, Point(a["x"], a["y"]))[0]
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
    if not stream.is_empty and stream.length > 10:
        clipit(ax.add_collection(LineCollection([PP(stream.coords)], colors="#2c6d8c", linewidths=9, zorder=3.5)))
        clipit(ax.add_collection(LineCollection([PP(stream.coords)], colors="#8cc6d4", linewidths=4, zorder=3.6)))
    # деревянный настил у уреза
    qgs = [quay] if quay.geom_type == "Polygon" else list(getattr(quay, "geoms", []))
    qp = [MPoly(PP(g.exterior.coords), closed=True) for g in qgs if g.geom_type == "Polygon" and g.area > 80]
    if qp:
        clipit(ax.add_collection(PatchCollection(qp, facecolors="#c4a06a", edgecolors="none", alpha=.88, zorder=3.4)))
    # соляные чеки у воды (до улиц, чтобы не перекрыть номера позже)
    for g in salt_pans:
        if g.is_empty or g.geom_type != "Polygon":
            continue
        draw_poly(ax, PP(g.exterior.coords), fc="#c9b87a", ec="#6a5a30", lw=1.4, zorder=3.35)
        inner = g.buffer(-5)
        if not inner.is_empty and inner.geom_type == "Polygon":
            draw_poly(ax, PP(inner.exterior.coords), fc="#d8d4b0", ec="#8a7a48", lw=0.7, zorder=3.36, alpha=.92)
            # лёгкий блик рассола
            c = inner.centroid
            ax.add_patch(Circle(P(c.x, c.y), 6, fc="#eef0d8", ec="none", alpha=.45, zorder=3.37))
    # улицы
    for s, ln in streets:
        lwp = s["w"] * S * 0.72 * 1.39
        clipit(ax.plot(*zip(*PP(ln.coords)), color="#6d5332", lw=lwp * 0.72 + 3.2, solid_capstyle="round", zorder=4)[0])
    for s, ln in streets:
        lwp = s["w"] * S * 0.72 * 1.39
        clipit(ax.plot(*zip(*PP(ln.coords)), color="#ead9ae", lw=lwp * 0.72, solid_capstyle="round", zorder=4.1)[0])
    # мостик на Дороге к Ничьим
    if not stream.is_empty and len(D["streets"]) > 4:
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
    # кромка настила у уреза (дерево, не камень)
    qe = land.exterior.intersection(inside.buffer(24).union(quay.buffer(6)))
    for g in (qe.geoms if hasattr(qe, "geoms") else [qe]):
        if g.length > 10:
            clipit(ax.plot(*zip(*PP(g.coords)), color="#4a2e16", lw=9, zorder=4.4, solid_capstyle="butt")[0])
            clipit(ax.plot(*zip(*PP(g.coords)), color="#c4a06a", lw=5, zorder=4.5, solid_capstyle="butt")[0])
    # соляные чеки поверх настила, чтобы не утонули под улицей
    for g in salt_pans:
        if g.is_empty or g.geom_type != "Polygon":
            continue
        draw_poly(ax, PP(g.exterior.coords), fc="#b9a56a", ec="#5a4a24", lw=1.6, zorder=4.58)
        inner = g.buffer(-3)
        if not inner.is_empty and inner.geom_type == "Polygon":
            draw_poly(ax, PP(inner.exterior.coords), fc="#e6e0b8", ec="#8a7a48", lw=0.7, zorder=4.59)
            c = inner.centroid
            ax.add_patch(Circle(P(c.x - 4, c.y + 3), 5, fc="#f4f1d8", ec="none", alpha=.5, zorder=4.6))
    # молы: широкий каменный ствол и головка с сигнальным огнём
    for q in (mole_g.geoms if hasattr(mole_g, "geoms") else [mole_g]):
        if q.is_empty or q.geom_type != "Polygon":
            continue
        draw_poly(ax, PP(q.exterior.coords), fc="#9a9384", ec="#3e3a34", lw=2.0, zorder=4.6)
        inner = q.buffer(-7)
        if not inner.is_empty and inner.geom_type == "Polygon":
            draw_poly(ax, PP(inner.exterior.coords), fc="#c9c2b2", ec="none", lw=0, zorder=4.65)
    # швы кладки — поперёк ствола мола (не по оси листа), не на головке
    for m in D["moles"]:
        ln = LineString(m)
        head = Point(*m[-1]).buffer(40)
        for d in np.arange(12, max(12, ln.length - 40), 22):
            p = ln.interpolate(d)
            if head.contains(p):
                continue
            p2 = ln.interpolate(min(ln.length, d + 1))
            dx, dy = p2.x - p.x, p2.y - p.y
            nn = math.hypot(dx, dy) or 1
            nx, ny = -dy / nn, dx / nn
            hw = MOLE_HW - 3
            ax.plot(*zip(P(p.x + nx * hw, p.y + ny * hw), P(p.x - nx * hw, p.y - ny * hw)),
                    color="#6e685c", lw=0.8, zorder=4.68, alpha=.75)
    for m in D["moles"]:
        tx, ty = P(*m[-1])
        ax.add_patch(Circle((tx, ty), 28, fc="#7a7468", ec=INK, lw=2.0, zorder=4.85))
        ax.add_patch(Rectangle((tx - 9, ty - 9), 18, 22, fc="#5a554c", ec=INK, lw=1.6, zorder=4.9))
        ax.add_patch(Circle((tx, ty + 16), 18, fc="#ffb347", alpha=.40, ec="none", zorder=4.95))
        ax.add_patch(Circle((tx, ty + 14), 8, fc="#ffe27a", ec="#c45c12", lw=1.1, zorder=5.0))
    # пирсы
    for a, b, w in D["piers"]:
        w = max(w, 12)
        g = LineString([a, b]).buffer(w / 2, cap_style=2)
        draw_poly(ax, PP(g.exterior.coords), fc="#9b7448", ec="#3b2414", lw=1.6, zorder=4.8)
        L_ = math.hypot(b[0] - a[0], b[1] - a[1])
        for t in np.arange(10, L_, 14):
            p1 = (a[0] + (b[0] - a[0]) * t / L_, a[1] + (b[1] - a[1]) * t / L_)
            dx, dy = (b[0] - a[0]) / L_, (b[1] - a[1]) / L_
            ax.plot(*zip(P(p1[0] - dy * w / 2, p1[1] + dx * w / 2), P(p1[0] + dy * w / 2, p1[1] - dx * w / 2)), color="#5e4128", lw=0.8, zorder=4.85)
            # сваи под пирсом (короткие штрихи в сторону моря, −n)
            sx, sy = -NX * (w / 2 + 5), -NY * (w / 2 + 5)
            ax.plot(*zip(P(p1[0], p1[1]), P(p1[0] + sx, p1[1] + sy)), color="#3b2414", lw=1.6, zorder=4.79)
    # мостки / торговая платформа на сваях
    for g in stilts:
        if g.is_empty or g.geom_type != "Polygon":
            continue
        draw_poly(ax, PP(g.exterior.coords), fc="#b88956", ec="#3b2414", lw=1.8, zorder=4.75)
        inner = g.buffer(-4)
        if not inner.is_empty and inner.geom_type == "Polygon":
            draw_poly(ax, PP(inner.exterior.coords), fc="#d2ae78", ec="none", lw=0, zorder=4.76)
        bb = g.bounds
        # сваи сеткой
        xs = np.arange(bb[0] + 8, bb[2], 16)
        ys = np.arange(bb[1] + 8, bb[3], 16)
        for xx in xs:
            for yy in ys:
                if g.buffer(-3).contains(Point(xx, yy)):
                    ax.plot(*zip(P(xx, yy), P(xx - NX * 8, yy - NY * 8)), color="#3b2414", lw=1.5, zorder=4.74)
    # лодки и суда
    def _xf(g, x, y, ang):
        return affinity.translate(affinity.rotate(g, ang, origin=(0, 0)), x, y)
    def boat(x, y, ang, L=46, sail=False, wake=True):
        # короткий мягкий кильватер только у идущих, не у причаленных
        if wake:
            wpoly = _xf(Polygon([(-L*0.5, 0), (-L*0.88, -L*0.16), (-L*0.72, 0), (-L*0.88, L*0.16)]), x, y, ang)
            draw_poly(ax, PP(wpoly.exterior.coords), fc="#eef7f7", ec="none", alpha=.32, zorder=4.92)
        hull = Polygon([(-L/2, -L*0.18), (-L*0.35, -L*0.20), (L*0.28, -L*0.16), (L/2, 0), (L*0.28, L*0.16), (-L*0.35, L*0.20), (-L/2, L*0.18)])
        sh = _xf(affinity.translate(hull, 7, -6), x, y, ang)
        draw_poly(ax, PP(sh.exterior.coords), fc="#1a0e08", ec="none", alpha=.28, zorder=4.94)
        h = _xf(hull, x, y, ang)
        draw_poly(ax, PP(h.exterior.coords), fc="#6a4324", ec="#2a170a", lw=1.35, zorder=5)
        deck = _xf(Polygon([(-L*0.38, -L*0.11), (L*0.22, -L*0.10), (L*0.36, 0), (L*0.22, L*0.10), (-L*0.38, L*0.11)]), x, y, ang)
        draw_poly(ax, PP(deck.exterior.coords), fc="#8a5e38", ec="#2a170a", lw=0.7, zorder=5.04)
        # банки (сиденья) и уключины
        for t in (-0.18, 0.08):
            a_, b_ = _xf(Point((t*L, -L*0.10)), x, y, ang), _xf(Point((t*L, L*0.10)), x, y, ang)
            ax.plot(*zip(P(*a_.coords[0]), P(*b_.coords[0])), color="#3a2410", lw=1.1, zorder=5.06)
        # вёсла
        for side, t in ((-1, -0.05), (1, 0.12)):
            o0 = _xf(Point((t*L, side*L*0.12)), x, y, ang)
            o1 = _xf(Point((t*L - L*0.06, side*L*0.48)), x, y, ang)
            ax.plot(*zip(P(*o0.coords[0]), P(*o1.coords[0])), color="#3a2410", lw=1.5, zorder=5.07)
        if sail:
            sp = _xf(Polygon([(-L*0.08, 0), (L*0.16, L*0.04), (-L*0.04, L*0.32), (-L*0.22, L*0.04)]), x, y, ang)
            draw_poly(ax, PP(sp.exterior.coords), fc="#f4ecd8", ec="#2a170a", lw=1.0, zorder=5.1)
    def warship(x, y, ang, L=110, sail=True, wake=True):
        # местные координаты: нос в +x, корма в -x; ang=0 — на восток
        if wake:
            wpoly = Polygon([(-L*0.52, 0), (-L*0.95, -L*0.18), (-L*0.78, 0), (-L*0.95, L*0.18)])
            draw_poly(ax, PP(_xf(wpoly, x, y, ang).exterior.coords), fc="#eef7f7", ec="none", alpha=.30, zorder=4.91)
            for side in (-1, 1):
                pts = [_xf(Point((-L*0.5 - i*L*0.07, side*(L*0.03 + i*L*0.035))), x, y, ang).coords[0] for i in range(4)]
                ax.plot(*zip(*[P(*q) for q in pts]), color="#f4fafa", lw=1.4, alpha=.45, zorder=4.92)
        hull = Polygon([
            (-L/2, -L*0.155), (-L*0.42, -L*0.20), (L*0.18, -L*0.19), (L*0.38, -L*0.12),
            (L/2, 0),
            (L*0.38, L*0.12), (L*0.18, L*0.19), (-L*0.42, L*0.20), (-L/2, L*0.155),
            (-L/2 + L*0.04, 0),
        ])
        # тень корпуса
        draw_poly(ax, PP(_xf(affinity.translate(hull, 10, -8), x, y, ang).exterior.coords),
                  fc="#1a0e08", ec="none", alpha=.30, zorder=4.94)
        h = _xf(hull, x, y, ang)
        draw_poly(ax, PP(h.exterior.coords), fc="#3e2616", ec="#140a06", lw=1.8, zorder=5)
        # привальный брус
        strake = Polygon([(-L*0.46, -L*0.175), (L*0.28, -L*0.165), (L*0.28, -L*0.135), (-L*0.46, -L*0.145)])
        for sg in (strake, affinity.scale(strake, 1, -1, origin=(0, 0))):
            draw_poly(ax, PP(_xf(sg, x, y, ang).exterior.coords), fc="#2a180e", ec="none", zorder=5.02)
        # палуба
        deck = Polygon([(-L*0.40, -L*0.11), (L*0.22, -L*0.115), (L*0.36, 0), (L*0.22, L*0.115), (-L*0.40, L*0.11)])
        draw_poly(ax, PP(_xf(deck, x, y, ang).exterior.coords), fc="#8a6240", ec="#2a170a", lw=0.9, zorder=5.05)
        # палубные доски
        for t in np.linspace(-0.32, 0.18, 7):
            a_, b_ = _xf(Point((t*L, -L*0.09)), x, y, ang), _xf(Point((t*L, L*0.09)), x, y, ang)
            ax.plot(*zip(P(*a_.coords[0]), P(*b_.coords[0])), color="#5a3a22", lw=0.5, alpha=.55, zorder=5.06)
        # ют и бак
        aft = Polygon([(-L*0.46, -L*0.13), (-L*0.22, -L*0.13), (-L*0.22, L*0.13), (-L*0.46, L*0.13)])
        fore = Polygon([(L*0.18, -L*0.09), (L*0.36, -L*0.06), (L*0.36, L*0.06), (L*0.18, L*0.09)])
        draw_poly(ax, PP(_xf(aft, x, y, ang).exterior.coords), fc="#5c3c24", ec="#1a0e08", lw=1.05, zorder=5.08)
        draw_poly(ax, PP(_xf(fore, x, y, ang).exterior.coords), fc="#5c3c24", ec="#1a0e08", lw=1.0, zorder=5.08)
        # руль у кормы
        rud = Polygon([(-L*0.52, -L*0.04), (-L/2, -L*0.03), (-L/2, L*0.03), (-L*0.52, L*0.04)])
        draw_poly(ax, PP(_xf(rud, x, y, ang).exterior.coords), fc="#2a170a", ec="#140a06", lw=0.8, zorder=5.07)
        # мачты с реями (чуть «вбок», чтобы читались в плане)
        for t, mh in ((-0.10, 0.40), (0.16, 0.34)):
            base = (t * L, 0)
            top = (t * L + L*0.015, L * mh * 0.15)
            # тень мачты на палубе
            ax.plot(*zip(P(*_xf(Point(base), x, y, ang).coords[0]),
                         P(*_xf(Point((base[0] + 8, base[1] - 6)), x, y, ang).coords[0])),
                    color="#1a0e08", lw=2.0, alpha=.35, zorder=5.12)
            bpt, tpt = _xf(Point(base), x, y, ang), _xf(Point(top), x, y, ang)
            ax.plot(*zip(P(*bpt.coords[0]), P(*tpt.coords[0])), color="#2a170a", lw=3.2, zorder=5.3)
            # рея
            y0 = _xf(Point((t*L - L*0.16, L*0.04)), x, y, ang)
            y1 = _xf(Point((t*L + L*0.18, L*0.10)), x, y, ang)
            ax.plot(*zip(P(*y0.coords[0]), P(*y1.coords[0])), color="#2a170a", lw=1.7, zorder=5.28)
            ax.add_patch(Circle(P(*bpt.coords[0]), 3.0, fc="#2a170a", ec="none", zorder=5.31))
        if sail:
            s1 = _xf(Polygon([(-L*0.26, L*0.02), (L*0.06, L*0.07), (-L*0.06, L*0.40), (-L*0.38, L*0.08)]), x, y, ang)
            s2 = _xf(Polygon([(L*0.02, L*0.02), (L*0.26, L*0.06), (L*0.12, L*0.32), (-L*0.10, L*0.06)]), x, y, ang)
            draw_poly(ax, PP(s1.exterior.coords), fc="#f1e6cc", ec="#2a170a", lw=1.15, zorder=5.22)
            draw_poly(ax, PP(s2.exterior.coords), fc="#e8d7b2", ec="#2a170a", lw=1.05, zorder=5.24)
            # складка паруса
            f1 = _xf(Point((-L*0.14, L*0.18)), x, y, ang)
            f2 = _xf(Point((-L*0.02, L*0.22)), x, y, ang)
            ax.plot(*zip(P(*f1.coords[0]), P(*f2.coords[0])), color="#cbb892", lw=0.8, zorder=5.25)
            # простой рыбацкий вымпел (не Хребта)
            mast = _xf(Point((0.16 * L, 0)), x, y, ang)
            tip = _xf(Point((0.16 * L + L*0.03, L*0.22)), x, y, ang)
            ax.plot(*zip(P(*mast.coords[0]), P(*tip.coords[0])), color="#c4b070", lw=2.2, zorder=5.32)
    for sh in D.get("ships", []):
        kind = sh.get("kind", "boat")
        if kind in ("war", "schooner"):
            warship(sh["x"], sh["y"], sh["ang"], sh["L"], sh.get("sail", True), sh.get("wake", True))
        else:
            boat(sh["x"], sh["y"], sh["ang"], sh["L"], sh.get("sail", False), sh.get("wake", True))
    # сады и скверы (до домов)
    all_gardens = list(gardens)
    # деревья и дома считаем после, extra_gardens из make_blocks
    # --- временно: make_blocks раньше деревьев
    hs, extra_gardens = make_blocks()
    sub_houses, sub_yards, sub_sheds, sub_hitches = make_suburb()
    hs = list(hs) + sub_houses
    all_gardens += [g for g in extra_gardens if g.geom_type == "Polygon" and g.area > 300]
    # дворы предместья
    for yrd in sub_yards:
        draw_poly(ax, PP(yrd.exterior.coords), fc="#c5c080", ec="#6a6840", lw=1.3, alpha=.85, zorder=5.12)
        # лёгкая изгородь
        ax.plot(*zip(*PP(list(yrd.exterior.coords))), color="#5a4a30", lw=1.6, zorder=5.13, solid_joinstyle="miter")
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
    roofs = ["#a4553a", "#b86b45", "#8e4a32", "#a8825a", "#7f6a58", "#b5764f", "#94583a", "#8a6a50", "#6a5040", "#9a7a58"]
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
    # сараи и коновязь предместья
    for shd in sub_sheds:
        draw_poly(ax, PP(affinity.translate(shd, 5, -5).exterior.coords), fc="#2b1a0c", ec="none", alpha=.3, zorder=5.55)
        draw_poly(ax, PP(shd.exterior.coords), fc="#6a4e32", ec="#2a170a", lw=1.2, zorder=5.58)
        b = shd.minimum_rotated_rectangle
        if b.geom_type == "Polygon":
            c = list(b.exterior.coords)
            e1 = math.dist(c[0], c[1]); e2 = math.dist(c[1], c[2])
            if e1 >= e2:
                a_, b_ = ((c[1][0]+c[2][0])/2, (c[1][1]+c[2][1])/2), ((c[3][0]+c[0][0])/2, (c[3][1]+c[0][1])/2)
            else:
                a_, b_ = ((c[0][0]+c[1][0])/2, (c[0][1]+c[1][1])/2), ((c[2][0]+c[3][0])/2, (c[2][1]+c[3][1])/2)
            ax.plot(*zip(P(*a_), P(*b_)), color="#c9a070", lw=0.9, zorder=5.59)
    for hx, hy, hang in sub_hitches:
        # два столба и жердь
        for t in (-14, 14):
            px, py = _xf(Point((t, 0)), hx, hy, hang).coords[0]
            ax.add_patch(Circle(P(px, py), 3.2, fc="#4a3220", ec="#1e1208", lw=0.8, zorder=5.62))
        a = _xf(Point((-16, 0)), hx, hy, hang).coords[0]
        b = _xf(Point((16, 0)), hx, hy, hang).coords[0]
        ax.plot(*zip(P(*a), P(*b)), color="#3a2410", lw=2.2, zorder=5.61)
        # корыто
        tr = _xf(box(-8, -7, 8, -2), hx, hy, hang)
        draw_poly(ax, PP(tr.exterior.coords), fc="#5a4030", ec="#1e1208", lw=0.8, zorder=5.6)
    # важные здания
    for l, g in lms:
        k = l["kind"]
        if k == "stilts":
            continue  # мостки уже нарисованы как платформы на сваях
        if k == "temple":
            cx, cy = P(*l["c"]); r = l["r"]
            ax.add_patch(Circle((cx + 8, cy - 8), r, fc="#2b1a0c", alpha=.35, zorder=5.7))
            ax.add_patch(Circle((cx, cy), r, fc="#dfe6e8", ec=INK, lw=2.4, zorder=5.8))
            ax.add_patch(Circle((cx, cy), r * 0.62, fc="#8fb3c6", ec=INK, lw=1.8, zorder=5.9))
            for a_ in range(0, 360, 45):
                ax.plot([cx + math.cos(math.radians(a_)) * r * 0.62, cx + math.cos(math.radians(a_)) * r], [cy + math.sin(math.radians(a_)) * r * 0.62, cy + math.sin(math.radians(a_)) * r], color=INK, lw=1.2, zorder=5.95)
            continue
        col = {"rospis": "#6f7f8c", "keep": "#5b5550", "barracks": "#7d6f5c", "arsenal": "#57524b", "granary": "#c8a24d", "stone": "#8a6a48", "yard": "#a8825a"}[k]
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
    # частокол по суше (концы у уреза, в море не выносится); слабый земляной вал изнутри
    if not wall_line.is_empty:
        bank = inside.difference(inside.buffer(-16)).intersection(wall_line.buffer(22))
        bgs = [bank] if bank.geom_type == "Polygon" else list(getattr(bank, "geoms", []))
        for g in bgs:
            if g.geom_type == "Polygon" and g.area > 40:
                draw_poly(ax, PP(g.exterior.coords), fc="#8a6a40", ec="none", alpha=.55, zorder=6.05)
        wl = PP(wall_pts)
        ax.plot(*zip(*wl), color="#2a170a", lw=9, zorder=6.2, solid_joinstyle="round")
        ax.plot(*zip(*wl), color="#6a4220", lw=5.5, zorder=6.25, solid_joinstyle="round")
        # столбы частокола, кроме разрыва ворот
        gate_gaps = []
        for rec in D.get("gates") or []:
            gx, gy = rec[1], rec[2]
            d_ = wall_line.project(Point(gx, gy))
            gate_gaps.append((d_ - 30, d_ + 30))
        for d in np.arange(0, wall_line.length, 11):
            if any(a <= d <= b for a, b in gate_gaps):
                continue
            q = wall_line.interpolate(d)
            ax.add_patch(Circle(P(q.x, q.y), 3.4, fc="#4a2e16", ec="#1e1208", lw=0.6, zorder=6.4))
        # чуть крупнее столбы на урезе (не каменные башни)
        for x, y in (wall_pts[0], wall_pts[-1]):
            ax.add_patch(Circle(P(x, y), 7, fc="#5a3a20", ec="#1e1208", lw=1.4, zorder=6.42))
    # ворота: разрыв + две деревянные башенки
    for n, gx, gy, nm in D["gates"]:
        d_ = wall_line.project(Point(gx, gy)); a = wall_line.interpolate(max(0, d_ - 26)); b = wall_line.interpolate(d_ + 26)
        ax.plot(*zip(P(a.x, a.y), P(b.x, b.y)), color="#ead9ae", lw=13, zorder=6.35)
        for q in (wall_line.interpolate(max(0, d_ - 34)), wall_line.interpolate(d_ + 34)):
            cx, cy = P(q.x, q.y)
            ax.add_patch(Rectangle((cx - 13, cy - 13), 26, 26, fc="#7a5230", ec="#2a170a", lw=2.2, zorder=6.45))
            ax.add_patch(Rectangle((cx - 7, cy - 7), 14, 14, fc="#c4a06a", ec="#2a170a", lw=1.0, zorder=6.46))
    # внутренние стены цитадели
    if D.get("citadel_wall"):
        cw = PP(D["citadel_wall"] + D["citadel_wall"][:1])
        ax.plot(*zip(*cw), color="#3e352c", lw=11, zorder=6.5, solid_joinstyle="round")
        ax.plot(*zip(*cw), color="#9a8b74", lw=6.5, zorder=6.55, solid_joinstyle="round")
        for x, y in D["citadel_wall"]:
            cx, cy = P(x, y)
            ax.add_patch(Circle((cx, cy), 13, fc="#8f8573", ec="#3e352c", lw=2.2, zorder=6.6))
        # южные ворота цитадели — гауптвахта сразу внутри
        if D.get("citadel_gate"):
            cln = LineString(D["citadel_wall"] + D["citadel_wall"][:1])
            gx, gy = D["citadel_gate"]
            d_ = cln.project(Point(gx, gy))
            a = cln.interpolate(max(0, d_ - 22)); b = cln.interpolate(min(cln.length, d_ + 22))
            ax.plot(*zip(P(a.x, a.y), P(b.x, b.y)), color="#ead9ae", lw=8, zorder=6.56)
            for q in (cln.interpolate(max(0, d_ - 28)), cln.interpolate(min(cln.length, d_ + 28))):
                cx, cy = P(q.x, q.y)
                ax.add_patch(Rectangle((cx - 11, cy - 11), 22, 22, fc="#8f8573", ec="#3e352c", lw=2.0, zorder=6.62))
    # насест вестовых драконов — небольшая площадка, не боевое крыло
    if nest:
        cx, cy = P(*nest["c"]); r = nest.get("r", 36) * S
        ax.add_patch(Circle((cx + 4, cy - 4), r + 4, fc="#2b1a0c", alpha=.3, zorder=6.6))
        ax.add_patch(Circle((cx, cy), r + 3, fc="#8a7a60", ec=INK, lw=2.4, zorder=6.7))
        ax.add_patch(Circle((cx, cy), r * 0.72, fc="#c4b496", ec="#3e352c", lw=1.6, zorder=6.75))
        # жёрдочка и кольцо
        ax.plot([cx - r * 0.45, cx + r * 0.45], [cy + r * 0.1, cy + r * 0.1], color="#3a2410", lw=3.2, zorder=6.8)
        ax.plot([cx, cx], [cy - r * 0.4, cy + r * 0.55], color="#3a2410", lw=3.6, zorder=6.8)
        ax.add_patch(Circle((cx, cy + r * 0.55), 5, fc="#d8d0bd", ec=INK, lw=1.2, zorder=6.85))
        # кольца на помосте
        for a_, rad in ((-35, 0.4), (40, 0.35), (160, 0.38)):
            ax.add_patch(Circle((cx + math.cos(math.radians(a_))*r*rad, cy + math.sin(math.radians(a_))*r*rad), 6, fc="none", ec="#5a4030", lw=1.8, zorder=6.82))
    # ---------------- надписи районов (разрядка), стрелки-указатели
    names = []
    reserved_map = []
    for k, d in D["districts"].items():
        if not d["label"]: continue
        x, y = d["label"]
        on_land = (not inside.is_empty and inside.buffer(40).contains(Point(x, y)))
        # на суше — узкая разрядка, иначе подпись шириной с квартал накрывает номера
        raw = d["label_text"]
        t = (" ".join(list(raw))) if on_land else spaced(raw)
        cx, cy = P(x, y)
        fpx = 86 if on_land else (104 if len(raw) <= 6 else 92)
        ax.text(cx, cy, t, fontproperties=FP(F_TITLE, fpx), color="#3b1f0c", alpha=.92, ha="center", va="center", zorder=8, path_effects=halo("#f4e8c6", 18))
        r = text_box(cx, cy, t, F_TITLE, fpx, 4)
        names.append(dict(text=t, rect=r, leader=None, pad=(0, 0)))
        reserved_map.append(box(*r))
    for a in D["arrows"]:
        x, y = a["at"]; cx, cy = P(x, y)
        side = a["side"]
        ang = {"N": 90, "S": -90, "E": 0, "SE": -42, "NW": 138, "W": 180}[side]
        tip = (min(max(cx, MAP_RECT[0] + 30), MAP_RECT[2] - 30), min(max(cy, MAP_RECT[1] + 30), MAP_RECT[3] - 30))
        arrow_glyph(ax, tip[0], tip[1], ang)
        fpx = 40
        w_, h_ = measure(a["text"], F_BI, fpx)
        ra = math.radians(ang)
        if side == "N": tx, ty, ha = tip[0] + 60 + w_ / 2, tip[1] - 70, "center"
        elif side == "S": tx, ty, ha = tip[0] + 60 + w_ / 2, tip[1] + 70, "center"
        elif side == "E": tx, ty, ha = tip[0] - 30 - w_ / 2, tip[1] + 60 + h_ / 2, "center"
        elif side == "NW": tx, ty, ha = tip[0] + 36 + w_ / 2, tip[1] - 86, "center"
        else: tx, ty, ha = tip[0] - 80 - w_ / 2, tip[1] - 10 + h_ / 2 + 50, "center"
        ax.text(tx, ty, a["text"], fontproperties=FP(F_BI, fpx), color="#2a170a", ha="center", va="center", zorder=41, linespacing=1.05, path_effects=halo("#f6ecd0", 8))
        r = text_box(tx, ty, a["text"], F_BI, fpx, 4)
        names.append(dict(text=a["text"], rect=r, leader=None, pad=(0, 0)))
        reserved_map.append(box(*r))
        ab = Point(tip).buffer(110)
        reserved_map.append(ab)
    # картуш над морем (юго-запад, левый низ листа)
    cx0, cy0 = MAP_RECT[0] + 40, MAP_RECT[1] + 40
    cw, ch = 1320, 280
    cart = (cx0, cy0, cx0 + cw, cy0 + ch)
    ax.add_patch(FancyBboxPatch((cart[0] + 10, cart[1] - 10), cw, ch, boxstyle="round,pad=0,rounding_size=22", fc="#1a1208", alpha=.3, ec="none", zorder=30))
    ax.add_patch(FancyBboxPatch((cart[0], cart[1]), cw, ch, boxstyle="round,pad=0,rounding_size=22", fc="#f6ebcc", ec=INK, lw=3.4, zorder=31))
    ax.add_patch(FancyBboxPatch((cart[0] + 12, cart[1] + 12), cw - 24, ch - 24, boxstyle="round,pad=0,rounding_size=14", fc="none", ec="#8a5a2a", lw=1.6, zorder=32))
    ax.text(cart[0] + cw / 2, cart[3] - 92, D["meta"]["title"], fontproperties=FP(F_TITLE, 112), color="#2a1608", ha="center", va="center", zorder=33)
    sub = D["meta"]["subtitle"].replace(" · ", chr(10))
    ax.text(cart[0] + cw / 2, cart[1] + 78, sub, fontproperties=FP(F_I, 30), color="#4a2c14", ha="center", va="center", zorder=33, linespacing=1.15)
    # ---------------- номера
    reserved_px = [box(*cart).buffer(10)] + reserved_map
    # в метры: px -> m
    def px2m(g): return affinity.translate(affinity.scale(g, 1 / S, 1 / S, origin=(0, 0)), XM0 - M / S, YM0 - M / S)
    reserved_m = [px2m(g) for g in reserved_px]
    for sh in D.get("ships", []):
        reserved_m.append(_rotbox(sh["x"], sh["y"], sh["L"] + 12, sh["L"] * 0.42 + 10, sh["ang"]))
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
    ax.text((lx0 + lx1) / 2, ly1 - 66, "Места города", fontproperties=FP(F_TITLE, 76), color="#2a1608", ha="center", va="center", zorder=23)
    ax.plot([lx0 + 50, lx1 - 50], [ly1 - 116, ly1 - 116], color="#8a5a2a", lw=1.6, zorder=23)
    groups = []
    for k, d in D["districts"].items():
        groups.append((k, d, [p for p in D["places"] if p[1] == k]))
    col_w = (lx1 - lx0 - 80) / 2
    col_x = [lx0 + 36, lx0 + 36 + col_w + 8]
    # левая колонка: А, Б; правая: В, Г, Д
    split = 2
    y_top = ly1 - 160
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

    # растягиваем строки и поднимаем розу, чтобы не было пустого поля между ключом и линейкой
    name_fpx0, headh = 44, 112
    def _col_const(chunk, headh, fpx):
        y = 0
        for k, d, ps in chunk:
            y += headh
            for n, dk, name, *_ in ps:
                lab, maxw, fp = name, col_w - 100, fpx
                while measure(lab, F_R, fp)[0] > maxw * 1.6 and fp > 28: fp -= 1
                extra = wrap_lab(lab, F_R, fp, maxw).count("\n")
                y += (8 if extra else 0) + extra * (fp * 0.9)
            y += 8
        return y
    # обе колонки заканчиваются на одной линии сразу над ключом;
    # ключ, роза и линейка — сразу под ними, без пустого поля внизу панели
    key_h, compass_h = 186, 310
    y_target_end = ly0 + 36 + key_h + compass_h + 100
    def rowh_for(chunk):
        n = sum(len(ps) for _, _, ps in chunk)
        const = _col_const(chunk, headh, name_fpx0)
        return float(max(92, (y_top - y_target_end - const) / max(1, n)))

    for ci, chunk in enumerate((groups[:split], groups[split:])):
        y = ycols[ci]; x0 = col_x[ci]
        rowh = rowh_for(chunk)
        seen = set()
        for k, d, ps in chunk:
            ax.text(x0 + 8, y, f"{k}. {d['name']}", fontproperties=FP(F_B, 52), color=d["color"], ha="left", va="center", zorder=23, path_effects=halo("#f7ebc9", 3))
            y -= headh
            for n, dk, name, *_ in ps:
                if n in seen: continue
                seen.add(n)
                cx = x0 + 36
                ax.add_patch(Circle((cx, y), 30, fc="#fbf3dc", ec="#1e1208", lw=1.8, zorder=23))
                ax.add_patch(Circle((cx, y), 26, fc=d["color"], ec="none", zorder=23.5))
                ax.text(cx, y - 1, str(n), fontproperties=FP(F_B, 32), color="white", ha="center", va="center", zorder=24)
                lab = name + (" (север и юго-восток)" if n == 29 else "")
                fpx = 44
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
    keys = [("wall", "Частокол и земляной вал"), ("street", "Улица / тракт"), ("pier", "Мостки и причал на сваях"), ("salt", "Соляной чек"), ("ship", "Рыбацкая лодка / шхуна"), ("arrow", "Указатель к месту за листом")]
    y -= 30
    ycol = y
    for ki, (kind, lab) in enumerate(keys):
        x0 = lx0 + 46 + (ki // 3) * 800
        y = ycol - (ki % 3) * 52
        if kind == "wall":
            ax.plot([x0, x0 + 66], [y, y], color="#2a170a", lw=10, zorder=23); ax.plot([x0, x0 + 66], [y, y], color="#6a4220", lw=6, zorder=23.2)
            for k_ in (8, 22, 36, 50):
                ax.add_patch(Circle((x0 + k_, y), 3.2, fc="#4a2e16", ec="#1e1208", lw=0.5, zorder=23.3))
        elif kind == "street":
            ax.plot([x0, x0 + 66], [y, y], color="#6d5332", lw=16, zorder=23); ax.plot([x0, x0 + 66], [y, y], color="#ead9ae", lw=12, zorder=23.2)
        elif kind == "pier":
            ax.add_patch(Rectangle((x0, y - 9), 66, 18, fc="#9b7448", ec="#3b2414", lw=1.4, zorder=23))
        elif kind == "salt":
            ax.add_patch(Rectangle((x0, y - 10), 66, 20, fc="#c9b87a", ec="#6a5a30", lw=1.2, zorder=23))
            ax.add_patch(Rectangle((x0 + 6, y - 6), 54, 12, fc="#d8d4b0", ec="#8a7a48", lw=0.7, zorder=23.1))
        elif kind == "ship":
            ax.add_patch(MPoly([(x0 + 4, y - 6), (x0 + 50, y - 8), (x0 + 66, y), (x0 + 50, y + 8), (x0 + 4, y + 6)], fc="#4a2e1a", ec="#1a0e08", lw=1.2, zorder=23))
            ax.add_patch(MPoly([(x0 + 22, y), (x0 + 40, y + 4), (x0 + 28, y + 16), (x0 + 14, y + 3)], fc="#efe4c8", ec="#2a170a", lw=0.8, zorder=23.2))
        elif kind == "arrow":
            ax.add_patch(MPoly([(x0 + 66, y), (x0 + 30, y + 16), (x0 + 38, y), (x0 + 30, y - 16)], fc="#f3e3bd", ec="#3a2410", lw=2, zorder=23))
        ax.text(x0 + 80, y, lab, fontproperties=FP(F_R, 32), color="#24130a", ha="left", va="center", zorder=24)
    leg_bottom = ycol - 2 * 52 - 30
    # роза и линейка — сразу под ключом
    rr = 130
    rx = lx0 + 250
    ry = leg_bottom - 24 - rr * 1.5
    ry = max(ry, ly0 + 44 + rr * 1.40)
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
    ax.text(bx + L_ / 2, sy0 + 26, "город ~1,7 км вдоль берега · пешком ~20 мин", fontproperties=FP(F_I, 28), color="#4a2c14", ha="center", va="center", zorder=32)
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
    walk = unary_union([g for g in (land, mole_g, pier_g, stilt_u) if g is not None and not g.is_empty])
    walk_px = affinity.translate(affinity.scale(walk, S, S, origin=(0, 0)), M - XM0 * S, M - YM0 * S)
    for ic in icons:
        if not walk_px.contains(Point(ic["geom"].centroid)):
            conf.append(dict(kind="номер-в-море", a=ic["name"], b="вода", area=0))
    legend_over = leg_bottom < LEG_RECT[1] + 20
    if legend_over: conf.append(dict(kind="легенда-переполнена", a="легенда", b="низ панели", area=round(LEG_RECT[1] + 20 - leg_bottom, 1)))
    txt = OC.format_report(conf, "карта города Солёный Ряд")
    print(txt, flush=True)
    os.makedirs(os.path.join(HERE, "overlap-check"), exist_ok=True)
    open(os.path.join(HERE, "overlap-check", "report-city-ryad.txt"), "w").write(txt + "\n")
    moved = [(it["n"], round(math.hypot(it["x"] - it["tx"], it["y"] - it["ty"]))) for it in items if math.hypot(it["x"] - it["tx"], it["y"] - it["ty"]) > 5]
    print("смещены (№, м):", moved)
    if do_audit:
        plt.close(fig); return conf
    out = os.path.join(HERE, "city-art")
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "ryad.png"), dpi=dpi)
    plt.close(fig)
    im = Image.open(os.path.join(out, "ryad.png")).convert("RGB")
    im.save(os.path.join(out, "ryad-full.jpg"), quality=90)
    pv = im.resize((2000, int(2000 * im.size[1] / im.size[0])), Image.LANCZOS); pv.save(os.path.join(out, "ryad-preview.jpg"), quality=90)
    print("готово", im.size)
    return conf

if __name__ == "__main__":
    render(do_audit="--audit" in sys.argv)
