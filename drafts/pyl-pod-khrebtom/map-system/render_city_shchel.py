#!/usr/bin/env python3
"""Карта Щели (черновик, не канон).
Данные: cities/shchel-city.json (метры, x — восток, y — север; оси как в layout, без поворота).
Выход: city-art/shchel.png, shchel-full.jpg (q90), shchel-preview.jpg;
       overlap-check/report-city-shchel.txt
  python render_city_shchel.py [--audit]
Не меняет другие render_city_*.py и layout.json.
"""
import json, math, os, sys, random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MPoly, Circle, Rectangle, FancyBboxPatch, Ellipse, FancyArrowPatch
from matplotlib.collections import PatchCollection, LineCollection
from matplotlib.font_manager import FontProperties
import matplotlib.patheffects as pe
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, distance_transform_edt
from shapely.geometry import Polygon, LineString, Point, box, MultiPolygon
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

D = json.load(open(os.path.join(HERE, "cities", "shchel-city.json")))
XM0, XM1, YM0, YM1 = D["meta"]["extent"]
S = 3.80                      # px на метр (лист 0,40×0,30 км, бухта ~⅔ высоты; пляж на западе)
M = 96
LEG_W = 1120
MW, MH = int((XM1 - XM0) * S), int((YM1 - YM0) * S)
W = M + MW + 44 + LEG_W + M
H = M + MH + M
MAP_RECT = (M, M, M + MW, M + MH)
def P(x, y): return (M + (x - XM0) * S, M + (y - YM0) * S)
def PP(pts): return [P(x, y) for x, y in pts]
INK = "#2a1a0c"
COL = D.get("color") or "#6b4524"
rnd = random.Random(21)
R_NUM = 36
map_box = box(XM0, YM0, XM1, YM1)

def _rotbox(cx, cy, w, h, ang):
    g = box(-w / 2, -h / 2, w / 2, h / 2)
    return affinity.translate(affinity.rotate(g, ang, origin=(0, 0)), cx, cy)

def _ellipse(c, rx, ry, ang):
    return affinity.rotate(affinity.translate(
        affinity.scale(Point(0, 0).buffer(1), rx, ry), c[0], c[1]), ang, origin=tuple(c))

# --- берег, море, расселина
cleft = Polygon(D["cleft"]).buffer(0)
sw = list(D["shore_west"])
se = list(D["shore_east"])
sea_open_pts = (
    [(XM0 - 20, YM0 - 20), (XM1 + 20, YM0 - 20)]
    + list(reversed(se))
    + list(reversed(sw))
)
sea_open = Polygon(sea_open_pts).buffer(0)
sea = unary_union([sea_open, cleft]).intersection(map_box).buffer(0)
land = map_box.difference(sea).buffer(0)
# полки у подножия обрыва (из данных), обрыв и плато
_ledges = []
for L in D.get("ledges") or []:
    g = Polygon(L).buffer(0).intersection(land).buffer(0)
    if not g.is_empty:
        _ledges.append(g)
ledge_u = unary_union(_ledges).buffer(0) if _ledges else Polygon()
beach = Polygon(D["beach"]).buffer(0).intersection(land).buffer(0) if D.get("beach") else Polygon()
cape_cliff = sea_open.buffer(10).intersection(land).difference(beach.buffer(2)).buffer(0)
cleft_cliff = cleft.buffer(28).intersection(land).difference(ledge_u.buffer(0.5)).buffer(0)
cliff_face = unary_union([cleft_cliff, cape_cliff]).difference(ledge_u).difference(beach).buffer(0)
# плато на мысах: Дозор стоит на западном, лампа — на восточном, не на склоне
west_cape_top = land.intersection(box(-72, -6, -18, 30)).difference(sea.buffer(9)).buffer(0)
east_cape_top = land.intersection(box(10, -22, 50, 6)).difference(sea.buffer(8)).buffer(0)
cliff_face = cliff_face.difference(west_cape_top).difference(east_cape_top).buffer(0)
plateau = land.difference(cliff_face).difference(ledge_u).difference(beach).buffer(0)
rock_band = cliff_face  # совместимость с прежними ссылками
terraces = []
for T in D.get("terraces") or []:
    g = Polygon(T).buffer(0).intersection(land).buffer(0)
    if not g.is_empty:
        terraces.append(g)
terrace_u = unary_union(terraces).buffer(0) if terraces else Polygon()
houses = [Polygon(h).buffer(0) for h in (D.get("houses") or [])]
sheds = [Polygon(h).buffer(0) for h in (D.get("sheds") or [])]
dryers = [Polygon(h).buffer(0) for h in (D.get("dryers") or [])]
cistern = D.get("cistern") or {}
house_u = unary_union([g for g in houses + sheds if not g.is_empty]).buffer(0) if (houses or sheds) else Polygon()
walls = D.get("walls") or []

yards = {k: Polygon(v).buffer(0) for k, v in D["yards"].items()}
lms = [(l, Polygon(l["poly"])) for l in D["landmarks"]]
lm_u = unary_union([g.buffer(2) for _, g in lms]) if lms else Polygon()
stalls = [Polygon(s) for s in D.get("stalls") or []]
piers = [LineString([p["a"], p["b"]]).buffer(p["w"] / 2, cap_style=2) for p in D.get("piers") or []]
pier_u = unary_union(piers) if piers else Polygon()
paths = [(p, LineString(p["pts"])) for p in D.get("paths") or []]
path_u = unary_union([ln.buffer(p["w"] / 2, cap_style=2, join_style=2) for p, ln in paths]) if paths else Polygon()
reefs = [_ellipse(r["c"], r["rx"], r["ry"], r["ang"]) for r in D.get("reefs") or []]
reef_u = unary_union(reefs) if reefs else Polygon()
def catmull_rom_line(pts, n_per_seg=28, alpha=0.5):
    """Центростремительный Catmull–Rom: гладкая кривая через точки, без острых изломов."""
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

fair_ln = catmull_rom_line(D["fairway"]["pts"]) if D.get("fairway") and D["fairway"].get("pts") else None
niche_g = _rotbox(*D["niche"]["c"], D["niche"]["w"], D["niche"]["h"], D["niche"]["ang"]) if D.get("niche") else Polygon()

def raster_base():
    """Пергамент по полям; в окне — море на юге, каменистый берег и расселина."""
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
        geoms = [g] if g.geom_type == "Polygon" else (list(g.geoms) if hasattr(g, "geoms") else [])
        for q in geoms:
            if q.geom_type == "Polygon" and not q.is_empty:
                draw.polygon(toimg(PP(list(q.exterior.coords))), fill=fill)
    mk = Image.new("L", (W, H), 0); d = ImageDraw.Draw(mk)
    fill_g(d, land)
    landm = np.asarray(mk, np.float32) / 255.0
    sea_m = 1 - landm
    dist = distance_transform_edt(sea_m > 0.5)
    t = np.clip(dist / 380.0, 0, 1)[..., None]
    shallow = np.array([118, 182, 196], np.float32)
    deep = np.array([34, 92, 128], np.float32)
    seacol = shallow * (1 - t) + deep * t
    seacol += (n * 50)[..., None] * np.array([0.5, 0.8, 1.0])
    # мокрая скала у уреза, без широкой пляжной пены
    wet = np.exp(-dist / 3.2)[..., None] * 0.55
    seacol = seacol * (1 - wet) + np.array([86, 92, 88]) * wet
    # суша — скальный массив (не луг). Трава только далеко на плато.
    dist_l = distance_transform_edt(landm > 0.5)  # px от воды, на суше
    rock = np.array([142, 128, 108], np.float32) + (n * 48 + n2 * 14)[..., None] * np.array([1.0, 0.95, 0.85])
    # мелкие трещины
    cracks = (n2 > 0.55).astype(np.float32)[..., None] * 0.12
    rock = rock * (1 - cracks)
    # обрыв — темнее
    mk = Image.new("L", (W, H), 0); d = ImageDraw.Draw(mk)
    fill_g(d, cliff_face)
    cm = gaussian_filter(np.asarray(mk, np.float32) / 255.0, 1.6)[..., None]
    cliffc = np.array([108, 96, 82], np.float32) + (n * 28)[..., None] * np.array([1.0, 0.95, 0.85])
    rock = rock * (1 - cm * 0.92) + cliffc * (cm * 0.92)
    # полки — стёртая светлая скала (не песчаный двор)
    mk = Image.new("L", (W, H), 0); d = ImageDraw.Draw(mk)
    fill_g(d, ledge_u)
    lm_ = gaussian_filter(np.asarray(mk, np.float32) / 255.0, 1.4)[..., None]
    ledc = np.array([168, 154, 128], np.float32) + (n2 * 10)[..., None] * np.array([1.0, 0.95, 0.8])
    rock = rock * (1 - lm_ * 0.85) + ledc * (lm_ * 0.85)
    # редкая приглушённая трава только далеко от воды
    grass_m = (np.clip((dist_l - 130.0 * S) / (40.0 * S), 0, 1) * landm)[..., None]
    grass = np.array([166, 162, 124], np.float32)
    landcol = rock * (1 - grass_m * 0.55) + grass * (grass_m * 0.55)
    # пляж — песок/галька между скалой и морем
    mk = Image.new("L", (W, H), 0); d = ImageDraw.Draw(mk)
    fill_g(d, beach)
    bm = gaussian_filter(np.asarray(mk, np.float32) / 255.0, 1.2)[..., None]
    sand = np.array([226, 206, 150], np.float32) + (n * 22 + n2 * 10)[..., None] * np.array([1.0, 0.92, 0.7])
    # мокрая кромка у уреза
    wetm = (np.exp(-dist_l / (4.5 * S)) * (bm[:, :, 0] > 0.2))[..., None]
    sand = sand * (1 - wetm * 0.45) + np.array([168, 150, 118], np.float32) * (wetm * 0.45)
    landcol = landcol * (1 - bm * 0.95) + sand * (bm * 0.95)
    lm3 = gaussian_filter(landm, 1.0)[..., None]
    mapcol = landcol * lm3 + seacol * (1 - lm3)
    x0, y0, x1, y1 = MAP_RECT
    win = np.zeros((H, W, 1), np.float32); win[H - y1:H - y0, x0:x1] = 1
    img = img * (1 - win) + mapcol * win
    return np.clip(img, 0, 255).astype(np.uint8)

def num_positions(reserved_geoms):
    items = []
    home = {
        1: yards.get("cove"), 2: yards.get("dozor"), 3: yards.get("market"),
        4: yards.get("changer"), 5: yards.get("inn"), 6: yards.get("niche"),
        7: yards.get("hire"),
    }
    for i, rec in enumerate(D["places"]):
        n, name, x, y = rec
        items.append(dict(n=n, name=name, tx=x, ty=y, x=x, y=y, k=i, home=home.get(n)))
    reserved_geoms = list(reserved_geoms) + [g.buffer(2) for _, g in lms]
    reserved_geoms += [s.buffer(1) for s in stalls]
    reserved_geoms += [pier_u.buffer(2), reef_u.buffer(1)]
    reserved_geoms.append(sea)  # центр номера не в воде; кружок может касаться уреза
    if fair_ln is not None:
        reserved_geoms.append(fair_ln.buffer(3))
    if not niche_g.is_empty:
        reserved_geoms.append(niche_g.buffer(1))
    ok_map = land.buffer(-R_NUM / S - 3)
    def _in(poly, p):
        return (poly is not None) and (not poly.is_empty) and poly.contains(p)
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
            cg = Point(a["x"], a["y"]).buffer(R_NUM / S + 2)
            for g in reserved_geoms:
                if g is None or g.is_empty:
                    continue
                if cg.intersects(g):
                    try:
                        nb = nearest_points(g, Point(a["x"], a["y"]))[0]
                    except Exception:
                        nb = g.centroid
                    vx, vy = a["x"] - nb.x, a["y"] - nb.y; vd = math.hypot(vx, vy) or 1
                    if g.contains(Point(a["x"], a["y"])):
                        vx, vy = -vx, -vy
                    fx += vx / vd * 6; fy += vy / vd * 6
            ok = a["home"]
            if ok is not None and not ok.is_empty:
                pad = ok.buffer(-2)
                use = pad if not pad.is_empty else ok
                if not use.contains(Point(a["x"], a["y"])):
                    nb = nearest_points(use, Point(a["x"], a["y"]))[0]
                    fx += (nb.x - a["x"]) + 1; fy += (nb.y - a["y"])
            elif not _in(ok_map, Point(a["x"], a["y"])):
                nb = nearest_points(ok_map if not ok_map.is_empty else land, Point(a["x"], a["y"]))[0]
                fx += (nb.x - a["x"]) + 2; fy += (nb.y - a["y"])
            fx += (a["tx"] - a["x"]) * 0.12; fy += (a["ty"] - a["y"]) * 0.12
            if abs(fx) + abs(fy) > 0.3:
                a["x"] += max(-8, min(8, fx)); a["y"] += max(-8, min(8, fy)); moved = True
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
    ax.plot([x - dx * L * 0.72, x - dx * L * tail], [y - dy * L * 0.72, y - dy * L * tail],
            color=col, lw=3, zorder=39, ls=(0, (6, 4)))

def draw_ze(ax, x, y, px, color="#2a1608", z=33):
    """Кириллическая З тем же шрифтом, весом и размером, что С/В/Ю — без декоративных штрихов."""
    ax.text(x, y, "З", fontproperties=FP(F_B, px), color=color,
            ha="center", va="center", zorder=z, path_effects=halo("#f6ecd0", 7))

def iter_lines(g):
    if g is None or g.is_empty:
        return
    if g.geom_type == "LineString":
        yield g
    elif g.geom_type == "MultiLineString":
        yield from g.geoms
    elif g.geom_type == "Polygon":
        yield LineString(g.exterior.coords)
        for r in g.interiors:
            yield LineString(r.coords)
    elif hasattr(g, "geoms"):
        for q in g.geoms:
            yield from iter_lines(q)


def hachure_segs(edge, downhill, spacing=3.2, length=11.0, clip_to=None):
    """Отрезки штриховки от бровки вниз (к downhill)."""
    out = []
    if edge is None or edge.is_empty or downhill is None or downhill.is_empty:
        return out
    for seg in iter_lines(edge):
        if seg.geom_type != "LineString" or seg.length < 2:
            continue
        n = max(2, int(seg.length / spacing))
        for i in range(n + 1):
            t = i / n
            p = seg.interpolate(t, normalized=True)
            p0 = seg.interpolate(max(0.0, t * seg.length - 1.4))
            p1 = seg.interpolate(min(seg.length, t * seg.length + 1.4))
            tx, ty = p1.x - p0.x, p1.y - p0.y
            tl = math.hypot(tx, ty) or 1
            n1, n2 = (ty / tl, -tx / tl), (-ty / tl, tx / tl)
            t1 = Point(p.x + n1[0] * 4, p.y + n1[1] * 4)
            t2 = Point(p.x + n2[0] * 4, p.y + n2[1] * 4)
            nx, ny = n1 if t1.distance(downhill) < t2.distance(downhill) else n2
            L = length * rnd.uniform(0.72, 1.22)
            a = (p.x + nx * 0.25, p.y + ny * 0.25)
            b = (p.x + nx * L, p.y + ny * L)
            ln = LineString([a, b])
            if clip_to is not None and not clip_to.is_empty:
                ln = ln.intersection(clip_to.buffer(0.8))
            ln = ln.difference(sea.buffer(0.3))
            if ln.is_empty:
                continue
            parts = [ln] if ln.geom_type == "LineString" else (list(ln.geoms) if hasattr(ln, "geoms") else [])
            for q in parts:
                if q.geom_type == "LineString" and q.length > 1.2:
                    out.append([P(*q.coords[0]), P(*q.coords[-1])])
    return out


def ridge_of(g):
    rr = g.minimum_rotated_rectangle
    if rr.geom_type != "Polygon":
        return None
    c = list(rr.exterior.coords)
    e1 = math.dist(c[0], c[1]); e2 = math.dist(c[1], c[2])
    if e1 >= e2:
        return ((c[1][0] + c[2][0]) / 2, (c[1][1] + c[2][1]) / 2), ((c[3][0] + c[0][0]) / 2, (c[3][1] + c[0][1]) / 2)
    return ((c[0][0] + c[1][0]) / 2, (c[0][1] + c[1][1]) / 2), ((c[2][0] + c[3][0]) / 2, (c[2][1] + c[3][1]) / 2)


def draw_roof(ax, g, dark="#5c4e44", light="#7a6a5c", ridge="#2a1e14", edge="#2a1e14", z=5.45, shadow=True):
    """Двускатная крыша: два склона разного тона и конёк (вид сверху)."""
    if g is None or g.is_empty or g.geom_type != "Polygon":
        return
    if shadow:
        draw_poly(ax, PP(affinity.translate(g, 2.2, -2.0).exterior.coords), fc="#2b1a0c", ec="none", alpha=.25, zorder=z-0.03)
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
        ax.plot(*zip(P(*rb[0]), P(*rb[1])), color=ridge, lw=1.4, zorder=z + 0.06)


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
        geoms = [g] if g.geom_type == "Polygon" else (list(g.geoms) if hasattr(g, "geoms") else [])
        for q in geoms:
            if q.geom_type != "Polygon" or q.area < 0.4:
                continue
            patch = MPoly(PP(list(q.exterior.coords)), closed=True, fc=fc, ec=ec, lw=lw,
                          alpha=alpha, zorder=z)
            clipit(ax.add_patch(patch))
    def clip_line(line):
        line.set_clip_path(clip); line.set_clip_on(True)

    # редкий кустарник только далеко на плато (не у щели, не на обрыве)
    occ = unary_union([
        unary_union(list(yards.values())).buffer(4) if yards else Polygon(),
        path_u.buffer(3) if not path_u.is_empty else Polygon(),
        lm_u, sea.buffer(70), cliff_face.buffer(8), ledge_u.buffer(6),
        beach.buffer(4) if not beach.is_empty else Polygon(),
        terrace_u.buffer(2) if not terrace_u.is_empty else Polygon(),
        house_u.buffer(8) if not house_u.is_empty else Polygon(),
    ] + [Point(*a["at"]).buffer(36) for a in D["arrows"]])
    if D.get("entry_note"):
        occ = unary_union([occ, Point(*D["entry_note"]["at"]).buffer(28)])
    trees = []
    rs = random.Random(17)
    for _ in range(800):
        x = rs.uniform(XM0 + 8, XM1 - 8)
        y = rs.uniform(YM0 + 8, YM1 - 8)
        pt = Point(x, y)
        if (not plateau.contains(pt)) or occ.contains(pt):
            continue
        if pt.distance(sea) < 90:
            continue
        trees.append((x, y, rs.uniform(2.6, 5.0)))
        if len(trees) >= 14:
            break
    for x, y, r in trees:
        clipit(ax.add_patch(Circle(P(x + 4, y - 5), r * 0.9 * S / 3.2, fc="#203214", ec="none", alpha=.28, zorder=1.4)))
    if trees:
        clipit(ax.add_collection(PatchCollection(
            [Circle(P(x, y), r * S * 0.85) for x, y, r in trees],
            facecolors=["#4a6a38"] * len(trees), edgecolors="#2a3a18", linewidths=0.6, zorder=1.5)))

    # валуны на массиве и у уреза (скалистый берег, не пляж)
    rs2 = random.Random(19)
    boulder_zone = (land.difference(ledge_u).difference(lm_u.buffer(4) if not lm_u.is_empty else Polygon())
                    .difference(beach.buffer(2) if not beach.is_empty else Polygon())
                    .difference(house_u.buffer(10) if not house_u.is_empty else Polygon())
                    .difference(terrace_u.buffer(8) if not terrace_u.is_empty else Polygon()))
    n_b = 0
    boulder_cols = ["#6e6e68", "#7a7a74", "#5c5c58", "#686860"]
    for _ in range(500):
        x = rs2.uniform(XM0 + 6, XM1 - 6); y = rs2.uniform(YM0 + 4, YM1 - 6)
        if boulder_zone.is_empty or not boulder_zone.contains(Point(x, y)):
            continue
        dsea = Point(x, y).distance(sea)
        if dsea > 140 and rs2.random() > 0.45:
            continue
        g = _rotbox(x, y,
                    rs2.uniform(1.6, 3.2),
                    rs2.uniform(1.1, 2.2),
                    rs2.uniform(0, 180))
        fc = boulder_cols[rs2.randrange(len(boulder_cols))]
        clipit(ax.add_patch(MPoly(PP(list(g.exterior.coords)), closed=True,
                                  fc=fc, ec="#3a3a38", lw=0.45, zorder=1.7, alpha=.9)))
        n_b += 1
        if n_b >= 90:
            break
    # камни в воде вдоль внешнего берега (не на фарватере)
    n_s = 0
    fair_buf = fair_ln.buffer(8) if fair_ln is not None else Polygon()
    for _ in range(300):
        x = rs2.uniform(XM0 + 4, XM1 - 4); y = rs2.uniform(YM0 + 2, 40)
        pt = Point(x, y)
        if (not sea_open.contains(pt)) or pt.distance(land) > 6 or pt.distance(land) < 1.2:
            continue
        if (not fair_buf.is_empty) and fair_buf.contains(pt):
            continue
        if (not beach.is_empty) and pt.distance(beach) < 8:
            continue
        g = _rotbox(x, y, rs2.uniform(2.0, 4.8), rs2.uniform(1.3, 2.6), rs2.uniform(0, 180))
        clipit(ax.add_patch(MPoly(PP(list(g.exterior.coords)), closed=True,
                                  fc="#5a5854", ec="#323230", lw=0.5, zorder=1.75, alpha=.9)))
        n_s += 1
        if n_s >= 36:
            break

    # полки у воды — без прямоугольных дворов в поле
    if not ledge_u.is_empty:
        add_g(ledge_u, "#c4b496", "none", 0, 2.0, alpha=.55)
    # узкие террасы второго яруса — лёгкая заливка и подпорные стенки, не «районные» прямоугольники
    if not terrace_u.is_empty:
        add_g(terrace_u, "#6a6258", "none", 0, 2.05, alpha=.28)
    # кромка пляжа (песок уже в растре)
    if not beach.is_empty:
        for seg in iter_lines(beach.boundary.intersection(map_box.buffer(-0.2))):
            if seg.geom_type != "LineString" or seg.length < 3:
                continue
            # линия прибоя — только у воды
            wet = seg.intersection(sea.buffer(3))
            parts = [wet] if wet.geom_type == "LineString" else (list(wet.geoms) if hasattr(wet, "geoms") else [])
            for q in parts:
                if q.geom_type != "LineString" or q.length < 2:
                    continue
                ln, = ax.plot(*zip(*PP(list(q.coords))), color="#c8b48a", lw=3.2, zorder=2.12, alpha=.7,
                               solid_capstyle="butt")
                clip_line(ln)
                ln2, = ax.plot(*zip(*PP(list(q.coords))), color="#f4ead0", lw=1.3, zorder=2.13, alpha=.8,
                                solid_capstyle="butt")
                clip_line(ln2)

    # тропы по полке и на плато (не дорога); лестница — со ступеньками
    if not path_u.is_empty:
        add_g(path_u.intersection(land).buffer(0), "#5a4220", "none", 0, 2.35)
        add_g(path_u.buffer(-0.7).intersection(land).buffer(0), "#c4ae80", "none", 0, 2.36)
    for pspec, ln in paths:
        if pspec.get("kind") != "stair" or ln.length < 4:
            continue
        w = float(pspec.get("w") or 2.0)
        for tt in np.arange(0.6, ln.length - 0.4, 1.9):
            p0 = ln.interpolate(max(0.0, tt - 0.5))
            p1 = ln.interpolate(min(ln.length, tt + 0.5))
            tx, ty = p1.x - p0.x, p1.y - p0.y
            tl = math.hypot(tx, ty) or 1
            nx, ny = -ty / tl, tx / tl
            p = ln.interpolate(tt)
            half = max(0.35, w / 2 - 0.15)
            sl, = ax.plot(*zip(P(p.x + nx * half, p.y + ny * half),
                               P(p.x - nx * half, p.y - ny * half)),
                          color="#3a2a18", lw=1.15, zorder=2.42)
            clip_line(sl)

    # рифы / отмели
    for g in reefs:
        add_g(g.intersection(sea).buffer(0), "#8a7a60", "#4a3e30", 0.7, 2.15, alpha=.9)
        c = g.centroid
        for k in range(3):
            ox, oy = rnd.uniform(-4, 4), rnd.uniform(-2.5, 2.5)
            clipit(ax.add_patch(Circle(P(c.x + ox, c.y + oy), rnd.uniform(1.4, 2.6) * S * 0.35,
                                       fc="#6a5a44", ec="#3a3024", lw=0.4, zorder=2.16, alpha=.9)))

    # фарватер — пунктир по оси входа
    if fair_ln is not None:
        vis = fair_ln.intersection(map_box)
        segs = [vis] if vis.geom_type == "LineString" else (list(vis.geoms) if hasattr(vis, "geoms") else [])
        for q in segs:
            if q.geom_type != "LineString" or q.length < 4:
                continue
            pts = PP(list(q.coords))
            ln, = ax.plot(*zip(*pts), color="#f4f0d8", lw=3.4, zorder=2.25, ls=(0, (7, 5)),
                           solid_capstyle="butt", alpha=.9)
            clip_line(ln)
            ln2, = ax.plot(*zip(*pts), color="#3a4a50", lw=1.3, zorder=2.26, ls=(0, (7, 5)),
                            solid_capstyle="butt", alpha=.75)
            clip_line(ln2)

    # обрыв: заливка грани, бровка и штриховка вниз к воде
    if not cliff_face.is_empty:
        add_g(cliff_face, "#6a5c4a", "none", 0, 2.04, alpha=0.42)
    # урез — тёмная скальная кромка (не пляж)
    for seg in iter_lines(sea.boundary.intersection(map_box.buffer(-0.4))):
        if seg.geom_type != "LineString" or seg.length < 3:
            continue
        ln, = ax.plot(*zip(*PP(list(seg.coords))), color="#2a2218", lw=2.2, zorder=2.30, alpha=.9)
        clip_line(ln)
    rim = Polygon()
    if not plateau.is_empty and not cliff_face.is_empty:
        rim = plateau.boundary.intersection(cliff_face.buffer(3.0))
    for seg in iter_lines(rim):
        if seg.geom_type != "LineString" or seg.length < 3:
            continue
        ln, = ax.plot(*zip(*PP(list(seg.coords))), color="#2a2218", lw=2.0, zorder=2.33, alpha=.92)
        clip_line(ln)
    # штрихи от бровки вниз по грани; не пересекают крыши
    hatch_clip = cliff_face.difference(lm_u.buffer(0.6) if not lm_u.is_empty else Polygon()).difference(house_u.buffer(0.8) if not house_u.is_empty else Polygon())
    h1 = hachure_segs(rim, sea, spacing=3.0, length=12.0, clip_to=hatch_clip)
    h2 = hachure_segs(rim, sea, spacing=4.6, length=7.0, clip_to=hatch_clip)
    if h1:
        clipit(ax.add_collection(LineCollection(h1, colors="#2e261c", linewidths=0.85, alpha=.78, zorder=2.34)))
    if h2:
        clipit(ax.add_collection(LineCollection(h2, colors="#3a3228", linewidths=0.55, alpha=.55, zorder=2.335)))


    # подпорные стенки террас (кромка вниз к щели)
    for wall in walls:
        pts = wall.get("pts") or []
        if len(pts) < 2:
            continue
        wln = LineString(pts)
        if wln.length < 2:
            continue
        ww = float(wall.get("w") or 1.3)
        add_g(wln.buffer(ww / 2, cap_style=2, join_style=2), "#4a4844", "#2a2a28", 0.9, 5.28)
        ln, = ax.plot(*zip(*PP(list(wln.coords))), color="#7a7670", lw=1.5, zorder=5.29,
                       solid_capstyle="butt", alpha=.9)
        clip_line(ln)

    # причалы — чёткие деревянные мостки: контур, настил, сваи, навес у скалы
    def draw_pier(pspec, g):
        a, b, w = pspec["a"], pspec["b"], pspec["w"]
        L_ = math.hypot(b[0] - a[0], b[1] - a[1]) or 1
        dx, dy = (b[0] - a[0]) / L_, (b[1] - a[1]) / L_
        px, py = -dy, dx  # нормаль
        side = pspec.get("side") or "west"
        # вода с той стороны, где центр в море
        mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        n1 = (mid[0] + px * 2, mid[1] + py * 2)
        n2 = (mid[0] - px * 2, mid[1] - py * 2)
        water_sign = 1 if sea.contains(Point(*n1)) or (not land.contains(Point(*n1))) else -1
        # сваи — с водной стороны, чуть в воде, до настила
        for t in np.arange(2.0, L_ - 1.0, 3.6):
            cx = a[0] + dx * t + px * water_sign * (w / 2 + 0.4)
            cy = a[1] + dy * t + py * water_sign * (w / 2 + 0.4)
            pile = _rotbox(cx, cy, 0.85, 1.9, math.degrees(math.atan2(dy, dx)))
            add_g(pile, "#3a2414", "#1e1208", 0.7, 4.72)
        add_g(g, "#b0854c", "#2a170a", 2.0, 4.82)
        # продольные брусья
        for s in (-0.32, 0.0, 0.32):
            p1 = (a[0] + px * s * w, a[1] + py * s * w)
            p2 = (b[0] + px * s * w, b[1] + py * s * w)
            ln, = ax.plot(*zip(P(*p1), P(*p2)), color="#6a4224", lw=1.05, zorder=4.86, solid_capstyle="butt")
            clip_line(ln)
        # доски настила
        for tt in np.arange(1.2, L_ - 0.6, 1.55):
            p1 = (a[0] + dx * tt, a[1] + dy * tt)
            ln, = ax.plot(*zip(P(p1[0] - px * w / 2 * 0.92, p1[1] - py * w / 2 * 0.92),
                               P(p1[0] + px * w / 2 * 0.92, p1[1] + py * w / 2 * 0.92)),
                          color="#5a3418", lw=1.15, zorder=4.87)
            clip_line(ln)
        # навес вдоль берегового борта (под скалой), не на конце мостков
        if pspec.get("awning"):
            bs = -water_sign  # к берегу
            t0, t1 = 3.0, L_ - 3.0
            aw = Polygon([
                (a[0] + dx * t0 + px * bs * (w / 2 - 0.2), a[1] + dy * t0 + py * bs * (w / 2 - 0.2)),
                (a[0] + dx * t0 + px * bs * (w / 2 + 2.4), a[1] + dy * t0 + py * bs * (w / 2 + 2.4)),
                (a[0] + dx * t1 + px * bs * (w / 2 + 2.4), a[1] + dy * t1 + py * bs * (w / 2 + 2.4)),
                (a[0] + dx * t1 + px * bs * (w / 2 - 0.2), a[1] + dy * t1 + py * bs * (w / 2 - 0.2)),
            ])
            add_g(aw, "#6a4a2c", "#2a170a", 1.15, 4.92, alpha=0.80)
            for tt in (t0 + 2.0, (t0 + t1) / 2, t1 - 2.0):
                q = (a[0] + dx * tt + px * bs * (w / 2 + 0.8), a[1] + dy * tt + py * bs * (w / 2 + 0.8))
                clipit(ax.add_patch(Circle(P(*q), 1.05, fc="#3a2414", ec="#1e1208", lw=0.5, zorder=4.93)))

    for pspec, g in zip(D.get("piers") or [], piers):
        draw_pier(pspec, g)

    # лодки вдоль причалов, без кильватера
    def _xf(g, x, y, ang):
        return affinity.translate(affinity.rotate(g, ang, origin=(0, 0)), x, y)
    def boat(x, y, ang, L=13):
        hull = Polygon([(-L/2, -L*0.18), (-L*0.35, -L*0.20), (L*0.28, -L*0.16), (L/2, 0),
                        (L*0.28, L*0.16), (-L*0.35, L*0.20), (-L/2, L*0.18)])
        sh = _xf(affinity.translate(hull, 2.2, -1.8), x, y, ang)
        draw_poly(ax, PP(list(sh.exterior.coords)), fc="#1a0e08", ec="none", alpha=.28, zorder=4.94)
        h = _xf(hull, x, y, ang)
        draw_poly(ax, PP(list(h.exterior.coords)), fc="#6a4324", ec="#1a0e08", lw=2.0, zorder=5)
        deck = _xf(Polygon([(-L*0.38, -L*0.11), (L*0.22, -L*0.10), (L*0.36, 0),
                            (L*0.22, L*0.10), (-L*0.38, L*0.11)]), x, y, ang)
        draw_poly(ax, PP(list(deck.exterior.coords)), fc="#8a5e38", ec="#2a170a", lw=0.6, zorder=5.04)
        for t in (-0.16, 0.10):
            a_, b_ = _xf(Point((t*L, -L*0.09)), x, y, ang), _xf(Point((t*L, L*0.09)), x, y, ang)
            ax.plot(*zip(P(*a_.coords[0]), P(*b_.coords[0])), color="#3a2410", lw=0.9, zorder=5.06)
    for bt in D.get("boats") or []:
        boat(bt["c"][0], bt["c"][1], bt["ang"], bt.get("L", 13))

    # здания, вжатые в скалу
    kind_col = {
        "inn": "#8a5a38", "tavern": "#8a4830", "market": "#7a6a50",
        "changer": "#8a7a48", "dozor": "#6a4a30", "hire": "#8a7a48",
    }
    for l, g in lms:
        k = l["kind"]
        draw_poly(ax, PP(affinity.translate(g, 4, -4).exterior.coords), fc="#2b1a0c", ec="none", alpha=.30, zorder=5.75)
        draw_poly(ax, PP(list(g.exterior.coords)), fc=kind_col.get(k, "#8a6a48"), ec=INK, lw=1.8, zorder=5.8)
        rb = ridge_of(g)
        if rb:
            ax.plot(*zip(P(*rb[0]), P(*rb[1])), color="#e0c090", lw=1.4, zorder=5.85)
        if k == "dozor":
            # смотровой шест (не знамя Хребта)
            c = g.centroid
            ax.plot(*zip(P(c.x, c.y), P(c.x + 1.2, c.y + 7)), color="#2a170a", lw=2.0, zorder=5.9)
            ax.add_patch(Circle(P(c.x + 1.2, c.y + 7), 2.2, fc="#c9a24e", ec="#2a170a", lw=0.7, zorder=5.91))

    stall_cols = ["#b9553a", "#d1a043", "#7a8a5a", "#c9c0a8"]
    for i, st in enumerate(stalls):
        draw_poly(ax, PP(list(st.exterior.coords)), fc=stall_cols[i % len(stall_cols)], ec="#3a2410", lw=0.8, zorder=5.7)

    # жильё на уступах и террасах — угловатые дома с двускатной серо-коричневой крышей
    for g in houses:
        draw_roof(ax, g, dark="#5c4e44", light="#7a6a5c", ridge="#2a1e14", z=5.45)
    for g in sheds:
        draw_roof(ax, g, dark="#4a4038", light="#6a5e54", ridge="#1e1610", z=5.46, shadow=False)
    # сушилки сетей у воды — короткая прямоугольная рама, не веер
    for g in dryers:
        if g.is_empty or g.geom_type != "Polygon":
            continue
        draw_poly(ax, PP(list(g.exterior.coords)), fc="#cbb896", ec="#3a2a16", lw=1.15, zorder=5.47)
        rr_ = g.minimum_rotated_rectangle
        if rr_.geom_type != "Polygon":
            continue
        c = list(rr_.exterior.coords)
        e1 = math.dist(c[0], c[1]); e2 = math.dist(c[1], c[2])
        if e1 >= e2:
            a1, a2, b1, b2 = c[0], c[1], c[3], c[2]
            short = e2
        else:
            a1, a2, b1, b2 = c[1], c[2], c[0], c[3]
            short = e1
        # три нити вдоль длинной стороны, строго внутри рамы
        inset = max(0.15, short * 0.18)
        for t in (inset, short / 2, short - inset):
            k = t / short
            p1 = (a1[0] + (b1[0] - a1[0]) * k, a1[1] + (b1[1] - a1[1]) * k)
            p2 = (a2[0] + (b2[0] - a2[0]) * k, a2[1] + (b2[1] - a2[1]) * k)
            ln, = ax.plot(*zip(P(*p1), P(*p2)), color="#5a4a38", lw=0.85, zorder=5.48)
            clip_line(ln)
        # короткие стойки по углам
        for px_, py_ in (a1, a2, b1, b2):
            clipit(ax.add_patch(Circle(P(px_, py_), 0.7, fc="#5a4030", ec="#2a1c10", lw=0.45, zorder=5.49)))
    if cistern.get("c"):
        cx, cy = cistern["c"]
        r = float(cistern.get("r") or 3.4)
        clipit(ax.add_patch(Circle(P(cx, cy), r * S * 0.95, fc="#9a9488", ec="#3a3228", lw=1.4, zorder=5.5)))
        clipit(ax.add_patch(Circle(P(cx, cy), r * S * 0.62, fc="#7a746c", ec="none", zorder=5.51)))

    # ниша у причалов — углубление в скале и лампа (не отдельное здание)
    if not niche_g.is_empty:
        draw_poly(ax, PP(list(niche_g.exterior.coords)), fc="#3a3228", ec="#1e160e", lw=1.2, zorder=5.6)
        inner = niche_g.buffer(-1.4)
        if not inner.is_empty and inner.geom_type == "Polygon":
            draw_poly(ax, PP(list(inner.exterior.coords)), fc="#5a4a38", ec="none", lw=0, zorder=5.61)
        c = niche_g.centroid
        ax.add_patch(Circle(P(c.x, c.y + 0.6), 2.6, fc="#f0d48a", ec="#8a5a20", lw=0.7, zorder=5.62))
        ax.add_patch(Circle(P(c.x, c.y + 0.6), 1.1, fc="#fff6d0", ec="none", zorder=5.63))

    # лампа на восточном мысе и короткая визирная линия на ESE (намёк «по огню маяка»)
    lamp = D.get("lamp") or {}
    if lamp.get("c"):
        lx, ly = lamp["c"]
        ax.add_patch(Circle(P(lx, ly), 3.4 * S * 0.35, fc="#f0d48a", ec="#8a5a20", lw=0.8, zorder=5.7))
        ax.add_patch(Circle(P(lx, ly), 1.4 * S * 0.35, fc="#fff6d0", ec="none", zorder=5.71))
    if lamp.get("sight"):
        sg = LineString(lamp["sight"]).intersection(map_box)
        parts = [sg] if sg.geom_type == "LineString" else (list(sg.geoms) if hasattr(sg, "geoms") else [])
        for q in parts:
            if q.geom_type != "LineString" or q.length < 6:
                continue
            pts = PP(list(q.coords))
            ln, = ax.plot(*zip(*pts), color="#f4e8c0", lw=2.2, zorder=2.22, ls=(0, (5, 7)),
                           solid_capstyle="butt", alpha=.55)
            clip_line(ln)
            ln2, = ax.plot(*zip(*pts), color="#6a4a20", lw=0.9, zorder=2.23, ls=(0, (5, 7)),
                            solid_capstyle="butt", alpha=.55)
            clip_line(ln2)

    # подпись входа
    names = []
    reserved_map = []
    note = D.get("entry_note") or {}
    if note.get("text"):
        nx, ny = note["at"]
        nlab = note["text"]
        fpx = 22
        w_, h_ = measure(nlab, F_I, fpx)
        cx, cy = P(nx, ny)
        ax.text(cx, cy, nlab, fontproperties=FP(F_I, fpx), color="#2a170a",
                ha="center", va="center", zorder=41, linespacing=1.08, path_effects=halo("#f6ecd0", 7))
        r = text_box(cx, cy, nlab, F_I, fpx, 4)
        names.append(dict(text=nlab.replace("\n", " "), rect=r, leader=None, pad=(0, 0)))
        reserved_map.append(box(*r))

    # указатели
    ANG = {"N": 90, "S": -90, "E": 0, "NE": 45, "SE": -45, "NW": 135, "W": 180,
           "ESE": -22, "SW": -135, "NNW": 158, "WSW": -158}
    for a in D["arrows"]:
        x, y = a["at"]; cx, cy = P(x, y)
        side = a["side"]
        ang = ANG[side]
        tip = (min(max(cx, MAP_RECT[0] + 36), MAP_RECT[2] - 36),
               min(max(cy, MAP_RECT[1] + 36), MAP_RECT[3] - 36))
        arrow_glyph(ax, tip[0], tip[1], ang, tail=1.15)
        if side == "NW":
            label = "к Солёному Ряду\n~24 км\n(берегом/водой)"
            fpx = 26
            w_, h_ = measure(label, F_BI, fpx)
            tx = tip[0] + 28 + w_ / 2
            ty = tip[1] - 10
            pad = 14
            tx = min(max(tx, MAP_RECT[0] + w_ / 2 + pad), MAP_RECT[2] - w_ / 2 - pad)
            ty = min(max(ty, MAP_RECT[1] + h_ / 2 + pad), MAP_RECT[3] - h_ / 2 - pad)
        elif side == "ESE":
            label = "к Слепому маяку\n~36 км"
            fpx = 26
            w_, h_ = measure(label, F_BI, fpx)
            tx = tip[0] - 36 - w_ / 2
            ty = tip[1] + 8
            pad = 14
            tx = min(max(tx, MAP_RECT[0] + w_ / 2 + pad), tip[0] - 30 - w_ / 2)
            ty = min(max(ty, MAP_RECT[1] + h_ / 2 + pad), MAP_RECT[3] - h_ / 2 - pad)
        else:
            label = a["text"]; fpx = 26
            w_, h_ = measure(label, F_BI, fpx)
            tx, ty = tip[0] - 40, tip[1] + 20
        ax.text(tx, ty, label, fontproperties=FP(F_BI, fpx), color="#2a170a",
                ha="center", va="center", zorder=41, linespacing=1.08, path_effects=halo("#f6ecd0", 8))
        r = text_box(tx, ty, label, F_BI, fpx, 4)
        names.append(dict(text=a["text"], rect=r, leader=None, pad=(0, 0)))
        reserved_map.append(box(*r))
        reserved_map.append(Point(tip).buffer(90))

    title = D["meta"]["title"]
    sub = D["meta"]["subtitle"].replace(" · ", "\n")

    # номера
    def px2m(g):
        return affinity.translate(affinity.scale(g, 1 / S, 1 / S, origin=(0, 0)), XM0 - M / S, YM0 - M / S)
    reserved_m = [px2m(g) for g in reserved_map]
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

    # ---------------- легенда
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
        ("sea", "Море / вода щели"),
        ("reef", "Риф / отмель"),
        ("fairway", "Фарватер входа"),
        ("pier", "Скрытый причал"),
        ("building", "Здание на полке"),
        ("house", "Жилые дома"),
        ("beach", "Пляж"),
        ("trail", "Тропа"),
        ("cliff", "Скала / обрыв"),
        ("arrow", "Указатель к месту за листом"),
    ]
    KEY_ROW = 36
    name_fpx = 36
    maxw = LEG_W - 160
    rr = 92
    nkey_rows = (len(keys) + 1) // 2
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

    _, sub_h = measure(sub, F_I, 26)
    ax.text((lx0 + lx1) / 2, ly1 - 46, title, fontproperties=FP(F_TITLE, 68),
            color="#2a1608", ha="center", va="center", zorder=23)
    ax.text((lx0 + lx1) / 2, ly1 - 46 - 38 - sub_h / 2, sub, fontproperties=FP(F_I, 24),
            color="#4a2c14", ha="center", va="center", zorder=23, linespacing=1.15)
    head_end = ly1 - 46 - 38 - sub_h - 12
    ax.plot([lx0 + 50, lx1 - 50], [head_end, head_end], color="#8a5a2a", lw=1.6, zorder=23)
    ax.text((lx0 + lx1) / 2, head_end - 28, "Места гавани", fontproperties=FP(F_TITLE, 42),
            color="#2a1608", ha="center", va="center", zorder=23)
    list_top = head_end - 72

    rx = lx0 + 236
    ry = ly0 + 44 + rr * 1.35
    compass_top = ry + rr * 1.50 + 16
    key_h = 14 + nkey_rows * KEY_ROW + 8
    key_top = compass_top + key_h

    extras = 0
    for rec in D["places"]:
        lab = wrap_lab(rec[1], F_R, name_fpx, maxw)
        extras += lab.count("\n") * (name_fpx * 0.9)
    npl = len(D["places"])
    rowh = (list_top - key_top - 10 - extras) / max(1, npl)
    rowh = max(46, min(72, rowh))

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

    y = key_top
    ax.plot([lx0 + 50, lx1 - 50], [y + 22, y + 22], color="#8a5a2a", lw=1.2, zorder=23)
    y -= 28
    ycol = y
    for ki, (kind, lab) in enumerate(keys):
        kx = lx0 + 46 + (ki % 2) * ((lx1 - lx0) / 2 - 10)
        ky = ycol - (ki // 2) * KEY_ROW
        if kind == "sea":
            ax.add_patch(Rectangle((kx, ky - 8), 58, 16, fc="#3a7a96", ec="#1e3a48", lw=0.8, zorder=23))
        elif kind == "reef":
            ax.add_patch(Ellipse((kx + 28, ky), 36, 16, fc="#8a7a60", ec="#4a3e30", lw=0.8, zorder=23))
        elif kind == "fairway":
            ax.plot([kx, kx + 58], [ky, ky], color="#3a4a50", lw=2.0, zorder=23, ls=(0, (6, 4)))
            ax.plot([kx, kx + 58], [ky, ky], color="#f4f0d8", lw=1.2, zorder=23.2, ls=(0, (6, 4)))
        elif kind == "pier":
            ax.add_patch(Rectangle((kx + 6, ky - 6), 46, 12, fc="#9b7448", ec="#3b2414", lw=1.0, zorder=23))
        elif kind == "building":
            ax.add_patch(Rectangle((kx + 8, ky - 10), 40, 20, fc="#8a5a40", ec="#3a2212", lw=1.2, zorder=23))
        elif kind == "house":
            ax.add_patch(MPoly([(kx + 8, ky - 8), (kx + 24, ky - 2), (kx + 24, ky + 8), (kx + 8, ky + 6)],
                               closed=True, fc="#5c4e44", ec="#2a1e14", lw=0.9, zorder=23))
            ax.add_patch(MPoly([(kx + 24, ky - 2), (kx + 42, ky - 8), (kx + 42, ky + 6), (kx + 24, ky + 8)],
                               closed=True, fc="#7a6a5c", ec="#2a1e14", lw=0.9, zorder=23))
            ax.plot([kx + 24, kx + 24], [ky - 2, ky + 8], color="#2a1e14", lw=1.5, zorder=23.2)
        elif kind == "beach":
            ax.add_patch(Rectangle((kx, ky - 8), 58, 16, fc="#e2cc96", ec="#b08a50", lw=0.8, zorder=23))
        elif kind == "trail":
            ax.plot([kx, kx + 58], [ky, ky], color="#6a5230", lw=5.0, zorder=23, solid_capstyle="butt")
            ax.plot([kx, kx + 58], [ky, ky], color="#d4c29a", lw=2.4, zorder=23.2, solid_capstyle="butt")
        elif kind == "cliff":
            ax.add_patch(Rectangle((kx, ky - 10), 58, 20, fc="#6a5c4a", ec="#2a2218", lw=0.8, zorder=23))
            for hx in (8, 20, 32, 44):
                ax.plot([kx + hx, kx + hx + 4], [ky + 8, ky - 8], color="#2e261c", lw=0.8, zorder=23.2)
        elif kind == "arrow":
            ax.add_patch(MPoly([(kx + 58, ky), (kx + 26, ky + 14), (kx + 34, ky), (kx + 26, ky - 14)],
                               fc="#f3e3bd", ec="#3a2410", lw=2, zorder=23))
        ax.text(kx + 70, ky, lab, fontproperties=FP(F_R, 24), color="#24130a",
                ha="left", va="center", zorder=24)
    n_rows = (len(keys) + 1) // 2
    leg_bottom = ycol - (n_rows - 1) * KEY_ROW - 18

    # роза и линейка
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

    scale_m = 100
    Lbar = scale_m * S
    sx0 = rx + rr * 1.55
    sy0 = ry - 58
    sw = min(lx1 - 36 - sx0, Lbar + 120)
    sh = 120
    ax.add_patch(FancyBboxPatch((sx0, sy0), sw, sh, boxstyle="round,pad=0,rounding_size=14",
                                fc="#f6ebcc", ec=INK, lw=2.6, zorder=30, alpha=.96))
    bx = sx0 + 44; byy = sy0 + 62
    for i in range(4):
        ax.add_patch(Rectangle((bx + i * Lbar / 4, byy - 9), Lbar / 4, 18,
                               fc=INK if i % 2 == 0 else "#f8efd4", ec=INK, lw=2, zorder=31))
    labs = ["0", "25", "50", "75", "100 м"]
    for i in range(5):
        ax.text(bx + i * Lbar / 4, byy + 30, labs[i], fontproperties=FP(F_B, 24),
                color="#24130a", ha="center", va="center", zorder=32)
    ax.text(bx + Lbar / 2, sy0 + 22, "тайная гавань, вход с юга", fontproperties=FP(F_I, 22),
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
    if leg_bottom < ry + rr * 1.5 + 16:
        conf.append(dict(kind="легенда-на-розу/линейку", a="легенда", b="роза/линейка",
                         area=round(ry + rr * 1.5 + 16 - leg_bottom, 1)))
    for ic in icons:
        c = ic["geom"].centroid
        if not (MAP_RECT[0] < c.x < MAP_RECT[2] and MAP_RECT[1] < c.y < MAP_RECT[3]):
            conf.append(dict(kind="номер-вне-рамки", a=ic["name"], b="рамка", area=0))
        mx, my = ic["m"]
        if sea.contains(Point(mx, my)) or (not land.contains(Point(mx, my))):
            conf.append(dict(kind="номер-в-море", a=ic["name"], b="вода", area=0))
    legend_over = (ry - rr * 1.4) < ly0 + 8 or (sy0) < ly0 + 4
    if legend_over:
        conf.append(dict(kind="легенда-переполнена", a="легенда", b="низ панели", area=0))

    nconf = len(conf)
    txt = f"== карта Щели: конфликтов {nconf} =="
    if conf:
        for c in conf:
            txt += f"\n- {c['kind']}: {c.get('a')} × {c.get('b')}  area={c.get('area')}"
    os.makedirs(os.path.join(HERE, "overlap-check"), exist_ok=True)
    open(os.path.join(HERE, "overlap-check", "report-city-shchel.txt"), "w").write(txt + "\n")
    print(txt)

    out = os.path.join(HERE, "city-art")
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "shchel.png"), dpi=dpi)
    plt.close(fig)
    im = Image.open(os.path.join(out, "shchel.png")).convert("RGB")
    im.save(os.path.join(out, "shchel.png"))
    im.save(os.path.join(out, "shchel-full.jpg"), quality=90)
    pv = im.resize((2000, int(2000 * im.size[1] / im.size[0])), Image.LANCZOS)
    pv.save(os.path.join(out, "shchel-preview.jpg"), quality=90)
    print(f"wrote {im.size[0]}×{im.size[1]}  panel {int(ly1-ly0)}px  conflicts={nconf}")
    return conf

if __name__ == "__main__":
    render(do_audit="--audit" in sys.argv)
