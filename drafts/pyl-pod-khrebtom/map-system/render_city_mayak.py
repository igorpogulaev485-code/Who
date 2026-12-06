#!/usr/bin/env python3
"""Карта Слепого маяка (черновик, не канон).
Данные: cities/mayak-city.json (метры, x — восток, y — север; оси как в layout, без поворота).
Выход: city-art/mayak.png, mayak-full.jpg (q90), mayak-preview.jpg;
       overlap-check/report-city-mayak.txt
  python render_city_mayak.py [--audit]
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

D = json.load(open(os.path.join(HERE, "cities", "mayak-city.json")))
XM0, XM1, YM0, YM1 = D["meta"]["extent"]
S = 6.00                      # px на метр (лист 0,22×0,19 км, мыс с постройками и пристанью ~⅔ высоты)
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

# --- берег, море, мыс
shore = list(D["shore"])
sea_open = Polygon(
    [(XM0 - 20, YM0 - 20), (XM1 + 20, YM0 - 20)] + list(reversed(shore))
).buffer(0)
sea = sea_open.intersection(map_box).buffer(0)
land = map_box.difference(sea).buffer(0)
# полки у подножия обрыва, обрыв и плато
_ledges = []
for L in D.get("ledges") or []:
    g = Polygon(L).buffer(0).intersection(land).buffer(0)
    if not g.is_empty:
        _ledges.append(g)
ledge_u = unary_union(_ledges).buffer(0) if _ledges else Polygon()
beach = Polygon(D["beach"]).buffer(0).intersection(land).buffer(0) if D.get("beach") else Polygon()
cape_top = Polygon(D["cape_top"]).buffer(0).intersection(land).buffer(0) if D.get("cape_top") else Polygon()
scree_u = Polygon(D["scree"]).buffer(0).intersection(land).buffer(0) if D.get("scree") else Polygon()
# Обрыв — неровная полоса переменной ширины между кромкой плато и урезом.
# Пляж почти без обрыва; на стыке пляж→осыпь→обрыв, без скального «крюка».
_thick = sea_open.buffer(16).intersection(land).difference(beach.buffer(8)).buffer(0)
_thin = sea_open.buffer(7).intersection(land).difference(beach.buffer(12)).buffer(0)
cape_cliff = _thick.union(_thin).buffer(0)
cliff_face = (cape_cliff.difference(cape_top).difference(ledge_u.buffer(0.5))
              .difference(beach).difference(scree_u.buffer(0.8)).buffer(0))
# стык пляжа и бухты: никакого треугольного клина обрыва
_join = box(-62, 22, -38, 50)
cliff_face = cliff_face.difference(_join.intersection(beach.buffer(18).union(scree_u.buffer(6)))).buffer(0)
plateau = (land.difference(cliff_face).difference(ledge_u).difference(beach)
           .difference(scree_u).buffer(0))
rock_band = cliff_face
sheds = [Polygon(h).buffer(0) for h in (D.get("sheds") or [])]
houses = []  # постоянного жилья почти нет; только казарма (landmark) и сараи смены
house_u = unary_union([g for g in sheds if not g.is_empty]).buffer(0) if sheds else Polygon()
stalls = []
walls = []
cistern = {}
niche_g = Polygon()
terrace_u = Polygon()
dryers = []

yards = {k: Polygon(v).buffer(0) for k, v in D["yards"].items()}
lms = [(l, Polygon(l["poly"])) for l in D["landmarks"]]
lm_u = unary_union([g.buffer(2) for _, g in lms]) if lms else Polygon()
stalls = []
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

fair_ln = None

def raster_base():
    """Пергамент по полям; в окне — море на юге, каменистый мыс и пляж на западе."""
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
    # жёсткая трава пятнами на плато (не сплошной луг, не у самого уреза)
    grass_m = (np.clip((dist_l - 16.0 * S) / (35.0 * S), 0, 1) * landm)[..., None]
    patch = ((n > 0.12) | (n2 > 0.35)).astype(np.float32)[..., None]
    grass_m = grass_m * patch
    grass = np.array([166, 162, 124], np.float32)
    landcol = rock * (1 - grass_m * 0.32) + grass * (grass_m * 0.32)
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
        1: yards.get("tower"), 2: yards.get("dozor"), 3: yards.get("pier"),
        4: yards.get("barracks"), 5: yards.get("warehouse"),
    }
    for i, rec in enumerate(D["places"]):
        n, name, x, y = rec
        items.append(dict(n=n, name=name, tx=x, ty=y, x=x, y=y, k=i, home=home.get(n)))
    reserved_geoms = list(reserved_geoms) + [g.buffer(2) for _, g in lms]
    reserved_geoms += [s.buffer(1) for s in stalls]
    reserved_geoms += [pier_u.buffer(2), reef_u.buffer(1)]
    reserved_geoms.append(sea)  # центр номера не в воде; кружок может касаться уреза
    fire = D.get("fire") or {}
    if fire.get("c"):
        reserved_geoms.append(Point(*fire["c"]).buffer(6))
    if (D.get("woodpile") or {}).get("pad"):
        reserved_geoms.append(Polygon(D["woodpile"]["pad"]).buffer(2))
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
    """Штрихи строго перпендикулярно сглаженной бровке, вниз к downhill; без веера."""
    out = []
    if edge is None or edge.is_empty or downhill is None or downhill.is_empty:
        return out
    for seg in iter_lines(edge):
        if seg.geom_type != "LineString" or seg.length < 3:
            continue
        sm = seg.simplify(1.6, preserve_topology=False)
        if sm.is_empty or sm.geom_type != "LineString" or sm.length < 3:
            sm = seg
        n = max(2, int(sm.length / spacing))
        win = min(7.0, max(4.0, sm.length / 10.0))
        samples = []
        for i in range(n + 1):
            tlen = (i / n) * sm.length
            p = sm.interpolate(tlen)
            p0 = sm.interpolate(max(0.0, tlen - win))
            p1 = sm.interpolate(min(sm.length, tlen + win))
            tx, ty = p1.x - p0.x, p1.y - p0.y
            tl = math.hypot(tx, ty) or 1
            n1, n2 = (ty / tl, -tx / tl), (-ty / tl, tx / tl)
            t1 = Point(p.x + n1[0] * 6, p.y + n1[1] * 6)
            t2 = Point(p.x + n2[0] * 6, p.y + n2[1] * 6)
            nx, ny = n1 if t1.distance(downhill) < t2.distance(downhill) else n2
            samples.append((p, nx, ny))
        # сгладить нормали вдоль бровки, чтобы соседние штрихи не расходились веером
        smn = []
        for i, (p, nx, ny) in enumerate(samples):
            wsum = [(nx, ny, 1.0)]
            if i > 0:
                wsum.append((samples[i-1][1], samples[i-1][2], 0.85))
            if i + 1 < len(samples):
                wsum.append((samples[i+1][1], samples[i+1][2], 0.85))
            if i > 1:
                wsum.append((samples[i-2][1], samples[i-2][2], 0.4))
            if i + 2 < len(samples):
                wsum.append((samples[i+2][1], samples[i+2][2], 0.4))
            sx = sum(a_ * w for a_, b_, w in wsum)
            sy = sum(b_ * w for a_, b_, w in wsum)
            sl = math.hypot(sx, sy) or 1
            smn.append((p, sx / sl, sy / sl))
        for i, (p, nx, ny) in enumerate(smn):
            curv = 0.0
            if 0 < i < len(smn) - 1:
                ax_, ay_ = smn[i-1][1], smn[i-1][2]
                bx_, by_ = smn[i+1][1], smn[i+1][2]
                curv = abs(math.atan2(ax_ * by_ - ay_ * bx_, ax_ * bx_ + ay_ * by_))
            shrink = 1.0 / (1.0 + curv * 2.8)
            L = length * shrink * rnd.uniform(0.88, 1.08)
            L = max(2.8, L)
            ln = LineString([(p.x + nx * 0.2, p.y + ny * 0.2), (p.x + nx * L, p.y + ny * L)])
            if clip_to is not None and not clip_to.is_empty:
                ln = ln.intersection(clip_to.buffer(0.4))
            ln = ln.difference(sea.buffer(0.3))
            if not beach.is_empty:
                ln = ln.difference(beach.buffer(0.6))
            if not scree_u.is_empty:
                ln = ln.difference(scree_u.buffer(0.4))
            if ln.is_empty:
                continue
            parts = [ln] if ln.geom_type == "LineString" else (list(ln.geoms) if hasattr(ln, "geoms") else [])
            for q in parts:
                if q.geom_type == "LineString" and q.length > 1.4:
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

    # занятость для деталей плато (не на постройках, тропах, пляже, обрыве)
    wp = Polygon((D.get("woodpile") or {}).get("pad") or []).buffer(0) if (D.get("woodpile") or {}).get("pad") else Polygon()
    occ = unary_union([
        unary_union(list(yards.values())).buffer(3) if yards else Polygon(),
        path_u.buffer(3) if not path_u.is_empty else Polygon(),
        lm_u, cliff_face.buffer(4), ledge_u.buffer(2),
        beach.buffer(3) if not beach.is_empty else Polygon(),
        scree_u.buffer(2) if not scree_u.is_empty else Polygon(),
        house_u.buffer(5) if not house_u.is_empty else Polygon(),
        wp.buffer(3) if not wp.is_empty else Polygon(),
        Point(*D["fire"]["c"]).buffer(8) if (D.get("fire") or {}).get("c") else Polygon(),
    ] + [Point(*a["at"]).buffer(28) for a in D["arrows"]]
      + [Point(rec[2], rec[3]).buffer(8) for rec in D["places"]])
    if D.get("entry_note"):
        occ = unary_union([occ, Point(*D["entry_note"]["at"]).buffer(16)])
    plat = plateau.difference(occ) if not plateau.is_empty else Polygon()

    # пятна жёсткой травы
    rs = random.Random(17)
    grass_cols = ["#8a8a68", "#7a7e60", "#948a6c", "#6e7258"]
    n_gr = 0
    if not plat.is_empty:
        minx, miny, maxx, maxy = plat.bounds
        for _ in range(500):
            x, y = rs.uniform(minx, maxx), rs.uniform(miny, maxy)
            if not plat.contains(Point(x, y)):
                continue
            g = _rotbox(x, y, rs.uniform(4.5, 9.0), rs.uniform(2.8, 5.5), rs.uniform(0, 180)).buffer(0.6)
            g = g.intersection(plat)
            if g.is_empty or g.area < 4:
                continue
            add_g(g, rs.choice(grass_cols), "none", 0, 1.32, alpha=0.38)
            n_gr += 1
            if n_gr >= 22:
                break

    # жёсткий кустарник — низкие серо-оливковые пятна, не «деревца»
    shrubs = []
    for _ in range(900):
        x, y = rs.uniform(XM0 + 6, XM1 - 6), rs.uniform(YM0 + 8, YM1 - 6)
        pt = Point(x, y)
        if plat.is_empty or not plat.contains(pt):
            continue
        if pt.distance(sea) < 12:
            continue
        shrubs.append((x, y, rs.uniform(1.3, 2.3),
                       rs.choice(["#5a5c48", "#4a5240", "#62644c", "#3e4638"])))
        if len(shrubs) >= 40:
            break
    for x, y, r, col in shrubs:
        ang = rs.uniform(-50, 50)
        clipit(ax.add_patch(Ellipse(P(x, y), r * 2.6 * S, r * 1.15 * S,
                                    angle=ang, fc=col, ec="#2a2e20", lw=0.35, zorder=1.4, alpha=.88)))
        if rs.random() > 0.4:
            clipit(ax.add_patch(Ellipse(P(x + rs.uniform(-1.0, 1.0), y + rs.uniform(-0.6, 0.6)),
                                        r * 1.8 * S, r * 0.9 * S,
                                        angle=ang + rs.uniform(-25, 25),
                                        fc=col, ec="none", zorder=1.41, alpha=.7)))

    # выходы скалы на плато — неровные плиты, не прямоугольные «сараи»
    outcrops = []
    rs_o = random.Random(31)
    for _ in range(500):
        x, y = rs_o.uniform(XM0 + 10, XM1 - 10), rs_o.uniform(28, YM1 - 8)
        pt = Point(x, y)
        if plat.is_empty or not plat.contains(pt):
            continue
        if pt.distance(sea) < 22:
            continue
        if (not cliff_face.is_empty) and pt.distance(cliff_face) < 8:
            continue
        g = Point(x, y).buffer(rs_o.uniform(2.4, 3.6), resolution=8)
        g = affinity.scale(g, rs_o.uniform(1.6, 2.4), rs_o.uniform(0.7, 1.15), origin=(x, y))
        g = affinity.rotate(g, rs_o.uniform(-40, 40), origin=(x, y))
        for _b in range(rs_o.randint(1, 3)):
            bx = x + rs_o.uniform(-3.5, 3.5)
            by = y + rs_o.uniform(-2.2, 2.2)
            g = g.union(Point(bx, by).buffer(rs_o.uniform(1.4, 2.6), resolution=6))
        g = g.buffer(0.15).intersection(plat)
        if g.is_empty or g.area < 10:
            continue
        outcrops.append(g)
        if len(outcrops) >= 5:
            break
    for g in outcrops:
        sh = affinity.translate(g, 2.6, -2.2)
        add_g(sh, "#2b1a0c", "none", 0, 1.48, alpha=0.20)
        add_g(g, rs_o.choice(["#7a7468", "#6a6458", "#8a8478"]), "#3a3a34", 0.55, 1.5, alpha=0.9)


    # валуны на массиве и у уреза (скалистый берег, не пляж)
    rs2 = random.Random(19)
    boulder_zone = (land.difference(ledge_u).difference(lm_u.buffer(4) if not lm_u.is_empty else Polygon())
                    .difference(beach.buffer(2) if not beach.is_empty else Polygon())
                    .difference(house_u.buffer(10) if not house_u.is_empty else Polygon())
                    .difference(cape_top.buffer(8) if not cape_top.is_empty else Polygon())
                    .difference(path_u.buffer(4) if not path_u.is_empty else Polygon()))
    n_b = 0
    boulder_cols = ["#6e6e68", "#7a7a74", "#5c5c58", "#686860"]
    for _ in range(500):
        x = rs2.uniform(XM0 + 6, XM1 - 6); y = rs2.uniform(YM0 + 4, YM1 - 6)
        if boulder_zone.is_empty or not boulder_zone.contains(Point(x, y)):
            continue
        dsea = Point(x, y).distance(sea)
        # камни в основном у подножия обрыва; вдали — редко
        if dsea > 14 and rs2.random() > 0.12:
            continue
        if dsea > 22:
            continue
        g = _rotbox(x, y,
                    rs2.uniform(1.6, 3.2),
                    rs2.uniform(1.1, 2.2),
                    rs2.uniform(0, 180))
        fc = boulder_cols[rs2.randrange(len(boulder_cols))]
        clipit(ax.add_patch(MPoly(PP(list(g.exterior.coords)), closed=True,
                                  fc=fc, ec="#3a3a38", lw=0.45, zorder=1.7, alpha=.9)))
        n_b += 1
        if n_b >= 70:
            break
    # серые камни на пустом плато над казармой и у верхнего края
    n_p = 0
    if not plat.is_empty:
        minx, miny, maxx, maxy = plat.bounds
        for _ in range(400):
            x, y = rs2.uniform(minx, maxx), rs2.uniform(max(miny, 40), maxy)
            if not plat.contains(Point(x, y)):
                continue
            g = _rotbox(x, y, rs2.uniform(1.4, 3.0), rs2.uniform(1.0, 2.0), rs2.uniform(0, 180))
            fc = boulder_cols[rs2.randrange(len(boulder_cols))]
            clipit(ax.add_patch(MPoly(PP(list(g.exterior.coords)), closed=True,
                                      fc=fc, ec="#3a3a38", lw=0.4, zorder=1.65, alpha=.9)))
            n_p += 1
            if n_p >= 28:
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

    # осыпь на стыке пляж → обрыв
    if not scree_u.is_empty:
        add_g(scree_u, "#c2b190", "none", 0, 2.16, alpha=0.72)
        rs_sc = random.Random(29)
        minx, miny, maxx, maxy = scree_u.bounds
        nsc = 0
        for _ in range(80):
            x, y = rs_sc.uniform(minx, maxx), rs_sc.uniform(miny, maxy)
            if not scree_u.contains(Point(x, y)):
                continue
            sg = _rotbox(x, y, rs_sc.uniform(1.2, 2.8), rs_sc.uniform(0.8, 1.6), rs_sc.uniform(-40, 40))
            add_g(sg.intersection(scree_u), rs_sc.choice(["#b0a080", "#9a8a70", "#c8b898"]), "none", 0, 2.17, alpha=0.8)
            nsc += 1
            if nsc >= 18:
                break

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
    # бровка — полоса ~8–10 м от уреза по скалистому берегу (не пляж), сглаженная
    rim = Polygon()
    if not cliff_face.is_empty:
        band = (sea.buffer(10.0).difference(sea.buffer(7.5)).intersection(cliff_face).buffer(0))
        rim = band.boundary.intersection(sea.buffer(10.2)).difference(sea.buffer(7.0))
        if not beach.is_empty:
            rim = rim.difference(beach.buffer(4))
        if not scree_u.is_empty:
            rim = rim.difference(scree_u.buffer(2))
        rim = rim.simplify(1.4, preserve_topology=False)
    for seg in iter_lines(rim):
        if seg.geom_type != "LineString" or seg.length < 4:
            continue
        sm = seg.simplify(1.2, preserve_topology=False)
        pts = list(sm.coords) if sm.geom_type == "LineString" else list(seg.coords)
        if len(pts) < 2:
            continue
        ln, = ax.plot(*zip(*PP(pts)), color="#2a2218", lw=2.0, zorder=2.33, alpha=.92)
        clip_line(ln)
    # штрихи перпендикулярно кромке, только по грани, без длинного веера
    hatch_clip = (cliff_face.intersection(sea.buffer(13))
                  .difference(lm_u.buffer(0.6) if not lm_u.is_empty else Polygon())
                  .difference(house_u.buffer(0.8) if not house_u.is_empty else Polygon())
                  .difference(cape_top.buffer(0.6) if not cape_top.is_empty else Polygon())
                  .difference(path_u.buffer(1.4) if not path_u.is_empty else Polygon())
                  .difference(beach.buffer(2) if not beach.is_empty else Polygon())
                  .difference(scree_u.buffer(1) if not scree_u.is_empty else Polygon()))
    h1 = hachure_segs(rim, sea, spacing=3.2, length=8.5, clip_to=hatch_clip)
    h2 = hachure_segs(rim, sea, spacing=4.8, length=5.5, clip_to=hatch_clip)
    if h1:
        clipit(ax.add_collection(LineCollection(h1, colors="#2e261c", linewidths=0.85, alpha=.78, zorder=2.34)))
    if h2:
        clipit(ax.add_collection(LineCollection(h2, colors="#3a3228", linewidths=0.55, alpha=.55, zorder=2.335)))

    # осыпи у подножия обрыва
    foot = Polygon()
    if not cliff_face.is_empty:
        foot = (cliff_face.intersection(sea.buffer(6.0)).difference(sea.buffer(0.4))
                .difference(beach.buffer(3) if not beach.is_empty else Polygon()).buffer(0))
        if not foot.is_empty:
            add_g(foot, "#9a8a72", "none", 0, 2.28, alpha=0.40)
        rs_s = random.Random(23)
        n_scree = 0
        if not foot.is_empty:
            minx, miny, maxx, maxy = foot.bounds
            for _ in range(220):
                x, y = rs_s.uniform(minx, maxx), rs_s.uniform(miny, maxy)
                if not foot.contains(Point(x, y)):
                    continue
                sg = _rotbox(x, y, rs_s.uniform(1.8, 4.2), rs_s.uniform(1.1, 2.6), rs_s.uniform(-40, 40))
                add_g(sg.intersection(foot), rs_s.choice(["#8a7a64", "#9a8c70", "#7a6e5a"]), "none", 0, 2.29, alpha=0.7)
                n_scree += 1
                if n_scree >= 36:
                    break

    # прибой на открытом берегу (не пляж и не затишье у пристани)
    foam = (sea.intersection(land.buffer(3.2)).difference(land)
            .difference(beach.buffer(8) if not beach.is_empty else Polygon())
            .difference(pier_u.buffer(8) if not pier_u.is_empty else Polygon()).buffer(0))
    if not foam.is_empty:
        add_g(foam, "#e4eef0", "none", 0, 2.12, alpha=0.38)
        add_g(foam.intersection(land.buffer(1.5)), "#f4f8f8", "none", 0, 2.13, alpha=0.28)
    for seg in iter_lines(sea.boundary.intersection(map_box.buffer(-0.4))):
        if seg.geom_type != "LineString" or seg.length < 4:
            continue
        mid = seg.interpolate(0.5, normalized=True)
        if (not beach.is_empty and mid.distance(beach) < 8) or (not pier_u.is_empty and mid.distance(pier_u) < 8):
            continue
        ln, = ax.plot(*zip(*PP(list(seg.coords))), color="#dce8ea", lw=2.4, zorder=2.31, alpha=.55)
        clip_line(ln)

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

    # дворик казармы — вытоптанный двор, низкая ограда
    court = Polygon(D["courtyard"]).buffer(0) if D.get("courtyard") else Polygon()
    if not court.is_empty:
        add_g(court, "#d4c4a0", "#8a7a60", 0.6, 5.15, alpha=0.62)
        # ограда — отдельные стороны (не замкнутое кольцо: buffer кольца иначе заливает двор)
        inn_g = next((gg for kk, gg in lms if kk["kind"] == "inn"), None)
        ring = list(court.exterior.coords)
        for a, b in zip(ring, ring[1:]):
            seg = LineString([a, b])
            if seg.length < 2:
                continue
            mid = seg.interpolate(0.5, normalized=True)
            if inn_g is not None and mid.distance(inn_g) < 3.5:
                continue
            ln, = ax.plot(*zip(*PP(list(seg.coords))), color="#5a4a38", lw=1.8, zorder=5.19,
                           solid_capstyle="butt", alpha=.9)
            clip_line(ln)

    # дровяник — площадка и поленницы к жаровне (не новое место)
    wp = D.get("woodpile") or {}
    if wp.get("pad"):
        pad = Polygon(wp["pad"]).buffer(0)
        if not pad.is_empty:
            add_g(pad, "#c4b08a", "#5a4a38", 0.8, 5.20, alpha=0.9)
            # низкая рамка
            for seg in iter_lines(pad.boundary):
                if seg.geom_type != "LineString" or seg.length < 2:
                    continue
                # отдельные стороны, чтобы не залить площадку
                ring = list(seg.coords)
                if ring[0] == ring[-1] and len(ring) > 2:
                    sides = list(zip(ring, ring[1:]))
                else:
                    sides = list(zip(ring, ring[1:])) if len(ring) > 1 else []
                for a, b in sides:
                    sl = LineString([a, b])
                    if sl.length < 1:
                        continue
                    ln, = ax.plot(*zip(*PP(list(sl.coords))), color="#5a4a38", lw=1.4, zorder=5.21,
                                   solid_capstyle="butt", alpha=.85)
                    clip_line(ln)
            for lg in wp.get("logs") or []:
                g = Polygon(lg).buffer(0)
                if g.is_empty:
                    continue
                draw_poly(ax, PP(affinity.translate(g, 0.8, -0.6).exterior.coords),
                          fc="#2b1a0c", ec="none", alpha=.25, zorder=5.22)
                draw_poly(ax, PP(list(g.exterior.coords)), fc="#6a3e20", ec="#2a170a", lw=0.7, zorder=5.23)
                # торцы — чуть светлее кружки/короткие штрихи
                rb = ridge_of(g)
                if rb:
                    ax.plot(*zip(P(*rb[0]), P(*rb[1])), color="#3a2410", lw=0.6, zorder=5.24)

    # здания
    kind_col = {
        "inn": "#8a5a38", "tavern": "#8a4830", "market": "#7a6a50",
        "changer": "#8a7a48", "dozor": "#6a4a30", "tower": "#5a4a3c",
    }
    for l, g in lms:
        k = l["kind"]
        if k == "inn":
            # казарма смены — длинный корпус с двускатной крышей
            draw_roof(ax, g, dark="#5c4e44", light="#7a6a5c", ridge="#2a1e14", z=5.8)
            continue
        if k == "tower":
            # круглая/восьмигранная каменная башня — доминанта мыса
            draw_poly(ax, PP(affinity.translate(g, 5.0, -4.5).exterior.coords),
                      fc="#2b1a0c", ec="none", alpha=.34, zorder=5.74)
            draw_poly(ax, PP(list(g.exterior.coords)), fc="#6a5c50", ec="#2a1e14", lw=2.2, zorder=5.80)
            add_g(g.buffer(-1.8), "#5a4e44", "none", 0, 5.82, alpha=0.55)
            c = g.centroid
            r_eq = math.sqrt(max(g.area, 1) / math.pi)
            gal = Point(c.x, c.y).buffer(r_eq * 0.86).difference(Point(c.x, c.y).buffer(r_eq * 0.64))
            add_g(gal, "#c4b49a", "#2a1e14", 1.15, 5.90)
            # стойки галереи
            for i in range(8):
                a = math.radians(22.5 + i * 45)
                px = c.x + math.cos(a) * r_eq * 0.71
                py = c.y + math.sin(a) * r_eq * 0.71
                add_g(Point(px, py).buffer(0.45), "#3a2e24", "none", 0, 5.91)
            lamp_c = (D.get("lamp") or {}).get("c") or [c.x, c.y]
            lx, ly = lamp_c
            # погашенная лампа: тёмное стекло, без тёплого ореола
            add_g(Point(lx, ly).buffer(2.6), "#2a2a30", "#1a1816", 1.3, 5.94)
            add_g(Point(lx, ly).buffer(1.55), "#4a4e56", "#1a1816", 0.6, 5.95)
            add_g(Point(lx, ly).buffer(0.75), "#1a1a1e", "none", 0, 5.96)
            continue
        draw_poly(ax, PP(affinity.translate(g, 3.4, -3.2).exterior.coords), fc="#2b1a0c", ec="none", alpha=.30, zorder=5.75)
        draw_poly(ax, PP(list(g.exterior.coords)), fc=kind_col.get(k, "#8a6a48"), ec=INK, lw=1.8, zorder=5.8)
        rb = ridge_of(g)
        if rb:
            ax.plot(*zip(P(*rb[0]), P(*rb[1])), color="#e0c090", lw=1.4, zorder=5.85)
        if k == "dozor":
            # каменная сторожка/вышка на кромке: низкая башенка к морю, не «шарик на шесте»
            near = nearest_points(g, sea)[0]
            # чуть внутрь здания от кромки
            c = g.centroid
            vx, vy = near.x - c.x, near.y - c.y
            vl = math.hypot(vx, vy) or 1
            tx, ty = c.x + vx / vl * min(vl, 3.2), c.y + vy / vl * min(vl, 3.2)
            look = Point(tx, ty).buffer(3.3)
            draw_poly(ax, PP(affinity.translate(look, 2.4, -2.2).exterior.coords),
                      fc="#2b1a0c", ec="none", alpha=.28, zorder=5.86)
            add_g(look, "#5a4636", "#2a1e14", 1.3, 5.88)
            add_g(Point(tx, ty).buffer(1.6), "#4a3a2c", "#2a1e14", 0.7, 5.89)
            # тёмный проём в сторону моря
            ox, oy = tx + vx / vl * 1.4, ty + vy / vl * 1.4
            add_g(Point(ox, oy).buffer(0.7), "#1a120c", "none", 0, 5.90)
        if k == "changer":
            # склад: навес к лестнице, ящики и бочки у стенки
            for aw in D.get("awnings") or []:
                ag = Polygon(aw).buffer(0)
                if ag.is_empty:
                    continue
                add_g(ag, "#6a4a2c", "#2a170a", 1.1, 5.84, alpha=0.88)
                # стойки навеса
                minx, miny, maxx, maxy = ag.bounds
                for px, py in ((minx + 1.0, miny + 1.0), ((minx + maxx) / 2, miny + 0.8), (maxx - 1.0, miny + 1.0)):
                    if ag.contains(Point(px, py)) or ag.distance(Point(px, py)) < 0.8:
                        add_g(Point(px, py).buffer(0.4), "#3a2414", "none", 0, 5.85)
            for cr in D.get("crates") or []:
                cg = Polygon(cr["poly"] if isinstance(cr, dict) and "poly" in cr else cr).buffer(0)
                if cg.is_empty:
                    continue
                draw_poly(ax, PP(list(cg.exterior.coords)), fc="#8a6238", ec="#2a170a", lw=0.8, zorder=5.86)
                rb2 = ridge_of(cg)
                if rb2:
                    ax.plot(*zip(P(*rb2[0]), P(*rb2[1])), color="#3a2410", lw=0.7, zorder=5.87)
            for brl in D.get("barrels") or []:
                bx, by = brl["c"]; rr = float(brl.get("r") or 0.9)
                add_g(Point(bx, by).buffer(rr), "#7a4a28", "#2a170a", 0.7, 5.86)
                add_g(Point(bx, by).buffer(rr * 0.55), "#6a3e20", "none", 0, 5.87, alpha=0.5)

    stall_cols = ["#b9553a", "#d1a043", "#7a8a5a", "#c9c0a8"]
    for i, st in enumerate(stalls):
        draw_poly(ax, PP(list(st.exterior.coords)), fc=stall_cols[i % len(stall_cols)], ec="#3a2410", lw=0.8, zorder=5.7)

    # сараи / домики смены — те же двускатные крыши, мелкие
    for g in sheds:
        draw_roof(ax, g, dark="#5c4e44", light="#7a6a5c", ridge="#2a1e14", z=5.46)

    # кострище / жаровня «своего огня» — заметная, с тёплым ореолом; линия к Щели
    fire = D.get("fire") or {}
    if fire.get("c"):
        fx, fy = fire["c"]
        r = float(fire.get("r") or 4.4)
        # тёплый ореол (под жаровней, чтобы не перекрывать башню)
        for rad, col, al, z in (
            (r * 2.6, "#e8a050", 0.10, 5.60),
            (r * 1.8, "#e07030", 0.16, 5.61),
            (r * 1.25, "#d06020", 0.22, 5.62),
        ):
            clipit(ax.add_patch(Circle(P(fx, fy), rad * S, fc=col, ec="none", alpha=al, zorder=z)))
        add_g(Point(fx, fy).buffer(r), "#4a4038", "#2a1e14", 1.6, 5.70)
        add_g(Point(fx, fy).buffer(r * 0.78), "#3a322c", "#2a1e14", 0.7, 5.71)
        add_g(Point(fx, fy).buffer(r * 0.52), "#c45a22", "#8a3010", 0.5, 5.72)
        clipit(ax.add_patch(Circle(P(fx, fy), 2.0 * S, fc="#f0c060", ec="none", zorder=5.73)))
        clipit(ax.add_patch(Circle(P(fx, fy), 1.0 * S, fc="#fff4c8", ec="none", zorder=5.74)))
    if fire.get("sight"):
        sg = LineString(fire["sight"]).intersection(map_box)
        parts = [sg] if sg.geom_type == "LineString" else (list(sg.geoms) if hasattr(sg, "geoms") else [])
        for q in parts:
            if q.geom_type != "LineString" or q.length < 6:
                continue
            pts = PP(list(q.coords))
            ln, = ax.plot(*zip(*pts), color="#f4d890", lw=2.6, zorder=2.22, ls=(0, (6, 5)),
                           solid_capstyle="butt", alpha=.8)
            clip_line(ln)
            ln2, = ax.plot(*zip(*pts), color="#8a4a18", lw=1.05, zorder=2.23, ls=(0, (6, 5)),
                            solid_capstyle="butt", alpha=.75)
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
            label = "к Щели\n~36 км\n(берегом/водой)"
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
        ("sea", "Море"),
        ("reef", "Риф / отмель"),
        ("pier", "Нижняя пристань"),
        ("building", "Ключевое здание (дозор, склад)"),
        ("house", "Казарма и сараи смены"),
        ("lamp_off", "Погашенная казённая лампа"),
        ("fire", "Свой огонь (в час воды)"),
        ("sight", "Линия огня к Щели"),
        ("beach", "Пляж"),
        ("trail", "Тропа"),
        ("wood", "Дровяник"),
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
    ax.text((lx0 + lx1) / 2, head_end - 28, "Места маяка", fontproperties=FP(F_TITLE, 42),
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
        elif kind == "pier":
            ax.add_patch(Rectangle((kx + 6, ky - 6), 46, 12, fc="#9b7448", ec="#3b2414", lw=1.0, zorder=23))
        elif kind == "building":
            ax.add_patch(Rectangle((kx + 8, ky - 10), 40, 20, fc="#8a5a40", ec="#3a2212", lw=1.2, zorder=23))
            ax.plot([kx + 12, kx + 44], [ky + 2, ky + 2], color="#e0c090", lw=1.6, zorder=23.2)
        elif kind == "house":
            ax.add_patch(MPoly([(kx + 8, ky - 8), (kx + 24, ky - 2), (kx + 24, ky + 8), (kx + 8, ky + 6)],
                               closed=True, fc="#5c4e44", ec="#2a1e14", lw=0.9, zorder=23))
            ax.add_patch(MPoly([(kx + 24, ky - 2), (kx + 42, ky - 8), (kx + 42, ky + 6), (kx + 24, ky + 8)],
                               closed=True, fc="#7a6a5c", ec="#2a1e14", lw=0.9, zorder=23))
            ax.plot([kx + 24, kx + 24], [ky - 2, ky + 8], color="#2a1e14", lw=1.5, zorder=23.2)
        elif kind == "lamp_off":
            ax.add_patch(Circle((kx + 28, ky), 9, fc="#3a3a42", ec="#1a1816", lw=1.1, zorder=23))
            ax.add_patch(Circle((kx + 28, ky), 5, fc="#6a6a74", ec="none", zorder=23.2))
        elif kind == "fire":
            ax.add_patch(Circle((kx + 28, ky), 9, fc="#4a4038", ec="#2a1e14", lw=1.0, zorder=23))
            ax.add_patch(Circle((kx + 28, ky), 5, fc="#c45a22", ec="none", zorder=23.2))
            ax.add_patch(Circle((kx + 28, ky), 2.4, fc="#f0c060", ec="none", zorder=23.4))
        elif kind == "sight":
            ax.plot([kx, kx + 58], [ky, ky], color="#f4d890", lw=2.6, zorder=23, ls=(0, (6, 4)))
            ax.plot([kx, kx + 58], [ky, ky], color="#8a4a18", lw=1.1, zorder=23.2, ls=(0, (6, 4)))
        elif kind == "beach":
            ax.add_patch(Rectangle((kx, ky - 8), 58, 16, fc="#e2cc96", ec="#b08a50", lw=0.8, zorder=23))
        elif kind == "trail":
            ax.plot([kx, kx + 58], [ky, ky], color="#6a5230", lw=5.0, zorder=23, solid_capstyle="butt")
            ax.plot([kx, kx + 58], [ky, ky], color="#d4c29a", lw=2.4, zorder=23.2, solid_capstyle="butt")
        elif kind == "wood":
            ax.add_patch(Rectangle((kx + 4, ky - 8), 48, 16, fc="#c4b08a", ec="#5a4a38", lw=0.8, zorder=23))
            for i, yy in enumerate((-3, 1, 5)):
                ax.add_patch(Rectangle((kx + 8, ky + yy - 1.4), 18, 2.6, fc="#6a3e20", ec="#2a170a", lw=0.5, zorder=23.2))
                ax.add_patch(Rectangle((kx + 28, ky + yy - 1.4), 16, 2.6, fc="#6a3e20", ec="#2a170a", lw=0.5, zorder=23.2))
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
    ax.text(bx + Lbar / 2, sy0 + 22, "погашенный маяк, свой огонь в час воды", fontproperties=FP(F_I, 22),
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
    txt = f"== карта Слепого маяка: конфликтов {nconf} =="
    if conf:
        for c in conf:
            txt += f"\n- {c['kind']}: {c.get('a')} × {c.get('b')}  area={c.get('area')}"
    os.makedirs(os.path.join(HERE, "overlap-check"), exist_ok=True)
    open(os.path.join(HERE, "overlap-check", "report-city-mayak.txt"), "w").write(txt + "\n")
    print(txt)

    out = os.path.join(HERE, "city-art")
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "mayak.png"), dpi=dpi)
    plt.close(fig)
    im = Image.open(os.path.join(out, "mayak.png")).convert("RGB")
    im.save(os.path.join(out, "mayak.png"))
    im.save(os.path.join(out, "mayak-full.jpg"), quality=90)
    pv = im.resize((2000, int(2000 * im.size[1] / im.size[0])), Image.LANCZOS)
    pv.save(os.path.join(out, "mayak-preview.jpg"), quality=90)
    print(f"wrote {im.size[0]}×{im.size[1]}  panel {int(ly1-ly0)}px  conflicts={nconf}")
    return conf

if __name__ == "__main__":
    render(do_audit="--audit" in sys.argv)
