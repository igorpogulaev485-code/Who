#!/usr/bin/env python3
"""Карта Мёртвой Нити, v1 (черновик кампании «Пыль под Хребтом», не канон).
Данные: cities/mertvaya-nit-city.json (метры, x — восток, y — север; север вверху).
Выход: city-art/mertvaya-nit.png (2825×1332), -full.jpg, -preview.jpg; overlap-check/report-city-mertvaya-nit.txt
  python render_city_mertvaya_nit.py [--audit]
Подход скопирован из render_city_mys_ogney.py / render_city_yakornaya_pad.py (их не меняет).
Не меняет другие render_city_*.py, build_layout.py и layout.json.
"""
import json, math, os, sys, random
import numpy as np
import matplotlib
import matplotlib.colors
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MPoly, Circle, Rectangle, FancyBboxPatch, Ellipse
from matplotlib.font_manager import FontProperties
import matplotlib.patheffects as pe
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter
from shapely.geometry import Polygon, LineString, Point, box
from shapely.ops import unary_union
from shapely import affinity

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import overlap_check as OC

G = "/usr/share/fonts/truetype/sand-box/google/"
F_TITLE = G + "Cormorant SC/CormorantSC-Bold.ttf"
F_B = G + "Philosopher/Philosopher-Bold.ttf"
F_I = G + "Philosopher/Philosopher-Italic.ttf"
F_R = G + "Philosopher/Philosopher-Regular.ttf"
F_ROSE = G + "PT Serif/PTSerif-Bold.ttf"
def FP(f, px): return FontProperties(fname=f, size=px * 0.72)
_pf = {}
def measure(t, f, px):
    k = (f, px)
    if k not in _pf: _pf[k] = ImageFont.truetype(f, px)
    ws, hs = [], []
    for line in t.split("\n"):
        b = _pf[k].getbbox(line or " "); ws.append(b[2] - b[0]); hs.append(px * 1.18)
    return max(ws), sum(hs)

D = json.load(open(os.path.join(HERE, "cities", "mertvaya-nit-city.json")))
XM0, XM1, YM0, YM1 = D["meta"]["extent"]
M, H, LEG_W = 96, 1332, 1120
MH = H - 2 * M
S = MH / (YM1 - YM0)
MW = int(round((XM1 - XM0) * S))
W = M + MW + 44 + LEG_W + M
MAP_RECT = (M, M, M + MW, M + MH)
def P(x, y): return (M + (x - XM0) * S, M + (y - YM0) * S)
def PP(pts): return [P(x, y) for x, y in pts]
INK = "#2a1a0c"
COL = D.get("color") or "#5c4a36"
R_NUM = 28
map_box = box(XM0, YM0, XM1, YM1)

def fix(g): return g if g.is_valid else g.buffer(0)
def gpoly(c):
    if isinstance(c, dict): return fix(Polygon(c["ext"], c["holes"]))
    return fix(Polygon(c)) if c and len(c) >= 3 else Polygon()
def as_polys(g):
    if g is None or g.is_empty: return []
    if g.geom_type == "Polygon": return [g]
    return [q for q in getattr(g, "geoms", []) for q in as_polys(q)]
def halo(c="#f6ecd0", w=7): return [pe.withStroke(linewidth=w, foreground=c)]
def text_box(cx, cy, t, f, px, pad=4):
    w, h = measure(t, f, px); return (cx - w / 2 - pad, cy - h / 2 - pad, cx + w / 2 + pad, cy + h / 2 + pad)

# ---- геометрия ----
roof_gs = [(r["kind"], gpoly(r["poly"]), r["ang"]) for r in D["roofs"]]
roof_u = unary_union([g for _, g, _ in roof_gs])
wall_g = gpoly(D["wall"]).intersection(map_box)
plat_g = gpoly(D["plateau"]).intersection(map_box)
lower_g = map_box.difference(unary_union([wall_g, plat_g]))
scree_u = unary_union([gpoly(s) for s in D["scree"]])
tract_g = LineString(D["tract"]["pts"]).buffer(D["tract"]["w"] / 2)
lane_g = LineString(D["lane"]["pts"]).buffer(D["lane"]["w"] / 2)
deck_g = gpoly(D["deck"]); up_g = gpoly(D["up_deck"])
cist_g = Point(*D["cistern"]["c"]).buffer(D["cistern"]["r"], 20)
drum_g = Point(*D["drum"]["c"]).buffer(D["drum"]["r"] + 1.2)
cageh_g = gpoly(D["cage_hang"]); cagef_g = gpoly(D["cage_fall"])
wood_g = gpoly(D["woodpile"]); yard_g = gpoly(D["yard"])
ledge_g = gpoly(D["ledge"])
cache_u = unary_union([Point(*c["c"]).buffer(c["r"] + 0.4) for c in D["caches"]])
TOP = np.array(D["top_line"]); FOOT = np.array(D["foot_line"])
def top_x(y): return float(np.interp(y, TOP[::-1, 1], TOP[::-1, 0]))
def foot_x(y): return float(np.interp(y, FOOT[::-1, 1], FOOT[::-1, 0]))

def smooth(pts, n=8):
    arr = np.asarray(pts, float)
    if len(arr) < 3: return arr
    out = []
    for i in range(len(arr) - 1):
        p0 = arr[max(i - 1, 0)]; p1 = arr[i]; p2 = arr[i + 1]; p3 = arr[min(i + 2, len(arr) - 1)]
        for t in np.linspace(0, 1, n, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    out.append(arr[-1]); return np.array(out)

def poly_patch(ax, g_or_pts, **kw):
    if isinstance(g_or_pts, (list, dict)):
        g_or_pts = gpoly(g_or_pts)
    for q in as_polys(g_or_pts):
        ax.add_patch(MPoly(PP(list(q.exterior.coords)), closed=True, **kw))

def arrow_glyph(ax, x, y, ang, col="#3a2410", L=88, tail=1.28):
    a = math.radians(ang); dx, dy = math.cos(a), math.sin(a); nx, ny = -dy, dx
    base = (x - dx * L, y - dy * L)
    pts = [(x, y), (base[0] + nx * 26, base[1] + ny * 26), (x - dx * L * 0.72, y - dy * L * 0.72), (base[0] - nx * 26, base[1] - ny * 26)]
    ax.add_patch(MPoly(pts, closed=True, fc="#f3e3bd", ec=col, lw=2.6, zorder=40))
    ax.plot([x - dx * L * 0.72, x - dx * L * tail], [y - dy * L * 0.72, y - dy * L * tail], color=col, lw=3, zorder=39, ls=(0, (6, 4)))

def stone_poly(ax, cx, cy, r, fc, ec="#3a342c", lw=0.5, z=5, seed=0, alpha=1.0):
    rr = random.Random(seed)
    pts = [(cx + r * (0.75 + 0.3 * rr.random()) * math.cos(math.radians(a + rr.uniform(-12, 12))),
            cy + r * (0.7 + 0.3 * rr.random()) * math.sin(math.radians(a + rr.uniform(-12, 12)))) for a in range(0, 360, 50)]
    ax.add_patch(MPoly(pts, closed=True, fc=fc, ec=ec, lw=lw, zorder=z, alpha=alpha))

def roof(ax, g, ang, base, z=6.0, ridge=True, sh=(1.3, -1.3)):
    """крыша на два ската: свет с северо-запада; конёк по длинной оси"""
    gs = affinity.translate(g, *sh)
    poly_patch(ax, gs, fc="#2a2018", ec="none", alpha=0.38, zorder=z - 0.1)
    c = g.centroid; a = math.radians(ang); ux, uy = math.cos(a), math.sin(a); nx, ny = -uy, ux
    big = 60
    half1 = g.intersection(Polygon([(c.x - ux * big, c.y - uy * big), (c.x + ux * big, c.y + uy * big),
                                    (c.x + ux * big + nx * big, c.y + uy * big + ny * big), (c.x - ux * big + nx * big, c.y - uy * big + ny * big)]))
    half2 = g.difference(half1)
    lit_first = (nx * -1 + ny * 1) > 0
    c1 = matplotlib.colors.to_rgb(base)
    light = tuple(min(1, v * 1.18 + 0.03) for v in c1); dark = tuple(v * 0.8 for v in c1)
    poly_patch(ax, half1, fc=light if lit_first else dark, ec="none", zorder=z)
    poly_patch(ax, half2, fc=dark if lit_first else light, ec="none", zorder=z)
    poly_patch(ax, g, fc="none", ec="#21160c", lw=1.3, zorder=z + 0.05)
    if ridge:
        L = max(g.bounds[2] - g.bounds[0], g.bounds[3] - g.bounds[1])
        ln = LineString([(c.x - ux * L, c.y - uy * L), (c.x + ux * L, c.y + uy * L)]).intersection(g.buffer(-0.9))
        if not ln.is_empty and ln.geom_type == "LineString":
            ax.plot(*zip(*PP(list(ln.coords))), color="#2a1c10", lw=1.3, zorder=z + 0.06)

def raster_base():
    rs = np.random.RandomState(41)
    par = np.array([236, 224, 192], np.float32)
    n = gaussian_filter(rs.randn((H + 7) // 4, (W + 7) // 4), 6); n = np.kron(n, np.ones((4, 4)))[:H, :W]
    img = np.zeros((H, W, 3), np.float32) + par + (n * 50)[..., None] * np.array([1, .9, .7])
    def mask(g):
        mk = Image.new("L", (W, H), 0); d = ImageDraw.Draw(mk)
        for q in as_polys(g):
            d.polygon([(x, H - y) for x, y in PP(list(q.exterior.coords))], fill=255)
        return np.asarray(mk, np.float32) / 255.0
    win = mask(map_box)
    n1 = gaussian_filter(rs.randn(H, W), 42); n1 /= n1.std() + 1e-6
    n2 = gaussian_filter(rs.randn(H, W), 14); n2 /= n2.std() + 1e-6
    n3 = gaussian_filter(rs.randn(H, W), 3)
    # нижний берег: сухая трава — охра, оливка, полынь
    A = np.array([192, 180, 136], np.float32); B = np.array([174, 168, 126], np.float32); Cc = np.array([204, 190, 148], np.float32)
    tb = np.clip(0.5 + 0.35 * n1, 0, 1)[..., None]; tc = np.clip(0.5 + 0.3 * n2, 0, 1)[..., None]
    land = A * (1 - tb) + B * tb
    land = land * (1 - tc * 0.55) + Cc * (tc * 0.55)
    land += (n3 * 20)[..., None] * np.array([1, 1, .7])
    # плато: светлее и серее, каменистая степь
    PA = np.array([204, 196, 164], np.float32); PB = np.array([188, 182, 154], np.float32)
    plat = PA * (1 - tb) + PB * tb + (n3 * 16)[..., None]
    # стена: камень, темнее к подножию (стена смотрит на запад, свет с СЗ)
    xs_m = XM0 + (np.arange(W) - M) / S
    ys_m = YM0 + (H - np.arange(H) - M) / S
    tx = np.interp(ys_m, TOP[::-1, 1], TOP[::-1, 0]); fx = np.interp(ys_m, FOOT[::-1, 1], FOOT[::-1, 0])
    f = np.clip((xs_m[None, :] - fx[:, None]) / (tx - fx)[:, None], 0, 1)
    rock_top = np.array([170, 160, 140], np.float32); rock_foot = np.array([116, 108, 96], np.float32)
    rock = rock_top * f[..., None] + rock_foot * (1 - f[..., None]) + (n3 * 26 + n2 * 6)[..., None]
    mp = mask(plat_g) * win; mw = mask(wall_g) * win
    msc = gaussian_filter(mask(scree_u), 2) * win
    out = land * (1 - mp[..., None]) + plat * mp[..., None]
    out = out * (1 - mw[..., None]) + rock * mw[..., None]
    out = out * (1 - msc[..., None] * 0.7) + np.array([172, 166, 152], np.float32) * (msc[..., None] * 0.7)
    # тень у подножия (полоса за стеной не нужна: свет с СЗ) — лёгкое затемнение 6 м у подножия
    dfoot = (fx[:, None] - xs_m[None, :])
    sh = np.clip(1 - dfoot / 6.0, 0, 1) * (dfoot >= 0) * (1 - mw) * (1 - mp) * win
    out = out * (1 - sh[..., None] * 0.18) + np.array([120, 112, 96], np.float32) * (sh[..., None] * 0.18)
    # вытоптанная земля у площадки и укрытия
    vil = gaussian_filter(mask(unary_union([yard_g, deck_g.buffer(3)])), 7) * win
    out = out * (1 - vil[..., None] * 0.3) + np.array([196, 182, 146], np.float32) * (vil[..., None] * 0.3)
    if D.get("hollows"):
        ho = gaussian_filter(mask(unary_union([gpoly(h) for h in D["hollows"]])), 16) * win
        out = out * (1 - ho[..., None] * 0.28) + np.array([168, 158, 118], np.float32) * (ho[..., None] * 0.28)
    if D.get("rises"):
        ri = gaussian_filter(mask(unary_union([gpoly(h) for h in D["rises"]])), 14) * win
        out = out * (1 - ri[..., None] * 0.22) + np.array([208, 194, 154], np.float32) * (ri[..., None] * 0.22)
    img = img * (1 - win[..., None]) + out * win[..., None]
    return np.clip(img, 0, 255).astype(np.uint8)

# ---- значки (пиксельные, для карты и легенды) ----
def glyph_drum(ax, x, y, s=1.0, z=32):
    for dx in (-7, 7):
        for dy in (-9, 9):
            ax.add_patch(Rectangle((x + dx * s - 1.8 * s, y + dy * s - 1.8 * s), 3.6 * s, 3.6 * s, fc="#5a4630", ec="#1e140a", lw=0.8, zorder=z))
    ax.plot([x - 7 * s, x + 7 * s], [y + 9 * s, y + 9 * s], color="#3a2a18", lw=1.6 * s, zorder=z + 0.05)
    ax.plot([x - 7 * s, x + 7 * s], [y - 9 * s, y - 9 * s], color="#3a2a18", lw=1.6 * s, zorder=z + 0.05)
    ax.add_patch(Rectangle((x - 4.2 * s, y - 7.6 * s), 8.4 * s, 15.2 * s, fc="#8a6e4a", ec="#1e140a", lw=1.1, zorder=z + 0.1))
    for k in np.linspace(-5.6, 5.6, 5):
        ax.plot([x - 4.2 * s, x + 4.2 * s], [y + k * s, y + k * s], color="#3a2a18", lw=0.9 * s, zorder=z + 0.15)
    ax.plot([x - 2.2 * s, x - 2.2 * s], [y - 7.6 * s, y + 7.6 * s], color="#c8b48a", lw=0.8 * s, zorder=z + 0.16, alpha=0.7)

def glyph_cache(ax, x, y, s=1.0, z=32):
    ax.add_patch(Ellipse((x, y), 11 * s, 7 * s, angle=20, fc="#3a3228", ec="#1a140e", lw=0.9, zorder=z))
    ax.add_patch(Ellipse((x - 0.5 * s, y + 0.4 * s), 6.5 * s, 3.2 * s, angle=20, fc="#14100c", ec="none", zorder=z + 0.05))
    th = np.linspace(math.pi, 2.1 * math.pi, 12)
    ax.plot(x + 3.2 * s + np.cos(th) * 2.4 * s, y + 2.0 * s + np.sin(th) * 2.4 * s, color="#c8b48a", lw=1.5 * s, zorder=z + 0.1)
    ax.plot([x + 5.6 * s, x + 5.6 * s], [y + 2.0 * s, y + 7.5 * s], color="#c8b48a", lw=1.5 * s, zorder=z + 0.1)

def glyph_cliff(ax, x, y, s=1.0, z=32):
    xs = np.linspace(x - 12 * s, x + 6 * s, 9)
    ys = y + 5 * s + np.sin((xs - x) / (6 * s)) * 1.2 * s
    ax.plot(xs, ys, color="#2e2820", lw=2.0, zorder=z + 0.1)
    for i, (px_, py_) in enumerate(zip(xs, ys)):
        L = (9 if i % 2 == 0 else 6) * s
        ax.plot([px_, px_ - 0.8 * s], [py_, py_ - L], color="#4a4236", lw=1.6 * s if i % 2 == 0 else 1.0 * s, zorder=z)

ROOF_COL = {"shelter": ["#7e6248"]}

def draw_wood_cage(ax, g, ang, smashed=False, z=7.1):
    """Деревянная клеть сверху: рама, настил, стойки по углам."""
    poly_patch(ax, affinity.translate(g, 1.2 if not smashed else 0.7, -1.6 if not smashed else -0.7),
               fc="#241e1a", ec="none", alpha=0.32, zorder=z - 0.2)
    c1 = matplotlib.colors.to_rgb("#8a6e4c" if not smashed else "#6e5a44")
    poly_patch(ax, g, fc=c1, ec="#1e1610", lw=1.5, zorder=z)
    inner = g.buffer(-0.45)
    if not inner.is_empty:
        poly_patch(ax, inner, fc="#5c4a36" if not smashed else "#4a3c2e", ec="none", zorder=z + 0.05)
        # доски настила
        c = g.centroid; a = math.radians(ang); ux, uy = math.cos(a), math.sin(a)
        minx, miny, maxx, maxy = g.bounds
        L = max(maxx - minx, maxy - miny)
        for k in (-1.0, -0.5, 0.0, 0.5, 1.0):
            if smashed and k in (-0.5, 0.5):
                continue
            ln = LineString([(c.x + ux * k * 0.9 - uy * L, c.y + uy * k * 0.9 + ux * L),
                             (c.x + ux * k * 0.9 + uy * L, c.y + uy * k * 0.9 - ux * L)]).intersection(inner)
            if not ln.is_empty:
                for q in ([ln] if ln.geom_type == "LineString" else list(getattr(ln, "geoms", []))):
                    if q.geom_type != "LineString" or q.length < 0.4: continue
                    ax.plot(*zip(*PP(list(q.coords))), color="#2a2218", lw=0.8, zorder=z + 0.08, alpha=0.85)
        # проём-дверь с одной стороны
        if not smashed:
            door = g.buffer(-0.15).exterior
    # угловые стойки
    corners = list(g.exterior.coords)[:-1]
    # взять 4 наиболее «угловых» — первые 4 если прямоугольник
    for (x, y) in corners[:4]:
        cx, cy = P(x, y)
        ax.add_patch(Rectangle((cx - 0.28 * S, cy - 0.28 * S), 0.56 * S, 0.56 * S,
                               fc="#3a2a1c", ec="#140e0a", lw=0.7, zorder=z + 0.15))
    if smashed:
        # трещина
        c = g.centroid
        ax.plot(*zip(*PP([(c.x - 1.1, c.y + 0.4), (c.x + 0.3, c.y - 0.2), (c.x + 1.2, c.y + 0.8)])),
                color="#1a120c", lw=1.2, zorder=z + 0.12)

def draw_block(ax, x, y, r, z=3.5):
    cx, cy = P(x, y); R = r * S
    ax.add_patch(Ellipse((cx + 0.35 * S, cy - 0.35 * S), 2.1 * R, 1.7 * R, fc="#241e1a", ec="none", alpha=0.3, zorder=z - 0.05))
    ax.add_patch(Circle((cx, cy), R, fc="#6a5a44", ec="#1e1610", lw=1.2, zorder=z))
    ax.add_patch(Circle((cx, cy), R * 0.62, fc="#2a2420", ec="#1a140e", lw=0.8, zorder=z + 0.05))
    ax.add_patch(Circle((cx, cy), R * 0.22, fc="#c4b08a", ec="#3a2a18", lw=0.7, zorder=z + 0.1))
    ax.plot([cx - R * 0.85, cx + R * 0.85], [cy, cy], color="#3a2a18", lw=1.0, zorder=z + 0.12)

def render(do_audit=False):
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    ax.imshow(raster_base(), origin="upper", extent=(0, W, 0, H), zorder=0, interpolation="bilinear")
    rr = random.Random(5)
    title = D["meta"]["title"]; sub = D["meta"]["subtitle"]

    # ---- стена обрыва (№5): штрихи от кромки вниз, трещины, кромка и подножие ----
    r1 = random.Random(71)
    yy = YM1 + 4
    while yy > YM0 - 4:
        tx, fx = top_x(yy), foot_x(yy)
        wdt = tx - fx
        major = r1.random() < 0.5
        L = wdt * (r1.uniform(0.55, 0.95) if major else r1.uniform(0.25, 0.55))
        hw = (0.42 if major else 0.25)
        tip = (tx - L, yy + r1.uniform(-0.8, 0.8))
        ax.add_patch(MPoly(PP([(tx - 0.2, yy + hw), tip, (tx - 0.2, yy - hw)]), closed=True, fc="#3a3226", ec="none",
                           alpha=0.78, zorder=1.7))
        yy -= r1.uniform(1.1, 1.7)
    for k in range(26):
        y0 = r1.uniform(YM0, YM1); f0 = r1.uniform(0.2, 0.7)
        x0 = foot_x(y0) + f0 * (top_x(y0) - foot_x(y0))
        pts = [(x0, y0)]
        for _ in range(4):
            x0 += r1.uniform(-3.5, -1.0); y0 += r1.uniform(-2.5, 2.5); pts.append((x0, y0))
        pts = [(min(max(x, foot_x(y) + 0.5), top_x(y) - 0.5), y) for x, y in pts]
        ax.plot(*zip(*PP(pts)), color="#2e281e", lw=0.8, alpha=0.6, zorder=1.71)
    ax.plot(*zip(*PP(D["foot_line"])), color="#4a4234", lw=1.6, alpha=0.9, zorder=1.72)
    tl = LineString(D["top_line"])
    o = tl.parallel_offset(1.3, "right", join_style=1)   # светлый край плато (восточнее)
    for q in ([o] if o.geom_type == "LineString" else list(getattr(o, "geoms", []))):
        ax.plot(*zip(*PP(list(q.coords))), color="#ddd2b0", lw=1.3, alpha=0.7, zorder=1.73)
    ax.plot(*zip(*PP(D["top_line"])), color="#2a2218", lw=2.8, zorder=1.74)

    # ---- ветреный карниз (№12): уступ у кромки, гнёзда, струи ветра ----
    poly_patch(ax, ledge_g, fc="#a69c86", ec="#2e281e", lw=1.1, zorder=1.78)
    for (x, y) in D["nests"]:
        cx, cy = P(x, y)
        ax.add_patch(Circle((cx, cy), 0.9 * S, fc="#8a7452", ec="#3a2a16", lw=0.8, zorder=1.8))
        ax.add_patch(Circle((cx, cy), 0.45 * S, fc="#e8e0cc", ec="none", zorder=1.81))
    for w in D["wind"]:
        sm = smooth(w, 4)
        ax.plot(*zip(*PP(sm)), color="#f4eedc", lw=1.6, alpha=0.85, zorder=1.95, solid_capstyle="round")
        ax.plot(*zip(*PP(sm[-4:])), color="#7a7058", lw=0.8, alpha=0.6, zorder=1.96)

    # ---- осыпь: камни в конусах у подножия ----
    for i, sc in enumerate(D["scree"]):
        g = gpoly(sc); minx, miny, maxx, maxy = g.bounds; r2 = random.Random(300 + i)
        ax.plot(*zip(*PP(list(g.exterior.coords))), color="#7a7262", lw=0.8, alpha=0.5, zorder=1.75, ls=(0, (3, 3)))
        for _ in range(int(g.area * 0.9)):
            x, y = r2.uniform(minx, maxx), r2.uniform(miny, maxy)
            if not g.contains(Point(x, y)): continue
            # крупнее у подножия
            k = max(0.0, 1 - (foot_x(y) - x) / 12.0)
            stone_poly(ax, *P(x, y), (0.35 + 0.7 * k * r2.random()) * S, r2.choice(["#a49a88", "#948a78", "#b2a896"]),
                       ec="#3a342c", lw=0.4, z=1.76, seed=int(x * 13 + y * 7))

    # ---- пригорки и низина на юго-западе (без новых номеров) ----
    for h in D.get("hollows") or []:
        g = gpoly(h)
        ax.plot(*zip(*PP(list(g.exterior.coords))), color="#6e6248", lw=0.9, alpha=0.5, zorder=1.82, ls=(0, (5, 4)))
    for kr in D.get("rises") or []:
        g = gpoly(kr)
        inner = g.buffer(-4)
        if not inner.is_empty:
            ig = max(as_polys(inner), key=lambda q: q.area)
            ax.plot(*zip(*PP(list(ig.exterior.coords))), color="#8a7650", lw=0.8, alpha=0.4, zorder=1.83)
        c = g.centroid
        for d in np.arange(0, g.exterior.length, 4.2):
            q = g.exterior.interpolate(d)
            dx, dy = c.x - q.x, c.y - q.y; L = math.hypot(dx, dy) or 1
            if tract_g.distance(q) < 3: continue
            a0 = P(q.x, q.y); a1 = P(q.x + dx / L * 2.2, q.y + dy / L * 2.2)
            ax.plot([a0[0], a1[0]], [a0[1], a1[1]], color="#8a7650", lw=0.7, alpha=0.4, zorder=1.84)

    # ---- трава (редко), куртины кустов, валуны ----
    occ = unary_union([tract_g, lane_g, deck_g.buffer(2), yard_g, cist_g.buffer(2), wall_g, scree_u, up_g.buffer(2),
                       LineString(D["trail"]).buffer(1.5), ledge_g])
    r3 = random.Random(9)
    for _ in range(620):
        x, y = r3.uniform(XM0, XM1), r3.uniform(YM0, YM1)
        p = Point(x, y)
        if p.distance(occ) < 2.5: continue
        on_pl = plat_g.contains(p)
        if on_pl and r3.random() < 0.45: continue
        cx, cy = P(x, y)
        col = r3.choice(["#8a8a62", "#9a9468", "#8e8a6c"] if on_pl else ["#8e8c58", "#9a945e", "#7e8250", "#a69a62"])
        for k in (-1, 0, 1):
            ax.plot([cx, cx + k * 2.6], [cy, cy + 5 + r3.uniform(0, 2.5)], color=col, lw=0.8, zorder=1.9, alpha=0.75)
    # чуть гуще трава на юго-западе
    for _ in range(260):
        x, y = r3.uniform(XM0 + 2, 168), r3.uniform(YM0 + 2, -12)
        p = Point(x, y)
        if p.distance(occ) < 2.5 or p.distance(tract_g) < 4: continue
        cx, cy = P(x, y)
        col = r3.choice(["#8e8c58", "#9a945e", "#7e8250", "#a69a62"])
        for k in (-1, 0, 1):
            ax.plot([cx, cx + k * 2.6], [cy, cy + 5 + r3.uniform(0, 2.5)], color=col, lw=0.8, zorder=1.9, alpha=0.8)
    for t in D.get("thorn") or []:
        poly_patch(ax, t, fc="#8a8258", ec="none", alpha=0.32, zorder=2.0)
    for i, (x, y, r) in enumerate(D["clumps"]):
        cx, cy = P(x, y); R = r * S
        ax.add_patch(Circle((cx + R * 0.25, cy - R * 0.25), R, fc="#2c2a1c", ec="none", alpha=0.22, zorder=2.02))
        ax.add_patch(Circle((cx, cy), R, fc=["#6e6a3e", "#66623a", "#787244"][i % 3], ec="#34321c", lw=0.7, zorder=2.05))
        ax.add_patch(Circle((cx - R * 0.3, cy + R * 0.3), R * 0.4, fc="#8a8458", ec="none", alpha=0.55, zorder=2.06))
        for k in range(6):
            a = k * math.pi / 3 + x * 0.1
            ax.plot([cx + math.cos(a) * R * 0.8, cx + math.cos(a) * R * 1.35],
                    [cy + math.sin(a) * R * 0.8, cy + math.sin(a) * R * 1.35],
                    color="#34321c", lw=0.7, zorder=2.07)
    for i, (x, y, r) in enumerate(D["boulders"]):
        cx, cy = P(x, y); R = r * S
        ax.add_patch(Ellipse((cx + R * 0.25, cy - R * 0.3), R * 2.0, R * 1.4, fc="#3a3326", ec="none", alpha=0.3, zorder=2.14))
        stone_poly(ax, cx, cy, R, "#9c8f78", ec="#3a342c", lw=0.8, z=2.15, seed=200 + i)

    # ---- двор укрытия, тропки ----
    ax.plot(*zip(*PP(list(yard_g.exterior.coords))), color="#8a7650", lw=0.9, alpha=0.45, zorder=2.4, ls=(0, (4, 3)))
    for pth in D["paths"]:
        sm = smooth(pth, 6)
        ax.plot(*zip(*PP(sm)), color="#a08a64", lw=2.4, zorder=2.7, alpha=0.75, solid_capstyle="round")
        ax.plot(*zip(*PP(sm)), color="#cdb98e", lw=1.0, zorder=2.71, alpha=0.8, ls=(0, (5, 3)))
    sm = smooth(D["up_path"], 4)
    ax.plot(*zip(*PP(sm)), color="#a09070", lw=2.0, zorder=2.7, alpha=0.6, ls=(0, (6, 4)))

    # старая колея на юго-западе (затухает, не дорога)
    for rut in D.get("old_ruts") or []:
        pts = list(rut)
        n = max(1, len(pts) - 1)
        for i in range(0, n, max(1, n // 12)):
            j = min(n, i + max(3, n // 12))
            chunk = pts[i:j + 1]
            t = i / n
            ax.plot(*zip(*PP(chunk)), color="#6a5438", lw=1.6, zorder=2.64,
                    alpha=0.7 * (1 - t) ** 1.1, solid_capstyle="round", ls=(0, (5, 3)))

    # ---- тракт (№9) и подъезд к площадке ----
    tp = smooth(D["tract"]["pts"], 4); tw = D["tract"]["w"]
    lp = smooth(D["lane"]["pts"], 4); lw_ = D["lane"]["w"]
    ax.plot(*zip(*PP(tp)), color="#8a7454", lw=(tw + 1.2) * S, zorder=2.86, solid_capstyle="butt", solid_joinstyle="round")
    ax.plot(*zip(*PP(lp)), color="#8a7454", lw=(lw_ + 1.0) * S, zorder=2.86, solid_capstyle="round", solid_joinstyle="round")
    ax.plot(*zip(*PP(tp)), color="#d8c69c", lw=tw * S, zorder=2.91, solid_capstyle="butt", solid_joinstyle="round")
    ax.plot(*zip(*PP(lp)), color="#d8c69c", lw=lw_ * S, zorder=2.905, solid_capstyle="round", solid_joinstyle="round")
    tln = LineString(tp)
    for off in (-1.4, 1.4):
        o = tln.parallel_offset(off, "left", join_style=1)
        for q in ([o] if o.geom_type == "LineString" else list(getattr(o, "geoms", []))):
            ax.plot(*zip(*PP(list(q.coords))), color="#b49e74", lw=1.0, zorder=2.92, alpha=0.8)
    for rut in D["ruts"]:
        ax.plot(*zip(*PP(smooth(rut, 4))), color="#7a6444", lw=1.3, alpha=0.7, zorder=2.93)

    # ---- свежие следы (№10): отпечатки, кострище, тайники ----
    for (x, y, a) in D["steps"]:
        cx, cy = P(x, y)
        ax.add_patch(Ellipse((cx, cy), 0.55 * S, 0.28 * S, angle=a, fc="#5a4630", ec="none", alpha=0.75, zorder=2.95))
    cfx, cfy = P(*D["campfire"])
    for k in range(7):
        a = 2 * math.pi * k / 7
        stone_poly(ax, cfx + math.cos(a) * 1.3 * S, cfy + math.sin(a) * 1.3 * S, 0.45 * S, "#958a76", z=2.96, seed=900 + k)
    ax.add_patch(Circle((cfx, cfy), 0.75 * S, fc="#3a3430", ec="none", zorder=2.97))
    for c in D["caches"]:
        glyph_cache(ax, *P(*c["c"]), s=1.25, z=3.3)

    # ---- нижняя площадка (№1): каменная палуба, барабан, стойки ----
    poly_patch(ax, affinity.translate(deck_g, 0.9, -0.9), fc="#241e1a", ec="none", alpha=0.3, zorder=2.98)
    poly_patch(ax, deck_g, fc="#aea290", ec="#2e2a24", lw=1.4, zorder=3.0)
    cs = list(deck_g.exterior.coords)
    for t in np.linspace(0.2, 0.8, 4):
        a_ = (cs[0][0] + (cs[1][0] - cs[0][0]) * t, cs[0][1] + (cs[1][1] - cs[0][1]) * t)
        b_ = (cs[3][0] + (cs[2][0] - cs[3][0]) * t, cs[3][1] + (cs[2][1] - cs[3][1]) * t)
        ax.plot(*zip(*PP([a_, b_])), color="#7a7060", lw=0.8, zorder=3.01)
    for t in (0.33, 0.66):
        a_ = (cs[0][0] + (cs[3][0] - cs[0][0]) * t, cs[0][1] + (cs[3][1] - cs[0][1]) * t)
        b_ = (cs[1][0] + (cs[2][0] - cs[1][0]) * t, cs[1][1] + (cs[2][1] - cs[1][1]) * t)
        ax.plot(*zip(*PP([a_, b_])), color="#7a7060", lw=0.8, zorder=3.01)
    # рама ворота
    wf = gpoly(D["winch_frame"])
    poly_patch(ax, affinity.translate(wf, 0.6, -0.6), fc="#241e1a", ec="none", alpha=0.3, zorder=3.2)
    poly_patch(ax, wf, fc="none", ec="#3a2a18", lw=2.4, zorder=3.35)
    inner_f = wf.buffer(-0.45)
    if not inner_f.is_empty:
        ax.plot(*zip(*PP(list(inner_f.exterior.coords))), color="#5a4630", lw=1.0, zorder=3.36)
    # барабан: ось почти С–Ю, вид сверху — вытянутый овал с обручами
    dcx, dcy = D["drum"]["c"]; dr = D["drum"]["r"]
    ang_d = D["drum"].get("ang", -3.0) + 90
    cx, cy = P(dcx, dcy)
    ax.add_patch(Ellipse((cx + 0.4 * S, cy - 0.4 * S), 2.2 * dr * S, 5.4 * dr * S, angle=ang_d,
                         fc="#241e1a", ec="none", alpha=0.3, zorder=3.38))
    ax.add_patch(Ellipse((cx, cy), 2.0 * dr * S, 5.0 * dr * S, angle=ang_d, fc="#8a6e4a", ec="#1e140a", lw=1.2, zorder=3.4))
    # обручи
    a = math.radians(ang_d); ux, uy = math.cos(a), math.sin(a); vx, vy = -uy, ux
    for k in (-1.4, -0.45, 0.45, 1.4):
        p0 = (dcx + ux * k * dr - vx * dr * 1.05, dcy + uy * k * dr - vy * dr * 1.05)
        p1 = (dcx + ux * k * dr + vx * dr * 1.05, dcy + uy * k * dr + vy * dr * 1.05)
        ax.plot(*zip(*PP([p0, p1])), color="#3a2a18", lw=1.3, zorder=3.42)
    # блик вдоль оси
    ax.plot(*zip(*PP([(dcx - vx * dr * 0.45 - ux * 1.8 * dr, dcy - vy * dr * 0.45 - uy * 1.8 * dr),
                      (dcx - vx * dr * 0.45 + ux * 1.8 * dr, dcy - vy * dr * 0.45 + uy * 1.8 * dr)])),
            color="#c8b48a", lw=1.0, zorder=3.43, alpha=0.7)
    # рукояти ворота
    for h in D.get("handles") or []:
        ax.plot(*zip(*PP(h)), color="#2a1c10", lw=2.2, zorder=3.44, solid_capstyle="round")
        ex, ey = P(*h[-1])
        ax.add_patch(Circle((ex, ey), 0.45 * S, fc="#5a4630", ec="#1e140a", lw=0.8, zorder=3.45))
    # сход каната с барабана
    ax.plot(*zip(*PP([(dcx + vx * dr * 0.95, dcy + vy * dr * 0.95), tuple(D["cables"]["a"][0])])),
            color="#1a140e", lw=2.2, zorder=3.46, solid_capstyle="round")
    for (x, y) in D["posts"]:
        cx, cy = P(x, y)
        ax.add_patch(Rectangle((cx - 0.5 * S, cy - 0.5 * S), 1.0 * S, 1.0 * S, fc="#4a3826", ec="#1a120a", lw=0.9, zorder=3.47))

    # ---- упавшая клеть (№7) и обломки: та же деревянная клеть, смятая ----
    draw_wood_cage(ax, cagef_g, D.get("cage_fall_ang", -22), smashed=True, z=3.15)
    for i, (x, y) in enumerate(D["cage_debris"]):
        cx, cy = P(x, y)
        ax.add_patch(Rectangle((cx - 0.9 * S, cy - 0.22 * S), 1.8 * S, 0.44 * S, angle=i * 47,
                               fc="#8a6e4c", ec="#1e1810", lw=0.6, zorder=3.18))

    # ---- рваные канаты на земле (№6) ----
    for t in D["torn"]:
        ax.plot(*zip(*PP(t)), color="#2a221a", lw=2.0, zorder=3.2, solid_capstyle="round")
        ax.plot(*zip(*PP(t)), color="#8a7a62", lw=0.7, zorder=3.21, ls=(0, (2, 2)))
        ex, ey = P(*t[-1])
        for k in (-1, 0, 1):
            ax.plot([ex, ex + 4 + k], [ey, ey + k * 3], color="#2a221a", lw=0.8, zorder=3.2)

    # ---- тропа по стене (№8): серпантин поверх штрихов ----
    trs = D["trail"]
    ax.plot(*zip(*PP(trs)), color="#efe4c4", lw=4.2, zorder=3.22, alpha=0.9, solid_capstyle="round", solid_joinstyle="round")
    ax.plot(*zip(*PP(trs)), color="#6a5232", lw=1.8, zorder=3.23, ls=(0, (4, 2.5)), solid_capstyle="round")

    # ---- верхняя площадка (№3), стойки рамы ----
    poly_patch(ax, affinity.translate(up_g, 0.9, -0.9), fc="#241e1a", ec="none", alpha=0.3, zorder=3.0)
    poly_patch(ax, up_g, fc="#aea290", ec="#2e2a24", lw=1.4, zorder=3.02)
    for (x, y) in D["up_frame"]:
        cx, cy = P(x, y)
        ax.add_patch(Rectangle((cx - 0.55 * S, cy - 0.55 * S), 1.1 * S, 1.1 * S, fc="#4a3826", ec="#1a120a", lw=0.9, zorder=3.45))
    uf = D["up_frame"]
    ax.plot(*zip(*PP([uf[0], uf[1]])), color="#3a2a18", lw=2.2, zorder=3.44)
    ax.plot(*zip(*PP([uf[2], (uf[2][0] + 0.6, uf[2][1] + 3.0)])), color="#3a2a18", lw=2.2, zorder=3.44)   # сломанная перекладина
    # упоры на западном краю
    for st in D.get("stops") or []:
        g = gpoly(st)
        poly_patch(ax, affinity.translate(g, 0.4, -0.4), fc="#241e1a", ec="none", alpha=0.3, zorder=3.46)
        poly_patch(ax, g, fc="#6a5438", ec="#1e140a", lw=1.0, zorder=3.47)
    # блоки (шкивы) у кромки
    for b in D.get("blocks") or []:
        draw_block(ax, *b["c"], b["r"], z=3.5)

    # ---- укрытие проводника (№4), поленница, цистерна (№11) ----
    poly_patch(ax, affinity.translate(wood_g, 0.8, -0.8), fc="#241e1a", ec="none", alpha=0.35, zorder=5.7)
    poly_patch(ax, wood_g, fc="#9a7a52", ec="#3a2a18", lw=0.9, zorder=5.75)
    for i, (kind, g, ang) in enumerate(roof_gs):
        roof(ax, g, ang, ROOF_COL[kind][0], z=6.0, ridge=True)
    poly_patch(ax, affinity.translate(cist_g, 0.7, -0.7), fc="#241e1a", ec="none", alpha=0.3, zorder=3.04)
    poly_patch(ax, cist_g, fc="#8a8274", ec="#2e2a24", lw=1.2, zorder=3.05)
    poly_patch(ax, cist_g.buffer(-0.9), fc="#4e6462", ec="none", zorder=3.06)

    # ---- канаты Нити (№2): дуга провиса, тень на стене, целый ≠ рваный ----
    cb = D["cables"]
    def shadow_on_wall(pts, z=6.65):
        sh = [(x + 2.0, y - 2.2) for x, y in pts]
        ln = LineString(sh).intersection(wall_g)
        segs = [ln] if ln.geom_type == "LineString" else list(getattr(ln, "geoms", []))
        for q in segs:
            if q.geom_type != "LineString" or q.length < 2: continue
            ax.plot(*zip(*PP(list(q.coords))), color="#1c1610", lw=8.5, alpha=0.42, zorder=z,
                    solid_capstyle="round")
    shadow_on_wall(cb["a"])
    shadow_on_wall(cb["b_up"])
    # целый канат: ровная тёмная дуга и тонкий блик
    pts_a = PP(cb["a"])
    ax.plot(*zip(*pts_a), color="#efe6cc", lw=5.0, alpha=0.45, zorder=7.0, solid_capstyle="round")
    ax.plot(*zip(*pts_a), color="#1a140e", lw=2.8, zorder=7.05, solid_capstyle="round")
    # блик чуть севернее
    hl = [(x, y + 0.45) for x, y in cb["a"]]
    ax.plot(*zip(*PP(hl)), color="#c8b894", lw=1.0, alpha=0.7, zorder=7.06, solid_capstyle="round")
    # точка провиса
    if cb.get("sag_pt"):
        sx, sy = P(*cb["sag_pt"])
        ax.add_patch(Circle((sx, sy), 0.55 * S, fc="#2a2018", ec="#f0e6cc", lw=1.1, zorder=7.08))
    # рваный: ржавый, тоньше, лохматые концы, без блика
    for key in ("b_up", "b_low"):
        pts = PP(cb[key])
        ax.plot(*zip(*pts), color="#3a2418", lw=3.2, alpha=0.35, zorder=7.0, solid_capstyle="round")
        ax.plot(*zip(*pts), color="#5a3a28", lw=1.8, zorder=7.05, solid_capstyle="round")
        ex, ey = pts[-1]
        for k in (-2, -1, 0, 1, 2):
            ax.plot([ex, ex - 5 + k * 1.2], [ey, ey - 4 + k * 2.0], color="#5a3a28", lw=0.8, zorder=7.06,
                    solid_capstyle="round")
    # висящая деревянная клеть ниже линии каната
    if cb.get("hanger"):
        ax.plot(*zip(*PP(cb["hanger"])), color="#1a140e", lw=1.6, zorder=7.09, solid_capstyle="round")
    draw_wood_cage(ax, cageh_g, D.get("cage_hang_ang", -8), smashed=False, z=7.12)

    # ---------------- стрелки ----------------
    names = []
    for ar in D["arrows"]:
        tx, ty = P(*ar["at"])
        tx = min(max(tx, MAP_RECT[0] + 40), MAP_RECT[2] - 40); ty = min(max(ty, MAP_RECT[1] + 40), MAP_RECT[3] - 40)
        arrow_glyph(ax, tx, ty, ar["ang_math"])
        lab = ar["text"]; fpx = 24
        w_, h_ = measure(lab, F_B, fpx)
        lx, ly = P(*ar["label_at"])
        lx = min(max(lx, MAP_RECT[0] + w_ / 2 + 16), MAP_RECT[2] - w_ / 2 - 16)
        ly = min(max(ly, MAP_RECT[1] + h_ / 2 + 16), MAP_RECT[3] - h_ / 2 - 16)
        ax.text(lx, ly, lab, fontproperties=FP(F_B, fpx), color="#2a1608", ha="center", va="center", zorder=41,
                linespacing=1.08, path_effects=halo("#f3e8cc", 8))
        names.append(dict(text=lab, rect=text_box(lx, ly, lab, F_B, fpx, 4), leader=None, pad=(0, 0)))
        names.append(dict(text="стрелка " + ar["name"], rect=(tx - 34, ty - 34, tx + 34, ty + 34), leader=None, pad=(0, 0)))

    # ---------------- номера и короткие выноски ----------------
    icons, leaders = [], []
    for rec in D["places"]:
        n = rec["n"]; mx, my = rec["markers"][0]
        cx, cy = P(mx, my)
        if rec.get("anchor"):
            axm, aym = rec["anchor"]; d = math.hypot(axm - mx, aym - my)
            sx_, sy_ = mx + (axm - mx) * (R_NUM + 2) / S / d, my + (aym - my) * (R_NUM + 2) / S / d
            p0, p1 = P(sx_, sy_), P(axm, aym)
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="#1e1208", lw=1.6, zorder=49, solid_capstyle="round")
            ax.add_patch(Circle(p1, 2.6, fc="#1e1208", ec="none", zorder=49))
            leaders.append((n, LineString([(sx_, sy_), (axm, aym)])))
        ax.add_patch(Circle((cx, cy), R_NUM + 2, fc="#fbf3dc", ec="#1e1208", lw=2.0, zorder=50))
        ax.add_patch(Circle((cx, cy), R_NUM - 3, fc=COL, ec="none", zorder=50.5))
        ax.text(cx, cy - 1, str(n), fontproperties=FP(F_B, 24 if n >= 10 else 26), color="white", ha="center", va="center", zorder=51)
        icons.append(dict(id=f"n{n}", name=f"№{n} {rec['name']}", geom=Point(cx, cy).buffer(R_NUM + 2, 24), m=(mx, my), n=n))

    # все слои карты — строго по рамке окна
    clip = Rectangle((MAP_RECT[0], MAP_RECT[1]), MW, MH, transform=ax.transData)
    for art in list(ax.patches) + list(ax.lines) + list(ax.texts) + list(ax.collections) + list(ax.images):
        z = art.get_zorder()
        if z < 20 or 38 <= z <= 52:
            art.set_clip_path(clip)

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

    rr = 70
    rose_px = 40
    ring_outer = rr * 1.08
    PL_R = 28                                   # круглые плашки под буквами (как в Броде v5)
    letter_r = ring_outer + PL_R + 7
    rx = lx0 + 14 + PL_R + 10 + letter_r
    ry = ly0 + 14 + PL_R + 10 + letter_r
    sx0 = rx + letter_r + PL_R + 14
    sx1 = lx1 - 22
    sw = sx1 - sx0
    sh = 112
    sy0 = ry - 54
    inner = 22
    lab_w, _ = measure("100 м", F_B, 22)
    max_bar = sw - inner * 2 - lab_w * 0.55
    if 200 * S <= max_bar - 2:
        scale_m, labs_bar, nseg = 200, ["0", "50", "100", "150", "200 м"], 4
    elif 100 * S <= max_bar - 2:
        scale_m, labs_bar, nseg = 100, ["0", "25", "50", "75", "100 м"], 4
    else:
        scale_m, labs_bar, nseg = 50, ["0", "25", "50 м"], 2
    Lbar = scale_m * S
    # рамка линейки по длине шкалы, без пустого поля справа
    sx1 = min(sx1, sx0 + inner * 2 + Lbar + lab_w * 0.7 + 18)
    sw = sx1 - sx0

    _, sub_h = measure(sub, F_I, 24)
    ax.text((lx0 + lx1) / 2, ly1 - 42, title, fontproperties=FP(F_TITLE, 58),
            color="#2a1608", ha="center", va="center", zorder=23)
    ax.text((lx0 + lx1) / 2, ly1 - 42 - 34 - sub_h / 2, sub, fontproperties=FP(F_I, 23),
            color="#4a2c14", ha="center", va="center", zorder=23, linespacing=1.15)
    head_end = ly1 - 42 - 34 - sub_h - 8
    ax.plot([lx0 + 50, lx1 - 50], [head_end, head_end], color="#8a5a2a", lw=1.6, zorder=23)

    places_leg = [p for p in D["places"] if p.get("group") == "places"]
    farm_leg = [p for p in D["places"] if p.get("group") == "traces"]
    name_fpx = 26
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

    compass_top = ry + letter_r + 28
    SYM_H = 62
    ax.text((lx0 + lx1) / 2, head_end - 22, "Места", fontproperties=FP(F_TITLE, 36),
            color="#2a1608", ha="center", va="center", zorder=23)
    n_prows = max(1, (len(places_leg) + 1) // 2)
    n_frows = max(1, (len(farm_leg) + 1) // 2)
    y_top = head_end - 22
    title_h = 46
    gap_after_places, title_below_line = 34, 24
    div_space = gap_after_places + title_below_line + title_h
    y_bot = compass_top + 14 + SYM_H
    avail = (y_top - title_h - div_space) - y_bot
    one_col_places = len(places_leg) <= 4
    if one_col_places:
        n_prows = len(places_leg)
    rowh_p = min(avail * 0.42 / max(1, n_prows - 1), 50)
    rowh_f = min((avail - (n_prows - 1) * rowh_p) / max(1, n_frows - 1), 60)
    yplaces = y_top - title_h
    for ki, rec in enumerate(places_leg):
        n, name = rec["n"], rec["name"]
        lab = wrap_lab(name, F_R, name_fpx, maxw_col)
        kx = lx0 + 28 + (0 if one_col_places else (ki % 2) * col_w)
        ky = yplaces - (ki if one_col_places else ki // 2) * rowh_p
        draw_num_item(kx, ky, n, lab, r=20, fpx=name_fpx, n_fpx=24)
    last_p = yplaces - (n_prows - 1) * rowh_p
    ydiv = last_p - gap_after_places
    ax.plot([lx0 + 50, lx1 - 50], [ydiv, ydiv], color="#8a5a2a", lw=1.2, zorder=23)
    ax.text((lx0 + lx1) / 2, ydiv - title_below_line, "Следы", fontproperties=FP(F_TITLE, 34),
            color="#2a1608", ha="center", va="center", zorder=23)
    ycol = (ydiv - title_below_line) - title_h
    for ki, rec in enumerate(farm_leg):
        n, name = rec["n"], rec["name"]
        lab = wrap_lab(name, F_R, 25, maxw_col)
        kx = lx0 + 28 + (ki % 2) * col_w
        ky = ycol - (ki // 2) * rowh_f
        draw_num_item(kx, ky, n, lab, r=18, fpx=25, n_fpx=22)
    last_f = ycol - (n_frows - 1) * rowh_f

    last_f_gap = 32
    leg_bottom = last_f - last_f_gap
    sym_y = (leg_bottom + compass_top) / 2
    ax.plot([lx0 + 50, lx1 - 50], [leg_bottom - 2, leg_bottom - 2], color="#8a5a2a", lw=1.0, zorder=23)
    ax.text(lx0 + 36, sym_y, "Условные знаки", fontproperties=FP(F_TITLE, 24),
            color="#2a1608", ha="left", va="center", zorder=32)
    tw = measure("Условные знаки", F_TITLE, 24)[0]
    gx0 = lx0 + 36 + tw + 28
    gap_x = (lx1 - 40 - gx0) / 3.0
    labels_g = (("барабан", glyph_drum), ("тайник", glyph_cache), ("обрыв", glyph_cliff))
    for i, (lab, fn) in enumerate(labels_g):
        gx = gx0 + i * gap_x + 20
        fn(ax, gx, sym_y, s=1.75, z=32)
        ax.text(gx + 26, sym_y, lab, fontproperties=FP(F_R, 22),
                color="#24130a", ha="left", va="center", zorder=32)

    # compass — PT Serif Bold, all four letters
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
        lx = rx + math.cos(math.radians(a)) * letter_r
        ly = ry + math.sin(math.radians(a)) * letter_r
        ax.add_patch(Circle((lx, ly), PL_R, fc="#fbf2d6", ec=INK, lw=2.2, zorder=32.5))
        ax.add_patch(Circle((lx, ly), PL_R - 4.5, fc="none", ec="#8a5a2a", lw=1.0, zorder=32.6))
        ax.text(lx, ly - 1.5, tlab, fontproperties=FP(F_ROSE, 32), color="#2a1608",
                ha="center", va="center", zorder=33)

    ax.add_patch(FancyBboxPatch((sx0, sy0), sw, sh, boxstyle="round,pad=0,rounding_size=14",
                                fc="#f6ebcc", ec=INK, lw=2.6, zorder=30, alpha=.96))
    bx = sx0 + inner
    byy = sy0 + 58
    assert bx + Lbar + lab_w / 2 <= sx0 + sw - 8, (bx, Lbar, lab_w, sx0, sw)
    for i in range(nseg):
        ax.add_patch(Rectangle((bx + i * Lbar / nseg, byy - 8), Lbar / nseg, 16,
                               fc=INK if i % 2 == 0 else "#f8efd4", ec=INK, lw=1.8, zorder=31))
    for i, lab in enumerate(labs_bar):
        ax.text(bx + i * Lbar / nseg, byy + 26, lab, fontproperties=FP(F_B, 22),
                color="#24130a", ha="center", va="center", zorder=32)
    cap = "метры, север вверх"
    cap_w, _ = measure(cap, F_I, 20)
    cap_x = min(max(bx + Lbar / 2, sx0 + 10 + cap_w / 2), sx0 + sw - 10 - cap_w / 2)
    ax.text(cap_x, sy0 + 18, cap, fontproperties=FP(F_I, 20),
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


    # ---------------- аудит ----------------
    conf = OC.audit(icons, names, obstacles=[], frame_rect=MAP_RECT,
                    reserved=[("легенда", box(*LEG_RECT))])
    if last_f - 8 < compass_top + SYM_H:
        conf.append(dict(kind="легенда-на-знаки/розу", a="легенда", b="роза", area=0))
    for rec in places_leg + farm_leg:
        lab = wrap_lab(rec["name"], F_R, name_fpx if rec in places_leg else 25, maxw_col)
        if "\n" in lab:
            conf.append(dict(kind="подпись-в-две-строки", a=f"№{rec['n']}", b=rec["name"], area=0))

    from collections import Counter
    cnt = Counter(ic["n"] for ic in icons)
    NMAX = max(p["n"] for p in D["places"])
    for n in range(1, NMAX + 1):
        if cnt.get(n, 0) != 1:
            conf.append(dict(kind="номер-не-один-раз", a=f"№{n}", b=f"{cnt.get(n, 0)} раз", area=0))
    if sorted(cnt) != list(range(1, NMAX + 1)):
        conf.append(dict(kind="дыра-в-нумерации", a=str(sorted(cnt)), b="", area=0))
    ir = (R_NUM + 2) / S
    hit = unary_union([roof_u, wood_g, cist_g, drum_g, cageh_g, cagef_g, cache_u])
    SH_OFF = (1.3, -1.3)
    # постройки и их тени — не ближе 2 м к тракту (укрытие, поленница, цистерна — ещё и к подъезду)
    structs = [("укрытие", roof_gs[0][1], True), ("поленница", wood_g, True), ("цистерна", cist_g, True),
               ("нижняя площадка", deck_g, False), ("упавшая клеть", cagef_g, True), ("верхняя площадка", up_g, True)]
    for nm, g, with_lane in structs:
        both = unary_union([g, affinity.translate(g, *SH_OFF)])
        for rn, rg in (("тракт", tract_g), ("подъезд", lane_g)):
            if rn == "подъезд" and not with_lane: continue
            inter = both.intersection(rg).area
            gap = 0.0 if inter > 0.05 else both.distance(rg)
            if gap < 2.0:
                conf.append(dict(kind="постройка/тень-на-дороге", a=nm, b=f"{rn}: зазор {gap:.2f} м", area=round(inter, 2)))
        if nm in ("укрытие", "поленница", "цистерна", "нижняя площадка") and g.intersects(wall_g):
            conf.append(dict(kind="постройка-на-обрыве", a=nm, b="стена", area=round(g.intersection(wall_g).area, 2)))
    for ic in icons:
        disc = Point(*ic["m"]).buffer(ir)
        a1 = disc.intersection(hit).area
        if a1 > 0.15: conf.append(dict(kind="маркер-на-крыше/барабане/клети/цистерне/тайнике", a=ic["name"], b="объект", area=round(a1, 2)))
        a2 = disc.intersection(wall_g).area
        if a2 > 0.4: conf.append(dict(kind="маркер-на-обрыве", a=ic["name"], b="стена", area=round(a2, 2)))
        a3 = disc.intersection(ledge_g).area
        if a3 > 0.2: conf.append(dict(kind="маркер-на-карнизе", a=ic["name"], b="карниз", area=round(a3, 2)))
        if not map_box.buffer(-ir * 0.9).contains(Point(*ic["m"])):
            conf.append(dict(kind="маркер-у-рамки", a=ic["name"], b="рамка", area=0))
    for n, ln in leaders:
        core = LineString(list(ln.interpolate(0).coords) + list(ln.interpolate(max(0, ln.length - 1.0)).coords))
        if ln.length > 12: conf.append(dict(kind="длинная-выноска", a=f"№{n}", b=f"{ln.length:.1f} м", area=0))
        if core.length > 0.5 and core.intersects(roof_u.difference(Point(*ln.coords[-1]).buffer(1.2))):
            conf.append(dict(kind="выноска-через-крышу", a=f"№{n}", b="крыша", area=0))
    nconf = len(conf)
    txt = f"== карта Мёртвой Нити (v1): конфликтов {nconf} =="
    txt += f"\nокно {XM1 - XM0:.0f} × {YM1 - YM0:.1f} м, {S:.2f} px/м; номеров {len(icons)}; seed {D['meta']['seed']}"
    for c in conf:
        txt += f"\n- {c['kind']}: {c.get('a')} × {c.get('b')}  area={c.get('area')}"
    os.makedirs(os.path.join(HERE, "overlap-check"), exist_ok=True)
    if do_audit:
        open(os.path.join(HERE, "overlap-check", "report-city-mertvaya-nit.txt"), "w").write(txt + "\n")
    print(txt)
    out = os.path.join(HERE, "city-art"); os.makedirs(out, exist_ok=True)
    fn = os.path.join(out, "mertvaya-nit.png")
    fig.savefig(fn, dpi=100); plt.close(fig)
    im = Image.open(fn).convert("RGB")
    if im.size != (W, H): im = im.resize((W, H), Image.LANCZOS)
    im.save(fn); im.save(os.path.join(out, "mertvaya-nit-full.jpg"), quality=90)
    im.resize((2000, int(round(2000 * H / W))), Image.LANCZOS).save(os.path.join(out, "mertvaya-nit-preview.jpg"), quality=90)
    print(f"wrote {W}×{H}  S={S:.3f} px/m  conflicts={nconf}")
    return conf

if __name__ == "__main__":
    render(do_audit="--audit" in sys.argv)
