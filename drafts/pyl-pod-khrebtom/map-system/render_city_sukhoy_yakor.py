#!/usr/bin/env python3
"""Карта постоялого двора «Сухой Якорь», v3 (черновик кампании «Пыль под Хребтом», не канон).
Данные: cities/sukhoy-yakor-city.json (метры, x — восток, y — север; север вверху).
Выход: city-art/sukhoy-yakor.png (2825×1332), -full.jpg, -preview.jpg; overlap-check/report-city-sukhoy-yakor.txt
  python render_city_sukhoy_yakor.py [--audit]
Не меняет другие render_city_*.py, build_layout.py и layout.json.
"""
import json, math, os, sys, random
import numpy as np
import matplotlib
import matplotlib.colors
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MPoly, Circle, Rectangle, FancyBboxPatch, Ellipse, FancyArrow, PathPatch
from matplotlib.path import Path as MPath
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

D = json.load(open(os.path.join(HERE, "cities", "sukhoy-yakor-city.json")))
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

roof_gs = [(r["kind"], gpoly(r["poly"]), r["ang"]) for r in D["roofs"]]
roof_u = unary_union([g for _, g, _ in roof_gs]) if roof_gs else Polygon()
well = D["well"]
well_u = Point(*well["c"]).buffer(well["r"] + 0.6)
cist_g = gpoly(D["cistern"])
build_u = roof_u
plot_u = unary_union([gpoly(p["poly"]) for p in D["plots"]]) if D.get("plots") else Polygon()
tract_g = LineString(D["tract"]["pts"]).buffer(D["tract"]["w"] / 2)
garden_g = gpoly(D["garden"]["poly"]) if D.get("garden") else Polygon()
awning_g = gpoly(D["awning"]["poly"]) if D.get("awning") else Polygon()
land_g = map_box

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

def glyph_well(ax, x, y, s=1.0, z=32):
    ax.add_patch(Circle((x, y - 2 * s), 6.2 * s, fc="#8a8680", ec="#3a3834", lw=1.0, zorder=z))
    ax.add_patch(Circle((x, y - 2 * s), 3.2 * s, fc="#2a3034", ec="none", zorder=z + 0.1))
    ax.plot([x + 6.6 * s, x + 6.6 * s], [y - 6 * s, y + 10 * s], color="#3a2a16", lw=2.0 * s, zorder=z + 0.2, solid_capstyle="round")
    ax.plot([x + 6.6 * s, x - 2 * s], [y + 10 * s, y + 7 * s], color="#3a2a16", lw=1.6 * s, zorder=z + 0.2, solid_capstyle="round")

def glyph_anchor(ax, x, y, s=1.0, z=32):
    # столбик и якорь
    ax.plot([x, x], [y - 8 * s, y + 8 * s], color="#3a2a16", lw=1.8 * s, zorder=z, solid_capstyle="round")
    ax.add_patch(Ellipse((x, y + 2 * s), 3.2 * s, 2.4 * s, fc="none", ec="#3a2a16", lw=1.5 * s, zorder=z + 0.1))
    ax.plot([x - 5 * s, x + 5 * s], [y - 1 * s, y - 1 * s], color="#3a2a16", lw=1.5 * s, zorder=z + 0.1)
    # рога
    for sg in (-1, 1):
        ax.plot([x, x + sg * 4.2 * s], [y - 1 * s, y - 5.5 * s], color="#3a2a16", lw=1.6 * s, zorder=z + 0.1, solid_capstyle="round")
        ax.plot([x + sg * 4.2 * s, x + sg * 2.2 * s], [y - 5.5 * s, y - 5.5 * s], color="#3a2a16", lw=1.6 * s, zorder=z + 0.1)

def glyph_bush(ax, x, y, s=1.0, z=32):
    ax.add_patch(Circle((x, y), 5.5 * s, fc="#6e6a3e", ec="#34321c", lw=0.9, zorder=z))
    for k in range(8):
        a = k * math.pi / 4
        ax.plot([x + math.cos(a) * 4.5 * s, x + math.cos(a) * 8.2 * s], [y + math.sin(a) * 4.5 * s, y + math.sin(a) * 8.2 * s],
                color="#34321c", lw=1.0, zorder=z + 0.1)

def roof(ax, g, ang, base, z=6.0, ridge=True, sh=(1.3, -1.3)):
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
        ln = LineString([(c.x - ux * L, c.y - uy * L), (c.x + ux * L, c.y + uy * L)]).intersection(g.buffer(-0.8))
        if not ln.is_empty and ln.geom_type == "LineString":
            ax.plot(*zip(*PP(list(ln.coords))), color="#2a1c10", lw=1.3, zorder=z + 0.06)

def draw_wagon(ax, cx, cy, ang, body, z=3.35):
    """Вид сверху: кузов, колёса сбоку, дышло. Цвета приглушённые."""
    w, l = body
    a = math.radians(ang)
    ux, uy = math.cos(a), math.sin(a)
    vx, vy = -uy, ux
    def wr(sx, sy, hw, hl):
        pts = []
        for s1, s2 in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            pts.append((cx + ux * (sx + s1 * hl) + vx * (sy + s2 * hw),
                        cy + uy * (sx + s1 * hl) + vy * (sy + s2 * hw)))
        return pts
    # тень
    sh = wr(0.35, -0.35, w / 2, l / 2)
    ax.add_patch(MPoly(PP(sh), closed=True, fc="#3a3224", ec="none", alpha=0.28, zorder=z - 0.05))
    # кузов
    body_pts = wr(0, 0, w / 2, l / 2)
    ax.add_patch(MPoly(PP(body_pts), closed=True, fc="#8a6a44", ec="#3a2a16", lw=1.15, zorder=z))
    # доски настила
    for k in (-0.55, 0, 0.55):
        p0 = (cx + ux * (-l / 2 + 0.25) + vx * k, cy + uy * (-l / 2 + 0.25) + vy * k)
        p1 = (cx + ux * (l / 2 - 0.25) + vx * k, cy + uy * (l / 2 - 0.25) + vy * k)
        ax.plot(*zip(*PP([p0, p1])), color="#6a4e2e", lw=0.7, zorder=z + 0.02)
    # колёса сбоку кузова
    for su in (-l * 0.28, l * 0.28):
        for sv in (-w / 2 - 0.18, w / 2 + 0.18):
            wx, wy = cx + ux * su + vx * sv, cy + uy * su + vy * sv
            px, py = P(wx, wy)
            ax.add_patch(Ellipse((px, py), 0.85 * S, 0.85 * S, fc="#3a2a16", ec="#1a120c", lw=0.5, zorder=z + 0.04))
            ax.add_patch(Ellipse((px, py), 0.28 * S, 0.28 * S, fc="#6a5a42", ec="none", zorder=z + 0.05))
    # дышло вперёд
    nose = (cx + ux * (l / 2), cy + uy * (l / 2))
    tip = (cx + ux * (l / 2 + 1.9), cy + uy * (l / 2 + 1.9))
    ax.plot(*zip(*PP([nose, tip])), color="#3a2a16", lw=1.6, zorder=z + 0.06, solid_capstyle="round")
    tx, ty = P(*tip)
    ax.add_patch(Circle((tx, ty), 1.3, fc="#3a2a16", ec="none", zorder=z + 0.07))

def draw_anchor(ax, x, y, sc, z=5.5):
    """якорь на вывеске, в пикселях"""
    ax.plot([x, x], [y + 5 * sc, y - 8 * sc], color="#2a1a0c", lw=1.6 * sc, zorder=z, solid_capstyle="round")
    ax.add_patch(Circle((x, y + 5 * sc), 1.7 * sc, fc="none", ec="#2a1a0c", lw=1.4 * sc, zorder=z))
    ax.plot([x - 4.2 * sc, x + 4.2 * sc], [y - 1.2 * sc, y - 1.2 * sc], color="#2a1a0c", lw=1.4 * sc, zorder=z)
    for sg in (-1, 1):
        ax.plot([x, x + sg * 5.0 * sc], [y - 1.2 * sc, y - 7.2 * sc], color="#2a1a0c", lw=1.5 * sc, zorder=z, solid_capstyle="round")
        ax.plot([x + sg * 5.0 * sc, x + sg * 2.4 * sc], [y - 7.2 * sc, y - 7.2 * sc], color="#2a1a0c", lw=1.5 * sc, zorder=z)

def raster_base():
    rs = np.random.RandomState(29)
    par = np.array([232, 218, 184], np.float32)
    n = gaussian_filter(rs.randn((H + 7) // 4, (W + 7) // 4), 6); n = np.kron(n, np.ones((4, 4)))[:H, :W]
    img = np.zeros((H, W, 3), np.float32) + par + (n * 46)[..., None] * np.array([1, .9, .7])
    def mask(g):
        mk = Image.new("L", (W, H), 0); d = ImageDraw.Draw(mk)
        for q in as_polys(g):
            d.polygon([(x, H - y) for x, y in PP(list(q.exterior.coords))], fill=255)
        return np.asarray(mk, np.float32) / 255.0
    win = mask(map_box)
    n1 = gaussian_filter(rs.randn(H, W), 42); n1 /= n1.std() + 1e-6
    n2 = gaussian_filter(rs.randn(H, W), 14); n2 /= n2.std() + 1e-6
    n3 = gaussian_filter(rs.randn(H, W), 3)
    # сухая пустошь: охра, пыль, бледная полынь — без салатового
    A = np.array([196, 180, 132], np.float32); B = np.array([178, 166, 124], np.float32); Cc = np.array([208, 190, 146], np.float32)
    tb = np.clip(0.5 + 0.35 * n1, 0, 1)[..., None]; tc = np.clip(0.5 + 0.3 * n2, 0, 1)[..., None]
    land = A * (1 - tb) + B * tb
    land = land * (1 - tc * 0.5) + Cc * (tc * 0.5)
    land += (n3 * 18)[..., None] * np.array([1, .95, .7])
    if D.get("hollows"):
        ho = gaussian_filter(mask(unary_union([gpoly(h) for h in D["hollows"]])), 16) * win
        land = land * (1 - ho[..., None] * 0.26) + np.array([168, 154, 114], np.float32) * (ho[..., None] * 0.26)
    if D.get("rises"):
        ri = gaussian_filter(mask(unary_union([gpoly(h) for h in D["rises"]])), 14) * win
        land = land * (1 - ri[..., None] * 0.2) + np.array([210, 196, 154], np.float32) * (ri[..., None] * 0.2)
    worn = gaussian_filter(mask(unary_union([plot_u.buffer(2), garden_g.buffer(1.5), tract_g.buffer(2)])), 6) * win
    land = land * (1 - worn[..., None] * 0.28) + np.array([198, 180, 136], np.float32) * (worn[..., None] * 0.28)
    img = img * (1 - win[..., None]) + land * win[..., None]
    return np.clip(img, 0, 255).astype(np.uint8)

ROOF_COL = {"house": ["#8a6a4c"], "annex": ["#9a8462"], "shed": ["#9a8462", "#8e7a5a"],
            "inn": ["#7c4c36"], "stable": ["#8e7458"]}

def render(do_audit=False):
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    ax.imshow(raster_base(), origin="upper", extent=(0, W, 0, H), zorder=0, interpolation="bilinear")
    rr = random.Random(11)
    title = D["meta"]["title"]; sub = D["meta"]["subtitle"]

    # рельеф
    for h in D.get("hollows") or []:
        g = gpoly(h)
        ax.plot(*zip(*PP(list(g.exterior.coords))), color="#6e6248", lw=0.9, alpha=0.45, zorder=1.82, ls=(0, (5, 4)))
    for kr in D.get("rises") or []:
        g = gpoly(kr)
        ax.plot(*zip(*PP(list(g.exterior.coords))), color="#8a7650", lw=1.0, alpha=0.55, zorder=1.83)
        inner = g.buffer(-3.5)
        if not inner.is_empty:
            ig = max(as_polys(inner), key=lambda q: q.area)
            ax.plot(*zip(*PP(list(ig.exterior.coords))), color="#8a7650", lw=0.8, alpha=0.4, zorder=1.83)
        c = g.centroid
        for d in np.arange(0, g.exterior.length, 4.2):
            q = g.exterior.interpolate(d)
            if tract_g.distance(q) < 3 or plot_u.distance(q) < 2: continue
            dx, dy = c.x - q.x, c.y - q.y; L = math.hypot(dx, dy) or 1
            a0, a1 = P(q.x, q.y), P(q.x + dx / L * 2.2, q.y + dy / L * 2.2)
            ax.plot([a0[0], a1[0]], [a0[1], a1[1]], color="#8a7650", lw=0.7, alpha=0.4, zorder=1.84)

    # сухая трава
    r3 = random.Random(9)
    block = unary_union([plot_u, tract_g, garden_g, roof_u, awning_g])
    for _ in range(480):
        x, y = r3.uniform(XM0, XM1), r3.uniform(YM0, YM1)
        p = Point(x, y)
        if not land_g.contains(p) or p.distance(block) < 2.5: continue
        cx, cy = P(x, y)
        col = r3.choice(["#8e8c58", "#9a945e", "#7e8250", "#a69a62", "#8a8a66"])
        for k in (-1, 0, 1):
            ax.plot([cx, cx + k * 2.6], [cy, cy + 5 + r3.uniform(0, 2.5)], color=col, lw=0.8, zorder=1.9, alpha=0.8)

    # куртины, кусты, деревья, валуны
    for t in D.get("thorn") or []:
        poly_patch(ax, t, fc="#9a9060", ec="none", alpha=0.28, zorder=2.0)
    for (x, y, r) in D.get("bushes") or []:
        cx, cy = P(x, y); R = r * S
        ax.add_patch(Circle((cx + R * 0.25, cy - R * 0.25), R, fc="#2c2a1c", ec="none", alpha=0.25, zorder=2.02))
        ax.add_patch(Circle((cx, cy), R, fc="#6e6a3e", ec="#34321c", lw=0.7, zorder=2.05))
        for k in range(6):
            a = k * math.pi / 3 + x
            ax.plot([cx + math.cos(a) * R * 0.8, cx + math.cos(a) * R * 1.35], [cy + math.sin(a) * R * 0.8, cy + math.sin(a) * R * 1.35],
                    color="#34321c", lw=0.7, zorder=2.06)
    for (x, y, r) in D.get("trees") or []:
        cx, cy = P(x, y); R = r * S
        ax.add_patch(Circle((cx + R * 0.28, cy - R * 0.28), R, fc="#2c2a1c", ec="none", alpha=0.32, zorder=2.1))
        ax.add_patch(Circle((cx, cy), R, fc=["#6c784c", "#61704a", "#748050"][int(abs(x)) % 3], ec="#3a3e26", lw=0.9, zorder=2.11))
        ax.add_patch(Circle((cx - R * 0.28, cy + R * 0.3), R * 0.45, fc="#8a9462", ec="none", alpha=0.6, zorder=2.12))
    for i, (x, y, r) in enumerate(D.get("boulders") or []):
        cx, cy = P(x, y); R = r * S
        ax.add_patch(Ellipse((cx + R * 0.25, cy - R * 0.3), R * 2.0, R * 1.4, fc="#3a3326", ec="none", alpha=0.3, zorder=2.14))
        stone_poly(ax, cx, cy, R, "#9c8f78", ec="#3a342c", lw=0.8, z=2.15, seed=200 + i)

    # огород
    if D.get("garden"):
        poly_patch(ax, garden_g, fc="#bcae84", ec="none", alpha=0.55, zorder=2.4)
        ax.plot(*zip(*PP(list(garden_g.exterior.coords))), color="#6e5638", lw=1.0, zorder=2.45)
        for d in np.arange(0, garden_g.exterior.length, 3.4):
            q = garden_g.exterior.interpolate(d); ax.add_patch(Circle(P(q.x, q.y), 1.3, fc="#4a3420", ec="none", zorder=2.46))
    for b in D.get("beds") or []:
        g = gpoly(b["poly"])
        poly_patch(ax, g, fc="#8c7c58", ec="#5a4a30", lw=0.6, zorder=2.6)
        a = math.radians(b["ang"]); ux, uy = math.cos(a), math.sin(a); c = g.centroid
        for k in np.linspace(-0.7, 0.7, 3):
            ln = LineString([(c.x + ux * k - uy * 6, c.y + uy * k + ux * 6), (c.x + ux * k + uy * 6, c.y + uy * k - ux * 6)]).intersection(g.buffer(-0.3))
            if not ln.is_empty and ln.geom_type == "LineString":
                ax.plot(*zip(*PP(list(ln.coords))), color="#6e6a44", lw=1.2, zorder=2.62)

    # двор для телег
    for p in D.get("plots") or []:
        g = gpoly(p["poly"])
        poly_patch(ax, g, fc="#c4b07a", ec="none", alpha=0.72, zorder=2.4)
        ax.plot(*zip(*PP(list(g.exterior.coords))), color="#5a4228", lw=1.6, zorder=2.45)
        for d in np.arange(0, g.exterior.length, 3.4):
            q = g.exterior.interpolate(d)
            if Point(*D["gate"]).distance(q) < 3.5: continue
            ax.add_patch(Circle(P(q.x, q.y), 1.35, fc="#4a3420", ec="none", zorder=2.46))
        # столбы и створки ворот (чуть приоткрыты внутрь двора)
        posts = D.get("gate_posts") or []
        for (x, y) in posts:
            ax.add_patch(Circle(P(x, y), 2.3, fc="#3a2a16", ec="#1a120c", lw=0.5, zorder=2.5))
        if len(posts) == 2:
            yc = g.centroid
            for (x, y) in posts:
                dx, dy = yc.x - x, yc.y - y
                L = math.hypot(dx, dy) or 1
                # створка ~2.4 м, повёрнута внутрь
                lx, ly = x + dx / L * 2.4, y + dy / L * 2.4
                ax.plot(*zip(*PP([(x, y), (lx, ly)])), color="#4a3420", lw=2.8, zorder=2.51, solid_capstyle="round")

    # канава вдоль тракта
    tl0 = LineString(D["tract"]["pts"])
    for side, off in (("left", D["tract"]["w"] / 2 + 1.7), ("right", D["tract"]["w"] / 2 + 1.7)):
        try:
            o = tl0.parallel_offset(off, side, join_style=1)
        except Exception:
            continue
        for q in ([o] if o.geom_type == "LineString" else list(getattr(o, "geoms", []))):
            if q.geom_type != "LineString" or q.length < 8: continue
            ax.plot(*zip(*PP(list(q.coords))), color="#8a7a58", lw=2.0, zorder=2.65, alpha=0.45, solid_capstyle="round")

    # свежие следы обоза
    for tr in D.get("tracks") or []:
        sm = LineString(smooth(tr, 6))
        for off in (-0.55, 0.55):
            try:
                o = sm.parallel_offset(off, "left", join_style=1)
            except Exception:
                continue
            segs = [o] if o.geom_type == "LineString" else list(getattr(o, "geoms", []))
            for q in segs:
                if q.geom_type != "LineString" or q.length < 1: continue
                ax.plot(*zip(*PP(list(q.coords))), color="#6a5438", lw=1.8, zorder=2.72, alpha=0.75, solid_capstyle="round")
        poly_patch(ax, sm.buffer(1.0, cap_style=2), fc="#b89a6a", ec="none", alpha=0.35, zorder=2.7)

    # тракт
    tp = smooth(D["tract"]["pts"], 4); tw = D["tract"]["w"]
    ax.plot(*zip(*PP(tp)), color="#8a7454", lw=(tw + 1.2) * S, zorder=2.86, solid_capstyle="butt", solid_joinstyle="round")
    ax.plot(*zip(*PP(tp)), color="#d8c69c", lw=tw * S, zorder=2.91, solid_capstyle="butt", solid_joinstyle="round")
    tl = LineString(tp)
    for off in (-1.4, 1.4):
        o = tl.parallel_offset(off, "left", join_style=1)
        for q in ([o] if o.geom_type == "LineString" else list(getattr(o, "geoms", []))):
            if q.geom_type != "LineString": continue
            ax.plot(*zip(*PP(list(q.coords))), color="#b49e74", lw=1.0, zorder=2.92, alpha=0.8)

    # навоз и помойка — яма с валиком и тёмным дном, не просто пятно
    if D.get("manure"):
        mg = gpoly(D["manure"])
        poly_patch(ax, mg.buffer(0.85), fc="#8a7a58", ec="none", alpha=0.8, zorder=2.78)
        poly_patch(ax, mg, fc="#4a3c28", ec="#2a2218", lw=1.0, zorder=2.8)
        inn = mg.buffer(-0.9)
        if not inn.is_empty:
            poly_patch(ax, inn, fc="#2a2218", ec="none", alpha=0.9, zorder=2.81)
        c = mg.centroid
        for k, off in enumerate(((-0.9, 0.5), (0.7, -0.4), (0.2, 0.9))):
            ax.add_patch(Ellipse(P(c.x + off[0], c.y + off[1]), 1.6 * S, 1.1 * S,
                                 angle=20 * k, fc="#3a3024", ec="none", alpha=0.8, zorder=2.82))
    if D.get("refuse"):
        rg_ = gpoly(D["refuse"])
        poly_patch(ax, rg_.buffer(0.5), fc="#7a7264", ec="none", alpha=0.7, zorder=2.78)
        poly_patch(ax, rg_, fc="#4a463c", ec="#2a261e", lw=0.8, zorder=2.8)
        inn = rg_.buffer(-0.55)
        if not inn.is_empty:
            poly_patch(ax, inn, fc="#2e2a24", ec="none", alpha=0.85, zorder=2.81)

    # погреб — деревянный люк с щелью и кольцом, не сруб и не серый ящик
    poly_patch(ax, affinity.translate(cist_g, 0.55, -0.55), fc="#241e1a", ec="none", alpha=0.35, zorder=3.0)
    poly_patch(ax, cist_g, fc="#7a5e3c", ec="#2a1c10", lw=1.35, zorder=3.05)
    mr = cist_g.minimum_rotated_rectangle
    coords = list(mr.exterior.coords)[:-1]
    if len(coords) >= 4:
        # короткая сторона — направление досок
        d01 = math.hypot(coords[1][0] - coords[0][0], coords[1][1] - coords[0][1])
        d12 = math.hypot(coords[2][0] - coords[1][0], coords[2][1] - coords[1][1])
        if d01 <= d12:
            a0, a1, b0, b1 = coords[0], coords[3], coords[1], coords[2]
        else:
            a0, a1, b0, b1 = coords[0], coords[1], coords[3], coords[2]
        for t in (0.18, 0.36, 0.52, 0.68, 0.84):
            p0 = (a0[0] + (a1[0] - a0[0]) * t, a0[1] + (a1[1] - a0[1]) * t)
            p1 = (b0[0] + (b1[0] - b0[0]) * t, b0[1] + (b1[1] - b0[1]) * t)
            ax.plot(*zip(*PP([p0, p1])), color="#4a3420", lw=1.0, zorder=3.06)
        # тёмная щель (чуть приоткрыт)
        t0, t1 = 0.42, 0.50
        s0 = (a0[0] + (a1[0] - a0[0]) * t0, a0[1] + (a1[1] - a0[1]) * t0)
        s1 = (a0[0] + (a1[0] - a0[0]) * t1, a0[1] + (a1[1] - a0[1]) * t1)
        s2 = (b0[0] + (b1[0] - b0[0]) * t1, b0[1] + (b1[1] - b0[1]) * t1)
        s3 = (b0[0] + (b1[0] - b0[0]) * t0, b0[1] + (b1[1] - b0[1]) * t0)
        ax.add_patch(MPoly(PP([s0, s1, s2, s3]), closed=True, fc="#1a1410", ec="none", zorder=3.07))
        # кольцо у края
        rx = a0[0] * 0.25 + a1[0] * 0.25 + b0[0] * 0.25 + b1[0] * 0.25
        ry = a0[1] * 0.25 + a1[1] * 0.25 + b0[1] * 0.25 + b1[1] * 0.25
        # ближе к одному краю
        rx, ry = (s0[0] + a0[0]) / 2, (s0[1] + a0[1]) / 2
        ax.add_patch(Circle(P(rx, ry), 2.0, fc="none", ec="#2a2016", lw=1.1, zorder=3.08))

    # поленница
    for wp in D.get("wood") or []:
        g = gpoly(wp)
        poly_patch(ax, affinity.translate(g, 0.8, -0.8), fc="#241e1a", ec="none", alpha=0.35, zorder=3.3)
        poly_patch(ax, g, fc="#9a7a52", ec="#3a2a18", lw=0.9, zorder=3.35)
        mr = list(g.exterior.coords)
        if len(mr) >= 4:
            for t in np.linspace(0.15, 0.85, 5):
                a_ = (mr[0][0] + (mr[1][0] - mr[0][0]) * t, mr[0][1] + (mr[1][1] - mr[0][1]) * t)
                b_ = (mr[3][0] + (mr[2][0] - mr[3][0]) * t, mr[3][1] + (mr[2][1] - mr[3][1]) * t)
                ax.plot(*zip(*PP([a_, b_])), color="#5a4228", lw=0.8, zorder=3.36)

    # водопой
    if D.get("trough"):
        poly_patch(ax, D["trough"], fc="#8a8070", ec="#3a3428", lw=0.9, zorder=3.2)
        poly_patch(ax, gpoly(D["trough"]).buffer(-0.35), fc="#5a7068", ec="none", zorder=3.21)

    # навес у входа — ткань/полог, без конька и без тени сруба
    if not awning_g.is_empty:
        poly_patch(ax, affinity.translate(awning_g, 0.4, -0.4), fc="#3a3224", ec="none", alpha=0.16, zorder=3.12)
        poly_patch(ax, awning_g, fc="#d8c07a", ec="#5a4024", lw=1.4, zorder=3.15)
        c = awning_g.centroid
        mr = awning_g.minimum_rotated_rectangle
        coords = list(mr.exterior.coords)[:-1]
        if len(coords) >= 4:
            # лёгкие складки, не конёк
            a = math.radians(D["awning"].get("ang") or 0)
            ux, uy = math.cos(a), math.sin(a); vx, vy = -uy, ux
            for k in (-1.2, 0, 1.2):
                p0 = (c.x + ux * k - vx * 2.0, c.y + uy * k - vy * 2.0)
                p1 = (c.x + ux * k, c.y + uy * k)
                p2 = (c.x + ux * k + vx * 2.0, c.y + uy * k + vy * 2.0)
                ln = LineString(smooth([p0, p1, p2], 5)).intersection(awning_g.buffer(-0.2))
                for q in ([ln] if ln.geom_type == "LineString" else list(getattr(ln, "geoms", []))):
                    if q.geom_type == "LineString" and q.length > 0.6:
                        ax.plot(*zip(*PP(list(q.coords))), color="#c4b48a", lw=0.8, zorder=3.16)
            for (px_, py_) in coords:
                ax.add_patch(Circle(P(px_, py_), 1.5, fc="#3a2a16", ec="none", zorder=3.18))
    for bn in D.get("benches") or []:
        x, y, ang = bn
        g = affinity.rotate(Polygon([
            (x - 1.6, y - 0.35), (x + 1.6, y - 0.35), (x + 1.6, y + 0.35), (x - 1.6, y + 0.35)
        ]), ang, origin=(x, y))
        poly_patch(ax, g, fc="#5a3c22", ec="#2a1c10", lw=0.8, zorder=3.19)

    # привязь
    tt = (D.get("camp") or {}).get("tethers") or []
    if len(tt) >= 2:
        ax.plot(*zip(*PP(tt)), color="#4a3420", lw=1.4, zorder=3.1)
        for (x, y) in tt:
            ax.add_patch(Circle(P(x, y), 2.0, fc="#3e2a16", ec="none", zorder=3.11))

    # телеги во дворе
    for w in D.get("wagons") or []:
        draw_wagon(ax, w["c"][0], w["c"][1], w["ang"], w.get("body") or [2.2, 4.6])

    # вывеска и указатели в v3 не рисуем

    # постройки: чистые срубы с одним коньком, ничего на крышах
    for i, (kind, g, ang) in enumerate(roof_gs):
        pal = ROOF_COL.get(kind, ["#8a6a4c"]); base = pal[i % len(pal)]
        z = 6.0 if kind not in ("annex", "shed") else 5.8
        roof(ax, g, ang, base, z=z, ridge=True)

    # колодец
    cx, cy = P(*well["c"]); glyph_well(ax, cx, cy + 2, s=1.2, z=6.5)

    # стрелки
    names = []
    for ar in D["arrows"]:
        tx, ty = P(*ar["at"])
        tx = min(max(tx, MAP_RECT[0] + 40), MAP_RECT[2] - 40); ty = min(max(ty, MAP_RECT[1] + 40), MAP_RECT[3] - 40)
        arrow_glyph(ax, tx, ty, ar["ang_math"])
        lx, ly = P(*ar["label_at"])
        lx = min(max(lx, MAP_RECT[0] + 50), MAP_RECT[2] - 50)
        ly = min(max(ly, MAP_RECT[1] + 36), MAP_RECT[3] - 36)
        lab = ar["text"]
        fpx = 22
        ax.text(lx, ly, lab, fontproperties=FP(F_B, fpx), color="#24130a", ha="center", va="center", zorder=41,
                linespacing=1.08, path_effects=halo("#f3e8cc", 8))
        names.append(dict(text=lab, rect=text_box(lx, ly, lab, F_B, fpx, 4), leader=None, pad=(0, 0)))
        names.append(dict(text="стрелка " + ar["name"], rect=(tx - 34, ty - 34, tx + 34, ty + 34), leader=None, pad=(0, 0)))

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

    clip = Rectangle((MAP_RECT[0], MAP_RECT[1]), MW, MH, transform=ax.transData)
    for art in list(ax.patches) + list(ax.lines) + list(ax.texts) + list(ax.collections) + list(ax.images):
        z = art.get_zorder()
        if z < 20 or 38 <= z <= 52:
            art.set_clip_path(clip)

    # ---------------- legend ----------------
    def wrap_lab(s, f, px, maxw):
        words, lines, cur = s.split(), [], ""
        for w_ in words:
            trial = (cur + " " + w_).strip()
            if measure(trial, f, px)[0] <= maxw or not cur:
                cur = trial
            else:
                lines.append(cur); cur = w_
        if cur: lines.append(cur)
        return "\n".join(lines)

    lx0 = M + MW + 44; lx1 = W - M; ly0 = M; ly1 = M + MH
    LEG_RECT = (lx0, ly0, lx1, ly1)
    ax.add_patch(FancyBboxPatch((lx0 + 10, ly0 - 10), lx1 - lx0, ly1 - ly0, boxstyle="round,pad=0,rounding_size=18",
                                fc="#1a1208", alpha=.28, ec="none", zorder=20))
    ax.add_patch(FancyBboxPatch((lx0, ly0), lx1 - lx0, ly1 - ly0, boxstyle="round,pad=0,rounding_size=18",
                                fc="#f7ebc9", ec=INK, lw=3.4, zorder=21))
    ax.add_patch(FancyBboxPatch((lx0 + 12, ly0 + 12), lx1 - lx0 - 24, ly1 - ly0 - 24, boxstyle="round,pad=0,rounding_size=12",
                                fc="none", ec="#8a5a2a", lw=1.5, zorder=22))

    rr_ = 70; rose_px = 40
    ring_outer = rr_ * 1.08; PL_R = 28; letter_r = ring_outer + PL_R + 7
    rx = lx0 + 14 + PL_R + 10 + letter_r
    ry = ly0 + 14 + PL_R + 10 + letter_r
    sx0 = rx + letter_r + PL_R + 14
    sx1 = lx1 - 22
    sw = sx1 - sx0; sh = 112; sy0 = ry - 54; inner = 22
    lab_w, _ = measure("100 м", F_B, 22)
    max_bar = sw - inner * 2 - lab_w * 0.55
    if 100 * S <= max_bar - 2:
        scale_m, labs_bar, nseg = 100, ["0", "25", "50", "75", "100 м"], 4
    elif 50 * S <= max_bar - 2:
        scale_m, labs_bar, nseg = 50, ["0", "25", "50 м"], 2
    else:
        scale_m, labs_bar, nseg = 40, ["0", "20", "40 м"], 2
    Lbar = scale_m * S
    sx1 = min(sx1, sx0 + inner * 2 + Lbar + lab_w * 0.7 + 18)
    sw = sx1 - sx0

    _, sub_h = measure(sub, F_I, 24)
    ax.text((lx0 + lx1) / 2, ly1 - 42, title, fontproperties=FP(F_TITLE, 54),
            color="#2a1608", ha="center", va="center", zorder=23)
    ax.text((lx0 + lx1) / 2, ly1 - 42 - 34 - sub_h / 2, sub, fontproperties=FP(F_I, 23),
            color="#4a2c14", ha="center", va="center", zorder=23, linespacing=1.15)
    head_end = ly1 - 42 - 34 - sub_h - 8
    ax.plot([lx0 + 50, lx1 - 50], [head_end, head_end], color="#8a5a2a", lw=1.6, zorder=23)

    places_leg = [p for p in D["places"] if p.get("group") == "places"]
    farm_leg = []  # в v3 следы не нумеруем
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
    y_top = head_end - 22
    title_h = 46
    y_bot = compass_top + 14 + SYM_H
    avail = (y_top - title_h) - y_bot - 40
    rowh_p = min(avail / max(1, n_prows - 1), 72)
    yplaces = y_top - title_h
    for ki, rec in enumerate(places_leg):
        lab = wrap_lab(rec["name"], F_R, name_fpx, maxw_col)
        kx = lx0 + 28 + (ki % 2) * col_w
        ky = yplaces - (ki // 2) * rowh_p
        draw_num_item(kx, ky, rec["n"], lab, r=20, fpx=name_fpx, n_fpx=24)
    last_p = yplaces - (n_prows - 1) * rowh_p
    last_f = last_p
    # знаки сразу под списком мест; роза и линейка остаются внизу панели
    sym_y = last_p - 62
    leg_bottom = sym_y - 28
    ax.plot([lx0 + 50, lx1 - 50], [last_p - 36, last_p - 36], color="#8a5a2a", lw=1.0, zorder=23)
    ax.text(lx0 + 36, sym_y, "Условные знаки", fontproperties=FP(F_TITLE, 24),
            color="#2a1608", ha="left", va="center", zorder=32)
    tw = measure("Условные знаки", F_TITLE, 24)[0]
    gx0 = lx0 + 36 + tw + 32
    gap_x = 240
    labels_g = (("колодец", glyph_well), ("куст", glyph_bush))
    for i, (lab, fn) in enumerate(labels_g):
        gx = gx0 + i * gap_x + 20
        fn(ax, gx, sym_y, s=1.45, z=32)
        ax.text(gx + 26, sym_y, lab, fontproperties=FP(F_R, 22),
                color="#24130a", ha="left", va="center", zorder=32)

    # роза — PT Serif Bold, плашки с двойным кольцом
    ax.add_patch(Circle((rx, ry), rr_ * 1.08, fc="#f6ebcc", ec=INK, lw=2.6, alpha=.95, zorder=30))
    ax.add_patch(Circle((rx, ry), rr_ * 0.9, fc="none", ec="#8a5a2a", lw=1.2, zorder=31))
    for i in range(8):
        a = math.radians(90 - i * 45); L_ = rr_ * (0.95 if i % 2 == 0 else 0.6); wd = rr_ * 0.13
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
    bx = sx0 + inner; byy = sy0 + 58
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

    # ---------------- аудит (как у Брода v8 / Пади / Мыса) ----------------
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
    nmax = max(ic['n'] for ic in icons) if icons else 0
    for n in range(1, nmax + 1):
        if cnt.get(n, 0) != 1:
            conf.append(dict(kind="номер-не-один-раз", a=f"№{n}", b=f"{cnt.get(n, 0)} раз", area=0))
    ir = (R_NUM + 2) / S
    hit = unary_union([roof_u, well_u, cist_g])
    SH_OFF = (1.3, -1.3)
    road_u = LineString(D["tract"]["pts"]).buffer(D["tract"]["w"] / 2)
    for i, (_, g, _) in enumerate(roof_gs):
        both = unary_union([g, affinity.translate(g, *SH_OFF)])
        inter = both.intersection(road_u).area
        gap = 0.0 if inter > 0.05 else both.distance(road_u)
        if gap < 2.0:
            conf.append(dict(kind="постройка/тень-на-полосе-дороги",
                             a=f"крыша {i} ({roof_gs[i][0]})",
                             b=f"зазор {gap:.2f} м, пересечение {inter:.2f}",
                             area=round(inter, 2)))
    pls = [gpoly(p["poly"]) for p in D.get("plots") or []]
    for i in range(len(pls)):
        for j in range(i + 1, len(pls)):
            ov = pls[i].intersection(pls[j]).area
            if ov > 0.3:
                conf.append(dict(kind="дворы-налезают", a=f"двор {i}", b=f"двор {j}", area=round(ov, 2)))
        # двор не на дороге
        ov = pls[i].intersection(road_u).area
        if ov > 0.3:
            conf.append(dict(kind="двор-на-дороге", a=f"двор {i}", b="тракт", area=round(ov, 2)))
    for i, (_, g, _) in enumerate(roof_gs):
        for j in range(i + 1, len(roof_gs)):
            ov = g.intersection(roof_gs[j][1]).area
            if ov > 0.3:
                conf.append(dict(kind="крыша-на-крыше", a=f"крыша {i}", b=f"крыша {j}", area=round(ov, 2)))
    for ic in icons:
        disc = Point(*ic["m"]).buffer(ir)
        a1 = disc.intersection(hit).area
        if a1 > 0.15:
            conf.append(dict(kind="маркер-на-крыше/колодце", a=ic["name"], b="постройки", area=round(a1, 2)))
        # значок на кровле — то же hit по крышам
        a3 = disc.intersection(roof_u).area
        if a3 > 0.15:
            conf.append(dict(kind="значок-на-кровле", a=ic["name"], b="кровля", area=round(a3, 2)))
    for n, ln in leaders:
        core = LineString(list(ln.interpolate(0).coords) + list(ln.interpolate(max(0, ln.length - 1.0)).coords))
        if ln.length > 12:
            conf.append(dict(kind="длинная-выноска", a=f"№{n}", b=f"{ln.length:.1f} м", area=0))
        if core.length > 0.5 and core.intersects(build_u.difference(Point(*ln.coords[-1]).buffer(1.2))):
            conf.append(dict(kind="выноска-через-крышу", a=f"№{n}", b="крыша", area=0))
    nconf = len(conf)
    txt = f"== карта «Сухой Якорь» (v3): конфликтов {nconf} =="
    for c in conf:
        txt += f"\n- {c['kind']}: {c.get('a')} × {c.get('b')}  area={c.get('area')}"
    open(os.path.join(HERE, "overlap-check", "report-city-sukhoy-yakor.txt"), "w").write(txt + "\n")
    print(txt)
    out = os.path.join(HERE, "city-art"); os.makedirs(out, exist_ok=True)
    fn = os.path.join(out, "sukhoy-yakor.png")
    fig.savefig(fn, dpi=100); plt.close(fig)
    im = Image.open(fn).convert("RGB")
    if im.size != (W, H): im = im.resize((W, H), Image.LANCZOS)
    im.save(fn); im.save(os.path.join(out, "sukhoy-yakor-full.jpg"), quality=90)
    im.resize((2000, int(2000 * H / W)), Image.LANCZOS).save(os.path.join(out, "sukhoy-yakor-preview.jpg"), quality=90)
    print(f"wrote {W}×{H}  S={S:.3f} px/m  conflicts={nconf}")
    return conf

if __name__ == "__main__":
    render(do_audit="--audit" in sys.argv)
