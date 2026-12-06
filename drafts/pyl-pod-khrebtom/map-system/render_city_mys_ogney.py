#!/usr/bin/env python3
"""Карта Мыса Огней, v1 (черновик кампании «Пыль под Хребтом», не канон).
Данные: cities/mys-ogney-city.json (метры, x — восток, y — север; север вверху).
Выход: city-art/mys-ogney.png (2825×1332), -full.jpg, -preview.jpg; overlap-check/report-city-mys-ogney.txt
  python render_city_mys_ogney.py [--audit]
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

D = json.load(open(os.path.join(HERE, "cities", "mys-ogney-city.json")))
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
sea_g = gpoly(D["sea"]).intersection(map_box)
water_g = sea_g
land_g = map_box.difference(sea_g)
braz_u = unary_union([Point(*b["c"]).buffer(b["r"] + 1.6) for b in D["braziers"]])
well_u = unary_union([Point(*w["c"]).buffer(w["r"] + 0.6) for w in D["wells"]])
cist_g = gpoly(D["cistern"])
build_u = roof_u
plot_u = unary_union([gpoly(p["poly"]) for p in D["plots"]])
tract_g = LineString(D["tract"]["pts"]).buffer(D["tract"]["w"] / 2)
lane_g = LineString(D["lane"]["pts"]).buffer(D["lane"]["w"] / 2)
prec_g = gpoly(D["precinct"]["poly"])
camp_g = gpoly(D["camp"]["area"])
cem_g = gpoly(D["cemetery"]["poly"])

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

def roof(ax, g, ang, base, z=6.0, ridge=True, sh=(1.3, -1.3)):
    """крыша на два ската: свет с северо-запада; конёк по длинной оси"""
    gs = affinity.translate(g, *sh)
    poly_patch(ax, gs, fc="#2a2018", ec="none", alpha=0.38, zorder=z - 0.1)
    c = g.centroid; a = math.radians(ang); ux, uy = math.cos(a), math.sin(a); nx, ny = -uy, ux
    big = 60
    half1 = g.intersection(Polygon([(c.x - ux * big, c.y - uy * big), (c.x + ux * big, c.y + uy * big),
                                    (c.x + ux * big + nx * big, c.y + uy * big + ny * big), (c.x - ux * big + nx * big, c.y - uy * big + ny * big)]))
    half2 = g.difference(half1)
    lit_first = (nx * -1 + ny * 1) > 0     # нормаль к С-З светлее
    c1 = matplotlib.colors.to_rgb(base)
    light = tuple(min(1, v * 1.18 + 0.03) for v in c1); dark = tuple(v * 0.8 for v in c1)
    poly_patch(ax, half1, fc=light if lit_first else dark, ec="none", zorder=z)
    poly_patch(ax, half2, fc=dark if lit_first else light, ec="none", zorder=z)
    poly_patch(ax, g, fc="none", ec="#21160c", lw=1.3, zorder=z + 0.05)
    if ridge:
        mrr = g.minimum_rotated_rectangle
        L = max(g.bounds[2] - g.bounds[0], g.bounds[3] - g.bounds[1])
        ln = LineString([(c.x - ux * L, c.y - uy * L), (c.x + ux * L, c.y + uy * L)]).intersection(g.buffer(-0.9))
        if not ln.is_empty and ln.geom_type == "LineString":
            ax.plot(*zip(*PP(list(ln.coords))), color="#2a1c10", lw=1.3, zorder=z + 0.06)


def raster_base():
    from scipy.ndimage import distance_transform_edt
    rs = np.random.RandomState(37)
    par = np.array([236, 224, 192], np.float32)
    n = gaussian_filter(rs.randn((H + 7) // 4, (W + 7) // 4), 6); n = np.kron(n, np.ones((4, 4)))[:H, :W]
    img = np.zeros((H, W, 3), np.float32) + par + (n * 50)[..., None] * np.array([1, .9, .7])
    def mask(g):
        mk = Image.new("L", (W, H), 0); d = ImageDraw.Draw(mk)
        for q in as_polys(g):
            d.polygon([(x, H - y) for x, y in PP(list(q.exterior.coords))], fill=255)
        return np.asarray(mk, np.float32) / 255.0
    win = mask(map_box); seam = mask(sea_g) * win
    n1 = gaussian_filter(rs.randn(H, W), 42); n1 /= n1.std() + 1e-6
    n2 = gaussian_filter(rs.randn(H, W), 14); n2 /= n2.std() + 1e-6
    n3 = gaussian_filter(rs.randn(H, W), 3)
    # сухая приморская трава: охра, оливка, полынь
    A = np.array([194, 182, 136], np.float32); B = np.array([172, 170, 124], np.float32); Cc = np.array([206, 190, 146], np.float32)
    tb = np.clip(0.5 + 0.35 * n1, 0, 1)[..., None]; tc = np.clip(0.5 + 0.3 * n2, 0, 1)[..., None]
    land = A * (1 - tb) + B * tb
    land = land * (1 - tc * 0.55) + Cc * (tc * 0.55)
    land += (n3 * 20)[..., None] * np.array([1, 1, .7])
    # каменистая полоса у воды (по расстоянию до моря)
    dist = distance_transform_edt(seam < 0.5) / S
    band = np.clip(1 - dist / 16.0, 0, 1) ** 1.4
    band *= (1 - seam)
    land = land * (1 - band[..., None] * 0.75) + np.array([176, 166, 146], np.float32) * (band[..., None] * 0.75)
    # пригорок храма светлее, утоптанная земля у построек
    kn = gaussian_filter(mask(gpoly(D["knoll"][0])), 18) * win
    land = land * (1 - kn[..., None] * 0.25) + np.array([206, 192, 152], np.float32) * (kn[..., None] * 0.25)
    vil = gaussian_filter(mask(unary_union([plot_u.buffer(2), camp_g.buffer(3), prec_g.buffer(2)])), 7) * win
    land = land * (1 - vil[..., None] * 0.3) + np.array([198, 184, 146], np.float32) * (vil[..., None] * 0.3)
    # низины и лёгкие пригорки востока
    if D.get("hollows"):
        ho = gaussian_filter(mask(unary_union([gpoly(h) for h in D["hollows"]])), 16) * win
        land = land * (1 - ho[..., None] * 0.28) + np.array([168, 158, 118], np.float32) * (ho[..., None] * 0.28)
    if D.get("rises"):
        ri = gaussian_filter(mask(unary_union([gpoly(h) for h in D["rises"]])), 14) * win
        land = land * (1 - ri[..., None] * 0.22) + np.array([210, 196, 154], np.float32) * (ri[..., None] * 0.22)
    # чуть каменистее дальний восток
    xs = np.linspace(0, W - 1, W)
    # P_inv: x = XM0 + (px-M)/S
    east = np.clip(((np.arange(W) - M) / S + XM0 - 20) / 70.0, 0, 1)
    east = (east[None, :] * (1 - seam) * win)
    land = land * (1 - east[..., None] * 0.12) + np.array([186, 176, 148], np.float32) * (east[..., None] * 0.12)
    # море: мелководье светлее у берега, глубже темнее
    dsea = distance_transform_edt(seam > 0.5) / S
    sh = np.clip(dsea / 38.0, 0, 1)[..., None]
    seac = np.array([150, 170, 164], np.float32) * (1 - sh) + np.array([104, 130, 138], np.float32) * sh
    seac += (n2 * 4)[..., None]
    out = land * (1 - seam[..., None]) + seac * seam[..., None]
    img = img * (1 - win[..., None]) + out * win[..., None]
    return np.clip(img, 0, 255).astype(np.uint8)

def glyph_brazier(ax, x, y, s=1.0, z=32):
    ax.add_patch(Ellipse((x, y - 2.2 * s), 9.2 * s, 6.6 * s, fc="#8e8a80", ec="#2e2a24", lw=0.9, zorder=z))
    ax.add_patch(Circle((x, y - 1.0 * s), 5.4 * s, fc="#6a6458", ec="#2a241c", lw=1.0, zorder=z + 0.1))
    ax.add_patch(Circle((x, y - 1.0 * s), 3.4 * s, fc="#2a2218", ec="none", zorder=z + 0.15))
    ax.add_patch(Ellipse((x, y + 3.6 * s), 3.0 * s, 7.2 * s, fc="#e07028", ec="none", zorder=z + 0.2))
    ax.add_patch(Ellipse((x - 1.6 * s, y + 2.4 * s), 2.0 * s, 5.0 * s, fc="#f0a040", ec="none", zorder=z + 0.21))
    ax.add_patch(Ellipse((x + 0.6 * s, y + 4.8 * s), 1.4 * s, 3.6 * s, fc="#ffe08a", ec="none", zorder=z + 0.22))

def glyph_thorn(ax, x, y, s=1.0, z=32):
    ax.add_patch(Circle((x, y), 5.5 * s, fc="#6e6a3e", ec="#34321c", lw=0.9, zorder=z))
    for k in range(8):
        a = k * math.pi / 4
        ax.plot([x + math.cos(a) * 4.5 * s, x + math.cos(a) * 8.2 * s], [y + math.sin(a) * 4.5 * s, y + math.sin(a) * 8.2 * s],
                color="#34321c", lw=1.0, zorder=z + 0.1)

ROOF_COL = {"house": ["#8a6a4c", "#7e6046", "#957458", "#86684e"], "annex": ["#9a8462", "#8e7a5a"], "shed": ["#9a8462", "#8e7a5a"],
            "inn": ["#7c4c36"], "stable": ["#8e7458"], "temple": ["#6e5c4c"], "temple_annex": ["#7e6a56"], "awning": ["#cfc4a6", "#c2b896"]}

def render(do_audit=False):
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    ax.imshow(raster_base(), origin="upper", extent=(0, W, 0, H), zorder=0, interpolation="bilinear")
    rr = random.Random(5)
    title = D["meta"]["title"]; sub = D["meta"]["subtitle"]

    # ---- море: волны, прибой вдоль берега, камни, гряды ----
    r6 = random.Random(61)
    for _ in range(70):
        x, y = r6.uniform(XM0, -95), r6.uniform(YM0, YM1)
        if not sea_g.contains(Point(x, y)) or sea_g.exterior.distance(Point(x, y)) < 12: continue
        cx, cy = P(x, y); L = r6.uniform(14, 30)
        th = np.linspace(0, math.pi, 10)
        ax.plot(cx + np.linspace(-L / 2, L / 2, 10), cy + np.sin(th) * 2.2, color="#d6e0dc", lw=1.0, alpha=0.55, zorder=1.3)
    cl = LineString(D["coast"])
    for off, a_, lw in ((2.4, 0.85, 1.6), (5.5, 0.6, 1.2), (9.5, 0.35, 1.0)):
        o = cl.parallel_offset(off, "right", join_style=1)
        for q in ([o] if o.geom_type == "LineString" else list(getattr(o, "geoms", []))):
            qq = q.intersection(sea_g)
            for g_ in ([qq] if qq.geom_type == "LineString" else list(getattr(qq, "geoms", []))):
                if g_.geom_type != "LineString" or g_.length < 3: continue
                pts = PP(list(g_.coords))
                ax.plot(*zip(*pts), color="#eef2ec", lw=lw, alpha=a_, zorder=1.4, ls=(0, (7, 3)) if off > 3 else "-")
    for i, rf in enumerate(D["reef"]):
        g = gpoly(rf)
        poly_patch(ax, g, fc="#8e8678", ec="#3a3630", lw=0.8, alpha=0.9, zorder=1.5)
        minx, miny, maxx, maxy = g.bounds; r7 = random.Random(700 + i)
        for _ in range(int(g.area / 3)):
            x, y = r7.uniform(minx, maxx), r7.uniform(miny, maxy)
            if g.contains(Point(x, y)):
                stone_poly(ax, *P(x, y), r7.uniform(0.6, 1.3) * S, "#a69e8e", ec="#3a3630", lw=0.4, z=1.55, seed=int(x * 7 + y))
    for i, (x, y, r) in enumerate(D["rocks"]):
        cx, cy = P(x, y)
        ax.add_patch(Ellipse((cx, cy - r * S * 0.3), r * S * 2.6, r * S * 1.2, fc="#eef2ec", ec="none", alpha=0.45, zorder=1.58))
        stone_poly(ax, cx, cy, r * S, "#8a8274", ec="#2e2a24", lw=0.6, z=1.6, seed=900 + i)
        ax.add_patch(Ellipse((cx - r * S * 0.25, cy + r * S * 0.25), r * S * 0.8, r * S * 0.45, fc="#b4aa98", ec="none", alpha=0.7, zorder=1.61))
    # береговая кромка
    ax.plot(*zip(*PP(D["coast"])), color="#4e4a40", lw=1.8, zorder=1.65)
    ax.plot(*zip(*PP(cl.parallel_offset(1.2, "left", join_style=1).coords)) if cl.parallel_offset(1.2, "left", join_style=1).geom_type == "LineString" else ([], []),
            color="#8a7e66", lw=1.0, alpha=0.7, zorder=1.66)

    # ---- пригорок храма: горизонтали и штрихи склона ----
    for k, kr in enumerate(D["knoll"]):
        g = gpoly(kr)
        ax.plot(*zip(*PP(list(g.exterior.coords))), color="#8a7650", lw=1.0 + 0.2 * k, alpha=0.75, zorder=1.8)
    g0 = gpoly(D["knoll"][0]); c0 = gpoly(D["knoll"][2]).centroid
    for d in np.arange(0, g0.exterior.length, 3.2):
        q = g0.exterior.interpolate(d)
        dx, dy = c0.x - q.x, c0.y - q.y; L = math.hypot(dx, dy) or 1
        if sea_g.distance(q) < 3 or tract_g.distance(q) < 2 or lane_g.distance(q) < 2: continue
        a0 = P(q.x, q.y); a1 = P(q.x + dx / L * 2.6, q.y + dy / L * 2.6)
        ax.plot([a0[0], a1[0]], [a0[1], a1[1]], color="#8a7650", lw=0.8, alpha=0.6, zorder=1.81)

    # ---- лёгкий рельеф востока: низины (контур) и пологие пригорки ----
    for h in D.get("hollows") or []:
        g = gpoly(h)
        ax.plot(*zip(*PP(list(g.exterior.coords))), color="#6e6248", lw=0.9, alpha=0.45, zorder=1.82, ls=(0, (5, 4)))
    for k, kr in enumerate(D.get("rises") or []):
        g = gpoly(kr)
        ax.plot(*zip(*PP(list(g.exterior.coords))), color="#8a7650", lw=1.0, alpha=0.55, zorder=1.83)
        c = g.centroid
        inner = g.buffer(-4)
        if not inner.is_empty:
            ig = max(as_polys(inner), key=lambda q: q.area)
            ax.plot(*zip(*PP(list(ig.exterior.coords))), color="#8a7650", lw=0.8, alpha=0.4, zorder=1.83)
        for d in np.arange(0, g.exterior.length, 4.2):
            q = g.exterior.interpolate(d)
            dx, dy = c.x - q.x, c.y - q.y; L = math.hypot(dx, dy) or 1
            if sea_g.distance(q) < 3 or tract_g.distance(q) < 3 or plot_u.distance(q) < 2: continue
            a0 = P(q.x, q.y); a1 = P(q.x + dx / L * 2.2, q.y + dy / L * 2.2)
            ax.plot([a0[0], a1[0]], [a0[1], a1[1]], color="#8a7650", lw=0.7, alpha=0.4, zorder=1.84)

    # ---- трава, полынь, кочки ----
    r3 = random.Random(9)
    for _ in range(520):
        x, y = r3.uniform(XM0, XM1), r3.uniform(YM0, YM1)
        p = Point(x, y)
        if not land_g.contains(p) or p.distance(unary_union([plot_u, tract_g, lane_g, prec_g, sea_g, camp_g, cem_g])) < 3: continue
        cx, cy = P(x, y)
        col = r3.choice(["#8e8c58", "#9a945e", "#7e8250", "#a69a62", "#8a8a66"])
        for k in (-1, 0, 1):
            ax.plot([cx, cx + k * 2.6], [cy, cy + 5 + r3.uniform(0, 2.5)], color=col, lw=0.8, zorder=1.9, alpha=0.8)

    # ---- колючий кустарник (№14), кусты, деревья, валуны ----
    for t in D["thorn"]:
        poly_patch(ax, t, fc="#9a9060", ec="none", alpha=0.28, zorder=2.0)
    for (x, y, r) in D["bushes"]:
        cx, cy = P(x, y); R = r * S
        ax.add_patch(Circle((cx + R * 0.25, cy - R * 0.25), R, fc="#2c2a1c", ec="none", alpha=0.25, zorder=2.02))
        ax.add_patch(Circle((cx, cy), R, fc="#6e6a3e", ec="#34321c", lw=0.7, zorder=2.05))
        for k in range(6):
            a = k * math.pi / 3 + x
            ax.plot([cx + math.cos(a) * R * 0.8, cx + math.cos(a) * R * 1.35], [cy + math.sin(a) * R * 0.8, cy + math.sin(a) * R * 1.35],
                    color="#34321c", lw=0.7, zorder=2.06)
    for (x, y, r) in D["trees"]:
        cx, cy = P(x, y); R = r * S
        ax.add_patch(Circle((cx + R * 0.28, cy - R * 0.28), R, fc="#2c2a1c", ec="none", alpha=0.32, zorder=2.1))
        ax.add_patch(Circle((cx, cy), R, fc=["#6c784c", "#61704a", "#748050"][int(x) % 3], ec="#3a3e26", lw=0.9, zorder=2.11))
        ax.add_patch(Circle((cx - R * 0.28, cy + R * 0.3), R * 0.45, fc="#8a9462", ec="none", alpha=0.6, zorder=2.12))
    for i, (x, y, r) in enumerate(D["boulders"]):
        cx, cy = P(x, y); R = r * S
        ax.add_patch(Ellipse((cx + R * 0.25, cy - R * 0.3), R * 2.0, R * 1.4, fc="#3a3326", ec="none", alpha=0.3, zorder=2.14))
        stone_poly(ax, cx, cy, R, "#9c8f78", ec="#3a342c", lw=0.8, z=2.15, seed=200 + i)

    for i, rec in enumerate(D.get("boundary_stones") or []):
        x, y, r, ang = rec
        cx, cy = P(x, y); R = r * S
        ax.add_patch(Ellipse((cx + R * 0.35, cy - R * 0.4), R * 2.2, R * 1.3, fc="#3a3326", ec="none", alpha=0.35, zorder=2.16))
        # маленькая груда: основание и стоячий камень
        stone_poly(ax, cx, cy - R * 0.15, R * 1.2, "#8a8274", ec="#2a241c", lw=0.9, z=2.17, seed=800 + i)
        stone_poly(ax, cx - R * 0.35, cy + R * 0.1, R * 0.75, "#9a9280", ec="#2a241c", lw=0.7, z=2.18, seed=810 + i)
        ax.add_patch(Ellipse((cx, cy + R * 0.45), R * 0.9, R * 1.5, fc="#b4aa96", ec="#3a342c", lw=0.8, zorder=2.19))
        ax.add_patch(Ellipse((cx - R * 0.15, cy + R * 0.7), R * 0.4, R * 0.55, fc="#d0c8b4", ec="none", zorder=2.2))
    for i, rec in enumerate(D.get("haystacks") or []):
        x, y, r, ang = rec
        cx, cy = P(x, y); R = r * S
        ax.add_patch(Ellipse((cx + R * 0.25, cy - R * 0.3), R * 2.2, R * 1.4, fc="#3a3326", ec="none", alpha=0.28, zorder=2.16))
        ax.add_patch(Ellipse((cx, cy), R * 2.15, R * 1.55, fc="#c4a056", ec="#5a4020", lw=0.8, zorder=2.17))
        ax.add_patch(Ellipse((cx, cy + R * 0.15), R * 1.55, R * 1.05, fc="#d4b46a", ec="none", zorder=2.18))
        ax.add_patch(Ellipse((cx - R * 0.15, cy + R * 0.35), R * 0.7, R * 0.45, fc="#e0c888", ec="none", zorder=2.19))
        # обвязка
        ax.add_patch(Ellipse((cx, cy - R * 0.05), R * 1.85, R * 1.15, fc="none", ec="#6a4a24", lw=0.8, zorder=2.2))

    # ---- дворы, гряды ----
    for p in D["plots"]:
        poly_patch(ax, p["poly"], fc="#c8bc8e", ec="none", alpha=0.55, zorder=2.4)
        g = gpoly(p["poly"])
        ax.plot(*zip(*PP(list(g.exterior.coords))), color="#6e5638", lw=1.0, zorder=2.45)
        for d in np.arange(0, g.exterior.length, 3.6):
            q = g.exterior.interpolate(d); ax.add_patch(Circle(P(q.x, q.y), 1.3, fc="#4a3420", ec="none", zorder=2.46))
    for b in D["beds"]:
        g = gpoly(b["poly"])
        poly_patch(ax, g, fc="#8c7c58", ec="#5a4a30", lw=0.6, zorder=2.6)
        a = math.radians(b["ang"]); ux, uy = math.cos(a), math.sin(a); c = g.centroid
        for k in np.linspace(-0.8, 0.8, 3):
            ln = LineString([(c.x + ux * k - uy * 6, c.y + uy * k + ux * 6), (c.x + ux * k + uy * 6, c.y + uy * k - ux * 6)]).intersection(g.buffer(-0.3))
            if not ln.is_empty and ln.geom_type == "LineString":
                ax.plot(*zip(*PP(list(ln.coords))), color="#6e6a44", lw=1.2, zorder=2.62)

    # ---- тропы ----
    for pth in D["paths"]:
        sm = smooth(pth, 6)
        ax.plot(*zip(*PP(sm)), color="#a08a64", lw=2.4, zorder=2.7, alpha=0.75, solid_capstyle="round")
        ax.plot(*zip(*PP(sm)), color="#cdb98e", lw=1.0, zorder=2.71, alpha=0.8, ls=(0, (5, 3)))
    # следы колёс (вытоптанная полоса и двойная колея, гаснет к излому)
    for rut in D.get("ruts") or []:
        sm = LineString(smooth(rut, 8))
        band = sm.buffer(1.15, cap_style=2, join_style=2)
        # вытоптанная земля между колеями
        pts = list(sm.coords)
        n = max(1, len(pts) - 1)
        for i in range(0, n, max(1, n // 10)):
            j = min(n, i + max(2, n // 10))
            chunk = LineString(pts[i:j + 1])
            t = i / n
            a = 0.55 * (0.45 + 0.55 * (1 - t))
            poly_patch(ax, chunk.buffer(1.15, cap_style=2, join_style=2),
                       fc="#b89a6a", ec="none", alpha=a, zorder=2.66)
        for off in (-0.7, 0.7):
            o = sm.parallel_offset(off, "left", join_style=1)
            segs = [o] if o.geom_type == "LineString" else list(getattr(o, "geoms", []))
            for q in segs:
                if q.geom_type != "LineString" or q.length < 2: continue
                pts = list(q.coords)
                step = max(2, len(pts) // 10)
                for i in range(0, len(pts) - 1, step):
                    chunk = pts[i:i + step + 1]
                    t = i / max(1, len(pts) - 1)
                    ax.plot(*zip(*PP(chunk)), color="#6a5438", lw=2.0, zorder=2.68,
                            alpha=0.85 * (0.5 + 0.5 * (1 - t)), solid_capstyle="round")
    # тропа к воде по камням (№13)
    ax.plot(*zip(*PP(D["trail"])), color="#a08a64", lw=2.2, zorder=2.7, alpha=0.7, ls=(0, (4, 3)))
    for i, (x, y, r) in enumerate(D["step_stones"]):
        stone_poly(ax, *P(x, y), r * S, "#b8ac94", ec="#3a342c", lw=0.8, z=2.75, seed=300 + i)

    # ---- тракт и улица к храму ----
    tp = smooth(D["tract"]["pts"], 4); tw = D["tract"]["w"]
    lp = smooth(D["lane"]["pts"], 4); lw_ = D["lane"]["w"]
    ax.plot(*zip(*PP(tp)), color="#8a7454", lw=(tw + 1.2) * S, zorder=2.86, solid_capstyle="butt", solid_joinstyle="round")
    ax.plot(*zip(*PP(lp)), color="#8a7454", lw=(lw_ + 1.0) * S, zorder=2.86, solid_capstyle="round", solid_joinstyle="round")
    ax.plot(*zip(*PP(tp)), color="#d8c69c", lw=tw * S, zorder=2.91, solid_capstyle="butt", solid_joinstyle="round")
    ax.plot(*zip(*PP(lp)), color="#d0bc92", lw=lw_ * S, zorder=2.91, solid_capstyle="round", solid_joinstyle="round")
    tl = LineString(tp)
    for off in (-1.4, 1.4):
        o = tl.parallel_offset(off, "left", join_style=1)
        for q in ([o] if o.geom_type == "LineString" else list(getattr(o, "geoms", []))):
            ax.plot(*zip(*PP(list(q.coords))), color="#b49e74", lw=1.0, zorder=2.92, alpha=0.8)

    # ---- ограда храма (низкая каменная), крыльцо, цистерна ----
    pg = prec_g; gate = Point(*D["precinct"]["gate"])
    pl = pg.exterior
    for d in np.arange(0, pl.length, 0.8):
        q = pl.interpolate(d); q2 = pl.interpolate(min(pl.length, d + 0.8))
        if q.distance(gate) < 3.0: continue
        ax.plot(*zip(*PP([(q.x, q.y), (q2.x, q2.y)])), color="#7a7062", lw=3.6, zorder=3.0, solid_capstyle="butt")
    ax.plot(*zip(*PP(list(pg.exterior.coords))), color="#3a342c", lw=0.6, zorder=3.01, alpha=0.0)
    poly_patch(ax, pg.buffer(-1.2), fc="#cdbf98", ec="none", alpha=0.45, zorder=2.5)
    poly_patch(ax, D["porch"], fc="#a89c86", ec="#3a342c", lw=0.9, zorder=3.05)
    pc = gpoly(D["porch"])
    minx, miny, maxx, maxy = pc.bounds
    for xx in np.linspace(minx + 1.2, maxx - 0.4, 3):
        ax.plot(*zip(*PP([(xx, miny + 0.3), (xx, maxy - 0.3)])), color="#5a5244", lw=0.9, zorder=3.06)
    poly_patch(ax, cist_g, fc="#8a8274", ec="#2e2a24", lw=1.2, zorder=3.05)
    poly_patch(ax, cist_g.buffer(-1.0), fc="#4e6462", ec="none", zorder=3.06)
    # подношения у храма (№9): миски, лоскуты, плошки — на земле
    for o in D["offerings"]:
        cx, cy = P(*o["c"])
        if o["kind"] == "bowl":
            ax.add_patch(Circle((cx, cy), 2.6, fc="#b88a5a", ec="#3a2414", lw=0.7, zorder=3.1))
        elif o["kind"] == "rag":
            ax.add_patch(Rectangle((cx - 2.2, cy - 1.4), 4.4, 2.8, angle=rr.uniform(0, 60), fc=rr.choice(["#a85a44", "#d8cba8", "#6a7a8a"]), ec="#3a2414", lw=0.5, zorder=3.1))
        else:
            ax.add_patch(Circle((cx, cy), 2.2, fc="#e0a050", ec="#5a3410", lw=0.7, zorder=3.1))

    # ---- малое кладбище (№5), без часовни ----
    poly_patch(ax, cem_g, fc="#b4ac84", ec="none", alpha=0.7, zorder=2.5)
    ax.plot(*zip(*PP(list(cem_g.exterior.coords))), color="#5e4428", lw=1.6, zorder=3.0)
    for d in np.arange(0, cem_g.exterior.length, 3.6):
        q = cem_g.exterior.interpolate(d); ax.add_patch(Circle(P(q.x, q.y), 1.5, fc="#3e2a16", ec="none", zorder=3.01))
    for (x, y) in D["cemetery"]["graves"]:
        cx, cy = P(x, y)
        ax.add_patch(Ellipse((cx, cy - 3), 2.0 * S, 1.1 * S, fc="#8e8262", ec="#4a3e2a", lw=0.7, zorder=3.05))
        stone_poly(ax, cx, cy + 3, 2.6, "#9a9284", ec="#2a2016", lw=0.6, z=3.06, seed=int(x * 10))

    # ---- становище паломников (№4): площадка, тканевые тенты, кострища, привязь ----
    poly_patch(ax, camp_g, fc="#bcae84", ec="none", alpha=0.55, zorder=2.5)
    for ti, tn in enumerate(D["camp"].get("tents") or []):
        g = gpoly(tn["poly"]); ang = tn.get("ang", 0)
        c = g.centroid; a = math.radians(ang)
        ux, uy = math.cos(a), math.sin(a); vx, vy = -uy, ux
        minx, miny, maxx, maxy = g.bounds
        # габариты по осям тента
        L = max(math.hypot((maxx - minx), 0), g.area and (g.minimum_rotated_rectangle.length / 2) or 6)
        # подушка ткани с провисом: 8 точек, середины сторон внутрь
        mr = g.minimum_rotated_rectangle
        # углы по длинной оси
        corners = []
        # берём 4 вершины min. rotated rect в порядке обхода
        coords = list(mr.exterior.coords)[:-1]
        # упорядочить от «юго-западного» угла
        if len(coords) >= 4:
            # середины с провисом
            sag_pts = []
            for i in range(4):
                p0 = coords[i]; p1 = coords[(i + 1) % 4]
                mid = ((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2)
                edge = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                sag = 0.7 if edge > 5.0 else 0.45
                innx, inny = c.x - mid[0], c.y - mid[1]
                il = math.hypot(innx, inny) or 1
                sag_pts.append(p0)
                sag_pts.append((mid[0] + innx / il * sag, mid[1] + inny / il * sag))
            cloth = fix(Polygon(sag_pts))
        else:
            cloth = g
        # лёгкая тень полога, не тень сруба
        poly_patch(ax, affinity.translate(cloth, 0.45, -0.45), fc="#3a3224", ec="none", alpha=0.18, zorder=3.12)
        poly_patch(ax, cloth, fc="#efe6c4", ec="#6a5a3e", lw=1.1, zorder=3.15)
        # складки (не конёк): короткие дуги вдоль короткой оси
        if not cloth.is_empty:
            cc = cloth.centroid
            for k, off in ((-0.9, 0.6), (0.0, 0.85), (0.9, 0.6)):
                p0 = (cc.x + ux * k - vx * 2.2, cc.y + uy * k - vy * 2.2)
                p1 = (cc.x + ux * k + vx * 0.2, cc.y + uy * k + vy * 0.2)
                p2 = (cc.x + ux * k + vx * 2.2, cc.y + uy * k + vy * 2.2)
                ln = LineString(smooth([p0, p1, p2], 6)).intersection(cloth.buffer(-0.25))
                for q in ([ln] if ln.geom_type == "LineString" else list(getattr(ln, "geoms", []))):
                    if q.geom_type == "LineString" and q.length > 0.8:
                        ax.plot(*zip(*PP(list(q.coords))), color="#c4b48a", lw=0.8, zorder=3.16, alpha=0.9)
        # столбы по углам и растяжки
        if len(coords) >= 4:
            for i, (px_, py_) in enumerate(coords):
                ax.add_patch(Circle(P(px_, py_), 1.5, fc="#3a2a16", ec="none", zorder=3.18))
                # растяжка наружу от центра
                dx, dy = px_ - c.x, py_ - c.y
                L = math.hypot(dx, dy) or 1
                gx, gy = px_ + dx / L * 2.4, py_ + dy / L * 2.4
                ax.plot(*zip(*PP([(px_, py_), (gx, gy)])), color="#4a3420", lw=0.8, zorder=3.17)
                ax.add_patch(Circle(P(gx, gy), 1.3, fc="#2a1e12", ec="none", zorder=3.18))
    for (x, y) in D["camp"]["fires"]:
        cx, cy = P(x, y)
        ax.add_patch(Circle((cx, cy), 2.2 * S, fc="#e07028", ec="none", alpha=0.2, zorder=3.08))
        for k in range(7):
            a = 2 * math.pi * k / 7
            stone_poly(ax, cx + math.cos(a) * 1.5 * S, cy + math.sin(a) * 1.5 * S, 0.55 * S, "#958a76", z=3.1, seed=int(x * 3) + k)
        ax.add_patch(Circle((cx, cy), 0.85 * S, fc="#2e2620", ec="none", zorder=3.11))
        ax.add_patch(Circle((cx, cy), 0.35 * S, fc="#e07030", ec="none", zorder=3.12))
    tt = D["camp"]["tethers"]
    ax.plot(*zip(*PP(tt)), color="#4a3420", lw=1.4, zorder=3.1)
    for (x, y) in tt:
        ax.add_patch(Circle(P(x, y), 2.0, fc="#3e2a16", ec="none", zorder=3.11))
    for (x, y) in ((tt[0][0] + 1.5, tt[0][1] - 2.2), (tt[1][0] + 2.0, tt[1][1] - 2.4)):
        ax.add_patch(Ellipse(P(x, y), 2.4 * S, 1.1 * S, angle=70, fc="#6a5644", ec="#2a1e12", lw=0.6, zorder=3.12))

    # ---- оконечность: площадки жаровен, зола (№6), дровяник и смола (№8) ----
    for a in D["ash"]:
        g = gpoly(a)
        poly_patch(ax, g, fc="#6e6860", ec="none", alpha=0.6, zorder=2.6)
        minx, miny, maxx, maxy = g.bounds; r8 = random.Random(int(minx * 10))
        for _ in range(int(g.area * 1.2)):
            x, y = r8.uniform(minx, maxx), r8.uniform(miny, maxy)
            if g.contains(Point(x, y)):
                ax.add_patch(Circle(P(x, y), r8.uniform(0.6, 1.4), fc=r8.choice(["#3a3632", "#55504a", "#8a847a"]), ec="none", zorder=2.62))
    for pd in D["pads"]:
        poly_patch(ax, affinity.translate(gpoly(pd), 0.9, -0.9), fc="#241e1a", ec="none", alpha=0.35, zorder=3.3)
        poly_patch(ax, pd, fc="#9a9284", ec="#2e2a24", lw=1.15, zorder=3.35)
        # каменное кольцо-постамент: чуть темнее обод
        g = gpoly(pd)
        inner = g.buffer(-0.55)
        if not inner.is_empty:
            poly_patch(ax, inner, fc="#7a7468", ec="#2a241c", lw=0.8, zorder=3.36)
    for b in D["braziers"]:
        cx, cy = P(*b["c"]); R = b["r"] * S
        # зарево
        ax.add_patch(Circle((cx, cy), R * 2.4, fc="#e07020", ec="none", alpha=0.16, zorder=3.37))
        ax.add_patch(Circle((cx, cy), R * 1.5, fc="#f09030", ec="none", alpha=0.22, zorder=3.38))
        # чаша
        ax.add_patch(Circle((cx, cy), R * 0.95, fc="#3a2e24", ec="#141008", lw=2.0, zorder=3.4))
        ax.add_patch(Circle((cx, cy), R * 0.72, fc="#1a120c", ec="none", zorder=3.41))
        ax.add_patch(Circle((cx, cy), R * 0.52, fc="#c05820", ec="none", zorder=3.42))
        ax.add_patch(Circle((cx, cy), R * 0.28, fc="#f0c060", ec="none", zorder=3.43))
        # пламя вверх по листу
        ax.add_patch(Ellipse((cx, cy + R * 0.95), R * 0.72, R * 2.05, fc="#e07028", ec="none", zorder=3.44, alpha=0.95))
        ax.add_patch(Ellipse((cx - R * 0.28, cy + R * 0.7), R * 0.48, R * 1.45, fc="#f0a038", ec="none", zorder=3.45, alpha=0.95))
        ax.add_patch(Ellipse((cx + R * 0.22, cy + R * 1.15), R * 0.32, R * 1.15, fc="#ffe08a", ec="none", zorder=3.46))
        ax.add_patch(Ellipse((cx, cy + R * 0.45), R * 0.22, R * 0.55, fc="#fff6d0", ec="none", zorder=3.47))
        # дымок
        for k in range(4):
            ax.add_patch(Circle(P(b["c"][0] + 1.4 + k * 2.2, b["c"][1] + 4.2 + k * 2.8),
                                (1.5 + k * 0.7) * S, fc="#9a948a", ec="none", alpha=0.22 - k * 0.04, zorder=7.0))
    for wp in D["wood"]:
        g = gpoly(wp)
        poly_patch(ax, affinity.translate(g, 0.8, -0.8), fc="#241e1a", ec="none", alpha=0.35, zorder=3.3)
        poly_patch(ax, g, fc="#9a7a52", ec="#3a2a18", lw=0.9, zorder=3.35)
        mr = list(g.exterior.coords)
        for t in np.linspace(0.15, 0.85, 5):
            a_ = (mr[0][0] + (mr[1][0] - mr[0][0]) * t, mr[0][1] + (mr[1][1] - mr[0][1]) * t)
            b_ = (mr[3][0] + (mr[2][0] - mr[3][0]) * t, mr[3][1] + (mr[2][1] - mr[3][1]) * t)
            ax.plot(*zip(*PP([a_, b_])), color="#5a4228", lw=0.8, zorder=3.36)
    for (x, y) in D["tar"]:
        cx, cy = P(x, y)
        ax.add_patch(Circle((cx + 1.5, cy - 1.5), 1.0 * S, fc="#241e1a", ec="none", alpha=0.35, zorder=3.3))
        ax.add_patch(Circle((cx, cy), 1.0 * S, fc="#4a3a2a", ec="#1a120a", lw=0.9, zorder=3.36))
        ax.add_patch(Circle((cx, cy), 0.55 * S, fc="#1e1a16", ec="none", zorder=3.37))

    # ---- постройки: чистые срубы с одним коньком ----
    for i, (kind, g, ang) in enumerate(roof_gs):
        if kind == "awning":
            continue
        pal = ROOF_COL[kind]; base = pal[i % len(pal)]
        z = 6.0 if kind not in ("annex", "shed") else 5.8
        roof(ax, g, ang, base, z=z, ridge=True)

    # ---- колодцы (значком) ----
    for w in D["wells"]:
        cx, cy = P(*w["c"]); glyph_well(ax, cx, cy + 2, s=1.25, z=6.5)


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
    ax.text((lx0 + lx1) / 2, ydiv - title_below_line, "Хозяйство и следы", fontproperties=FP(F_TITLE, 34),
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
    labels_g = (("колодец", glyph_well), ("жаровня", glyph_brazier), ("колючий куст", glyph_thorn))
    for i, (lab, fn) in enumerate(labels_g):
        gx = gx0 + i * gap_x + 20
        fn(ax, gx, sym_y, s=1.55, z=32)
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
    for n in range(1, 15):
        if cnt.get(n, 0) != 1:
            conf.append(dict(kind="номер-не-один-раз", a=f"№{n}", b=f"{cnt.get(n, 0)} раз", area=0))
    ir = (R_NUM + 2) / S
    tent_hit = unary_union([gpoly(t["poly"]) for t in D["camp"].get("tents") or []]) if D["camp"].get("tents") else Polygon()
    hit = unary_union([roof_u, braz_u, well_u, cist_g, tent_hit])
    SH_OFF = (1.3, -1.3)
    road_u = unary_union([
        LineString(D["tract"]["pts"]).buffer(D["tract"]["w"] / 2),
        LineString(D["lane"]["pts"]).buffer(D["lane"]["w"] / 2),
    ])
    for i, (_, g, _) in enumerate(roof_gs):
        both = unary_union([g, affinity.translate(g, *SH_OFF)])
        inter = both.intersection(road_u).area
        gap = 0.0 if inter > 0.05 else both.distance(road_u)
        if gap < 2.0:
            conf.append(dict(kind="постройка/тень-на-полосе-дороги",
                             a=f"крыша {i} ({roof_gs[i][0]})",
                             b=f"зазор {gap:.2f} м, пересечение {inter:.2f}",
                             area=round(inter, 2)))
    pls = [gpoly(p["poly"]) for p in D["plots"]]
    for i in range(len(pls)):
        for j in range(i + 1, len(pls)):
            ov = pls[i].intersection(pls[j]).area
            if ov > 0.3:
                conf.append(dict(kind="дворы-налезают", a=f"двор {i}", b=f"двор {j}", area=round(ov, 2)))
    for i, (_, g, _) in enumerate(roof_gs):
        for j in range(i + 1, len(roof_gs)):
            ov = g.intersection(roof_gs[j][1]).area
            if ov > 0.3:
                conf.append(dict(kind="крыши-налезают", a=f"крыша {i}", b=f"крыша {j}", area=round(ov, 2)))
    for ic in icons:
        disc = Point(*ic["m"]).buffer(ir)
        a1 = disc.intersection(hit).area
        if a1 > 0.15: conf.append(dict(kind="маркер-на-крыше/жаровне/колодце", a=ic["name"], b="постройки", area=round(a1, 2)))
        a2 = disc.intersection(water_g).area
        if a2 > 0.4: conf.append(dict(kind="маркер-на-воде", a=ic["name"], b="море", area=round(a2, 2)))
    for n, ln in leaders:
        core = LineString(list(ln.interpolate(0).coords) + list(ln.interpolate(max(0, ln.length - 1.0)).coords))
        if ln.length > 12: conf.append(dict(kind="длинная-выноска", a=f"№{n}", b=f"{ln.length:.1f} м", area=0))
        if core.length > 0.5 and core.intersects(build_u.difference(Point(*ln.coords[-1]).buffer(1.2))):
            conf.append(dict(kind="выноска-через-крышу", a=f"№{n}", b="крыша", area=0))
    nconf = len(conf)
    txt = f"== карта Мыса Огней (v1): конфликтов {nconf} =="
    for c in conf:
        txt += f"\n- {c['kind']}: {c.get('a')} × {c.get('b')}  area={c.get('area')}"
    open(os.path.join(HERE, "overlap-check", "report-city-mys-ogney.txt"), "w").write(txt + "\n")
    print(txt)
    out = os.path.join(HERE, "city-art"); os.makedirs(out, exist_ok=True)
    fn = os.path.join(out, "mys-ogney.png")
    fig.savefig(fn, dpi=100); plt.close(fig)
    im = Image.open(fn).convert("RGB")
    if im.size != (W, H): im = im.resize((W, H), Image.LANCZOS)
    im.save(fn); im.save(os.path.join(out, "mys-ogney-full.jpg"), quality=90)
    im.resize((2000, int(2000 * H / W)), Image.LANCZOS).save(os.path.join(out, "mys-ogney-preview.jpg"), quality=90)
    print(f"wrote {W}×{H}  S={S:.3f} px/m  conflicts={nconf}")
    return conf

if __name__ == "__main__":
    render(do_audit="--audit" in sys.argv)
