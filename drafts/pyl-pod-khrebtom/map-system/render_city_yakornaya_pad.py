#!/usr/bin/env python3
"""Карта Якорной Пади, v1 (черновик кампании «Пыль под Хребтом», не канон).
Данные: cities/yakornaya-pad-city.json (метры, x — восток, y — север; север вверху; (0;0) — вершина излома тракта).
Выход: city-art/yakornaya-pad.png (2825×1332), -full.jpg, -preview.jpg; overlap-check/report-city-yakornaya-pad.txt
  python render_city_yakornaya_pad.py [--audit]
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

D = json.load(open(os.path.join(HERE, "cities", "yakornaya-pad-city.json")))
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
def P_(c): return gpoly(c)
roof_gs = [(r["kind"], gpoly(r["poly"]), r["ang"]) for r in D["roofs"]]
roof_u = unary_union([g for _, g, _ in roof_gs])
hull_g = gpoly(D["hull"]["poly"])
pond_g = gpoly(D["pond"])
coal_u = unary_union([Point(*c["c"]).buffer(c["r"]) for c in D["coal"]])
well_u = unary_union([Point(*w["c"]).buffer(w["r"] + 0.6) for w in D["wells"]])
stack_u = unary_union([gpoly(s["poly"]) for s in D["stacks"]] + [Point(*a["c"]).buffer(2.2) for a in D["anchors"]])
sect_u = unary_union([gpoly(s["poly"]) for s in D["sections"]] + [gpoly(D["gantry_sec"])])
build_u = unary_union([roof_u, hull_g])
yard_g = gpoly(D["yard"]["poly"])
plot_u = unary_union([gpoly(p["poly"]) for p in D["plots"]] + [gpoly(D["inn_yard"]), gpoly(D["artel_yard"])])
tract_g = LineString(D["tract"]["pts"]).buffer(D["tract"]["w"] / 2)
plaza_g = gpoly(D["plaza"])
water_g = pond_g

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

def raster_base():
    rs = np.random.RandomState(31)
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
    n2 = gaussian_filter(rs.randn(H, W), 15); n2 /= n2.std() + 1e-6
    n3 = gaussian_filter(rs.randn(H, W), 3)
    A = np.array([190, 180, 130], np.float32); B = np.array([166, 168, 116], np.float32); Cc = np.array([204, 186, 140], np.float32)
    tb = np.clip(0.5 + 0.35 * n1, 0, 1)[..., None]; tc = np.clip(0.5 + 0.3 * n2, 0, 1)[..., None]
    land = A * (1 - tb) + B * tb
    land = land * (1 - tc * 0.55) + Cc * (tc * 0.55)
    land += (n3 * 20)[..., None] * np.array([1, 1, .7])
    # пыль деревни: дворы, площадь, улицы
    vil = gaussian_filter(mask(unary_union([plot_u.buffer(3), plaza_g.buffer(4), tract_g.buffer(3)])), 7) * win
    land = land * (1 - vil[..., None] * 0.35) + np.array([196, 182, 144], np.float32) * (vil[..., None] * 0.35)
    # разборочный двор и горны — утоптанная ржаво-серая земля, сажа
    ind = gaussian_filter(mask(unary_union([yard_g.buffer(5), gpoly(D["forge_yard"]).buffer(6), coal_u.buffer(9)])), 9) * win
    land = land * (1 - ind[..., None] * 0.6) + np.array([164, 146, 118], np.float32) * (ind[..., None] * 0.6)
    soot = gaussian_filter(mask(unary_union([gpoly(D["forge_yard"]), coal_u.buffer(4)])), 14) * win
    land = land * (1 - soot[..., None] * 0.35) + np.array([112, 102, 90], np.float32) * (soot[..., None] * 0.35)
    rust = gaussian_filter(mask(unary_union([gpoly(s) for s in D["slag"]]).buffer(8)), 12) * win
    land = land * (1 - rust[..., None] * 0.4) + np.array([150, 112, 80], np.float32) * (rust[..., None] * 0.4)
    img = img * (1 - win[..., None]) + land * win[..., None]
    return np.clip(img, 0, 255).astype(np.uint8)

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

def glyph_stack(ax, x, y, s=1.0, z=32, fc="#7a4e34"):
    for k in range(3):
        ax.add_patch(Rectangle((x - 9 * s + k * 1.5 * s, y - 6 * s + k * 4 * s), 18 * s - k * 3 * s, 4 * s,
                               fc=fc if k != 1 else "#8e6446", ec="#2a1a10", lw=0.8, zorder=z + k * 0.01))

def glyph_coal(ax, x, y, s=1.0, z=32):
    ax.add_patch(Circle((x, y), 7.5 * s, fc="#5a5048", ec="#241e1a", lw=1.0, zorder=z))
    ax.add_patch(Circle((x, y), 4.4 * s, fc="#2a2420", ec="none", zorder=z + 0.1))
    ax.add_patch(Circle((x + 0.8 * s, y + 0.6 * s), 1.6 * s, fc="#b0602c", ec="none", zorder=z + 0.2))

def glyph_gate(ax, x, y, s=1.0, z=32, ang=0.0):
    a = math.radians(ang); ux, uy = math.cos(a), math.sin(a)
    for k in (-1, 1):
        ax.add_patch(Rectangle((x + k * ux * 7 * s - 2.4 * s, y + k * uy * 7 * s - 2.4 * s), 4.8 * s, 4.8 * s,
                               fc="#4a3420", ec="#1e1208", lw=0.8, zorder=z + 0.1))
    ax.plot([x - ux * 7 * s, x + ux * 7 * s], [y - uy * 7 * s, y + uy * 7 * s], color="#6a4a2a", lw=2.2 * s, zorder=z)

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

ROOF_COL = {"house": ["#8a6a4c", "#7e6046", "#957458", "#86684e"], "shed": ["#9a8462", "#8e7a5a"],
            "inn": ["#7c4c36"], "stable": ["#8e7458"], "warehouse": ["#5e5650"], "weigh": ["#80603e"],
            "artel": ["#74583e"], "chest": ["#5a4a3a"], "forge": ["#585048"], "yard_shed": ["#6e665a"], "barn": ["#8a7458"]}

def render(do_audit=False):
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    ax.imshow(raster_base(), origin="upper", extent=(0, W, 0, H), zorder=0, interpolation="bilinear")
    rr = random.Random(5)
    title = D["meta"]["title"]; sub = D["meta"]["subtitle"]

    # ---- бурьян и пустыри ----
    for i, wd in enumerate(D["weeds"]):
        g = gpoly(wd)
        poly_patch(ax, g, fc="#a8945c", ec="none", alpha=0.55, zorder=1.2)
        minx, miny, maxx, maxy = g.bounds
        r2 = random.Random(70 + i)
        for _ in range(int(g.area / 7)):
            x, y = r2.uniform(minx, maxx), r2.uniform(miny, maxy)
            if not g.contains(Point(x, y)): continue
            cx, cy = P(x, y)
            for k in (-1, 0, 1):
                ax.plot([cx, cx + k * 3.2], [cy, cy + 7 + r2.uniform(0, 3)], color="#6a6234", lw=0.9, zorder=1.25)
    # пятна травы и кочки по полю
    r3 = random.Random(9)
    for _ in range(420):
        x, y = r3.uniform(XM0, XM1), r3.uniform(YM0, YM1)
        p = Point(x, y)
        if p.distance(unary_union([plot_u, yard_g, tract_g, plaza_g, pond_g])) < 3: continue
        cx, cy = P(x, y)
        col = r3.choice(["#8e9258", "#9a9a5e", "#7e8650", "#a69a60"])
        for k in (-1, 0, 1):
            ax.plot([cx, cx + k * 2.6], [cy, cy + 5 + r3.uniform(0, 2.5)], color=col, lw=0.8, zorder=1.1, alpha=0.8)

    # ---- деревья и кусты ----
    for gi, grp in enumerate(D["trees"]):
        for (x, y, r) in grp:
            cx, cy = P(x, y); R = r * S
            ax.add_patch(Circle((cx + R * 0.28, cy - R * 0.28), R, fc="#2c2a1c", ec="none", alpha=0.32, zorder=2.0))
        for (x, y, r) in grp:
            cx, cy = P(x, y); R = r * S
            ax.add_patch(Circle((cx, cy), R, fc=["#6c784c", "#61704a", "#748050"][(gi + int(x)) % 3], ec="#3a3e26", lw=0.9, zorder=2.1))
            ax.add_patch(Circle((cx - R * 0.28, cy + R * 0.3), R * 0.45, fc="#8a9462", ec="none", alpha=0.6, zorder=2.12))
    for (x, y, r) in D["bushes"]:
        cx, cy = P(x, y); R = r * S
        ax.add_patch(Circle((cx + R * 0.25, cy - R * 0.25), R, fc="#2c2a1c", ec="none", alpha=0.25, zorder=2.0))
        ax.add_patch(Circle((cx, cy), R, fc="#7c8452", ec="#40442a", lw=0.6, zorder=2.05))

    # ---- участки, гряды ----
    for p in D["plots"]:
        poly_patch(ax, p["poly"], fc="#c8bc8e", ec="#7a6448", lw=0.9, alpha=0.55, zorder=2.4)
        poly_patch(ax, p["poly"], fc="none", ec="#6e5638", lw=0.9, zorder=2.45)
    for yk in ("inn_yard", "artel_yard"):
        poly_patch(ax, D[yk], fc="#c4b48a", ec="#6e5638", lw=1.0, alpha=0.75, zorder=2.45)
    for b in D["beds"]:
        g = gpoly(b["poly"])
        poly_patch(ax, g, fc="#8c7c58", ec="#5a4a30", lw=0.6, zorder=2.6)
        a = math.radians(b["ang"]); ux, uy = math.cos(a), math.sin(a); c = g.centroid
        for k in np.linspace(-2.0, 2.0, 5):
            ln = LineString([(c.x + uy * k - ux * 8, c.y - ux * k - uy * 8), (c.x + uy * k + ux * 8, c.y - ux * k + uy * 8)]).intersection(g.buffer(-0.4))
            if not ln.is_empty and ln.geom_type == "LineString":
                ax.plot(*zip(*PP(list(ln.coords))), color="#6e7a44", lw=1.4, zorder=2.62)

    # ---- тропы ----
    for pth in D["paths"]:
        sm = smooth(pth, 8)
        ax.plot(*zip(*PP(sm)), color="#a08a64", lw=2.4, zorder=2.7, alpha=0.75, solid_capstyle="round")
        ax.plot(*zip(*PP(sm)), color="#cdb98e", lw=1.0, zorder=2.71, alpha=0.8, ls=(0, (5, 3)))

    # ---- колея к Лому: две колеи и набитая земля ----
    kp = smooth(D["kolea"]["pts"], 10); kw = D["kolea"]["w"]
    ax.plot(*zip(*PP(kp)), color="#b8a27a", lw=kw * S, zorder=2.8, solid_capstyle="round", alpha=0.85)
    kl = LineString(kp)
    for off in (-1.1, 1.1):
        o = kl.parallel_offset(off, "left")
        if o.geom_type == "LineString":
            ax.plot(*zip(*PP(list(o.coords))), color="#6a5236", lw=1.6, zorder=2.82)
    # ---- тракт, площадь, задняя улица ----
    tp = smooth(D["tract"]["pts"], 4); tw = D["tract"]["w"]
    poly_patch(ax, plaza_g.buffer(0.6), fc="#8a7454", ec="none", zorder=2.85)
    ax.plot(*zip(*PP(tp)), color="#8a7454", lw=(tw + 1.2) * S, zorder=2.86, solid_capstyle="butt", solid_joinstyle="round")
    bp = smooth(D["back_street"]["pts"], 8); bw = D["back_street"]["w"]
    ax.plot(*zip(*PP(bp)), color="#8a7454", lw=(bw + 1.0) * S, zorder=2.86, solid_capstyle="round", solid_joinstyle="round")
    poly_patch(ax, plaza_g, fc="#d6c49a", ec="none", zorder=2.9)
    ax.plot(*zip(*PP(tp)), color="#d8c69c", lw=tw * S, zorder=2.91, solid_capstyle="butt", solid_joinstyle="round")
    ax.plot(*zip(*PP(bp)), color="#d0bc92", lw=bw * S, zorder=2.91, solid_capstyle="round", solid_joinstyle="round")
    tl = LineString(tp)
    for off in (-1.4, 1.4):
        o = tl.parallel_offset(off, "left", join_style=1)
        for q in ([o] if o.geom_type == "LineString" else list(getattr(o, "geoms", []))):
            ax.plot(*zip(*PP(list(q.coords))), color="#b49e74", lw=1.0, zorder=2.92, alpha=0.8)
    poly_patch(ax, D["scale_pad"], fc="#8a8276", ec="#2a241c", lw=1.0, zorder=2.95)
    sp = gpoly(D["scale_pad"]).centroid; spx, spy = P(sp.x, sp.y)
    ax.plot([spx - 6, spx + 6], [spy, spy], color="#2a241c", lw=1.0, zorder=2.96)

    # ---- околица (№20) ----
    for part in D["okolina"]["parts"]:
        ls = LineString(part)
        ax.plot(*zip(*PP(part)), color="#5e4428", lw=2.2, zorder=3.0, solid_capstyle="round", solid_joinstyle="round")
        for d in np.arange(2, ls.length, 4.5):
            q = ls.interpolate(d); ax.add_patch(Circle(P(q.x, q.y), 2.0, fc="#3e2a16", ec="none", zorder=3.01))
    tln = LineString(D["tract"]["pts"])
    for gt in D["okolina"]["gates"]:
        x, y = gt["c"]
        if gt["name"] == "back":
            ln = LineString(D["back_street"]["pts"])
        else:
            ln = tln
        d = ln.project(Point(x, y)); q0 = ln.interpolate(max(0, d - 1)); q1 = ln.interpolate(d + 1)
        ang = math.degrees(math.atan2(q1.y - q0.y, q1.x - q0.x)) + 90
        a = math.radians(ang); half = (D["tract"]["w"] / 2 + 1.2) if gt["name"] != "back" else 3.4
        for k in (-1, 1):
            px_, py_ = P(x + math.cos(a) * half * k, y + math.sin(a) * half * k)
            ax.add_patch(Rectangle((px_ - 4.5, py_ - 4.5), 9, 9, fc="#4a3420", ec="#1e1208", lw=1.0, zorder=3.3))

    # ---- кладбище (№19), без часовни ----
    poly_patch(ax, D["cemetery"]["poly"], fc="#b4ac84", ec="none", alpha=0.7, zorder=2.5)
    cg = gpoly(D["cemetery"]["poly"])
    ax.plot(*zip(*PP(list(cg.exterior.coords))), color="#5e4428", lw=1.8, zorder=3.0)
    for d in np.arange(0, cg.exterior.length, 4):
        q = cg.exterior.interpolate(d); ax.add_patch(Circle(P(q.x, q.y), 1.6, fc="#3e2a16", ec="none", zorder=3.01))
    for (x, y) in D["cemetery"]["graves"]:
        cx, cy = P(x, y)
        ax.add_patch(Ellipse((cx, cy - 3), 2.0 * S, 1.1 * S, fc="#8e8262", ec="#4a3e2a", lw=0.7, zorder=3.05))
        ax.add_patch(Rectangle((cx - 2.2, cy + 1), 4.4, 6.5, fc="#6a5a44", ec="#2a2016", lw=0.6, zorder=3.06))

    # ---- скотные дворы (№16), загон (№17), стадо ----
    for c in D["cattle"]:
        g = gpoly(c["poly"])
        poly_patch(ax, g, fc="#ae9a72", ec="none", alpha=0.85, zorder=2.5)
        ax.plot(*zip(*PP(list(g.exterior.coords))), color="#5e4428", lw=1.6, zorder=3.0)
        for d in np.arange(0, g.exterior.length, 3.5):
            q = g.exterior.interpolate(d); ax.add_patch(Circle(P(q.x, q.y), 1.5, fc="#3e2a16", ec="none", zorder=3.01))
        hx, hy = P(*c["hay"])
        ax.add_patch(Circle((hx, hy), 2.6 * S, fc="#c8aa62", ec="#6a5428", lw=1.0, zorder=3.1))
        ax.add_patch(Circle((hx, hy), 1.4 * S, fc="none", ec="#8a7038", lw=0.8, zorder=3.11))
    pg = gpoly(D["pen"])
    poly_patch(ax, pg, fc="#b6a27a", ec="none", alpha=0.8, zorder=2.5)
    ax.plot(*zip(*PP(list(pg.exterior.coords))), color="#5e4428", lw=1.8, zorder=3.0)
    ax.plot(*zip(*PP(list(pg.buffer(-1.0).exterior.coords))), color="#7e6444", lw=0.9, zorder=3.0)
    for (x, y) in D["herd"]:
        cx, cy = P(x, y); a = rr.uniform(0, 180)
        ax.add_patch(Ellipse((cx, cy), 2.4 * S, 1.2 * S, angle=a, fc="#5e4a36", ec="#2a1e12", lw=0.6, zorder=3.2))

    # ---- разборочный двор (№4): земля, забор ----
    yg = yard_g
    poly_patch(ax, yg, fc="#a8957a", ec="none", alpha=0.8, zorder=2.5)
    r4 = random.Random(44); minx, miny, maxx, maxy = yg.bounds
    for _ in range(160):
        x, y = r4.uniform(minx, maxx), r4.uniform(miny, maxy)
        if not yg.buffer(-1).contains(Point(x, y)): continue
        ax.add_patch(Circle(P(x, y), r4.uniform(0.8, 2.0), fc=r4.choice(["#7a5a40", "#8a6a4a", "#6a6058", "#94704e"]), ec="none", alpha=0.7, zorder=2.55))
    yl = yg.exterior
    gates = [Point(*g) for g in D["yard"]["gates"]]
    for d in np.arange(0, yl.length, 1.0):
        q = yl.interpolate(d); q2 = yl.interpolate(min(yl.length, d + 1.0))
        if min(q.distance(g) for g in gates) < 3.4: continue
        ax.plot(*zip(*PP([(q.x, q.y), (q2.x, q2.y)])), color="#4a3620", lw=2.6, zorder=3.0, solid_capstyle="butt")
    for d in np.arange(0, yl.length, 3.0):
        q = yl.interpolate(d)
        if min(q.distance(g) for g in gates) < 3.4: continue
        ax.add_patch(Rectangle((P(q.x, q.y)[0] - 2.2, P(q.x, q.y)[1] - 2.2), 4.4, 4.4, fc="#2e1e10", ec="none", zorder=3.02))
    for g in gates:
        x, y = g.x, g.y
        for k in (-1, 1):
            # столбы ворот — по обе стороны проёма вдоль забора
            dd = yl.project(g); qq = yl.interpolate(dd + k * 3.6)
            ax.add_patch(Rectangle((P(qq.x, qq.y)[0] - 4.5, P(qq.x, qq.y)[1] - 4.5), 9, 9, fc="#4a3420", ec="#1e1208", lw=1.0, zorder=3.3))
    # двор горнов
    poly_patch(ax, D["forge_yard"], fc="#8e8274", ec="none", alpha=0.55, zorder=2.5)

    # ---- пруд-отстойник (№22) ----
    poly_patch(ax, pond_g.buffer(1.6), fc="#94866a", ec="none", zorder=2.6)
    poly_patch(ax, pond_g, fc="#7c9492", ec="#465c5a", lw=1.4, zorder=2.65)
    c = pond_g.centroid
    for k, dy in enumerate((-2.0, 0.6, 3.0)):
        x0_, y0_ = P(c.x - 6 + k * 2, c.y + dy)
        ax.plot([x0_, x0_ + 10 * (1 + 0.3 * k)], [y0_, y0_ + 1], color="#a8bcb8", lw=1.0, zorder=2.66)
    ax.plot(*zip(*PP(D["paths"][2][-2:])), color="#7a6a50", lw=1.0, zorder=2.7)

    # ---- шлаковые отвалы (№11) ----
    for i, s_ in enumerate(D["slag"]):
        g = gpoly(s_)
        poly_patch(ax, affinity.translate(g, 1.2, -1.2), fc="#241e1a", ec="none", alpha=0.35, zorder=3.3)
        poly_patch(ax, g, fc="#5e5652", ec="#2a2420", lw=1.0, zorder=3.35)
        poly_patch(ax, g.buffer(-1.6), fc="#6e6660", ec="none", zorder=3.36)
        r5 = random.Random(500 + i); minx, miny, maxx, maxy = g.bounds
        for _ in range(int(g.area / 1.8)):
            x, y = r5.uniform(minx, maxx), r5.uniform(miny, maxy)
            if not g.contains(Point(x, y)): continue
            ax.add_patch(Circle(P(x, y), r5.uniform(0.8, 1.8), fc=r5.choice(["#3a3430", "#8a5a3a", "#4a4440", "#7a7068"]), ec="none", zorder=3.37))
    # ---- угольные ямы (№10) и дровяник ----
    for i, cp in enumerate(D["coal"]):
        cx, cy = P(*cp["c"]); R = cp["r"] * S
        ax.add_patch(Circle((cx + 3, cy - 3), R * 1.15, fc="#241e1a", ec="none", alpha=0.3, zorder=3.3))
        ax.add_patch(Circle((cx, cy), R * 1.12, fc="#7a6a54", ec="#3a2e22", lw=1.0, zorder=3.35))
        ax.add_patch(Circle((cx, cy), R * 0.82, fc="#4a4038", ec="#241e1a", lw=1.0, zorder=3.36))
        ax.add_patch(Circle((cx, cy), R * 0.45, fc="#2a2420", ec="none", zorder=3.37))
        if cp["burning"]:
            ax.add_patch(Circle((cx + 2, cy + 1), R * 0.16, fc="#b8642c", ec="none", zorder=3.38))
    for wp in D["woodpile"]:
        g = gpoly(wp)
        poly_patch(ax, affinity.translate(g, 0.8, -0.8), fc="#241e1a", ec="none", alpha=0.35, zorder=3.3)
        poly_patch(ax, g, fc="#9a7a52", ec="#3a2a18", lw=0.9, zorder=3.35)
        mrr = list(g.exterior.coords)
        for t in np.linspace(0.15, 0.85, 5):
            a_ = (mrr[0][0] + (mrr[1][0] - mrr[0][0]) * t, mrr[0][1] + (mrr[1][1] - mrr[0][1]) * t)
            b_ = (mrr[3][0] + (mrr[2][0] - mrr[3][0]) * t, mrr[3][1] + (mrr[2][1] - mrr[3][1]) * t)
            ax.plot(*zip(*PP([a_, b_])), color="#5a4228", lw=0.8, zorder=3.36)

    # ---- штабеля (№8), якоря, ряд ветоши (№13) ----
    SC = {"iron": ("#7a4e34", "#4a2a18"), "copper": ("#6e8066", "#3a4a36"), "plank": ("#a88a5c", "#5a4226"), "chain": ("#5a5650", "#2a2826")}
    for s_ in D["stacks"]:
        g = gpoly(s_["poly"]); fc, ec = SC[s_["kind"]]
        poly_patch(ax, affinity.translate(g, 1.0, -1.0), fc="#241e1a", ec="none", alpha=0.4, zorder=3.5)
        poly_patch(ax, g, fc=fc, ec="#1e140c", lw=1.0, zorder=3.55)
        a = math.radians(s_["ang"]); ux, uy = math.cos(a), math.sin(a); c = g.centroid
        if s_["kind"] in ("iron", "plank", "copper"):
            for k in np.linspace(-1.6, 1.6, 4 if s_["kind"] != "plank" else 5):
                ln = LineString([(c.x - uy * k - ux * 9, c.y + ux * k - uy * 9), (c.x - uy * k + ux * 9, c.y + ux * k + uy * 9)]).intersection(g.buffer(-0.3))
                if not ln.is_empty and ln.geom_type == "LineString":
                    ax.plot(*zip(*PP(list(ln.coords))), color=ec, lw=0.9, zorder=3.56)
        else:
            for k in np.linspace(-3.2, 3.2, 6):
                ax.add_patch(Circle(P(c.x + ux * k, c.y + uy * k), 0.9 * S, fc="none", ec="#cfc6b4", lw=1.0, zorder=3.56))
    for an in D["anchors"]:
        cx, cy = P(*an["c"]); a = math.radians(an["a"] + 90); ux, uy = math.cos(a), math.sin(a)
        L = 2.4 * S
        ax.plot([cx - ux * L, cx + ux * L], [cy - uy * L, cy + uy * L], color="#2a1e14", lw=2.4, zorder=3.6)
        arc_c = (cx - ux * L * 0.55, cy - uy * L * 0.55)
        th = np.linspace(a + math.pi / 2 + 0.3, a + 3 * math.pi / 2 - 0.3, 14)
        ax.plot(arc_c[0] + np.cos(th) * L * 0.6, arc_c[1] + np.sin(th) * L * 0.6, color="#2a1e14", lw=2.2, zorder=3.6)
        ax.add_patch(Circle((cx + ux * L * 1.15, cy + uy * L * 1.15), 2.6, fc="none", ec="#2a1e14", lw=1.6, zorder=3.6))
        ax.plot([cx + ux * L * 0.6 - uy * 5, cx + ux * L * 0.6 + uy * 5], [cy + uy * L * 0.6 + ux * 5, cy + uy * L * 0.6 - ux * 5], color="#2a1e14", lw=1.8, zorder=3.6)
    ax.plot(*zip(*PP(D["rag_line"])), color="#5a4630", lw=1.0, zorder=3.5)
    for rg in D["rags"]:
        cx, cy = P(*rg["c"])
        if rg["kind"] == "coil":
            ax.add_patch(Circle((cx, cy), 1.5 * S, fc="#a68e64", ec="#4a3820", lw=0.9, zorder=3.55))
            ax.add_patch(Circle((cx, cy), 0.8 * S, fc="none", ec="#5a4428", lw=0.8, zorder=3.56))
            ax.add_patch(Circle((cx, cy), 0.3 * S, fc="#5a4428", ec="none", zorder=3.56))
        elif rg["kind"] == "canvas":
            ax.add_patch(Rectangle((cx - 1.7 * S, cy - 1.2 * S), 3.4 * S, 2.4 * S, angle=0, fc="#d2c8ac", ec="#5a4e38", lw=0.9, zorder=3.55))
            ax.plot([cx - 1.7 * S, cx + 1.7 * S], [cy, cy], color="#8a8068", lw=0.7, zorder=3.56)
        else:
            stone_poly(ax, cx, cy, 1.5 * S, "#958a76", ec="#4a3e2e", lw=0.8, z=3.55, seed=int(cx))

    # ---- нетронутые секции (№21), секция на катках, козлы (№9) ----
    def hull_piece(g, ribs, z, fc="#6a4a34"):
        poly_patch(ax, affinity.translate(g, 1.6, -1.6), fc="#1e1610", ec="none", alpha=0.42, zorder=z - 0.05)
        poly_patch(ax, g, fc=fc, ec="#1e120a", lw=1.6, zorder=z)
        inner = g.buffer(-1.1)
        poly_patch(ax, inner, fc="#8c6c4c", ec="none", zorder=z + 0.01)
        for rb in ribs:
            ln = LineString(rb).intersection(g)
            if not ln.is_empty and ln.geom_type == "LineString":
                ax.plot(*zip(*PP(list(ln.coords))), color="#3a2414", lw=1.8, zorder=z + 0.02)
    for sc in D["sections"]:
        hull_piece(gpoly(sc["poly"]), sc["ribs"], 3.7, fc="#5e4634")
    for rl in D["rollers"]:
        ax.plot(*zip(*PP(rl)), color="#5a4a36", lw=4.0, zorder=3.6, solid_capstyle="round")
        ax.plot(*zip(*PP(rl)), color="#9a8462", lw=1.6, zorder=3.61, solid_capstyle="round")
    gsec = gpoly(D["gantry_sec"])
    hull_piece(gsec, [[[x, -26.0], [x, -16.0]] for x in np.arange(-106, -93, 2.6)], 3.7)
    gb = D["gantry"]["beam"]; span = D["gantry"]["span"]
    for (lx_, ly_) in D["gantry"]["legs"]:
        a0 = P(lx_ - span / 2, ly_); a1 = P(lx_ + span / 2, ly_)
        ax.plot([a0[0], a1[0]], [a0[1], a1[1]], color="#2e1e10", lw=3.0, zorder=3.9, solid_capstyle="round")
        for e in (a0, a1):
            ax.add_patch(Rectangle((e[0] - 3, e[1] - 3), 6, 6, fc="#2e1e10", ec="none", zorder=3.91))
    ax.plot(*zip(*PP(gb)), color="#2e1e10", lw=4.2, zorder=3.92, solid_capstyle="round")
    ax.plot(*zip(*PP(gb)), color="#8a6a44", lw=1.6, zorder=3.93, solid_capstyle="round")
    pcx, pcy = P(-99, -21)
    ax.add_patch(Circle((pcx, pcy), 5.0, fc="#c8b088", ec="#2e1e10", lw=1.6, zorder=3.94))
    ax.plot([pcx, pcx], [pcy - 5, pcy - 16], color="#2e1e10", lw=1.2, zorder=3.94)

    # ---- лежачий остов (№7): морской корпус, киль, шпангоуты ----
    hg = hull_g
    poly_patch(ax, affinity.translate(hg, 2.2, -2.2), fc="#1e1610", ec="none", alpha=0.42, zorder=4.4)
    poly_patch(ax, hg, fc="#5e4230", ec="#1a0f08", lw=2.2, zorder=4.5)
    hin = hg.buffer(-1.3)
    poly_patch(ax, hin, fc="#8a6a4a", ec="none", zorder=4.51)
    # обшивка на носу и корме: продольные пояса
    for off in (-2.2, 0.0, 2.2):
        kl_ = LineString(D["hull"]["keel"]).parallel_offset(off, "left") if off else LineString(D["hull"]["keel"])
        ln = kl_.intersection(hin)
        for q in ([ln] if ln.geom_type == "LineString" else list(getattr(ln, "geoms", []))):
            if q.length > 1: ax.plot(*zip(*PP(list(q.coords))), color="#6a4a32", lw=0.8, zorder=4.52)
    for rb in D["hull"]["ribs"]:
        ln = LineString(rb).intersection(hg)
        if not ln.is_empty and ln.geom_type == "LineString":
            ax.plot(*zip(*PP(list(ln.coords))), color="#3a2414", lw=2.2, zorder=4.53)
    ax.plot(*zip(*PP(D["hull"]["keel"])), color="#24160c", lw=3.4, zorder=4.54, solid_capstyle="round")
    # пролом в борту (где начали резать)
    kc = LineString(D["hull"]["keel"]).interpolate(0.3, normalized=True)
    ax.add_patch(Ellipse(P(kc.x, kc.y + 2.6), 4.0 * S, 1.6 * S, angle=-12, fc="#3a2a1e", ec="#1a0f08", lw=1.0, zorder=4.55))

    # ---- постройки ----
    cols = {}
    for i, (kind, g, ang) in enumerate(roof_gs):
        pal = ROOF_COL[kind]; base = pal[i % len(pal)]
        z = 6.0 if kind not in ("shed", "chest") else 5.8
        roof(ax, g, ang, base, z=z, ridge=kind not in ("chest",))
        # значков, точек и квадратов на крышах нет
    # печать склада — маленький знак на земле у двери (к тракту), не на крыше
    for kind, g, ang in roof_gs:
        if kind != "warehouse":
            continue
        from shapely.ops import nearest_points as _np
        q = _np(g, tract_g)[0]
        c = g.centroid
        dx, dy = q.x - c.x, q.y - c.y
        L = math.hypot(dx, dy) or 1
        px, py = q.x + dx / L * 1.4, q.y + dy / L * 1.4
        cx, cy = P(px, py)
        ax.add_patch(Circle((cx, cy), 4.2, fc="#8a2e24", ec="#3a120c", lw=0.9, zorder=3.15))
        ax.add_patch(Circle((cx, cy), 1.8, fc="none", ec="#e0b080", lw=0.7, zorder=3.16))
    # дым горнов и ям — лёгкий, сносит на северо-восток
    for i, (x, y) in enumerate(D["smoke"]):
        for k in range(4):
            cx, cy = P(x + 2.5 + k * 3.4, y + 2.0 + k * 3.0)
            ax.add_patch(Circle((cx, cy), (1.6 + k * 0.9) * S, fc="#9a948a", ec="none", alpha=0.22 - k * 0.04, zorder=7.0))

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
    rowh_p = avail * 0.42 / max(1, n_prows - 1)
    rowh_f = avail * 0.58 / max(1, n_frows - 1)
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
    labels_g = (("колодец", glyph_well), ("штабель лома", glyph_stack), ("угольная яма", glyph_coal))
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
    for n in range(1, 24):
        if cnt.get(n, 0) != 1:
            conf.append(dict(kind="номер-не-один-раз", a=f"№{n}", b=f"{cnt.get(n, 0)} раз", area=0))
    ir = (R_NUM + 2) / S
    hit = unary_union([roof_u, hull_g, coal_u, well_u, stack_u, sect_u])
    SH_OFF = (1.3, -1.3)
    road_u = unary_union([
        LineString(D["tract"]["pts"]).buffer(D["tract"]["w"] / 2),
        LineString(D["kolea"]["pts"]).buffer(D["kolea"]["w"] / 2),
        LineString(D["back_street"]["pts"]).buffer(D["back_street"]["w"] / 2),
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
    for ic in icons:
        disc = Point(*ic["m"]).buffer(ir)
        a1 = disc.intersection(hit).area
        if a1 > 0.15: conf.append(dict(kind="маркер-на-крыше/яме/штабеле", a=ic["name"], b="постройки", area=round(a1, 2)))
        a2 = disc.intersection(water_g).area
        if a2 > 0.4: conf.append(dict(kind="маркер-на-воде", a=ic["name"], b="пруд", area=round(a2, 2)))
    for n, ln in leaders:
        core = LineString(list(ln.interpolate(0).coords) + list(ln.interpolate(max(0, ln.length - 1.0)).coords))
        if ln.length > 12: conf.append(dict(kind="длинная-выноска", a=f"№{n}", b=f"{ln.length:.1f} м", area=0))
        if core.length > 0.5 and core.intersects(build_u.difference(Point(*ln.coords[-1]).buffer(1.2))):
            conf.append(dict(kind="выноска-через-крышу", a=f"№{n}", b="крыша", area=0))
    nconf = len(conf)
    txt = f"== карта Якорной Пади (v1): конфликтов {nconf} =="
    for c in conf:
        txt += f"\n- {c['kind']}: {c.get('a')} × {c.get('b')}  area={c.get('area')}"
    open(os.path.join(HERE, "overlap-check", "report-city-yakornaya-pad.txt"), "w").write(txt + "\n")
    print(txt)
    out = os.path.join(HERE, "city-art"); os.makedirs(out, exist_ok=True)
    fn = os.path.join(out, "yakornaya-pad.png")
    fig.savefig(fn, dpi=100); plt.close(fig)
    im = Image.open(fn).convert("RGB")
    if im.size != (W, H): im = im.resize((W, H), Image.LANCZOS)
    im.save(fn); im.save(os.path.join(out, "yakornaya-pad-full.jpg"), quality=90)
    im.resize((2000, int(2000 * H / W)), Image.LANCZOS).save(os.path.join(out, "yakornaya-pad-preview.jpg"), quality=90)
    print(f"wrote {W}×{H}  S={S:.3f} px/m  conflicts={nconf}")
    return conf

if __name__ == "__main__":
    render(do_audit="--audit" in sys.argv)
