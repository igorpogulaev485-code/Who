#!/usr/bin/env python3
"""Карта руин береговой крепости, v2 (черновик, не канон).
Данные: cities/ruiny-beregovoy-kreposti-city.json (метры, x — восток, y — север; север вверху).
Выход: city-art/ruiny-beregovoy-kreposti.png (2825×1332), -full.jpg, -preview.jpg; overlap-check/report-city-ruiny-kr.txt
  python render_city_ruiny_kr.py [--audit]
Не меняет другие render_city_*.py, build_layout.py и layout.json.
"""
import json, math, os, sys, random
import numpy as np
import matplotlib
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

D = json.load(open(os.path.join(HERE, "cities", "ruiny-beregovoy-kreposti-city.json")))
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
sea_g = gpoly(D["coast"]["sea"]).intersection(map_box)
wall_gs = [gpoly(w["poly"]) for w in D["walls"]]
wall_u = unary_union(wall_gs)
tower_shells = [gpoly(p) for t in D["towers"] for p in t["shell"]]
tower_u = unary_union(tower_shells)
donjon_g = gpoly(D["donjon"]["outer"])
barr_walls = [gpoly(p) for b in D["barracks"] for p in b["walls"] + b["parts"]]
barr_u = unary_union(barr_walls)
pit_gs = [gpoly(p["poly"]) for p in D["pits"]]
pit_u = unary_union(pit_gs)
well_c, well_r = D["well"]["c"], D["well"]["r"]
court_g = unary_union(wall_gs + tower_shells).convex_hull.buffer(-3)
build_u = unary_union([wall_u, tower_u, donjon_g, barr_u])

def poly_patch(ax, g_or_pts, **kw):
    if isinstance(g_or_pts, list):
        if len(g_or_pts) >= 3: ax.add_patch(MPoly(PP(g_or_pts), closed=True, **kw))
        return
    for q in as_polys(g_or_pts):
        ax.add_patch(MPoly(PP(list(q.exterior.coords)), closed=True, **kw))
        for r in q.interiors:   # дырки рисуем фоном не надо: используем только для колец через difference
            pass

def ring_patch(ax, g, **kw):
    """полигон с дырками — через Path"""
    from matplotlib.path import Path as MPath
    from matplotlib.patches import PathPatch
    for q in as_polys(g):
        verts, codes = [], []
        for rg in [q.exterior] + list(q.interiors):
            pts = PP(list(rg.coords))
            verts += pts; codes += [MPath.MOVETO] + [MPath.LINETO] * (len(pts) - 2) + [MPath.CLOSEPOLY]
        ax.add_patch(PathPatch(MPath(verts, codes), **kw))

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

def raster_base():
    rs = np.random.RandomState(29)
    par = np.array([236, 224, 192], np.float32)
    n = gaussian_filter(rs.randn((H + 7) // 4, (W + 7) // 4), 6); n = np.kron(n, np.ones((4, 4)))[:H, :W]
    img = np.zeros((H, W, 3), np.float32) + par + (n * 50)[..., None] * np.array([1, .9, .7])
    def mask(g):
        mk = Image.new("L", (W, H), 0); d = ImageDraw.Draw(mk)
        for q in as_polys(g):
            d.polygon([(x, H - y) for x, y in PP(list(q.exterior.coords))], fill=255)
        return np.asarray(mk, np.float32) / 255.0
    win = mask(map_box); seam = mask(sea_g) * win
    courtm = gaussian_filter(mask(court_g), 6) * win
    # тёплая трава, пятнами: тёплая, зеленее, сухая охра
    n1 = gaussian_filter(rs.randn(H, W), 40); n1 /= n1.std() + 1e-6
    n2 = gaussian_filter(rs.randn(H, W), 16); n2 /= n2.std() + 1e-6
    n3 = gaussian_filter(rs.randn(H, W), 3)
    A = np.array([194, 184, 132], np.float32); B = np.array([170, 174, 116], np.float32); Cc = np.array([206, 188, 140], np.float32)
    tb = np.clip(0.5 + 0.35 * n1, 0, 1)[..., None]; tc = np.clip(0.5 + 0.3 * n2, 0, 1)[..., None]
    land = A * (1 - tb) + B * tb
    land = land * (1 - tc * 0.55) + Cc * (tc * 0.55)
    land += (n3 * 22)[..., None] * np.array([1, 1, .7])
    # пыльный двор
    land = land * (1 - courtm[..., None] * 0.55) + np.array([186, 172, 136], np.float32) * (courtm[..., None] * 0.55)
    # песок пляжа: расстояние от моря
    from scipy.ndimage import distance_transform_edt
    dsea = distance_transform_edt(1 - (seam > 0.5)) / S       # метры до воды
    sand = np.clip(1 - (dsea - 6) / 14, 0, 1) * (1 - seam)
    sand = gaussian_filter(sand, 2)[..., None]
    land = land * (1 - sand) + (np.array([212, 198, 160], np.float32) + (n3 * 12)[..., None]) * sand
    # море: глубже к западу, светлее у отмели
    dl = distance_transform_edt(seam > 0.5) / S
    tdeep = np.clip(dl / 70, 0, 1)[..., None]
    seac = np.array([128, 140, 132], np.float32) * (1 - tdeep) + np.array([82, 98, 104], np.float32) * tdeep
    seac += (gaussian_filter(rs.randn(H, W), 14) * 9)[..., None]
    shoalm = np.clip(1 - dl / 9, 0, 1)[..., None] * seam[..., None]
    seac = seac * (1 - shoalm * 0.6) + np.array([164, 160, 136], np.float32) * (shoalm * 0.6)
    img = img * (1 - win[..., None]) + (land * (1 - seam[..., None]) + seac * seam[..., None]) * win[..., None]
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

def render(do_audit=False):
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    ax.imshow(raster_base(), origin="upper", extent=(0, W, 0, H), zorder=0, interpolation="bilinear")
    rr = random.Random(5)
    title = D["meta"]["title"]; sub = D["meta"]["subtitle"]

    # ---- море: длинные волны, плиты отмели, прибой ----
    for i in range(16):
        x0 = XM0 + 6 + i * 5.2
        ys = np.linspace(YM0, YM1, 50)
        pts = [P(x0 + 2.2 * math.sin((y + i * 23) / 17.0), y) for y in ys]
        xs_, ys_ = zip(*pts)
        ax.plot(xs_, ys_, color="#3e5058", lw=0.8, alpha=0.22, zorder=1.1)
    for q in D["rock_band"]:
        poly_patch(ax, q, fc="#5e5a50", ec="#2e2c26", lw=0.6, zorder=1.4)
    for rk in D["rocks"]:
        cx, cy = P(*rk["c"])
        stone_poly(ax, cx, cy, rk["r"] * S, "#6c675c" if rk["wet"] else "#958a76", lw=0.45, z=1.5, seed=int(cx * 7 + cy))
    for st in D["surf"]:
        pts = PP(st["pts"]); xs_, ys_ = zip(*pts)
        ax.plot(xs_, ys_, color="#f2ecdc", lw=st["w"] * 1.3, alpha=0.8, zorder=1.6, solid_capstyle="round")

    # ---- промоины ----
    for gl in D["gullies"]:
        sp = smooth(gl, 8); pts = PP(sp); xs_, ys_ = zip(*pts)
        ax.plot(xs_, ys_, color="#b9a77c", lw=4.2 * S * 0.55, alpha=0.75, zorder=1.8, solid_capstyle="round")
        ax.plot(xs_, ys_, color="#7d6a48", lw=1.6 * S * 0.55, alpha=0.85, zorder=1.81, solid_capstyle="round")
        for i in range(2, len(pts) - 2, 3):
            (x1, y1), (x2, y2) = pts[i - 1], pts[i + 1]
            dx, dy = x2 - x1, y2 - y1; L = math.hypot(dx, dy) or 1; nx, ny = -dy / L, dx / L
            for sgn in (1, -1):
                bx, by = pts[i][0] + nx * sgn * 3.0 * S * 0.55, pts[i][1] + ny * sgn * 3.0 * S * 0.55
                ax.plot([bx, bx + nx * sgn * 5], [by, by + ny * sgn * 5], color="#6a5a3c", lw=0.8, alpha=0.6, zorder=1.82)

    # ---- бурьян ----
    for wd in D["weeds"]:
        g = gpoly(wd["poly"])
        poly_patch(ax, g, fc="#7f7c4c" if wd["inside"] else "#8a8650", ec="none", alpha=0.55, zorder=1.9)
        minx, miny, maxx, maxy = g.bounds
        k = int(g.area / 6) + 4
        for _ in range(k):
            x, y = rr.uniform(minx, maxx), rr.uniform(miny, maxy)
            if not g.contains(Point(x, y)): continue
            px, py = P(x, y)
            for j in range(3):
                a = math.radians(60 + j * 30 + rr.uniform(-10, 10))
                ax.plot([px, px + math.cos(a) * 7], [py, py + math.sin(a) * 9], color="#5a5630", lw=0.9, alpha=0.8, zorder=1.95)

    # ---- тропы ----
    for pth in D["paths"]:
        sp = smooth(pth["pts"], 6); xs_, ys_ = zip(*PP(sp))
        if pth["kind"] == "court":
            ax.plot(xs_, ys_, color="#c2b088", lw=6, alpha=0.75, zorder=2.0, solid_capstyle="round")
        elif pth["kind"] == "trail":
            ax.plot(xs_, ys_, color="#c9b68c", lw=4.2, alpha=0.8, zorder=2.0, solid_capstyle="round")
            ax.plot(xs_, ys_, color="#8f7a52", lw=1.0, alpha=0.6, zorder=2.01, ls=(0, (4, 5)))
        else:
            ax.plot(xs_, ys_, color="#8f7a52", lw=1.4, alpha=0.65, zorder=2.0, ls=(0, (2, 4)))

    # ---- тракт, подход к воротам, колеи обхода ----
    tl = LineString(smooth(D["tract"]["pts"], 4))
    tp = tl.buffer(D["tract"]["w"] / 2, cap_style=2)
    poly_patch(ax, tp, fc="#d2bd8e", ec="#6f5c3a", lw=1.0, zorder=2.3)
    for off in (-1.5, 1.5):
        ln = tl.parallel_offset(off, "left")
        for g in ([ln] if ln.geom_type == "LineString" else list(ln.geoms)):
            xs_, ys_ = zip(*PP(list(g.coords)))
            ax.plot(xs_, ys_, color="#8d7650", lw=1.1, alpha=0.55, zorder=2.31)
    gp = smooth(D["gate_path"], 6); xs_, ys_ = zip(*PP(gp))
    ax.plot(xs_, ys_, color="#cdb887", lw=5.5 * S * 0.5, alpha=0.9, zorder=2.25, solid_capstyle="round")
    for rt in D["ruts"]:
        xs_, ys_ = zip(*PP(smooth(rt, 4)))
        ax.plot(xs_, ys_, color="#7d6a48", lw=1.6, alpha=0.75, zorder=2.2, ls=(0, (7, 3)))
    poly_patch(ax, D["rut_heap"]["poly"], fc="#8c7e66", ec="#3a342c", lw=0.6, zorder=2.4)
    for i, s_ in enumerate(D["rut_heap_stones"]):
        cx, cy = P(*s_["c"]); stone_poly(ax, cx, cy, s_["r"] * S, "#a59578", z=2.41, seed=100 + i)

    # ---- кусты группами, валуны ----
    for ci, cl in enumerate(D["bush_clusters"]):
        for bi, b in enumerate(cl):
            cx, cy = P(*b["c"]); R = b["r"] * S
            col = {"bush": "#6c7046", "scrub": "#7e7a4e", "thorn": "#5e6040"}[b["kind"]]
            ax.add_patch(Circle((cx + R * 0.18, cy - R * 0.22), R * 0.95, fc="#3a3a26", ec="none", alpha=0.28, zorder=2.6))
            rb = random.Random(ci * 31 + bi)
            for k in range(5):
                a = math.radians(k * 72 + rb.uniform(0, 40))
                ax.add_patch(Circle((cx + math.cos(a) * R * 0.32, cy + math.sin(a) * R * 0.32), R * rb.uniform(0.5, 0.7),
                                    fc=col, ec="#33361f", lw=0.5, zorder=2.62))
            ax.add_patch(Circle((cx - R * 0.2, cy + R * 0.2), R * 0.3, fc="#9a9a62", ec="none", alpha=0.5, zorder=2.63))
    for i, b in enumerate(D["boulders"]):
        cx, cy = P(*b["c"]); R = b["r"] * S
        ax.add_patch(Ellipse((cx + R * 0.25, cy - R * 0.3), R * 2.0, R * 1.4, fc="#3a3326", ec="none", alpha=0.3, zorder=2.64))
        stone_poly(ax, cx, cy, R, "#9c8f78", ec="#3a342c", lw=0.8, z=2.65, seed=200 + i)
        ax.add_patch(Ellipse((cx - R * 0.25, cy + R * 0.25), R * 0.8, R * 0.45, fc="#c4b698", ec="none", alpha=0.7, zorder=2.66))

    # ---- осыпи ----
    for i, sc in enumerate(D["scree"]):
        poly_patch(ax, sc["poly"], fc="#a39276", ec="#5a4e3c", lw=0.6, alpha=0.92, zorder=3.0)
        for j, st in enumerate(sc["stones"]):
            cx, cy = P(*st["c"]); stone_poly(ax, cx, cy, st["r"] * S, "#b3a284", ec="#40382c", lw=0.45, z=3.05, seed=i * 50 + j)

    # ---- тени построек (свет с северо-запада) ----
    sh_off = (1.8, -1.8)
    for g in wall_gs + tower_shells + [gpoly(p) for p in D["donjon"]["shell"]] + barr_walls:
        ring_patch(ax, affinity.translate(g, *sh_off), fc="#2a2418", ec="none", alpha=0.32, zorder=3.4)

    # ---- куртины ----
    for g in wall_gs:
        poly_patch(ax, g, fc="#9c896a", ec="#3a3024", lw=1.5, zorder=4.0)
        for q in as_polys(g.buffer(-1.6)):
            poly_patch(ax, q, fc="#b4a37f", ec="none", zorder=4.05)
        # кладка: короткие поперечные штрихи по верху стены
        mrr = g.minimum_rotated_rectangle
        cs = list(mrr.exterior.coords)
        e1 = math.dist(cs[0], cs[1]); e2 = math.dist(cs[1], cs[2])
        (a0, a1) = (cs[0], cs[1]) if e1 > e2 else (cs[1], cs[2])
        (b0, b1) = (cs[3], cs[2]) if e1 > e2 else (cs[0], cs[3])
        L = max(e1, e2); k = int(L / 4)
        for i in range(1, k):
            t = i / k
            p0 = (a0[0] + (a1[0] - a0[0]) * t, a0[1] + (a1[1] - a0[1]) * t)
            p1 = (b0[0] + (b1[0] - b0[0]) * t, b0[1] + (b1[1] - b0[1]) * t)
            seg = LineString([p0, p1]).intersection(g.buffer(-0.9))
            if seg.is_empty or seg.geom_type != "LineString": continue
            xs_, ys_ = zip(*PP(list(seg.coords)))
            ax.plot(xs_, ys_, color="#7f6e54", lw=0.6, alpha=0.6, zorder=4.06)

    # ---- башни ----
    for t in D["towers"]:
        for fl in t["floor"]:
            poly_patch(ax, fl, fc="#74695a", ec="none", zorder=3.9)
        for p in t["shell"]:
            g = gpoly(p)
            ring_patch(ax, g, fc="#9a876a", ec="#30281e", lw=1.6, zorder=4.2)
            ring_patch(ax, g.buffer(-1.2), fc="#b2a07c", ec="none", zorder=4.21)
        if t["half"]:
            cx, cy = P(*t["c"])
            for k in range(6):
                a = math.radians(120 + k * 12)
                ax.plot([cx + math.cos(a) * t["r"] * S * 0.3, cx + math.cos(a) * t["r"] * S * 1.1],
                        [cy + math.sin(a) * t["r"] * S * 0.3, cy + math.sin(a) * t["r"] * S * 1.1], color="#5a4e3c", lw=0.9, alpha=0.5, zorder=4.22)

    # ---- донжон: пол, тень от стен внутрь, перегородки, лестница вниз ----
    dj = D["donjon"]
    fl = gpoly(dj["floor"])
    poly_patch(ax, fl, fc="#6c6252", ec="none", zorder=4.3)
    inner_shadow = fl.difference(affinity.translate(fl, 2.2, -2.2))
    poly_patch(ax, inner_shadow, fc="#3c352a", ec="none", alpha=0.55, zorder=4.31)
    for p in dj["rubble"]:
        poly_patch(ax, p, fc="#8f8068", ec="#3a3228", lw=0.5, zorder=4.33)
    for p in dj["parts"]:
        g = gpoly(p)
        poly_patch(ax, affinity.translate(g, 0.9, -0.9), fc="#2a2418", ec="none", alpha=0.45, zorder=4.34)
        poly_patch(ax, g, fc="#a69373", ec="#30281e", lw=1.0, zorder=4.35)
    st = gpoly(dj["stair"])
    poly_patch(ax, st, fc="#1c1914", ec="#0e0c0a", lw=0.8, zorder=4.36)
    minx, miny, maxx, maxy = st.bounds
    for i in range(1, 4):
        y = miny + (maxy - miny) * i / 4
        x0p, y0p = P(minx + 0.3, y); x1p, _ = P(maxx - 0.3, y)
        ax.plot([x0p, x1p], [y0p, y0p], color="#5a5040", lw=0.9, zorder=4.37)
    for p in dj["shell"]:
        g = gpoly(p)
        ring_patch(ax, g, fc="#9a876a", ec="#2a2218", lw=1.8, zorder=4.4)
        ring_patch(ax, g.buffer(-1.2), fc="#b5a37e", ec="none", zorder=4.41)
    se = D["sealed"]; sx, sy = P(*se["c"])
    ax.add_patch(Rectangle((sx - 1.0 * S, sy - 2.4 * S), 2.0 * S, 4.8 * S, angle=se["ang"], fc="#7c705e", ec="#2a2218", lw=0.9, zorder=4.45))
    for i in range(3):
        ax.plot([sx - 0.8 * S, sx + 0.8 * S], [sy - 1.4 * S + i * 1.4 * S] * 2, color="#3a3228", lw=0.7, zorder=4.46)

    # ---- остовы казарм и корпусов ----
    for b in D["barracks"]:
        poly_patch(ax, b["footprint"], fc="#8a7e62", ec="none", alpha=0.22, zorder=3.3)
        for p in b["walls"] + b["parts"]:
            g = gpoly(p)
            poly_patch(ax, g, fc="#a08e6e", ec="#352c20", lw=1.1, zorder=4.5)

    # ---- провалы и цистерна ----
    for p in D["pits"]:
        g = gpoly(p["poly"])
        poly_patch(ax, g.buffer(1.4), fc="#7a6e5a", ec="#3a3228", lw=0.6, zorder=4.6)
        poly_patch(ax, g, fc="#1e1b16", ec="#0e0c0a", lw=0.8, zorder=4.61)
        sh = g.intersection(affinity.translate(g, -1.0 if p["kind"] == "collapse" else -0.8, 1.0))
        poly_patch(ax, g.buffer(-0.9), fc="#0d0c0a", ec="none", zorder=4.62)
        if p["kind"] == "cistern":
            minx, miny, maxx, maxy = g.bounds
            for k in range(3):
                x0p, y0p = P(minx + (maxx - minx) * (k + 1) / 4, miny + 0.6); x1p, y1p = P(minx + (maxx - minx) * (k + 1) / 4, maxy - 0.6)
                ax.plot([x0p, x1p], [y0p, y1p], color="#4a4234", lw=0.9, alpha=0.8, zorder=4.63)

    # ---- колодец ----
    wx, wy = P(*well_c)
    ax.add_patch(Circle((wx + 0.6 * S, wy - 0.6 * S), (well_r + 1.2) * S, fc="#2a2418", alpha=0.3, ec="none", zorder=4.64))
    ax.add_patch(Circle((wx, wy), (well_r + 1.1) * S, fc="#a59474", ec="#30281e", lw=1.3, zorder=4.65))
    ax.add_patch(Circle((wx, wy), well_r * S * 0.8, fc="#1f2a2c", ec="none", zorder=4.66))
    ax.plot([wx + (well_r + 0.6) * S, wx + (well_r + 3.0) * S], [wy + 0.8 * S, wy + 2.6 * S], color="#4a3a24", lw=2, zorder=4.67)

    # ---- морские ворота: ступени, корень причала, сваи, настил ----
    for i, stp in enumerate(D["steps"]):
        poly_patch(ax, stp, fc="#a8987a" if i % 2 == 0 else "#958668", ec="#3a3228", lw=0.6, zorder=3.6)
    poly_patch(ax, D["pier"]["stump"], fc="#968568", ec="#30281e", lw=1.3, zorder=3.7)
    stg = gpoly(D["pier"]["stump"])
    for q in as_polys(stg.buffer(-1.2)):
        poly_patch(ax, q, fc="#ad9c7a", ec="none", zorder=3.71)
    for dk in D["pier"]["deck"]:
        g = gpoly(dk)
        poly_patch(ax, affinity.translate(g, 0.5, -0.5), fc="#2a3438", ec="none", alpha=0.35, zorder=3.75)
        poly_patch(ax, g, fc="#7a6446", ec="#2a1e12", lw=0.8, zorder=3.76)
        c = g.centroid; mrr = list(g.minimum_rotated_rectangle.exterior.coords)
        e = (mrr[0], mrr[1]) if math.dist(mrr[0], mrr[1]) > math.dist(mrr[1], mrr[2]) else (mrr[1], mrr[2])
        dx, dy = e[1][0] - e[0][0], e[1][1] - e[0][1]; L = math.hypot(dx, dy) or 1
        for k in (-0.3, 0.3):
            p0 = P(c.x - dx / L * L * 0.45 + (-dy / L) * k, c.y - dy / L * L * 0.45 + (dx / L) * k)
            p1 = P(c.x + dx / L * L * 0.45 + (-dy / L) * k, c.y + dy / L * L * 0.45 + (dx / L) * k)
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="#4e3e2a", lw=0.5, zorder=3.77)
    for pl in D["pier"]["piles"]:
        cx, cy = P(*pl["c"]); r = pl["r"] * S
        ax.add_patch(Circle((cx, cy), r * 2.2, fc="none", ec="#eee8d8", lw=0.8, alpha=0.55, zorder=3.78))
        a = math.radians(90 + pl["tilt"]); L = (1.4 if pl["broken"] else 3.0) * S
        ax.plot([cx, cx + math.cos(a) * L * 0.4], [cy, cy + math.sin(a) * L], color="#3e3022", lw=r * 1.7, zorder=3.79, solid_capstyle="round")
        ax.add_patch(Circle((cx, cy), r, fc="#5a4630", ec="#21170c", lw=0.6, zorder=3.8))
    for i, dbp in enumerate(D["beach_debris"]):
        poly_patch(ax, dbp, fc="#7a5e3c", ec="#22180c", lw=0.9, zorder=3.8)
    bx_, by_ = P(*D["barrel"]["c"])
    ax.add_patch(Ellipse((bx_, by_), 2.6 * S, 1.6 * S, angle=30, fc="#6a5236", ec="#21170c", lw=0.7, zorder=3.81))

    # ---- соль на камне ----
    for q in D["salt"]:
        poly_patch(ax, q, fc="#ebe6d8", ec="#b8b2a0", lw=0.4, alpha=0.85, zorder=4.7)
    for i, s_ in enumerate(D["salt_rocks"]):
        cx, cy = P(*s_["c"]); stone_poly(ax, cx, cy, s_["r"] * S, "#cfc8b4", ec="#5a5448", lw=0.5, z=4.71, seed=300 + i)

    # ---- следы боя, знаки, гнёзда, норы, кострище ----
    for q in D["scorch"]:
        poly_patch(ax, q, fc="#3a3026", ec="none", alpha=0.55, zorder=4.72)
    for s_ in D["shot"]:
        cx, cy = P(*s_["c"]); ax.add_patch(Circle((cx, cy), max(2.2, s_["r"] * S), fc="#6e3e28", ec="#2e1a10", lw=0.6, zorder=4.73))
    for s_ in D["iron"]:
        cx, cy = P(*s_["c"]); a = math.radians(s_["a"]); L = s_["L"] * S / 2
        ax.plot([cx - math.cos(a) * L, cx + math.cos(a) * L], [cy - math.sin(a) * L, cy + math.sin(a) * L], color="#5a3422", lw=1.8, zorder=4.73)
    for s_ in D["shields"]:
        cx, cy = P(*s_["c"]); h, w = 3.4 * S, 2.6 * S
        pts = [(cx, cy + h / 2), (cx + w / 2, cy + h / 4), (cx + w / 2.4, cy - h / 5), (cx, cy - h / 2), (cx - w / 2.4, cy - h / 5), (cx - w / 2, cy + h / 4)]
        ax.add_patch(MPoly(pts, closed=True, fc="#b0a48a", ec="#2a2218", lw=1.0, zorder=4.8))
        ax.plot([cx - w * 0.3, cx + w * 0.3], [cy + h * 0.25, cy - h * 0.3], color="#3a3228", lw=1.0, zorder=4.81)
        ax.plot([cx - w * 0.25, cx + w * 0.2], [cy - h * 0.05, cy + h * 0.3], color="#3a3228", lw=0.8, zorder=4.81)
    for ns in D["nests"]:
        cx, cy = P(*ns["c"]); r = ns["r"] * S
        ax.add_patch(Circle((cx, cy), r, fc="#6e5a3a", ec="#3a2c1a", lw=0.8, zorder=4.82))
        for k in range(5):
            a = math.radians(k * 72 + 10)
            ax.plot([cx + math.cos(a) * r * 0.5, cx + math.cos(a) * r * 1.3], [cy + math.sin(a) * r * 0.5, cy + math.sin(a) * r * 1.3], color="#4a3a22", lw=0.7, zorder=4.83)
        ax.add_patch(Circle((cx, cy), r * 0.45, fc="#e6dcc4", ec="none", zorder=4.84))
    for bw in D["burrows"]:
        cx, cy = P(*bw["c"]); ax.add_patch(Ellipse((cx, cy), 2.4 * S, 1.5 * S, fc="#1e1a14", ec="#6a5a40", lw=0.8, zorder=3.2))
    for tr in D["tracks"]:
        cx, cy = P(*tr["c"]); a = math.radians(tr["a"])
        for k in (-1, 1):
            ox, oy = -math.sin(a) * k * 0.5 * S, math.cos(a) * k * 0.5 * S
            ax.add_patch(Ellipse((cx + ox, cy + oy), 0.8 * S, 0.55 * S, angle=tr["a"], fc="#4a3e2e", ec="none", alpha=0.8, zorder=3.21))
    cp = D["camp"]; fx, fy = P(*cp["fire"])
    for k in range(cp["stones"]):
        a = math.radians(k * 360 / cp["stones"])
        stone_poly(ax, fx + math.cos(a) * 1.5 * S, fy + math.sin(a) * 1.5 * S, 0.55 * S, "#958a76", z=4.85, seed=400 + k)
    ax.add_patch(Circle((fx, fy), 1.0 * S, fc="#2e2620", ec="none", zorder=4.86))
    sx_, sy_ = P(*cp["sack"]); ax.add_patch(Ellipse((sx_, sy_), 2.4 * S, 1.6 * S, angle=25, fc="#8a7450", ec="#2a1c10", lw=0.8, zorder=4.86))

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
    ax.text((lx0 + lx1) / 2, ydiv - title_below_line, "Следы и природа", fontproperties=FP(F_TITLE, 34),
            color="#2a1608", ha="center", va="center", zorder=23)
    ycol = (ydiv - title_below_line) - title_h
    for ki, rec in enumerate(farm_leg):
        n, name = rec["n"], rec["name"]
        lab = wrap_lab(name, F_R, 25, maxw_col)
        kx = lx0 + 28 + (ki % 2) * col_w
        ky = ycol - (ki // 2) * rowh_f
        draw_num_item(kx, ky, n, lab, r=18, fpx=25, n_fpx=22)
    last_f = ycol - (n_frows - 1) * rowh_f

    def glyph_well(ax, x, y, s=1.0, z=32):
        ax.add_patch(Circle((x, y - 2 * s), 6.2 * s, fc="#8a8680", ec="#3a3834", lw=1.0, zorder=z))
        ax.add_patch(Circle((x, y - 2 * s), 3.2 * s, fc="#2a3034", ec="none", zorder=z + 0.1))
        ax.plot([x + 6.6 * s, x + 6.6 * s], [y - 6 * s, y + 10 * s], color="#3a2a16",
                lw=2.0 * s, zorder=z + 0.2, solid_capstyle="round")

    def glyph_pit(ax, x, y, s=1.0, z=32):
        ax.add_patch(Circle((x, y), 7.2 * s, fc="#6a6054", ec="#2a241e", lw=1.0, zorder=z))
        ax.add_patch(Circle((x, y), 4.6 * s, fc="#1c1a16", ec="none", zorder=z + 0.1))
        ax.add_patch(Circle((x + 1.2 * s, y + 0.8 * s), 2.2 * s, fc="#12100e", ec="none", zorder=z + 0.2))

    def glyph_scree(ax, x, y, s=1.0, z=32):
        pts = [(x - 9*s, y - 6*s), (x + 10*s, y - 5*s), (x + 4*s, y + 7*s), (x - 5*s, y + 5*s)]
        ax.add_patch(MPoly(pts, closed=True, fc="#8a7c68", ec="#3a342c", lw=0.8, zorder=z))
        for dx, dy, r in ((-3, -1, 2.1), (3, 1.5, 1.8), (0, 3, 1.5)):
            ax.add_patch(Circle((x + dx * s, y + dy * s), r * s, fc="#9a8c76", ec="#3a342c", lw=0.4, zorder=z + 0.1))

    last_f_gap = 32
    leg_bottom = last_f - last_f_gap
    sym_y = (leg_bottom + compass_top) / 2
    ax.plot([lx0 + 50, lx1 - 50], [leg_bottom - 2, leg_bottom - 2], color="#8a5a2a", lw=1.0, zorder=23)
    ax.text(lx0 + 36, sym_y, "Условные знаки", fontproperties=FP(F_TITLE, 24),
            color="#2a1608", ha="left", va="center", zorder=32)
    tw = measure("Условные знаки", F_TITLE, 24)[0]
    gx0 = lx0 + 36 + tw + 28
    gap_x = (lx1 - 40 - gx0) / 3.0
    labels_g = (("колодец", glyph_well), ("провал", glyph_pit), ("осыпь", glyph_scree))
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
    for n in range(1, 23):
        if cnt.get(n, 0) != 1:
            conf.append(dict(kind="номер-не-один-раз", a=f"№{n}", b=f"{cnt.get(n, 0)} раз", area=0))
    ir = (R_NUM + 2) / S
    hit = unary_union([wall_u, tower_u, donjon_g, barr_u, pit_u, Point(*well_c).buffer(well_r + 0.4)])
    for ic in icons:
        disc = Point(*ic["m"]).buffer(ir)
        a1 = disc.intersection(hit).area
        if a1 > 0.15: conf.append(dict(kind="маркер-на-стене/провале", a=ic["name"], b="руины", area=round(a1, 2)))
        a2 = disc.intersection(sea_g).area
        if a2 > 0.4: conf.append(dict(kind="маркер-на-воде", a=ic["name"], b="море", area=round(a2, 2)))
    for n, ln in leaders:
        core = LineString(list(ln.interpolate(0).coords) + list(ln.interpolate(max(0, ln.length - 1.0)).coords))
        if ln.length > 12: conf.append(dict(kind="длинная-выноска", a=f"№{n}", b=f"{ln.length:.1f} м", area=0))
        if core.length > 0.5 and core.intersects(build_u.difference(Point(*ln.coords[-1]).buffer(1.2))):
            conf.append(dict(kind="выноска-через-стену", a=f"№{n}", b="стена", area=0))
    nconf = len(conf)
    txt = f"== карта руин береговой крепости (v2): конфликтов {nconf} =="
    for c in conf:
        txt += f"\n- {c['kind']}: {c.get('a')} × {c.get('b')}  area={c.get('area')}"
    open(os.path.join(HERE, "overlap-check", "report-city-ruiny-kr.txt"), "w").write(txt + "\n")
    print(txt)
    out = os.path.join(HERE, "city-art"); os.makedirs(out, exist_ok=True)
    fn = os.path.join(out, "ruiny-beregovoy-kreposti.png")
    fig.savefig(fn, dpi=100); plt.close(fig)
    im = Image.open(fn).convert("RGB")
    if im.size != (W, H): im = im.resize((W, H), Image.LANCZOS)
    im.save(fn); im.save(os.path.join(out, "ruiny-beregovoy-kreposti-full.jpg"), quality=90)
    im.resize((2000, int(2000 * H / W)), Image.LANCZOS).save(os.path.join(out, "ruiny-beregovoy-kreposti-preview.jpg"), quality=90)
    print(f"wrote {W}×{H}  S={S:.3f} px/m  conflicts={nconf}")
    return conf

if __name__ == "__main__":
    render(do_audit="--audit" in sys.argv)
