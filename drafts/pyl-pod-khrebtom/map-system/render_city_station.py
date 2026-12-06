#!/usr/bin/env python3
"""Карта Лучевой Станции (черновик, не канон).
Данные: cities/station-city.json (метры, x — восток, y — север; оси как в layout, без поворота).
Выход: city-art/station.png, station-full.jpg (q90), station-preview.jpg;
       overlap-check/report-city-station.txt
  python render_city_station.py [--audit]
Не меняет render_city_prichal.py, render_city_mol.py, render_city_ryad.py,
render_city_lager.py (кроме отдельной правки «З», если вызывается) и layout.json.
"""
import json, math, os, sys, random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MPoly, Circle, Rectangle, FancyBboxPatch, FancyArrowPatch, PathPatch, Wedge, Arc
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

D = json.load(open(os.path.join(HERE, "cities", "station-city.json")))
XM0, XM1, YM0, YM1 = D["meta"]["extent"]
S = 3.80                      # px на метр (лист 0,42×0,30 км, станция ~⅔ высоты)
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

cliff = Polygon(D["cliff"]).buffer(0)
road_ln = LineString(D["road"]["pts"])
road_g = road_ln.buffer(D["road"]["w"] / 2, cap_style=2, join_style=2)
paths = [(p, LineString(p["pts"])) for p in D["paths"]]
path_u = unary_union([ln.buffer(p["w"] / 2, cap_style=2, join_style=2) for p, ln in paths]) if paths else Polygon()
yards = {k: Polygon(v).buffer(0) for k, v in D["yards"].items()}
lms = [(l, Polygon(l["poly"])) for l in D["landmarks"]]
lm_u = unary_union([g.buffer(3) for _, g in lms])
shaft_c = Point(*D["shaft"]["c"])
shaft_g = shaft_c.buffer(D["shaft"]["r"])
wells = [Point(x, y) for x, y in D.get("wells") or []]
map_box = box(XM0, YM0, XM1, YM1)

def _rotbox(cx, cy, w, h, ang):
    g = box(-w / 2, -h / 2, w / 2, h / 2)
    return affinity.translate(affinity.rotate(g, ang, origin=(0, 0)), cx, cy)

plats = [_rotbox(p["c"][0], p["c"][1], p["w"], p["h"], p["ang"]) for p in D["platforms"]]
tech_huts = [_rotbox(h["c"][0], h["c"][1], h["w"], h["h"], h["ang"]) for h in D.get("tech_huts") or []]
stalls = [Polygon(s) for s in D.get("stalls") or []]

R_NUM = 36

def raster_base():
    """Пергамент по полям; в окне карты — сухая каменистая низина, осыпь у обрыва. Без моря."""
    rs = np.random.RandomState(9)
    img = np.zeros((H, W, 3), np.float32)
    par = np.array([236, 222, 186], np.float32)
    n = gaussian_filter(rs.randn((H + 7)//4, (W + 7)//4), 6); n = np.kron(n, np.ones((4, 4)))[:H, :W]
    n2 = gaussian_filter(rs.randn((H + 3)//2, (W + 3)//2), 1.2); n2 = np.kron(n2, np.ones((2, 2)))[:H, :W]
    img[:] = par
    img += (n * 90 + n2 * 10)[..., None] * np.array([1.0, 0.9, 0.7])
    def toimg(pts): return [(x_, H - y_) for x_, y_ in pts]
    land = np.array([196, 182, 132], np.float32)
    dust = np.array([206, 188, 148], np.float32)
    scree = np.array([168, 154, 122], np.float32)
    rock = np.array([142, 130, 108], np.float32)
    # суша окна
    x0, y0, x1, y1 = MAP_RECT
    win = np.zeros((H, W, 1), np.float32); win[H - y1:H - y0, x0:x1] = 1
    landcol = land + (n * 55 + n2 * 12)[..., None] * np.array([1.0, 0.95, 0.75])
    # дворы — чуть пыльнее
    mk = Image.new("L", (W, H), 0); d = ImageDraw.Draw(mk)
    for g in yards.values():
        if not g.is_empty:
            d.polygon(toimg(PP(list(g.exterior.coords))), fill=255)
    ym = gaussian_filter(np.asarray(mk, np.float32) / 255.0, 3)[..., None]
    landcol = landcol * (1 - ym * 0.7) + (dust + (n2 * 8)[..., None]) * (ym * 0.7)
    # осыпь западнее обрыва
    mk = Image.new("L", (W, H), 0); d = ImageDraw.Draw(mk)
    band = cliff.buffer(28).difference(cliff)
    if not band.is_empty:
        geoms = [band] if band.geom_type == "Polygon" else list(band.geoms)
        for q in geoms:
            d.polygon(toimg(PP(list(q.exterior.coords))), fill=200)
    sm = gaussian_filter(np.asarray(mk, np.float32) / 255.0, 4)[..., None]
    landcol = landcol * (1 - sm * 0.85) + scree * (sm * 0.85)
    # тело обрыва
    mk = Image.new("L", (W, H), 0); d = ImageDraw.Draw(mk)
    d.polygon(toimg(PP(list(cliff.exterior.coords))), fill=255)
    cm = gaussian_filter(np.asarray(mk, np.float32) / 255.0, 1.6)[..., None]
    landcol = landcol * (1 - cm) + (rock + (n * 40 + n2 * 10)[..., None] * np.array([1.0, 0.95, 0.85])) * cm
    img = img * (1 - win) + landcol * win
    return np.clip(img, 0, 255).astype(np.uint8)

def num_positions(reserved_geoms):
    items = []
    # №1 — сразу к западу от южной клети, не на бледной полосе платформ
    home1 = Polygon([(92, -64), (108, -64), (108, -36), (92, -36)])
    home = {
        1: home1, 2: yards.get("kpp"), 3: yards.get("halls"),
        4: yards.get("shrine"), 5: yards.get("warehouse"), 6: yards.get("cashier"),
        7: yards.get("inn"), 8: yards.get("tech"),
    }
    for i, rec in enumerate(D["places"]):
        n, name, x, y = rec
        items.append(dict(n=n, name=name, tx=x, ty=y, x=x, y=y, k=i, home=home.get(n)))
    reserved_geoms = list(reserved_geoms) + [g.buffer(2) for _, g in lms]
    reserved_geoms += [h.buffer(2) for h in tech_huts]
    reserved_geoms += [p.buffer(2) for p in plats]
    reserved_geoms += [shaft_g.buffer(2), cliff.buffer(2)]
    if "platform" in yards:
        reserved_geoms.append(yards["platform"])
    reserved_geoms += [LineString(bm["pts"]).buffer(4.0) for bm in D.get("beams") or []]
    ok_map = map_box.difference(cliff.buffer(6)).buffer(-R_NUM / S - 4)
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
                if cg.intersects(g):
                    try:
                        nb = nearest_points(g, Point(a["x"], a["y"]))[0]
                    except Exception:
                        nb = g.centroid
                    vx, vy = a["x"] - nb.x, a["y"] - nb.y; vd = math.hypot(vx, vy) or 1
                    if g.contains(Point(a["x"], a["y"])):
                        vx, vy = -vx, -vy
                    fx += vx / vd * 6; fy += vy / vd * 6
            # держать номер в своём дворе
            ok = a["home"]
            if ok is not None and not ok.is_empty:
                pad = ok.buffer(-R_NUM / S - 2)
                use = pad if not pad.is_empty else ok
                if not use.contains(Point(a["x"], a["y"])):
                    nb = nearest_points(use, Point(a["x"], a["y"]))[0]
                    fx += (nb.x - a["x"]) + 1; fy += (nb.y - a["y"])
            elif not _in(ok_map, Point(a["x"], a["y"])):
                nb = nearest_points(ok_map if not ok_map.is_empty else map_box, Point(a["x"], a["y"]))[0]
                fx += (nb.x - a["x"]) + 2; fy += (nb.y - a["y"])
            # сильная пружина к исходной точке во дворе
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
            if q.geom_type != "Polygon" or q.area < 0.5:
                continue
            patch = MPoly(PP(list(q.exterior.coords)), closed=True, fc=fc, ec=ec, lw=lw,
                          alpha=alpha, zorder=z)
            if q.interiors:
                # rare
                pass
            clipit(ax.add_patch(patch))

    def clip_line(line):
        line.set_clip_path(clip)
        line.set_clip_on(True)

    # редкий кустарник / камни западнее дворов (не на дворах, дороге, обрыве)
    occ = unary_union([road_g.buffer(8), path_u.buffer(4) if not path_u.is_empty else Polygon(),
                       unary_union(list(yards.values())).buffer(6), cliff.buffer(10),
                       lm_u, shaft_g.buffer(8)])
    arr_buf = [Point(*a["at"]).buffer(32) for a in D["arrows"]]
    occ = unary_union([occ] + arr_buf)
    trees = []
    rs = random.Random(17)
    for _ in range(600):
        # западные поля и узкая полоса к северу от дворов (без новых нумерованных мест)
        if rs.random() < 0.7:
            x = rs.uniform(XM0 + 8, 50)
            y = rs.uniform(YM0 + 8, YM1 - 8)
        else:
            x = rs.uniform(XM0 + 8, 100)
            y = rs.uniform(90, YM1 - 6)
        if occ.contains(Point(x, y)):
            continue
        trees.append((x, y, rs.uniform(3.2, 6.5)))
        if len(trees) >= 72:
            break
    for x, y, r in trees:
        clipit(ax.add_patch(Circle(P(x + 4, y - 5), r * 0.9 * S / 3.2, fc="#203214", ec="none", alpha=.30, zorder=1.4)))
    clipit(ax.add_collection(PatchCollection(
        [Circle(P(x, y), r * S * 0.85) for x, y, r in trees],
        facecolors=["#4a6a38"] * len(trees), edgecolors="#2a3a18", linewidths=0.6, zorder=1.5)))

    # камни у подножия обрыва
    rs2 = random.Random(19)
    rocks = []
    foot = cliff.buffer(22).difference(cliff).intersection(map_box)
    for _ in range(80):
        x = rs2.uniform(100, 140); y = rs2.uniform(YM0 + 6, YM1 - 6)
        if foot.contains(Point(x, y)):
            rocks.append((x, y, rs2.uniform(1.6, 3.4), rs2.uniform(0, 180)))
    for x, y, r, ang in rocks:
        g = _rotbox(x, y, r * 2.2, r * 1.3, ang)
        clipit(ax.add_patch(MPoly(PP(list(g.exterior.coords)), closed=True,
                                  fc="#8a7a60", ec="#4a3e30", lw=0.5, zorder=1.6, alpha=.85)))

    # дворы
    yard_col = {
        "inn": "#c8b48a", "tech": "#c0a878", "kpp": "#c4b080",
        "halls": "#c6b090", "warehouse": "#d0c094", "platform": "#c4b898",
        "cashier": "#d2c49a", "shrine": "#cbb890",
    }
    for k, g in yards.items():
        add_g(g.intersection(map_box), yard_col.get(k, "#c8b48a"), "#8a6a40", 0.8, 2.0, alpha=.82)

    # дорога — многоугольник, клип по краю полотна (не на декоративную рамку)
    road_clip = road_g.intersection(map_box).buffer(0)
    add_g(road_clip, "#6d5332", "none", 0, 2.4)
    # две колеи
    if road_clip and not road_clip.is_empty:
        # светлая середина
        inner = road_ln.buffer(D["road"]["w"] / 2 * 0.62, cap_style=2, join_style=2).intersection(map_box)
        add_g(inner, "#d8c394", "none", 0, 2.5)
        # колеи — тонкие линии вдоль, клип
        for off in (-2.2, 2.2):
            try:
                left = road_ln.parallel_offset(off, "left")
                segs = []
                if left.geom_type == "LineString":
                    segs = [left]
                elif hasattr(left, "geoms"):
                    segs = list(left.geoms)
                for sg in segs:
                    cg = sg.intersection(map_box)
                    if cg.is_empty:
                        continue
                    gl = [cg] if cg.geom_type == "LineString" else (list(cg.geoms) if hasattr(cg, "geoms") else [])
                    for q in gl:
                        if q.geom_type != "LineString" or q.length < 2:
                            continue
                        ln, = ax.plot(*zip(*PP(list(q.coords))), color="#6a5230", lw=1.3, zorder=2.6, solid_capstyle="butt")
                        clip_line(ln)
            except Exception:
                pass

    # проходы
    if not path_u.is_empty:
        add_g(path_u.intersection(map_box).buffer(0), "#6a5230", "none", 0, 2.35)
        add_g(path_u.buffer(-0.7).intersection(map_box).buffer(0), "#d4c29a", "none", 0, 2.36)

    # обрыв — штриховка уступа, бровка
    # западный фас: тень
    shadow = cliff.buffer(0).intersection(map_box)
    add_g(shadow, "#6a5c48", "#3a3228", 1.2, 3.0, alpha=0.92)
    # ступени штриховки вдоль фаса (вертикальные короткие штрихи / горизонтальные пласты)
    face_x = [c[0] for c in D["cliff"] if c[0] < 150]
    # пласты
    hatch = []
    ymin, ymax = YM0, YM1
    for i, yy in enumerate(np.arange(ymin + 6, ymax - 4, 9)):
        # западный край обрыва при этом y
        cut = LineString([(120, yy), (XM1 + 5, yy)]).intersection(cliff)
        if cut.is_empty:
            continue
        geoms = [cut] if cut.geom_type == "LineString" else (list(cut.geoms) if hasattr(cut, "geoms") else [])
        for q in geoms:
            if q.geom_type != "LineString" or q.length < 2:
                continue
            hatch.append([P(*q.coords[0]), P(*q.coords[-1])])
    if hatch:
        lc = LineCollection(hatch, colors="#4a4032", linewidths=0.7, alpha=.45, zorder=3.15)
        clipit(ax.add_collection(lc))
    # бровка (верх кромки, восточная полоса чуть светлее — намёк на плато)
    lip = box(165, YM0, XM1, YM1).intersection(cliff)
    add_g(lip, "#8a7e62", "none", 0, 3.2, alpha=0.55)

    # лучи — клип по полотну, уходят на восток/вверх за край карты
    names_l3 = []
    for bm in D["beams"]:
        ln = LineString(bm["pts"])
        ray = ln.buffer(3.4, cap_style=2, join_style=2).intersection(map_box).buffer(0)
        add_g(ray, "#f0d48a", "none", 0, 3.4, alpha=0.72)
        core = ln.buffer(1.3, cap_style=2, join_style=2).intersection(map_box).buffer(0)
        add_g(core, "#fff6d0", "none", 0, 3.45, alpha=0.9)
        if bm.get("lift3"):
            vis = ln.intersection(map_box)
            if vis.geom_type == "MultiLineString":
                vis = max(vis.geoms, key=lambda g: g.length)
            if vis.geom_type == "LineString" and vis.length > 20:
                # двустрочная подпись на луче, целиком внутри рамки (на обрыве)
                ang = math.degrees(math.atan2(vis.coords[-1][1] - vis.coords[0][1],
                                              vis.coords[-1][0] - vis.coords[0][0]))
                lab3 = "lift3 —\nВерхний Причал"
                fpx3 = 17
                w3, h3 = measure(lab3, F_I, fpx3)
                # центр над лучом, по x ближе к середине обрыва
                target_x = min(max((132 + XM1) / 2, XM0 + 20), XM1 - (w3 / 2 + 8) / S)
                # точка луча с этим x
                xs = [c[0] for c in vis.coords]
                ys = [c[1] for c in vis.coords]
                if xs[-1] != xs[0]:
                    tpar = (target_x - xs[0]) / (xs[-1] - xs[0])
                    tpar = min(0.9, max(0.15, tpar))
                    pt = vis.interpolate(tpar * vis.length)
                else:
                    pt = vis.interpolate(vis.length * 0.5)
                px, py = P(pt.x, pt.y)
                nx, ny = -math.sin(math.radians(ang)), math.cos(math.radians(ang))
                px += nx * 14
                py += ny * 14
                ax.text(px, py, lab3, fontproperties=FP(F_I, fpx3),
                        color="#2a170a", ha="center", va="center", rotation=ang,
                        rotation_mode="anchor", zorder=3.55, linespacing=1.05,
                        path_effects=halo("#f6ecd0", 5.5))
                names_l3.append((px, py, w3, h3, ang, lab3, fpx3))

    # дворы уже нарисованы; здания
    kind_col = {
        "inn": "#8a5a38", "tavern": "#8a4830", "cashier": "#8a7a48",
        "warehouse": "#7a6a50", "kpp": "#6a4a30", "kpp_south": "#6a4a30", "barracks": "#7a5230",
        "halls": "#6a5a48", "shrine": "#d8c9a4",
    }
    def ridge_of(g):
        rr = g.minimum_rotated_rectangle
        if rr.geom_type != "Polygon":
            return None
        c = list(rr.exterior.coords)
        e1 = math.dist(c[0], c[1]); e2 = math.dist(c[1], c[2])
        if e1 >= e2:
            return ((c[1][0] + c[2][0]) / 2, (c[1][1] + c[2][1]) / 2), ((c[3][0] + c[0][0]) / 2, (c[3][1] + c[0][1]) / 2)
        return ((c[0][0] + c[1][0]) / 2, (c[0][1] + c[1][1]) / 2), ((c[2][0] + c[3][0]) / 2, (c[2][1] + c[3][1]) / 2)

    # тени и корпуса landmarks
    for l, g in lms:
        k = l["kind"]
        draw_poly(ax, PP(affinity.translate(g, 5, -5).exterior.coords), fc="#2b1a0c", ec="none", alpha=.30, zorder=5.75)
        draw_poly(ax, PP(list(g.exterior.coords)), fc=kind_col.get(k, "#8a6a48"), ec=INK, lw=1.8, zorder=5.8)
        rb = ridge_of(g)
        if rb:
            ridge = "#f0dcc0" if k == "shrine" else "#e0c090"
            ax.plot(*zip(P(*rb[0]), P(*rb[1])), color=ridge, lw=1.4, zorder=5.85)
        if k == "tavern":
            b = g.bounds
            cx = (b[0] + b[2]) / 2
            ax.plot(*zip(P(cx, b[1] + 3), P(cx, b[3] - 3)), color="#5a2e1c", lw=1.2, zorder=5.88)
        if k == "shrine":
            cx, cy = g.centroid.x, g.centroid.y
            ax.add_patch(Circle(P(cx, cy), 5, fc="#efe6d0", ec=INK, lw=1.0, zorder=5.92))
            # старый знак касты — простой ромб
            dlt = 4.2
            draw_poly(ax, PP([(cx, cy + dlt), (cx + dlt, cy), (cx, cy - dlt), (cx - dlt, cy)]),
                      fc="none", ec="#5a3a18", lw=1.3, zorder=5.93)
        if k == "halls":
            # линзы / блоки на коньке — намёк на машину
            b = g.bounds
            cx, cy = g.centroid.x, g.centroid.y
            ax.add_patch(Circle(P(cx - 6, cy + 4), 4.5, fc="#c8c0a8", ec=INK, lw=1.0, zorder=5.9))
            ax.add_patch(Circle(P(cx + 7, cy + 3), 3.6, fc="#b8b09a", ec=INK, lw=1.0, zorder=5.9))
        if k == "cashier":
            b = g.bounds
            ax.plot(*zip(P(b[0] + 3, (b[1] + b[3]) / 2), P(b[2] - 3, (b[1] + b[3]) / 2)),
                    color="#5a4a28", lw=1.4, zorder=5.88)

    # казарменный намёк: короткий внутренний шов уже есть у таверны
    # хибары техслужбы
    roofs = ["#8a5a40", "#7a4e38", "#6a4a38", "#9a7a58", "#7f6a58", "#8a6a50"]
    if tech_huts:
        shadow = [MPoly(PP(affinity.translate(h, 3.5, -3.5).exterior.coords), closed=True) for h in tech_huts]
        ax.add_collection(PatchCollection(shadow, facecolors="#2b1a0c", edgecolors="none", alpha=.28, zorder=5.4))
        ax.add_collection(PatchCollection(
            [MPoly(PP(h.exterior.coords), closed=True) for h in tech_huts],
            facecolors=[rnd.choice(roofs) for _ in tech_huts], edgecolors="#3a2212", linewidths=0.8, zorder=5.5))
        rl = []
        for h in tech_huts:
            rb = ridge_of(h)
            if rb:
                rl.append([P(*rb[0]), P(*rb[1])])
        if rl:
            ax.add_collection(LineCollection(rl, colors="#e8d0b0", linewidths=0.7, alpha=.45, zorder=5.6))

    # прилавки менового ряда
    stall_cols = ["#b9553a", "#d1a043", "#7a8a5a", "#c9c0a8", "#a87848", "#8a6a40"]
    for st in stalls:
        draw_poly(ax, PP(list(st.exterior.coords)), fc=rnd.choice(stall_cols), ec="#3a2410", lw=0.8, zorder=5.7)

    # трубы / кабели от залов к платформам (без отдельного номера)
    for cb in D.get("cables") or []:
        ln = LineString(cb["pts"])
        w = cb.get("w", 1.5)
        trench = ln.buffer(w * 1.15, cap_style=2, join_style=2).intersection(map_box).buffer(0)
        add_g(trench, "#5a4a38", "none", 0, 5.12, alpha=0.9)
        core = ln.buffer(w * 0.55, cap_style=2, join_style=2).intersection(map_box).buffer(0)
        add_g(core, "#9a8a70", "none", 0, 5.13, alpha=0.95)

    # огороженное депо ящиков у склада (часть склада, не новое место)
    dep = D.get("depot") or {}
    if dep.get("fence"):
        fg = Polygon(dep["fence"])
        add_g(fg, "#c8b890", "#5a3e24", 1.1, 5.14, alpha=0.55)
        # столбики ограды
        coords = list(fg.exterior.coords)[:-1]
        for i, (x, y) in enumerate(coords):
            ax.add_patch(Circle(P(x, y), 2.2, fc="#4a3220", ec="#1e1208", lw=0.5, zorder=5.16))
            nxt = coords[(i + 1) % len(coords)]
            mx, my = (x + nxt[0]) / 2, (y + nxt[1]) / 2
            ax.add_patch(Circle(P(mx, my), 2.0, fc="#4a3220", ec="#1e1208", lw=0.5, zorder=5.16))
        for cr in dep.get("crates") or []:
            cg = Polygon(cr)
            draw_poly(ax, PP(list(cg.exterior.coords)), fc="#8a6a40", ec="#3a2410", lw=0.8, zorder=5.17)
            rb = ridge_of(cg)
            if rb:
                ax.plot(*zip(P(*rb[0]), P(*rb[1])), color="#c8a878", lw=0.8, zorder=5.18)

    # платформы лучей — каменные площадки у фаса, с намёком на клеть
    for g in plats:
        draw_poly(ax, PP(affinity.translate(g, 3, -3).exterior.coords), fc="#2b1a0c", ec="none", alpha=.28, zorder=5.55)
        draw_poly(ax, PP(list(g.exterior.coords)), fc="#9a8a68", ec=INK, lw=1.6, zorder=5.58)
        c = g.centroid
        # стойки клети
        ax.add_patch(Circle(P(c.x, c.y), 2.4, fc="#4a3a22", ec="#1e1208", lw=0.7, zorder=5.59))
        b = g.bounds
        ax.plot(*zip(P(b[0] + 2, b[1] + 2), P(b[2] - 2, b[3] - 2)), color="#4a3a22", lw=1.1, zorder=5.59)
        ax.plot(*zip(P(b[0] + 2, b[3] - 2), P(b[2] - 2, b[1] + 2)), color="#4a3a22", lw=1.1, zorder=5.59)

    # шахта узла — видна сквозь решётку, вниз не пускают
    sc, sr = D["shaft"]["c"], D["shaft"]["r"]
    ax.add_patch(Circle(P(sc[0] + 2, sc[1] - 2), sr * S, fc="#1a1208", alpha=.35, ec="none", zorder=5.95))
    ax.add_patch(Circle(P(*sc), sr * S, fc="#2a2218", ec=INK, lw=2.2, zorder=5.96))
    ax.add_patch(Circle(P(*sc), (sr - 1.4) * S, fc="#1a1610", ec="#4a3a28", lw=1.0, zorder=5.97))
    # слабое свечение из глубины
    ax.add_patch(Circle(P(*sc), (sr * 0.35) * S, fc="#6a5a38", ec="none", alpha=.55, zorder=5.98))
    # решётка
    nbar = 5
    for i in range(nbar):
        t = (i + 0.5) / nbar
        # хорды горизонтальные и вертикальные внутри круга
        dy = (t - 0.5) * 2 * (sr - 0.6)
        half = math.sqrt(max(0.1, (sr - 0.6) ** 2 - dy ** 2))
        ln, = ax.plot(*zip(P(sc[0] - half, sc[1] + dy), P(sc[0] + half, sc[1] + dy)),
                      color="#c8b898", lw=1.6, zorder=5.99)
        dx = (t - 0.5) * 2 * (sr - 0.6)
        half = math.sqrt(max(0.1, (sr - 0.6) ** 2 - dx ** 2))
        ln, = ax.plot(*zip(P(sc[0] + dx, sc[1] - half), P(sc[0] + dx, sc[1] + half)),
                      color="#c8b898", lw=1.6, zorder=5.99)

    # шлагбаум КПП через дорогу
    br = D.get("barrier") or {}
    if br:
        cx, cy = br["c"]; ang = math.radians(br.get("ang", 90)); L = br.get("w", 16)
        dx, dy = math.cos(ang) * L / 2, math.sin(ang) * L / 2
        ax.plot(*zip(P(cx - dx, cy - dy), P(cx + dx, cy + dy)), color="#3a2410", lw=4.0, zorder=6.2)
        ax.plot(*zip(P(cx - dx, cy - dy), P(cx + dx, cy + dy)), color="#c9a24e", lw=2.0, zorder=6.21)
        ax.add_patch(Circle(P(cx - dx, cy - dy), 3.2, fc="#4a2e16", ec="#1e1208", lw=0.7, zorder=6.22))

    # телеги
    for wg in D.get("wagons") or []:
        g = _rotbox(wg["c"][0], wg["c"][1], wg["L"], wg["L"] * 0.42, wg["ang"])
        draw_poly(ax, PP(list(g.exterior.coords)), fc="#6a4a30", ec="#2a170a", lw=1.0, zorder=5.86)
        a = math.radians(wg["ang"])
        dx, dy = math.cos(a), math.sin(a)
        nx, ny = -dy, dx
        L = wg["L"]
        for sx, sy in ((-0.32, 0.28), (0.32, 0.28), (-0.32, -0.28), (0.32, -0.28)):
            wx = wg["c"][0] + dx * (sx * L) + nx * (sy * L)
            wy = wg["c"][1] + dy * (sx * L) + ny * (sy * L)
            ax.add_patch(Circle(P(wx, wy), 3.2, fc="#3a2a18", ec="#1e1208", lw=0.6, zorder=5.87))

    # колодцы
    for w in wells:
        cx, cy = P(w.x, w.y)
        ax.add_patch(Circle((cx + 3, cy - 3), 11, fc="#2b1a0c", alpha=.3, zorder=5.9))
        ax.add_patch(Circle((cx, cy), 10, fc="#8a7a60", ec=INK, lw=1.8, zorder=5.94))
        ax.add_patch(Circle((cx, cy), 6, fc="#6a8a8c", ec="#2a1a0c", lw=1.2, zorder=5.95))
        ax.plot([cx - 7, cx + 7], [cy, cy], color="#3a2410", lw=2.0, zorder=5.96)

    # ---------------- указатели
    names = []
    reserved_map = []
    for a in D["arrows"]:
        x, y = a["at"]; cx, cy = P(x, y)
        side = a["side"]
        ang = {"N": 90, "S": -90, "E": 0, "NE": 42, "SE": -42, "NW": 135, "W": 180}[side]
        tip = (min(max(cx, MAP_RECT[0] + 36), MAP_RECT[2] - 36),
               min(max(cy, MAP_RECT[1] + 36), MAP_RECT[3] - 36))
        arrow_glyph(ax, tip[0], tip[1], ang, tail=1.15 if side in ("W", "E", "NE") else 1.35)
        if side == "W":
            label = "к Звёздному\nПричалу\n~109 км"
            fpx = 32
            w_, h_ = measure(label, F_BI, fpx)
            # текст восточнее стрелки, севернее дороги, не на полотне
            tx = tip[0] + 28 + w_ / 2
            ty = tip[1] - 8
            # не заезжать на дорогу (y≈22 м)
            road_py = M + (22 - YM0) * S
            if ty - h_ / 2 < road_py + D["road"]["w"] / 2 * S + 12:
                ty = road_py + D["road"]["w"] / 2 * S + 12 + h_ / 2
            # держать внутри рамки
            tx = min(max(tx, MAP_RECT[0] + w_ / 2 + 8), MAP_RECT[2] - w_ / 2 - 8)
            ty = min(max(ty, MAP_RECT[1] + h_ / 2 + 8), MAP_RECT[3] - h_ / 2 - 8)
        elif side == "E":
            label = "на плато / к Верхнему Причалу\n~18,8 км"
            fpx = 24
            w_, h_ = measure(label, F_BI, fpx)
            # слева от стрелки, на одной высоте с ней, с запасом от рамки и от №4
            pad = 16
            tx = tip[0] - 40 - w_ / 2
            ty = tip[1]
            tx = min(max(tx, MAP_RECT[0] + w_ / 2 + pad), tip[0] - 34 - w_ / 2)
            ty = min(max(ty, MAP_RECT[1] + h_ / 2 + pad), MAP_RECT[3] - h_ / 2 - pad)
        else:
            label = a["text"]
            fpx = 32
            w_, h_ = measure(label, F_BI, fpx)
            tx, ty = tip[0] - 80 - w_ / 2, tip[1] + 40
        ax.text(tx, ty, label, fontproperties=FP(F_BI, fpx), color="#2a170a",
                ha="center", va="center", zorder=41, linespacing=1.08, path_effects=halo("#f6ecd0", 8))
        r = text_box(tx, ty, label, F_BI, fpx, 4)
        names.append(dict(text=a["text"], rect=r, leader=None, pad=(0, 0)))
        reserved_map.append(box(*r))
        reserved_map.append(Point(tip).buffer(110))

    for px, py, w3, h3, ang, lab3, fpx3 in names_l3:
        r = text_box(px, py, lab3, F_I, fpx3, 3)
        names.append(dict(text=lab3.replace("\n", " "), rect=r, leader=None, pad=(0, 0)))
        reserved_map.append(box(*r))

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

    # ---------------- легенда: одна панель на всю высоту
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
        ("beam", "Луч на плато"),
        ("building", "Здание / двор"),
        ("grate", "Шахта узла (решётка)"),
        ("stall", "Меновой ряд"),
        ("arrow", "Указатель к месту за листом"),
    ]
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
    ax.text((lx0 + lx1) / 2, head_end - 28, "Места станции", fontproperties=FP(F_TITLE, 42),
            color="#2a1608", ha="center", va="center", zorder=23)
    list_top = head_end - 72

    rx = lx0 + 236
    ry = ly0 + 44 + rr * 1.35
    compass_top = ry + rr * 1.50 + 16
    key_h = 18 + nkey_rows * 44 + 12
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

    y -= 8
    # ключ всегда сразу над розой, список не имеет права его сдвинуть вниз
    y = key_top
    ax.plot([lx0 + 50, lx1 - 50], [y + 22, y + 22], color="#8a5a2a", lw=1.2, zorder=23)
    y -= 28
    ycol = y
    for ki, (kind, lab) in enumerate(keys):
        kx = lx0 + 46 + (ki % 2) * ((lx1 - lx0) / 2 - 10)
        ky = ycol - (ki // 2) * 44
        if kind == "road":
            ax.plot([kx, kx + 58], [ky, ky], color="#6d5332", lw=14, zorder=23)
            ax.plot([kx, kx + 58], [ky, ky], color="#d8c394", lw=10, zorder=23.2)
        elif kind == "beam":
            ax.plot([kx, kx + 58], [ky, ky], color="#f0d48a", lw=10, zorder=23, alpha=.85)
            ax.plot([kx, kx + 58], [ky, ky], color="#fff6d0", lw=4, zorder=23.2)
        elif kind == "building":
            ax.add_patch(Rectangle((kx + 8, ky - 10), 40, 20, fc="#8a5a40", ec="#3a2212", lw=1.2, zorder=23))
        elif kind == "grate":
            ax.add_patch(Circle((kx + 30, ky), 12, fc="#2a2218", ec=INK, lw=1.4, zorder=23))
            ax.plot([kx + 22, kx + 38], [ky - 8, ky + 8], color="#c8b898", lw=1.3, zorder=23.2)
            ax.plot([kx + 22, kx + 38], [ky + 8, ky - 8], color="#c8b898", lw=1.3, zorder=23.2)
        elif kind == "stall":
            ax.add_patch(Rectangle((kx + 10, ky - 8), 36, 16, fc="#d1a043", ec="#3a2410", lw=1.0, zorder=23))
        elif kind == "arrow":
            ax.add_patch(MPoly([(kx + 58, ky), (kx + 26, ky + 14), (kx + 34, ky), (kx + 26, ky - 14)],
                               fc="#f3e3bd", ec="#3a2410", lw=2, zorder=23))
        ax.text(kx + 70, ky, lab, fontproperties=FP(F_R, 24), color="#24130a",
                ha="left", va="center", zorder=24)
    n_rows = (len(keys) + 1) // 2
    leg_bottom = ycol - (n_rows - 1) * 44 - 22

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
    ax.text(bx + Lbar / 2, sy0 + 22, "станция у подножия обрыва", fontproperties=FP(F_I, 22),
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
    legend_over = (ry - rr * 1.4) < ly0 + 8 or (sy0) < ly0 + 4
    if legend_over:
        conf.append(dict(kind="легенда-переполнена", a="легенда", b="низ панели", area=0))

    nconf = len(conf)
    txt = f"== карта Лучевой Станции: конфликтов {nconf} =="
    if conf:
        for c in conf:
            txt += f"\n- {c['kind']}: {c.get('a')} × {c.get('b')}  area={c.get('area')}"
    os.makedirs(os.path.join(HERE, "overlap-check"), exist_ok=True)
    open(os.path.join(HERE, "overlap-check", "report-city-station.txt"), "w").write(txt + "\n")
    print(txt)

    out = os.path.join(HERE, "city-art")
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "station.png"), dpi=dpi)
    plt.close(fig)
    im = Image.open(os.path.join(out, "station.png")).convert("RGB")
    im.save(os.path.join(out, "station.png"))
    im.save(os.path.join(out, "station-full.jpg"), quality=90)
    pv = im.resize((2000, int(2000 * im.size[1] / im.size[0])), Image.LANCZOS)
    pv.save(os.path.join(out, "station-preview.jpg"), quality=90)
    print(f"wrote {im.size[0]}×{im.size[1]}  panel {int(ly1-ly0)}px  conflicts={nconf}")
    if do_audit:
        return conf
    return conf

if __name__ == "__main__":
    render(do_audit="--audit" in sys.argv)
