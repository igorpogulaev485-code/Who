#!/usr/bin/env python3
"""Render the country schematic and 8 province crops from layout.json (single source of coordinates).

Usage:
  python render.py                    # country-schematic.png + regions/NN-slug.png
  python render.py --country          # only the country map
  python render.py --region 1         # only one region (1..8)
  python render.py --report           # print road distances (km / days on foot) and checks
  python render.py --layout PATH      # другой layout.json (по умолчанию ./layout.json)
  python render.py --bbox xmin,ymin,xmax,ymax --out FILE [--title ...]
Edit coordinates in layout.json, then re-run.  Python deps: matplotlib, shapely, numpy.
"""
import json, math, sys, os, argparse, heapq
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MPoly, Rectangle, Circle, FancyArrowPatch, PathPatch
from matplotlib.path import Path as MPath
import matplotlib.patheffects as pe
from shapely.geometry import Polygon, Point, box
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
DPI = 100
PT = 72.0 / DPI                      # px -> pt
plt.rcParams["font.family"] = "DejaVu Sans"

# ------------------------------------------------------------------ style
SEA = "#bcd9e8"; SEA_SHALLOW = "#cfe5ef"; SEA_SHALLOW2 = "#dcedf4"
PLATEAU = "#efe7cd"; LOWLAND = "#d3dca8"; ISLAND = "#e7dcc0"
PANEL = "#f6f1e3"; INK = "#2b2118"
NAMED_TYPES_COUNTRY = None   # all except quarters/region_only
SIZE = {  # marker px, label px
    "столица провинции": (40, 32), "город": (23, 25), "малый город": (18, 21), "деревня": (11, 17),
    "руины": (15, 17), "висячее/высотное": (16, 17), "узел подъёма": (23, 20), "храм": (18, 18),
    "квартал": (11, 16), "постоялый двор": (12, 17), "маяк": (14, 17), "место": (10, 17),
    "разлом": (30, 22), "область": (0, 20),
}
PRIORITY = ["столица провинции", "разлом", "город", "узел подъёма", "малый город", "храм", "висячее/высотное",
            "руины", "квартал", "постоялый двор", "маяк", "место", "деревня", "область"]

def hexdark(c, f=0.55):
    c = c.lstrip("#"); r, g, b = [int(c[i:i + 2], 16) for i in (0, 2, 4)]
    return "#%02x%02x%02x" % (int(r * f), int(g * f), int(b * f))

# ------------------------------------------------------------------ geometry utils
def smooth_path(pts, per=16):
    P = np.array(pts, float)
    if len(P) < 3:
        return np.array([P[0] + (P[-1] - P[0]) * t for t in np.linspace(0, 1, per + 1)]), list(range(0, per + 1, per))
    ext = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out, idx = [], []
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
        idx.append(len(out))
        for t in np.linspace(0, 1, per, endpoint=False):
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    idx.append(len(out)); out.append(P[-1])
    return np.array(out), idx

def plen(a):
    return float(np.sum(np.hypot(*np.diff(a, axis=0).T))) if len(a) > 1 else 0.0

def load(path=None):
    L = json.load(open(path or os.path.join(HERE, "layout.json"), encoding="utf-8"))
    L["_pl"] = {p["id"]: p for p in L["places"]}
    L["_prov"] = {p["id"]: p for p in L["provinces"]}
    for p in L["provinces"]:
        p["_geom"] = unary_union([Polygon(r).buffer(0) for r in p["polygons"]])
    L["_plateau"] = unary_union([Polygon(r).buffer(0) for r in L["plateau"]])
    return L

# ------------------------------------------------------------------ report
def road_graph(L):
    G = {}
    def add(a, b, w, kind):
        G.setdefault(a, []).append((b, w, kind)); G.setdefault(b, []).append((a, w, kind))
    for r in L["roads"]:
        dense, idx = smooth_path(r["pts"])
        last = None
        for k, s in enumerate(r["stops"]):
            if s is None: continue
            if last is not None:
                a, b = last[1], idx[k]
                add(last[0], s, plen(dense[a:b + 1]), r["kind"])
            last = (s, idx[k])
    return G

def dijkstra(G, src, dst):
    dist = {src: 0.0}; prev = {}; pq = [(0.0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if u == dst: break
        if d > dist.get(u, 1e18): continue
        for v, w, kind in G.get(u, []):
            ww = 0.0 if kind == "lift" else w
            nd = d + ww
            if nd < dist.get(v, 1e18):
                dist[v] = nd; prev[v] = (u, w, kind); heapq.heappush(pq, (nd, v))
    if dst not in dist: return None
    path, u = [], dst
    while u != src:
        p = prev[u]; path.append((p[0], u, p[1], p[2])); u = p[0]
    return dist[dst], path[::-1]

def report(L):
    G = road_graph(L); kpd = L["meta"]["scale"]["km_per_day"]; pl = L["_pl"]
    pairs = [("prichal", "fort"), ("fort", "dozor"), ("prichal", "dozor"), ("fort", "hor"), ("fort", "verf"),
             ("fort", "kuznya"), ("kuznya", "dozor"), ("mol", "solyony"), ("prichal", "kuznya"), ("hor", "dozor")]
    print("== пути по дорогам (ходьба; лучи/лифт = 0 км пешком) ==")
    for a, b in pairs:
        r = dijkstra(G, a, b)
        if not r: print(a, b, "нет пути"); continue
        d, path = r
        lifts = sum(1 for p in path if p[3] == "lift")
        print(f"{pl[a]['name']} → {pl[b]['name']}: {d:.0f} км ≈ {d / kpd:.1f} дн." + (" (+ подъём лучами)" if lifts else ""))
        print("    " + " → ".join([pl[path[0][0]]["name"]] + [pl[p[1]]["name"] for p in path]))
    # straight-line (sea / air) distances
    def sl(a, b): return math.hypot(pl[a]["x"] - pl[b]["x"], pl[a]["y"] - pl[b]["y"])
    print("== по прямой (море/воздух) ==")
    for a, b in [("prichal", "oskolok"), ("fort", "oskolok"), ("prichal", "nizhny"), ("dozor", "oskolok"), ("solyony", "nizhny"), ("prichal", "dozor")]:
        d = sl(a, b); print(f"{pl[a]['name']} ⇢ {pl[b]['name']}: {d:.0f} км ≈ {d / kpd:.1f} дн. пешком-экв.")
    t = [r for r in L["roads"] if r["id"] == "tract"][0]
    d, _ = smooth_path(t["pts"]); print(f"Береговой тракт целиком: {plen(d):.0f} км ≈ {plen(d) / kpd:.1f} дн.")
    # extents
    xs = [p["x"] for p in L["places"]]; ys = [p["y"] for p in L["places"]]
    allg = unary_union([p["_geom"] for p in L["provinces"]]); b = allg.bounds
    print(f"Протяжённость суши: x {b[0]:.0f}…{b[2]:.0f} ({b[2]-b[0]:.0f} км), y {b[1]:.0f}…{b[3]:.0f} ({b[3]-b[1]:.0f} км)")
    # checks
    print("== проверка: место внутри своей провинции (допуск 8 км) ==")
    bad = 0
    for p in L["places"]:
        g = L["_prov"][p["province"]]["_geom"]
        if g.distance(Point(p["x"], p["y"])) > 8 and not p.get("label_only") and not p.get("outside_ok"):
            print("  ВНЕ:", p["name"], p["province"], p["x"], p["y"], f"dist={g.distance(Point(p['x'], p['y'])):.1f}"); bad += 1
        elif g.distance(Point(p["x"], p["y"])) > 0 and not p.get("hanging") and p["type"] != "висячее/высотное":
            print("  у края (вне полигона, <8 км):", p["name"], f"{g.distance(Point(p['x'], p['y'])):.1f}")
    print("  вне:", bad)
    from itertools import combinations
    print("== проверка: места ближе 6 км друг к другу ==")
    n = 0
    for a, b in combinations(L["places"], 2):
        if a.get("label_only") or b.get("label_only"): continue
        if a.get("quarter_of") == b["id"] or b.get("quarter_of") == a["id"]: continue
        if a["province"] != b["province"]: continue
        d = math.hypot(a["x"] - b["x"], a["y"] - b["y"])
        if d < 6: print(f"  {a['name']} ~ {b['name']}: {d:.1f} км"); n += 1
    print("  пар:", n)
    print("мест всего:", len(L["places"]), "| на схеме страны:", len([p for p in L["places"] if show_in_country(p)]))

def show_in_country(p):
    return p["type"] != "квартал" and not p.get("region_only")

# ------------------------------------------------------------------ labels
def wrap(name, maxc=17):
    if len(name) <= maxc or " " not in name: return name
    words = name.split(" "); best = None
    for i in range(1, len(words)):
        a, b = " ".join(words[:i]), " ".join(words[i:])
        sc = abs(len(a) - len(b))
        if best is None or sc < best[0]: best = (sc, a + "\n" + b)
    return best[1]

class Placer:
    def __init__(self, ax, fig, px_w, px_h):
        self.ax, self.fig = ax, fig
        self.rects = []        # occupied (x0,y0,x1,y1) display px
        self.W, self.H = px_w, px_h
        self.rend = fig.canvas.get_renderer()
        self.warn = []
    def d2p(self, x, y):
        return self.ax.transData.transform((x, y))
    def p2d(self, x, y):
        return self.ax.transData.inverted().transform((x, y))
    def add_rect(self, r): self.rects.append(r)
    def free(self, r, pad=2, frame=None):
        x0, y0, x1, y1 = r
        fr = frame or (4, 4, self.W - 4, self.H - 4)
        if x0 < fr[0] or y0 < fr[1] or x1 > fr[2] or y1 > fr[3]: return False
        for a in self.rects:
            if x0 - pad < a[2] and x1 + pad > a[0] and y0 - pad < a[3] and y1 + pad > a[1]: return False
        return True
    def overlap(self, r):
        s = 0
        for a in self.rects:
            ox = min(r[2], a[2]) - max(r[0], a[0]); oy = min(r[3], a[3]) - max(r[1], a[1])
            if ox > 0 and oy > 0: s += ox * oy
        return s
    def place(self, text_artist, mx, my, rad, frame=None, label_only=False, tag=""):
        """mx,my display px of marker; rad = marker radius px. Returns rect."""
        bb = text_artist.get_window_extent(self.rend)
        w, h = bb.width + 6, bb.height + 4
        cands = []
        rings = [0, 14, 34, 62, 100, 150, 210]
        for ri, ext in enumerate(rings):
            r = rad + 3 + ext
            offs = [(r + w / 2, 0), (r + w / 2, r * 0.7 + h * 0.3), (r + w / 2, -(r * 0.7 + h * 0.3)),
                    (-(r + w / 2), 0), (-(r + w / 2), r * 0.7 + h * 0.3), (-(r + w / 2), -(r * 0.7 + h * 0.3)),
                    (0, r + h / 2), (0, -(r + h / 2))]
            if label_only and ri == 0: offs = [(0, 0)] + offs
            for ox, oy in offs: cands.append((ox, oy, ext))
        best = None
        for ox, oy, ext in cands:
            cx, cy = mx + ox, my + oy
            rect = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
            if self.free(rect, frame=frame):
                self.rects.append(rect); return cx, cy, ext > 0, rect, True
            ov = self.overlap(rect)
            if best is None or ov < best[0]: best = (ov, cx, cy, ext, rect)
        ov, cx, cy, ext, rect = best
        self.rects.append(rect); self.warn.append(tag)
        return cx, cy, ext > 0, rect, False

# ------------------------------------------------------------------ main drawing
def nice_len(km):
    for n in (5, 10, 20, 25, 50, 100, 200):
        if n >= km: return n
    return 200

def draw(L, out, focus=None, width=4400, bbox=None, title=None):
    pl, provs = L["_pl"], L["_prov"]
    meta = L["meta"]; kpd = meta["scale"]["km_per_day"]
    country = focus is None and bbox is None
    C = meta["canvas"]
    if bbox is not None:
        x0, y0, x1, y1 = bbox
        w, h = x1 - x0, y1 - y0
        top_px, bot_px = 140.0, 200.0
        ppk = width / max(w, 1e-6)
        for _ in range(4):
            top, bot = top_px / ppk, bot_px / ppk
            ppk = width / max(w, 1e-6)
            # height follows data+bands; width is fixed
            _H = (h + top + bot) * ppk
            if _H < 1: break
        top, bot = top_px / ppk, bot_px / ppk
    elif country:
        x0, x1, y0, y1 = C["xmin"], C["xmax"], C["ymin"], C["ymax"]
        w, h = x1 - x0, y1 - y0
        top, bot = 58, 130
        ppk = width / w
    else:
        g = provs[focus]["_geom"]; bx0, by0, bx1, by1 = g.bounds
        for q in L["places"]:
            if q["province"] == focus:
                bx0, by0, bx1, by1 = min(bx0, q["x"] - 4), min(by0, q["y"] - 4), max(bx1, q["x"] + 4), max(by1, q["y"] + 4)
        m = 0.10 * max(bx1 - bx0, by1 - by0) + 6
        x0, x1, y0, y1 = bx0 - m, bx1 + m, by0 - m, by1 + m
        w, h = x1 - x0, y1 - y0
        top_px, bot_px = 150.0, 330.0
        ppk = 3300.0 / max(w, h * 1.2)
        for _ in range(4):
            top, bot = top_px / ppk, bot_px / ppk
            ppk = 3300.0 / max(w, h + top + bot)
        top, bot = top_px / ppk, bot_px / ppk
    Y0, Y1 = y0 - bot, y1 + top
    Wpx, Hpx = int(round(w * ppk)), int(round((Y1 - Y0) * ppk))
    fig = plt.figure(figsize=(Wpx / DPI, Hpx / DPI), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(x0, x1); ax.set_ylim(Y0, Y1); ax.axis("off")
    fig.patch.set_facecolor(PANEL)
    frame = Rectangle((x0, y0), w, h, fc=SEA, ec="none", zorder=0); ax.add_patch(frame)
    def clip(a): a.set_clip_path(frame); return a
    kpx = 1.0 / ppk                                    # km per px
    sizef = 1.12 if country else (1.55 if bbox is not None else 1.75)  # label scale
    def lw(px): return px * PT

    # ---- land masses
    land = unary_union([provs[i]["_geom"] for i in provs])
    for d, col in ((16, SEA_SHALLOW2), (9, SEA_SHALLOW), (4, "#e4f1f6")):
        poly = land.buffer(d)
        for gg in ([poly] if poly.geom_type == "Polygon" else poly.geoms):
            clip(ax.add_patch(MPoly(np.array(gg.exterior.coords), fc=col, ec="none", zorder=1)))
    plateau = L["_plateau"]
    def fill_geom(geom, fc, ec="none", z=2, alpha=1.0, lwpx=0, ls="-"):
        for gg in ([geom] if geom.geom_type == "Polygon" else geom.geoms):
            verts = list(gg.exterior.coords); codes = [1] + [2] * (len(verts) - 2) + [79]
            for hole in gg.interiors:
                hv = list(hole.coords); verts += hv; codes += [1] + [2] * (len(hv) - 2) + [79]
            clip(ax.add_patch(PathPatch(MPath(np.array(verts), codes), fc=fc, ec=ec, lw=lw(lwpx), zorder=z, alpha=alpha, ls=ls)))
    # tiers
    def mixc(c1, c2, t):
        c1 = c1.lstrip("#"); c2 = c2.lstrip("#")
        a_ = [int(c1[k:k + 2], 16) for k in (0, 2, 4)]; b_ = [int(c2[k:k + 2], 16) for k in (0, 2, 4)]
        return "#%02x%02x%02x" % tuple(int(a_[k] * (1 - t) + b_[k] * t) for k in range(3))
    for i, p in provs.items():
        base = PLATEAU if p["tier"] == "плато" else (LOWLAND if p["tier"] == "нижний берег" else ISLAND)
        t_ = 0.34 if (country or i == focus) else 0.08
        fill_geom(p["_geom"], mixc(base, p["color"], t_), z=2)
    # cliff band + hatching around plateau
    band = plateau.buffer(7).difference(plateau)
    fill_geom(band, "#8a7a62", z=2.2, alpha=0.55)
    rng = np.random.default_rng(5)
    for gg in ([plateau] if plateau.geom_type == "Polygon" else plateau.geoms):
        ring = gg.exterior; Ltot = ring.length; s = 0
        while s < Ltot:
            p0 = ring.interpolate(s); p1 = ring.interpolate(min(s + 0.5, Ltot))
            dx, dy = p1.x - p0.x, p1.y - p0.y; nn = math.hypot(dx, dy) or 1
            nx, ny = dy / nn, -dx / nn
            if gg.contains(Point(p0.x + nx * 0.3, p0.y + ny * 0.3)): nx, ny = -nx, -ny
            ln = rng.uniform(3.0, 7.2)
            clip(ax.plot([p0.x, p0.x + nx * ln], [p0.y, p0.y + ny * ln], color="#5d4a30", lw=lw(1.3), zorder=2.3, solid_capstyle="butt")[0])
            s += rng.uniform(2.2, 3.4)
        xs, ys = ring.xy; clip(ax.plot(xs, ys, color="#4d3a22", lw=lw(3), zorder=2.4)[0])
    # island/lowland coast lines
    for i, p in provs.items():
        if p["tier"] != "плато":
            for gg in ([p["_geom"]] if p["_geom"].geom_type == "Polygon" else p["_geom"].geoms):
                xs, ys = gg.exterior.xy; clip(ax.plot(xs, ys, color="#6f6a52", lw=lw(2), zorder=2.4)[0])
    # province tint

    # ---- mountains
    mt = L["features"]["mountains"]; r2 = np.random.default_rng(mt["seed"]); kz = provs[mt["province"]]["_geom"]
    cnt = 0; pts = []
    while cnt < mt["count"]:
        px_ = mt["center"][0] + r2.normal(0, mt["rx"] / 2.2); py_ = mt["center"][1] + r2.normal(0, mt["ry"] / 2.2)
        if kz.contains(Point(px_, py_)) and all(math.hypot(px_ - a, py_ - b) > 9 for a, b in pts):
            pts.append((px_, py_)); cnt += 1
    for (mx_, my_) in sorted(pts, key=lambda t: -t[1]):
        s = r2.uniform(7, 11)
        clip(ax.add_patch(MPoly([(mx_ - s, my_ - s * .55), (mx_, my_ + s), (mx_ + s, my_ - s * .55)], fc="#a79b86", ec="#4b4033", lw=lw(1.4), zorder=3)))
        clip(ax.add_patch(MPoly([(mx_ - s * .33, my_ + s * .33), (mx_, my_ + s), (mx_ + s * .33, my_ + s * .33), (mx_ + s * .1, my_ + s * .15), (mx_ - s * .1, my_ + s * .2)], fc="white", ec="none", zorder=3.1)))

    # ---- river + waterfall
    rv = L["river"]
    d1, _ = smooth_path(rv["pts"]); d2, _ = smooth_path(rv["low_pts"])
    for dd in (d1, d2):
        clip(ax.plot(dd[:, 0], dd[:, 1], color="#ffffff", lw=lw(6), zorder=3.2, alpha=.7)[0])
        clip(ax.plot(dd[:, 0], dd[:, 1], color="#2f86c0", lw=lw(3.4), zorder=3.3, solid_capstyle="round")[0])
    wx, wy = rv["waterfall"]
    for k in range(-2, 3):
        clip(ax.plot([wx + k * 1.6 - 3, wx + k * 1.6 - 7], [wy, wy - 1], color="#e9f6ff", lw=lw(2.2), zorder=3.4)[0])
    clip(ax.plot([wx - 4], [wy], marker="v", ms=11 * PT, mfc="#2f86c0", mec="white", zorder=3.5, ls="none")[0])

    # ---- km grid (scale feel)
    gstep = 100 if country else (50 if w > 240 else 25)
    gx = math.ceil(x0 / gstep) * gstep
    while gx < x1:
        clip(ax.plot([gx, gx], [y0, y1], color="#ffffff", lw=lw(1.4), alpha=.45, zorder=3.05, ls=(0, (2, 3)))[0]); gx += gstep
    gy = math.ceil(y0 / gstep) * gstep
    while gy < y1:
        clip(ax.plot([x0, x1], [gy, gy], color="#ffffff", lw=lw(1.4), alpha=.45, zorder=3.05, ls=(0, (2, 3)))[0]); gy += gstep
    gx = math.ceil(x0 / gstep) * gstep
    while gx < x1:
        t = ax.text(gx, y0 + 3 * kpx * 2.2, f"{gx:g}", fontsize=17 * PT, color="#35566b", ha="center", va="bottom", zorder=6); gx += gstep
    gy = math.ceil(y0 / gstep) * gstep
    while gy < y1:
        ax.text(x0 + 4 * kpx * 2.2, gy + 1.5 * kpx * 2, f"{gy:g}", fontsize=17 * PT, color="#35566b", ha="left", va="bottom", zorder=6); gy += gstep
    ax.text(x1 - 4 * kpx * 2.2, y0 + 3 * kpx * 2.2, "км (сетка)", fontsize=17 * PT, color="#35566b", ha="right", va="bottom", zorder=6)

    # ---- roads
    daydots = []
    for r in L["roads"]:
        dense, idx = smooth_path(r["pts"])
        if r["kind"] == "road":
            wpx = 4.0 if r.get("named") else 2.6
            clip(ax.plot(dense[:, 0], dense[:, 1], color="#fffbe8", lw=lw(wpx + 3), zorder=3.6, solid_capstyle="round")[0])
            clip(ax.plot(dense[:, 0], dense[:, 1], color="#6b4423", lw=lw(wpx), zorder=3.7, solid_capstyle="round")[0])
        elif r["kind"] == "bridge":
            clip(ax.plot(dense[:, 0], dense[:, 1], color="#2b2118", lw=lw(9), zorder=3.8, solid_capstyle="butt")[0])
            clip(ax.plot(dense[:, 0], dense[:, 1], color="#f0c470", lw=lw(4.5), zorder=3.9, solid_capstyle="butt")[0])
        elif r["kind"] == "lift":
            clip(ax.plot(dense[:, 0], dense[:, 1], color="#9b4dff", lw=lw(8), zorder=3.8, alpha=.25)[0])
            clip(ax.plot(dense[:, 0], dense[:, 1], color="#7a2bd6", lw=lw(2.6), zorder=3.9)[0])
        if r.get("days"):
            cum = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(dense, axis=0).T))])
            t = kpd
            while t < cum[-1] - 3:
                j = int(np.searchsorted(cum, t)); daydots.append(dense[j]); t += kpd
    if daydots:
        dd = np.array(daydots)
        clip(ax.plot(dd[:, 0], dd[:, 1], ls="none", marker="o", ms=7 * PT, mfc="white", mec="#6b4423", mew=lw(1.8), zorder=3.95)[0])

    # ---- routes (air / sea)
    route_boxes = []
    for rt in L["routes"]:
        pts = np.array(rt["pts"], float)
        col = "#5b4b8a" if rt["kind"] == "air" else "#1f5f8b"
        d, _ = smooth_path(rt["pts"])
        if not (x0 + 5 < pts[-1][0] < x1 - 5 and y0 + 5 < pts[-1][1] < y1 - 5): continue
        clip(ax.plot(d[:-3, 0], d[:-3, 1], color=col, lw=lw(3), ls=(0, (5, 4)), zorder=3.7)[0])
        ar = FancyArrowPatch(tuple(d[-8]), tuple(d[-1]), arrowstyle="-|>", mutation_scale=34 * PT, color=col, lw=lw(3), zorder=3.8)
        ax.add_patch(clip(ar))
        route_boxes.append((rt, d))

    # ---- province borders
    for i, p in provs.items():
        for gg in ([p["_geom"]] if p["_geom"].geom_type == "Polygon" else p["_geom"].geoms):
            xs, ys = gg.exterior.xy
            if country or i == focus:
                clip(ax.plot(xs, ys, color=hexdark(p["color"], .55), lw=lw(3.2 if i == focus else 2.6), ls=(0, (6, 3)) if i != focus else "-", zorder=4.0)[0])

    # ---- markers + labels
    fig.canvas.draw()
    placer = Placer(ax, fig, Wpx, Hpx)
    fx0, fy0 = placer.d2p(x0, y0); fx1, fy1 = placer.d2p(x1, y1)
    FR = (fx0 + 5, fy0 + 5, fx1 - 5, fy1 - 5)

    vis = []
    for p in L["places"]:
        if country and not show_in_country(p): continue
        if bbox is not None:
            if p["x"] < x0 - 2 or p["x"] > x1 + 2 or p["y"] < y0 - 2 or p["y"] > y1 + 2:
                continue
        if not country and bbox is None:
            if p["province"] != focus and p["type"] not in ("столица провинции", "город"): continue
        if not (x0 - 2 <= p["x"] <= x1 + 2 and y0 - 2 <= p["y"] <= y1 + 2): continue
        vis.append(p)
    # place obstacles first: all marker rects
    mk_rect = {}
    for p in vis:
        ms, _ = SIZE.get(p["type"], (10, 16))
        cx, cy = placer.d2p(p["x"], p["y"]); rr = ms * 0.5 * (1.0 if country else 1.5) + 2
        mk_rect[p["id"]] = (cx - rr, cy - rr, cx + rr, cy + rr)
    for p in vis:
        if p.get("label_only"): continue
        placer.add_rect(mk_rect[p["id"]])

    # province names (country mode) -> reserve spots first
    pname_items = []
    if country:
        for i, p in provs.items():
            nm = p["name"].upper()
            g = p["_geom"]; gb = g.bounds
            cand = []
            for size in (58, 50, 42, 34):
                t = ax.text(0, 0, nm if len(nm) < 15 or size > 40 else nm, fontsize=size * PT, fontweight="bold", color=hexdark(p["color"], .5),
                            ha="center", va="center", alpha=0.0)
                bb = t.get_window_extent(placer.rend); t.remove()
                wpx_, hpx_ = bb.width + 12, bb.height + 8
                wk, hk = wpx_ * kpx, hpx_ * kpx
                best = None
                for gx in np.linspace(gb[0], gb[2], 14):
                    for gy in np.linspace(gb[1], gb[3], 18):
                        r_ = box(gx - wk / 2, gy - hk / 2, gx + wk / 2, gy + hk / 2)
                        inside = g.intersection(r_).area / r_.area
                        if inside < 0.97: continue
                        cx, cy = placer.d2p(gx, gy)
                        rect = (cx - wpx_ / 2, cy - hpx_ / 2, cx + wpx_ / 2, cy + hpx_ / 2)
                        ov = placer.overlap(rect)
                        sc = ov + 0.0001 * abs(gx - g.centroid.x) + 0.0001 * abs(gy - g.centroid.y)
                        if best is None or sc < best[0]: best = (sc, gx, gy, rect, ov)
                if best and best[4] == 0:
                    cand = (size, best); break
                if best and (not cand or best[0] < cand[1][0]): cand = (size, best)
            if not cand or cand[1][4] > 0:
                # try outside the polygon: above / below / sides
                size = 40
                t = ax.text(0, 0, nm, fontsize=size * PT, fontweight="bold", alpha=0.0); bb = t.get_window_extent(placer.rend); t.remove()
                wk, hk = (bb.width + 12) * kpx, (bb.height + 8) * kpx
                opts = [((gb[0] + gb[2]) / 2, gb[3] + hk * 0.7), ((gb[0] + gb[2]) / 2, gb[1] - hk * 0.7), (gb[0] - wk * 0.55, (gb[1] + gb[3]) / 2), (gb[2] + wk * 0.55, (gb[1] + gb[3]) / 2)]
                bo = None
                for gx, gy in opts:
                    cx, cy = placer.d2p(gx, gy)
                    rect = (cx - (bb.width + 12) / 2, cy - (bb.height + 8) / 2, cx + (bb.width + 12) / 2, cy + (bb.height + 8) / 2)
                    ov = placer.overlap(rect) + (0 if placer.free(rect, frame=FR) else 1e6)
                    if bo is None or ov < bo[0]: bo = (ov, gx, gy, rect)
                cand = (size, (bo[0], bo[1], bo[2], bo[3], bo[0]))
            size, (sc, gx, gy, rect, ov) = cand
            placer.add_rect(rect)
            pname_items.append((p, nm, size, gx, gy))
        for p, nm, size, gx, gy in pname_items:
            t = ax.text(gx, gy, nm, fontsize=size * PT, fontweight="bold", color=hexdark(p["color"], .45), ha="center", va="center", zorder=5.0, alpha=0.88)
            t.set_path_effects([pe.withStroke(linewidth=lw(4), foreground="#ffffffcc")])

    # route labels (reserve)
    for rt, d in route_boxes:
        tx, ty = d[-1]
        if rt["kind"] == "air":
            t = ax.text(tx + 3, ty - 6, rt["label"], fontsize=21 * sizef * PT, color="#5b4b8a", ha="left", va="center", fontweight="bold", zorder=6)
        else:
            t = ax.text(tx + 8, ty + 12, rt["label"], fontsize=21 * sizef * PT, color="#1f5f8b", ha="left", va="center", fontweight="bold", zorder=6)
        t.set_path_effects([pe.withStroke(linewidth=lw(3.5), foreground="#ffffffdd")])
        bb = t.get_window_extent(placer.rend)
        if bb.x1 > FR[2]:  # shift left
            t.set_ha("right"); t.set_x(tx - 8); bb = t.get_window_extent(placer.rend)
        placer.add_rect((bb.x0 - 3, bb.y0 - 3, bb.x1 + 3, bb.y1 + 3))

    # compass obstacle (country)
    if country:
        cxk, cyk = 836, 553
        cx0, cy0 = placer.d2p(cxk - 40, cyk - 40); cx1, cy1 = placer.d2p(cxk + 40, cyk + 40)
        placer.add_rect((cx0, cy0, cx1, cy1))

    # markers
    for p in sorted(vis, key=lambda q: PRIORITY.index(q["type"]) if q["type"] in PRIORITY else 99, reverse=True):
        if p.get("label_only"): continue
        t = p["type"]; ms, _ = SIZE.get(t, (10, 16)); ms *= (1.0 if country else 1.5)
        ctx = (not country) and p["province"] != focus
        pc = provs[p["province"]]["color"]
        z = 7
        kw = dict(ls="none", zorder=z)
        if ctx: kw.update(alpha=.6)
        if t == "столица провинции":
            ax.plot([p["x"]], [p["y"]], marker="*", ms=ms * PT * 1.15, mfc="#ffd34e", mec="#2b2118", mew=lw(2.2), **kw)
        elif t == "город":
            ax.plot([p["x"]], [p["y"]], marker="s", ms=ms * PT, mfc="white", mec="#2b2118", mew=lw(2.6), **kw)
        elif t == "малый город":
            ax.plot([p["x"]], [p["y"]], marker="o", ms=ms * PT, mfc="white", mec="#2b2118", mew=lw(2.4), **kw)
        elif t == "деревня":
            ax.plot([p["x"]], [p["y"]], marker="o", ms=ms * PT, mfc="#3b2f22", mec="white", mew=lw(1.4), **kw)
        elif t == "руины":
            ax.plot([p["x"]], [p["y"]], marker="X", ms=ms * PT, mfc="#b5651d", mec="#2b2118", mew=lw(1.6), **kw)
        elif t == "висячее/высотное":
            ax.plot([p["x"]], [p["y"]], marker="D", ms=ms * PT, mfc="#8fe3f5", mec="#0b4c6b", mew=lw(2), **kw)
        elif t == "узел подъёма":
            ax.plot([p["x"]], [p["y"]], marker="H", ms=ms * PT, mfc="#ff9f1c", mec="#5a2d00", mew=lw(2.4), **kw)
        elif t == "храм":
            ax.plot([p["x"]], [p["y"]], marker="P", ms=ms * PT, mfc="#f1ddff", mec="#4b2a6b", mew=lw(2), **kw)
        elif t == "квартал":
            ax.plot([p["x"]], [p["y"]], marker="s", ms=ms * PT, mfc="#fff3c4", mec="#6b4423", mew=lw(1.6), **kw)
        elif t == "постоялый двор":
            ax.plot([p["x"]], [p["y"]], marker="p", ms=ms * PT, mfc="#d9c28f", mec="#2b2118", mew=lw(1.8), **kw)
        elif t == "маяк":
            ax.plot([p["x"]], [p["y"]], marker="^", ms=ms * PT, mfc="#fff27a", mec="#2b2118", mew=lw(1.8), **kw)
        elif t == "место":
            ax.plot([p["x"]], [p["y"]], marker="o", ms=ms * PT, mfc="none", mec="#2b2118", mew=lw(2), **kw)
        elif t == "разлом":
            ax.plot([p["x"]], [p["y"]], marker=(8, 1, 0), ms=ms * PT, mfc="#8a00d4", mec="#1a0030", mew=lw(2), **kw)
        if p.get("hanging"):
            ax.plot([p["x"]], [p["y"]], marker="o", ms=(ms + 12) * PT, mfc="none", mec="#0b6c9b", mew=lw(2), ls="none", zorder=z - .1)

    # labels (priority order)
    order = sorted(vis, key=lambda q: PRIORITY.index(q["type"]) if q["type"] in PRIORITY else 99)
    leaders = []
    for p in order:
        t = p["type"]; ms, fs = SIZE.get(t, (10, 16)); fs *= sizef
        ctx = (not country) and p["province"] != focus
        name = p["name"]
        if t == "храм" and name.startswith("Храм "): pass
        name = wrap(name, 16 if fs < 22 else 14)
        style = dict(fontsize=fs * PT, color=INK, fontweight="normal", fontstyle="normal")
        if t in ("столица провинции", "город"): style.update(fontweight="bold")
        if t == "столица провинции": style.update(fontweight="bold")
        if t == "руины": style.update(fontstyle="italic", color="#6b3b10")
        if t == "висячее/высотное": style.update(fontstyle="italic", color="#0b4c6b")
        if t == "узел подъёма": style.update(fontweight="bold", color="#7a3b00")
        if t == "разлом": style.update(fontweight="bold", color="#5a0090")
        if t == "храм": style.update(color="#4b2a6b")
        if t == "область": style.update(fontstyle="italic", color="#43613a", fontweight="bold")
        if t == "квартал": style.update(color="#6b4423")
        if ctx: style.update(color="#6e6558", fontweight="normal")
        txt = ax.text(0, 0, name, ha="center", va="center", zorder=8, linespacing=0.95, **style)
        txt.set_path_effects([pe.withStroke(linewidth=lw(3.6), foreground="#fffdf2e6")])
        mx, my = placer.d2p(p["x"], p["y"])
        rad = ms * 0.5 * (1.0 if country else 1.5) + (9 if p.get("hanging") else 2)
        cx, cy, lead, rect, ok = placer.place(txt, mx, my, rad if t != "область" else 0, frame=FR, label_only=bool(p.get("label_only")), tag=p["name"])
        dx, dy = placer.p2d(cx, cy)
        txt.set_position((dx, dy))
        if lead:
            # leader line from marker to nearest rect edge point
            ex = min(max(mx, rect[0]), rect[2]); ey = min(max(my, rect[1]), rect[3])
            a = placer.p2d(mx, my); b = placer.p2d(ex, ey)
            ax.plot([a[0], b[0]], [a[1], b[1]], color="#2b2118", lw=lw(1.2), zorder=7.5, alpha=.8)
    # waterfall label
    # (generic feature labels: river/waterfall; ordinary text, not places)
    for txt_, (fx, fy), col in (("водопад", (wx, wy), "#1f6aa0"),):
        if x0 < fx < x1 and y0 < fy < y1:
            t = ax.text(0, 0, txt_, fontsize=16 * sizef * PT, fontstyle="italic", color=col, ha="center", va="center", zorder=8)
            t.set_path_effects([pe.withStroke(linewidth=lw(3), foreground="#fffdf2e6")])
            mx, my = placer.d2p(fx, fy)
            cx, cy, lead, rect, ok = placer.place(t, mx, my, 10, frame=FR, tag="водопад")
            t.set_position(placer.p2d(cx, cy))
    if (x0 < 330 < x1) and (y0 < 262 < y1):
        pass

    # ---- legend / scale / title
    sbx = x0 + 8 * kpx * 2; 
    def T(x, y, s, size, **kw):
        t = ax.text(x, y, s, fontsize=size * PT, **kw); return t
    # title
    if bbox is not None:
        cap = title or "район Звёздного Причала — схема"
        lines = cap.split("\n") if "\n" in cap else cap.split(" | ")
        T((x0 + x1) / 2, y1 + top * (0.68 if len(lines) > 1 else 0.62), lines[0], 40, ha="center", va="center", fontweight="bold", color=INK)
        sub = lines[1] if len(lines) > 1 else "схема  •  км  •  море / низина / плато  •  черновик, не канон"
        T((x0 + x1) / 2, y1 + top * 0.24, sub, 20, ha="center", va="center", color="#4a3d2e")
        # лёгкая сетка 20 км — удобнее сравнивать варианты
        for gx in range(int(math.ceil(x0 / 20) * 20), int(x1) + 1, 20):
            ax.plot([gx, gx], [y0, y1], color="#2b2118", lw=lw(0.6), alpha=0.10, zorder=2.05, clip_path=frame)
        for gy in range(int(math.ceil(y0 / 20) * 20), int(y1) + 1, 20):
            ax.plot([x0, x1], [gy, gy], color="#2b2118", lw=lw(0.6), alpha=0.10, zorder=2.05, clip_path=frame)
    elif country:
        T((x0 + x1) / 2, y1 + top * 0.62, meta["title"], 66, ha="center", va="center", fontweight="bold", color=INK)
        T((x0 + x1) / 2, y1 + top * 0.20, "вид строго сверху  •  x — восток, y — север  •  вся страна ≈ 800 км ≈ 3 недели пешком (≈ 40 км/день)  •  провинция ≈ неделя пути (200–280 км)", 25, ha="center", va="center", color="#4a3d2e")
    else:
        pv = provs[focus]
        T((x0 + x1) / 2, y1 + top * 0.62, f"{pv['num']}. {pv['name']} — приближение схемы страны", 46, ha="center", va="center", fontweight="bold", color=hexdark(pv["color"], .5))
        T((x0 + x1) / 2, y1 + top * 0.20, f"ярус: {pv['tier']}  •  та же система координат (км), что и на схеме страны  •  черновик, не канон", 22, ha="center", va="center", color="#4a3d2e")
    # frame border
    ax.add_patch(Rectangle((x0, y0), w, h, fc="none", ec=INK, lw=lw(4), zorder=20))
    # scale bar
    Lk = 800 if country else nice_len(w * 0.30)
    bx = (0 if country else x0 + 110 * kpx)
    tickf = 22 if country else 30
    if country:
        by = y0 - bot * 0.20; barh = 4.4; ylab_up = by + 7; ylab_dn = by - 7
    else:
        by = y0 - 100 * kpx; barh = 24 * kpx; ylab_up = by + 22 * kpx; ylab_dn = by - 22 * kpx
    step = 100 if country else Lk / 4
    nseg = int(round(Lk / step))
    for k in range(nseg):
        ax.add_patch(Rectangle((bx + k * step, by - barh / 2), step, barh, fc="#2b2118" if k % 2 == 0 else "white", ec="#2b2118", lw=lw(2), zorder=20))
    for k in range(nseg + 1):
        km = k * step
        T(bx + km, ylab_up, f"{km:g}", tickf, ha="center", va="bottom", color=INK, fontweight="bold")
        T(bx + km, ylab_dn, (f"≈{km / kpd:g} дн." if country else f"≈{km / kpd:.1f} д."), tickf - 3, ha="center", va="top", color="#5b4630")
    T(bx + Lk + (6 if country else 24 * kpx), by, "км" if country else "км  /  ≈ дни пешком (40 км/день)", tickf, ha="left", va="center", color=INK)
    # legend
    lx = (bx + Lk + (200 if country else 0)) if country else bx
    items = [("столица провинции", "*"), ("город", "s"), ("малый город", "o"), ("деревня", "o"), ("руины", "X"), ("висячее / высотное", "D"), ("узел подъёма", "H"), ("храм", "P")]
    if not country: items.append(("квартал города", "s"))
    if country:
        ly = [y0 - bot * 0.43, y0 - bot * 0.62, y0 - bot * 0.81]
        lx0 = x0 + 14
        # row 1: markers
        cx_ = lx0
        for name, mk_ in items:
            col = {"*": "#ffd34e", "s": "white", "o": "white" if name == "малый город" else "#3b2f22", "X": "#b5651d", "D": "#8fe3f5", "H": "#ff9f1c", "P": "#f1ddff"}[mk_]
            ax.plot([cx_], [ly[0]], marker=mk_ if mk_ != "*" else "*", ms=(24 if mk_ == "*" else 15) * PT, mfc=col, mec="#2b2118", mew=lw(2), ls="none", zorder=20)
            t = T(cx_ + 9, ly[0], name, 23, ha="left", va="center", color=INK)
            bb = t.get_window_extent(placer.rend); cx_ += 9 + bb.width * kpx + 28
        # row 2: lines
        cx_ = lx0
        def seg(col, lwp, ls="-", glow=None):
            nonlocal cx_
            if glow: ax.plot([cx_, cx_ + 34], [ly[1]] * 2, color=glow, lw=lw(8), alpha=.25, zorder=19)
            ax.plot([cx_, cx_ + 34], [ly[1]] * 2, color=col, lw=lw(lwp), ls=ls, zorder=20)
        for name, kind in (("дорога / тракт", "road"), ("мост", "bridge"), ("лучи-подъёмники", "lift"), ("река", "river"), ("граница провинции", "border"), ("обрыв плато", "cliff"), ("маршрут (воздух/море)", "route")):
            if kind == "road": seg("#6b4423", 3.2)
            elif kind == "bridge": ax.plot([cx_, cx_ + 34], [ly[1]] * 2, color="#2b2118", lw=lw(9), zorder=19, solid_capstyle="butt"); ax.plot([cx_, cx_ + 34], [ly[1]] * 2, color="#f0c470", lw=lw(4.5), zorder=20, solid_capstyle="butt")
            elif kind == "lift": seg("#7a2bd6", 2.6, glow="#9b4dff")
            elif kind == "river": seg("#2f86c0", 3.4)
            elif kind == "border": seg("#6b3b1c", 2.6, ls=(0, (6, 3)))
            elif kind == "cliff":
                ax.plot([cx_, cx_ + 34], [ly[1] + 1.5] * 2, color="#4d3a22", lw=lw(3), zorder=20)
                for q in np.arange(cx_ + 2, cx_ + 34, 3.4): ax.plot([q, q], [ly[1] + 1.5, ly[1] - 4.5], color="#5d4a30", lw=lw(1.3), zorder=20)
            elif kind == "route": seg("#5b4b8a", 3, ls=(0, (5, 4)))
            t = T(cx_ + 40, ly[1], name, 23, ha="left", va="center", color=INK)
            bb = t.get_window_extent(placer.rend); cx_ += 40 + bb.width * kpx + 30
        # day dot legend + tiers
        cx_ = lx0
        ax.plot([cx_ + 4], [ly[2]], ls="none", marker="o", ms=7 * PT, mfc="white", mec="#6b4423", mew=lw(1.8), zorder=20)
        t = T(cx_ + 12, ly[2], "= один дневной переход ≈ 40 км по дороге", 23, ha="left", va="center", color=INK)
        cx_ += 12 + t.get_window_extent(placer.rend).width * kpx + 40
        for name, col in (("плато (верхний ярус)", PLATEAU), ("нижний берег", LOWLAND), ("отдельный остров", ISLAND)):
            ax.add_patch(Rectangle((cx_, ly[2] - 3.5), 20, 7, fc=col, ec="#4d3a22", lw=lw(1.8), zorder=20))
            t = T(cx_ + 26, ly[2], name, 23, ha="left", va="center", color=INK)
            cx_ += 26 + t.get_window_extent(placer.rend).width * kpx + 30
        # quarter note
        T(cx_ + 6, ly[2], "названия-кварталы городов и все малые детали — на 8 вырезках-приближениях", 21, ha="left", va="center", color="#5b4630", fontstyle="italic")
    else:
        ly = y0 - 250 * kpx
        cx_ = x0 + 0.04 * w
        for name, mk_ in items:
            col = {"*": "#ffd34e", "s": "white", "o": "white" if name == "малый город" else "#3b2f22", "X": "#b5651d", "D": "#8fe3f5", "H": "#ff9f1c", "P": "#f1ddff"}[mk_]
            if name == "квартал города": col = "#fff3c4"
            ax.plot([cx_], [ly], marker=mk_, ms=(34 if mk_ == "*" else 22) * PT, mfc=col, mec="#2b2118", mew=lw(2), ls="none", zorder=20)
            t = T(cx_ + 14 * kpx, ly, name, 30, ha="left", va="center", color=INK)
            bb = t.get_window_extent(placer.rend); cx_ += 14 * kpx + bb.width * kpx + 30 * kpx
            if cx_ > x1 - 0.12 * w: ly -= 42 * kpx; cx_ = x0 + 0.04 * w
    # compass
    if country:
        cxk, cyk, R_ = 836, 553, 30
        ax.add_patch(Circle((cxk, cyk), R_, fc="#fffdf2", ec=INK, lw=lw(3), zorder=15))
        ax.add_patch(MPoly([(cxk, cyk + R_ * .95), (cxk - R_ * .22, cyk), (cxk + R_ * .22, cyk)], fc=INK, ec=INK, zorder=16))
        ax.add_patch(MPoly([(cxk, cyk - R_ * .95), (cxk - R_ * .22, cyk), (cxk + R_ * .22, cyk)], fc="white", ec=INK, lw=lw(1.5), zorder=16))
        ax.add_patch(MPoly([(cxk + R_ * .95, cyk), (cxk, cyk - R_ * .18), (cxk, cyk + R_ * .18)], fc="white", ec=INK, lw=lw(1.5), zorder=16))
        ax.add_patch(MPoly([(cxk - R_ * .95, cyk), (cxk, cyk - R_ * .18), (cxk, cyk + R_ * .18)], fc="white", ec=INK, lw=lw(1.5), zorder=16))
        for s, dx, dy in (("С", 0, R_ + 8), ("Ю", 0, -R_ - 8), ("В", R_ + 8, 0), ("З", -R_ - 8, 0)):
            T(cxk + dx, cyk + dy, s, 26, ha="center", va="center", fontweight="bold", color=INK, zorder=16)
    else:
        cxk, cyk, R_ = x1 - 0.07 * w, y1 - 0.07 * h, 0.035 * min(w, h) + 3
        ax.add_patch(MPoly([(cxk, cyk + R_ * 1.6), (cxk - R_ * .45, cyk - R_ * .2), (cxk + R_ * .45, cyk - R_ * .2)], fc=INK, ec=INK, zorder=16))
        T(cxk, cyk - R_ * .75, "С", 26, ha="center", va="center", fontweight="bold", color=INK, zorder=16)
    if placer.warn:
        print("  [предупреждение] метки без чистого места:", ", ".join(placer.warn))
    fig.savefig(out, dpi=DPI, facecolor=fig.get_facecolor())
    plt.close(fig)
    print("saved", out, f"{Wpx}x{Hpx}", "labels:", len(vis))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--country", action="store_true"); ap.add_argument("--region", type=int)
    ap.add_argument("--report", action="store_true"); ap.add_argument("--width", type=int, default=4400)
    ap.add_argument("--layout", default=None, help="путь к layout.json (по умолчанию ./layout.json)")
    ap.add_argument("--out", default=None, help="файл вывода для --country, --region или --bbox")
    ap.add_argument("--bbox", default=None, help="кроп в км: xmin,ymin,xmax,ymax")
    ap.add_argument("--title", default=None, help="заголовок для --bbox (вторая строка — после ' | ')")
    a = ap.parse_args()
    L = load(a.layout)
    if a.report: report(L); return
    if a.bbox:
        parts = [float(x) for x in a.bbox.split(",")]
        if len(parts) != 4:
            raise SystemExit("--bbox ждет xmin,ymin,xmax,ymax")
        xmin, ymin, xmax, ymax = parts
        out = a.out or os.path.join(HERE, "bbox.png")
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        draw(L, out, focus=None, width=a.width, bbox=(xmin, ymin, xmax, ymax), title=a.title)
        return
    os.makedirs(os.path.join(HERE, "regions"), exist_ok=True)
    only = a.country or a.region
    if a.country or not only:
        out = a.out if (a.out and (a.country or not a.region)) else os.path.join(HERE, "country-schematic.png")
        draw(L, out, None, a.width)
    for p in L["provinces"]:
        if a.region and p["num"] != a.region: continue
        if a.country: continue
        out = a.out if (a.out and a.region) else os.path.join(HERE, "regions", f"{p['slug']}.png")
        draw(L, out, p["id"])

if __name__ == "__main__":
    main()
