#!/usr/bin/env python3
"""[РЕГИОНЫ] форк render_art.py (v3) — художественные карты регионов. Художественная карта страны (v2) поверх layout.json — геометрия 1:1, вид сверху.

  python render_art.py          # country-art.png (4092x3344) + country-art-preview.jpg (1600 px)

Читает ТОЛЬКО layout.json (места, провинции, дороги, река, маршруты, плато). Ничего в нём не меняет.
Всё декоративное (рельеф, горы, леса, поля, болота, скалы, волны, трещины) процедурное и выведено из описаний
в regions/regions-final.md — это НЕ данные раскладки. Нужны: numpy, scipy, Pillow, matplotlib, shapely.
Порядок: раскладка подписей → растровая основа (море, суша, рельеф, горы, обрывы, тени) → спрайты (леса, поля,
скалы, болота) → векторный слой (волны, реки, дороги, значки, подписи, картуш, роза ветров, шкала, легенда).
"""
import os, sys, math, json, time
import numpy as np
import scipy.ndimage as ndi
from PIL import Image, ImageDraw, ImageFilter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MPoly, Rectangle, Circle, PathPatch, FancyArrowPatch, Ellipse, FancyBboxPatch, Wedge
from matplotlib.path import Path as MPath
from matplotlib.collections import LineCollection
from matplotlib.font_manager import FontProperties
import matplotlib.patheffects as pe
from shapely.geometry import Point, Polygon, LineString, box, MultiLineString
from shapely.affinity import translate
from shapely.ops import unary_union

Image.MAX_IMAGE_PIXELS = None
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import overlap_check as OC
import render as R                      # load(), smooth_path(), wrap(), show_in_country()

# ------------------------------------------------------------------ canvas
X0, X1, Y0, Y1 = -25.0, 905.0, -75.0, 685.0
PPK = 4.4                                # px per km
W, H = int(round((X1 - X0) * PPK)), int(round((Y1 - Y0) * PPK))
CX0, CX1, CY0, CY1, CPPK, CW, CH = X0, X1, Y0, Y1, PPK, W, H     # каноническое полотно страны (мир для шума)
REGION = False; Z = 1.0; LWS = 1.0; SZ = 1.0; ICS = 1.0; FOCUS = None
def zk(k): return Z ** k
DPI = 100
PT = 72.0 / DPI
FRAME_OUT, FRAME_IN = 6.0, 15.0
INK = "#2a1a0c"; INK2 = "#4a3420"; CREAM = "#f6ecd0"; HALO = "#fbf3dc"
T0 = time.time()
def log(s): print(f"[{time.time() - T0:5.1f}s] {s}", flush=True)

def px(x, y): return ((x - X0) * PPK, (Y1 - y) * PPK)           # km -> image px (y down)
def km(xp, yp): return (X0 + xp / PPK, Y1 - yp / PPK)           # image px -> km

# ------------------------------------------------------------------ fonts
G = "/usr/share/fonts/truetype/sand-box/google/"
F_TITLE = G + "Cormorant SC/CormorantSC-Bold.ttf"
F_PROV = G + "Cormorant SC/CormorantSC-Bold.ttf"
F_B = G + "Philosopher/Philosopher-Bold.ttf"
F_BI = G + "Philosopher/Philosopher-BoldItalic.ttf"
F_I = G + "Philosopher/Philosopher-Italic.ttf"
F_R = G + "Philosopher/Philosopher-Regular.ttf"
F_CAPS = G + "Alegreya SC/AlegreyaSC-Bold.ttf"
def FP(path, px_size): return FontProperties(fname=path, size=px_size * PT)
HAIR = "\u200a"
def spaced(s, sp=HAIR * 2):
    return "   ".join(sp.join(list(w)) for w in s.split(" "))

# ------------------------------------------------------------------ small numeric helpers
def ss(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)

def fbm(shape, cells, seed, amps=None, off=(0, 0), res=1, local=False):
    """Шум в диапазоне ~[-0.5,0.5]*sum(amps); бикубическая интерполяция случайных сеток.
    REGION: сетки заданы на каноническом полотне страны (cells — px страны / res), окно региона — его приближение
    (тот же seed ⇒ то же поле, что на карте страны). local=True — шум в px региона (зерно, текстура)."""
    h, w = shape
    rng = np.random.default_rng(seed)
    out = np.zeros((h, w), np.float32)
    amps = amps or [1.0 / (i + 1) for i in range(len(cells))]
    world = REGION and not local
    if world:
        wh_, ww_ = (CH, CW) if res == 1 else (CH // res + 1, CW // res + 1)
        kx0 = X0 + off[0] / PPK; ky1 = Y1 - off[1] / PPK
        kx1 = kx0 + w * res / PPK; ky0 = ky1 - h * res / PPK
        wx0, wx1 = (kx0 - CX0) * CPPK / res, (kx1 - CX0) * CPPK / res
        wy0, wy1 = (CY1 - ky1) * CPPK / res, (CY1 - ky0) * CPPK / res
    for c, a in zip(cells, amps):
        if world:
            gh, gw = max(2, int(wh_ / c) + 3), max(2, int(ww_ / c) + 3)
        else:
            gh, gw = max(2, int(h / c) + 3), max(2, int(w / c) + 3)
        g = rng.random((gh, gw)).astype(np.float32)
        if world:
            bx = [wx0 * gw / ww_, wy0 * gh / wh_, wx1 * gw / ww_, wy1 * gh / wh_]
            bx = [min(max(bx[0], 0), gw - 2), min(max(bx[1], 0), gh - 2), min(max(bx[2], 2), gw), min(max(bx[3], 2), gh)]
            im = Image.fromarray(g, "F").resize((w, h), Image.BICUBIC, box=tuple(bx))
        else:
            im = Image.fromarray(g, "F").resize((w, h), Image.BICUBIC)
        out += np.float32(a) * (np.asarray(im, np.float32) - np.float32(0.5))
    return out

def hex2rgb(c):
    c = c.lstrip("#"); return np.array([int(c[i:i + 2], 16) / 255.0 for i in (0, 2, 4)], np.float32)

def dark(c, f):
    c = c.lstrip("#"); r, g, b = [int(c[i:i + 2], 16) for i in (0, 2, 4)]
    return "#%02x%02x%02x" % (int(r * f), int(g * f), int(b * f))

def blend(img, col, a):
    """img[...,3] float32 in place:  img = img*(1-a) + col*a   (a: HxW or window-shaped)"""
    for c in range(3):
        img[..., c] *= (1 - a)
        img[..., c] += a * np.float32(col[c])

def blend_arr(img, cols, a):
    for c in range(3):
        img[..., c] *= (1 - a)
        img[..., c] += a * cols[c]

def poly_list(geom):
    if geom.is_empty: return []
    return [geom] if geom.geom_type == "Polygon" else [g for g in geom.geoms if g.geom_type == "Polygon"]

def mask_win(geom, bx0=0, by0=0, bw=None, bh=None, blur=0.0, scale=1.0):
    """Растровая маска геометрии (км) в окне (px). scale: доля разрешения (0.25 = 1/4)."""
    bw = bw or W; bh = bh or H
    w_, h_ = int(math.ceil(bw * scale)), int(math.ceil(bh * scale))
    img = Image.new("L", (w_, h_), 0); d = ImageDraw.Draw(img)
    for g in poly_list(geom):
        d.polygon([((px(x, y)[0] - bx0) * scale, (px(x, y)[1] - by0) * scale) for x, y in g.exterior.coords], fill=255)
        for hole in g.interiors:
            d.polygon([((px(x, y)[0] - bx0) * scale, (px(x, y)[1] - by0) * scale) for x, y in hole.coords], fill=0)
    if blur > 0: img = img.filter(ImageFilter.GaussianBlur(blur))
    return np.asarray(img, np.float32) / 255.0

def ellipse(cx, cy, rx, ry):
    from shapely.affinity import scale as sscale
    return sscale(Point(cx, cy).buffer(1.0, 48), rx, ry)

# ------------------------------------------------------------------ what is shown / label specs
ICON_R = {"столица провинции": 58, "город": 29, "малый город": 22, "деревня": 7, "руины": 13, "висячее/высотное": 14,
          "узел подъёма": 18, "храм": 16, "маяк": 17, "постоялый двор": 13, "место": 10, "разлом": 24, "область": 0}
# (font, em px, colour, halo px)
LAB = {
    "столица провинции": (F_B, 88, "#24130a"),
    "город": (F_B, 54, "#24130a"),
    "малый город": (F_B, 42, "#33200f"),
}
KEY = {   # ключевые объекты, подписанные на карте страны: id -> (текст, font, em, colour, обязательна)
    "razlom": ("Разлом", F_BI, 66, "#5a0f55", True),
    "lilovaya": ("Лиловая Башня", F_BI, 44, "#7a3b00", True),
    "slepoy": ("Слепой маяк", F_I, 40, "#2b2b2b", True),
    "sumerki": ("Сумеречные поля", F_BI, 54, "#2b5a30", True),
}
SMALL_OPTIONAL = True        # малые города — подписываем, если читаются без наложений

def lbl_style(p):
    return LAB.get(p["type"])


# Столицы провинций (регионов). Небесный Форт — столица империи, самый крупный значок.
PROVINCE_CAPITAL_IDS = {"prichal", "fort", "verf", "kuznya", "hor", "oskolok", "dozor", "nizhny"}
IMPERIAL_ID = "fort"

def is_imperial(p):
    return isinstance(p, dict) and p.get("id") == IMPERIAL_ID

def is_prov_capital(p):
    return isinstance(p, dict) and (p.get("id") in PROVINCE_CAPITAL_IDS or p.get("type") == "столица провинции")

def icon_r(p):
    if is_imperial(p):
        return 76
    if is_prov_capital(p):
        return 58
    return ICON_R.get(p.get("type"), 12)

def lab_for(p):
    if is_imperial(p):
        return (F_B, 102, "#24130a")
    if is_prov_capital(p):
        return (F_B, 88, "#24130a")
    return LAB.get(p["type"])


# ------------------------------------------------------------------ text measuring
_fig0 = None
def measure(text, path, em, linespacing=1.0):
    global _fig0
    if _fig0 is None or not hasattr(_fig0.canvas, 'get_renderer'):
        _fig0 = plt.figure(figsize=(4, 4), dpi=DPI)
    rend = _fig0.canvas.get_renderer()
    t = _fig0.text(0, 0, text, fontproperties=FP(path, em), linespacing=linespacing)
    bb = t.get_window_extent(rend); t.remove()
    return bb.width, bb.height

# ------------------------------------------------------------------ label layout (before raster: decor avoids labels)
FRAME_RECT = ((FRAME_IN + 3) * PPK, (FRAME_IN + 3) * PPK, W - (FRAME_IN + 3) * PPK, H - (FRAME_IN + 3) * PPK)
RESERVED_KM = {          # (x0,y0,x1,y1) km — под орнаменты
    "cartouche": (372, 590, 812, 676),
    "compass": (786, 566, 893, 674),
    "scale": (-18, -70, 826, -26),
    "legend": (776, 28, 893, 196),
}
def rect_km(r):
    a = px(r[0], r[3]); b = px(r[2], r[1]); return (a[0], a[1], b[0], b[1])

class Layout:
    def __init__(self, L):
        self.L = L
        self.rects = []          # занятые прямоугольники (px, y вниз)
        self.icon_rects = []
        self.icon_geoms = []     # точные геометрии иконок (px) — для проверки выносок
        self.names = []          # итоговые подписи
        self.leaders = []
        rm = Image.new("L", (W // 4 + 1, H // 4 + 1), 0); d = ImageDraw.Draw(rm)
        self.lines_px = []
        for r in L["roads"]:
            dense, _ = R.smooth_path(r["pts"], 12); self.lines_px.append(dense)
        for k_ in ("pts", "low_pts"):
            dense, _ = R.smooth_path(L["river"][k_], 12); self.lines_px.append(dense)
        for dense in self.lines_px:
            d.line([(px(x, y)[0] / 4, px(x, y)[1] / 4) for x, y in dense], fill=255, width=max(2, int(round(4 * SZ))))
        self.road4 = np.asarray(rm) > 0
        for k_, v in RESERVED_KM.items(): self.rects.append(rect_km(v))

    def near_pen(self, r, cx, cy):
        D = 30.0 * SZ; pen = 0.0
        for ir in self.icon_rects:
            if ir[0] - 2 <= cx <= ir[2] + 2 and ir[1] - 2 <= cy <= ir[3] + 2: continue
            dx = max(ir[0] - r[2], r[0] - ir[2], 0.0); dy = max(ir[1] - r[3], r[1] - ir[3], 0.0)
            d = math.hypot(dx, dy)
            if d < D: pen += (D - d) / D
        return pen

    def road_cover(self, r):
        x0, y0, x1, y1 = [int(v / 4) for v in r]
        x0, y0 = max(x0, 0), max(y0, 0)
        sub = self.road4[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)]
        return float(sub.mean()) if sub.size else 0.0

    def overlap(self, r, pad=6):
        pad = pad * SZ
        s = 0.0
        for a in self.rects:
            ox = min(r[2] + pad, a[2]) - max(r[0] - pad, a[0]); oy = min(r[3] + pad, a[3]) - max(r[1] - pad, a[1])
            if ox > 0 and oy > 0: s += ox * oy
        return s

    def inside(self, r):
        return not (r[0] < FRAME_RECT[0] or r[1] < FRAME_RECT[1] or r[2] > FRAME_RECT[2] or r[3] > FRAME_RECT[3])

    def add_icon(self, cx, cy, rad):
        self.rects.append((cx - rad, cy - rad, cx + rad, cy + rad)); self.icon_rects.append((cx - rad, cy - rad, cx + rad, cy + rad))

    def candidates(self, cx, cy, ricon, w, h, gaps):
        out = []
        rx, ry = ricon if isinstance(ricon, tuple) else (ricon, ricon)
        for gi, g in enumerate(gaps):
            ox, oy = rx + g, ry + g
            c = [(cx + ox, cy - h / 2, 0.0), (cx - ox - w, cy - h / 2, 0.15), (cx - w / 2, cy - oy - h, 0.1), (cx - w / 2, cy + oy, 0.2),
                 (cx + ox * .7, cy - oy * .7 - h, 0.3), (cx - ox * .7 - w, cy - oy * .7 - h, 0.35), (cx + ox * .7, cy + oy * .7, 0.4), (cx - ox * .7 - w, cy + oy * .7, 0.45)]
            c += [(cx + ox, cy - h / 2 - h * .9, 0.22), (cx + ox, cy - h / 2 + h * .9, 0.22), (cx - ox - w, cy - h / 2 - h * .9, 0.27), (cx - ox - w, cy - h / 2 + h * .9, 0.27),
                  (cx - w / 2 - w * .42, cy - oy - h, 0.2), (cx - w / 2 + w * .42, cy - oy - h, 0.2), (cx - w / 2 - w * .42, cy + oy, 0.25), (cx - w / 2 + w * .42, cy + oy, 0.25),
                  (cx + ox, cy - h / 2 - h * 1.8, 0.32), (cx + ox, cy - h / 2 + h * 1.8, 0.32), (cx - ox - w, cy - h / 2 - h * 1.8, 0.36), (cx - ox - w, cy - h / 2 + h * 1.8, 0.36)]
            for (x0, y0, b) in c:
                out.append(((x0, y0, x0 + w, y0 + h), b + gi * 0.25, g))
        return out

    def place(self, cx, cy, ricon, variants, optional=False, gaps=(3, 12, 26, 48, 80), road_w=0.9, max_ov=0.0, strict=False):
        """variants: [(text, w, h)] -> (variant_i, rect, leader) | None"""
        best = None
        for vi, (txt, w, h) in enumerate(variants):
            w, h = w + 12, h + 8
            for (r, bias, g) in self.candidates(cx, cy, ricon, w, h, gaps):
                if not self.inside(r): continue
                if strict and self.overlap(r) > 0: continue
                ov = self.overlap(r)
                rc = self.road_cover(r)
                if optional and (ov > max_ov or rc > 0.22): continue
                cost = ov * 60.0 + rc * w * h * road_w * 0.5 + bias * w * h * 0.15 + vi * w * h * 0.04
                if REGION: cost += self.near_pen(r, cx, cy) * w * h * 0.45
                if g > (22 if REGION else 30) * (SZ if REGION else 1.0) and self.icon_geoms:
                    ex_ = min(max(cx, r[0]), r[2]); ey_ = min(max(cy, r[1]), r[3])
                    ls_ = LineString([(cx, cy), (ex_, ey_)])
                    for gg in self.icon_geoms:
                        b_ = gg.bounds
                        if b_[0] - 2 <= cx <= b_[2] + 2 and b_[1] - 2 <= cy <= b_[3] + 2: continue
                        if gg.intersects(ls_): cost += 1.0e7; break
                if best is None or cost < best[0]: best = (cost, vi, r, g)
        if best is None: return None
        _, vi, r, g = best
        self.rects.append(r)
        lead = None
        if g > (22 if REGION else 30) * SZ:
            ex = min(max(cx, r[0]), r[2]); ey = min(max(cy, r[1]), r[3]); lead = ((cx, cy), (ex, ey))
        return vi, r, lead

def plan_labels(L):
    """Раскладка подписей страны. Возвращает Layout с .names (подписи), .prov_names, .skipped"""
    Ly = Layout(L)
    shown = [p for p in L["places"] if R.show_in_country(p) and p["type"] != "область"]
    SOFT = ("деревня", "руины", "постоялый двор", "место", "висячее/высотное")
    soft_icons = []
    for p in shown:
        c = px(p["x"], p["y"]); r = icon_r(p) + (7 if p.get("hanging") else 0) + 3
        if p["type"] in SOFT: soft_icons.append((c[0], c[1], r)); Ly.icon_rects.append((c[0] - r, c[1] - r, c[0] + r, c[1] + r))
        else: Ly.add_icon(c[0], c[1], r)
    # маршруты (стрелки к Ульфгарду и Союзу) и их подписи — зарезервированы
    for rt in L["routes"]:
        pts = [tuple(q) for q in rt["pts"]]
        pts = pts + [(pts[-1][0] + 2, 642)] if rt["kind"] == "air" else pts + [(pts[-1][0] + 12, -17)]
        d_, _ = R.smooth_path(pts, 10)
        for x, y in d_[::3]:
            c = px(x, y); Ly.add_icon(c[0], c[1], 30)
    for r_ in ((190, 574, 294, 612), (112, -4, 222, 30)): Ly.rects.append(rect_km(r_))
    names = []; skipped = []
    def do_label(p, text, path, em, col, optional=False, wrap_ok=True, ricon=None, anchor=None, kind="place", halo=None):
        cx, cy = anchor if anchor else px(p["x"], p["y"])
        ricon = icon_r(p) if ricon is None and p else (ricon or 6)
        variants = [(text, *measure(text, path, em))]
        if wrap_ok and " " in text and len(text) > 11:
            wtxt = R.wrap(text, max(8, len(text) // 2 + 2))
            if "\n" in wtxt: variants.append((wtxt, *measure(wtxt, path, em, 0.95)))
        res = Ly.place(cx, cy, ricon, variants, optional=optional)
        if res is None: skipped.append(text); return False
        vi, r, lead = res
        names.append(dict(text=variants[vi][0], font=path, em=em, color=col, rect=r, leader=lead, kind=kind, halo=halo))
        return True
    pl = L["_pl"]
    order = lambda t: [p for p in shown if p["type"] == t]
    _CH = CHAINS
    AVOID_KM["kuz"] = unary_union([LineString(R.smooth_path(c, 10)[0]).buffer(32) for c in _CH])
    soft_rects = [(cx_ - r_, cy_ - r_, cx_ + r_, cy_ + r_) for (cx_, cy_, r_) in soft_icons]
    prov_names = place_province_names(L, Ly, soft_rects)          # названия провинций — первыми: они самые крупные
    Ly.rects.extend(soft_rects)
    caps = [p for p in shown if is_prov_capital(p)]
    imps = [p for p in caps if is_imperial(p)]
    oth = [p for p in caps if not is_imperial(p)]
    cities = [p for p in order("город") if not is_prov_capital(p)]
    for p in imps + oth:
        do_label(p, p["name"], *lab_for(p)[0:1], lab_for(p)[1], lab_for(p)[2])
    for p in sorted(cities, key=lambda q: -len(q["name"])):
        do_label(p, p["name"], *LAB["город"][0:1], LAB["город"][1], LAB["город"][2])
    # малые города и ключевые объекты — только значки, без подписей (подписи уйдут на карты регионов)
    Ly.skipped = skipped; Ly.prov_names = prov_names; Ly.names = names
    return Ly

PREF_NAME = {}
AVOID_KM = {}                       # имя Кузни — подальше от горных хребтов (заполняется в plan_labels)

def place_province_names(L, Ly, soft=()):
    out = []
    land = unary_union([p["_geom"] for p in L["provinces"]])
    sizes = (140, 124, 110, 98, 88, 78, 70, 62, 56)
    for p in sorted(L["provinces"], key=lambda q: -q["_geom"].area):
        g = p["_geom"]; gb = g.bounds; nm = p["name"].upper()
        pm4 = mask_win(g, scale=0.25)
        S4 = np.pad(pm4, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        def cover(rr):
            x0, y0, x1, y1 = [int(round(v / 4)) for v in rr]
            x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, pm4.shape[1]), min(y1, pm4.shape[0])
            if x1 <= x0 or y1 <= y0: return 0.0
            return float(S4[y1, x1] - S4[y0, x1] - S4[y1, x0] + S4[y0, x0]) / ((x1 - x0) * (y1 - y0))
        variants = [[nm], nm.split(" ")] if " " in nm else [[nm]]
        def search():
            for size in sizes:
                best = None
                for var in variants:
                    txt = "\n".join(spaced(v) for v in var)
                    w_, h_ = measure(txt, F_PROV, size, 0.92); w_ += 16; h_ += 10
                    wk, hk = w_ / PPK, h_ / PPK
                    for gx in np.arange(gb[0] + wk / 2, gb[2] - wk / 2, 3.0):
                        for gy in np.arange(gb[1] + hk / 2, gb[3] - hk / 2, 3.0):
                            a_ = px(gx - wk / 2, gy + hk / 2); b_ = px(gx + wk / 2, gy - hk / 2)
                            rr = (a_[0], a_[1], b_[0], b_[1])
                            if cover(rr) < .99: continue
                            if Ly.overlap(rr, 4) > 0: continue
                            rk = box(gx - wk / 2, gy - hk / 2, gx + wk / 2, gy + hk / 2)
                            rc = Ly.road_cover(rr)
                            cx, cy = g.centroid.x, g.centroid.y
                            sc_extra = 6000 * rk.intersection(AVOID_KM[p["id"]]).area / rk.area if p["id"] in AVOID_KM else 0
                            sc = sc_extra + rc * 800 + math.hypot(gx - cx, gy - cy) * 0.6 + (0 if len(var) == 1 else 25)
                            if best is None or best[0] > sc: best = (sc, size, txt, rr)
                if best: return best
            return None
        best = None
        for mode in (0, 1):                       # 0: обходить и мелкие значки; 1: только крупные
            saved = len(Ly.rects)
            if mode == 0: Ly.rects.extend(soft)
            res = search()
            del Ly.rects[saved:]
            if res and (mode == 1 or res[1] >= 70): best = res; break
        if best is None:      # в море рядом с островом
            size = 84; txt = "\n".join(spaced(v) for v in (nm.split(" ") if " " in nm else [nm]))
            w_, h_ = measure(txt, F_PROV, size, 0.92); w_ += 16; h_ += 10; wk, hk = w_ / PPK, h_ / PPK
            for gx in np.arange(gb[0] - 30, gb[2] + 30, 4.0):
                for gy in np.arange(gb[1] - 40, gb[3] + 40, 4.0):
                    rk = box(gx - wk / 2, gy - hk / 2, gx + wk / 2, gy + hk / 2)
                    if rk.intersects(land.buffer(3.0)): continue
                    d = rk.distance(g)
                    if d > 24: continue
                    a_ = px(gx - wk / 2, gy + hk / 2); b_ = px(gx + wk / 2, gy - hk / 2); rr = (a_[0], a_[1], b_[0], b_[1])
                    if not Ly.inside(rr) or Ly.overlap(rr, 4) > 0: continue
                    sc = d + 0.1 * abs(gx - g.centroid.x)
                    if best is None or best[0] > sc: best = (sc, size, txt, rr)
        if best is None: log(f"!! имя провинции {nm} не поместилось"); continue
        _, size, txt, rr = best
        Ly.rects.append(rr)
        out.append(dict(text=txt, em=size, rect=rr, pid=p["id"], color=dark(p["color"], .28)))
    return out

# ------------------------------------------------------------------ raster base
PAL = {   # province id -> (colour A, colour B)  — биомы, выведены из regions-final.md
    "pr":   ((0.50, 0.70, 0.32), (0.68, 0.77, 0.38)),     # нижний берег: луга
    "fort": ((0.76, 0.72, 0.36), (0.60, 0.68, 0.33)),     # степь и пашни
    "hor":  ((0.42, 0.67, 0.44), (0.56, 0.72, 0.50)),     # сады и рощи
    "verf": ((0.38, 0.60, 0.44), (0.50, 0.67, 0.50)),     # хвойный синий лес
    "kuz":  ((0.60, 0.58, 0.38), (0.49, 0.52, 0.34)),     # предгорья
    "raz":  ((0.37, 0.25, 0.21), (0.52, 0.33, 0.22)),     # выжженная земля
    "osk":  ((0.58, 0.53, 0.60), (0.68, 0.60, 0.62)),     # камни и осколки
    "pod":  ((0.33, 0.47, 0.36), (0.27, 0.40, 0.38)),     # болото
}
SHALLOW = np.array([0.52, 0.88, 0.83], np.float32)
MID = np.array([0.17, 0.63, 0.79], np.float32)
DEEP = np.array([0.08, 0.36, 0.60], np.float32)
PARCH = np.array([0.93, 0.85, 0.66], np.float32)
CHAINS = [
    [(398, 306), (428, 292), (460, 280), (496, 276), (530, 288), (562, 308)],
    [(404, 356), (436, 374), (476, 384), (512, 374), (548, 352)],
    [(446, 332), (468, 342), (502, 334)],
    [(436, 438), (468, 468), (500, 476), (536, 462)],
    [(380, 262), (408, 246), (440, 236)],
    [(366, 300), (374, 346), (386, 392)],
]

def _desat():
    warm = np.array([0.62, 0.60, 0.44], np.float32)
    for k_ in ("pr", "fort", "hor", "verf", "kuz"):
        a, b = PAL[k_]; PAL[k_] = (tuple(np.array(a) * .82 + warm * .18), tuple(np.array(b) * .82 + warm * .18))
_desat()

def keepout_dist(Ly):
    """дистанции (px) на сетке 1/4: all — до подписей/значков/дорог (для декора), mount — до значков и дорог,
    label — до подписей городов и названий провинций (для гор)"""
    def mk(rects, lines, lw_):
        k4 = Image.new("L", (W // 4 + 1, H // 4 + 1), 0); d = ImageDraw.Draw(k4)
        for r in rects: d.rectangle([r[0] / 4 - 2, r[1] / 4 - 2, r[2] / 4 + 2, r[3] / 4 + 2], fill=255)
        if lines:
            for dense in Ly.lines_px: d.line([(px(x, y)[0] / 4, px(x, y)[1] / 4) for x, y in dense], fill=255, width=max(1, int(round(lw_ * SZ))))
        kb = np.asarray(k4) > 0
        return (ndi.distance_transform_edt(~kb) * 4.0).astype(np.float32)
    def inflate(r, p_):
        return (r[0] - p_, r[1] - p_, r[2] + p_, r[3] + p_)
    lab_rects = [n["rect"] for n in Ly.names] + [inflate(n["rect"], 40) for n in Ly.prov_names]
    all_rects = list(Ly.rects) + [inflate(n["rect"], 40) for n in Ly.prov_names]
    if REGION: all_rects = [inflate(r_, 18 * SZ) for r_ in all_rects]
    return dict(all=mk(all_rects, True, 5), icon=mk(Ly.icon_rects, False, 1), road=mk([], True, 3), label=mk(lab_rects, False, 1))

def up4(a4, x0, y0, w, h):
    """окно (px) из массива 1/4 → полное разрешение (билинейно)"""
    sub = a4[y0 // 4: y0 // 4 + h // 4 + 3, x0 // 4: x0 // 4 + w // 4 + 3]
    im = Image.fromarray(sub.astype(np.float32), "F").resize((sub.shape[1] * 4, sub.shape[0] * 4), Image.BILINEAR)
    return np.asarray(im, np.float32)[:h, :w]

def build_mountains(L, geo, dkp, h):
    """высота гор (px-единицы) окном вокруг Кузни; возвращает (Hm_window, (x0,y0))"""
    kz = geo["provs"]["kuz"]["_geom"]
    a = px(kz.bounds[0], kz.bounds[3]); b = px(kz.bounds[2], kz.bounds[1])
    mg = int(40 * Z)
    x0, y0 = max(0, int(a[0]) - mg), max(0, int(a[1]) - mg); x1, y1 = min(W, int(b[0]) + mg), min(H, int(b[1]) + mg)
    ww, wh = x1 - x0, y1 - y0
    if ww < 16 or wh < 16:
        return np.zeros((16, 16), np.float32), (0, 0)
    o = (x0, y0)
    warp = fbm((wh, ww), [110, 46], 71, [1, .5], off=o)
    rn = fbm((wh, ww), [80, 34, 15, 7], 72, [1, .55, .3, .16], off=o)
    ridge = np.clip(1 - np.abs(rn) * 2.1, 0, 1) ** 1.6
    var = 0.65 + 1.0 * (fbm((wh, ww), [150, 60], 73, [1, .5], off=o) + 0.4)
    Hm = np.zeros((wh, ww), np.float32)
    for ci, ch in enumerate(CHAINS):
        dense, _ = R.smooth_path(ch, 24)
        im = Image.new("L", (ww, wh), 0); d = ImageDraw.Draw(im)
        d.line([((px(x, y)[0] - x0), (px(x, y)[1] - y0)) for x, y in dense], fill=255, width=2)
        dist = ndi.distance_transform_edt(np.asarray(im) == 0).astype(np.float32)
        sig = (64, 62, 44, 62, 50, 38)[ci] * Z
        deff = np.clip(dist + 34 * Z * warp, 0, None)
        Hm += np.exp(-(deff / sig) ** 2) * (0.30 + 1.05 * ridge * var)
    del warp, rn, ridge, var
    foot = (fbm((wh, ww), [160, 70, 30], 74, [1, .6, .3], off=o) + 0.35)
    kzm = mask_win(kz, x0, y0, ww, wh, blur=1.0)
    dk = ndi.distance_transform_edt(kzm > 0.5).astype(np.float32)
    Hm = np.clip(Hm, 0, 1.9) + 0.22 * np.clip(foot, 0, None) * ss(20 * Z, 110 * Z, dk)
    q = zk(.6)
    sup = ((0.15 + 0.85 * ss(8 * q, 80 * q, up4(dkp["icon"], x0, y0, ww, wh))) * (0.40 + 0.60 * ss(0, 56 * q, up4(dkp["road"], x0, y0, ww, wh)))
           * (0.05 + 0.95 * ss(8 * q, 110 * q, up4(dkp["label"], x0, y0, ww, wh))))
    Hm *= sup * ss(34 * Z, 120 * Z, dk)
    return Hm.astype(np.float32), (x0, y0)

def beach_noise(): return fbm((H, W), [30, 11], 91, [1, .6])

def _resize_f(arr, w, h):
    im = Image.fromarray(np.ascontiguousarray(arr, np.float32), "F").resize((w, h), Image.BILINEAR)
    return np.array(im, np.float32)

def blend_biomes(provs, sA):
    """Цвета соседних провинций одного яруса смешиваются на 20–40 км (рваная шумовая маска).
    Между ярусами (плато / нижний берег / острова) шов остаётся коротким — его закрывает обрыв."""
    h4, w4 = H // 4 + 1, W // 4 + 1
    Bpx4 = 32.0 * PPK / 4.0
    noise = fbm((h4, w4), [28, 12, 6], 9, [1, .55, .3], res=4) * (10.0 * PPK / 4.0)
    ids = list(PAL.keys())
    sdf, masks = {}, {}
    for pid in ids:
        m = mask_win(provs[pid]["_geom"], 0, 0, W, H, blur=0.0, scale=0.25)
        if m.shape != (h4, w4):
            m = _resize_f(m, w4, h4)
        masks[pid] = m
        inside = m > 0.5
        d_in = ndi.distance_transform_edt(inside).astype(np.float32)
        d_out = ndi.distance_transform_edt(~inside).astype(np.float32)
        sdf[pid] = d_in - d_out
        del d_in, d_out
    groups = (("fort", "verf", "kuz", "hor"),)
    grouped = {p for g in groups for p in g}
    weights4 = {}
    fade4 = np.full((h4, w4), 1e5, np.float32)
    for g in groups:
        um = np.zeros((h4, w4), np.bool_)
        for pid in g:
            um |= masks[pid] > 0.5
        d_in = ndi.distance_transform_edt(um).astype(np.float32)
        d_out = ndi.distance_transform_edt(~um).astype(np.float32)
        union_w = ss(-2.8 * zk(.5), 2.8 * zk(.5), d_in - d_out)
        del d_in, d_out
        for pid in g:
            weights4[pid] = ss(-Bpx4, Bpx4, sdf[pid] + noise) * union_w
        for i in g:
            other = np.zeros((h4, w4), np.bool_)
            for j in g:
                if j != i:
                    other |= masks[j] > 0.5
            d_i = ndi.distance_transform_edt(~other).astype(np.float32) * 4.0   # полные px
            fade4 = np.where(masks[i] > 0.5, np.minimum(fade4, d_i), fade4)
            del d_i, other
        del um, union_w
    for pid in ids:
        if pid not in grouped:
            weights4[pid] = ss(-2.4 * zk(.5), 2.4 * zk(.5), sdf[pid])
    del sdf, masks, noise
    land_col = np.zeros((H, W, 3), np.float32)
    wfull = np.full((H, W), 1e-6, np.float32)
    for pid, (cA, cB) in PAL.items():
        wf = _resize_f(weights4[pid], W, H)
        col0, col1 = np.float32(cA), np.float32(cB)
        for c in range(3):
            land_col[..., c] += wf * (col0[c] * (1 - sA) + col1[c] * sA)
        wfull += wf
        del wf
    del weights4
    for c in range(3):
        land_col[..., c] /= wfull
    del wfull
    return land_col, fade4

def wash_province_names(land_col, Ly, pad=36):
    """Спокойная подложка под названия провинций: приглушить рельеф и выровнять тон."""
    cream = np.array([0.93, 0.88, 0.72], np.float32)
    for pn in Ly.prov_names:
        r = pn["rect"]
        x0, y0 = max(0, int(r[0] - pad * 2)), max(0, int(r[1] - pad * 2))
        x1, y1 = min(W, int(r[2] + pad * 2)), min(H, int(r[3] + pad * 2))
        if x1 - x0 < 8 or y1 - y0 < 8: continue
        ww, hh = x1 - x0, y1 - y0
        m = Image.new("L", (ww, hh), 0); d = ImageDraw.Draw(m)
        # эллипс чуть больше прямоугольника текста
        ex0, ey0 = r[0] - pad - x0, r[1] - pad - y0
        ex1, ey1 = r[2] + pad - x0, r[3] + pad - y0
        d.ellipse([ex0, ey0, ex1, ey1], fill=255)
        a = np.array(m.filter(ImageFilter.GaussianBlur(18)), np.float32) / 255.0
        a = np.clip(a * 0.72, 0, 1)
        sl = land_col[y0:y1, x0:x1]
        mean = sl.mean(axis=(0, 1))
        tgt = mean * 0.62 + cream * 0.38
        # сгладить местный контраст к среднему, затем слегка высветлить
        flat = sl * (1 - a[..., None] * 0.65) + mean * (a[..., None] * 0.65)
        for c in range(3):
            sl[..., c] = flat[..., c] * (1 - a) + tgt[c] * a
        land_col[y0:y1, x0:x1] = sl


def build_raster(L, Ly, geo, dk):
    provs = geo["provs"]; land = geo["land"]; plateau = geo["plateau"]
    log("основа: суша/море …")
    lm = mask_win(land, blur=0.9)
    lb = lm > 0.5
    dsea = ndi.distance_transform_edt(~lb).astype(np.float32)
    # ---------------- море
    img = np.empty((H, W, 3), np.float32)
    t = 1 - np.exp(-dsea / (150.0 * Z))
    u1 = ss(0.0, 0.42, t); u2 = ss(0.30, 1.0, t)
    nsea = fbm((H, W), [420, 170, 64], 21, [1, .6, .3])
    shallowglow = np.exp(-dsea / (46.0 * Z))
    for c in range(3):
        img[..., c] = SHALLOW[c] + (MID[c] - SHALLOW[c]) * u1 + (DEEP[c] - MID[c]) * u2
    for c, k_ in enumerate((0.9, 0.95, 0.75)):
        img[..., c] *= (1 + nsea * 0.30 * (0.35 + 0.65 * u2))
    # светлая мель + пена
    nfoam = fbm((H, W), [9, 4], 22, [1, .6])
    foam = np.exp(-(dsea / (3.4 * zk(.5))) ** 2) * np.clip(0.8 + 1.4 * nfoam, 0, 1)
    glowa = shallowglow * 0.30
    blend(img, (0.78, 0.96, 0.90), glowa)
    blend(img, (1.0, 1.0, 0.97), foam * 0.85)
    del t, u1, u2, nsea, nfoam, foam, glowa, shallowglow
    # диагональная зыбь
    yy = np.arange(H, dtype=np.float32)[:, None]; xx = np.arange(W, dtype=np.float32)[None, :]
    swell = np.sin((xx * 0.55 + yy * 0.83) / (16.0 * zk(.7)) + 9.0 * fbm((H, W), [300, 130], 23, [1, .5]))
    sw = (swell * 0.5 + 0.5) ** 3 * 0.028 * ss(40 * Z, 260 * Z, dsea)
    for c in range(3): img[..., c] += sw * (0.8 if c == 0 else 1.0)
    del swell, sw, xx, yy
    # ---------------- суша: биомы
    log("основа: биомы …")
    nA = fbm((H, W), [320, 130, 50], 5, [1, .6, .35])
    sA = ss(-0.25, 0.25, nA); del nA
    land_col, fade4 = blend_biomes(provs, sA)
    del sA
    # мелкая пестрота и зерно
    tx = fbm((H, W), [70, 30, 13], 41, [1, .6, .35])
    grain = fbm((H, W), [3, 2], 42, [1, 1], local=True)
    lum = 1 + 0.20 * tx + 0.05 * grain
    if REGION: lum = lum + 0.075 * fbm((H, W), [20, 9], 43, [1, .6], local=True) + 0.04 * fbm((H, W), [6, 3], 44, [1, .6], local=True)
    for c in range(3): land_col[..., c] *= lum
    del tx, grain, lum
    # пляж
    dland = ndi.distance_transform_edt(lb).astype(np.float32)
    plm = mask_win(plateau, blur=1.0)
    bn = beach_noise()
    sand = ss(17 * zk(.8), 3 * zk(.8), dland + 4 * zk(.8) * bn) * (1 - ss(0.0, 1.0, plm * 3))
    for pid, col in (("pr", (0.93, 0.85, 0.60)), ("pod", (0.50, 0.46, 0.34))):
        m = mask_win(provs[pid]["_geom"], blur=2.0)
        blend(land_col, col, sand * m * (0.90 if pid == "pr" else 0.65))
        del m
    del sand, bn
    # выжженный Разлом: сеть трещин, пепельные пятна
    rzm = mask_win(provs["raz"]["_geom"], blur=2.0)
    n1 = fbm((H, W), [130, 60], 61, [1, .6])
    cr = ss(0.020 / zk(.5), 0.0, np.abs(n1)) * rzm
    blend(land_col, (0.10, 0.05, 0.06), cr * 0.75)
    nash = fbm((H, W), [90, 40], 62, [1, .6])
    blend(land_col, (0.55, 0.50, 0.47), ss(0.05, 0.30, nash) * rzm * 0.30)
    blend(land_col, (0.22, 0.12, 0.10), ss(-0.05, -0.30, nash) * rzm * 0.35)
    del n1, cr, nash, rzm
    # Осколок: острые трещины
    okm = mask_win(provs["osk"]["_geom"], blur=2.0)
    n2 = fbm((H, W), [60, 27], 63, [1, .6])
    blend(land_col, (0.25, 0.20, 0.30), ss(0.018 / zk(.5), 0.0, np.abs(n2)) * okm * 0.65)
    del n2, okm
    # Подтенье: открытая вода болот
    pdm = mask_win(provs["pod"]["_geom"], blur=2.0)
    pn = fbm((H, W), [150, 62, 26], 64, [1, .7, .35])
    pool = ss(0.11, 0.16, pn) * pdm * ss(34 * zk(.8), 70 * zk(.8), dland)
    rimp = (ss(0.07, 0.11, pn) - ss(0.11, 0.16, pn)) * pdm * ss(34 * zk(.8), 70 * zk(.8), dland)
    blend(land_col, (0.17, 0.30, 0.27), rimp * 0.65)
    for c, col_ in enumerate((0.30, 0.55, 0.55)):
        land_col[..., c] = land_col[..., c] * (1 - pool * 0.92) + pool * 0.92 * (col_ + 0.06 * pn)
    del pn, pool, rimp, pdm
    # ---------------- горы и рельеф
    log("основа: рельеф и горы …")
    hmap = 15.0 * Z * 0.62 * fbm((H, W), [210, 90, 40, 18], 81, [1, .6, .35, .2])
    if REGION: hmap += 0.9 * zk(.5) * fbm((H, W), [16, 7], 83, [1, .6], local=True)
    Hm, (mx0, my0) = build_mountains(L, geo, dk, hmap)
    wh, ww = Hm.shape
    hmap[my0:my0 + wh, mx0:mx0 + ww] += Hm * 120.0 * Z
    # окраска гор
    sl = land_col[my0:my0 + wh, mx0:mx0 + ww]
    nrock = fbm((wh, ww), [26, 11, 5], 82, [1, .6, .4], off=(mx0, my0))
    rockw = ss(0.08, 0.34, Hm)
    blend_arr(sl, [0.70, 0.64, 0.56], rockw * 0.85)
    greyw = ss(0.55, 1.0, Hm)
    blend_arr(sl, [0.74, 0.72, 0.72], greyw * 0.70)
    snow = ss(0.78, 0.98, Hm + 0.22 * nrock)
    blend_arr(sl, [0.97, 0.98, 1.0], snow * 0.97)
    land_col[my0:my0 + wh, mx0:mx0 + ww] = sl
    mount4 = np.asarray(Image.fromarray(Hm, "F").resize((ww // 4 + 1, wh // 4 + 1), Image.BILINEAR), np.float32)
    del nrock, rockw, greyw, snow, sl
    # освещение (юго-восточный склон темнее, свет с северо-запада)
    sm = ndi.gaussian_filter(hmap, 1.3 * zk(.5))
    gy, gx = np.gradient(sm)
    del sm, hmap
    sh = (0.55 * gx + 0.55 * gy + 0.63) / np.sqrt(1 + gx * gx + gy * gy)
    del gx, gy
    d = sh - 0.63
    del sh
    dl = np.clip(d, 0, None); dd = np.clip(d, None, 0)
    for c, (kl, kd) in enumerate(((1.15, 1.55), (1.10, 1.50), (0.95, 1.10))):
        land_col[..., c] *= np.clip(1 + kl * dl + kd * dd, 0.42, 1.55)
    del d, dl, dd
    np.clip(land_col, 0, 1, out=land_col)
    wash_province_names(land_col, Ly)
    # ---------------- склеиваем море и сушу
    for c in range(3):
        img[..., c] = img[..., c] * (1 - lm) + land_col[..., c] * lm
    del land_col
    np.clip(img, 0, 1, out=img)
    log("основа: обрывы и тени …")
    img_pre = img.copy()
    # обрыв плато + тень, острова
    apply_wall(img, plateau, 34 * zk(.7), 101, shadow=(20 * zk(.7), 26 * zk(.7)), sblur=13 * zk(.7), sk=0.55, top=(0.88, 0.78, 0.60), bot=(0.40, 0.33, 0.30))
    for pid in ("raz", "osk"):
        apply_wall(img, provs[pid]["_geom"], 17 * zk(.7), 102 + len(pid), shadow=(16 * zk(.7), 21 * zk(.7)), sblur=12 * zk(.7), sk=0.50, top=(0.80, 0.70, 0.60), bot=(0.36, 0.30, 0.28))
    apply_wall(img, provs["pod"]["_geom"], 0, 105, shadow=(12 * zk(.7), 16 * zk(.7)), sblur=11 * zk(.7), sk=0.38, top=(0.5, 0.5, 0.5), bot=(0.3, 0.3, 0.3))
    # стена плато/островов — только на суше: в открытом море (угол кадра) возвращаем воду
    ws_ = (1 - ss(0.15, 0.7, lm))[..., None] if lm.ndim == 2 else (1 - ss(0.15, 0.7, lm))
    img[:] = img * (1 - ws_) + img_pre * ws_
    del img_pre, ws_
    # парчовая рамка по краю, виньетка
    log("основа: рамка …")
    pg = fbm((H, W), [500, 200, 60], 111, [1, .5, .25])
    gr = fbm((H, W), [3, 2], 112, [1, 1])
    inner = np.zeros((H, W), np.float32)
    a0 = int(FRAME_IN * PPK); inner[a0:H - a0, a0:W - a0] = 1.0
    par_lum = 1 + 0.15 * pg + 0.07 * gr
    for c in range(3):
        img[..., c] = img[..., c] * inner + (1 - inner) * np.clip(PARCH[c] * par_lum, 0, 1)
    del pg, gr, inner, par_lum
    # лёгкая виньетка на всё полотно
    ex = np.minimum(np.arange(W), W - 1 - np.arange(W))[None, :].astype(np.float32)
    ey = np.minimum(np.arange(H), H - 1 - np.arange(H))[:, None].astype(np.float32)
    e = np.minimum(ex, ey) / (0.14 * min(W, H))
    vig = (1 - np.clip(e, 0, 1)) ** 2.0 * (0.12 if REGION else 0.30)
    for c, k_ in enumerate((0.55, 0.65, 0.85)): img[..., c] *= (1 - vig * k_)
    del ex, ey, e, vig, lm, lb, dsea, dland, plm
    out = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8), "RGB")
    del img
    return out, mount4, (mx0, my0), fade4

def apply_wall(img, geom, Wc, seed, shadow, sblur, sk, top, bot):
    gb = geom.bounds
    a = px(gb[0], gb[3]); b = px(gb[2], gb[1])
    mg = int(Wc + sblur * 3 + max(abs(shadow[0]), abs(shadow[1])) + 40)
    wx0, wy0 = max(0, int(a[0]) - mg), max(0, int(a[1]) - mg); wx1, wy1 = min(W, int(b[0]) + mg), min(H, int(b[1]) + mg)
    ww, wh = wx1 - wx0, wy1 - wy0
    if ww <= 4 or wh <= 4: return
    pm = mask_win(geom, wx0, wy0, ww, wh) > 0.5
    iw = img[wy0:wy1, wx0:wx1]
    if Wc > 0:
        do, (iy, ix) = ndi.distance_transform_edt(~pm, return_indices=True)
        do = do.astype(np.float32)
        hf = fbm((wh, ww), [4 * zk(.5), 9 * zk(.5), 19 * zk(.5)], seed, [1, .6, .35], local=True)
        streak = hf[iy, ix]
        rg = fbm((wh, ww), [15 * zk(.7), 40 * zk(.7)], seed + 7, [1, .6], local=True)[iy, ix]
        low = fbm((wh, ww), [70 * zk(.7)], seed + 8, [1], local=True)
        del iy, ix, hf
        wce = Wc * np.clip(0.95 + 0.9 * rg, 0.45, 1.5)
        gs = ndi.gaussian_filter(np.minimum(do, Wc * 2.0), 2.2 * zk(.5))
        gy, gx = np.gradient(gs); nr = np.hypot(gx, gy) + 1e-6
        lit = (gx * -0.707 + gy * -0.707) / nr
        del gs, gx, gy, nr
        t_ = np.clip(do / wce, 0, 1)
        strata = np.sin(do * 0.62 / zk(.5) + 6.0 * low) * 0.06
        face = 0.62 + 0.46 * lit
        bright = face * (1 + 0.55 * streak + strata)
        alpha = (do > 0.4).astype(np.float32) * ss(wce, wce - 7 * zk(.5), do)
        tp = t_ ** 0.8
        for c in range(3):
            colc = (top[c] + (bot[c] - top[c]) * tp) * bright
            iw[..., c] = iw[..., c] * (1 - alpha) + np.clip(colc, 0, 1) * alpha
        # блик на освещённой кромке, тёмная тонкая линия у верхней кромки
        lipl = ss(3.0 * zk(.5), 0.5 * zk(.5), do) * np.clip(lit, 0, 1) * (do > 0.4)
        blend(iw, (1.0, 0.97, 0.85), lipl * 0.35)
        lipd = ss(1.8 * zk(.5), 0.0, do - 0.4) * (do > 0.4) * 0.55
        blend(iw, (0.16, 0.10, 0.06), lipd)
        base = ((do <= wce) | pm).astype(np.float32)
        del do, streak, rg, low, lit, t_, strata, face, bright, alpha, tp, lipl, lipd
    else:
        base = pm.astype(np.float32)
    sh_ = ndi.shift(base, (shadow[1], shadow[0]), order=1)
    sh_ = ndi.gaussian_filter(sh_, sblur) * (1 - np.clip(base * 1.6, 0, 1)) * sk
    for c, k_ in enumerate((0.70, 0.62, 0.42)):
        iw[..., c] *= (1 - sh_ * k_)
    del base, sh_, pm

# ------------------------------------------------------------------ sprites (деревья сверху, скалы, камыш) и поля
SSF = 4
def ZS(t): return tuple(max(6, int(round(s * SZ))) for s in t)
def _rgba(C): return Image.new("RGBA", (C, C), (0, 0, 0, 0))

def _shadow(C, cx, cy, rx, ry, off, blur, alpha=120):
    sh = Image.new("L", (C, C), 0); d = ImageDraw.Draw(sh)
    d.ellipse([cx + off[0] - rx, cy + off[1] - ry, cx + off[0] + rx, cy + off[1] + ry], fill=alpha)
    sh = sh.filter(ImageFilter.GaussianBlur(blur))
    base = Image.new("RGBA", (C, C), (14, 22, 10, 0)); base.putalpha(sh); return base

def sprite_broadleaf(S, pal, rng, blossom=None):
    C = int(S * 2.0) * SSF; cx = cy = C / 2; s = S * SSF
    im = _shadow(C, cx, cy, s * .50, s * .46, (0.20 * s, 0.26 * s), s * 0.06)
    cr = _rgba(C); d = ImageDraw.Draw(cr)
    n = int(rng.integers(6, 9)); lobes = []
    for i in range(n):
        a = 2 * math.pi * i / n + rng.uniform(-.25, .25)
        lobes.append((cx + math.cos(a) * s * .24, cy + math.sin(a) * s * .24, s * rng.uniform(.24, .30)))
    lobes.append((cx, cy, s * .30))
    for (x, y, r) in lobes: d.ellipse([x - r - 1.5 * SSF, y - r - 1.5 * SSF, x + r + 1.5 * SSF, y + r + 1.5 * SSF], fill=tuple(int(v * 0.62) for v in pal[0]) + (255,))
    for (x, y, r) in lobes: d.ellipse([x - r, y - r, x + r, y + r], fill=pal[0] + (255,))
    for (x, y, r) in lobes:
        r2 = r * .80; o = r * .16
        d.ellipse([x - r2 - o, y - r2 - o, x + r2 - o, y + r2 - o], fill=pal[1] + (255,))
    for (x, y, r) in lobes:
        r3 = r * .46; o = r * .30
        d.ellipse([x - r3 - o, y - r3 - o, x + r3 - o, y + r3 - o], fill=pal[2] + (255,))
    if blossom:
        for _ in range(7):
            a = rng.uniform(0, 6.28); rr = rng.uniform(0, .36) * s
            x, y = cx + math.cos(a) * rr, cy + math.sin(a) * rr; r = s * .045
            d.ellipse([x - r, y - r, x + r, y + r], fill=blossom + (255,))
    im = Image.alpha_composite(im, cr)
    return im.resize((C // SSF, C // SSF), Image.LANCZOS)

def sprite_conifer(S, pal, rng):
    """Крона хвои сверху: мягкая 5–7-лопастная розетка в том же языке, что лиственные, без игл."""
    C = int(S * 2.0) * SSF; cx = cy = C / 2; s = S * SSF
    im = _shadow(C, cx, cy, s * .48, s * .46, (0.18 * s, 0.24 * s), s * 0.07, 115)
    cr = _rgba(C); d = ImageDraw.Draw(cr)
    n = int(rng.integers(5, 8)); rot = rng.uniform(0, math.pi / n)
    lobes = []
    for i in range(n):
        a = rot + 2 * math.pi * i / n + rng.uniform(-.06, .06)
        lobes.append((cx + math.cos(a) * s * .30, cy + math.sin(a) * s * .30, s * rng.uniform(.22, .28)))
    lobes.append((cx, cy, s * .30))
    for (x, y, r) in lobes:
        d.ellipse([x - r - 1.4 * SSF, y - r - 1.4 * SSF, x + r + 1.4 * SSF, y + r + 1.4 * SSF],
                  fill=tuple(int(v * 0.62) for v in pal[0]) + (255,))
    for (x, y, r) in lobes:
        d.ellipse([x - r, y - r, x + r, y + r], fill=pal[0] + (255,))
    for (x, y, r) in lobes:
        r2, o = r * .78, r * .18
        d.ellipse([x - r2 - o, y - r2 - o, x + r2 - o, y + r2 - o], fill=pal[1] + (255,))
    for (x, y, r) in lobes:
        r3, o = r * .44, r * .32
        d.ellipse([x - r3 - o, y - r3 - o, x + r3 - o, y + r3 - o], fill=pal[2] + (255,))
    # светлая вершина
    r4 = s * .14
    d.ellipse([cx - r4 - .22 * s, cy - r4 - .24 * s, cx + r4 - .22 * s, cy + r4 - .24 * s],
              fill=tuple(min(255, int(v + 28)) for v in pal[2]) + (255,))
    im = Image.alpha_composite(im, cr)
    return im.resize((C // SSF, C // SSF), Image.LANCZOS)

def sprite_rock(S, rng, pal=((92, 84, 78), (150, 140, 128), (196, 188, 172))):
    C = int(S * 2.0) * SSF; cx = cy = C / 2; s = S * SSF
    im = _shadow(C, cx, cy, s * .46, s * .30, (0.22 * s, 0.26 * s), s * 0.05, 140)
    cr = _rgba(C); d = ImageDraw.Draw(cr)
    n = int(rng.integers(6, 9)); pts = []
    for i in range(n):
        a = 2 * math.pi * i / n + rng.uniform(-.2, .2); r = s * rng.uniform(.34, .5)
        pts.append((cx + math.cos(a) * r, cy + math.sin(a) * r * .8))
    d.polygon(pts, fill=pal[0] + (255,), outline=(40, 34, 30, 255))
    d.polygon([((x * .78 + cx * .22) - .06 * s, (y * .78 + cy * .22) - .07 * s) for x, y in pts], fill=pal[1] + (255,))
    d.polygon([((x * .45 + cx * .55) - .10 * s, (y * .45 + cy * .55) - .12 * s) for x, y in pts], fill=pal[2] + (255,))
    im = Image.alpha_composite(im, cr)
    return im.resize((C // SSF, C // SSF), Image.LANCZOS)

def sprite_crystal(S, rng):
    C = int(S * 2.0) * SSF; cx = cy = C / 2; s = S * SSF
    im = _shadow(C, cx, cy + .1 * s, s * .30, s * .20, (0.26 * s, 0.30 * s), s * 0.05, 130)
    cr = _rgba(C); d = ImageDraw.Draw(cr)
    tilt = rng.uniform(-.25, .25); h = s * rng.uniform(.65, .95); w = s * .30
    def P(x, y): return (cx + (x * math.cos(tilt) - y * math.sin(tilt)), cy + (x * math.sin(tilt) + y * math.cos(tilt)))
    top = P(0, -h * .62); bl = P(-w, h * .1); br = P(w, h * .1); bb = P(0, h * .5); ml = P(-w * .15, -h * .05)
    d.polygon([top, bl, ml], fill=(214, 196, 226, 255)); d.polygon([top, ml, br], fill=(168, 142, 190, 255))
    d.polygon([bl, ml, br, bb], fill=(120, 98, 146, 255))
    d.line([top, bl, bb, br, top], fill=(52, 38, 66, 255), width=int(1.6 * SSF))
    d.line([top, ml], fill=(240, 232, 248, 255), width=int(1.2 * SSF))
    im = Image.alpha_composite(im, cr)
    return im.resize((C // SSF, C // SSF), Image.LANCZOS)

def sprite_dead(S, rng):
    C = int(S * 2.0) * SSF; cx = cy = C / 2; s = S * SSF
    im = _shadow(C, cx, cy, s * .3, s * .22, (0.2 * s, 0.25 * s), s * 0.04, 90)
    cr = _rgba(C); d = ImageDraw.Draw(cr)
    for i in range(int(rng.integers(5, 8))):
        a = rng.uniform(0, 6.28); L_ = s * rng.uniform(.28, .48)
        mx, my = cx + math.cos(a) * L_ * .5, cy + math.sin(a) * L_ * .5
        d.line([(cx, cy), (mx, my), (cx + math.cos(a + .25) * L_, cy + math.sin(a + .25) * L_)], fill=(40, 28, 24, 255), width=int(1.7 * SSF))
    d.ellipse([cx - .06 * s, cy - .06 * s, cx + .06 * s, cy + .06 * s], fill=(30, 20, 18, 255))
    im = Image.alpha_composite(im, cr)
    return im.resize((C // SSF, C // SSF), Image.LANCZOS)

def sprite_reed(S, rng):
    C = int(S * 2.0) * SSF; cx = cy = C / 2; s = S * SSF
    cr = _rgba(C); d = ImageDraw.Draw(cr)
    d.ellipse([cx - .5 * s, cy + .05 * s, cx + .5 * s, cy + .32 * s], outline=(150, 205, 200, 140), width=int(1.4 * SSF))
    for i in range(int(rng.integers(6, 9))):
        x = cx + rng.uniform(-.28, .28) * s; L_ = s * rng.uniform(.45, .8); lean = rng.uniform(-.2, .2) * s
        col = tuple(int(v) for v in rng.choice([[96, 120, 56], [130, 142, 70], [74, 98, 52]], 1)[0]) + (255,)
        d.line([(x, cy + .2 * s), (x + lean, cy + .2 * s - L_)], fill=col, width=int(1.6 * SSF))
        if rng.random() < .5:
            d.ellipse([x + lean - .035 * s, cy + .2 * s - L_ - .09 * s, x + lean + .035 * s, cy + .2 * s - L_ + .03 * s], fill=(110, 78, 44, 255))
    return cr.resize((C // SSF, C // SSF), Image.LANCZOS)

class Sprites:
    def __init__(self, seed=5):
        rng = np.random.default_rng(seed); self.rng = rng
        G_ = {"green": ((36, 84, 40), (64, 120, 50), (112, 160, 70)), "lush": ((44, 98, 54), (80, 138, 62), (136, 178, 88)),
              "olive": ((60, 84, 38), (96, 118, 52), (146, 162, 82)), "garden": ((52, 104, 62), (92, 150, 76), (156, 196, 104))}
        K_ = {"blue": ((22, 58, 50), (42, 94, 76), (96, 148, 118)),
              "dark": ((22, 54, 32), (42, 88, 46), (96, 136, 78)),
              "frost": ((30, 66, 58), (56, 104, 90), (118, 158, 132))}
        self.broad = {}; self.conif = {}
        for name, pal in G_.items():
            self.broad[name] = [sprite_broadleaf(S, pal, rng) for S in ZS((22, 26, 30, 34)) for _ in range(3)]
        for name, pal in K_.items():
            self.conif[name] = [sprite_conifer(S, pal, rng) for S in ZS((22, 26, 30, 34)) for _ in range(3)]
        self.orchard = [sprite_broadleaf(S, G_["garden"], rng, blossom=b) for S in ZS((22, 26)) for b in ((250, 214, 224), (255, 246, 236), (250, 214, 224))]
        self.rocks = [sprite_rock(S, rng) for S in ZS((14, 18, 22, 28)) for _ in range(3)]
        self.rocks_dark = [sprite_rock(S, rng, ((60, 48, 44), (104, 84, 74), (150, 124, 108))) for S in ZS((14, 20, 26)) for _ in range(3)]
        self.rocks_osk = [sprite_rock(S, rng, ((98, 90, 108), (150, 140, 158), (196, 188, 206))) for S in ZS((14, 20, 26)) for _ in range(3)]
        self.crystals = [sprite_crystal(S, rng) for S in ZS((22, 28, 34)) for _ in range(3)]
        self.dead = [sprite_dead(S, rng) for S in ZS((24, 30, 36)) for _ in range(3)]
        self.reeds = [sprite_reed(S, rng) for S in ZS((22, 28)) for _ in range(4)]
    def pick(self, lst): return lst[int(self.rng.integers(len(lst)))]

class Maps:
    def __init__(self, L, geo, dkeep4, mount4, moff, fade4=None):
        h4, w4 = H // 4 + 1, W // 4 + 1
        self.h4, self.w4 = h4, w4
        pid = Image.new("L", (w4, h4), 0); d = ImageDraw.Draw(pid)
        self.ids = {}
        for i, p in enumerate(L["provinces"]):
            self.ids[p["id"]] = i + 1
            for g in poly_list(p["_geom"]):
                d.polygon([(px(x, y)[0] / 4, px(x, y)[1] / 4) for x, y in g.exterior.coords], fill=i + 1)
        self.pid = np.asarray(pid)
        self.dkeep = dkeep4[:h4, :w4]
        self.hm = np.zeros((h4, w4), np.float32)
        x0, y0 = moff[0] // 4, moff[1] // 4
        hh, ww = mount4.shape
        self.hm[y0:y0 + hh, x0:x0 + ww] = mount4[:h4 - y0, :w4 - x0]
        self.n1 = fbm((h4, w4), [34, 15, 7], 201, [1, .6, .3], res=4)
        self.n2 = fbm((h4, w4), [26, 11], 202, [1, .6], res=4)
        self.dland = (ndi.distance_transform_edt(self.pid > 0) * 4).astype(np.float32)
        pm_ = Image.new("L", (w4, h4), 0); d_ = ImageDraw.Draw(pm_)
        for g in poly_list(geo["plateau"]):
            d_.polygon([(px(x, y)[0] / 4, px(x, y)[1] / 4) for x, y in g.exterior.coords], fill=255)
        self.dplat = (ndi.distance_transform_edt(np.asarray(pm_) == 0) * 4).astype(np.float32)   # px до плато (0 внутри)
        del pm_, d_
        self.block = np.zeros((h4, w4), bool)      # поля, уже занятые
        if fade4 is None:
            self.fade = np.full((h4, w4), 1e5, np.float32)
        elif fade4.shape == (h4, w4):
            self.fade = fade4
        else:
            self.fade = _resize_f(fade4, w4, h4)
    def at(self, a, xp, yp):
        j = np.clip((xp / 4).astype(int), 0, self.w4 - 1); i = np.clip((yp / 4).astype(int), 0, self.h4 - 1)
        return a[i, j]

def grid_pts(rng, x0, y0, x1, y1, s, jit=0.46):
    gx, gy = np.meshgrid(np.arange(x0, x1, s), np.arange(y0, y1, s))
    gx = gx + rng.uniform(-jit, jit, gx.shape) * s; gy = gy + rng.uniform(-jit, jit, gy.shape) * s
    return gx.ravel(), gy.ravel()

def zone_pts(M, rng, pid, spacing, accept=None, region=None, margin=14, keep=16, clump=None, bbox=None):
    """точки (px) внутри провинции pid; clump=(noise, lo, hi) — группы; region(xp,yp)->bool"""
    spacing, margin, keep = spacing * SZ, margin * SZ, keep * SZ
    ids = M.ids[pid]
    x0, y0, x1, y1 = bbox if bbox else (0, 0, W, H)
    xs, ys = grid_pts(rng, x0, y0, x1, y1, spacing)
    ok = (M.at(M.pid, xs, ys) == ids) & (M.at(M.dland, xs, ys) > margin) & (M.at(M.dkeep, xs, ys) > keep)
    if REGION:
        dp = M.at(M.dplat, xs, ys); ok &= (dp > 44 * zk(.7)) | (dp < 1)      # обрыв плато без деревьев
    if clump is not None:
        nz, lo, hi = clump
        ok &= rng.random(len(xs)) < ss(lo, hi, M.at(nz, xs, ys))
    if region is not None: ok &= region(xs, ys)
    if accept is not None: ok &= accept(xs, ys)
    # у внутренних границ одного яруса декор плавно редеет (20–30 км)
    ok &= rng.random(len(xs)) < ss(6 * PPK, 28 * PPK, M.at(M.fade, xs, ys))
    return xs[ok], ys[ok]

def ell_px(cx_km, cy_km, rx_km, ry_km):
    cx, cy = px(cx_km, cy_km); rx, ry = rx_km * PPK, ry_km * PPK
    def f(xs, ys): return ((xs - cx) / rx) ** 2 + ((ys - cy) / ry) ** 2 < 1.0
    return f

def stamp(base, lst_xy_sprites):
    for (x, y, spr) in sorted(lst_xy_sprites, key=lambda t: t[1]):
        base.paste(spr, (int(x - spr.width / 2), int(y - spr.height / 2)), spr)

def draw_fields(base, M, rng, cx_km, cy_km, rx_km, ry_km, pid, rot_deg, size=(70, 44)):
    """лоскутные поля: повёрнутые прямоугольники с бороздами"""
    d = ImageDraw.Draw(base); cx, cy = px(cx_km, cy_km)
    fz = zk(.6); size = (size[0] * fz, size[1] * fz)
    ang = math.radians(rot_deg); ca, sa = math.cos(ang), math.sin(ang)
    cols = [(206, 190, 98), (186, 176, 84), (162, 168, 78), (214, 170, 84), (150, 120, 76), (178, 196, 108), (220, 204, 132)]
    f_ell = ell_px(cx_km, cy_km, rx_km, ry_km); n = 0
    sx, sy = size
    for gi in np.arange(-rx_km * PPK * 1.3, rx_km * PPK * 1.3, sx + 5 * fz):
        for gj in np.arange(-ry_km * PPK * 1.3, ry_km * PPK * 1.3, sy + 5 * fz):
            wj = sx * rng.uniform(.7, 1.1); hj = sy * rng.uniform(.7, 1.1)
            ox, oy = gi + rng.uniform(-6, 6) * fz, gj + rng.uniform(-5, 5) * fz
            pts = []
            for (u, v) in ((-wj / 2, -hj / 2), (wj / 2, -hj / 2), (wj / 2, hj / 2), (-wj / 2, hj / 2)):
                pts.append((cx + (ox + u) * ca - (oy + v) * sa, cy + (ox + u) * sa + (oy + v) * ca))
            xs = np.array([p[0] for p in pts]); ys = np.array([p[1] for p in pts])
            ok = f_ell(xs, ys).all() and (M.at(M.pid, xs, ys) == M.ids[pid]).all() and (M.at(M.dkeep, xs, ys) > 6 * SZ).all() and (M.at(M.dland, xs, ys) > 14 * SZ).all() and (not REGION or ((M.at(M.dplat, xs, ys) > 44 * zk(.7)) | (M.at(M.dplat, xs, ys) < 1)).all())
            if not ok: continue
            col = cols[int(rng.integers(len(cols)))]
            d.polygon(pts, fill=col, outline=tuple(int(c * .55) for c in col), width=max(1, int(round(fz * 0.7))))
            dk = tuple(int(c * .78) for c in col)
            k_ = int(hj // (6 * fz ** .8))
            for t_ in range(1, k_):
                v = -hj / 2 + hj * t_ / k_
                a_ = (cx + (ox - wj / 2 + 2) * ca - (oy + v) * sa, cy + (ox - wj / 2 + 2) * sa + (oy + v) * ca)
                b_ = (cx + (ox + wj / 2 - 2) * ca - (oy + v) * sa, cy + (ox + wj / 2 - 2) * sa + (oy + v) * ca)
                d.line([a_, b_], fill=dk, width=max(1, int(round(fz * 0.7))))
            # отметка занятости
            for (a, b) in zip(xs, ys): pass
            ii = int(min(ys.min(), ys.max()) / 4); jj = int(xs.min() / 4)
            M.block[int(ys.min() / 4):int(ys.max() / 4) + 1, int(xs.min() / 4):int(xs.max() / 4) + 1] = True
            n += 1
    return n

def decorate(base, L, geo, Ly, M):
    """леса, поля, камни, болота — по описаниям регионов; всё обходит значки, подписи и дороги"""
    rng = np.random.default_rng(33); SP = Sprites(7); items = []; canopy = []
    def add_conif(x, y, spr):
        items.append((x, y, spr)); canopy.append((x, y, max(spr.width, spr.height) * 0.62))
    bbox = {}
    for p in L["provinces"]:
        g = p["_geom"].bounds; a = px(g[0], g[3]); b = px(g[2], g[1]); bbox[p["id"]] = (max(0, a[0]), max(0, a[1]), min(W, b[0]), min(H, b[1]))
    free = lambda xs, ys: ~M.at(M.block, xs, ys)
    # --- поля
    log("декор: поля …")
    nf = draw_fields(base, M, rng, 248, 380, 46, 30, "fort", 14)
    nf += draw_fields(base, M, rng, 304, 436, 26, 12, "hor", -9, (62, 40))
    nf += draw_fields(base, M, rng, 106, 205, 18, 12, "pr", 20, (60, 38))
    nf += draw_fields(base, M, rng, 175, 120, 30, 14, "pr", -6, (66, 42))
    # --- Кузня: хвойные леса у подножия гор
    log("декор: леса …")
    def hm_low(xs, ys): return M.at(M.hm, xs, ys) < 0.12
    xs, ys = zone_pts(M, rng, "kuz", 15, accept=lambda x, y: hm_low(x, y) & free(x, y), clump=(M.n1, -0.04, 0.10), bbox=bbox["kuz"], margin=34, keep=20)
    for x, y in zip(xs, ys): add_conif(x, y, SP.pick(SP.conif["frost" if rng.random() < .35 else "dark"]))
    xs, ys = zone_pts(M, rng, "kuz", 34, accept=lambda x, y: (M.at(M.hm, x, y) < 0.34) & free(x, y), bbox=bbox["kuz"], margin=34, keep=20)
    for x, y in zip(xs, ys): add_conif(x, y, SP.pick(SP.conif["frost"]))
    # --- Верфь: синий хвойный лес (Смолокурни), луга
    xs, ys = zone_pts(M, rng, "verf", 15, clump=(M.n1, -0.02, 0.12), bbox=bbox["verf"], margin=24, keep=20, accept=free)
    for x, y in zip(xs, ys): add_conif(x, y, SP.pick(SP.conif["blue"]))
    xs, ys = zone_pts(M, rng, "verf", 40, bbox=bbox["verf"], margin=24, keep=20, accept=free)
    for x, y in zip(xs, ys): items.append((x, y, SP.pick(SP.broad["olive"])))
    # --- Хор: сады и рощи
    xs, ys = zone_pts(M, rng, "hor", 18, clump=(M.n2, -0.02, 0.14), bbox=bbox["hor"], margin=24, keep=20, accept=free)
    for x, y in zip(xs, ys): items.append((x, y, SP.pick(SP.orchard if rng.random() < .5 else SP.broad["garden"])))
    xs, ys = zone_pts(M, rng, "hor", 46, bbox=bbox["hor"], margin=24, keep=20, accept=free)
    for x, y in zip(xs, ys): items.append((x, y, SP.pick(SP.broad["lush"])))
    # --- Небесный Форт: рощи, Садовый Венец — ряды садов
    xs, ys = zone_pts(M, rng, "fort", 20, clump=(M.n1, 0.06, 0.20), bbox=bbox["fort"], margin=26, keep=20, accept=free)
    for x, y in zip(xs, ys): items.append((x, y, SP.pick(SP.broad["olive"] if rng.random() < .6 else SP.broad["green"])))
    cx, cy = px(354, 388); f_s = ell_px(354, 388, 26, 17)
    for gi in np.arange(-29.5 * PPK, 29.5 * PPK, 21 * SZ):
        for gj in np.arange(-20.5 * PPK, 20.5 * PPK, 21 * SZ):
            x, y = cx + gi, cy + gj + (10 * SZ if int(gi / (21 * SZ)) % 2 else 0)
            if f_s(np.array([x]), np.array([y]))[0] and M.at(M.pid, np.array([x]), np.array([y]))[0] == M.ids["fort"] and M.at(M.dkeep, np.array([x]), np.array([y]))[0] > 24 * SZ:
                items.append((x, y, SP.pick(SP.orchard)))
    # --- нижний берег: рощи, цветущие Сумеречные поля
    xs, ys = zone_pts(M, rng, "pr", 17, clump=(M.n1, 0.05, 0.19), bbox=bbox["pr"], margin=28, keep=20, accept=free)
    for x, y in zip(xs, ys): items.append((x, y, SP.pick(SP.broad["lush"] if rng.random() < .6 else SP.broad["green"])))
    # --- Подтенье: камыш, мёртвые деревья, парящие обломки
    log("декор: болота, Разлом, Осколок …")
    xs, ys = zone_pts(M, rng, "pod", 24, bbox=bbox["pod"], margin=22, keep=14)
    for x, y in zip(xs, ys): items.append((x, y, SP.pick(SP.reeds)))
    xs, ys = zone_pts(M, rng, "pod", 62, bbox=bbox["pod"], margin=30, keep=24)
    for x, y in zip(xs, ys): items.append((x, y, SP.pick(SP.dead)))
    # --- Разлом: мёртвые деревья, обугленные валуны
    xs, ys = zone_pts(M, rng, "raz", 56, bbox=bbox["raz"], margin=30, keep=22)
    for x, y in zip(xs, ys): items.append((x, y, SP.pick(SP.dead)))
    xs, ys = zone_pts(M, rng, "raz", 48, bbox=bbox["raz"], margin=30, keep=22)
    for x, y in zip(xs, ys): items.append((x, y, SP.pick(SP.rocks_dark)))
    # --- Осколок: скалы и кристаллы
    xs, ys = zone_pts(M, rng, "osk", 40, bbox=bbox["osk"], margin=22, keep=22)
    for x, y in zip(xs, ys): items.append((x, y, SP.pick(SP.rocks_osk)))
    xs, ys = zone_pts(M, rng, "osk", 58, bbox=bbox["osk"], margin=22, keep=22)
    for x, y in zip(xs, ys): items.append((x, y, SP.pick(SP.crystals)))
    xs, ys = zone_pts(M, rng, "osk", 70, bbox=bbox["osk"], margin=22, keep=22, region=ell_px(808, 346, 18, 8))
    for x, y in zip(xs, ys): items.append((x, y, SP.pick(SP.broad["olive"])))
    # --- предгорные камни Кузни и Верфи
    xs, ys = zone_pts(M, rng, "kuz", 60, accept=lambda x, y: (M.at(M.hm, x, y) > 0.06) & (M.at(M.hm, x, y) < 0.4) & free(x, y), bbox=bbox["kuz"], margin=40, keep=20)
    for x, y in zip(xs, ys): items.append((x, y, SP.pick(SP.rocks)))
    # --- цветы на Сумеречных полях и тёплые угольки
    d = ImageDraw.Draw(base)
    fx, fy = grid_pts(rng, *px(86, 214), *px(150, 156), 9 * SZ * (1.5 if REGION else 1))
    inz = ell_px(118, 184, 34, 24)
    for x, y in zip(fx, fy):
        if not inz(np.array([x]), np.array([y]))[0]: continue
        if M.at(M.pid, np.array([x]), np.array([y]))[0] != M.ids["pr"] or M.at(M.dkeep, np.array([x]), np.array([y]))[0] < 10 * SZ: continue
        col = [(150, 90, 190), (210, 120, 200), (240, 236, 250), (120, 90, 200)][int(rng.integers(4))]
        r = rng.uniform(1.4, 2.4) * SZ; d.ellipse([x - r, y - r, x + r, y + r], fill=col)
    if canopy:
        ov = Image.new("RGBA", base.size, (0, 0, 0, 0)); d_ = ImageDraw.Draw(ov)
        for (x, y, r) in canopy:
            d_.ellipse([x - r, y - r, x + r, y + r], fill=(24, 52, 36, 80))
        ov = ov.filter(ImageFilter.GaussianBlur(11 * SZ))
        base.paste(ov, (0, 0), ov)
    stamp(base, items)
    log(f"декор: {len(items)} спрайтов, полей {nf}, кроны {len(canopy)}")

# ------------------------------------------------------------------ значки (км-координаты, тень вниз-вправо)
SH_OFF = (0.55, -0.75)
class Art:
    def __init__(self): self.items = []; self.am = 1.0
    def poly(self, pts, fc, ec=INK, lw=1.3, a=1.0, sh=True): self.items.append(("p", pts, fc, ec, lw, a, sh))
    def line(self, pts, lw=1.4, c=INK, a=1.0): self.items.append(("l", pts, lw, c, a))
    def flush(self, ax, z):
        for it in self.items:
            if it[0] == "p" and it[6]:
                pts = [(x + SH_OFF[0], y + SH_OFF[1]) for x, y in it[1]]
                ax.add_patch(MPoly(pts, closed=True, fc="#10200c", ec="none", alpha=.26 * it[5] * self.am, zorder=z - 0.02))
        for it in self.items:
            if it[0] == "p":
                ax.add_patch(MPoly(it[1], closed=True, fc=it[2], ec=it[3], lw=it[4] * PT * LWS, alpha=it[5] * self.am, zorder=z, joinstyle="round"))
            else:
                ax.plot([q[0] for q in it[1]], [q[1] for q in it[1]], color=it[3], lw=it[2] * PT * LWS, alpha=it[4] * self.am, zorder=z + 0.01, solid_capstyle="round", solid_joinstyle="round")
        self.items = []

ROOFS = ["#b4492f", "#c0623a", "#a53a2c", "#4f6f8c", "#b9803a"]
def glyph(A, p, u, seed=0):
    x, y, t = p["x"], p["y"], p["type"]
    roof = ROOFS[(seed + int(abs(x * 7 + y * 3))) % len(ROOFS)]; wall = "#f8eed2"
    def house(cx, cy, w, h, rf=roof, wl=wall, lw=1.4):
        A.poly([(cx - w / 2, cy), (cx + w / 2, cy), (cx + w / 2, cy + h), (cx - w / 2, cy + h)], wl, INK, lw)
        A.poly([(cx - w * .64, cy + h), (cx + w * .64, cy + h), (cx, cy + h + w * .58)], rf, INK, lw)
        A.poly([(cx - w * .12, cy), (cx + w * .12, cy), (cx + w * .12, cy + h * .45), (cx - w * .12, cy + h * .45)], "#5a3a22", "none", 0, 1, sh=False)
    if is_prov_capital(p) or t == "столица провинции":
        imperial = is_imperial(p)
        wall = "#f8eed2"
        roof_side, roof_mid = "#8a2a2a", ("#6e1818" if imperial else "#8a2a2a")
        wd, hh = (1.18 if imperial else 1.02) * u, (0.58 if imperial else 0.52) * u
        A.poly([(x - wd / 2, y - hh / 2), (x + wd / 2, y - hh / 2), (x + wd / 2, y + hh / 2), (x - wd / 2, y + hh / 2)], wall, INK, 2.3)
        nmer = 7 if imperial else 5
        for i in range(nmer):
            xx = x - wd / 2 + (i + .5) * wd / nmer
            A.poly([(xx - .055 * u, y + hh / 2), (xx + .055 * u, y + hh / 2), (xx + .055 * u, y + hh / 2 + .09 * u), (xx - .055 * u, y + hh / 2 + .09 * u)], wall, INK, 1.2, sh=False)
        towers = ((-0.54, .28, 1.00, roof_side), (0.54, .28, 1.00, roof_side), (0, .36, 1.42, roof_mid)) if imperial else ((-0.50, .27, .95, roof_side), (0.50, .27, .95, roof_side), (0, .33, 1.32, roof_mid))
        for dx, tw, th, rf in towers:
            cx = x + dx * u; b0, b1 = cx - tw * u / 2, cx + tw * u / 2; ytop = y - hh / 2 + th * u * .8
            A.poly([(b0, y - hh / 2), (b1, y - hh / 2), (b1, ytop), (b0, ytop)], wall, INK, 2.2)
            A.poly([(b0 - .05 * u, ytop), (b1 + .05 * u, ytop), (cx, ytop + .34 * u)], rf, INK, 2.0)
            A.poly([(cx - .045 * u, ytop - .20 * u), (cx + .045 * u, ytop - .20 * u), (cx + .045 * u, ytop - .02 * u), (cx - .045 * u, ytop - .02 * u)], "#3a2a1c", "none", 0, sh=False)
        # ворота
        A.poly([(x - .14 * u, y - hh / 2), (x + .14 * u, y - hh / 2), (x + .14 * u, y - hh / 2 + .34 * u), (x, y - hh / 2 + .44 * u), (x - .14 * u, y - hh / 2 + .34 * u)], "#3a2a1c", INK, 1.1, sh=False)
        # корона / звезда над центральной башней
        ytop = y - hh / 2 + (1.42 if imperial else 1.32) * u * .8 + .34 * u
        def crown(cx, cy, sc):
            A.poly([
                (cx - .22 * sc, cy), (cx - .22 * sc, cy + .07 * sc),
                (cx - .13 * sc, cy + .07 * sc), (cx - .16 * sc, cy + .22 * sc),
                (cx - .07 * sc, cy + .07 * sc), (cx, cy + .26 * sc),
                (cx + .07 * sc, cy + .07 * sc), (cx + .16 * sc, cy + .22 * sc),
                (cx + .13 * sc, cy + .07 * sc), (cx + .22 * sc, cy + .07 * sc),
                (cx + .22 * sc, cy),
            ], "#e8c21a", INK, 1.15, sh=False)
        def star(cx, cy, r, n=5):
            pts = []
            for i in range(n * 2):
                ang = -math.pi / 2 + i * math.pi / n
                rr = r if i % 2 == 0 else r * 0.40
                pts.append((cx + rr * math.cos(ang), cy + rr * math.sin(ang)))
            A.poly(pts, "#f0cc22", INK, 1.2, sh=False)
        if imperial:
            crown(x, ytop - .02 * u, u)
            star(x, ytop + .42 * u, .22 * u)
        else:
            crown(x, ytop - .02 * u, 0.92 * u)
    elif t == "город":
        house(x - .32 * u, y - .16 * u, .40 * u, .30 * u, rf=ROOFS[(seed + 1) % 5], lw=1.3); house(x + .34 * u, y - .16 * u, .38 * u, .28 * u, rf=ROOFS[(seed + 3) % 5], lw=1.3)
        house(x, y - .04 * u, .56 * u, .42 * u, lw=1.7)
    elif t == "малый город":
        house(x - .16 * u, y - .14 * u, .58 * u, .42 * u, lw=1.6); house(x + .40 * u, y - .14 * u, .32 * u, .28 * u, rf=ROOFS[(seed + 2) % 5], lw=1.3)
    elif t == "деревня":
        house(x, y - .12 * u, .8 * u, .5 * u, rf="#b9803a", lw=1.2)
    elif t == "руины":
        c = "#4a3a2c"
        A.poly([(x - .55 * u, y - .35 * u), (x - .3 * u, y - .35 * u), (x - .3 * u, y + .25 * u), (x - .05 * u, y + .45 * u), (x - .05 * u, y - .35 * u), (x + .2 * u, y - .35 * u), (x + .2 * u, y + .05 * u), (x + .55 * u, y + .05 * u), (x + .55 * u, y - .35 * u), (x + .62 * u, y - .35 * u), (x + .62 * u, y - .45 * u), (x - .6 * u, y - .45 * u), (x - .6 * u, y - .35 * u)], "#cfc4aa", c, 1.4)
    elif t == "храм":
        w, hh = .62 * u, .36 * u
        A.poly([(x - w / 2, y - .22 * u), (x + w / 2, y - .22 * u), (x + w / 2, y - .22 * u + hh), (x - w / 2, y - .22 * u + hh)], "#efe3f6", INK, 1.6)
        A.poly([(x - w * .62, y - .22 * u + hh), (x + w * .62, y - .22 * u + hh), (x, y - .22 * u + hh + .34 * u)], "#6a4a9a", INK, 1.5)
        for dx in (-.2, 0, .2): A.line([(x + dx * u, y - .22 * u), (x + dx * u, y - .22 * u + hh)], 1.1, INK, .8)
    elif t == "узел подъёма":
        th = np.linspace(0, 2 * math.pi, 7)[:-1] + math.pi / 6; r = .56 * u
        A.poly([(x + r * math.cos(a), y + r * math.sin(a)) for a in th], "#f1b21c", INK, 2.0)
        A.poly([(x + r * .62 * math.cos(a), y + r * .62 * math.sin(a)) for a in th], "#ffe08a", "none", 0, sh=False)
        A.line([(x - .27 * u, y), (x + .27 * u, y)], 1.5, INK); A.line([(x, y - .27 * u), (x, y + .27 * u)], 1.5, INK)
    elif t == "висячее/высотное":
        r = .42 * u
        A.line([(x, y + r), (x, y + 1.15 * u)], 1.2, INK); A.line([(x - .38 * u, y + r + .12 * u), (x, y + 1.15 * u)], 1.0, INK, .75); A.line([(x + .38 * u, y + r + .12 * u), (x, y + 1.15 * u)], 1.0, INK, .75)
        A.poly([(x, y + r), (x + r, y), (x, y - r), (x - r, y)], "#8fd6ea", INK, 1.8)
    elif t == "маяк":
        A.poly([(x - .24 * u, y - .42 * u), (x + .24 * u, y - .42 * u), (x + .11 * u, y + .34 * u), (x - .11 * u, y + .34 * u)], "#f8eed2", INK, 1.6)
        A.poly([(x - .20 * u, y - .05 * u), (x + .20 * u, y - .05 * u), (x + .17 * u, y + .08 * u), (x - .17 * u, y + .08 * u)], "#c0392b", "none", 0, sh=False)
        A.poly([(x - .17 * u, y + .34 * u), (x + .17 * u, y + .34 * u), (x, y + .64 * u)], "#b4492f", INK, 1.4)
        A.poly([(x - .11 * u, y + .22 * u), (x + .11 * u, y + .22 * u), (x + .11 * u, y + .34 * u), (x - .11 * u, y + .34 * u)], "#ffe27a", INK, 1.0, sh=False)
    elif t == "постоялый двор":
        house(x, y - .12 * u, .7 * u, .4 * u, rf="#7a5a3a", lw=1.3)
    elif t == "место":
        th = np.linspace(0, 2 * math.pi, 18)
        A.poly([(x + .36 * u * math.cos(a), y + .36 * u * math.sin(a)) for a in th], "#f8eed2", INK, 1.6)
        A.poly([(x + .10 * u * math.cos(a), y + .10 * u * math.sin(a)) for a in th], INK, "none", 0, sh=False)
    elif t == "разлом":
        th = np.linspace(0, 2 * math.pi, 17)[:-1]; pts = []
        for i, a in enumerate(th): r = (0.72 if i % 2 == 0 else 0.28) * u; pts.append((x + r * math.cos(a), y + r * math.sin(a)))
        A.poly(pts, "#ff9a3a", "#3a0a08", 2.0)
        A.poly([(x + .30 * u * math.cos(a), y + .30 * u * math.sin(a)) for a in np.linspace(0, 6.3, 12)], "#fff1b0", "none", 0, sh=False)

GSIZE = {"столица провинции": 92, "город": 50, "малый город": 38, "деревня": 17, "руины": 28, "висячее/высотное": 26,
         "узел подъёма": 34, "храм": 32, "маяк": 34, "постоялый двор": 26, "место": 22, "разлом": 50}


def gsize(p):
    if is_imperial(p):
        return 118
    if is_prov_capital(p):
        return 92
    return GSIZE.get(p.get("type"), 18)


# ------------------------------------------------------------------ главный рендер: вектор
def lw(v): return v * PT * LWS
def lwp(v): return v * PT


def _avoid_list(L, Ly):
    avoid = []
    for p in L["places"]:
        if not R.show_in_country(p) or p["type"] == "область": continue
        if p["type"] in ("столица провинции", "город", "малый город", "узел подъёма", "храм", "маяк"):
            rad = 9.5 if p["type"] == "столица провинции" else (7.8 if p["type"] in ("город", "малый город") else 6.5)
            avoid.append((p["x"], p["y"], rad))
    for nm in list(Ly.names) + list(Ly.prov_names):
        r = nm["rect"]
        cx, cy = km((r[0] + r[2]) / 2, (r[1] + r[3]) / 2)
        rad = max((r[2] - r[0]), (r[3] - r[1])) / PPK * 0.55 + 3.5
        avoid.append((float(cx), float(cy), rad))
    return avoid

def meander_segment(pts, seed, max_off=8.5, pins=None, avoid=None, clip=None):
    """Смещает сглаженную ломаную по нормали (детерминированный seed), концы и pins фиксированы.
    Смещения не дальше max_off км и не заходят на города, подписи и (если задано) за clip."""
    P, _ = R.smooth_path(pts, 28)
    P = np.asarray(P, float)
    if len(P) < 4:
        return P
    d = np.gradient(P, axis=0)
    t = d / (np.hypot(d[:, 0], d[:, 1])[:, None] + 1e-9)
    nrm = np.c_[-t[:, 1], t[:, 0]]
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
    rng = np.random.default_rng(seed)
    env = np.full(len(P), float(max_off), np.float32)
    env *= ss(0, 11, s) * ss(0, 11, s[-1] - s)
    if pins:
        for px_, py_ in pins:
            env *= ss(0, 11, np.hypot(P[:, 0] - px_, P[:, 1] - py_))
    ph = rng.uniform(0, 6.28, 3)
    wave = 0.60 * np.sin(2 * np.pi * s / 40.0 + ph[0]) + 0.28 * np.sin(2 * np.pi * s / 18.5 + ph[1]) + 0.16 * np.sin(2 * np.pi * s / 10.5 + ph[2])
    off = env * np.clip(wave, -1, 1)
    def valid(q, i):
        if clip is not None and not clip.contains(Point(q[0], q[1])):
            return False
        if avoid:
            for ax_, ay_, ar in avoid:
                # не подходить к препятствию ближе, чем исходная линия
                d0 = math.hypot(P[i, 0] - ax_, P[i, 1] - ay_)
                d1 = math.hypot(q[0] - ax_, q[1] - ay_)
                if d1 < ar and d1 < d0 - 0.15:
                    return False
        return True
    Q = P + nrm * off[:, None]
    for i in range(len(Q)):
        if valid(Q[i], i):
            continue
        lo, hi = 0.0, 1.0
        for _ in range(9):
            mid = 0.5 * (lo + hi)
            q = P[i] + nrm[i] * off[i] * mid
            if valid(q, i):
                lo = mid
            else:
                hi = mid
        Q[i] = P[i] + nrm[i] * off[i] * lo
    Q[0] = P[0]; Q[-1] = P[-1]
    if pins:
        for px_, py_ in pins:
            j = int(np.argmin(np.hypot(Q[:, 0] - px_, Q[:, 1] - py_)))
            Q[j] = (px_, py_)
    return Q

def build_rivers(L, Ly, geo):
    """Меандры и притоки только в отрисовке. Исток, водопад и устье — ровно из layout.json."""
    log("река: меандры …")
    rv = L["river"]
    src, wfall, mouth = tuple(rv["pts"][0]), tuple(rv["waterfall"]), tuple(rv["low_pts"][-1])
    avoid = _avoid_list(L, Ly)
    plat = geo["plateau"].buffer(1.8)
    lowg = geo["provs"]["pr"]["_geom"].buffer(2.2)
    upper = meander_segment(rv["pts"], 41, max_off=8.6, pins=[src, wfall], avoid=avoid, clip=plat)
    upper[0] = src; upper[-1] = wfall
    lower = meander_segment(rv["low_pts"], 42, max_off=7.2, pins=[wfall, mouth], avoid=avoid, clip=lowg)
    lower[0] = wfall; lower[-1] = mouth
    main = np.vstack([upper, lower[1:]])
    # притоки с гор Кузни: фиксированные якоря, конец привязан к меандрированному руслу
    trib_wps = [
        [(505, 368), (488, 358), (468, 350), (448, 346)],
        [(448, 300), (428, 308), (408, 316), (388, 322)],
        [(418, 248), (392, 262), (368, 274), (346, 282)],
    ]
    tribs = []
    for ti, wps in enumerate(trib_wps):
        end = wps[-1]
        j = int(np.argmin(np.hypot(upper[:, 0] - end[0], upper[:, 1] - end[1])))
        join = tuple(upper[j])
        pts = wps[:-1] + [join]
        tpath = meander_segment(pts, 50 + ti, max_off=4.6, pins=[pts[0], join], avoid=avoid, clip=plat)
        tpath[0] = pts[0]; tpath[-1] = join
        tribs.append(tpath)
    all_paths = [main] + tribs
    return dict(main=main, upper=upper, lower=lower, tribs=tribs, waterfall=wfall, all_paths=all_paths)

def draw_rivers(ax, rivers):
    def stroke(P, t0, t1, scale=1.0, z=5.0):
        n = len(P)
        if n < 2: return
        for i in range(n - 1):
            t = t0 + (t1 - t0) * (i / (n - 1))
            wd = (2.4 + 8.4 * (t ** 0.82)) * scale
            ax.plot(P[i:i + 2, 0], P[i:i + 2, 1], color="#d9f3f6", lw=lw(wd + 3.6), alpha=.88, zorder=z, solid_capstyle="round")
            ax.plot(P[i:i + 2, 0], P[i:i + 2, 1], color="#3e88a4", lw=lw(wd + 0.4), alpha=.98, zorder=z + 0.05, solid_capstyle="round")
            ax.plot(P[i:i + 2, 0], P[i:i + 2, 1], color="#163e58", lw=lw(max(1.2, wd * 0.40)), alpha=.95, zorder=z + 0.1, solid_capstyle="round")
    nu = len(rivers["upper"])
    nfull = nu + len(rivers["lower"]) - 1
    # притоки тоньше, до точки впадения
    for T in rivers["tribs"]:
        # t впадения ≈ положение join на главной
        jx, jy = T[-1]
        j = int(np.argmin(np.hypot(rivers["main"][:, 0] - jx, rivers["main"][:, 1] - jy)))
        t_join = j / max(nfull - 1, 1)
        stroke(T, max(0.04, t_join - 0.12), t_join, scale=0.38, z=4.92)
    stroke(rivers["upper"], 0.0, (nu - 1) / max(nfull - 1, 1), z=5.0)
    stroke(rivers["lower"], (nu - 1) / max(nfull - 1, 1), 1.0, z=5.0)
    # водопад на обрыве: тонкие струи и лёгкая дымка, без сплошного белого пятна
    wx, wy = rivers["waterfall"]
    lo = rivers["lower"]
    k = min(6, len(lo) - 1)
    vx, vy = lo[k, 0] - wx, lo[k, 1] - wy
    ln = math.hypot(vx, vy) or 1
    vx, vy = vx / ln, vy / ln
    px_, py_ = -vy, vx
    rng = np.random.default_rng(19)
    # лёгкий туман (почти прозрачный)
    bx, by = wx + vx * 6.8, wy + vy * 6.8
    for (mx_, my_, rx, ry, al) in (
        (wx + vx * 1.2, wy + vy * 1.2, 3.0, 1.8, .18),
        (wx + vx * 3.6, wy + vy * 3.6, 2.6, 1.7, .16),
        (bx, by, 3.8, 2.4, .22),
        (bx + vx * 1.8, by + vy * 1.8, 3.2, 2.0, .15),
    ):
        ax.add_patch(Ellipse((mx_, my_), rx * 2, ry * 2, fc="#f4fbff", ec="none", alpha=al, zorder=5.26))
    # гребень
    ax.plot([wx - px_ * 2.8, wx + px_ * 2.8], [wy - py_ * 2.8, wy + py_ * 2.8], color="#e8f8fc", lw=lw(4.0), alpha=.9, zorder=5.30, solid_capstyle="round")
    ax.plot([wx - px_ * 2.2, wx + px_ * 2.2], [wy - py_ * 2.2, wy + py_ * 2.2], color="#1a4a66", lw=lw(1.6), alpha=.85, zorder=5.31)
    # струи
    for off in np.linspace(-2.5, 2.5, 11):
        jitter = rng.uniform(-0.25, 0.25)
        fall = 7.2 + rng.uniform(-0.6, 0.8) - 0.25 * abs(off)
        a0 = (wx + px_ * off * 0.95, wy + py_ * off * 0.95)
        a1 = (a0[0] + vx * fall * 0.45 + px_ * jitter, a0[1] + vy * fall * 0.45 + py_ * jitter * 0.6)
        a2 = (a0[0] + vx * fall + px_ * jitter * 1.4, a0[1] + vy * fall + py_ * jitter)
        wline = 2.6 - 0.28 * abs(off)
        ax.plot([a0[0], a1[0], a2[0]], [a0[1], a1[1], a2[1]], color="#c5eaf4", lw=lw(wline + 1.2), alpha=.8, zorder=5.32, solid_capstyle="round")
        ax.plot([a0[0], a1[0], a2[0]], [a0[1], a1[1], a2[1]], color="#ffffff", lw=lw(wline), alpha=.92, zorder=5.33, solid_capstyle="round")
    # брызги у подножия
    for _ in range(36):
        r = rng.uniform(0, 3.6); ang = rng.uniform(0, 6.28)
        x = bx + r * math.cos(ang); y = by + r * math.sin(ang) * .65
        ax.plot([x], [y], marker="o", ms=rng.uniform(0.9, 2.0) * PT * 1.5, color="white", alpha=rng.uniform(.25, .65), zorder=5.35, ls="none")

def draw_vector(L, geo, Ly, bg_img):
    land = geo["land"]; provs = geo["provs"]; plateau = geo["plateau"]; pl = L["_pl"]
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(X0, X1); ax.set_ylim(Y0, Y1); ax.axis("off")
    ax.imshow(np.asarray(bg_img), extent=(X0, X1, Y0, Y1), origin="upper", zorder=0, interpolation="nearest", aspect="auto")
    rng = np.random.default_rng(12)
    log("вектор: море …")
    inner = box(X0 + FRAME_IN + 2, Y0 + FRAME_IN + 2, X1 - FRAME_IN - 2, Y1 - FRAME_IN - 2)
    families = [(plateau, (13, 19, 27, 38)), (unary_union([provs["raz"]["_geom"], provs["osk"]["_geom"]]), (8, 14, 22, 32)),
                (unary_union([provs["pr"]["_geom"], provs["pod"]["_geom"]]), (4, 9, 16, 25, 36))]
    alphas = {4: .75, 8: .65, 9: .6, 13: .55, 14: .5, 16: .42, 19: .42, 22: .36, 25: .28, 27: .3, 32: .22, 36: .16, 38: .16}
    land_cut = land.buffer(1.6)
    for geom, ds in families:
        for dd in ds:
            ln = geom.buffer(dd, 28).boundary.difference(land_cut).intersection(inner)
            if ln.is_empty: continue
            for seg in ([ln] if ln.geom_type == "LineString" else [g for g in ln.geoms if g.geom_type == "LineString"]):
                xs, ys = seg.xy
                ax.plot(xs, ys, color="#f2fffb", lw=lw(2.2 if dd < 14 else 1.8), alpha=alphas.get(dd, .3), zorder=1.2, ls="-" if dd < 12 else (0, (7, 5)), solid_capstyle="round")
    # волны
    sea_zone = inner.difference(land.buffer(20))
    for r_ in RESERVED_KM.values(): sea_zone = sea_zone.difference(box(*r_).buffer(3))
    import shapely
    KW = zk(.55)
    gx, gy = np.meshgrid(np.arange(X0 + 20, X1 - 20, 15.5 / KW), np.arange(Y0 + 20, Y1 - 20, 12.5 / KW))
    gx = gx + rng.uniform(-6, 6, gx.shape) / KW + (np.arange(gx.shape[0])[:, None] % 2) * 7 / KW; gy = gy + rng.uniform(-4, 4, gy.shape) / KW
    ok = shapely.contains_xy(sea_zone, gx.ravel(), gy.ravel())
    segs = []; cols = []
    for x, y in zip(gx.ravel()[ok], gy.ravel()[ok]):
        w_ = rng.uniform(3.2, 5.6) / KW; t = np.linspace(0, 1, 14)
        xs = x + (t - .5) * w_; ys = y + np.sin(t * 2 * math.pi * 1.0) * w_ * .11 * rng.choice([-1, 1])
        segs.append(np.c_[xs, ys]); cols.append((0.88, 0.97, 1.0, rng.uniform(.18, .34)))
    ax.add_collection(LineCollection(segs, colors=cols, linewidths=lw(2.0), zorder=1.1, capstyle="round"))
    # береговая линия (пляжи и обрывы)
    for p in L["provinces"]:
        for gg in poly_list(p["_geom"]):
            xs, ys = gg.exterior.xy
            ax.plot(xs, ys, color="#2c2418", lw=lw(1.9), alpha=.55, zorder=2.0, solid_joinstyle="round")
    # границы провинций (по общим сторонам)
    log("вектор: границы, река, дороги …")
    pb = plateau.boundary.buffer(1.8)
    P_ = L["provinces"]
    for i, p in enumerate(P_):
        for q in P_[i + 1:]:
            sh_ = p["_geom"].boundary.intersection(q["_geom"].buffer(1.3))
            if sh_.is_empty: continue
            sh_ = sh_.difference(pb)
            if sh_.is_empty: continue
            for seg in ([sh_] if sh_.geom_type == "LineString" else [g for g in getattr(sh_, "geoms", []) if g.geom_type == "LineString"]):
                xs, ys = seg.xy
                ax.plot(xs, ys, color="#4a2a1a", lw=lw(1.15), alpha=.38, zorder=3.0, ls=(0, (5.5, 4.2)))
    # трещина Разлома — раскалённая
    rc = pl["razlom"]
    crack = [(rc["x"] - 24, rc["y"] - 26), (rc["x"] - 14, rc["y"] - 14), (rc["x"] - 6, rc["y"] - 6), (rc["x"] - 2, rc["y"] - 1), (rc["x"], rc["y"]), (rc["x"] + 5, rc["y"] + 8), (rc["x"] + 2, rc["y"] + 17), (rc["x"] + 11, rc["y"] + 27)]
    cd, _ = R.smooth_path(crack, 14); cd = cd + np.c_[rng.normal(0, .55, len(cd)), rng.normal(0, .55, len(cd))]
    for wd, col, al in ((30, "#ff5a1e", .10), (20, "#ff7a30", .16), (12, "#ffa030", .30), (7.5, "#2a0a08", .95), (3.6, "#ffcf5a", .95), (1.6, "#fff4c0", 1.0)):
        ax.plot(cd[:, 0], cd[:, 1], color=col, lw=lw(wd), alpha=al, zorder=3.4, solid_capstyle="round", solid_joinstyle="round")
    for _ in range(9):
        j = int(rng.integers(8, len(cd) - 8)); a = rng.uniform(0, 6.28); l_ = rng.uniform(6, 13)
        e = np.array([cd[j, 0] + l_ * math.cos(a), cd[j, 1] + l_ * math.sin(a)]); mid = (cd[j] + e) / 2 + rng.normal(0, 1.0, 2)
        br = np.array([cd[j], mid, e])
        ax.plot(br[:, 0], br[:, 1], color="#2a0a08", lw=lw(4.5), alpha=.85, zorder=3.4, solid_capstyle="round")
        ax.plot(br[:, 0], br[:, 1], color="#ff9a3a", lw=lw(1.6), alpha=.95, zorder=3.45, solid_capstyle="round")
    for _ in range(120):   # угольки
        j = int(rng.integers(0, len(cd))); x = cd[j, 0] + rng.normal(0, 7); y = cd[j, 1] + rng.normal(0, 7)
        ax.plot([x], [y], marker="o", ms=rng.uniform(1.4, 3.0) * PT * 1.6, color="#ffb347", alpha=rng.uniform(.4, .9), zorder=3.5, ls="none")
    tp = pl["treshch"]
    tc = [(tp["x"] - 10, tp["y"] + 16), (tp["x"] - 3, tp["y"] + 6), (tp["x"], tp["y"]), (tp["x"] + 5, tp["y"] - 8), (tp["x"] + 4, tp["y"] - 18)]
    td, _ = R.smooth_path(tc, 10)
    ax.plot(td[:, 0], td[:, 1], color="#c58bff", lw=lw(11), alpha=.20, zorder=3.4, solid_capstyle="round")
    ax.plot(td[:, 0], td[:, 1], color="#22102e", lw=lw(4.0), alpha=.95, zorder=3.5, solid_capstyle="round")
    ax.plot(td[:, 0], td[:, 1], color="#d6a6ff", lw=lw(1.4), alpha=.95, zorder=3.55, solid_capstyle="round")
    # река и водопад
    draw_rivers(ax, Ly.rivers)
    # дороги
    for r in L["roads"]:
        dense, _ = R.smooth_path(r["pts"], 16)
        if r["kind"] == "road":
            wpx = 4.2 if r.get("named") else 3.0
            ax.plot(dense[:, 0], dense[:, 1], color="#fbf0cf", lw=lw(wpx + 3.2), alpha=.62, zorder=5.4, solid_capstyle="round")
            ax.plot(dense[:, 0], dense[:, 1], color="#5c3516", lw=lw(wpx), alpha=.95, zorder=5.5, ls=(0, (3.4, 2.2)) if not r.get("named") else (0, (5.2, 2.0)), solid_capstyle="butt")
        elif r["kind"] == "lift":
            ax.plot(dense[:, 0], dense[:, 1], color="#b78cff", lw=lw(12), alpha=.20, zorder=5.6, solid_capstyle="round")
            ax.plot(dense[:, 0], dense[:, 1], color="#7a3fd0", lw=lw(3.0), alpha=.95, zorder=5.7, solid_capstyle="round")
            ax.plot(dense[:, 0], dense[:, 1], color="#f6eaff", lw=lw(1.2), alpha=.9, zorder=5.75, ls=(0, (2.5, 3.0)))
    for r in L["roads"]:
        if r["kind"] != "bridge": continue
        dense, _ = R.smooth_path(r["pts"], 16); P0, P1 = dense[0], dense[-1]; dv = P1 - P0; ln_ = float(np.hypot(*dv)); nrm = np.array([-dv[1], dv[0]]) / ln_
        if REGION and (max(P0[0], P1[0]) < X0 - 5 or min(P0[0], P1[0]) > X1 + 5 or max(P0[1], P1[1]) < Y0 - 5 or min(P0[1], P1[1]) > Y1 + 5): continue
        chain = r["id"] == "tsepnoy_most_road"
        rail = "#3a3a44" if chain else "#5a3a1c"; plank = "#8a6a44" if chain else "#a98154"
        hw = (1.3 if chain else 1.0) * CPPK / PPK
        # настил
        ax.plot([P0[0], P1[0]], [P0[1], P1[1]], color=INK, lw=lw(2 * hw * PPK + 3.6), alpha=.9, zorder=5.6, solid_capstyle="butt")
        ax.plot([P0[0], P1[0]], [P0[1], P1[1]], color=plank, lw=lw(2 * hw * PPK + 0.2), zorder=5.7, solid_capstyle="butt")
        nt = max(4, int(ln_ / 1.8))
        for tt in np.linspace(0.02, 0.98, nt):
            c = P0 + dv * tt
            ax.plot([c[0] - nrm[0] * hw, c[0] + nrm[0] * hw], [c[1] - nrm[1] * hw, c[1] + nrm[1] * hw], color="#4a2f18", lw=lw(1.5), zorder=5.75, alpha=.8)
        for sgn in (-1, 1):
            ax.plot([P0[0] + sgn * nrm[0] * hw, P1[0] + sgn * nrm[0] * hw], [P0[1] + sgn * nrm[1] * hw, P1[1] + sgn * nrm[1] * hw], color=rail, lw=lw(2.2), zorder=5.8)
        for tt in (0, 1):
            c = P0 + dv * tt
            ax.add_patch(Circle((c[0], c[1]), (2.1 if chain else 1.5) * CPPK * LWS / PPK, fc="#d9c8a0", ec=INK, lw=lw(1.8), zorder=5.9))
    lc = pl["luch"]
    ax.add_patch(Circle((lc["x"], lc["y"]), 5.5, fc="#d9b8ff", ec="none", alpha=.30, zorder=5.5))
    if REGION: return fig, ax
    # маршруты (по воздуху на север, морем на юг)
    log("вектор: маршруты и значки …")
    for rt in L["routes"]:
        pts = [tuple(q) for q in rt["pts"]]
        pts = pts + [(pts[-1][0] + 2, 642)] if rt["kind"] == "air" else pts + [(pts[-1][0] + 12, -17)]
        d, _ = R.smooth_path(pts, 16); rt["_d"] = d
        ax.plot(d[:-6, 0], d[:-6, 1], color="#0b2f52", lw=lw(8), alpha=.45, zorder=5.55, solid_capstyle="round")
        ax.plot(d[:-6, 0], d[:-6, 1], color="#fff6dc", lw=lw(4), ls=(0, (5, 3.2)), alpha=.98, zorder=5.6)
        ax.add_patch(FancyArrowPatch(tuple(d[-10]), tuple(d[-1]), arrowstyle="-|>", mutation_scale=lw(60), color="#0b2f52", lw=lw(6), alpha=.5, zorder=5.62))
        ax.add_patch(FancyArrowPatch(tuple(d[-10]), tuple(d[-1]), arrowstyle="-|>", mutation_scale=lw(52), color="#fff6dc", lw=lw(3.4), zorder=5.7))
    da = [r for r in L["routes"] if r["kind"] == "air"][0]["_d"]; ds_ = [r for r in L["routes"] if r["kind"] == "sea"][0]["_d"]
    A0 = Art()
    ax_, ay_ = da[len(da) // 2 + 6]
    A0.poly([(ax_ + 7 * math.cos(a), ay_ + 2.9 * math.sin(a)) for a in np.linspace(0, 6.3, 28)], "#f1e2b8", INK, 1.9)
    A0.poly([(ax_ - 2.6, ay_ - 4.6), (ax_ + 2.6, ay_ - 4.6), (ax_ + 2.6, ay_ - 2.6), (ax_ - 2.6, ay_ - 2.6)], "#7a5430", INK, 1.5)
    A0.line([(ax_ - 3.2, ay_ - 2.2), (ax_ - 1.6, ay_ - 2.8)], 1.0, INK); A0.line([(ax_ + 3.2, ay_ - 2.2), (ax_ + 1.6, ay_ - 2.8)], 1.0, INK)
    A0.poly([(ax_ + 6.5, ay_ + 1.0), (ax_ + 9.2, ay_ + 2.6), (ax_ + 9.2, ay_ - 1.2)], "#b4492f", INK, 1.3)
    sx, sy = ds_[len(ds_) // 2 + 4]
    A0.poly([(sx - 5.5, sy), (sx + 5.5, sy), (sx + 3.2, sy - 2.4), (sx - 3.2, sy - 2.4)], "#8a5a30", INK, 1.6)
    A0.line([(sx, sy), (sx, sy + 8.5)], 1.6, INK)
    A0.poly([(sx, sy + .6), (sx + 4.6, sy + 1.4), (sx, sy + 7.6)], "#f8eed2", INK, 1.4)
    A0.poly([(sx - .4, sy + 1.1), (sx - 3.6, sy + 1.8), (sx - .4, sy + 6.0)], "#efdcae", INK, 1.3)
    for (shx, shy, sc_) in ((95, 540, .8), (562, 596, .7), (690, 462, .75), (470, 62, .8)):
        A0.poly([(shx - 4.4 * sc_, shy), (shx + 4.4 * sc_, shy), (shx + 2.6 * sc_, shy - 2.0 * sc_), (shx - 2.6 * sc_, shy - 2.0 * sc_)], "#8a5a30", INK, 1.4)
        A0.line([(shx, shy), (shx, shy + 7.0 * sc_)], 1.4, INK)
        A0.poly([(shx, shy + .5 * sc_), (shx + 3.8 * sc_, shy + 1.2 * sc_), (shx, shy + 6.3 * sc_)], "#f8eed2", INK, 1.2)
        A0.poly([(shx - .4 * sc_, shy + .9 * sc_), (shx - 3.0 * sc_, shy + 1.5 * sc_), (shx - .4 * sc_, shy + 5.0 * sc_)], "#efdcae", INK, 1.1)
    A0.flush(ax, 6.0)
    # значки мест
    shown = [p for p in L["places"] if R.show_in_country(p) and p["type"] != "область"]
    A2 = Art()
    for p in shown:
        if p["type"] in ("город", "малый город", "столица провинции", "узел подъёма", "храм", "маяк", "разлом") or is_prov_capital(p):
            cap = is_prov_capital(p)
            r_ = gsize(p) / PPK * (0.62 if cap else 0.60)
            ax.add_patch(Circle((p["x"], p["y"] + (0 if cap else 0.15 * r_)), r_, fc="#fbf2d6", ec="none", alpha=.50, zorder=7.0))
    for i, p in enumerate(sorted(shown, key=lambda q: -q["y"])):
        glyph(A2, p, gsize(p) / PPK, seed=i)
    A2.flush(ax, 8.0)
    for p in shown:
        if p.get("hanging"):
            ax.add_patch(Circle((p["x"], p["y"]), 2.4 + gsize(p) / PPK * .55, fc="none", ec="#14688f", lw=lw(2.0), ls=(0, (2, 2)), zorder=7.9))
    # подписи
    log("вектор: подписи …")
    def halo(col=HALO, w=9, a=.92): return [pe.withStroke(linewidth=lw(w), foreground=col, alpha=a)]
    for nm in Ly.names:
        r = nm["rect"]; cx, cy = km((r[0] + r[2]) / 2, (r[1] + r[3]) / 2)
        if nm["leader"]:
            (a, b) = nm["leader"]; ka = km(*a); kb = km(*b)
            ax.plot([ka[0], kb[0]], [ka[1], kb[1]], color=INK2, lw=lw(1.6), alpha=.85, zorder=8.9)
        t = ax.text(cx, cy, nm["text"], fontproperties=FP(nm["font"], nm["em"]), color=nm["color"], ha="center", va="center", zorder=10, linespacing=.95, multialignment="center")
        t.set_path_effects(halo(nm["halo"] or HALO, 10 if nm["kind"] != "place" or nm["em"] > 60 else 8.5))
    for pn in Ly.prov_names:
        r = pn["rect"]; cx, cy = km((r[0] + r[2]) / 2, (r[1] + r[3]) / 2)
        t = ax.text(cx, cy, pn["text"], fontproperties=FP(F_PROV, pn["em"]), color=pn["color"], ha="center", va="center", zorder=7.6, linespacing=.92, alpha=.96)
        t.set_path_effects([pe.withStroke(linewidth=lw(16), foreground="#fbf6e6", alpha=.94)])
    # подписи маршрутов
    def sea_label(txt, x, y, em, ha="right", font=F_BI):
        t = ax.text(x, y, txt, fontproperties=FP(font, em), color="#fff6dc", ha=ha, va="center", zorder=9, linespacing=1.0)
        t.set_path_effects([pe.withStroke(linewidth=lw(8), foreground="#0b2f52", alpha=.78)])
    sea_label("К Ульфгарду", 288, 600, 52); sea_label("(путь по воздуху)", 288, 586, 36, font=F_I)
    sea_label("К Союзу речных долин", 218, 18, 46); sea_label("(путь по морю)", 218, 5, 36, font=F_I)
    ornaments(ax, L)
    return fig, ax

# ------------------------------------------------------------------ орнаменты: рамка, картуш, роза ветров, шкала, легенда
def star4(ax, x, y, r, fc="#d4a436", ec=INK, z=22, lwp=1.2):
    pts = []
    for i in range(8):
        a = math.pi / 2 + i * math.pi / 4; rr = r if i % 2 == 0 else r * .28
        pts.append((x + rr * math.cos(a), y + rr * math.sin(a)))
    ax.add_patch(MPoly(pts, closed=True, fc=fc, ec=ec, lw=lw(lwp), zorder=z))

def ornaments(ax, L):
    fo, fi = FRAME_OUT, FRAME_IN
    def rk(x0, y0, x1, y1, **kw): return ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, **kw))
    rk(X0 + fo, Y0 + fo, X1 - fo, Y1 - fo, fc="none", ec=INK, lw=lw(5.0), zorder=20)
    rk(X0 + fi, Y0 + fi, X1 - fi, Y1 - fi, fc="none", ec=INK, lw=lw(3.0), zorder=20)
    rk(X0 + fi + 1.6, Y0 + fi + 1.6, X1 - fi - 1.6, Y1 - fi - 1.6, fc="none", ec="#c9a04a", lw=lw(1.6), zorder=20)
    seg = 10.0
    for i, xx in enumerate(np.arange(X0 + fo, X1 - fo, seg)):
        c = INK if i % 2 == 0 else "#c9a04a"
        rk(xx, Y0 + fo, min(xx + seg, X1 - fo), Y0 + fi, fc=c, ec="none", alpha=.9, zorder=19.5)
        rk(xx, Y1 - fi, min(xx + seg, X1 - fo), Y1 - fo, fc=c, ec="none", alpha=.9, zorder=19.5)
    for i, yy in enumerate(np.arange(Y0 + fo, Y1 - fo, seg)):
        c = INK if i % 2 == 0 else "#c9a04a"
        rk(X0 + fo, yy, X0 + fi, min(yy + seg, Y1 - fo), fc=c, ec="none", alpha=.9, zorder=19.5)
        rk(X1 - fi, yy, X1 - fo, min(yy + seg, Y1 - fo), fc=c, ec="none", alpha=.9, zorder=19.5)
    for (cx, cy) in ((X0 + 10.5, Y0 + 10.5), (X1 - 10.5, Y0 + 10.5), (X0 + 10.5, Y1 - 10.5), (X1 - 10.5, Y1 - 10.5)):
        ax.add_patch(Circle((cx, cy), 6.4, fc="#f3e4bd", ec=INK, lw=lw(3), zorder=21)); star4(ax, cx, cy, 5.0, z=22)
    fig = ax.figure; rend = fig.canvas.get_renderer()
    # ---- картуш
    x0, x1, y0, y1 = 396, 762, 603, 663
    ym = (y0 + y1) / 2
    for side in (-1, 1):
        ex = x0 if side < 0 else x1
        tail = [(ex - side * 8, y0 + 3), (ex + side * 22, y0 + 3), (ex + side * 14, ym - 4), (ex + side * 22, y1 - 11), (ex - side * 8, y1 - 11)]
        ax.add_patch(MPoly([(a + 0.8, b - 1.0) for a, b in tail], closed=True, fc="#1a1208", ec="none", alpha=.3, zorder=19.8))
        ax.add_patch(MPoly(tail, closed=True, fc="#d6b06a", ec=INK, lw=lw(3), zorder=20))
        ax.plot([tail[0][0], tail[1][0]], [tail[0][1] - 3, tail[1][1] - 3], color="#8a5a2a", lw=lw(1.4), zorder=20.1)
    ax.add_patch(FancyBboxPatch((x0 + .8, y0 - 1.0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=3", fc="#1a1208", ec="none", alpha=.3, zorder=20.2))
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=3", fc="#f7ebc9", ec=INK, lw=lw(4), zorder=20.5))
    ax.add_patch(FancyBboxPatch((x0 + 3, y0 + 3), x1 - x0 - 6, y1 - y0 - 6, boxstyle="round,pad=0,rounding_size=2", fc="none", ec="#8a5a2a", lw=lw(1.8), zorder=20.6))
    for (a, b) in ((x0 + 3, y0 + 3), (x1 - 3, y0 + 3), (x0 + 3, y1 - 3), (x1 - 3, y1 - 3)):
        star4(ax, a, b, 3.6, z=20.8, lwp=1.0)
    ttl = spaced("ИМПЕРИЯ ЗВЁЗДНОЙ ПЫЛИ", HAIR * 2)
    tsz = 130
    while tsz > 50:
        tw, _ = measure(ttl, F_TITLE, tsz)
        if tw < (x1 - x0 - 46) * PPK: break
        tsz -= 4
    t = ax.text((x0 + x1) / 2, ym + 8.2, ttl, fontproperties=FP(F_TITLE, tsz), color="#2a1608", ha="center", va="center", zorder=21)
    t.set_path_effects([pe.withStroke(linewidth=lw(2.2), foreground="#fff7e0", alpha=.6)])
    ax.plot([x0 + 70, x1 - 70], [ym - 2.6, ym - 2.6], color="#8a5a2a", lw=lw(1.5), zorder=21)
    star4(ax, (x0 + x1) / 2, ym - 2.6, 3.0, z=21.5, lwp=1.0)
    ax.text((x0 + x1) / 2, ym - 10.0, "черновик кампании, не канон", fontproperties=FP(F_I, 50), color="#4a2c14", ha="center", va="center", zorder=21)
    # ---- роза ветров
    cx, cy, r0 = 840.0, 609.0, 37.0
    ax.add_patch(Circle((cx + .9, cy - 1.1), r0 + 3, fc="#1a1208", ec="none", alpha=.3, zorder=19.8))
    ax.add_patch(Circle((cx, cy), r0 + 3, fc="#f6e9c4", ec=INK, lw=lw(3.4), zorder=20.5))
    ax.add_patch(Circle((cx, cy), r0 - 0.5, fc="#efdcaa", ec="#8a5a2a", lw=lw(1.4), zorder=20.6))
    ax.add_patch(Circle((cx, cy), r0 - 5.5, fc="#f8efd4", ec=INK, lw=lw(1.2), zorder=20.7))
    for k_ in range(64):
        a = math.radians(k_ * 5.625); ln = 3.8 if k_ % 8 == 0 else (2.6 if k_ % 4 == 0 else 1.5)
        ax.plot([cx + (r0 - 0.5 - ln) * math.sin(a), cx + (r0 - 0.5) * math.sin(a)], [cy + (r0 - 0.5 - ln) * math.cos(a), cy + (r0 - .5) * math.cos(a)], color=INK, lw=lw(1.2 if k_ % 4 else 2.0), zorder=20.8)
    def point(a_deg, length, half, dark_c, light_c):
        a = math.radians(a_deg); tip = (cx + length * math.sin(a), cy + length * math.cos(a))
        bl = (cx + half * math.sin(a - math.pi / 2), cy + half * math.cos(a - math.pi / 2)); br = (cx + half * math.sin(a + math.pi / 2), cy + half * math.cos(a + math.pi / 2))
        ax.add_patch(MPoly([(cx, cy), tip, bl], closed=True, fc=dark_c, ec=INK, lw=lw(1.1), zorder=21.0))
        ax.add_patch(MPoly([(cx, cy), tip, br], closed=True, fc=light_c, ec=INK, lw=lw(1.1), zorder=21.0))
    for k_ in range(16):
        if k_ % 2 == 1: point(k_ * 22.5, 20.0, 2.4, "#6a4a2a", "#e6cf9a")
    for k_ in range(4): point(k_ * 90 + 45, 25.0, 3.8, "#4a2e14", "#ecd9a6")
    for k_, (dk, lt) in enumerate((("#7a1d1d", "#e0745a"), ("#3a2410", "#efdcaa"), ("#3a2410", "#efdcaa"), ("#3a2410", "#efdcaa"))):
        point(k_ * 90, 31.0, 4.8, dk, lt)
    ax.add_patch(Circle((cx, cy), 3.0, fc="#f6e2a0", ec=INK, lw=lw(1.6), zorder=21.5))
    for txt, dx, dy in (("С", 0, r0 + 9.2), ("В", r0 + 9.0, 0), ("Ю", 0, -r0 - 9.2), ("З", -r0 - 9.0, 0)):
        tt = ax.text(cx + dx, cy + dy, txt, fontproperties=FP(F_TITLE, 46), color="#2a1608", ha="center", va="center", zorder=22)
        tt.set_path_effects([pe.withStroke(linewidth=lw(5), foreground=HALO, alpha=.85)])
    # ---- шкала 0–800 км и дни пешком
    ax.add_patch(FancyBboxPatch((-13.0 + .8, -57.0 - 1.0), 837.0, 33.0, boxstyle="round,pad=0,rounding_size=2.5", fc="#1a1208", ec="none", alpha=.28, zorder=20.2))
    ax.add_patch(FancyBboxPatch((-13.0, -57.0), 837.0, 33.0, boxstyle="round,pad=0,rounding_size=2.5", fc="#f7ebc9", ec=INK, lw=lw(3.2), zorder=20.4))
    ax.add_patch(FancyBboxPatch((-10.6, -54.6), 832.2, 28.2, boxstyle="round,pad=0,rounding_size=1.6", fc="none", ec="#8a5a2a", lw=lw(1.2), zorder=20.45))
    by = -41.5
    for i in range(8):
        ax.add_patch(Rectangle((i * 100, by - 1.2), 100, 3.6, fc=INK if i % 2 == 0 else "#f8efd4", ec=INK, lw=lw(2.0), zorder=20.6))
        for j in range(1, 10):
            ax.plot([i * 100 + j * 10] * 2, [by + 2.4, by + 3.8 if j == 5 else by + 3.2], color=INK, lw=lw(1.0), zorder=20.7)
    for i in range(9):
        ax.text(i * 100, by + 8.4, f"{i * 100}", fontproperties=FP(F_B, 34), color="#24130a", ha="center", va="center", zorder=21)
        ax.plot([i * 100] * 2, [by - 1.4, by + 4.4], color=INK, lw=lw(2.0), zorder=20.8)
    ax.text(818, by + 8.4, "км", fontproperties=FP(F_B, 34), color="#24130a", ha="center", va="center", zorder=21)
    for i, lab_ in enumerate(("0", "5 дн.", "10 дн.", "15 дн.", "20 дн.")):
        ax.text(i * 200, by - 8.6, lab_, fontproperties=FP(F_BI, 32), color="#4a2c14", ha="center", va="center", zorder=21)
    ax.text(100, by - 8.6, "пешком, 40 км в день", fontproperties=FP(F_I, 30), color="#4a2c14", ha="center", va="center", zorder=21)
    # ---- легенда
    lx0, lx1, ly0, ly1 = 779, 891, 32, 194
    ax.add_patch(FancyBboxPatch((lx0 + .8, ly0 - 1.0), lx1 - lx0, ly1 - ly0, boxstyle="round,pad=0,rounding_size=2.5", fc="#1a1208", ec="none", alpha=.28, zorder=20.2))
    ax.add_patch(FancyBboxPatch((lx0, ly0), lx1 - lx0, ly1 - ly0, boxstyle="round,pad=0,rounding_size=2.5", fc="#f7ebc9", ec=INK, lw=lw(3.2), zorder=20.5, alpha=.97))
    ax.add_patch(FancyBboxPatch((lx0 + 2.4, ly0 + 2.4), lx1 - lx0 - 4.8, ly1 - ly0 - 4.8, boxstyle="round,pad=0,rounding_size=1.6", fc="none", ec="#8a5a2a", lw=lw(1.3), zorder=20.6))
    ax.text((lx0 + lx1) / 2, ly1 - 9.5, "Условные знаки", fontproperties=FP(F_TITLE, 44), color="#2a1608", ha="center", va="center", zorder=21)
    ax.plot([lx0 + 12, lx1 - 12], [ly1 - 18.0, ly1 - 18.0], color="#8a5a2a", lw=lw(1.3), zorder=21)
    A = Art(); ent = [("столица провинции", "Столица", 54), ("город", "Город", 40), ("малый город", "Малый город", 32), ("деревня", "Деревня", 17),
                      ("руины", "Руины", 26), ("висячее/высотное", "Висячее место", 24), ("узел подъёма", "Узел подъёма", 28)]
    yy = ly1 - 27.5; step = 11.2
    for i, (t_, label, u) in enumerate(ent):
        y = yy - i * step
        glyph(A, {"x": lx0 + 12, "y": y - 1.0, "type": t_}, u / PPK, seed=i + 2)
        ax.text(lx0 + 22, y, label, fontproperties=FP(F_R, 33), color="#24130a", ha="left", va="center", zorder=21)
    A.flush(ax, 21.0)
    y = yy - len(ent) * step
    ax.plot([lx0 + 5.5, lx0 + 18.5], [y, y], color="#fbf0cf", lw=lw(6.2), alpha=.8, zorder=20.9); ax.plot([lx0 + 5.5, lx0 + 18.5], [y, y], color="#5c3516", lw=lw(3.0), ls=(0, (3.4, 2.2)), zorder=21)
    ax.text(lx0 + 22, y, "Дорога", fontproperties=FP(F_R, 33), color="#24130a", ha="left", va="center", zorder=21)
    y -= step
    ax.plot([lx0 + 5.5, lx0 + 18.5], [y, y], color=INK, lw=lw(8.4), zorder=20.9); ax.plot([lx0 + 5.5, lx0 + 18.5], [y, y], color="#a98154", lw=lw(5.6), zorder=21)
    for xx in np.linspace(lx0 + 7, lx0 + 17.5, 5): ax.plot([xx, xx], [y - 1.1, y + 1.1], color="#4a2f18", lw=lw(1.4), zorder=21.1)
    ax.text(lx0 + 22, y, "Мост", fontproperties=FP(F_R, 33), color="#24130a", ha="left", va="center", zorder=21)
    y -= step
    ax.plot([lx0 + 5.5, lx0 + 18.5], [y, y], color="#b78cff", lw=lw(11), alpha=.25, zorder=20.9); ax.plot([lx0 + 5.5, lx0 + 18.5], [y, y], color="#7a3fd0", lw=lw(3.0), zorder=21)
    ax.text(lx0 + 22, y, "Луч-подъёмник", fontproperties=FP(F_R, 33), color="#24130a", ha="left", va="center", zorder=21)
    y -= step
    ax.plot([lx0 + 5.5, lx0 + 18.5], [y, y], color="#d9f3f6", lw=lw(9.2), zorder=20.9)
    ax.plot([lx0 + 5.5, lx0 + 18.5], [y, y], color="#3e88a4", lw=lw(6.0), zorder=21)
    ax.plot([lx0 + 5.5, lx0 + 18.5], [y, y], color="#163e58", lw=lw(2.2), zorder=21.1)
    ax.text(lx0 + 22, y, "Река", fontproperties=FP(F_R, 33), color="#24130a", ha="left", va="center", zorder=21)
    y -= step
    ax.add_patch(Rectangle((lx0 + 5.5, y - 1.6), 13, 3.2, fc="#9a8468", ec=INK, lw=lw(1.6), zorder=21))
    for xx in np.linspace(lx0 + 6.6, lx0 + 17.6, 9): ax.plot([xx, xx], [y - 1.5, y + 1.5], color="#4a3826", lw=lw(1.3), zorder=21.1)
    ax.text(lx0 + 22, y, "Обрыв плато", fontproperties=FP(F_R, 33), color="#24130a", ha="left", va="center", zorder=21)

# ------------------------------------------------------------------ main
def main_country():
    L = R.load()
    provs = L["_prov"]
    land = unary_union([p["_geom"] for p in L["provinces"]])
    geo = dict(land=land, plateau=L["_plateau"], provs=provs)
    log(f"полотно {W}x{H}px, {PPK} px/км")
    Ly = plan_labels(L)
    log(f"подписи: {len(Ly.names)} объектов + {len(Ly.prov_names)} провинций; не поместились: {Ly.skipped}")
    rivers = build_rivers(L, Ly, geo)
    Ly.rivers = rivers
    for path in rivers["all_paths"]:
        Ly.lines_px.append(path)
    dk = keepout_dist(Ly)
    bg, mount4, moff, fade4 = build_raster(L, Ly, geo, dk)
    M = Maps(L, geo, dk["all"], mount4, moff, fade4)
    decorate(bg, L, geo, Ly, M)
    del M
    fig, ax = draw_vector(L, geo, Ly, bg)
    del bg
    out = os.path.join(HERE, "country-art.png")
    log("сохранение …")
    fig.savefig(out, dpi=DPI)
    plt.close("all")
    im = Image.open(out).convert("RGB"); print(" size", im.size)
    pv = im.resize((1600, int(round(1600 * im.size[1] / im.size[0]))), Image.LANCZOS)
    pv.save(os.path.join(HERE, "country-art-preview.jpg"), quality=92)
    log(f"готово: {out}")



# =====================================================================================================
#                                      РЕГИОНЫ: приближение той же карты
# =====================================================================================================
import pickle, argparse, subprocess
OUTDIR = os.path.join(HERE, "regions-art")
PSC = 0.4                       # масштаб превью (px превью / px полотна) — выставляется для региона
NEIGH_KINDS = ("столица провинции", "город")
PLATEAU_IDS = ("fort", "verf", "kuz", "hor")
ICON_R["квартал"] = 11
INNER_IDS = {"hram_tikhoy", "gorn", "shpil"}      # luch больше не внутригородская: с 05.12.2026 (вариант C) отдельная подписанная точка у обрыва   # внутригородское: на картах регионов не подписывается
MARKER_IDS = {"gorn", "shpil"}              # узлы подъёма под городами — малая метка без подписи
SOFTK = {"деревня": 0.78, "место": 0.8, "постоялый двор": 0.85, "руины": 0.88}
GSIZE["квартал"] = 22
DAT = {"Звёздный Причал": "Звёздному Причалу", "Небесный Форт": "Небесному Форту", "Верхний Причал": "Верхнему Причалу",
       "Цепной мост": "Цепному мосту", "Эфирные Копи": "Эфирным Копям", "Кузня Оболочек": "Кузне Оболочек", "Хор Разума": "Хору Разума",
       "Садовый Венец": "Садовому Венцу", "Снежный Перевал": "Снежному Перевалу", "Последний Приют": "Последнему Приюту",
       "Город Печатников": "Городу Печатников", "Архивариум": "Архивариуму", "Безмолвный Город": "Безмолвному Городу",
       "Верфь Эфира": "Верфи Эфира", "Канатный Посад": "Канатному Посаду", "Дозор Раны": "Дозору Раны", "Мост-Застава": "Мосту-Заставе",
       "Дознание": "Дознанию", "Лагерь Ничьих": "Лагерю Ничьих", "Лучевая Станция": "Лучевой Станции"}

_glyph_base = glyph
def glyph(A, p, u, seed=0):
    if p["type"] == "квартал":
        x, y = p["x"], p["y"]
        A.poly([(x - .42 * u, y - .30 * u), (x + .42 * u, y - .30 * u), (x + .42 * u, y + .20 * u), (x - .42 * u, y + .20 * u)], "#efe0b8", INK, 1.5)
        A.poly([(x - .52 * u, y + .20 * u), (x + .52 * u, y + .20 * u), (x, y + .60 * u)], "#9a4a30", INK, 1.4)
        A.poly([(x - .08 * u, y - .30 * u), (x + .08 * u, y - .30 * u), (x + .08 * u, y - .06 * u), (x - .08 * u, y - .06 * u)], "#5a3a22", "none", 0, sh=False)
    else:
        _glyph_base(A, p, u, seed)

# ---------------------------------------------------------------- кадр региона
def frame_km(L, pid):
    g = L["_prov"][pid]["_geom"]; bx0, by0, bx1, by1 = g.bounds
    for q in L["places"]:
        if q["province"] == pid: bx0, by0, bx1, by1 = min(bx0, q["x"] - 4), min(by0, q["y"] - 4), max(bx1, q["x"] + 4), max(by1, q["y"] + 4)
    m = 0.10 * max(bx1 - bx0, by1 - by0) + 6          # как в схематичных вырезках regions/
    return bx0 - m, by0 - m, bx1 + m, by1 + m

def set_region(L, pid):
    global X0, X1, Y0, Y1, PPK, W, H, Z, LWS, SZ, ICS, FRAME_IN, FRAME_OUT, FRAME_RECT, REGION, FOCUS, SH_OFF
    f = frame_km(L, pid)
    w, h = f[2] - f[0], f[3] - f[1]
    PPK = min(4100.0 / w, 3750.0 / h)
    X0, Y0, X1, Y1 = f
    W, H = int(round(w * PPK)), int(round(h * PPK))
    Z = PPK / CPPK; LWS = Z ** 0.5; SZ = Z ** 0.45; ICS = Z ** 0.68
    FRAME_IN = FRAME_OUT = 0.0
    FRAME_RECT = (14.0, 14.0, W - 14.0, H - 14.0)
    RESERVED_KM.clear()
    REGION = True; FOCUS = pid
    SH_OFF = (2.3 * ICS / PPK, -3.1 * ICS / PPK)

def band_dims(Wm, Hm, n_leg):
    M0 = 70
    TB = max(300, int(0.072 * max(Wm, Hm)))
    wide = Wm >= 3800
    row1 = 470
    PW = 860
    if wide:
        return dict(M0=M0, TB=TB, BB=row1, wide=True, side=False, row1=row1, leg_h=0, PW=0, TW=Wm + 2 * M0, TH=Hm + TB + row1 + 2 * M0)
    return dict(M0=M0, TB=TB, BB=0, wide=False, side=True, row1=0, leg_h=0, PW=PW, TW=Wm + 2 * M0 + PW, TH=Hm + TB + 2 * M0)

# ---------------------------------------------------------------- раскладка подписей региона
LABSPEC = {   # тип: (font, em на превью 1600 px, цвет)
    "столица провинции": (F_B, 40, "#24130a"), "город": (F_B, 26, "#24130a"), "малый город": (F_B, 22, "#33200f"),
    "деревня": (F_B, 18.5, "#2a1a0c"), "руины": (F_BI, 18.5, "#5a3414"), "висячее/высотное": (F_BI, 18.5, "#0f4c6a"),
    "узел подъёма": (F_BI, 18.5, "#7a4300"), "храм": (F_BI, 19, "#47267a"), "квартал": (F_BI, 17, "#5a3414"),
    "постоялый двор": (F_B, 18.5, "#2a1a0c"), "маяк": (F_BI, 19, "#2b2b2b"), "место": (F_BI, 18.5, "#2a1a0c"),
    "разлом": (F_BI, 34, "#5a0f55"),
}
NEIGH_COL = "#5c4b3b"
def E(pv): return pv / PSC

def labspec_for(p):
    if is_imperial(p):
        return (F_B, 46, "#24130a")
    if is_prov_capital(p):
        return (F_B, 40, "#24130a")
    return LABSPEC[p["type"]]

def make_variants(text, path, em):
    v = [(text, *measure(text, path, em))]
    if " " in text and len(text) > 9:
        w_ = R.wrap(text, max(6, len(text) // 2 + 1))
        if "\n" in w_: v.append((w_, *measure(w_, path, em, 0.95)))
        ws = text.split(" ")
        if len(ws) >= 3:
            for k_ in (1, 2):
                w2 = " ".join(ws[:k_]) + "\n" + " ".join(ws[k_:])
                if w2 != w_ and all(w2 != x[0] for x in v): v.append((w2, *measure(w2, path, em, 0.95)))
    return v

def region_gaps(): return tuple(g * SZ for g in (3, 10, 20, 34, 52, 76, 106, 140))


# ---------------------------------------------------------------- порт Звёздного Причала (вариант C): набережная и пирсы у моря

# ------------------------------------------------------------------ адаптивные иконки региона (без правки layout.json)
ICON_ADJ = {}
ICON_MIN = {"imp": 0.80, "cap": 0.78, "город": 0.62, "малый город": 0.62}

def icon_pri(p, kind):
    if is_imperial(p): return 0 if kind != "neigh" else 1
    if is_prov_capital(p): return 1 if kind != "neigh" else 2
    base = {"город": 2, "малый город": 3, "узел подъёма": 3, "храм": 4, "маяк": 4}.get(p["type"], 5)
    return base + (1 if kind == "neigh" else 0)

def icon_floor(p):
    if is_imperial(p): return ICON_MIN["imp"]
    if is_prov_capital(p): return ICON_MIN["cap"]
    return ICON_MIN.get(p["type"], 0.62)

def icon_k(p, kind):
    if kind == "marker": return 0.55
    if kind == "neigh": return 0.92 if is_prov_capital(p) else 0.80
    return 1.0

def icon_u(p, kind):
    return gsize(p) * ICS * icon_k(p, kind) * SOFTK.get(p["type"], 1.0) / PPK

def region_entries(focus, neigh, markers):
    out = []
    for kind, lst in (("focus", focus), ("neigh", neigh), ("marker", markers)):
        for p in lst:
            hr = (2.4 * CPPK + gsize(p) * ICS * .55) if (kind == "focus" and p.get("hanging")) else None
            out.append(dict(id=p["id"], name=p["name"], p=p, u=icon_u(p, kind), kind=kind, pri=icon_pri(p, kind), floor=icon_floor(p), hanging_r=hr))
    return out

def compute_icon_adj(focus, neigh, markers, fixed=()):
    ICON_ADJ.clear()
    ents = region_entries(focus, neigh, markers)
    OC.resolve_icons(ents, glyph, Art, px, fixed_obstacles=fixed, frame_rect=FRAME_RECT)
    for e in ents:
        ICON_ADJ[e["id"]] = dict(scale=e["scale"], dx=e["dx"], dy=e["dy"], geom=e["geom"], kind=e["kind"])
    return ents

def ipos(p):
    a = ICON_ADJ.get(p["id"])
    return (p["x"] + a["dx"], p["y"] + a["dy"]) if a else (p["x"], p["y"])

def iscale(p):
    a = ICON_ADJ.get(p["id"]); return a["scale"] if a else 1.0

def iradius_xy(p):
    a = ICON_ADJ.get(p["id"])
    c = px(*ipos(p))
    if not a: r = icon_r(p) * ICS; return (r, r)
    b = a["geom"].bounds
    return (max(c[0] - b[0], b[2] - c[0]) + 2, max(c[1] - b[1], b[3] - c[1]) + 2)

def port_geom(L, geo):
    pl = L["_pl"]; c = pl["prichal"]; city = Point(c["x"], c["y"])
    bd = geo["land"].boundary
    q = bd.interpolate(bd.project(city))
    sd = np.array([q.x - c["x"], q.y - c["y"]]); sd = sd / (np.hypot(*sd) + 1e-9)       # к морю
    tg = np.array([-sd[1], sd[0]])
    # знак касательной — на север (y вверх)
    if tg[1] < 0: tg = -tg
    # локальное направление берега
    a = bd.interpolate(bd.project(q) - 3.0); b = bd.interpolate(bd.project(q) + 3.0)
    cd = np.array([b.x - a.x, b.y - a.y]); cd = cd / (np.hypot(*cd) + 1e-9)
    if cd[1] < 0: cd = -cd
    nrm = np.array([-cd[1], cd[0]])
    if np.dot(nrm, sd) < 0: nrm = -nrm              # нормаль «в море»
    return dict(q=np.array([q.x, q.y]), tg=cd, sd=nrm, bd=bd)

PORT_OFFS = (-16.0, -12.0, -8.0, 8.0, 12.0, 16.0)
PORT_LENS = (8.0, 11.0, 9.0, 9.5, 12.0, 8.0)
PORT_BOATS = ((-14.0, 4.0, 1.6), (-10.0, 5.2, 1.8), (10.0, 5.0, 1.7), (14.0, 4.6, 1.6), (-4.0, 12.0, 1.7), (5.0, 13.5, 1.8), (-12.5, 15.0, 1.5))

def _boat_shapes(c_, tg, sd, sc):
    L_, H_ = 2.2 * sc, 0.75 * sc
    hull = [c_ + tg * L_ * 0.5 + sd * H_ * 0.3, c_ + tg * L_ * 0.38 - sd * H_, c_ - tg * L_ * 0.38 - sd * H_, c_ - tg * L_ * 0.5 + sd * H_ * 0.3]
    mast = c_ + sd * 0.1
    top = mast + sd * 3.0 * sc
    sail = [mast + sd * 0.3 + tg * 0.1, top - sd * 0.1 + tg * 0.1, mast + sd * 0.3 + tg * 1.5 * sc]
    return hull, mast, top, sail

def _pier_poly(bd, s0, o, ln_, tg, sd):
    b = bd.interpolate(s0 + o); b0 = np.array([b.x, b.y]); w = 0.85
    p0 = b0 - sd * 0.5; p1 = b0 + sd * ln_
    return [p0 + tg * w, p1 + tg * w, p1 - tg * w, p0 - tg * w], p0, p1, w

def _pier_geom_px(bd, s0, o, ln_, tg, sd):
    poly = _pier_poly(bd, s0, o, ln_, tg, sd)[0]
    return Polygon([px(*q) for q in poly]).buffer(2.0)

def _boat_geom_px(bd, s0, o, d_, sc, tg, sd):
    b = bd.interpolate(s0 + o); c_ = np.array([b.x, b.y]) + sd * d_
    hull, mast, top, sail = _boat_shapes(c_, tg, sd, sc)
    gs = [Polygon([px(*q) for q in hull]).buffer(2.0), Polygon([px(*q) for q in sail]).buffer(2.0),
          LineString([px(*mast), px(*top)]).buffer(2.0)]
    return unary_union(gs)

def port_plan(L, geo, avoid=None):
    """Пирсы и лодки порта; смещаются вдоль берега, если задевают значок города (avoid, px)."""
    g = port_geom(L, geo); q, tg, sd, bd = g["q"], g["tg"], g["sd"], g["bd"]
    s0 = bd.project(Point(*q))
    av = avoid.buffer(4.0) if avoid is not None else None
    piers = []; taken = []
    for o, ln_ in sorted(zip(PORT_OFFS, PORT_LENS), key=lambda t: abs(t[0])):
        sg = 1 if o > 0 else -1; oo = o
        for _ in range(60):
            ok = (av is None or not _pier_geom_px(bd, s0, oo, ln_, tg, sd).intersects(av)) and all(abs(oo - t) >= 3.2 for t in taken)
            if ok: break
            oo += sg * 0.4
        piers.append((oo, ln_)); taken.append(oo)
    boats = []
    for (o, d_, sc) in PORT_BOATS:
        sg = 1 if o > 0 else -1; oo = o
        for _ in range(60):
            ok = av is None or not _boat_geom_px(bd, s0, oo, d_, sc, tg, sd).intersects(av)
            if ok:
                for (po, pl_) in piers:
                    if _pier_geom_px(bd, s0, po, pl_, tg, sd).intersects(_boat_geom_px(bd, s0, oo, d_, sc, tg, sd)): ok = False; break
            if ok: break
            oo += sg * 0.4
        boats.append((oo, d_, sc))
    ext = max([abs(o) for o, _ in piers] + [abs(o) for o, _, _ in boats]) + 3.0
    return dict(piers=piers, boats=boats, s0=s0, ext=max(17.0, ext), g=g)

def port_obstacles(L, geo, plan):
    g = plan["g"]; tg, sd, bd = g["tg"], g["sd"], g["bd"]; s0 = plan["s0"]
    out = []
    for i, (o, ln_) in enumerate(plan["piers"]):
        out.append((f"пирс {i + 1}", _pier_geom_px(bd, s0, o, ln_, tg, sd)))
    for i, (o, d_, sc) in enumerate(plan["boats"]):
        out.append((f"лодка {i + 1}", _boat_geom_px(bd, s0, o, d_, sc, tg, sd)))
    return out

def port_rect_px(L, geo, plan=None):
    g = port_geom(L, geo); q, tg, sd = g["q"], g["tg"], g["sd"]
    e = plan["ext"] + 2 if plan else 19
    pts = [q + tg * s + sd * d for s in (-e, e) for d in (-1.0, 16.5)]
    xs = [px(*p)[0] for p in pts]; ys = [px(*p)[1] for p in pts]
    return (min(xs), min(ys), max(xs), max(ys))

def draw_port(ax, L, geo, plan=None):
    if plan is None: plan = port_plan(L, geo)
    g = plan["g"]; q, tg, sd, bd = g["q"], g["tg"], g["sd"], g["bd"]
    s0 = plan["s0"]; ext = plan["ext"]
    # каменная набережная вдоль берега
    seg = [bd.interpolate(s0 + s) for s in np.linspace(-ext, ext, 70)]
    xs = [p.x for p in seg]; ys = [p.y for p in seg]
    ax.plot(xs, ys, color="#2b1f14", lw=lwp(11), alpha=.95, zorder=6.1, solid_capstyle="butt")
    ax.plot(xs, ys, color="#b9ad98", lw=lwp(7.5), zorder=6.15, solid_capstyle="butt")
    ax.plot(xs, ys, color="#8c8171", lw=lwp(1.4), zorder=6.16, ls=(0, (3, 2.2)))
    # пирсы
    for o, ln_ in plan["piers"]:
        poly, p0, p1, w = _pier_poly(bd, s0, o, ln_, tg, sd)
        ax.add_patch(MPoly(poly, closed=True, fc="#8a6038", ec="#2b1f14", lw=lwp(2.4), zorder=6.2, joinstyle="round"))
        for k_ in np.linspace(0.15, 0.95, int(ln_ * 1.6)):
            c_ = p0 + (p1 - p0) * k_
            ax.plot([(c_ + tg * w)[0], (c_ - tg * w)[0]], [(c_ + tg * w)[1], (c_ - tg * w)[1]], color="#4a2f18", lw=lwp(1.0), zorder=6.25, alpha=.75)
        for sg in (-1, 1):
            for k_ in (0.35, 0.7, 1.0):
                c_ = p0 + (p1 - p0) * k_ + tg * sg * (w + 0.25)
                ax.add_patch(Circle((c_[0], c_[1]), 0.22, fc="#3b2a1a", ec="none", zorder=6.26))
    # парусники у пирсов
    for (o, d_, sc) in plan["boats"]:
        b = bd.interpolate(s0 + o); c_ = np.array([b.x, b.y]) + sd * d_
        hull, mast, top, sail = _boat_shapes(c_, tg, sd, sc)
        L_ = 2.2 * sc
        ax.add_patch(MPoly(hull, closed=True, fc="#7a4a26", ec="#2b1f14", lw=lwp(2.0), zorder=6.3, joinstyle="round"))
        ax.plot([mast[0], top[0]], [mast[1], top[1]], color="#2b1f14", lw=lwp(1.8), zorder=6.32)
        ax.add_patch(MPoly(sail, closed=True, fc="#f6ecce", ec="#2b1f14", lw=lwp(1.6), zorder=6.31, joinstyle="round"))
        w1 = c_ - tg * L_ * 0.6
        ax.plot([w1[0], (w1 - tg * 2.2)[0]], [w1[1], (w1 - tg * 2.2)[1]], color="#ffffff", lw=lwp(1.8), alpha=.6, zorder=6.05)

def plan_region(L, pid, geo):
    Ly = Layout(L)
    Ly.prov_names = []; Ly.names = []; Ly.skipped = []; Ly.overlapped = []; Ly.arrows = []; Ly.exit_icons = []
    pl = L["_pl"]
    inx = lambda p, m=3: X0 + m <= p["x"] <= X1 - m and Y0 + m <= p["y"] <= Y1 - m
    focus = [p for p in L["places"] if p["province"] == pid and p["type"] not in ("область", "квартал") and p["id"] not in INNER_IDS]
    Ly.markers = [p for p in L["places"] if p["province"] == pid and p["id"] in MARKER_IDS]
    neigh = [p for p in L["places"] if p["province"] != pid and p["type"] in NEIGH_KINDS and not p.get("region_only") and inx(p)]
    Ly.focus, Ly.neigh = focus, neigh
    def icr(p, nb=False):
        return iradius_xy(p)
    ex0 = region_exits(L, pid)
    arrow_fixed = []
    for e_ in ex0:
        c_ = px(*e_["cp"]); d_ = np.array([e_["dir"][0], -e_["dir"][1]]); m_ = np.array(c_) - d_ * 26 * SZ
        arrow_fixed.append(("стрелка выхода", box(m_[0] - 34 * SZ, m_[1] - 34 * SZ, m_[0] + 34 * SZ, m_[1] + 34 * SZ), None))
    compute_icon_adj(focus, neigh, Ly.markers, arrow_fixed)
    Ly.port = None
    if pid == "pr":
        Ly.port = port_plan(L, geo, ICON_ADJ["prichal"]["geom"])
        fixed = [(n_, g_, "prichal") for n_, g_ in port_obstacles(L, geo, Ly.port)] + arrow_fixed
        compute_icon_adj(focus, neigh, Ly.markers, fixed)
        Ly.port = port_plan(L, geo, ICON_ADJ["prichal"]["geom"])
    for p in focus + neigh + Ly.markers:
        b = ICON_ADJ[p["id"]]["geom"].bounds; pad = 3
        rect = (b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad)
        Ly.rects.append(rect); Ly.icon_rects.append(rect); Ly.icon_geoms.append(ICON_ADJ[p["id"]]["geom"])
    if pid == "pr":
        Ly.rects.append(port_rect_px(L, geo, Ly.port))       # пирсы и набережная — не под подписи
    names = Ly.names; G_ = region_gaps()
    def put(text, path, em, col, anchor, ricon, kind="place", muted=False, halo=None, wrap_ok=True, rot=0.0):
        variants = make_variants(text, path, em) if wrap_ok else [(text, *measure(text, path, em))]
        cx, cy = anchor
        res = Ly.place(cx, cy, ricon, variants, gaps=G_, strict=True, max_ov=0)
        if res is None:
            res = Ly.place(cx, cy, ricon, variants, gaps=G_ + (190 * SZ, 260 * SZ), strict=False)
            if res is not None: Ly.overlapped.append(text)
        if res is None: Ly.skipped.append(text); return False
        vi, r, lead = res
        names.append(dict(text=variants[vi][0], font=path, em=em, color=col, rect=r, leader=lead, kind=kind, halo=halo, muted=muted, rot=rot))
        return True
    def lab(p, muted=False):
        font, pv, col = labspec_for(p)
        if muted:
            font, col = F_B, NEIGH_COL
            pv = 26 if is_imperial(p) else (24 if is_prov_capital(p) else 18)
        c = px(*ipos(p))
        return put(p["name"], font, E(pv), col, c, icr(p, muted), muted=muted)
    by = lambda t: [p for p in focus if p["type"] == t]
    caps = [p for p in focus if is_prov_capital(p)]
    for p in caps + by("разлом"): lab(p)
    # --- выходы дорог за рамку: стрелки «к … N дн.»
    ex = region_exits(L, pid)
    for e in ex:
        c = px(*e["cp"]); d = np.array([e["dir"][0], -e["dir"][1]])
        tip = np.array(c); mid = tip - d * 26 * SZ
        Ly.add_icon(mid[0], mid[1], 34 * SZ)
        Ly.exit_icons.append((mid[0], mid[1]))
    for e in ex:
        c = px(*e["cp"]); d = np.array([e["dir"][0], -e["dir"][1]]); mid = np.array(c) - d * 26 * SZ
        put(e["text"], F_BI, E(19), "#3a2410", (mid[0], mid[1]), 34 * SZ, kind="arrow", halo="#fbf3dc")
        Ly.arrows.append(e)
    for p in sorted([q for q in by("город") if not is_prov_capital(q)], key=lambda q: -len(q["name"])): lab(p)
    for p in neigh: lab(p, muted=True)
    for p in sorted(by("малый город"), key=lambda q: -len(q["name"])): lab(p)
    for t in ("узел подъёма", "храм", "висячее/высотное", "маяк"):
        for p in by(t): lab(p)
    for p in by("квартал"): lab(p)
    for t in ("деревня", "постоялый двор", "руины", "место"):
        for p in sorted(by(t), key=lambda q: -len(q["name"])): lab(p)
    # --- дороги и мосты
    for r in L["roads"]:
        if r["kind"] == "bridge":
            nm = {"kanatny_most": "Канатный мост", "tsepnoy_most_road": "Цепной мост"}.get(r["id"], r["name"])
            if any(p["name"] == nm for p in focus): continue
            dense, _ = R.smooth_path(r["pts"], 8); mid = dense[len(dense) // 2]
            if not (X0 + 8 <= mid[0] <= X1 - 8 and Y0 + 8 <= mid[1] <= Y1 - 8): continue
            put(nm, F_BI, E(18.5), "#0f4c6a" if pid in ("kuz", "fort", "verf") else NEIGH_COL, px(*mid), 20 * SZ, muted=(pid not in ("fort", "raz")), kind="place")
    for r in L["roads"]:
        if r["kind"] == "road" and r.get("named"):
            road_text(Ly, r, E(18.5))
    wf = tuple(L["river"]["waterfall"])
    if X0 + 14 <= wf[0] <= X1 - 14 and Y0 + 14 <= wf[1] <= Y1 - 14:
        put("водопад", F_BI, E(18), "#0f4c6a", px(*wf), 14 * SZ)
    if pid == "pr":
        c = px(118, 184)
        font, em = F_BI, E(24)
        txt = spaced("Сумеречные поля", HAIR)
        w_, h_ = measure(txt, font, em); w_ += 12; h_ += 8
        best = None
        for dx in np.arange(-34, 35, 2.5) * PPK:
            for dy in np.arange(-26, 27, 2.5) * PPK:
                r = (c[0] + dx - w_ / 2, c[1] + dy - h_ / 2, c[0] + dx + w_ / 2, c[1] + dy + h_ / 2)
                if not Ly.inside(r): continue
                cost = Ly.overlap(r) * 10 + Ly.road_cover(r) * w_ * h_ * 40 + math.hypot(dx, dy) * 6
                if best is None or cost < best[0]: best = (cost, r)
        Ly.rects.append(best[1])
        names.append(dict(text=txt, font=font, em=em, color="#2b5a30", rect=best[1], leader=None, kind="area", halo=None, muted=False, rot=0.0))
    return Ly


def audit_region(L, pid, Ly, geo, quiet=False):
    """Проверка наложений иконок региона: иконка-иконка, иконка-подпись (в т.ч. приглушённые соседи), иконка-рамка, иконка-декор (пирсы, лодки, стрелки)."""
    pls = list(Ly.focus) + list(Ly.neigh) + list(Ly.markers)
    icons = [dict(id=q["id"], name=q["name"] + (" (сосед)" if q in Ly.neigh else ""), geom=ICON_ADJ[q["id"]]["geom"]) for q in pls]
    names = [dict(text=n["text"], rect=n["rect"], leader=n["leader"], pad=(6 * SZ, 4 * SZ) if n["kind"] != "road" else (5 * SZ, 3 * SZ)) for n in Ly.names]
    obst = []
    if getattr(Ly, "port", None):
        for nm_, g_ in port_obstacles(L, geo, Ly.port): obst.append((nm_, g_, None))
    for (mx, my) in Ly.exit_icons:
        obst.append(("стрелка выхода", box(mx - 34 * SZ, my - 34 * SZ, mx + 34 * SZ, my + 34 * SZ), None))
    conf = OC.audit(icons, names, obstacles=obst, frame_rect=FRAME_RECT, reserved=[])
    txt = OC.format_report(conf, f"регион {pid}")
    if not quiet: print(txt, flush=True)
    return conf, txt, icons, names, obst

def road_text(Ly, r, em):
    dense, _ = R.smooth_path(r["pts"], 12)
    P = np.array([px(x, y) for x, y in dense])
    ins = np.array([FRAME_RECT[0] + 30 < x < FRAME_RECT[2] - 30 and FRAME_RECT[1] + 30 < y < FRAME_RECT[3] - 30 for x, y in P])
    seg = np.hypot(*np.diff(P, axis=0).T)
    vis_km = float(seg[ins[:-1] & ins[1:]].sum()) / PPK
    if vis_km < 60: return
    text = r["name"]
    w, h = measure(text, F_BI, em); w += 10; h += 6
    cum = np.concatenate([[0], np.cumsum(seg)])
    best = None
    step = 28.0 * SZ
    for s in np.arange(w * 0.6, cum[-1] - w * 0.6, step):
        i = int(np.searchsorted(cum, s))
        if i < 3 or i > len(P) - 4 or not ins[i]: continue
        t_ = P[min(i + 3, len(P) - 1)] - P[max(i - 3, 0)]; tl = np.hypot(*t_) + 1e-9
        th = math.degrees(math.atan2(-t_[1], t_[0]))
        if th > 90: th -= 180
        if th <= -90: th += 180
        nrm = np.array([-t_[1], t_[0]]) / tl
        for sgn, offk in ((-1, 12), (1, 12), (-1, 44), (1, 44), (-1, 90), (1, 90)):
            c = P[i] + nrm * sgn * (h / 2 + offk * SZ)
            ca, sa = abs(math.cos(math.radians(th))), abs(math.sin(math.radians(th)))
            hx, hy = ca * w / 2 + sa * h / 2, sa * w / 2 + ca * h / 2
            rr = (c[0] - hx, c[1] - hy, c[0] + hx, c[1] + hy)
            if not Ly.inside(rr): continue
            cost = Ly.overlap(rr) * 8 + abs(th) * 14 + abs(s - cum[-1] / 2) * 0.02 + offk * 30
            if best is None or cost < best[0]: best = (cost, rr, c, th)
    if best is None: Ly.skipped.append(text); return
    if Ly.overlap(best[1]) > 0: Ly.overlapped.append(text)
    Ly.rects.append(best[1])
    Ly.names.append(dict(text=text, font=F_BI, em=em, color="#5c3516", rect=best[1], leader=None, kind="road", halo=None, muted=False, rot=best[3]))

def region_exits(L, pid):
    """стрелки на выходах дорог за кадр: к ближайшему названному месту за рамкой, дни пешком от ближайшего места в кадре"""
    fb = box(X0 + 1.2, Y0 + 1.2, X1 - 1.2, Y1 - 1.2)
    pl = L["_pl"]; kpd = L["meta"]["scale"]["km_per_day"]
    out = []; seen = set()
    inplace = [p for p in L["places"] if X0 < p["x"] < X1 and Y0 < p["y"] < Y1 and p["type"] not in ("область", "квартал")]
    for r in L["roads"]:
        if r["kind"] != "road": continue
        if r["id"] == "tract" and pid != "pr": continue
        dense, _ = R.smooth_path(r["pts"], 16); ln = LineString(dense)
        if not ln.intersects(fb): continue
        ib = ln.boundary if False else ln.intersection(fb.boundary)
        if ib.is_empty: continue
        pts_ = [ib] if ib.geom_type == "Point" else [g for g in getattr(ib, "geoms", []) if g.geom_type == "Point"]
        stops = [(ln.project(Point(q)), sid) for q, sid in zip(r["pts"], r["stops"]) if sid]
        for q in pts_:
            sc = ln.project(q)
            eps = 0.8
            after_in = fb.contains(ln.interpolate(min(sc + eps, ln.length))) ; before_in = fb.contains(ln.interpolate(max(sc - eps, 0)))
            if after_in == before_in: continue
            sgn = 1 if before_in else -1                      # сторона «за кадром»: после (sgn=1) или до
            dest = [(s_, sid) for s_, sid in stops if (s_ - sc) * sgn > 0.5]
            if not dest: continue
            dest = min(dest, key=lambda t: abs(t[0] - sc))
            ref = [(s_, sid) for s_, sid in stops if (s_ - sc) * sgn < -0.5 and fb.contains(Point(pl[sid]["x"], pl[sid]["y"]))]
            if ref: ref = max(ref, key=lambda t: sgn * t[0])
            else:
                near = [p for p in inplace if ln.distance(Point(p["x"], p["y"])) < 40]
                if not near: continue
                pp = min(near, key=lambda p_: abs(ln.project(Point(p_["x"], p_["y"])) - sc)); ref = (ln.project(Point(pp["x"], pp["y"])), pp["id"])
            if dest[1] in seen: continue
            dist_km = abs(dest[0] - ref[0])
            if abs(dest[0] - sc) < 14: continue                # место сразу за кромкой — стрелка не нужна
            dname = pl[dest[1]]["name"]
            days = dist_km / kpd
            ds = ("%.1f" % days).replace(".", ",")
            if ds.endswith(",0"): ds = ds[:-2]
            p2 = ln.interpolate(sc + 2.0 * sgn); d = np.array([p2.x - q.x, p2.y - q.y]); d = d / (np.hypot(*d) + 1e-9)
            seen.add(dest[1])
            out.append(dict(cp=(q.x, q.y), dir=(float(d[0]), float(d[1])), text=f"к {DAT.get(dname, dname)}\n{ds} дн. пути", dest=dname))
    # маршруты по воздуху / морем
    for rt in L["routes"]:
        pts = [tuple(q) for q in rt["pts"]]
        pts = pts + [(pts[-1][0] + 2, 642)] if rt["kind"] == "air" else pts + [(pts[-1][0] + 12, -17)]
        d_, _ = R.smooth_path(pts, 16); ln = LineString(d_)
        p0 = Point(pts[0])
        if not (X0 + 12 < p0.x < X1 - 12 and Y0 + 12 < p0.y < Y1 - 12): continue
        cl = ln.intersection(fb)
        if cl.is_empty: continue
        if cl.geom_type != "LineString": cl = max(cl.geoms, key=lambda g: g.length)
        c_ = np.array(cl.coords); q = c_[-1]; dd = q - c_[-4]; dd = dd / (np.hypot(*dd) + 1e-9)
        txt = "к Ульфгарду\nвоздушный путь" if rt["kind"] == "air" else "к Союзу речных долин\nморской путь"
        out.append(dict(cp=(float(q[0]), float(q[1])), dir=(float(dd[0]), float(dd[1])), text=txt, dest=rt["id"], route=c_))
    return out

# ---------------------------------------------------------------- хвост векторного слоя региона
def arrow_head(ax, cp, d, color="#fff6dc", ec="#0b2f52"):
    Ls, Ws = 40 * SZ / PPK, 17 * SZ / PPK
    tip = np.array(cp); d = np.array(d); n = np.array([-d[1], d[0]])
    base = tip - d * Ls
    ax.add_patch(MPoly([tip + d * 2 * SZ / PPK, base + n * Ws, base - n * Ws], closed=True, fc=color, ec=ec, lw=lw(2.2), zorder=6.3, joinstyle="round"))

def draw_region_tail(fig, ax, L, Ly, geo, pid):
    pl = L["_pl"]
    # стрелки выходов и маршруты
    for e in Ly.arrows:
        if "route" in e:
            c_ = e["route"]
            ax.plot(c_[:-3, 0], c_[:-3, 1], color="#0b2f52", lw=lw(8), alpha=.40, zorder=5.55, solid_capstyle="round")
            ax.plot(c_[:-3, 0], c_[:-3, 1], color="#fff6dc", lw=lw(3.6), ls=(0, (5, 3.2)), alpha=.98, zorder=5.6)
            arrow_head(ax, e["cp"], e["dir"])
        else:
            arrow_head(ax, e["cp"], e["dir"], color="#f3dcae", ec="#4a2c14")
    if pid == "pr": draw_port(ax, L, geo, getattr(Ly, "port", None))
    focus = Ly.focus; neigh = Ly.neigh
    def draw_set(places, am, ksz):
        A2 = Art(); A2.am = am
        for p in places:
            cap = is_prov_capital(p)
            k = max(ksz, 0.92) if (am < 1 and cap) else ksz
            if p["type"] in ("город", "малый город", "столица провинции", "узел подъёма", "храм", "маяк", "разлом") or cap:
                r_ = gsize(p) * ICS * k * iscale(p) / PPK * (0.62 if cap else 0.60)
                ix_, iy_ = ipos(p)
                ax.add_patch(Circle((ix_, iy_ + (0 if cap else 0.15 * r_)), r_, fc="#fbf2d6", ec="none", alpha=.50 * am, zorder=7.0))
        for i, p in enumerate(sorted(places, key=lambda q: -q["y"])):
            k = max(ksz, 0.92) if (am < 1 and is_prov_capital(p)) else ksz
            q_ = dict(p); q_["x"], q_["y"] = ipos(p)
            glyph(A2, q_, gsize(p) * ICS * k * iscale(p) * SOFTK.get(p["type"], 1.0) / PPK, seed=i)
        A2.flush(ax, 8.0 if am >= 1 else 7.6)
        # указатели от смещённых иконок к истинной точке
        for p in places:
            a_ = ICON_ADJ.get(p["id"])
            if a_ and (abs(a_["dx"]) + abs(a_["dy"])) > 1e-6:
                gx_, gy_ = ipos(p)
                ax.plot([p["x"], gx_], [p["y"], gy_], color=INK, lw=lwp(2.0), alpha=.9 * am, zorder=7.8, solid_capstyle="round")
                ax.add_patch(Circle((p["x"], p["y"]), 1.0 * ICS / PPK * 4.4, fc=INK, ec="#fbf2d6", lw=lw(1.0), zorder=7.85, alpha=am))
    draw_set(neigh, 0.80, 0.80)
    draw_set(focus, 1.0, 1.0)
    draw_set(Ly.markers, 1.0, 0.55)
    for p in focus:
        if p.get("hanging"):
            ix_, iy_ = ipos(p)
            ax.add_patch(Circle((ix_, iy_), (2.4 * CPPK + gsize(p) * ICS * iscale(p) * .55) / PPK, fc="none", ec="#14688f", lw=lw(2.0), ls=(0, (2, 2)), zorder=7.9))
    for nm in Ly.names:
        r = nm["rect"]; cx, cy = km((r[0] + r[2]) / 2, (r[1] + r[3]) / 2)
        if nm["leader"]:
            (a, b) = nm["leader"]; ka = km(*a); kb = km(*b)
            ax.plot([ka[0], kb[0]], [ka[1], kb[1]], color=INK, lw=lwp(2.6), alpha=.85, zorder=7.55, solid_capstyle="round")
            ax.plot([kb[0]], [kb[1]], marker="o", ms=lwp(5.5), color=INK, alpha=.85, zorder=7.56)
        t = ax.text(cx, cy, nm["text"], fontproperties=FP(nm["font"], nm["em"]), color=nm["color"], ha="center", va="center", zorder=10,
                    linespacing=.95, multialignment="center", rotation=nm.get("rot", 0.0), rotation_mode="default")
        if nm.get("muted"): t.set_alpha(.90)
        t.set_path_effects([pe.withStroke(linewidth=lwp(nm["em"] * 0.22), foreground=nm["halo"] or HALO, alpha=.92)])
    return fig, ax

# ---------------------------------------------------------------- приглушение соседей и мелкий декор
def mute_neighbors(bg, L, geo, pid):
    arr = np.asarray(bg, np.float32) / 255.0
    foc = L["_prov"][pid]["_geom"]
    if pid in PLATEAU_IDS: foc = foc.buffer(9.0)
    f4 = mask_win(foc, scale=0.25) > 0.5
    d4 = ndi.distance_transform_edt(~f4).astype(np.float32) * 4.0 / PPK            # км от региона
    h4, w4 = d4.shape
    ramp = ss(0.0, 26.0, d4)
    ramp = ndi.gaussian_filter(ramp, 2.0)
    nl = _resize_f(ramp, W, H)[..., None]
    lm = mask_win(geo["land"], blur=1.0)[..., None]
    nl = np.clip(nl, 0, 1) * lm
    gray = arr.mean(axis=2, keepdims=True)
    col = gray + (arr - gray) * 0.55
    col = col * 0.80 + np.array([0.94, 0.90, 0.78], np.float32) * 0.20
    arr = arr * (1 - nl) + col * nl
    return Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8), "RGB")

def detail_scatter(base, L, M):
    """мелкие кусты и камешки — для крупного масштаба; обходят подписи, значки и дороги"""
    rng = np.random.default_rng(77)
    items = []
    pal = {"g": ((44, 98, 54), (84, 140, 64), (140, 180, 90)), "o": ((60, 84, 38), (98, 120, 54), (148, 164, 84))}
    bush = [sprite_broadleaf(max(8, int(round(s * (SZ ** .8)))), pal["g" if i % 2 else "o"], rng) for i, s in enumerate((9, 11, 13, 10, 12, 9))]
    pebble = [sprite_rock(max(7, int(round(s * SZ ** .7))), rng) for s in (8, 10, 12, 9)]
    pebble_d = [sprite_rock(max(7, int(round(s * SZ ** .7))), rng, ((60, 48, 44), (104, 84, 74), (150, 124, 108))) for s in (8, 10, 12)]
    free = lambda xs, ys: ~M.at(M.block, xs, ys)
    for pid_, kind, sp in (("pr", "b", 40), ("fort", "b", 42), ("hor", "b", 40), ("verf", "b", 48), ("kuz", "p", 56), ("osk", "p", 40), ("raz", "pd", 44), ("pod", "p", 60)):
        a = L["_prov"][pid_]["_geom"].bounds; p0 = px(a[0], a[3]); p1 = px(a[2], a[1])
        bb = (max(0, p0[0]), max(0, p0[1]), min(W, p1[0]), min(H, p1[1]))
        if bb[2] - bb[0] < 10 or bb[3] - bb[1] < 10: continue
        xs, ys = zone_pts(M, rng, pid_, sp, accept=lambda x, y: free(x, y) & (M.at(M.hm, x, y) < 0.08), bbox=bb, margin=18, keep=26)
        lst = bush if kind == "b" else (pebble if kind == "p" else pebble_d)
        for x, y in zip(xs, ys):
            if kind == "b" and rng.random() < .5: continue
            items.append((x, y, lst[int(rng.integers(len(lst)))]))
    stamp(base, items)
    log(f"мелкий декор: {len(items)}")

# ---------------------------------------------------------------- орнаменты (в пикселях полотна; y вверх)
def compass_px(ax, cx, cy, S):
    def P(dx, dy): return (cx + dx * S, cy + dy * S)
    r0 = 37.0
    ax.add_patch(Circle(P(.9, -1.1), (r0 + 3) * S, fc="#1a1208", ec="none", alpha=.3, zorder=19.8))
    ax.add_patch(Circle((cx, cy), (r0 + 3) * S, fc="#f6e9c4", ec=INK, lw=lw(3.4), zorder=20.5))
    ax.add_patch(Circle((cx, cy), (r0 - 0.5) * S, fc="#efdcaa", ec="#8a5a2a", lw=lw(1.4), zorder=20.6))
    ax.add_patch(Circle((cx, cy), (r0 - 5.5) * S, fc="#f8efd4", ec=INK, lw=lw(1.2), zorder=20.7))
    for k_ in range(64):
        a = math.radians(k_ * 5.625); ln = 3.8 if k_ % 8 == 0 else (2.6 if k_ % 4 == 0 else 1.5)
        ax.plot([cx + (r0 - 0.5 - ln) * S * math.sin(a), cx + (r0 - 0.5) * S * math.sin(a)], [cy + (r0 - 0.5 - ln) * S * math.cos(a), cy + (r0 - .5) * S * math.cos(a)], color=INK, lw=lw(1.2 if k_ % 4 else 2.0), zorder=20.8)
    def point(a_deg, length, half, dark_c, light_c):
        a = math.radians(a_deg); tip = (cx + length * S * math.sin(a), cy + length * S * math.cos(a))
        bl = (cx + half * S * math.sin(a - math.pi / 2), cy + half * S * math.cos(a - math.pi / 2)); br = (cx + half * S * math.sin(a + math.pi / 2), cy + half * S * math.cos(a + math.pi / 2))
        ax.add_patch(MPoly([(cx, cy), tip, bl], closed=True, fc=dark_c, ec=INK, lw=lw(1.1), zorder=21.0))
        ax.add_patch(MPoly([(cx, cy), tip, br], closed=True, fc=light_c, ec=INK, lw=lw(1.1), zorder=21.0))
    for k_ in range(16):
        if k_ % 2 == 1: point(k_ * 22.5, 20.0, 2.4, "#6a4a2a", "#e6cf9a")
    for k_ in range(4): point(k_ * 90 + 45, 25.0, 3.8, "#4a2e14", "#ecd9a6")
    for k_, (dk, lt) in enumerate((("#7a1d1d", "#e0745a"), ("#3a2410", "#efdcaa"), ("#3a2410", "#efdcaa"), ("#3a2410", "#efdcaa"))):
        point(k_ * 90, 31.0, 4.8, dk, lt)
    ax.add_patch(Circle((cx, cy), 3.0 * S, fc="#f6e2a0", ec=INK, lw=lw(1.6), zorder=21.5))
    for txt, dx, dy in (("С", 0, r0 + 9.2), ("В", r0 + 9.0, 0), ("Ю", 0, -r0 - 9.2), ("З", -r0 - 9.0, 0)):
        tt = ax.text(cx + dx * S, cy + dy * S, txt, fontproperties=FP(F_TITLE, 46 * S / 4.4 * 1.0), color="#2a1608", ha="center", va="center", zorder=22)
        tt.set_path_effects([pe.withStroke(linewidth=lwp(5), foreground=HALO, alpha=.85)])

def plate(ax, x0, y0, x1, y1, z=20.4, rr=14):
    ax.add_patch(FancyBboxPatch((x0 + 4, y0 - 5), x1 - x0, y1 - y0, boxstyle=f"round,pad=0,rounding_size={rr}", fc="#1a1208", ec="none", alpha=.28, zorder=z - .2))
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle=f"round,pad=0,rounding_size={rr}", fc="#f7ebc9", ec=INK, lw=lw(3.2), zorder=z, alpha=.98))
    ax.add_patch(FancyBboxPatch((x0 + 11, y0 + 11), x1 - x0 - 22, y1 - y0 - 22, boxstyle=f"round,pad=0,rounding_size={max(rr - 6, 2)}", fc="none", ec="#8a5a2a", lw=lw(1.3), zorder=z + .05))

def star4px(ax, x, y, r, z=22, lwp_=1.2):
    pts = []
    for i in range(8):
        a = math.pi / 2 + i * math.pi / 4; rr = r if i % 2 == 0 else r * .28
        pts.append((x + rr * math.cos(a), y + rr * math.sin(a)))
    ax.add_patch(MPoly(pts, closed=True, fc="#d4a436", ec=INK, lw=lw(lwp_), zorder=z))

def fmt_days(d):
    s = ("%.2f" % d).rstrip("0").rstrip(".")
    return s.replace(".", ",")

def legend_entries(L, pid, Ly):
    types = []
    for t in ("разлом", "город", "малый город", "деревня", "руины", "висячее/высотное", "узел подъёма", "храм", "постоялый двор", "маяк", "место"):
        if t == "город":
            if any(p["type"] == "город" and not is_prov_capital(p) for p in Ly.focus): types.append(t)
        elif any(p["type"] == t for p in Ly.focus) or (t == "узел подъёма" and Ly.markers):
            types.append(t)
    names = {"столица империи": "Столица империи", "столица провинции": "Столица региона", "разлом": "Разлом", "город": "Город", "малый город": "Малый город", "деревня": "Деревня", "руины": "Руины",
             "висячее/высотное": "Висячее / высотное", "узел подъёма": "Узел подъёма", "храм": "Храм", "квартал": "Квартал города",
             "постоялый двор": "Постоялый двор", "маяк": "Маяк", "место": "Место"}
    head = []
    if any(is_imperial(p) for p in Ly.focus):
        head.append("столица империи")
    elif any(is_prov_capital(p) for p in Ly.focus):
        head.append("столица провинции")
    ent = [("glyph", t, names[t]) for t in head + types]
    ent.append(("road", None, "Дорога"))
    fb = box(X0, Y0, X1, Y1)
    if any(r["kind"] == "bridge" and LineString(r["pts"]).intersects(fb) for r in L["roads"]): ent.append(("bridge", None, "Мост"))
    if any(r["kind"] == "lift" and LineString(r["pts"]).intersects(fb) for r in L["roads"]): ent.append(("lift", None, "Луч-подъёмник"))
    rv = LineString(L["river"]["pts"] + L["river"]["low_pts"][1:])
    if rv.intersects(fb): ent.append(("river", None, "Река"))
    if pid in PLATEAU_IDS or L["_plateau"].buffer(30).intersects(fb): ent.append(("cliff", None, "Обрыв плато"))
    ent.append(("muted", None, "Соседние области"))
    return ent

def draw_legend(ax, ent, x0, y0, x1, y1, cols):
    plate(ax, x0, y0, x1, y1)
    ax.text((x0 + x1) / 2, y1 - 44, "Условные знаки", fontproperties=FP(F_TITLE, 54), color="#2a1608", ha="center", va="center", zorder=21)
    ax.plot([x0 + 40, x1 - 40], [y1 - 80, y1 - 80], color="#8a5a2a", lw=lw(1.3), zorder=21)
    rows = int(math.ceil(len(ent) / cols)); cw = (x1 - x0 - 40) / cols; eh = 66
    A = Art()
    for i, (kind, t, label) in enumerate(ent):
        c, r_ = i // rows, i % rows
        xx = x0 + 30 + c * cw; yy = y1 - 124 - r_ * eh
        if kind == "glyph":
            pid = IMPERIAL_ID if t == "столица империи" else ("prichal" if t == "столица провинции" else "")
            typ = "столица провинции" if t in ("столица империи", "столица провинции") else t
            pp_ = {"x": xx + 36, "y": yy - 3, "type": typ, "id": pid}
            u_ = gsize({"id": pid, "type": typ}) * 1.15
            # значок легенды вписывается в свой ряд: не наезжает на соседние ряды, подпись и край плашки
            for _ in range(6):
                A2 = Art(); glyph(A2, pp_, u_, seed=i + 2)
                bb_ = OC.art_items_geom(A2.items, lambda a, b: (a, b), stroke=0).bounds
                w_, h_ = bb_[2] - bb_[0], bb_[3] - bb_[1]
                k_ = min(1.0, 66.0 / max(w_, 1), 60.0 / max(h_, 1))
                if k_ > 0.985: break
                u_ *= k_ * 0.98
            A2 = Art(); glyph(A2, pp_, u_, seed=i + 2)
            bb_ = OC.art_items_geom(A2.items, lambda a, b: (a, b), stroke=0).bounds
            pp_["x"] += (xx + 36) - (bb_[0] + bb_[2]) / 2; pp_["y"] += (yy) - (bb_[1] + bb_[3]) / 2
            glyph(A, pp_, u_, seed=i + 2)
        elif kind == "road":
            ax.plot([xx + 6, xx + 62], [yy, yy], color="#fbf0cf", lw=lw(6.2), alpha=.8, zorder=20.9); ax.plot([xx + 6, xx + 62], [yy, yy], color="#5c3516", lw=lw(3.0), ls=(0, (3.4, 2.2)), zorder=21)
        elif kind == "bridge":
            ax.plot([xx + 6, xx + 62], [yy, yy], color=INK, lw=lw(8.4), zorder=20.9); ax.plot([xx + 6, xx + 62], [yy, yy], color="#a98154", lw=lw(5.6), zorder=21)
            for x_ in np.linspace(xx + 14, xx + 54, 6): ax.plot([x_, x_], [yy - 5, yy + 5], color="#4a2f18", lw=lw(1.4), zorder=21.1)
        elif kind == "lift":
            ax.plot([xx + 6, xx + 62], [yy, yy], color="#b78cff", lw=lw(11), alpha=.25, zorder=20.9); ax.plot([xx + 6, xx + 62], [yy, yy], color="#7a3fd0", lw=lw(3.0), zorder=21)
        elif kind == "river":
            ax.plot([xx + 6, xx + 62], [yy, yy], color="#d9f3f6", lw=lw(9.2), zorder=20.9); ax.plot([xx + 6, xx + 62], [yy, yy], color="#3e88a4", lw=lw(6.0), zorder=21); ax.plot([xx + 6, xx + 62], [yy, yy], color="#163e58", lw=lw(2.2), zorder=21.1)
        elif kind == "cliff":
            ax.add_patch(Rectangle((xx + 6, yy - 8), 56, 16, fc="#9a8468", ec=INK, lw=lw(1.6), zorder=21))
            for x_ in np.linspace(xx + 10, xx + 58, 9): ax.plot([x_, x_], [yy - 7, yy + 7], color="#4a3826", lw=lw(1.3), zorder=21.1)
        elif kind == "muted":
            ax.add_patch(Rectangle((xx + 6, yy - 10), 56, 20, fc="#b9b18f", ec=INK, lw=lw(1.4), zorder=21, alpha=.9))
        ax.text(xx + 86, yy, label, fontproperties=FP(F_R, 40), color="#24130a", ha="left", va="center", zorder=21)
    A.flush(ax, 21.0)

def legend_size(ent, wide_h=None, avail_w=None):
    labw = max(measure(l, F_R, 40)[0] for _, _, l in ent)
    cw = 86 + labw + 44
    return cw

def draw_scale(ax, x0, y0, x1, y1, ppk, bar_max, kpd):
    plate(ax, x0, y0, x1, y1)
    nice = [10, 20, 40, 80, 120, 160, 200, 240, 320]
    kmtot = max([k for k in nice if k * ppk <= bar_max] or [10])
    barpx = kmtot * ppk
    bx = x0 + (x1 - x0 - barpx) / 2; by = y0 + (y1 - y0) * 0.50
    n = 4
    for i in range(n):
        ax.add_patch(Rectangle((bx + i * barpx / n, by - 8), barpx / n, 20, fc=INK if i % 2 == 0 else "#f8efd4", ec=INK, lw=lw(2.0), zorder=20.6))
    for i in range(n + 1):
        xx = bx + i * barpx / n
        ax.plot([xx, xx], [by - 12, by + 16], color=INK, lw=lw(2.0), zorder=20.8)
        v = kmtot * i / n
        ax.text(xx, by + 38, ("%g" % v), fontproperties=FP(F_B, 36), color="#24130a", ha="center", va="center", zorder=21)
        ax.text(xx, by - 34, fmt_days(v / kpd) + (" дн." if i == n else ""), fontproperties=FP(F_BI, 34), color="#4a2c14", ha="center", va="center", zorder=21)
    ax.text(bx + barpx + 30, by + 38, "км", fontproperties=FP(F_B, 36), color="#24130a", ha="left", va="center", zorder=21)
    ax.text((x0 + x1) / 2, y0 + 44, "пешком, 40 км в день", fontproperties=FP(F_I, 34), color="#4a2c14", ha="center", va="center", zorder=21)
    return kmtot

def build_locator(L, pid, wpx):
    base = Image.open(os.path.join(HERE, "country-art-preview-v3.jpg")).convert("RGB")
    hpx = int(round(wpx * base.size[1] / base.size[0]))
    im = base.resize((wpx, hpx), Image.LANCZOS)
    g = L["_prov"][pid]["_geom"]
    def tr(x, y): return ((x - CX0) / (CX1 - CX0) * wpx, (CY1 - y) / (CY1 - CY0) * hpx)
    m = Image.new("L", (wpx, hpx), 0); d = ImageDraw.Draw(m)
    for gg in poly_list(g):
        d.polygon([tr(x, y) for x, y in gg.exterior.coords], fill=255)
    m = m.filter(ImageFilter.GaussianBlur(0.8))
    arr = np.asarray(im, np.float32); mm = (np.asarray(m, np.float32) / 255.0)[..., None]
    dim = arr * 0.46 + np.array([60, 52, 40], np.float32) * 0.30
    out = arr * mm * 1.04 + dim * (1 - mm)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB"), tr

def locator_block(ax, L, pid, prov, lx0, ly0, lx1, ly1, imw):
    loc, tr = build_locator(L, pid, imw)
    plate(ax, lx0, ly0, lx1, ly1)
    ih = loc.size[1]
    ix0 = (lx0 + lx1) / 2 - loc.size[0] / 2; iy1 = ly1 - 44
    ax.imshow(np.asarray(loc), extent=(ix0, ix0 + loc.size[0], iy1 - ih, iy1), origin="upper", zorder=20.6, interpolation="bilinear", aspect="auto")
    ax.add_patch(Rectangle((ix0, iy1 - ih), loc.size[0], ih, fc="none", ec=INK, lw=lw(2.0), zorder=20.7))
    for gg in poly_list(prov["_geom"]):
        pts = [(ix0 + tr(x, y)[0], iy1 - tr(x, y)[1]) for x, y in gg.exterior.coords]
        ax.add_patch(MPoly(pts, closed=True, fc="none", ec="#ffe27a", lw=lw(4.2), zorder=20.8, alpha=.55))
        ax.add_patch(MPoly(pts, closed=True, fc="none", ec="#b3261e", lw=lw(2.0), zorder=20.9))
    a_ = tr(X0, Y1); b_ = tr(X1, Y0)
    ax.add_patch(Rectangle((ix0 + a_[0], iy1 - b_[1]), b_[0] - a_[0], b_[1] - a_[1], fc="none", ec=INK, lw=lw(1.6), ls=(0, (3, 2)), zorder=20.9))
    ax.text((lx0 + lx1) / 2, ly0 + 34, "положение на карте страны", fontproperties=FP(F_I, 32), color="#4a2c14", ha="center", va="center", zorder=21)
    return ly1 - ly0

def side_panel(ax, fig, L, pid, prov, ent, dims, outpath, mapx1, mapy0, mapy1, fi):
    TW = dims["TW"]
    px0 = mapx1 + 36; px1 = TW - 64
    pw = px1 - px0
    kpd = L["meta"]["scale"]["km_per_day"]
    # локатор — сверху
    imw = int(pw - 120); loc_h = int(imw * (CY1 - CY0) / (CX1 - CX0) * (CW / CH) * 0 + imw * 0.8171) + 44 + 66
    top = mapy1
    locator_block(ax, L, pid, prov, px0, top - loc_h, px1, top, imw)
    # легенда — под ним
    eh = 66; rows = len(ent)
    lg_h = 130 + rows * eh + 30
    ly1 = top - loc_h - 40
    draw_legend(ax, ent, px0, ly1 - lg_h, px1, ly1, 1)
    # шкала — внизу панели
    sc_h = 300
    kmbar = draw_scale(ax, px0, mapy0, px1, mapy0 + sc_h, PPK, pw - 150, kpd)
    fig.savefig(outpath, dpi=DPI)
    plt.close(fig)
    return kmbar

def compose_region(L, pid, n, map_img, Ly, dims, ent, outpath):
    global LWS, SH_OFF
    M0, TB, BB, TW, TH = dims["M0"], dims["TB"], dims["BB"], dims["TW"], dims["TH"]
    Wm, Hm = map_img.size
    # пергамент
    rng_ = np.random.default_rng(5)
    nz = np.asarray(Image.fromarray(((rng_.random((TH // 24 + 3, TW // 24 + 3)) * 255).astype(np.uint8))).resize((TW, TH), Image.BICUBIC), np.float32) / 255 - .5
    fine = np.asarray(Image.fromarray(((rng_.random((TH // 3 + 3, TW // 3 + 3)) * 255).astype(np.uint8))).resize((TW, TH), Image.BICUBIC), np.float32) / 255 - .5
    par = np.clip(PARCH[None, None, :] * (1 + 0.14 * nz[..., None] + 0.05 * fine[..., None]), 0, 1)
    canvas = Image.fromarray((par * 255).astype(np.uint8), "RGB"); del par, nz, fine
    canvas.paste(map_img, (M0, M0 + TB))
    fig = plt.figure(figsize=(TW / DPI, TH / DPI), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, TW); ax.set_ylim(0, TH); ax.axis("off")
    ax.imshow(np.asarray(canvas), extent=(0, TW, 0, TH), origin="upper", zorder=0, interpolation="nearest", aspect="auto")
    del canvas
    LWS = 1.25; SH_OFF = (4.0, -5.0)
    mapx0, mapx1 = M0, M0 + Wm; mapy0, mapy1 = M0 + BB, M0 + BB + Hm
    topy0, topy1 = mapy1, mapy1 + TB
    # рамки
    def rk(x0, y0, x1, y1, **kw): return ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, **kw))
    fo, fi = 12, 46
    rk(fo, fo, TW - fo, TH - fo, fc="none", ec=INK, lw=lw(5.0), zorder=20)
    rk(fi, fi, TW - fi, TH - fi, fc="none", ec=INK, lw=lw(3.0), zorder=20)
    rk(fi + 5, fi + 5, TW - fi - 5, TH - fi - 5, fc="none", ec="#c9a04a", lw=lw(1.6), zorder=20)
    seg = 34.0
    for i, xx in enumerate(np.arange(fo, TW - fo, seg)):
        c = INK if i % 2 == 0 else "#c9a04a"
        rk(xx, fo, min(xx + seg, TW - fo), fi, fc=c, ec="none", alpha=.9, zorder=19.5); rk(xx, TH - fi, min(xx + seg, TW - fo), TH - fo, fc=c, ec="none", alpha=.9, zorder=19.5)
    for i, yy in enumerate(np.arange(fo, TH - fo, seg)):
        c = INK if i % 2 == 0 else "#c9a04a"
        rk(fo, yy, fi, min(yy + seg, TH - fo), fc=c, ec="none", alpha=.9, zorder=19.5); rk(TW - fi, yy, TW - fo, min(yy + seg, TH - fo), fc=c, ec="none", alpha=.9, zorder=19.5)
    for (cx, cy) in ((fo + 17, fo + 17), (TW - fo - 17, fo + 17), (fo + 17, TH - fo - 17), (TW - fo - 17, TH - fo - 17)):
        ax.add_patch(Circle((cx, cy), 24, fc="#f3e4bd", ec=INK, lw=lw(3), zorder=21)); star4px(ax, cx, cy, 18, z=22)
    rk(mapx0, mapy0, mapx1, mapy1, fc="none", ec=INK, lw=lw(5.5), zorder=20)
    rk(mapx0 + 7, mapy0 + 7, mapx1 - 7, mapy1 - 7, fc="none", ec="#c9a04a", lw=lw(1.8), zorder=20, alpha=.9)
    # --- верхняя полоса: картуш и роза ветров
    Rc = TB * 0.43; S_c = Rc / 50.0
    ccx = TW - fi - 40 - Rc; ccy = (topy0 + topy1) / 2 - 2
    compass_px(ax, ccx, ccy, S_c)
    cx0 = fi + 70; cx1 = ccx - Rc - 50
    cy0 = topy0 + 26; cy1 = topy1 - 26
    cym = (cy0 + cy1) / 2
    for side in (-1, 1):
        ex = cx0 if side < 0 else cx1
        th_ = cy1 - cy0
        tail = [(ex - side * 18, cy0 + 8), (ex + side * 52, cy0 + 8), (ex + side * 32, cym), (ex + side * 52, cy1 - 24), (ex - side * 18, cy1 - 24)]
        ax.add_patch(MPoly([(a + 3, b - 4) for a, b in tail], closed=True, fc="#1a1208", ec="none", alpha=.3, zorder=19.8))
        ax.add_patch(MPoly(tail, closed=True, fc="#d6b06a", ec=INK, lw=lw(3), zorder=20))
    plate(ax, cx0, cy0, cx1, cy1, z=20.5, rr=12)
    for (a, b) in ((cx0 + 22, cy0 + 22), (cx1 - 22, cy0 + 22), (cx0 + 22, cy1 - 22), (cx1 - 22, cy1 - 22)): star4px(ax, a, b, 12, z=20.8, lwp_=1.0)
    prov = L["_prov"][pid]
    ttl = f"{n}. {prov['name']} — Империя Звёздной Пыли"
    ttl_s = spaced(ttl, HAIR)
    tsz = 118
    wavail = (cx1 - cx0) - 150
    while tsz > 40:
        tw, _ = measure(ttl_s, F_TITLE, tsz)
        if tw < wavail: break
        tsz -= 3
    ax_t = ax.text((cx0 + cx1) / 2, cym + (cy1 - cy0) * 0.20, ttl_s, fontproperties=FP(F_TITLE, tsz), color="#2a1608", ha="center", va="center", zorder=21)
    ax_t.set_path_effects([pe.withStroke(linewidth=lwp(3), foreground="#fff7e0", alpha=.6)])
    ax.plot([cx0 + 120, cx1 - 120], [cym - (cy1 - cy0) * 0.05] * 2, color="#8a5a2a", lw=lw(1.5), zorder=21)
    star4px(ax, (cx0 + cx1) / 2, cym - (cy1 - cy0) * 0.05, 10, z=21.5, lwp_=1.0)
    ax.text((cx0 + cx1) / 2, cym - (cy1 - cy0) * 0.24, "черновик кампании, не канон", fontproperties=FP(F_I, min(54, tsz * 0.42)), color="#4a2c14", ha="center", va="center", zorder=21)
    # --- нижняя полоса / боковая панель
    row1_y0 = M0 + 8; row1_y1 = M0 + dims["row1"] - 14
    if dims["side"]:
        return side_panel(ax, fig, L, pid, prov, ent, dims, outpath, mapx1, mapy0, mapy1, fi)
    # локатор
    locw = 500
    loc, tr = build_locator(L, pid, locw - 130)
    lx1 = TW - fi - 30; lx0 = lx1 - locw; ly0 = row1_y0 + 14; ly1 = row1_y1 + 4
    plate(ax, lx0, ly0, lx1, ly1)
    ih = loc.size[1]
    ix0 = lx0 + 65; iy1 = ly1 - 44
    ax.imshow(np.asarray(loc), extent=(ix0, ix0 + loc.size[0], iy1 - ih, iy1), origin="upper", zorder=20.6, interpolation="bilinear", aspect="auto")
    ax.add_patch(Rectangle((ix0, iy1 - ih), loc.size[0], ih, fc="none", ec=INK, lw=lw(2.0), zorder=20.7))
    g = prov["_geom"]
    for gg in poly_list(g):
        pts = [(ix0 + tr(x, y)[0], iy1 - tr(x, y)[1]) for x, y in gg.exterior.coords]
        ax.add_patch(MPoly(pts, closed=True, fc="none", ec="#ffe27a", lw=lw(4.2), zorder=20.8, alpha=.55))
        ax.add_patch(MPoly(pts, closed=True, fc="none", ec="#b3261e", lw=lw(2.0), zorder=20.9))
    f_ = (X0, Y0, X1, Y1); a_ = tr(f_[0], f_[3]); b_ = tr(f_[2], f_[1])
    ax.add_patch(Rectangle((ix0 + a_[0], iy1 - b_[1]), b_[0] - a_[0], b_[1] - a_[1], fc="none", ec=INK, lw=lw(1.6), ls=(0, (3, 2)), zorder=20.9))
    ax.text((lx0 + lx1) / 2, ly0 + 34, "положение на карте страны", fontproperties=FP(F_I, 32), color="#4a2c14", ha="center", va="center", zorder=21)
    # шкала
    kpd = L["meta"]["scale"]["km_per_day"]
    sx0 = fi + 30
    if dims["wide"]:
        # легенда посередине
        cw = legend_size(ent); cols = max(1, int(math.ceil(len(ent) / 5)))
        lgw = cols * cw + 50
        sw = 1500
        sx1 = sx0 + sw
        kmbar = draw_scale(ax, sx0, ly0, sx1, ly1, PPK, sw - 200, kpd)
        gx0 = sx1 + 40; gx1 = lx0 - 40
        cols = max(cols, min(len(ent), int((gx1 - gx0 - 40) // cw)))
        draw_legend(ax, ent, gx0, ly0, gx1, ly1, cols)
    else:
        sx1 = lx0 - 40
        kmbar = draw_scale(ax, sx0, ly0, sx1, ly1, PPK, (sx1 - sx0) - 220, kpd)
        cw = legend_size(ent); cols = max(1, int((Wm - 40) // cw))
        gy1 = row1_y1 + dims["leg_h"] + 10
        draw_legend(ax, ent, M0 + 4, M0 + dims["row1"] + 6, TW - M0 - 4, M0 + dims["row1"] + 6 + dims["leg_h"] - 6, cols)
    fig.savefig(outpath, dpi=DPI)
    plt.close(fig)
    return kmbar

# ---------------------------------------------------------------- кэш реки страны и главный цикл региона
def get_rivers(L, geo):
    pth = os.path.join(OUTDIR, "_rivers.pkl")
    if os.path.exists(pth):
        return pickle.load(open(pth, "rb"))
    assert not REGION
    log("река страны: раскладка подписей страны для меандров …")
    Ly = plan_labels(L)
    rivers = build_rivers(L, Ly, geo)
    os.makedirs(OUTDIR, exist_ok=True)
    pickle.dump(rivers, open(pth, "wb"))
    return rivers

def render_region(n):
    t0 = time.time()
    L = R.load()
    provs = L["_prov"]
    land = unary_union([p["_geom"] for p in L["provinces"]])
    geo = dict(land=land, plateau=L["_plateau"], provs=provs)
    rivers = get_rivers(L, geo)
    pid = L["provinces"][n - 1]["id"]; slug = L["provinces"][n - 1]["slug"]
    set_region(L, pid)
    log(f"регион {n} {slug}: кадр {X0:.0f},{Y0:.0f}..{X1:.0f},{Y1:.0f} км; {PPK:.2f} px/км; карта {W}x{H}; Z={Z:.2f}")
    # размеры полос и масштаб превью — до раскладки подписей
    global PSC
    class _Tmp: pass
    tmp = _Tmp(); tmp.focus = [p for p in L["places"] if p["province"] == pid and p["type"] not in ("область", "квартал") and p["id"] not in INNER_IDS]
    tmp.markers = [p for p in L["places"] if p["province"] == pid and p["id"] in MARKER_IDS]
    ent = legend_entries(L, pid, tmp)
    dims = band_dims(W, H, len(ent))
    PSC = 1600.0 / max(dims["TW"], dims["TH"])
    log(f"полотно {dims['TW']}x{dims['TH']}; масштаб превью {PSC:.3f}")
    Ly = plan_region(L, pid, geo)
    conf, rep, _i, _n, _o = audit_region(L, pid, Ly, geo)
    os.makedirs(os.path.join(HERE, "overlap-check"), exist_ok=True)
    open(os.path.join(HERE, "overlap-check", f"report-region-{n:02d}.txt"), "w", encoding="utf-8").write(rep + "\n")
    if AUDIT_ONLY: return conf
    Ly.rivers = rivers
    for path in rivers["all_paths"]: Ly.lines_px.append(path)
    log(f"подписи: {len(Ly.names)}; наложения (вынужденные): {Ly.overlapped}; не поместились: {Ly.skipped}")
    dk = keepout_dist(Ly)
    bg, mount4, moff, fade4 = build_raster(L, Ly, geo, dk)
    M = Maps(L, geo, dk["all"], mount4, moff, fade4)
    decorate(bg, L, geo, Ly, M)
    detail_scatter(bg, L, M)
    del M
    bg = mute_neighbors(bg, L, geo, pid)
    fig, ax = draw_vector(L, geo, Ly, bg)
    del bg
    draw_region_tail(fig, ax, L, Ly, geo, pid)
    log("вектор → растр …")
    fig.canvas.draw()
    arr = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close("all")
    map_img = Image.fromarray(arr, "RGB"); del arr
    os.makedirs(OUTDIR, exist_ok=True)
    out = os.path.join(OUTDIR, f"{slug}.png")
    log("орнаменты и сохранение …")
    kmbar = compose_region(L, pid, n, map_img, Ly, dims, ent, out)
    im = Image.open(out).convert("RGB")
    pv = im.resize((1600, int(round(1600 * im.size[1] / im.size[0]))) if im.size[0] >= im.size[1] else (int(round(1600 * im.size[0] / im.size[1])), 1600), Image.LANCZOS)
    pv.save(os.path.join(OUTDIR, f"{slug}-preview.jpg"), quality=92)
    got = {x["text"].replace("\n", " ") for x in Ly.names}
    fl = [p["name"] for p in Ly.focus]
    miss = [t for t in fl if t not in got]
    kinds = {}
    for x in Ly.names: kinds[x["kind"]] = kinds.get(x["kind"], 0) + 1
    info = dict(n=n, slug=slug, size=list(im.size), ppk=round(PPK, 2), bar_km=kmbar, bar_days=kmbar / 40.0, labels=len(Ly.names), kinds=kinds, overlapped=Ly.overlapped, skipped=Ly.skipped,
                places_focus=len(Ly.focus), places_focus_labelled=len(fl) - len(miss), missing=miss, neigh=len(Ly.neigh), arrows=[e["dest"] for e in Ly.arrows],
                preview=list(pv.size))
    json.dump(info, open(os.path.join(OUTDIR, f"_{slug}.info.json"), "w", encoding="utf-8"), ensure_ascii=False)
    log(f"готово {out} {im.size}; {time.time() - t0:.0f}s")

def make_contact():
    L = R.load()
    ims = []
    for p in L["provinces"]:
        ims.append(Image.open(os.path.join(OUTDIR, f"{p['slug']}-preview.jpg")).convert("RGB"))
    cw, ch = 590, 500; pad = 14; cols, rows = 4, 2
    sheet = Image.new("RGB", (cols * cw + (cols + 1) * pad, rows * ch + (rows + 1) * pad), (236, 222, 184))
    for i, im in enumerate(ims):
        s = min((cw) / im.size[0], (ch) / im.size[1])
        t = im.resize((max(1, int(im.size[0] * s)), max(1, int(im.size[1] * s))), Image.LANCZOS)
        c, r = i % cols, i // cols
        x = pad + c * (cw + pad) + (cw - t.size[0]) // 2; y = pad + r * (ch + pad) + (ch - t.size[1]) // 2
        sheet.paste(t, (x, y))
    sheet.save(os.path.join(OUTDIR, "contact-sheet.jpg"), quality=90)
    print("contact-sheet", sheet.size)

AUDIT_ONLY = False
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--region", type=int); ap.add_argument("--regions", action="store_true")
    ap.add_argument("--contact", action="store_true"); ap.add_argument("--country", action="store_true")
    a = ap.parse_args()
    if a.audit:
        AUDIT_ONLY = True
        for n in ([a.region] if a.region else range(1, 9)):
            render_region(n)
    elif a.region: render_region(a.region)
    elif a.regions:
        for n in range(1, 9):       # последовательно, каждый регион в своём процессе — память освобождается
            subprocess.run([sys.executable, os.path.abspath(__file__), "--region", str(n)], check=True)
        make_contact()
    elif a.contact: make_contact()
    elif a.country: main_country()
