#!/usr/bin/env python3
"""Художественная карта всей страны (v2) поверх layout.json — геометрия 1:1, вид сверху.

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

def fbm(shape, cells, seed, amps=None):
    """Шум в диапазоне ~[-0.5,0.5]*sum(amps); бикубическая интерполяция случайных сеток."""
    h, w = shape
    rng = np.random.default_rng(seed)
    out = np.zeros((h, w), np.float32)
    amps = amps or [1.0 / (i + 1) for i in range(len(cells))]
    for c, a in zip(cells, amps):
        gh, gw = max(2, int(h / c) + 3), max(2, int(w / c) + 3)
        g = rng.random((gh, gw)).astype(np.float32)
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
        return (F_B, 96, "#24130a")
    if is_prov_capital(p):
        return (F_B, 82, "#24130a")
    return LAB.get(p["type"])


# ------------------------------------------------------------------ text measuring
_fig0 = None
def measure(text, path, em, linespacing=1.0):
    global _fig0
    if _fig0 is None:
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
            d.line([(px(x, y)[0] / 4, px(x, y)[1] / 4) for x, y in dense], fill=255, width=4)
        self.road4 = np.asarray(rm) > 0
        for k_, v in RESERVED_KM.items(): self.rects.append(rect_km(v))

    def road_cover(self, r):
        x0, y0, x1, y1 = [int(v / 4) for v in r]
        x0, y0 = max(x0, 0), max(y0, 0)
        sub = self.road4[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)]
        return float(sub.mean()) if sub.size else 0.0

    def overlap(self, r, pad=3):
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

    def place(self, cx, cy, ricon, variants, optional=False, gaps=(3, 12, 26, 48, 80, 115, 155, 200), road_w=0.9, max_ov=0.0):
        """variants: [(text, w, h)] -> (variant_i, rect, leader) | None"""
        best = None
        for vi, (txt, w, h) in enumerate(variants):
            w, h = w + 12, h + 8
            for (r, bias, g) in self.candidates(cx, cy, ricon, w, h, gaps):
                if not self.inside(r): continue
                ov = self.overlap(r)
                rc = self.road_cover(r)
                if optional and (ov > max_ov or rc > 0.22): continue
                cost = ov * 60.0 + rc * w * h * road_w * 0.5 + bias * w * h * 0.15 + vi * w * h * 0.04 + g * w * h * 0.0012
                if g > 30 and self.icon_geoms:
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
        if g > 30:
            ex = min(max(cx, r[0]), r[2]); ey = min(max(cy, r[1]), r[3]); lead = ((cx, cy), (ex, ey))
        return vi, r, lead


# ------------------------------------------------------------------ адаптивные иконки: масштаб и смещение без правки layout.json
ICON_ADJ = {}            # id места -> dict(scale, dx, dy [км], geom)
ICON_MIN = {"imp": 0.80, "cap": 0.78, "город": 0.62, "малый город": 0.62}

def icon_pri(p):
    if is_imperial(p): return 0
    if is_prov_capital(p): return 1
    return {"город": 2, "малый город": 3, "узел подъёма": 3, "храм": 4, "маяк": 4}.get(p["type"], 5)

def icon_floor(p):
    if is_imperial(p): return ICON_MIN["imp"]
    if is_prov_capital(p): return ICON_MIN["cap"]
    return ICON_MIN.get(p["type"], 0.62)

def icon_u(p):
    return gsize(p) / PPK

def icon_entries(shown):
    out = []
    for p in shown:
        hr = (2.4 + gsize(p) / PPK * .55) * PPK if p.get("hanging") else None
        out.append(dict(id=p["id"], name=p["name"], p=p, u=icon_u(p), kind="place", pri=icon_pri(p), floor=icon_floor(p), hanging_r=hr))
    return out

def compute_icon_adj(shown, extra_fixed=()):
    ICON_ADJ.clear()
    ents = icon_entries(shown)
    OC.resolve_icons(ents, glyph, Art, px, fixed_obstacles=extra_fixed, frame_rect=FRAME_RECT)
    for e in ents:
        ICON_ADJ[e["id"]] = dict(scale=e["scale"], dx=e["dx"], dy=e["dy"], geom=e["geom"])
    return ents

def ipos(p):
    a = ICON_ADJ.get(p["id"])
    return (p["x"] + a["dx"], p["y"] + a["dy"]) if a else (p["x"], p["y"])

def iscale(p):
    a = ICON_ADJ.get(p["id"]); return a["scale"] if a else 1.0

def iradius_xy(p):
    """полуразмеры значка вокруг места (px): для кандидатов подписи"""
    a = ICON_ADJ.get(p["id"])
    c = px(*ipos(p))
    if not a: r = icon_r(p); return (r, r)
    b = a["geom"].bounds
    return (max(c[0] - b[0], b[2] - c[0]) + 2, max(c[1] - b[1], b[3] - c[1]) + 2)

def plan_labels(L):
    """Раскладка подписей страны. Возвращает Layout с .names (подписи), .prov_names, .skipped"""
    Ly = Layout(L)
    shown = [p for p in L["places"] if R.show_in_country(p) and p["type"] != "область"]
    SOFT = ("деревня", "руины", "постоялый двор", "место", "висячее/высотное")
    soft_icons = []
    compute_icon_adj(shown)
    for p in shown:
        b = ICON_ADJ[p["id"]]["geom"].bounds; pad = 3
        rect = (b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad)
        Ly.icon_geoms.append(ICON_ADJ[p["id"]]["geom"])
        if p["type"] in SOFT:
            soft_icons.append(((rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2, max(rect[2] - rect[0], rect[3] - rect[1]) / 2, rect)); Ly.icon_rects.append(rect)
        else:
            Ly.rects.append(rect); Ly.icon_rects.append(rect)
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
        cx, cy = anchor if anchor else px(*ipos(p))
        ricon = iradius_xy(p) if ricon is None and p else (ricon or 6)
        cap = bool(p) and is_prov_capital(p)
        ems = [em]
        if cap:        # адаптивный кегль: столица остаётся крупнее города (>= 64 px), империя >= 84 px
            lo = 84 if is_imperial(p) else 64
            ems = [em] + [e_ for e_ in (em * 0.9, em * 0.8, em * 0.72) if e_ >= lo]
        variants = []; vem = []
        for e_ in ems:
            variants.append((text, *measure(text, path, e_))); vem.append(e_)
            if wrap_ok and " " in text and (len(text) > 11 or (cap and len(text) > 8)):
                wtxt = R.wrap(text, max(8, len(text) // 2 + 2))
                if "\n" in wtxt: variants.append((wtxt, *measure(wtxt, path, e_, 0.95))); vem.append(e_)
        res = Ly.place(cx, cy, ricon, variants, optional=optional)
        if res is None: skipped.append(text); return False
        vi, r, lead = res
        names.append(dict(text=variants[vi][0], font=path, em=vem[vi], color=col, rect=r, leader=lead, kind=kind, halo=halo))
        return True
    pl = L["_pl"]
    order = lambda t: [p for p in shown if p["type"] == t]
    _CH = CHAINS
    AVOID_KM["kuz"] = unary_union([LineString(R.smooth_path(c, 10)[0]).buffer(32) for c in _CH])
    soft_rects = [rc for (_, _, _, rc) in soft_icons]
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


def audit_country(L, Ly, quiet=False):
    """Проверка наложений иконок страны: иконка-иконка, иконка-подпись, иконка-рамка/орнаменты/значки маршрутов."""
    shown = [p for p in L["places"] if R.show_in_country(p) and p["type"] != "область"]
    icons = []
    for p in shown:
        a = ICON_ADJ[p["id"]]
        icons.append(dict(id=p["id"], name=p["name"], geom=a["geom"]))
    names = [dict(text=n["text"], rect=n["rect"], leader=n["leader"], pad=(6, 4)) for n in Ly.names] + [dict(text=n["text"], rect=n["rect"], leader=None, pad=(8, 5)) for n in Ly.prov_names]
    reserved = [(k, box(*rect_km(v))) for k, v in RESERVED_KM.items()]
    obst = []
    for rt in L["routes"]:                       # значки кораблей/дирижабля на маршрутах — небольшие прямоугольники
        pts = [tuple(q) for q in rt["pts"]]
        pts = pts + [(pts[-1][0] + 2, 642)] if rt["kind"] == "air" else pts + [(pts[-1][0] + 12, -17)]
        d_, _ = R.smooth_path(pts, 16)
        idx = len(d_) // 2 + (6 if rt["kind"] == "air" else 4)
        cx, cy = px(*d_[idx])
        obst.append((("дирижабль" if rt["kind"] == "air" else "корабль") + " на маршруте", box(cx - 38, cy - 24, cx + 38, cy + 28), None))
    conf = OC.audit(icons, names, obstacles=obst, frame_rect=FRAME_RECT, reserved=reserved)
    txt = OC.format_report(conf, "карта страны")
    if not quiet: print(txt, flush=True)
    return conf, txt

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
            if res and (mode == 1 or res[1] >= 56): best = res; break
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
            for dense in Ly.lines_px: d.line([(px(x, y)[0] / 4, px(x, y)[1] / 4) for x, y in dense], fill=255, width=lw_)
        kb = np.asarray(k4) > 0
        return (ndi.distance_transform_edt(~kb) * 4.0).astype(np.float32)
    def inflate(r, p_):
        return (r[0] - p_, r[1] - p_, r[2] + p_, r[3] + p_)
    lab_rects = [n["rect"] for n in Ly.names] + [inflate(n["rect"], 40) for n in Ly.prov_names]
    all_rects = list(Ly.rects) + [inflate(n["rect"], 40) for n in Ly.prov_names]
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
    x0, y0 = max(0, int(a[0]) - 40), max(0, int(a[1]) - 40); x1, y1 = min(W, int(b[0]) + 40), min(H, int(b[1]) + 40)
    ww, wh = x1 - x0, y1 - y0
    warp = fbm((wh, ww), [110, 46], 71, [1, .5])
    rn = fbm((wh, ww), [80, 34, 15, 7], 72, [1, .55, .3, .16])
    ridge = np.clip(1 - np.abs(rn) * 2.1, 0, 1) ** 1.6
    var = 0.65 + 1.0 * (fbm((wh, ww), [150, 60], 73, [1, .5]) + 0.4)
    Hm = np.zeros((wh, ww), np.float32)
    for ci, ch in enumerate(CHAINS):
        dense, _ = R.smooth_path(ch, 24)
        im = Image.new("L", (ww, wh), 0); d = ImageDraw.Draw(im)
        d.line([((px(x, y)[0] - x0), (px(x, y)[1] - y0)) for x, y in dense], fill=255, width=2)
        dist = ndi.distance_transform_edt(np.asarray(im) == 0).astype(np.float32)
        sig = (64, 62, 44, 62, 50, 38)[ci]
        deff = np.clip(dist + 34 * warp, 0, None)
        Hm += np.exp(-(deff / sig) ** 2) * (0.30 + 1.05 * ridge * var)
    del warp, rn, ridge, var
    # предгорья по всему плато Кузни
    foot = (fbm((wh, ww), [160, 70, 30], 74, [1, .6, .3]) + 0.35)
    kzm = mask_win(kz, x0, y0, ww, wh, blur=1.0)
    dk = ndi.distance_transform_edt(kzm > 0.5).astype(np.float32)
    Hm = np.clip(Hm, 0, 1.9) + 0.22 * np.clip(foot, 0, None) * ss(20, 110, dk)
    sup = ((0.15 + 0.85 * ss(8, 80, up4(dkp["icon"], x0, y0, ww, wh))) * (0.40 + 0.60 * ss(0, 56, up4(dkp["road"], x0, y0, ww, wh)))
           * (0.05 + 0.95 * ss(8, 110, up4(dkp["label"], x0, y0, ww, wh))))
    Hm *= sup * ss(34, 120, dk)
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
    noise = fbm((h4, w4), [28, 12, 6], 9, [1, .55, .3]) * (10.0 * PPK / 4.0)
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
        union_w = ss(-2.8, 2.8, d_in - d_out)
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
            weights4[pid] = ss(-2.4, 2.4, sdf[pid])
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
    t = 1 - np.exp(-dsea / 150.0)
    u1 = ss(0.0, 0.42, t); u2 = ss(0.30, 1.0, t)
    nsea = fbm((H, W), [420, 170, 64], 21, [1, .6, .3])
    shallowglow = np.exp(-dsea / 46.0)
    for c in range(3):
        img[..., c] = SHALLOW[c] + (MID[c] - SHALLOW[c]) * u1 + (DEEP[c] - MID[c]) * u2
    for c, k_ in enumerate((0.9, 0.95, 0.75)):
        img[..., c] *= (1 + nsea * 0.30 * (0.35 + 0.65 * u2))
    # светлая мель + пена
    nfoam = fbm((H, W), [9, 4], 22, [1, .6])
    foam = np.exp(-(dsea / 3.4) ** 2) * np.clip(0.8 + 1.4 * nfoam, 0, 1)
    glowa = shallowglow * 0.30
    blend(img, (0.78, 0.96, 0.90), glowa)
    blend(img, (1.0, 1.0, 0.97), foam * 0.85)
    del t, u1, u2, nsea, nfoam, foam, glowa, shallowglow
    # диагональная зыбь
    yy = np.arange(H, dtype=np.float32)[:, None]; xx = np.arange(W, dtype=np.float32)[None, :]
    swell = np.sin((xx * 0.55 + yy * 0.83) / 16.0 + 9.0 * fbm((H, W), [300, 130], 23, [1, .5]))
    sw = (swell * 0.5 + 0.5) ** 3 * 0.028 * ss(40, 260, dsea)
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
    grain = fbm((H, W), [3, 2], 42, [1, 1])
    lum = 1 + 0.20 * tx + 0.05 * grain
    for c in range(3): land_col[..., c] *= lum
    del tx, grain, lum
    # пляж
    dland = ndi.distance_transform_edt(lb).astype(np.float32)
    plm = mask_win(plateau, blur=1.0)
    bn = beach_noise()
    sand = ss(17, 3, dland + 4 * bn) * (1 - ss(0.0, 1.0, plm * 3))
    for pid, col in (("pr", (0.93, 0.85, 0.60)), ("pod", (0.50, 0.46, 0.34))):
        m = mask_win(provs[pid]["_geom"], blur=2.0)
        blend(land_col, col, sand * m * (0.90 if pid == "pr" else 0.65))
        del m
    del sand, bn
    # выжженный Разлом: сеть трещин, пепельные пятна
    rzm = mask_win(provs["raz"]["_geom"], blur=2.0)
    n1 = fbm((H, W), [130, 60], 61, [1, .6])
    cr = ss(0.020, 0.0, np.abs(n1)) * rzm
    blend(land_col, (0.10, 0.05, 0.06), cr * 0.75)
    nash = fbm((H, W), [90, 40], 62, [1, .6])
    blend(land_col, (0.55, 0.50, 0.47), ss(0.05, 0.30, nash) * rzm * 0.30)
    blend(land_col, (0.22, 0.12, 0.10), ss(-0.05, -0.30, nash) * rzm * 0.35)
    del n1, cr, nash, rzm
    # Осколок: острые трещины
    okm = mask_win(provs["osk"]["_geom"], blur=2.0)
    n2 = fbm((H, W), [60, 27], 63, [1, .6])
    blend(land_col, (0.25, 0.20, 0.30), ss(0.018, 0.0, np.abs(n2)) * okm * 0.65)
    del n2, okm
    # Подтенье: открытая вода болот
    pdm = mask_win(provs["pod"]["_geom"], blur=2.0)
    pn = fbm((H, W), [150, 62, 26], 64, [1, .7, .35])
    pool = ss(0.11, 0.16, pn) * pdm * ss(34, 70, dland)
    rimp = (ss(0.07, 0.11, pn) - ss(0.11, 0.16, pn)) * pdm * ss(34, 70, dland)
    blend(land_col, (0.17, 0.30, 0.27), rimp * 0.65)
    for c, col_ in enumerate((0.30, 0.55, 0.55)):
        land_col[..., c] = land_col[..., c] * (1 - pool * 0.92) + pool * 0.92 * (col_ + 0.06 * pn)
    del pn, pool, rimp, pdm
    # ---------------- горы и рельеф
    log("основа: рельеф и горы …")
    hmap = 15.0 * fbm((H, W), [210, 90, 40, 18], 81, [1, .6, .35, .2])
    Hm, (mx0, my0) = build_mountains(L, geo, dk, hmap)
    wh, ww = Hm.shape
    hmap[my0:my0 + wh, mx0:mx0 + ww] += Hm * 120.0
    # окраска гор
    sl = land_col[my0:my0 + wh, mx0:mx0 + ww]
    nrock = fbm((wh, ww), [26, 11, 5], 82, [1, .6, .4])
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
    sm = ndi.gaussian_filter(hmap, 1.3)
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
    # обрыв плато + тень, острова
    apply_wall(img, plateau, 34, 101, shadow=(20, 26), sblur=13, sk=0.55, top=(0.88, 0.78, 0.60), bot=(0.40, 0.33, 0.30))
    for pid in ("raz", "osk"):
        apply_wall(img, provs[pid]["_geom"], 17, 102 + len(pid), shadow=(16, 21), sblur=12, sk=0.50, top=(0.80, 0.70, 0.60), bot=(0.36, 0.30, 0.28))
    apply_wall(img, provs["pod"]["_geom"], 0, 105, shadow=(12, 16), sblur=11, sk=0.38, top=(0.5, 0.5, 0.5), bot=(0.3, 0.3, 0.3))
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
    vig = (1 - np.clip(e, 0, 1)) ** 2.0 * 0.30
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
    pm = mask_win(geom, wx0, wy0, ww, wh) > 0.5
    iw = img[wy0:wy1, wx0:wx1]
    if Wc > 0:
        do, (iy, ix) = ndi.distance_transform_edt(~pm, return_indices=True)
        do = do.astype(np.float32)
        hf = fbm((wh, ww), [4, 9, 19], seed, [1, .6, .35])
        streak = hf[iy, ix]
        rg = fbm((wh, ww), [15, 40], seed + 7, [1, .6])[iy, ix]
        low = fbm((wh, ww), [70], seed + 8, [1])
        del iy, ix, hf
        wce = Wc * np.clip(0.95 + 0.9 * rg, 0.45, 1.5)
        gs = ndi.gaussian_filter(np.minimum(do, Wc * 2.0), 2.2)
        gy, gx = np.gradient(gs); nr = np.hypot(gx, gy) + 1e-6
        lit = (gx * -0.707 + gy * -0.707) / nr
        del gs, gx, gy, nr
        t_ = np.clip(do / wce, 0, 1)
        strata = np.sin(do * 0.62 + 6.0 * low) * 0.06
        face = 0.62 + 0.46 * lit
        bright = face * (1 + 0.55 * streak + strata)
        alpha = (do > 0.4).astype(np.float32) * ss(wce, wce - 7, do)
        tp = t_ ** 0.8
        for c in range(3):
            colc = (top[c] + (bot[c] - top[c]) * tp) * bright
            iw[..., c] = iw[..., c] * (1 - alpha) + np.clip(colc, 0, 1) * alpha
        # блик на освещённой кромке, тёмная тонкая линия у верхней кромки
        lipl = ss(3.0, 0.5, do) * np.clip(lit, 0, 1) * (do > 0.4)
        blend(iw, (1.0, 0.97, 0.85), lipl * 0.35)
        lipd = ss(1.8, 0.0, do - 0.4) * (do > 0.4) * 0.55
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
            self.broad[name] = [sprite_broadleaf(S, pal, rng) for S in (22, 26, 30, 34) for _ in range(3)]
        for name, pal in K_.items():
            self.conif[name] = [sprite_conifer(S, pal, rng) for S in (22, 26, 30, 34) for _ in range(3)]
        self.orchard = [sprite_broadleaf(S, G_["garden"], rng, blossom=b) for S in (22, 26) for b in ((250, 214, 224), (255, 246, 236), (250, 214, 224))]
        self.rocks = [sprite_rock(S, rng) for S in (14, 18, 22, 28) for _ in range(3)]
        self.rocks_dark = [sprite_rock(S, rng, ((60, 48, 44), (104, 84, 74), (150, 124, 108))) for S in (14, 20, 26) for _ in range(3)]
        self.rocks_osk = [sprite_rock(S, rng, ((98, 90, 108), (150, 140, 158), (196, 188, 206))) for S in (14, 20, 26) for _ in range(3)]
        self.crystals = [sprite_crystal(S, rng) for S in (22, 28, 34) for _ in range(3)]
        self.dead = [sprite_dead(S, rng) for S in (24, 30, 36) for _ in range(3)]
        self.reeds = [sprite_reed(S, rng) for S in (22, 28) for _ in range(4)]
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
        self.n1 = fbm((h4, w4), [34, 15, 7], 201, [1, .6, .3])
        self.n2 = fbm((h4, w4), [26, 11], 202, [1, .6])
        self.dland = (ndi.distance_transform_edt(self.pid > 0) * 4).astype(np.float32)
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
    prov = None
    gb = bbox
    ids = M.ids[pid]
    x0, y0, x1, y1 = bbox if bbox else (0, 0, W, H)
    xs, ys = grid_pts(rng, x0, y0, x1, y1, spacing)
    ok = (M.at(M.pid, xs, ys) == ids) & (M.at(M.dland, xs, ys) > margin) & (M.at(M.dkeep, xs, ys) > keep)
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
    ang = math.radians(rot_deg); ca, sa = math.cos(ang), math.sin(ang)
    cols = [(206, 190, 98), (186, 176, 84), (162, 168, 78), (214, 170, 84), (150, 120, 76), (178, 196, 108), (220, 204, 132)]
    f_ell = ell_px(cx_km, cy_km, rx_km, ry_km); n = 0
    sx, sy = size
    for gi in np.arange(-rx_km * PPK * 1.3, rx_km * PPK * 1.3, sx + 5):
        for gj in np.arange(-ry_km * PPK * 1.3, ry_km * PPK * 1.3, sy + 5):
            wj = sx * rng.uniform(.7, 1.1); hj = sy * rng.uniform(.7, 1.1)
            ox, oy = gi + rng.uniform(-6, 6), gj + rng.uniform(-5, 5)
            pts = []
            for (u, v) in ((-wj / 2, -hj / 2), (wj / 2, -hj / 2), (wj / 2, hj / 2), (-wj / 2, hj / 2)):
                pts.append((cx + (ox + u) * ca - (oy + v) * sa, cy + (ox + u) * sa + (oy + v) * ca))
            xs = np.array([p[0] for p in pts]); ys = np.array([p[1] for p in pts])
            ok = f_ell(xs, ys).all() and (M.at(M.pid, xs, ys) == M.ids[pid]).all() and (M.at(M.dkeep, xs, ys) > 6).all() and (M.at(M.dland, xs, ys) > 14).all()
            if not ok: continue
            col = cols[int(rng.integers(len(cols)))]
            d.polygon(pts, fill=col, outline=tuple(int(c * .55) for c in col))
            dk = tuple(int(c * .78) for c in col)
            k_ = int(hj // 6)
            for t_ in range(1, k_):
                v = -hj / 2 + hj * t_ / k_
                a_ = (cx + (ox - wj / 2 + 2) * ca - (oy + v) * sa, cy + (ox - wj / 2 + 2) * sa + (oy + v) * ca)
                b_ = (cx + (ox + wj / 2 - 2) * ca - (oy + v) * sa, cy + (ox + wj / 2 - 2) * sa + (oy + v) * ca)
                d.line([a_, b_], fill=dk, width=1)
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
        g = p["_geom"].bounds; a = px(g[0], g[3]); b = px(g[2], g[1]); bbox[p["id"]] = (a[0], a[1], b[0], b[1])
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
    for gi in np.arange(-130, 130, 21):
        for gj in np.arange(-90, 90, 21):
            x, y = cx + gi, cy + gj + (10 if int(gi / 21) % 2 else 0)
            if f_s(np.array([x]), np.array([y]))[0] and M.at(M.pid, np.array([x]), np.array([y]))[0] == M.ids["fort"] and M.at(M.dkeep, np.array([x]), np.array([y]))[0] > 24:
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
    fx, fy = grid_pts(rng, *px(86, 214), *px(150, 156), 9)
    inz = ell_px(118, 184, 34, 24)
    for x, y in zip(fx, fy):
        if not inz(np.array([x]), np.array([y]))[0]: continue
        if M.at(M.pid, np.array([x]), np.array([y]))[0] != M.ids["pr"] or M.at(M.dkeep, np.array([x]), np.array([y]))[0] < 10: continue
        col = [(150, 90, 190), (210, 120, 200), (240, 236, 250), (120, 90, 200)][int(rng.integers(4))]
        r = rng.uniform(1.4, 2.4); d.ellipse([x - r, y - r, x + r, y + r], fill=col)
    if canopy:
        ov = Image.new("RGBA", base.size, (0, 0, 0, 0)); d_ = ImageDraw.Draw(ov)
        for (x, y, r) in canopy:
            d_.ellipse([x - r, y - r, x + r, y + r], fill=(24, 52, 36, 80))
        ov = ov.filter(ImageFilter.GaussianBlur(11))
        base.paste(ov, (0, 0), ov)
    stamp(base, items)
    log(f"декор: {len(items)} спрайтов, полей {nf}, кроны {len(canopy)}")

# ------------------------------------------------------------------ значки (км-координаты, тень вниз-вправо)
SH_OFF = (0.55, -0.75)
class Art:
    def __init__(self): self.items = []
    def poly(self, pts, fc, ec=INK, lw=1.3, a=1.0, sh=True): self.items.append(("p", pts, fc, ec, lw, a, sh))
    def line(self, pts, lw=1.4, c=INK, a=1.0): self.items.append(("l", pts, lw, c, a))
    def flush(self, ax, z):
        for it in self.items:
            if it[0] == "p" and it[6]:
                pts = [(x + SH_OFF[0], y + SH_OFF[1]) for x, y in it[1]]
                ax.add_patch(MPoly(pts, closed=True, fc="#10200c", ec="none", alpha=.26 * it[5], zorder=z - 0.02))
        for it in self.items:
            if it[0] == "p":
                ax.add_patch(MPoly(it[1], closed=True, fc=it[2], ec=it[3], lw=it[4] * PT, alpha=it[5], zorder=z, joinstyle="round"))
            else:
                ax.plot([q[0] for q in it[1]], [q[1] for q in it[1]], color=it[3], lw=it[2] * PT, alpha=it[4], zorder=z + 0.01, solid_capstyle="round", solid_joinstyle="round")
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
def lw(v): return v * PT


def _avoid_list(L, Ly):
    avoid = []
    for p in L["places"]:
        if not R.show_in_country(p) or p["type"] == "область": continue
        if p["type"] in ("столица провинции", "город", "малый город", "узел подъёма", "храм", "маяк"):
            rad = 13.0 if is_imperial(p) else (11.0 if is_prov_capital(p) else (7.8 if p["type"] in ("город", "малый город") else 6.5))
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
    gx, gy = np.meshgrid(np.arange(X0 + 20, X1 - 20, 15.5), np.arange(Y0 + 20, Y1 - 20, 12.5))
    gx = gx + rng.uniform(-6, 6, gx.shape) + (np.arange(gx.shape[0])[:, None] % 2) * 7; gy = gy + rng.uniform(-4, 4, gy.shape)
    ok = shapely.contains_xy(sea_zone, gx.ravel(), gy.ravel())
    segs = []; cols = []
    for x, y in zip(gx.ravel()[ok], gy.ravel()[ok]):
        w_ = rng.uniform(3.2, 5.6); t = np.linspace(0, 1, 14)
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
        chain = r["id"] == "tsepnoy_most_road"
        rail = "#3a3a44" if chain else "#5a3a1c"; plank = "#8a6a44" if chain else "#a98154"
        hw = 1.3 if chain else 1.0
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
            ax.add_patch(Circle((c[0], c[1]), 2.1 if chain else 1.5, fc="#d9c8a0", ec=INK, lw=lw(1.8), zorder=5.9))
    lc = pl["luch"]
    ax.add_patch(Circle((lc["x"], lc["y"]), 5.5, fc="#d9b8ff", ec="none", alpha=.30, zorder=5.5))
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
            r_ = gsize(p) / PPK * iscale(p) * (0.62 if cap else 0.60)
            ix_, iy_ = ipos(p)
            ax.add_patch(Circle((ix_, iy_ + (0 if cap else 0.15 * r_)), r_, fc="#fbf2d6", ec="none", alpha=.50, zorder=7.0))
    for i, p in enumerate(sorted(shown, key=lambda q: -q["y"])):
        q_ = dict(p); q_["x"], q_["y"] = ipos(p)
        glyph(A2, q_, gsize(p) / PPK * iscale(p), seed=i)
    A2.flush(ax, 8.0)
    # указатели от смещённых иконок к истинной точке места
    for p in shown:
        a_ = ICON_ADJ.get(p["id"])
        if a_ and (abs(a_["dx"]) + abs(a_["dy"])) > 1e-6:
            gx_, gy_ = ipos(p)
            ax.plot([p["x"], gx_], [p["y"], gy_], color=INK2, lw=lw(1.4), alpha=.9, zorder=7.8, solid_capstyle="round")
            ax.add_patch(Circle((p["x"], p["y"]), 0.9, fc=INK2, ec="#fbf2d6", lw=lw(1.0), zorder=7.85))
    for p in shown:
        if p.get("hanging"):
            ix_, iy_ = ipos(p)
            ax.add_patch(Circle((ix_, iy_), 2.4 + gsize(p) / PPK * iscale(p) * .55, fc="none", ec="#14688f", lw=lw(2.0), ls=(0, (2, 2)), zorder=7.9))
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
    lx0, lx1, ly0, ly1 = 779, 891, 18, 198
    ax.add_patch(FancyBboxPatch((lx0 + .8, ly0 - 1.0), lx1 - lx0, ly1 - ly0, boxstyle="round,pad=0,rounding_size=2.5", fc="#1a1208", ec="none", alpha=.28, zorder=20.2))
    ax.add_patch(FancyBboxPatch((lx0, ly0), lx1 - lx0, ly1 - ly0, boxstyle="round,pad=0,rounding_size=2.5", fc="#f7ebc9", ec=INK, lw=lw(3.2), zorder=20.5, alpha=.97))
    ax.add_patch(FancyBboxPatch((lx0 + 2.4, ly0 + 2.4), lx1 - lx0 - 4.8, ly1 - ly0 - 4.8, boxstyle="round,pad=0,rounding_size=1.6", fc="none", ec="#8a5a2a", lw=lw(1.3), zorder=20.6))
    ax.text((lx0 + lx1) / 2, ly1 - 9.5, "Условные знаки", fontproperties=FP(F_TITLE, 44), color="#2a1608", ha="center", va="center", zorder=21)
    ax.plot([lx0 + 12, lx1 - 12], [ly1 - 18.0, ly1 - 18.0], color="#8a5a2a", lw=lw(1.3), zorder=21)
    A = Art(); ent = [("fort", "столица провинции", "Столица империи", 70),
                      ("prichal", "столица провинции", "Столица региона", 56),
                      (None, "город", "Город", 40), (None, "малый город", "Малый город", 32),
                      (None, "деревня", "Деревня", 17), (None, "руины", "Руины", 26),
                      (None, "висячее/высотное", "Висячее место", 24), (None, "узел подъёма", "Узел подъёма", 28)]
    yy = ly1 - 27.0; step = 9.9
    rowoff = lambda i: (i * 13.6 if i <= 2 else 2 * 13.6 + (i - 2) * step)   # две первые строки (столицы) выше остальных
    for i, (pid_, t_, label, u) in enumerate(ent):
        y = yy - rowoff(i)
        pp_ = {"x": lx0 + 12, "y": y - 1.0, "type": t_, "id": pid_ or ""}
        u_ = u / PPK; mh_ = (12.8, 11.6)[i] if i < 2 else 9.3
        for _ in range(6):   # значок легенды вписывается в свою строку (не наезжает на соседние строки и подпись)
            A2 = Art(); glyph(A2, pp_, u_, seed=i + 2)
            bb_ = OC.art_items_geom(A2.items, lambda a, b: (a, b), stroke=0).bounds
            w_, h_ = bb_[2] - bb_[0], bb_[3] - bb_[1]
            k_ = min(1.0, 16.0 / max(w_, 1e-6), mh_ / max(h_, 1e-6))
            if k_ > 0.985: break
            u_ *= k_ * 0.98
        A2 = Art(); glyph(A2, pp_, u_, seed=i + 2)
        bb_ = OC.art_items_geom(A2.items, lambda a, b: (a, b), stroke=0).bounds
        pp_["x"] += (lx0 + 12) - (bb_[0] + bb_[2]) / 2; pp_["y"] += y - (bb_[1] + bb_[3]) / 2
        glyph(A, pp_, u_, seed=i + 2)
        ax.text(lx0 + 22, y, label, fontproperties=FP(F_R, 31), color="#24130a", ha="left", va="center", zorder=21)
    A.flush(ax, 21.0)
    y = yy - rowoff(len(ent))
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
def main():
    L = R.load()
    provs = L["_prov"]
    land = unary_union([p["_geom"] for p in L["provinces"]])
    geo = dict(land=land, plateau=L["_plateau"], provs=provs)
    log(f"полотно {W}x{H}px, {PPK} px/км")
    Ly = plan_labels(L)
    log(f"подписи: {len(Ly.names)} объектов + {len(Ly.prov_names)} провинций; не поместились: {Ly.skipped}")
    conf, rep = audit_country(L, Ly)
    os.makedirs(os.path.join(HERE, "overlap-check"), exist_ok=True)
    open(os.path.join(HERE, "overlap-check", "report-country.txt"), "w", encoding="utf-8").write(rep + "\n")
    if "--audit" in sys.argv:
        shown = [q for q in L["places"] if R.show_in_country(q) and q["type"] != "область"]
        icons = [dict(id=q["id"], name=q["name"], geom=ICON_ADJ[q["id"]]["geom"]) for q in shown]
        names = [dict(text=n["text"], rect=n["rect"], leader=n["leader"], pad=(6, 4)) for n in Ly.names] + [dict(text=n["text"], rect=n["rect"], leader=None, pad=(8, 5)) for n in Ly.prov_names]
        src = os.path.join(HERE, "country-art.png")
        if os.path.exists(src):
            OC.debug_overlay(src, icons, names, conf, "/tmp/rr/dbg-country.jpg", scale=0.4)
        return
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

if __name__ == "__main__":
    main()
