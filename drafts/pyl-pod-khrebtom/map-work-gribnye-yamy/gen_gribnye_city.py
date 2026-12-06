#!/usr/bin/env python3
"""Generate cities/gribnye-yamy-city.json — local metres, x east, y north.
Origin = regional gribnye (116, 160). North up, unrotated.
v2: wide window like Poludenka (580×450 m). Tract enters from NNE (Brod)
and leaves SE (Nit), with a westward hook so the village fills the sheet.
Seed 61. Does not touch layout.json or other city JSONs.
"""
import json, math, random
from pathlib import Path
import numpy as np
from shapely.geometry import Polygon, LineString, Point, box
from shapely.ops import unary_union, nearest_points
from shapely import affinity

OUT = Path("/workspace/new-campaign/map-system/cities/gribnye-yamy-city.json")
rng = random.Random(61)

# Same window as Полуденка v6 — series sheet 2825×1332, map ≈52%
EXTENT = [-300.0, 280.0, -228.0, 222.0]
XM0, XM1, YM0, YM1 = EXTENT
FRAME = box(XM0, YM0, XM1, YM1)

def catmull_rom(pts, n_per_seg=28, alpha=0.5):
    arr = [np.asarray(p, dtype=float) for p in pts]
    if len(arr) < 3:
        return [(float(p[0]), float(p[1])) for p in arr]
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
    return out

# Tract: enter heading 210° (from NNE), hook west, leave heading 145° (SE)
# v3: shifted east so the village sits in the window, not only in the left half
DX = 70.0
UX_SE, UY_SE = math.sin(math.radians(145)), math.cos(math.radians(145))
EX, EY = 175.0 + DX, -228.0
NX, NY = 70.0 + DX, 222.0
CTRL = [
    (NX + math.sin(math.radians(30)) * 100, NY + math.cos(math.radians(30)) * 100),
    (NX, NY),
    (20.0 + DX, 145.0),
    (-45.0 + DX, 70.0),
    (-85.0 + DX, 5.0),
    (-55.0 + DX, -65.0),
    (20.0 + DX, -125.0),
    (EX - UX_SE * 55, EY - UY_SE * 55),
    (EX, EY),
    (EX + UX_SE * 100, EY + UY_SE * 100),
]
_raw = catmull_rom(CTRL, 32)
# densify table, set s=0 at the western bulge (village heart)
_acc = [0.0]
for i in range(1, len(_raw)):
    _acc.append(_acc[-1] + math.hypot(_raw[i][0] - _raw[i - 1][0], _raw[i][1] - _raw[i - 1][1]))
_i0 = min(range(len(_raw)), key=lambda i: math.hypot(_raw[i][0] - (-85.0 + DX), _raw[i][1] - 5.0))
S0 = _acc[_i0]
TRACT_TAB = [(_acc[i] - S0, _raw[i][0], _raw[i][1]) for i in range(len(_raw))]

def _tan(i):
    if i <= 0:
        return (TRACT_TAB[1][1] - TRACT_TAB[0][1], TRACT_TAB[1][2] - TRACT_TAB[0][2])
    if i >= len(TRACT_TAB) - 1:
        return (TRACT_TAB[-1][1] - TRACT_TAB[-2][1], TRACT_TAB[-1][2] - TRACT_TAB[-2][2])
    return (TRACT_TAB[i + 1][1] - TRACT_TAB[i - 1][1], TRACT_TAB[i + 1][2] - TRACT_TAB[i - 1][2])

def heading(s):
    if s <= TRACT_TAB[0][0]:
        dx, dy = _tan(0)
    elif s >= TRACT_TAB[-1][0]:
        dx, dy = _tan(len(TRACT_TAB) - 1)
    else:
        for i in range(len(TRACT_TAB) - 1):
            if TRACT_TAB[i][0] <= s <= TRACT_TAB[i + 1][0]:
                dx, dy = _tan(i)
                break
    return math.atan2(dx, dy)

def on_tract(s):
    if s <= TRACT_TAB[0][0]:
        s0, x0, y0 = TRACT_TAB[0]; s1, x1, y1 = TRACT_TAB[1]
    elif s >= TRACT_TAB[-1][0]:
        s0, x0, y0 = TRACT_TAB[-2]; s1, x1, y1 = TRACT_TAB[-1]
    else:
        for i in range(len(TRACT_TAB) - 1):
            if TRACT_TAB[i][0] <= s <= TRACT_TAB[i + 1][0]:
                s0, x0, y0 = TRACT_TAB[i]; s1, x1, y1 = TRACT_TAB[i + 1]
                break
    t = 0 if s1 == s0 else (s - s0) / (s1 - s0)
    return (x0 + t * (x1 - x0), y0 + t * (y1 - y0))

def along(s, n):
    x, y = on_tract(s)
    a = heading(s)
    return (x + n * (-math.cos(a)), y + n * (math.sin(a)))

def sn_of(x, y):
    best_s, best_d, best = 0, 1e9, (0, 0)
    for s, tx, ty in TRACT_TAB[::2]:
        d = (x - tx) ** 2 + (y - ty) ** 2
        if d < best_d:
            best_d, best_s, best = d, s, (tx, ty)
    for s in [best_s + k * 1.0 for k in range(-16, 17)]:
        tx, ty = on_tract(s)
        d = (x - tx) ** 2 + (y - ty) ** 2
        if d < best_d:
            best_d, best_s, best = d, s, (tx, ty)
    a = heading(best_s)
    n = (x - best[0]) * (-math.cos(a)) + (y - best[1]) * (math.sin(a))
    return best_s, n

def as_polys(g):
    if g is None or g.is_empty:
        return []
    if g.geom_type == "Polygon":
        return [g]
    if hasattr(g, "geoms"):
        return [q for q in g.geoms if q.geom_type == "Polygon" and q.area > 0]
    return []

def pts_of(g):
    if g is None or g.is_empty:
        return []
    if g.geom_type == "MultiPolygon":
        g = max(g.geoms, key=lambda q: q.area)
    c = list(g.exterior.coords)
    if c and c[0] == c[-1]:
        c = c[:-1]
    return [[p[0], p[1]] for p in c]

def rotbox_pts(cx, cy, w, h, ang_deg):
    g = affinity.rotate(Polygon([
        (cx - w / 2, cy - h / 2), (cx + w / 2, cy - h / 2),
        (cx + w / 2, cy + h / 2), (cx - w / 2, cy + h / 2)
    ]), ang_deg, origin=(cx, cy))
    return pts_of(g)

def jitter_building(cx, cy, w, h, ang_deg, j=0.7):
    corners = []
    for sx, sy in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)):
        corners.append((cx + sx * w + rng.uniform(-j, j), cy + sy * h + rng.uniform(-j, j)))
    g = affinity.rotate(Polygon(corners), ang_deg, origin=(cx, cy))
    return pts_of(g)

def smooth_blob(cx, cy, rx, ry, n=22, j=0.28, ang_deg=0, seed=None):
    r = random.Random(seed) if seed is not None else rng
    pts = []
    for i in range(n):
        a = 2 * math.pi * i / n
        k = 1 + r.uniform(-j, j)
        pts.append((cx + math.cos(a) * rx * k, cy + math.sin(a) * ry * k))
    g = affinity.rotate(Polygon(pts).buffer(1.2).buffer(-1.2), ang_deg, origin=(cx, cy))
    if g.is_empty:
        g = affinity.rotate(Polygon(pts), ang_deg, origin=(cx, cy))
    if g.geom_type == "MultiPolygon":
        g = max(g.geoms, key=lambda q: q.area)
    return pts_of(g)

def wave_ring(coords, amp=6.0, waves=5, seed=3):
    r = random.Random(seed)
    ring = LineString(coords + [coords[0]] if coords[0] != coords[-1] else coords)
    ph = r.uniform(0, 2 * math.pi)
    pts = []
    L = ring.length
    n = max(24, int(L / 4))
    for i in range(n):
        t = i / n
        p = ring.interpolate(t * L)
        d = 0.6
        p0 = ring.interpolate((t * L - d) % L)
        p1 = ring.interpolate((t * L + d) % L)
        tx, ty = p1.x - p0.x, p1.y - p0.y
        ln = math.hypot(tx, ty) or 1
        nx, ny = -ty / ln, tx / ln
        off = amp * math.sin(t * waves * 2 * math.pi + ph) + r.uniform(-amp * 0.35, amp * 0.35)
        pts.append((p.x + nx * off, p.y + ny * off))
    g = Polygon(pts).buffer(2.0).buffer(-2.0)
    if g.is_empty:
        g = Polygon(pts).buffer(0)
    if g.geom_type == "MultiPolygon":
        g = max(g.geoms, key=lambda q: q.area)
    return pts_of(g)

def pack_widths(total, n, lo, hi, seed):
    r = random.Random(seed)
    w = [r.uniform(lo, hi) for _ in range(n)]
    sc = total / sum(w)
    return [x * sc for x in w]

# ---------- civic along the hook ----------
# side +1 = left of travel, -1 = right. After the hook, left is generally "inside".
# Pits are WEST of the western bulge: at mid-hook heading ~210°, left is east, so pits are n<0 (right / west).
S_START, S_END = -200.0, 210.0
CIVIC_SPEC = [
    (-165, 16, +1, "inn"),
    (-70, 14, +1, "starosta"),
    (-20, 18, -1, "market"),
    (25, 14, +1, "warehouse"),
    (55, 14, -1, "dryer"),
    (100, 13, +1, "forge"),
    (140, 16, -1, "pit_yard"),
]
FRONT = 14.0
TARGET_YARDS = 25

def civic_at(side, s, half):
    for cs, ch, cside, kind in CIVIC_SPEC:
        if cside == side and abs(s - cs) < (half + ch + 2):
            return kind
    return None

def plot_quad(s_mid, half, side, depth, front, skew=0.0):
    return [
        list(along(s_mid - half, side * front)),
        list(along(s_mid + half, side * front)),
        list(along(s_mid + half + skew, side * (front + depth))),
        list(along(s_mid - half + skew, side * (front + depth))),
    ]

def side_slots(side):
    blocked = [(cs - ch - 3, cs + ch + 3) for cs, ch, cside, _ in CIVIC_SPEC if cside == side]
    blocked.sort()
    segs, cur = [], S_START
    for a, b in blocked:
        if a > cur + 16:
            segs.append((cur, a))
        cur = max(cur, b)
    if S_END - cur > 16:
        segs.append((cur, S_END))
    return [(a, b) for a, b in segs if (b - a) >= 14]

def fill_yards():
    yards = []
    r = random.Random(19)
    plan = [(+1, 13, 21), (-1, 12, 22)]
    for side, want, seed in plan:
        segs = side_slots(side)
        total = sum(b - a for a, b in segs)
        left = want
        counts = []
        for i, (a, b) in enumerate(segs):
            if i == len(segs) - 1:
                counts.append(left)
            else:
                c = int(round(want * (b - a) / total))
                c = max(1 if (b - a) >= 16 else 0, min(c, left - (len(segs) - i - 1)))
                counts.append(c)
                left -= c
        placed = 0
        for (a, b), c in zip(segs, counts):
            if c <= 0:
                continue
            gap = 0.9
            usable = (b - a) - gap * (c - 1)
            widths = pack_widths(usable, c, 13.5, 22.0, seed + int(a) + 3)
            pos = a
            for w in widths:
                if pos + w > b + 0.4:
                    w = max(12.0, b - pos)
                half = w / 2
                s_mid = pos + half
                depth = r.uniform(26, 38)
                skew = r.uniform(-3.8, 3.8)
                front = FRONT + r.uniform(-0.5, 1.3)
                pts = plot_quad(s_mid, half * 0.96, side, depth, front, skew)
                poly = Polygon(pts)
                if not poly.is_valid:
                    poly = poly.buffer(0)
                if poly.is_empty or poly.area < 70:
                    pos += w + gap
                    continue
                if poly.geom_type != "Polygon":
                    poly = max(as_polys(poly), key=lambda q: q.area)
                yards.append({
                    "s": s_mid, "side": side, "half": half,
                    "depth": depth, "front": front, "poly": pts_of(poly),
                })
                placed += 1
                pos += w + gap
        print(f"side {side:+d}: placed {placed}/{want}", flush=True)
    return yards

yards_raw = fill_yards()
print("yards raw", len(yards_raw), flush=True)

def house_for_plot(rec):
    s, side, half, depth, front = rec["s"], rec["side"], rec["half"], rec["depth"], rec["front"]
    setback = rng.uniform(4.5, 8.0)
    hx, hy = along(s + rng.uniform(-half * 0.25, half * 0.25),
                   side * (front + setback + rng.uniform(0, 2)))
    ang = math.degrees(heading(s)) + rng.uniform(-8, 8)
    bw, bh = rng.uniform(7.2, 8.8), rng.uniform(9.0, 11.5)
    house = jitter_building(hx, hy, bw, bh, ang, j=0.55)
    hp = Polygon(house)
    plot = Polygon(rec["poly"])
    if not plot.buffer(-1.2).contains(hp):
        c = plot.centroid
        for k in (0.9, 0.8, 0.72):
            house = jitter_building(c.x + (hx - c.x) * 0.4, c.y + (hy - c.y) * 0.4,
                                    bw * k, bh * k, ang, j=0.4)
            hp = Polygon(house)
            if plot.buffer(-0.8).contains(hp):
                break
    rec["house"] = house
    if rng.random() < 0.82:
        rear_n = side * (front + depth - rng.uniform(4, 7))
        sx, sy = along(s + rng.uniform(-half * 0.35, half * 0.35), rear_n)
        shed = jitter_building(sx, sy, rng.uniform(4.5, 6.5), rng.uniform(5.5, 7.5),
                               ang + rng.uniform(-15, 15), j=0.4)
        if plot.buffer(-0.6).contains(Polygon(shed)) and not Polygon(shed).intersects(hp.buffer(1.0)):
            rec["shed"] = shed
    rec["has_garden"] = rng.random() < 0.82
    rec["has_cattle"] = False
    return rec

yards = [house_for_plot(y) for y in yards_raw]
cands = [y for y in yards if y.get("shed") and y["depth"] > 28]
rng.shuffle(cands)
for y in cands[:3]:
    y["has_cattle"] = True
print("final yards", len(yards), "cattle", sum(1 for y in yards if y.get("has_cattle")), flush=True)

def civic_poly(s, side, w, h, n_off, ang_off=0):
    cx, cy = along(s, side * n_off)
    ang = math.degrees(heading(s)) + ang_off
    return jitter_building(cx, cy, w, h, ang, j=0.45), (cx, cy)

# Civic buildings noticeably larger than an izba (~8×10 before the 1.3–1.5× enlarge)
landmarks = {}
landmarks["inn"] = {"poly": civic_poly(-165, +1, 14, 22, 24, 4)[0], "label": "Постоялый двор «Сырой полог»"}
landmarks["starosta"] = {"poly": civic_poly(-70, +1, 12.5, 17, 23, -3)[0], "label": "Старшин двор"}
mk_s, mk_side = -20, -1
landmarks["market"] = {"poly": civic_poly(mk_s, mk_side, 16, 20, 24, 5)[0], "label": "Ссыпной двор «Споровая мера»"}
landmarks["plaza"] = {"poly": smooth_blob(*along(mk_s, mk_side * 11), 20, 13, n=16, j=0.14,
                                          ang_deg=math.degrees(heading(mk_s)), seed=8)}
landmarks["warehouse"] = {"poly": civic_poly(25, +1, 13, 18, 23, 2)[0], "label": "Казённый склад под печатью"}
landmarks["dryer"] = {"poly": civic_poly(55, -1, 11, 24, 26, 10)[0], "label": "Общая сушильня"}
landmarks["forge"] = {"poly": civic_poly(100, +1, 12, 16, 23, -6)[0], "label": "Кузня и колёсная"}
landmarks["pit_yard"] = {"poly": civic_poly(140, -1, 14, 18, 25, 8)[0], "label": "Ямный двор"}

# ---------- two pit fields (the visual heart) + ravine ----------
# West of the western bulge. Fields are organic "quilt" patches of substrate.
pit_field_a = {  # main, numbered 8 — north-west terrace
    "poly": wave_ring(smooth_blob(-160 + 50, 25, 56, 40, n=20, j=0.16, ang_deg=-18, seed=40),
                      amp=4.0, waves=5, seed=40),
    "kind": "main",
}
pit_field_b = {  # second field, slightly south, unnumbered mouths
    "poly": wave_ring(smooth_blob(-150 + 50, -80, 50, 36, n=18, j=0.17, ang_deg=16, seed=41),
                      amp=3.6, waves=4, seed=41),
    "kind": "south",
}
fa, fb = Polygon(pit_field_a["poly"]), Polygon(pit_field_b["poly"])

def oval_mouth(cx, cy, rx, ry, ang, seed):
    # slightly rectangular-oval: start with a rounded box, then blob a little
    g = affinity.rotate(
        Polygon([
            (cx - rx, cy - ry * 0.72), (cx - rx * 0.72, cy - ry),
            (cx + rx * 0.72, cy - ry), (cx + rx, cy - ry * 0.72),
            (cx + rx, cy + ry * 0.72), (cx + rx * 0.72, cy + ry),
            (cx - rx * 0.72, cy + ry), (cx - rx, cy + ry * 0.72),
        ]).buffer(0.8), ang, origin=(cx, cy))
    if g.geom_type == "MultiPolygon":
        g = max(g.geoms, key=lambda q: q.area)
    return pts_of(g)

def place_pits_in(field_g, n, seed, kind_field):
    r = random.Random(seed)
    minx, miny, maxx, maxy = field_g.bounds
    pits, tries = [], 0
    while len(pits) < n and tries < 220:
        tries += 1
        cx, cy = r.uniform(minx, maxx), r.uniform(miny, maxy)
        rx, ry = r.uniform(7.2, 10.5), r.uniform(5.2, 7.4)
        if r.random() < 0.35:
            rx, ry = ry, rx  # some more square
        ang = r.uniform(-25, 25)
        if not field_g.buffer(-max(2.5, rx * 0.35)).contains(Point(cx, cy)):
            continue
        mouth = oval_mouth(cx, cy, rx, ry, ang, seed + len(pits))
        mg = Polygon(mouth)
        if any(mg.buffer(2.4).intersects(Polygon(p["poly"])) for p in pits):
            continue
        roof_kind = r.choice(["lean", "lean", "turf", "gable"])
        # roof covers ~55% of the mouth, offset toward the village (east)
        rcx, rcy = cx + r.uniform(1.2, 2.8), cy + r.uniform(-0.8, 0.8)
        if roof_kind == "lean":
            rw, rh = rx * 1.55, ry * 1.05
        elif roof_kind == "turf":
            rw, rh = rx * 1.45, ry * 1.15
        else:
            rw, rh = rx * 1.35, ry * 1.20
        roof_pts = rotbox_pts(rcx, rcy, rw, rh, ang + r.uniform(-8, 8))
        # vent at the uphill / west lip, not hidden under the roof
        vx, vy = cx - r.uniform(2.0, 4.0), cy + r.uniform(-1.5, 1.5)
        pits.append({
            "poly": mouth, "c": [cx, cy], "roof": roof_pts,
            "roof_kind": roof_kind, "vent": [vx, vy],
            "kind": "work", "field": kind_field, "ang": ang,
        })
    return pits

pits = place_pits_in(fa, 13, 50, "main") + place_pits_in(fb, 9, 60, "south")
print("pits", len(pits), "in A/B", sum(p["field"]=="main" for p in pits), sum(p["field"]=="south" for p in pits), flush=True)

# ravine west of the fields, local ledge (not the distant plateau)
rav_pts = wave_ring(smooth_blob(-225 + 50, -25, 38, 95, n=22, j=0.18, ang_deg=8, seed=7),
                    amp=5.5, waves=5, seed=7)
ravine = {"poly": rav_pts}
rav_g = Polygon(rav_pts)

# spring on the east (village) bank of the ravine, mid
spr_x, spr_y = -188.0 + 50, -12.0
# snap onto the bank
nb = nearest_points(rav_g.boundary, Point(spr_x, spr_y))[0]
# pull slightly inside the ravine
c = rav_g.centroid
vx, vy = c.x - nb.x, c.y - nb.y
L = math.hypot(vx, vy) or 1
spr_x, spr_y = nb.x + vx / L * 4.0, nb.y + vy / L * 4.0
# stream downhill along the floor, generally SW
stream = [[spr_x, spr_y]]
sx, sy = spr_x, spr_y
rrs = random.Random(13)
for k in range(1, 8):
    sx += rrs.uniform(-8, -3)
    sy += rrs.uniform(-12, -5)
    if rav_g.contains(Point(sx, sy)) or rav_g.buffer(4).contains(Point(sx, sy)):
        stream.append([sx, sy])
    else:
        # stay inside
        p = rav_g.interpolate(rav_g.exterior.project(Point(sx, sy)))  # not ideal
        # walk toward centroid then south-west
        q = Point(c.x * 0.3 + sx * 0.7, c.y * 0.3 + sy * 0.7)
        if rav_g.contains(q):
            stream.append([q.x, q.y])
            sx, sy = q.x, q.y
spring = {"c": [spr_x, spr_y], "r": 3.6, "seep": stream, "stream": stream}

# old pits — quiet cluster further SW, aside, not by the cemetery
old_pits = []
for i, (cx, cy, rx, ry) in enumerate([
    (-255 + 50, -95, 6.8, 5.2),
    (-238 + 50, -118, 8.4, 6.0),
    (-268 + 50, -125, 6.0, 4.8),
    (-248 + 50, -142, 7.2, 5.4),
    (-230 + 50, -100, 5.6, 4.4),
    (-262 + 50, -108, 5.0, 4.0),
]):
    ang = rng.uniform(-25, 25)
    old_pits.append({"poly": smooth_blob(cx, cy, rx, ry, n=13, j=0.30, ang_deg=ang, seed=80 + i),
                     "c": [cx, cy], "kind": "old", "ang": ang})

# compost on the terrace between yards and pit fields
compost = []
for cx, cy, rx, ry, seed in [(-110 + 55, 5, 7.5, 5.5, 11), (-118 + 55, -40, 8.0, 6.0, 12), (-100 + 55, -85, 6.4, 5.0, 13)]:
    compost.append({"poly": smooth_blob(cx, cy, rx, ry, n=12, j=0.22, seed=seed), "c": [cx, cy]})

cellars = []
for s, n, ang in [(-50, 24, 8), (15, 26, -6), (40, -24, 10), (90, 24, 4)]:
    cx, cy = along(s, n)
    cellars.append({"poly": rotbox_pts(cx, cy, 4.4, 3.4, math.degrees(heading(s)) + ang), "c": [cx, cy]})

woodpiles = []
for s, n in [(-90, 22), (115, 24), (70, -30), (-130, 18)]:
    cx, cy = along(s, n)
    woodpiles.append({"poly": rotbox_pts(cx, cy, 5.2, 3.2, math.degrees(heading(s)) + rng.uniform(-20, 20)), "c": [cx, cy]})

yard_dryers = []
for s, n, w, h in [(40, -30, 6.0, 8.0), (155, -32, 5.5, 7.2), (-110, 26, 5.6, 7.0)]:
    cx, cy = along(s, n)
    yard_dryers.append({
        "poly": jitter_building(cx, cy, w, h, math.degrees(heading(s)) + rng.uniform(-12, 12), j=0.35),
        "c": [cx, cy],
    })

# extra vents stand on the field lips (conventional signs); avoid the numbered typical vent
extra_vents = []
for p in pits:
    if p["field"] == "south" or rng.random() < 0.35:
        if p.get("vent"):
            extra_vents.append({"c": list(p["vent"]), "r": 1.15})

# paddock — modest, east of the mid-north street (not a large pasture)
paddock = {"poly": wave_ring(
    smooth_blob(40 + 120, 70, 32, 22, n=16, j=0.16, ang_deg=-20, seed=17),
    amp=3.0, waves=4, seed=17)}

# copse patches at the edges (the "quilt" of groves, not grain fields)
copse = [
    {"poly": smooth_blob(240, -90, 38, 26, n=18, j=0.22, ang_deg=18, seed=18)},
    {"poly": smooth_blob(230, -155, 24, 18, n=14, j=0.2, ang_deg=-12, seed=19)},
    {"poly": smooth_blob(-250, 165, 34, 24, n=16, j=0.22, ang_deg=30, seed=21)},
    {"poly": smooth_blob(250, 50, 28, 18, n=14, j=0.2, ang_deg=-8, seed=22)},
    {"poly": smooth_blob(200, 180, 22, 16, n=14, j=0.2, ang_deg=12, seed=23)},
    {"poly": smooth_blob(-215, 205, 20, 14, n=14, j=0.22, ang_deg=-20, seed=24)},
    {"poly": smooth_blob(-282, 70, 26, 18, n=16, j=0.22, ang_deg=18, seed=25)},
    {"poly": smooth_blob(-255, -175, 32, 22, n=16, j=0.24, ang_deg=10, seed=26)},
    {"poly": smooth_blob(-160, -210, 22, 16, n=14, j=0.2, ang_deg=-15, seed=27)},
    {"poly": smooth_blob(30, -215, 24, 16, n=14, j=0.22, ang_deg=8, seed=28)},
    {"poly": smooth_blob(195, -215, 20, 14, n=14, j=0.2, ang_deg=-10, seed=29)},
    {"poly": smooth_blob(268, 145, 20, 14, n=14, j=0.2, ang_deg=14, seed=30)},
    {"poly": smooth_blob(-290, -40, 18, 14, n=12, j=0.22, ang_deg=25, seed=35)},
    {"poly": smooth_blob(-248, 18, 22, 16, n=14, j=0.22, ang_deg=-12, seed=36)},
    {"poly": smooth_blob(-258, -85, 20, 15, n=14, j=0.22, ang_deg=16, seed=37)},
    {"poly": smooth_blob(-232, 108, 16, 12, n=12, j=0.2, ang_deg=8, seed=38)},
    {"poly": smooth_blob(14, -186, 20, 15, n=14, j=0.22, ang_deg=-8, seed=39)},
    {"poly": smooth_blob(62, -208, 16, 12, n=12, j=0.2, ang_deg=12, seed=40)},
]

# cemetery — quiet NE, far from old pits, no chapel
cemetery = {"poly": wave_ring(
    smooth_blob(100 + 90, 130, 18, 13, n=14, j=0.14, ang_deg=-15, seed=20),
    amp=1.8, waves=3, seed=20)}
_cem_g = Polygon(cemetery["poly"])
_stones, _cr, _tries = [], random.Random(20), 0
_minx, _miny, _maxx, _maxy = _cem_g.bounds
while len(_stones) < 11 and _tries < 80:
    _tries += 1
    sx, sy = _cr.uniform(_minx, _maxx), _cr.uniform(_miny, _maxy)
    if not _cem_g.buffer(-1.2).contains(Point(sx, sy)):
        continue
    st = rotbox_pts(sx, sy, _cr.uniform(1.1, 1.7), _cr.uniform(1.6, 2.4), _cr.uniform(-30, 30))
    if all(Polygon(st).distance(Polygon(p)) > 1.4 for p in _stones):
        _stones.append(st)
cemetery["stones"] = _stones

# огородные лоскуты к востоку от тракта (не поля, светлые грядки)
garden_patches = []
for cx, cy, rx, ry, seed, edge in [
    # плотный карман у восточного выступа околицы (у №15)
    (130, 20, 16, 11, 31, False),
    (155, -35, 18, 12, 32, False),
    (115, -90, 14, 10, 33, False),
    (175, 15, 13, 10, 34, False),
    (210, 80, 13, 9, 35, False),
    (148, 16, 12, 9, 37, False),
    (150, 30, 11, 7, 53, False),
    (148, -8, 14, 10, 38, False),
    (198, 16, 14, 10, 39, False),
    (198, -16, 13, 9, 40, False),
    (188, -48, 14, 10, 41, False),
    (158, -68, 13, 9, 42, False),
    (216, 38, 13, 9, 43, True),
    (168, 34, 11, 7, 44, False),
    (205, -70, 12, 8, 45, True),
    # северный лоскут внутри окна, у околицы
    (-80, 200, 13, 9, 36, True),
    # краевые лоскуты — запад оврага и юг под №10, вне околицы
    (-248, 32, 13, 9, 46, True),
    (-242, -72, 12, 9, 47, True),
    (6, -190, 14, 10, 48, True),
    (50, -198, 13, 9, 49, True),
]:
    garden_patches.append({"poly": wave_ring(smooth_blob(cx, cy, rx, ry, n=12, j=0.16, seed=seed),
                                            amp=1.8, waves=3, seed=seed),
                           "edge": edge})

# пара сараев/дворов в восточном выступе околицы, среди огородов
extra_yards = []
for (cx, cy, rx, ry, ang, seed, sx, sy, sw, sh, sang) in [
    (158, -18, 11.5, 9.0, -12, 51, 157, -17, 6.4, 7.2, -18),
    (192, 2, 12.0, 9.2, 14, 52, 191, 3, 6.2, 7.0, 16),
]:
    yp = wave_ring(smooth_blob(cx, cy, rx, ry, n=10, j=0.12, ang_deg=ang, seed=seed),
                   amp=1.2, waves=3, seed=seed)
    yg = Polygon(yp)
    shed = rotbox_pts(sx, sy, sw, sh, sang)
    if not yg.buffer(-0.8).contains(Polygon(shed)):
        # сдвинуть сарай в центр двора
        shed = rotbox_pts(cx, cy, sw, sh, sang)
    extra_yards.append({"poly": yp, "shed": shed, "c": [cx, cy]})

# тропинки от тракта к загону, кладбищу, поросли и лоскутам
paths = []
def _path_from(s, n0, dest, mid=None):
    pts = [list(along(s, n0))]
    if mid:
        pts.append(list(mid))
    pts.append(list(dest))
    paths.append({"pts": pts})
_path_from(-70, 18, Polygon(paddock["poly"]).centroid.coords[0], mid=(120, 85))
_path_from(-140, 16, Polygon(cemetery["poly"]).centroid.coords[0], mid=(150, 150))
_path_from(130, 16, (220, -90), mid=(160, -100))
_path_from(20, 16, (130, 20), mid=(90, 15))
_path_from(80, -16, (155, -35))
_path_from(130, 14, (200, -160), mid=(190, -130))
_path_from(-200, -14, (-250, -175), mid=(-200, -160))
# межи восточных огородов
paths.append({"pts": [[142, 18], [168, 14], [190, 8], [200, -14]]})
paths.append({"pts": [[148, 8], [150, -20], [156, -50]]})
paths.append({"pts": [[175, 8], [185, -20], [188, -46]]})
# запад оврага и юг под №10
_path_from(-40, -16, (-248, 32), mid=(-230, 10))
paths.append({"pts": [[20, -160], [10, -180], [6, -190]]})
paths.append({"pts": [[40, -165], [50, -185], [50, -198]]})

# дальние заброшенные ямы у краёв окна — без номера, тихий фон (№23 остаётся у западного куста)
distant_old = []
for i, (cx, cy, rx, ry) in enumerate([
    (-270, 175, 7.4, 5.6),
    (-255, 150, 6.4, 5.0),
    (-285, 120, 6.0, 4.6),
    (255, -40, 6.8, 5.2),
    (240, -20, 5.6, 4.2),
    (260, -165, 6.4, 5.0),
    (-230, -200, 7.0, 5.2),
    (-90, -215, 6.2, 4.8),
    (80, -218, 5.8, 4.4),
    (270, 110, 6.0, 4.6),
]):
    ang = rng.uniform(-25, 25)
    distant_old.append({"poly": smooth_blob(cx, cy, rx, ry, n=12, j=0.30, ang_deg=ang, seed=90 + i),
                        "c": [cx, cy], "kind": "old", "ang": ang, "distant": True})

well_xy = [along(-100, 7), along(-25, 8), along(60, 7), along(150, 8), along(-140, 10), along(110, -20)]
wells = [{"c": list(p), "r": 1.35} for p in well_xy]

cattle_pens = []
for y in yards:
    if not y.get("has_cattle"):
        continue
    s, side, front, depth, half = y["s"], y["side"], y["front"], y["depth"], y["half"]
    cx, cy = along(s + half * 0.15, side * (front + depth - 7))
    cattle_pens.append({"poly": smooth_blob(cx, cy, 5.5, 4.2, n=10, j=0.16, seed=int(abs(s)) + 3),
                        "c": [cx, cy], "s": s})

# gardens
gardens = []
for y in yards:
    if not y.get("has_garden"):
        continue
    plot = Polygon(y["poly"])
    if y.get("house"):
        plot = plot.difference(Polygon(y["house"]).buffer(1.2))
    if y.get("shed"):
        plot = plot.difference(Polygon(y["shed"]).buffer(0.8))
    cx, cy = along(y["s"], y["side"] * (y["front"] + y["depth"] * 0.70))
    g = Polygon(smooth_blob(cx, cy, y["half"] * 0.62, y["depth"] * 0.22, n=10, j=0.14, seed=int(abs(y["s"] * 3))))
    g = g.intersection(plot.buffer(-0.6) if plot.geom_type != "GeometryCollection" else plot)
    for q in as_polys(g):
        if q.area > 14:
            gardens.append({"poly": pts_of(q)})

# околица как в принятой v3: новые огороды и сараи только внутри уже существующего выступа
_v3 = json.loads(Path("/tmp/rr/yamy-v3/gribnye-yamy-city.json").read_text())
oko_pts = _v3["okolina"]["pts"]
oko_g = Polygon(oko_pts)

# shrubs on the mezh and around the okolina / copses (living ground)
mezh_shrubs = []
rs_sh = random.Random(33)
# редкие кусты вдоль околицы (не через равный шаг — иначе горошек)
ring = LineString(oko_g.exterior.coords)
oc = oko_g.centroid
for _ in range(12):
    p = ring.interpolate(rs_sh.random(), normalized=True)
    vx, vy = p.x - oc.x, p.y - oc.y
    L = math.hypot(vx, vy) or 1
    d = rs_sh.uniform(7, 16)
    cx, cy = p.x + vx / L * d, p.y + vy / L * d
    if FRAME.contains(Point(cx, cy)) and not oko_g.contains(Point(cx, cy)) and not rav_g.contains(Point(cx, cy)):
        mezh_shrubs.append({"c": [cx, cy], "r": rs_sh.uniform(2.6, 4.8),
                            "kind": "tree" if rs_sh.random() < 0.35 else "bush"})
# кусты у краёв поросли
for c in copse:
    cg = Polygon(c["poly"])
    minx, miny, maxx, maxy = cg.buffer(20).bounds
    for _ in range(5):
        cx, cy = rs_sh.uniform(minx, maxx), rs_sh.uniform(miny, maxy)
        q = Point(cx, cy)
        if cg.contains(q) or oko_g.contains(q) or rav_g.buffer(6).contains(q):
            continue
        if 2 < cg.distance(q) < 18:
            mezh_shrubs.append({"c": [cx, cy], "r": rs_sh.uniform(2.6, 5.0),
                                "kind": "tree" if rs_sh.random() < 0.4 else "bush"})
# живая поросль на пустых краях (не горошек, не поля)
for cx0, cy0, n, rad in [
    (-240, 80, 5, 40), (-200, 200, 4, 30), (-80, -200, 4, 28),
    (80, -200, 4, 28), (250, -80, 4, 32), (200, 80, 3, 24),
    (-280, -100, 4, 30), (40, 200, 3, 22),
    (-245, 0, 6, 36), (-240, -50, 5, 30), (20, -185, 6, 28), (55, -185, 4, 22),
]:
    for _ in range(n):
        ang = rs_sh.uniform(0, 6.28)
        d = rs_sh.uniform(0, rad)
        cx, cy = cx0 + d * math.cos(ang), cy0 + d * math.sin(ang)
        q = Point(cx, cy)
        if (not FRAME.buffer(-8).contains(q)) or oko_g.contains(q) or rav_g.buffer(8).contains(q):
            continue
        if any(Polygon(c["poly"]).contains(q) for c in copse):
            continue
        mezh_shrubs.append({"c": [cx, cy], "r": rs_sh.uniform(2.8, 5.2),
                            "kind": "tree" if rs_sh.random() < 0.3 else "bush"})

# gates
tract_line = LineString([on_tract(s) for s in range(int(TRACT_TAB[0][0]), int(TRACT_TAB[-1][0]) + 4, 4)])
inter = tract_line.intersection(oko_g.boundary)
gate_pts = []
if inter.geom_type == "Point":
    gate_pts = [inter]
elif hasattr(inter, "geoms"):
    for g in inter.geoms:
        if g.geom_type == "Point":
            gate_pts.append(g)
        elif g.geom_type == "LineString" and g.length > 0:
            gate_pts.append(g.interpolate(0.5, normalized=True))

def s_of_pt(p):
    return sn_of(p.x, p.y)[0]

gates = []
if gate_pts:
    north = min(gate_pts, key=s_of_pt)
    south = max(gate_pts, key=s_of_pt)
    for p, name in ((north, "nne"), (south, "se")):
        s, n = sn_of(p.x, p.y)
        gates.append({
            "name": name, "c": [p.x, p.y], "at": [p.x, p.y], "s": s,
            "ang": math.degrees(heading(s)),
            "posts": [list(along(s, 5.5)), list(along(s, -5.5))],
        })
print("gates", [(g["name"], round(g["s"], 1), [round(v, 1) for v in g["c"]]) for g in gates], flush=True)

# ---------- markers 1–23, spread so each points at its object ----------
def rim_of(poly, toward, dist=7.0):
    g = Polygon(poly)
    c = g.centroid
    vx, vy = toward[0] - c.x, toward[1] - c.y
    L = math.hypot(vx, vy) or 1
    p = Point(c.x + vx / L * 50, c.y + vy / L * 50)
    np_ = nearest_points(g.boundary, p)[0]
    ox, oy = np_.x - c.x, np_.y - c.y
    L2 = math.hypot(ox, oy) or 1
    return [np_.x + ox / L2 * dist, np_.y + oy / L2 * dist]

# forbidden: roofs (with room for 1.4× enlarge) and pit mouths/roofs
# icon radius at 2.53 px/m ≈ 11 m; keep centres at least that far
ICON_R = 12.0
_roof_list = []
for y in yards:
    if y.get("house"):
        _roof_list.append(Polygon(y["house"]))
    if y.get("shed"):
        _roof_list.append(Polygon(y["shed"]))
for k, v in landmarks.items():
    if k != "plaza" and v.get("poly"):
        _roof_list.append(Polygon(v["poly"]))
for rec in yard_dryers:
    _roof_list.append(Polygon(rec["poly"]))
for y in extra_yards:
    if y.get("shed"):
        _roof_list.append(Polygon(y["shed"]))
_pit_list = [Polygon(p["poly"]) for p in pits]
_pit_roofs = [Polygon(p["roof"]) for p in pits if p.get("roof")]
_forbidden = unary_union(
    [g.buffer(4.2) for g in _roof_list if g and not g.is_empty]
    + [g.buffer(1.2) for g in (_pit_list + _pit_roofs) if g and not g.is_empty]
)

def _clear(x, y, extra=None):
    p = Point(x, y)
    if not FRAME.buffer(-16).contains(p):
        return False
    disc = p.buffer(ICON_R)
    if not _forbidden.is_empty and disc.intersects(_forbidden):
        return False
    if extra is not None and not extra.is_empty and disc.intersects(extra):
        return False
    return True

def _search(seeds, extra=None):
    """Try seeds, then a ring of offsets, return first clear point."""
    for xy in seeds:
        if _clear(xy[0], xy[1], extra):
            return [xy[0], xy[1]]
    for xy in seeds:
        s, n = sn_of(xy[0], xy[1])
        use_along = abs(n) < 28  # далеко от тракта along() заметает дугу
        for dist in (4, 6, 8, 10, 12, 14, 16, 18, 22, 26):
            for ds, dn in ((0, 0), (dist, 0), (-dist, 0), (0, dist), (0, -dist),
                           (dist, dist * 0.4), (-dist, dist * 0.4),
                           (dist, -dist * 0.4), (-dist, -dist * 0.4),
                           (0, 6), (0, -6), (8, 0), (-8, 0)):
                if use_along:
                    mx, my = along(s + ds, n + dn)
                    if _clear(mx, my, extra):
                        return [mx, my]
                mx, my = xy[0] + ds, xy[1] + dn
                if _clear(mx, my, extra):
                    return [mx, my]
    # веер рядом с объектом, не дальше 24 м от первой точки
    xy0 = seeds[0]
    for dist in range(4, 25, 2):
        for ang in range(0, 360, 15):
            mx = xy0[0] + dist * math.cos(math.radians(ang))
            my = xy0[1] + dist * math.sin(math.radians(ang))
            if _clear(mx, my, extra):
                return [mx, my]
    return list(seeds[0])

def street_seeds(poly, ds=4.0):
    """Кандидаты на улице у здания, не на кровле."""
    c = Polygon(poly).centroid
    s, n = sn_of(c.x, c.y)
    sign = 1 if n >= 0 else -1
    out = []
    for dds in (ds, -ds, ds * 1.6, -ds * 1.6, 8, -8, 12, -12, 16, -16, 0, 20, -20):
        for dn in (0, 5 * sign, -5 * sign, 8 * sign, 3):
            out.append(list(along(s + dds, dn)))
    return out

def street_marker(poly, ds=4.0):
    return _search(street_seeds(poly, ds))

places = []
def add_place(n, name, group, seeds):
    # seeds — список точек; ищем ближайшую свободную
    places.append({"n": n, "name": name, "group": group,
                   "markers": [_search(seeds)], "seeds": list(seeds)})

add_place(1, "Ссыпной двор «Споровая мера»", "places", street_seeds(landmarks["market"]["poly"], ds=6))
add_place(2, "Постоялый двор «Сырой полог»", "places", street_seeds(landmarks["inn"]["poly"], ds=6))
add_place(3, "Казённый склад под печатью", "places", street_seeds(landmarks["warehouse"]["poly"], ds=-6))
add_place(4, "Старшин двор", "places", street_seeds(landmarks["starosta"]["poly"], ds=5))
add_place(5, "Общая сушильня", "places", street_seeds(landmarks["dryer"]["poly"], ds=6))
add_place(6, "Кузня и колёсная", "places", street_seeds(landmarks["forge"]["poly"], ds=-6))
add_place(7, "Ямный двор", "places", street_seeds(landmarks["pit_yard"]["poly"], ds=6))

# 8 — межа главного поля, не на устье
typ_pit = next((p for p in pits if p["field"] == "main"), pits[0])
fa_c = fa.centroid
add_place(8, "Грибные ямы", "farm",
          [rim_of(pit_field_a["poly"], toward=along(0, 0), dist=6),
           (fa_c.x + 20, fa_c.y), (typ_pit["c"][0] + 18, typ_pit["c"][1]),
           rim_of(pit_field_a["poly"], toward=along(-20, 0), dist=8),
           rim_of(pit_field_a["poly"], toward=along(20, 0), dist=8)])
# 9 — не у склада (погреб 1 рядом с ним); берём все погреба
add_place(9, "Погреба и закрома", "farm",
          [rim_of(c["poly"], toward=along(15, 0), dist=8) for c in cellars]
          + [rim_of(c["poly"], toward=along(-10, 0), dist=8) for c in cellars])
add_place(10, "Дворовые сушильни и коптильни", "farm",
          [rim_of(d["poly"], toward=along(40, 0), dist=8) for d in yard_dryers]
          + [rim_of(d["poly"], toward=along(-20, 0), dist=8) for d in yard_dryers])
add_place(11, "Компост и субстрат", "farm",
          [rim_of(c["poly"], toward=(c["c"][0] + 16, c["c"][1])) for c in compost]
          + [rim_of(c["poly"], toward=(c["c"][0] - 10, c["c"][1] - 8)) for c in compost])
add_place(12, "Дровяники и щепа", "farm",
          [rim_of(w["poly"], toward=along(70, 0), dist=8) for w in woodpiles]
          + [rim_of(w["poly"], toward=along(-20, 0), dist=8) for w in woodpiles])
add_place(13, "Пещерный родник и капель", "farm",
          [[spr_x + 12.0, spr_y + 10.0], [spr_x + 14, spr_y - 8], [spr_x + 8, spr_y + 14],
           [spr_x - 10, spr_y + 12], [spr_x + 16, spr_y + 4]])
add_place(14, "Колодцы", "farm",
          [[w["c"][0] + 9.0, w["c"][1] + 4.0] for w in wells]
          + [[w["c"][0] - 9, w["c"][1]] for w in wells]
          + [[w["c"][0], w["c"][1] + 10] for w in wells])
gard_y = next((y for y in yards if y.get("has_garden") and y["side"] < 0 and -40 < y["s"] < 80), yards[5])
gc = Polygon(gard_y["poly"]).centroid
gs, gn = sn_of(gc.x, gc.y)
add_place(15, "Огороды", "farm",
          [list(Polygon(g["poly"]).centroid.coords[0]) for g in garden_patches]
          + [list(along(gs, gn + gard_y["side"] * (gard_y["depth"] * 0.35))),
             list(along(gs + 8, gn + gard_y["side"] * 10))])
if cattle_pens:
    add_place(16, "Скотные дворы", "farm",
              [rim_of(p["poly"], toward=along(p["s"], 0), dist=8) for p in cattle_pens])
else:
    add_place(16, "Скотные дворы", "farm", [list(along(0, 30))])
add_place(17, "Малый загон", "farm",
          [rim_of(paddock["poly"], toward=(120, 70), dist=8),
           rim_of(paddock["poly"], toward=(160, 50), dist=8),
           rim_of(paddock["poly"], toward=(140, 90), dist=8)])
add_place(18, "Поросль и лесосека", "farm",
          [rim_of(copse[0]["poly"], toward=(180, -90), dist=8),
           rim_of(copse[0]["poly"], toward=(200, -70), dist=8)])
vent_src = next((p for p in pits if p["field"] == "main" and p is not typ_pit), pits[-1])
add_place(19, "Продухи и дымоходы ям", "farm",
          [[vent_src["vent"][0] + 14, vent_src["vent"][1] + 8],
           [vent_src["c"][0] + 16, vent_src["c"][1] + 12],
           rim_of(pit_field_a["poly"], toward=(fa_c.x, fa_c.y + 40), dist=7),
           rim_of(pit_field_a["poly"], toward=(fa_c.x, fa_c.y - 30), dist=7)])
add_place(20, "Кладбище", "farm",
          [rim_of(cemetery["poly"], toward=(150, 130), dist=8),
           rim_of(cemetery["poly"], toward=(190, 120), dist=8),
           rim_of(cemetery["poly"], toward=(180, 150), dist=8)])
if gates:
    g0 = next((g for g in gates if g["name"] == "nne"), gates[0])
    add_place(21, "Околица с воротами", "farm",
              [list(along(g0["s"], 16)), list(along(g0["s"], -16)),
               [g0["c"][0] + 14, g0["c"][1] + 6],
               [g0["c"][0] - 12, g0["c"][1] + 8]])
else:
    add_place(21, "Околица с воротами", "farm", [list(along(-180, 16))])
typ_yard = next((y for y in yards if y["s"] < -80 and y.get("house") and y["side"] > 0), yards[0])
add_place(22, "Жилые дворы", "farm", street_seeds(typ_yard["house"], ds=4))
typ_old = old_pits[1]
add_place(23, "Старые ямы", "farm",
          [rim_of(typ_old["poly"], toward=(-180, -100), dist=8),
           rim_of(old_pits[0]["poly"], toward=(-200, -90), dist=8),
           rim_of(old_pits[-1]["poly"], toward=(-170, -120), dist=8)])

# развести маркеры: рендерер требует ~26.5 м между центрами
MIN_D = 28.0

def _others(rec):
    gs = []
    for p in places:
        if p is rec:
            continue
        x, y = p["markers"][0]
        gs.append(Point(x, y).buffer(max(MIN_D - ICON_R, 1)))
    return unary_union(gs) if gs else None

for _it in range(50):
    moved = False
    for rec in places:
        extra = _others(rec)
        x, y = rec["markers"][0]
        if _clear(x, y, extra):
            continue
        rec["markers"] = [_search(rec["seeds"], extra=extra)]
        moved = True
    for rec in places:
        x, y = rec["markers"][0]
        x = min(max(x, XM0 + 16), XM1 - 16)
        y = min(max(y, YM0 + 16), YM1 - 16)
        rec["markers"] = [[x, y]]
    if not moved:
        break

# 15 — на меже огородов, не в центре лоскута (иначе диск закрывает грядки)
p15 = next(p for p in places if p["n"] == 15)
p15["seeds"] = [[144, 22], [146, 18], [142, 28], [150, 22], [140, 10], [148, 26]]
p15["markers"] = [_search(p15["seeds"], extra=_others(p15))]

# 16 — у северных скотных дворов, сразу за изгородью, не на кровле
p16 = next(p for p in places if p["n"] == 16)
# двор с. -136: восток ограды ≈105, сарай (96, 85); ставим к СВ от сарая
p16["seeds"] = [
    [112, 98], [110, 100], [114, 95], [108, 104], [116, 100],
    [114, 108], [108, 92], [118, 102], [106, 108],
]
p16["markers"] = [_search(p16["seeds"], extra=_others(p16))]

# семена только для раскладки
for rec in places:
    rec.pop("seeds", None)

nums = [p["n"] for p in places]
assert nums == list(range(1, 24)), nums
for p in places:
    assert len(p["markers"]) == 1, p

# arrows — truthful bearings; labels sit next to the shaft, just inside the frame
at_nne = (NX, NY)
at_se = (EX, EY)
arrows = [
    {"name": "brod", "text": "к Тенистому Броду ~28 км", "label": "к Тенистому Броду\n~28 км",
     "bearing_deg": 30.3, "ang_math": 90 - 30.3, "at": list(at_nne), "side": "NNE",
     "label_at": [NX - 48.0, NY - 20.0]},
    {"name": "nit", "text": "к Мёртвой Нити ~24 км", "label": "к Мёртвой Нити\n~24 км",
     "bearing_deg": 145.0, "ang_math": 90 - 145.0, "at": list(at_se), "side": "SE",
     "label_at": [EX - 55.0, EY + 24.0]},
]

tract_pts = [list(on_tract(s)) for s in range(int(TRACT_TAB[0][0]), int(TRACT_TAB[-1][0]) + 4, 4)]

data = {
    "meta": {
        "id": "gribnye-yamy",
        "title": "Грибные Ямы",
        "subtitle": "пещерные грибные фермы · Сумеречные поля\nчерновик кампании «Пыль под Хребтом», не канон",
        "extent": EXTENT,
        "yards": len(yards),
        "seed": 61,
        "scale_note": "метры, север вверх",
        "version": "v4",
    },
    "tract": {"pts": tract_pts, "w": 7.2},
    "okolina": {"pts": oko_pts, "gates": gates},
    "yards": [
        {k: v for k, v in y.items() if k in ("poly", "house", "shed", "has_garden", "has_cattle", "s", "side")}
        for y in yards
    ],
    "landmarks": {k: {"poly": v["poly"], **({"label": v["label"]} if "label" in v else {})}
                  for k, v in landmarks.items()},
    "pit_fields": [pit_field_a, pit_field_b],
    "pits": pits,
    "old_pits": old_pits,
    "ravine": ravine,
    "spring": spring,
    "compost": compost,
    "cellars": cellars,
    "woodpiles": woodpiles,
    "yard_dryers": yard_dryers,
    "extra_vents": extra_vents,
    "paddock": paddock,
    "copse": copse,
    "cemetery": cemetery,
    "wells": wells,
    "cattle_pens": cattle_pens,
    "gardens": gardens,
    "garden_patches": garden_patches,
    "extra_yards": extra_yards,
    "paths": paths,
    "distant_old": distant_old,
    "mezh_shrubs": mezh_shrubs,
    "places": places,
    "arrows": arrows,
}

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(data, ensure_ascii=False, indent=2))
print("wrote", OUT, "bytes", OUT.stat().st_size)
print("yards", len(yards), "pits", len(pits), "old", len(old_pits), "gardens", len(gardens),
      "shrubs", len(mezh_shrubs))
# distances
mind, pair = 99, None
for i, a in enumerate(places):
    for b in places[i + 1:]:
        d = math.hypot(a["markers"][0][0] - b["markers"][0][0], a["markers"][0][1] - b["markers"][0][1])
        if d < mind:
            mind, pair = d, (a["n"], b["n"], round(d, 1))
print("min marker dist", pair)
print("places", [(p["n"], [round(c, 1) for c in p["markers"][0]]) for p in places])
