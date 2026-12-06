#!/usr/bin/env python3
"""Generate cities/tenisty-brod-city.json — local metres, x east, y north.
Local (0, 0) = tract ford on the lower river (~126.20, 177.49 in layout km).
Regional marker brod (130, 184) is ~7.5 km NNE and is not moved.
North up, unrotated. Seed 71. 12 yards. v7 compact window. Does not touch layout.json.
"""
import json, math, random
from pathlib import Path
import numpy as np
from shapely.geometry import Polygon, LineString, Point, box, MultiPolygon
from shapely.ops import unary_union, nearest_points
from shapely import affinity

OUT = Path("/workspace/new-campaign/map-system/cities/tenisty-brod-city.json")
rng = random.Random(71)

# Compact window so the khutor fills the pane. Sheet stays 2825×1332, map 1469×1140.
YM0, YM1 = -90.0, 100.0            # 190 m
S_REF = 1140.0 / (YM1 - YM0)       # 6.0 px/m
XM0 = -108.0
XM1 = XM0 + 1469.0 / S_REF         # 136.833… m → W=2825
EXTENT = [XM0, XM1, YM0, YM1]
FRAME = box(XM0, YM0, XM1, YM1)

# --- directions from layout (truthful at the ford) ---
TH_NNE = math.radians(30.3)
TH_FLOW = math.radians(259.7)
TX, TY = math.sin(TH_NNE), math.cos(TH_NNE)          # tract unit toward NNE
FX, FY = math.sin(TH_FLOW), math.cos(TH_FLOW)        # flow unit
# right bank looking downstream ≈ north
RX, RY = FY, -FX

def along_tract(s, n=0.0):
    """s>0 toward NNE (Полуденка), n>0 to the right looking NNE (roughly SE)."""
    return (s * TX + n * TY, s * TY + n * (-TX))

def along_river(s, n=0.0):
    """s>0 downstream (west), n>0 right bank (north)."""
    return (s * FX + n * RX, s * FY + n * RY)

def rotbox_pts(cx, cy, w, h, ang_deg):
    g = affinity.translate(affinity.rotate(box(-w / 2, -h / 2, w / 2, h / 2), ang_deg, origin=(0, 0)), cx, cy)
    return list(g.exterior.coords)[:-1]

def jitter_building(cx, cy, w, h, ang_deg, seed):
    rr = random.Random(seed)
    an = math.radians(ang_deg)
    ca, sa = math.cos(an), math.sin(an)
    pts = []
    for sx, sy in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)):
        jx = (sx * w) + rr.uniform(-0.55, 0.55)
        jy = (sy * h) + rr.uniform(-0.45, 0.45)
        pts.append([cx + jx * ca - jy * sa, cy + jx * sa + jy * ca])
    return pts

def smooth_blob(cx, cy, rx, ry, n=18, j=0.22, ang_deg=0, seed=None):
    rr = random.Random(seed if seed is not None else 0)
    an = math.radians(ang_deg)
    ca, sa = math.cos(an), math.sin(an)
    pts = []
    for i in range(n):
        t = 2 * math.pi * i / n
        k = 1 + rr.uniform(-j, j)
        x, y = k * rx * math.cos(t), k * ry * math.sin(t)
        pts.append([cx + x * ca - y * sa, cy + x * sa + y * ca])
    return pts

def wave_ring(pts, amp=2.0, waves=5, seed=0):
    rr = random.Random(seed)
    c = np.mean(pts, axis=0)
    out = []
    n = len(pts)
    phase = rr.uniform(0, 2 * math.pi)
    for i, p in enumerate(pts):
        v = np.array(p) - c
        L = np.linalg.norm(v) or 1
        k = 1 + (amp / L) * math.sin(2 * math.pi * waves * i / n + phase)
        out.append((c + v * k).tolist())
    return out

def pts_of(g):
    if g is None or g.is_empty:
        return []
    if g.geom_type == "Polygon":
        return list(g.exterior.coords)[:-1]
    if g.geom_type == "MultiPolygon":
        return pts_of(max(g.geoms, key=lambda q: q.area))
    return []

def as_polys(g):
    if g is None or g.is_empty:
        return []
    if g.geom_type == "Polygon":
        return [g]
    if hasattr(g, "geoms"):
        return [q for q in g.geoms if q.geom_type == "Polygon" and q.area > 0]
    return []

def poly_of(pts):
    if not pts:
        return Polygon()
    return Polygon(pts).buffer(0)

# ---------- river, ford, dam, race ----------
# s>0 downstream (west / left of sheet); meander so the river is alive
riv_pts = []
riv_w = []
for s in np.linspace(-160, 140, 56):
    n = 0.0 if abs(s) < 7 else (3.6 * math.sin(s / 22.0) + 1.8 * math.sin(s / 9.5 + 0.8) + 1.0 * math.sin(s / 5.5 + 1.4))
    riv_pts.append(list(along_river(s, n)))
    # variable width; slightly wider at the ford, tighter at the dam approach
    w = 10.4 + 2.4 * math.sin(s / 18.0 + 0.3) + 1.2 * math.sin(s / 7.0)
    if abs(s) < 12:
        w = 14.5
    elif -62 <= s <= -48:
        w = 9.0
    riv_w.append(max(7.8, w))
riv_line = LineString(riv_pts)

# shoal at the ford: wide, shallow, elongated with the tract
TRACT_MATH = 90.0 - 30.3                         # v5: math angle of the tract (was the bearing 30.3, deck lay across the road)
shoal = Polygon(smooth_blob(0, 0, 12.5, 8.5, n=16, j=0.14, ang_deg=TRACT_MATH, seed=3))
ford_poly = shoal
deck_pts = rotbox_pts(0, 0, 22, 6.6, TRACT_MATH)

# dam ~50 m upstream, slightly oblique to the flow
dam_c = along_river(-62, 0.4)
dam_pts = rotbox_pts(dam_c[0], dam_c[1], 24, 4.2, 79.7 + 8)
# organic backwater just upstream of the dam (not a rectangle)
pond = Polygon(wave_ring(smooth_blob(along_river(-76, 3)[0], along_river(-76, 3)[1],
                                     14, 9, n=16, j=0.22, ang_deg=78, seed=8),
                         amp=2.8, waves=4, seed=8))
# short backwater only (s just upstream of the dam), not the whole east river
back_pts = [along_river(s, 0) for s in range(-86, -62, 2)]
backwater = LineString(back_pts).buffer(6.0, cap_style=1, join_style=1)
pond = pond.union(backwater).buffer(0).intersection(FRAME)
# do not spill downstream of the dam
cut = Polygon([along_river(-60, 40), along_river(-60, -40),
               along_river(80, -40), along_river(80, 40)])
pond = pond.difference(cut).buffer(0)
# foam: irregular strokes across the flow just downstream of the dam (no comb)
foam_strokes = []
rng_f = random.Random(9)
s = -60.8
for i in range(8):
    s += rng_f.uniform(0.45, 1.65)
    half = rng_f.uniform(1.3, 3.7)
    n0 = rng_f.uniform(-0.9, 0.7)
    bend = rng_f.uniform(-0.85, 0.85)
    p0 = along_river(s + rng_f.uniform(-0.25, 0.25), n0 - half)
    p1 = along_river(s + bend, n0 + rng_f.uniform(-0.4, 0.4))
    p2 = along_river(s + rng_f.uniform(-0.2, 0.45), n0 + half)
    foam_strokes.append([list(p0), list(p1), list(p2)])

# headrace: intake at the north flank of the dam, west along the north bank.
# Keep a narrow land strip between the race and the river under the mill row;
# return to the river only west of the western mill, still east of the tract.
RACE_N = 12.0
race_ctrl = [
    along_river(-62, 7.6),
    along_river(-58, 11.2),
    along_river(-52, 12.0),
    along_river(-44, 12.0),
    along_river(-36, 11.8),
    along_river(-26, 10.4),
    along_river(-16, 6.2),
    along_river(-9, 1.6),
]
race_ln = LineString(race_ctrl)
race_g = race_ln.buffer(2.4, cap_style=2, join_style=2)

# three mill houses on the north bank of the race; wheels sit in the race, beside the houses.
# Long side along the flow so the houses do not sit on top of the wheels.
MILL_ALONG = math.degrees(math.atan2(FY, FX))
mills = []
for i, (s_r, n_r, dang, w, h, wr) in enumerate([
    (-58, 20.8,  3, 13.0, 8.0, 3.6),   # main, at the dam; diameter 7.2 m
    (-50, 21.0, -1, 12.4, 7.8, 3.5),
    (-42, 20.8,  2, 12.0, 7.6, 3.5),   # still well east of the tract
]):
    cx, cy = along_river(s_r, n_r)
    wheels_at = list(along_river(s_r, RACE_N))  # in the race water
    mills.append({
        "poly": jitter_building(cx, cy, w, h, MILL_ALONG + dang, seed=20 + i),
        "c": [cx, cy],
        "wheel": wheels_at,
        "wheel_r": wr,
        "main": i == 0,
    })

# ---------- civic along the north approach, compact ----------
landmarks = {}

def L(s, n):
    return list(along_tract(s, n))

# Inn «Тень брода» — west of the tract, north of the ford, not on the mills
ix, iy = along_tract(30, -18)
landmarks["inn"] = {"poly": jitter_building(ix, iy, 16.0, 11.5, 30.3, seed=31),
                    "c": [ix, iy], "kind": "inn", "label": "Тень брода",
                    "yard": smooth_blob(ix - 1, iy + 1, 15, 12, n=12, j=0.12, ang_deg=30, seed=31)}

# north of the mill row, close to the tract, so houses do not sit on the wheels
mx, my = along_tract(50, 6)
landmarks["market"] = {"poly": jitter_building(mx, my, 14.5, 11.0, 22, seed=32),
                       "c": [mx, my], "kind": "market", "label": "Мучная мера",
                       "yard": smooth_blob(mx, my, 14, 12, n=12, j=0.12, ang_deg=20, seed=32)}
landmarks["plaza"] = {"poly": smooth_blob(mx - 4, my - 7, 8, 6.5, n=10, j=0.1, ang_deg=30, seed=33)}

wx, wy = along_tract(36, -32)
landmarks["warehouse"] = {"poly": jitter_building(wx, wy, 14.0, 10.0, 28, seed=34),
                          "c": [wx, wy], "kind": "warehouse"}

sx, sy = along_tract(44, -20)
landmarks["starosta"] = {"poly": jitter_building(sx, sy, 13.5, 10.5, 32, seed=35),
                         "c": [sx, sy], "kind": "starosta"}

fx, fy = along_tract(22, -32)
landmarks["forge"] = {"poly": jitter_building(fx, fy, 12.0, 9.5, 18, seed=36),
                      "c": [fx, fy], "kind": "forge"}

# outpost — south end of the decking, on land
ox, oy = along_tract(-16, 9)
landmarks["outpost"] = {"poly": jitter_building(ox, oy, 9.5, 7.5, 30.3, seed=37),
                        "c": [ox, oy], "kind": "outpost",
                        "yard": smooth_blob(ox, oy, 8, 7, n=10, j=0.1, ang_deg=30, seed=37)}

# millstone yard — just north-east of the main mill, not on the barns
msx, msy = along_river(-64, 30)
millstone_yard = {"poly": smooth_blob(msx, msy, 7.2, 6.0, n=10, j=0.12, seed=40),
                  "c": [msx, msy],
                  "stones": [rotbox_pts(msx + dx, msy + dy, 2.6, 2.6, ang)
                             for (dx, dy, ang) in ((-2.0, 1.0, 10), (2.2, -1.0, -18), (0.2, 2.2, 40))]}

# miller barns further upstream (east), with air around them for marker №11
_barn0 = along_river(-70, 34)
_barn1 = along_river(-62, 36)
miller_barns = [
    {"poly": jitter_building(_barn0[0], _barn0[1], 11.0, 8.2, 10, seed=41), "c": list(_barn0)},
    {"poly": jitter_building(_barn1[0], _barn1[1], 9.5, 7.2, 18, seed=42), "c": list(_barn1)},
]

# ---------- 12 living yards, compact along the north tract ----------
def make_yard(cx, cy, half, depth, side_ang, seed, s_tag=0, side=0, cattle=False, garden=False):
    rec = {"s": s_tag, "side": side, "front": 12.0, "depth": depth, "half": half, "c": [cx, cy]}
    rec["poly"] = smooth_blob(cx, cy, half + 1.4, depth * 0.46, n=12, j=0.10, ang_deg=side_ang, seed=seed)
    rec["house"] = jitter_building(cx, cy, rng.uniform(10.0, 11.6), rng.uniform(7.8, 9.2),
                                   side_ang + rng.uniform(-10, 10), seed=seed + 3)
    rec["shed"] = jitter_building(cx + rng.uniform(-4.5, 4.5), cy + rng.uniform(-3.8, 3.8),
                                  rng.uniform(4.6, 5.8), rng.uniform(5.0, 6.2),
                                  side_ang + rng.uniform(-18, 18), seed=seed + 7)
    rec["has_garden"] = garden
    rec["has_cattle"] = cattle
    return rec

# frontages: four west, four east, four slightly further north
yard_spec = [
    # (s, side, half, depth, cattle, garden)
    (56, -1, 7.4, 14, False, True),
    (72, -1, 7.4, 14, False, True),
    (88, -1, 7.2, 14, True,  False),
    (56, +1, 7.4, 14, False, True),
    (72, +1, 7.4, 14, False, True),
    (88, +1, 7.2, 14, True,  False),
    (102, +1, 7.0, 13, False, False),
    (64, -2, 7.0, 13, False, False),
    (80, -2, 7.0, 13, False, False),
    (80, +2, 7.0, 13, False, False),
    (96, +2, 7.0, 13, False, False),
    (64, +2, 7.0, 13, False, False),
]

yards = []
for i, (s, side, half, depth, cattle, garden) in enumerate(yard_spec):
    row = abs(side)
    sgn = 1 if side > 0 else -1
    n = sgn * (12.0 + depth * 0.42 + (16 if row >= 2 else 0))
    cx, cy = along_tract(s, n)
    ang = 30.3 + (90 if side > 0 else -90)
    yards.append(make_yard(cx, cy, half, depth, ang, seed=50 + i, s_tag=s, side=side,
                           cattle=cattle, garden=garden))

# river / pond / race / ford as water
water = riv_line.buffer(8.0).union(ford_poly).union(pond).union(race_g).buffer(0)
civic_u = unary_union([Polygon(landmarks[k]["poly"]) for k in landmarks if k != "plaza"]
                      + [Polygon(m["poly"]) for m in mills]
                      + [Polygon(b["poly"]) for b in miller_barns]
                      + [Polygon(millstone_yard["poly"])])

ok_yards = []
for y in yards:
    yg, hg = Polygon(y["poly"]), Polygon(y["house"])
    if yg.intersects(water.buffer(1.5)) or hg.intersects(water.buffer(3)):
        continue
    if civic_u.buffer(1.4).intersects(hg):
        continue
    if not FRAME.buffer(-8).contains(Point(y["c"])):
        continue
    if any(Polygon(z["house"]).distance(hg) < 4.5 for z in ok_yards):
        continue
    ok_yards.append(y)

# fallback: dense search along the north tract
if len(ok_yards) < 12:
    j = 0
    for s in range(48, 114, 5):
        for sgn, nabs in ((-1, 18), (1, 18), (-1, 32), (1, 32), (-1, 12), (1, 12), (1, 40), (-1, 26)):
            if len(ok_yards) >= 12:
                break
            cx, cy = along_tract(s, sgn * nabs)
            if not FRAME.buffer(-8).contains(Point(cx, cy)):
                continue
            y = make_yard(cx, cy, 7.0, 13, 30.3 + (90 if sgn > 0 else -90),
                          seed=180 + j, s_tag=s, side=sgn)
            j += 1
            yg, hg = Polygon(y["poly"]), Polygon(y["house"])
            if yg.intersects(water.buffer(1.2)) or hg.intersects(water.buffer(2.5)):
                continue
            if civic_u.buffer(1.2).intersects(hg):
                continue
            if any(Polygon(z["house"]).distance(hg) < 4.0 for z in ok_yards):
                continue
            ok_yards.append(y)
        if len(ok_yards) >= 12:
            break
    # two living yards on the south approach — fills the lower half
    if len(ok_yards) < 12:
        for s, sgn, nabs, seed in ((-28, -1, 16, 240), (-36, 1, 16, 241), (-42, -1, 18, 242),
                                   (-28, 1, 18, 243), (-48, -1, 16, 244), (-48, 1, 16, 245)):
            if len(ok_yards) >= 12:
                break
            cx, cy = along_tract(s, sgn * nabs)
            if not FRAME.buffer(-6).contains(Point(cx, cy)):
                continue
            y = make_yard(cx, cy, 7.0, 13, 30.3 + (90 if sgn > 0 else -90),
                          seed=seed, s_tag=s, side=sgn, garden=True)
            yg, hg = Polygon(y["poly"]), Polygon(y["house"])
            if yg.intersects(water.buffer(1.5)) or hg.intersects(water.buffer(3)):
                continue
            if civic_u.buffer(1.0).intersects(hg):
                continue
            if any(Polygon(z["house"]).distance(hg) < 4.0 for z in ok_yards):
                continue
            ok_yards.append(y)
    # last seats: denser sweep, slightly looser spacing
    if len(ok_yards) < 12:
        j = 0
        for s in range(40, 126, 4):
            for sgn, nabs in ((-1, 22), (1, 22), (-1, 36), (1, 36), (-1, 14), (1, 14),
                              (1, 44), (-1, 44), (1, 28), (-1, 28), (1, 50), (-1, 10)):
                if len(ok_yards) >= 12:
                    break
                cx, cy = along_tract(s, sgn * nabs)
                if not FRAME.buffer(-8).contains(Point(cx, cy)):
                    continue
                y = make_yard(cx, cy, 6.6, 12, 30.3 + (90 if sgn > 0 else -90),
                              seed=300 + j, s_tag=s, side=sgn)
                j += 1
                hg = Polygon(y["house"])
                if hg.intersects(water.buffer(2.2)):
                    continue
                if civic_u.buffer(0.8).intersects(hg):
                    continue
                if any(Polygon(z["house"]).distance(hg) < 3.6 for z in ok_yards):
                    continue
                ok_yards.append(y)
            if len(ok_yards) >= 12:
                break

yards = ok_yards[:12]
print("final yard candidates", len(ok_yards), "kept", len(yards))
assert len(yards) == 12, len(yards)

# cattle already flagged on two north yards; ensure sheds exist
# keep exactly two cattle yards — the northernmost flagged (or northernmost overall)
flagged = [y for y in yards if y.get("has_cattle")]
if len(flagged) > 2:
    flagged = sorted(flagged, key=lambda q: q["c"][1], reverse=True)[:2]
    ids = set(id(y) for y in flagged)
    for y in yards:
        y["has_cattle"] = id(y) in ids
cattle_pens = []
for y in yards:
    if not y.get("has_cattle"):
        continue
    if not y.get("shed"):
        c = y["c"]
        y["shed"] = jitter_building(c[0] + 4, c[1] - 3, 5.2, 6.0, 25, seed=202 + int(abs(y["s"])))
    c = Polygon(y["poly"]).centroid
    cattle_pens.append({"poly": smooth_blob(c.x + 3, c.y + 3, 5.6, 4.4, n=10, j=0.14, seed=int(abs(y["s"])) + 3),
                        "c": [c.x + 3, c.y + 3], "s": y["s"]})
# if flags were lost in fallback, force the two northernmost
# exactly two pens, northernmost yards
chosen = sorted(yards, key=lambda q: q["c"][1], reverse=True)[:2]
cset = set(id(y) for y in chosen)
for y in yards:
    y["has_cattle"] = id(y) in cset
cattle_pens = []
for y in chosen:
    if not y.get("shed"):
        c = y["c"]
        y["shed"] = jitter_building(c[0] + 4, c[1] - 3, 5.2, 6.0, 25, seed=202 + int(abs(y["s"])))
    c = Polygon(y["poly"]).centroid
    cattle_pens.append({"poly": smooth_blob(c.x + 3, c.y + 3, 5.6, 4.4, n=10, j=0.14, seed=int(abs(y["s"])) + 3),
                        "c": [c.x + 3, c.y + 3], "s": y["s"]})

# gardens: a few by north yards PLUS a clear south-bank group (fills the lower half)
gardens = []
for i, y in enumerate(yards):
    if not y.get("has_garden"):
        continue
    c = Polygon(y["poly"]).centroid
    # a small kitchen plot at the back of the yard, only if on land
    gx, gy = c.x + 8, c.y + 2
    g = Polygon(smooth_blob(gx, gy, 6.5, 4.5, n=10, j=0.12, seed=110 + i))
    if (not g.intersects(water.buffer(2))) and FRAME.contains(g.centroid):
        gardens.append({"poly": pts_of(g), "c": [gx, gy]})

# main garden plots SOUTH of the river
for i, (s_r, n_r, rx, ry, ang, seed) in enumerate([
    (8, -32, 14, 9, 80, 120),
    (22, -36, 13, 8.5, 70, 121),
    (-6, -38, 12, 8, 90, 122),
    (36, -42, 11, 7.5, 60, 123),
]):
    cx, cy = along_river(s_r, n_r)
    g = Polygon(smooth_blob(cx, cy, rx, ry, n=12, j=0.14, ang_deg=ang, seed=seed))
    if g.intersects(water.buffer(2)):
        continue
    gardens.append({"poly": pts_of(g), "c": [cx, cy]})

# paddock — south of the river, west of the south approach
pdx, pdy = along_river(22, -52)
paddock = {"poly": smooth_blob(pdx, pdy, 16, 11, n=14, j=0.16, ang_deg=70, seed=60), "c": [pdx, pdy]}

# cemetery — south-east, below the river; irregular yard, not a grey oval
cex, cey = along_river(-28, -52)
cemetery = {"poly": wave_ring(smooth_blob(cex, cey, 16, 12, n=16, j=0.22, ang_deg=85, seed=61),
                              amp=1.8, waves=5, seed=61), "c": [cex, cey]}
_cem_g = Polygon(cemetery["poly"])
_cr = random.Random(61)
# palisade posts along a slightly jittered ring
_fence = []
_ring = LineString(_cem_g.exterior.coords)
_npost = max(16, int(_ring.length / 3.1))
for i in range(_npost):
    t = (i + _cr.uniform(-0.25, 0.25)) / _npost
    t = min(max(t, 0), 0.999)
    p = _ring.interpolate(t, normalized=True)
    _fence.append([float(p.x), float(p.y)])
cemetery["fence"] = _fence
# orthodox crosses and a few slabs
_crosses, _stones = [], []
for _ in range(18):
    stx = cex + _cr.uniform(-10, 10)
    sty = cey + _cr.uniform(-7.5, 7.5)
    if not _cem_g.buffer(-2.2).contains(Point(stx, sty)):
        continue
    if any(math.hypot(stx - c[0], sty - c[1]) < 3.2 for c in _crosses):
        continue
    if _cr.random() < 0.65:
        _crosses.append([stx, sty, _cr.uniform(-18, 18), _cr.uniform(2.4, 3.4)])
    else:
        st = rotbox_pts(stx, sty, _cr.uniform(1.0, 1.5), _cr.uniform(1.5, 2.2), _cr.uniform(-25, 25))
        _stones.append(st)
cemetery["crosses"] = _crosses
cemetery["stones"] = _stones
# two trees at the corners of the yard
_trees = []
for ang, dist in ((40, 11.5), (210, 10.5), (300, 11.0)):
    tx = cex + dist * math.cos(math.radians(ang))
    ty = cey + dist * math.sin(math.radians(ang))
    if _cem_g.buffer(3).contains(Point(tx, ty)) and not _cem_g.buffer(-1).contains(Point(tx, ty)):
        _trees.append({"c": [tx, ty], "r": 3.4 if ang == 40 else 2.9})
if len(_trees) < 2:
    _trees = [{"c": [cex + 12, cey + 6], "r": 3.4}, {"c": [cex - 10, cey - 7], "r": 2.9}]
cemetery["trees"] = _trees

# meadow (пожня) — elongated along the SOUTH bank, not a round lime blob
me_pts = []
for s in np.linspace(-40, 70, 22):
    n = -10 - 5 * math.sin((s + 20) / 18.0) - (2 if 10 < s < 40 else 0)
    me_pts.append(list(along_river(s, n)))
for s in np.linspace(70, -40, 22):
    n = -30 - 4 * math.sin((s + 10) / 16.0)
    me_pts.append(list(along_river(s, n)))
meadow_g = Polygon(wave_ring(me_pts, amp=2.2, waves=5, seed=62)).buffer(0)
# keep it on the south bank, off the water and tract
meadow_g = meadow_g.difference(water.buffer(2.5))
meadow_g = meadow_g.difference(LineString([along_tract(s, 0) for s in range(-80, 20, 4)]).buffer(5))
# east lobe along the south bank, between the tract and the cemetery
east_pts = []
for s in np.linspace(-8, -48, 14):
    east_pts.append(list(along_river(s, -12)))
for s in np.linspace(-48, -8, 14):
    east_pts.append(list(along_river(s, -26)))
east_g = Polygon(wave_ring(east_pts, amp=1.8, waves=4, seed=64)).buffer(0)
east_g = east_g.difference(water.buffer(2.5))
east_g = east_g.difference(LineString([along_tract(s, 0) for s in range(-80, 20, 4)]).buffer(5))
if east_g is not None and not east_g.is_empty:
    meadow_g = meadow_g.union(east_g).buffer(0)
if _cem_g is not None and not _cem_g.is_empty:
    meadow_g = meadow_g.difference(_cem_g.buffer(2.0)).buffer(0)
if meadow_g.geom_type == "MultiPolygon":
    meadow = {"poly": pts_of(max(meadow_g.geoms, key=lambda q: q.area)),
              "polys": [pts_of(g) for g in meadow_g.geoms]}
else:
    meadow = {"poly": pts_of(meadow_g), "polys": [pts_of(meadow_g)] if not meadow_g.is_empty else []}
# haycocks
haycocks = []
rs_h = random.Random(21)
if meadow_g is not None and not meadow_g.is_empty:
    minx, miny, maxx, maxy = meadow_g.bounds
    for _ in range(90):
        hx, hy = rs_h.uniform(minx, maxx), rs_h.uniform(miny, maxy)
        if meadow_g.buffer(-2).contains(Point(hx, hy)):
            if all(math.hypot(hx - a, hy - b) > 6 for a, b in haycocks):
                haycocks.append([hx, hy])
        if len(haycocks) >= 14:
            break
meadow["haycocks"] = haycocks

# tonya + dugouts — west, SOUTH bank (fills the lower half, readable boats at the water)
tnx, tny = along_river(32, -9)
tonya = {"poly": smooth_blob(tnx, tny, 16, 9, n=14, j=0.16, ang_deg=80, seed=63), "c": [tnx, tny]}
boats = []
for i, (ds, dn, ang) in enumerate(((2, 2, 75), (-5, 3, 100), (7, 1, 55), (-1, 4, 88), (10, 2, 62))):
    bx, by = along_river(32 + ds, -9 + dn)
    boats.append({"poly": rotbox_pts(bx, by, 6.4, 1.9, ang), "c": [bx, by]})

# fish racks — a readable ROW inland of the tonya, south bank
rkx, rky = along_river(42, -18)
fish_racks = []
for i in range(6):
    # a row roughly parallel to the shore (along flow, slightly inland)
    cx, cy = along_river(42 + (i - 2.5) * 5.2, -18 - (i % 2) * 0.6)
    fish_racks.append({"poly": rotbox_pts(cx, cy, 6.4, 1.3, 80), "c": [cx, cy]})

# woodpiles near the race / mills (запас на лотки)
woodpiles = []
for (s_r, n_r, ang) in ((-38, 36, 15), (-22, 34, 8), (along_tract(62, -28)[0] and -1, 0, 0),):
    pass
for (cx, cy, ang) in (
    (along_river(-38, 36)[0], along_river(-38, 36)[1], 15),
    (along_river(-22, 35)[0], along_river(-22, 35)[1], 8),
    (along_tract(62, -28)[0], along_tract(62, -28)[1], 30),
):
    woodpiles.append({"poly": rotbox_pts(cx, cy, 6.2, 3.6, ang), "c": [cx, cy]})

# wells in north yards, off houses
wells = []
for s, n in ((56, -8), (88, 8), (72, -8), (42, 8)):
    wells.append({"c": list(along_tract(s, n)), "r": 1.35})

# willow / copse — varied sizes and shapes, banks + corners, not a uniform scatter
willow = []
willow_places = [
    # riparian, elongated, different lengths
    (along_river(-90, 14), 22, 9, 80, 90, "bank"),
    (along_river(-78, -13), 18, 8, 80, 91, "bank"),
    (along_river(55, 13), 20, 9, 80, 92, "bank"),
    (along_river(70, -14), 24, 10, 80, 93, "bank"),
    (along_river(95, 12), 16, 8, 75, 94, "bank"),
    (along_river(100, -16), 18, 9, 85, 95, "bank"),
    (along_river(-100, 12), 17, 8, 80, 96, "bank"),
    (along_river(-15, -16), 12, 7, 80, 97, "bank"),
    (along_river(10, 16), 11, 7, 70, 98, "bank"),
    # corner / field clumps of different character
    ((-92, 82), 16, 14, 25, 100, "copse"),
    ((-80, 50), 11, 9, -15, 101, "copse"),
    ((118, 82), 20, 13, 10, 102, "copse"),
    ((122, 40), 13, 16, 80, 103, "copse"),
    ((118, -70), 18, 12, -20, 104, "copse"),
    ((85, -78), 12, 10, 15, 105, "copse"),
    ((-92, -70), 20, 14, 30, 106, "copse"),
    ((-70, -42), 10, 13, 60, 107, "copse"),
    ((40, -78), 14, 9, 5, 108, "copse"),
    ((-30, 88), 13, 10, 8, 109, "copse"),
]
for (c, rx, ry, ang, seed, kind) in willow_places:
    if isinstance(c, (list, tuple)) and len(c) == 2:
        cx, cy = c
    else:
        cx, cy = c
    g = Polygon(smooth_blob(cx, cy, rx, ry, n=14 if kind == "bank" else 16, j=0.28 if kind == "copse" else 0.20,
                            ang_deg=ang, seed=seed))
    # don't swallow the village core or the river channel
    if g.intersects(civic_u.buffer(4)):
        g = g.difference(civic_u.buffer(4))
    if g.is_empty:
        continue
    willow.append({"poly": pts_of(g), "c": [cx, cy], "kind": kind})

# shrubs: clustered near copses only, not a regular sprinkle
mezh_shrubs = []
rs_sh = random.Random(17)
for w in willow:
    cg = poly_of(w["poly"])
    if cg.is_empty:
        continue
    minx, miny, maxx, maxy = cg.buffer(14).bounds
    n_try = 3 if w.get("kind") == "bank" else 5
    for _ in range(n_try):
        cx, cy = rs_sh.uniform(minx, maxx), rs_sh.uniform(miny, maxy)
        q = Point(cx, cy)
        if cg.contains(q) or q.distance(riv_line) < 5 or (not FRAME.buffer(-6).contains(q)):
            continue
        if 2 < cg.distance(q) < 14:
            mezh_shrubs.append({"c": [cx, cy], "r": rs_sh.uniform(2.0, 3.8) if w.get("kind") == "bank" else rs_sh.uniform(2.6, 5.0),
                                "kind": "tree" if rs_sh.random() < 0.4 else "bush"})

# paths
paths = [
    {"pts": [list(along_tract(48, 0)), list(along_river(-34, 28))]},
    {"pts": [list(along_tract(-20, 0)), list(along_river(32, -12))]},
    {"pts": [list(along_tract(-20, 0)), list(along_river(-28, -50))]},
    {"pts": [list(along_tract(-24, 0)), list(along_river(8, -32))]},
    {"pts": [list(along_tract(-30, 0)), [pdx, pdy]]},
    {"pts": [list(along_tract(88, 0)), list(along_tract(88, -1 and 0 or 0))]},
]
# fix the last dummy path: north gate approach is the tract itself
paths = paths[:-1]
paths.append({"pts": [list(along_tract(70, 0)), list(along_tract(70, -20))]})

# ---------- okolina hugs khutor + south farm ----------
env = [Polygon(y["poly"]) for y in yards]
for k in ("inn", "starosta", "market", "warehouse", "forge", "outpost"):
    env.append(Polygon(landmarks[k]["poly"]))
for m in mills:
    env.append(Polygon(m["poly"]))
env += [Polygon(miller_barns[0]["poly"]), Polygon(millstone_yard["poly"]),
        Polygon(paddock["poly"]), _cem_g, meadow_g if not meadow_g.is_empty else Polygon(),
        Polygon(tonya["poly"])]
for g in gardens:
    env.append(poly_of(g["poly"]))
core = unary_union([g for g in env if g is not None and not g.is_empty])
hull = core.buffer(10)
if hull.geom_type == "MultiPolygon":
    parts = sorted(hull.geoms, key=lambda q: q.area, reverse=True)
    hull = parts[0]
    for q in parts[1:]:
        if q.distance(hull) < 24:
            hull = unary_union([hull, q.buffer(10)])
south_arm = LineString([along_tract(s, 0) for s in range(-50, 20, 4)]).buffer(10)
# v6: northern arm so the palisade closes on the sheet, north of the yards (not among them)
s_north = None
for s in np.linspace(70, 150, 200):
    x, y = along_tract(s, 0)
    if not FRAME.buffer(-3.6).contains(Point(x, y)):
        s_north = float(s)
        break
if s_north is None:
    s_north = 112.0
north_arm = LineString([along_tract(s, 0) for s in np.linspace(78, s_north, 24)]).buffer(11, cap_style=1)
hull = unary_union([hull, south_arm, north_arm])
hull = hull.intersection(FRAME.buffer(-3.4))
if hull.geom_type == "MultiPolygon":
    hull = max(hull.geoms, key=lambda q: q.area)
# round the clip so the north edge is not a straight cut along the frame
hull = hull.buffer(-2.0, join_style=1).buffer(2.2, join_style=1)
if hull.geom_type == "MultiPolygon":
    hull = max(hull.geoms, key=lambda q: q.area)
oko_pts = wave_ring(pts_of(hull), amp=3.2, waves=6, seed=5)
oko_pts = [[min(max(px, XM0 + 2.8), XM1 - 2.8), min(max(py, YM0 + 2.8), YM1 - 2.8)]
           for px, py in oko_pts]
oko_g = Polygon(oko_pts)
if not oko_g.is_valid:
    oko_g = oko_g.buffer(0)
oko_g = oko_g.intersection(FRAME.buffer(-2.6))
if oko_g.geom_type == "MultiPolygon":
    oko_g = max(oko_g.geoms, key=lambda q: q.area)
oko_pts = pts_of(oko_g)

# gates: tract ∩ okolina boundary
tract_line = LineString([along_tract(s, 0) for s in range(-160, 180, 3)])
inter = tract_line.intersection(oko_g.boundary)
gate_pts = []
if inter.geom_type == "Point":
    gate_pts = [inter]
elif inter.geom_type == "MultiPoint":
    gate_pts = list(inter.geoms)
elif hasattr(inter, "geoms"):
    for g in inter.geoms:
        if g.geom_type == "Point":
            gate_pts.append(g)
        elif g.geom_type == "LineString" and g.length > 0:
            gate_pts.append(g.interpolate(0.5, normalized=True))

def _side(p):
    # NNE vs SSW by y / s along tract
    s = p.x * TX + p.y * TY
    return s

gate_pts = [p for p in gate_pts if FRAME.buffer(-4).contains(p) and p.distance(riv_line) > 8]
gate_pts.sort(key=_side)
gates = []
if len(gate_pts) >= 2 and abs(_side(gate_pts[-1]) - _side(gate_pts[0])) >= 30:
    for name, p in (("ssw", gate_pts[0]), ("nne", gate_pts[-1])):
        s = p.x * TX + p.y * TY
        gates.append({"name": name, "c": [p.x, p.y], "s": float(s)})
elif gate_pts:
    p = gate_pts[0]
    s = _side(p)
    if s >= 0:
        gates.append({"name": "nne", "c": [p.x, p.y], "s": float(s)})
    else:
        gates.append({"name": "ssw", "c": [p.x, p.y], "s": float(s)})
# fallback: if a side is missing or both sit on the same approach, pin to the tract
def _gate_fallback(name, s_guess):
    p = Point(*along_tract(s_guess, 0))
    return {"name": name, "c": [p.x, p.y], "s": float(s_guess)}
if not any(g["name"] == "nne" for g in gates) or (gates and min(g["s"] for g in gates if g["name"]=="nne") < 85):
    gates = [g for g in gates if g["name"] != "nne"]
    gates.append(_gate_fallback("nne", s_north - 2))
if not any(g["name"] == "ssw" for g in gates) or (len([g for g in gates if g["name"]=="ssw"]) and max(g["s"] for g in gates if g["name"]=="ssw") > -10):
    gates = [g for g in gates if g["name"] != "ssw"]
    gates.append(_gate_fallback("ssw", -50))

# ---------- paths, bushes and haystacks south / south-east of the okolina (no new numbers) ----------
stacks = []
rs_out = random.Random(44)
# tracks from the south approach to the meadow and the willow
paths.append({"pts": [list(along_tract(-22, 0)), list(along_river(6, -22)),
                      list(along_river(-12, -30))]})
paths.append({"pts": [list(along_tract(-30, 8)), list(along_river(24, -36)),
                      list(along_river(-8, -48))]})
paths.append({"pts": [list(along_tract(-40, 0)), list(along_river(48, -20)),
                      list(along_river(70, -18))]})
# around the outside of the south-east palisade toward the unnumbered stacks
paths.append({"pts": [[18.0, -80.0], [37.5, -85.5], [57.0, -82.0], [73.0, -70.0], [92.0, -70.0]]})
# shrubs in the empty grass outside the palisade, south and south-east
for (cx, cy, r, kind) in (
    (70, -72, 3.4, "bush"), (88, -64, 4.2, "bush"), (96, -52, 3.6, "tree"),
    (108, -60, 4.8, "tree"), (78, -82, 3.2, "bush"), (54, -80, 3.8, "bush"),
    (100, -78, 4.0, "tree"), (120, -48, 3.5, "bush"), (64, -88, 3.0, "bush"),
    (42, -86, 3.6, "bush"), (86, -48, 3.1, "bush"),
    (48, -78, 3.3, "bush"), (62, -76, 3.7, "tree"), (80, -62, 3.4, "bush"),
    (32, -84, 3.2, "bush"), (68, -80, 3.0, "bush"),
):
    q = Point(cx, cy)
    if not FRAME.buffer(-6).contains(q):
        continue
    if not oko_g.is_empty and oko_g.buffer(2).contains(q):
        continue
    if q.distance(riv_line) < 8:
        continue
    mezh_shrubs.append({"c": [cx, cy], "r": r, "kind": kind})
# a couple of haystacks in the south-east grass, unnumbered
for (sx, sy) in ((92, -70), (74, -86), (110, -56), (58, -80)):
    q = Point(sx, sy)
    if FRAME.buffer(-8).contains(q) and (oko_g.is_empty or not oko_g.buffer(3).contains(q)):
        stacks.append({"c": [sx, sy], "r": 3.4})

# ---------- v5: fill the bare grass south-east of the okolina (no new numbers) ----------
# a hedge-row boundary (mezha) with shrubs, low stumps, small haycocks and a track that crosses the mezhas
mezhi = [
    [[76.0, -8.0], [88.0, -10.5], [100.0, -7.5], [112.0, -10.5], [126.0, -8.0], [137.0, -11.0]],
    [[78.0, -27.0], [92.0, -30.0], [106.0, -26.0], [120.0, -31.0], [137.0, -28.0]],
    [[40.0, -88.0], [52.0, -87.0], [66.0, -89.0]],
    # v6: northwest hedgerow outside the palisade
    [[-42.0, 96.0], [-55.0, 91.0], [-68.0, 84.0], [-80.0, 74.0], [-88.0, 62.0]],
]
paths.append({"pts": [[92.0, -66.0], [96.0, -53.0], [102.0, -42.0], [108.0, -31.0], [103.0, -19.0], [98.0, -9.0], [96.0, -1.0]]})
paths.append({"pts": [[103.0, -41.0], [112.0, -44.0], [121.0, -41.0], [130.0, -45.0]]})
rs_m = random.Random(57)
def _free_se(x, y, rmin=2.5):
    q = Point(x, y)
    if not FRAME.buffer(-4).contains(q):
        return False
    if not oko_g.is_empty and oko_g.buffer(3.5).contains(q):
        return False
    if q.distance(riv_line) < 11:
        return False
    for sh in mezh_shrubs:
        if q.distance(Point(*sh["c"])) < rmin + float(sh["r"]) + 0.8:
            return False
    for st in stacks:
        if q.distance(Point(*st["c"])) < rmin + 3.0:
            return False
    for w in willow:
        wg = Polygon(w["poly"]) if w.get("poly") else None
        if wg is not None and not wg.is_empty and q.distance(wg) < rmin + 1.2:
            return False
    return True
for ml in mezhi:
    ln = LineString(ml)
    n = int(ln.length / 6.5)
    for i in range(1, n):
        pt = ln.interpolate(i / n, normalized=True)
        x, y = pt.x + rs_m.uniform(-1.4, 1.4), pt.y + rs_m.uniform(-1.4, 1.4)
        if _free_se(x, y):
            mezh_shrubs.append({"c": [round(x, 2), round(y, 2)],
                                "r": round(rs_m.uniform(1.6, 2.5), 2),
                                "kind": "bush" if rs_m.random() < 0.8 else "tree"})
stumps = []
for (cx, cy, k, spread) in ((118.0, -18.0, 6, 7.0), (84.0, -38.0, 4, 5.0), (128.0, -42.0, 3, 5.0),
                            (82.0, -16.0, 2, 4.0), (110.0, -2.0, 3, 5.0), (82.0, -50.0, 3, 4.0)):
    for _ in range(k):
        x, y = cx + rs_m.uniform(-spread, spread), cy + rs_m.uniform(-spread, spread) * 0.8
        if _free_se(x, y):
            stumps.append({"c": [round(x, 2), round(y, 2)], "r": round(rs_m.uniform(1.0, 1.4), 2)})
small_cocks = [{"c": c} for c in ([85.0, -14.5], [92.0, -15.5], [114.0, -23.0], [121.0, -25.0], [127.0, -37.0],
                                  [134.0, -34.0], [97.0, -24.0], [76.0, -44.0], [88.0, -55.0], [60.0, -83.0], [30.0, -83.0])
               if _free_se(*c)]

# v6: path from the palisade toward the northwest copse, stumps, a small woodpile (no new numbers)
paths.append({"pts": [[-30.0, 74.0], [-44.0, 80.0], [-58.0, 86.0], [-74.0, 90.0], [-90.0, 86.0]]})
for (cx, cy, k, spread) in ((-60.0, 70.0, 4, 6.0), (-78.0, 58.0, 3, 5.0), (-48.0, 88.0, 3, 4.5)):
    for _ in range(k):
        x, y = cx + rs_m.uniform(-spread, spread), cy + rs_m.uniform(-spread, spread) * 0.8
        if _free_se(x, y, rmin=2.2):
            stumps.append({"c": [round(x, 2), round(y, 2)], "r": round(rs_m.uniform(1.0, 1.4), 2)})
# a couple of explicit stumps in the open SE grass (the old cluster sat under a bush)
for c in ([78.0, -54.0], [80.5, -45.0], [73.0, -51.0]):
    if _free_se(*c, rmin=2.2):
        stumps.append({"c": [round(c[0], 2), round(c[1], 2)], "r": 1.2})
# decorative woodpile in the NW grass (unnumbered; №19 stays at the mill piles)
deco_woodpiles = []
wx, wy, wang = -66.0, 64.0, 18
if _free_se(wx, wy, rmin=4.0):
    deco_woodpiles.append({"poly": rotbox_pts(wx, wy, 5.4, 3.0, wang), "c": [wx, wy]})

# ---------- roofs / water for marker placement ----------
_roof_list = []
for y in yards:
    _roof_list.append(Polygon(y["house"]))
    if y.get("shed"):
        _roof_list.append(Polygon(y["shed"]))
for k, v in landmarks.items():
    if k == "plaza":
        continue
    _roof_list.append(Polygon(v["poly"]))
for m in mills:
    _roof_list.append(Polygon(m["poly"]))
for b in miller_barns:
    _roof_list.append(Polygon(b["poly"]))
_roof_list.append(Polygon(millstone_yard["poly"]))
_roofs = unary_union([g for g in _roof_list if not g.is_empty]).buffer(1.2)
_water = water.buffer(0)

ICON_R = 5.6          # metres; disc ≈ 28 px at 6 px/m plus a little air
MIN_D = 14.0          # renderer min_d ≈ 11.2 m; keep more space so the village is not a pile of circles

def _clear(x, y, extra=None):
    p = Point(x, y)
    if not FRAME.buffer(-9).contains(p):
        return False
    disc = p.buffer(ICON_R)
    if disc.intersects(_roofs) or disc.intersects(_water):
        return False
    if extra is not None and not extra.is_empty and disc.intersects(extra):
        return False
    # not on the deck / tract centre
    if disc.intersects(Polygon(deck_pts)):
        return False
    return True

def _search(seeds, extra=None, ring_r=(10, 14, 18, 22, 28)):
    for s in seeds:
        if s is None:
            continue
        if _clear(s[0], s[1], extra=extra):
            return [s[0], s[1]]
    for s in seeds:
        if s is None:
            continue
        for rad in ring_r:
            for k in range(16):
                a = 2 * math.pi * k / 16
                x, y = s[0] + rad * math.cos(a), s[1] + rad * math.sin(a)
                if _clear(x, y, extra=extra):
                    return [x, y]
    # last resort: ignore other-marker extra, but NEVER return a roof/water hit
    if seeds:
        s0 = seeds[0]
        for rad in range(6, 56, 2):
            for k in range(24):
                a = 2 * math.pi * k / 24 + 0.2
                x, y = s0[0] + rad * math.cos(a), s0[1] + rad * math.sin(a)
                if _clear(x, y, extra=extra):
                    return [x, y]
        for rad in range(6, 56, 2):
            for k in range(24):
                a = 2 * math.pi * k / 24
                x, y = s0[0] + rad * math.cos(a), s0[1] + rad * math.sin(a)
                if _clear(x, y, extra=None):
                    return [x, y]
    # give up on a safe land point near origin-north
    for s in ((0, 20), (10, 30), (-10, 30), (20, 40)):
        if _clear(*s):
            return list(s)
    return [0.0, 20.0]

places = []

def add_place(n, name, group, seeds, anchor=None):
    extra = None
    if places:
        extra = unary_union([Point(*p["markers"][0]).buffer(MIN_D) for p in places])
    xy = _search(seeds, extra=extra)
    rec = {"n": n, "name": name, "group": group, "markers": [xy]}
    if anchor is not None:
        rec["anchor"] = list(anchor)
    places.append(rec)

def rim(g, toward, dist=11):
    if g is None or g.is_empty:
        return list(toward)
    c = g.centroid
    vx, vy = toward[0] - c.x, toward[1] - c.y
    L = math.hypot(vx, vy) or 1
    # start at rim + dist
    p = nearest_points(g.exterior, Point(c.x + vx / L * 80, c.y + vy / L * 80))[0]
    return [p.x + vx / L * (dist - 0), p.y + vy / L * (dist - 0)]

# seeds chosen on free grass beside each object (not on the roof)
add_place(1, "Ссыпной двор «Мучная мера»", "places",
          [list(along_tract(50, -10)), list(along_tract(62, 6)), list(along_tract(42, 4))],
          anchor=(mx, my))
add_place(2, "Постоялый двор «Тень брода»", "places",
          [list(along_tract(34, 6)), list(along_tract(26, 6)), list(along_tract(34, -28))],
          anchor=(ix, iy))
add_place(3, "Казённый склад под печатью", "places",
          [list(along_tract(50, -34)), list(along_tract(58, -34)), list(along_tract(42, -30))],
          anchor=(wx, wy))
add_place(4, "Брод тракта", "places",
          [list(along_tract(-22, -11)), list(along_tract(-26, 10)), list(along_tract(-18, -12))],
          anchor=(0, 0))
add_place(5, "Мельничный ряд", "places",
          [list(along_river(-50, 32)), list(along_river(-44, 32)), list(along_river(-56, 32))],
          anchor=list(along_river(-50, 20.8)))
add_place(6, "Старшин двор", "places",
          [list(along_tract(70, 8)), list(along_tract(78, 0)), list(along_tract(70, 16))],
          anchor=(sx, sy))
add_place(7, "Кузня и колёсная", "places",
          [list(along_tract(28, -36)), list(along_tract(20, -30)), list(along_tract(36, -34))],
          anchor=(fx, fy))
add_place(8, "Малая застава у брода", "places",
          [list(along_tract(-16, 18)), list(along_tract(-24, 16)), list(along_tract(-10, 16))],
          anchor=(ox, oy))
add_place(9, "Плотина, запруда и лотки", "places" and "farm",
          [list(along_river(-62, 20)), list(along_river(-68, 18)), list(along_river(-56, 20))],
          anchor=list(dam_c))
# fix group typo: farm
places[-1]["group"] = "farm"
add_place(10, "Двор жерновов", "farm",
          [list(along_river(-46, 40)), list(along_river(-54, 38)), list(along_river(-40, 40))],
          anchor=(msx, msy))
add_place(11, "Амбары мельников", "farm",
          [list(along_river(-70, 46)), list(along_river(-62, 48)), list(along_river(-76, 44))],
          anchor=list(miller_barns[0]["c"]))
add_place(12, "Берег у брода", "farm",
          [list(along_tract(-20, -16)), list(along_river(8, -14)), list(along_tract(-28, -14))],
          anchor=list(along_river(6, -10)))
add_place(13, "Тоня и долблёнки", "farm",
          [list(along_river(32, -22)), list(along_river(24, -20)), list(along_river(38, -22))],
          anchor=(tnx, tny))
add_place(14, "Вешала, сушка и вяление рыбы", "farm",
          [list(along_river(42, -28)), list(along_river(50, -26)), list(along_river(34, -28))],
          anchor=(rkx, rky))
# gardens south — marker by the south plots
g_south = [g for g in gardens if g["c"][1] < -10]
g_seed = g_south[0]["c"] if g_south else list(along_river(8, -32))
add_place(15, "Огороды", "farm",
          [list(along_river(8, -46)), list(along_river(22, -48)), list(along_river(-6, -48)),
           [g_seed[0], g_seed[1] - 12]],
          anchor=g_seed)
add_place(16, "Колодцы", "farm",
          [list(along_tract(88, 16)), list(along_tract(56, 8)), list(along_tract(72, 10))],
          anchor=list(along_tract(56, -8)))
if cattle_pens:
    add_place(17, "Скотные дворы", "farm",
              [[p["c"][0] + 12, p["c"][1] + 6] for p in cattle_pens] + [list(along_tract(96, -16))],
              anchor=cattle_pens[0]["c"])
else:
    add_place(17, "Скотные дворы", "farm", [list(along_tract(96, -16))])
add_place(18, "Малый загон", "farm",
          [[pdx - 14, pdy - 2], [pdx + 14, pdy - 6], [pdx, pdy - 16]],
          anchor=[pdx, pdy])
add_place(19, "Дровяники и запас на лотки", "farm",
          [[w["c"][0] + 8, w["c"][1] + 6] for w in woodpiles] + [list(along_tract(62, -36))],
          anchor=woodpiles[0]["c"])
add_place(20, "Пожня у реки", "farm",
          [list(along_river(10, -28)), list(along_river(20, -30)), list(along_river(-5, -26))],
          anchor=list(along_river(10, -18)))
add_place(21, "Кладбище", "farm",
          [[cex - 16, cey - 2], [cex + 16, cey - 8], [cex, cey - 18]],
          anchor=[cex, cey])
g0 = next((g for g in gates if g["name"] == "nne"), gates[0])
add_place(22, "Околица с воротами", "farm",
          [list(along_tract(g0["s"] - 6, 12)), list(along_tract(g0["s"], -12)),
           [g0["c"][0] - 8, g0["c"][1] - 6]],
          anchor=g0["c"])
add_place(23, "Жилые дворы", "farm",
          [list(along_tract(88, 0)), list(along_tract(104, 0)), list(along_tract(88, 16))],
          anchor=list(along_tract(88, 0)))
# willow marker by a south-west bank clump
w24 = next((w for w in willow if w["c"][0] < -40 and w["c"][1] < 0), willow[3] if len(willow) > 3 else willow[0])
add_place(24, "Ивняк и поросль берега", "farm",
          [[w24["c"][0] + 10, w24["c"][1] - 8], [w24["c"][0] + 14, w24["c"][1]],
           list(along_river(70, -24))],
          anchor=w24["c"])

# force a few markers back to their objects, one by one, keeping spacing
_force_order = [5, 11, 10, 20, 9, 1]
_force = {
    5: [list(along_river(-50, 32)), list(along_river(-56, 32)), list(along_river(-44, 33)),
        list(along_river(-50, 36))],
    11: [list(along_river(-70, 46)), list(along_river(-62, 48)), list(along_river(-76, 44))],
    10: [list(along_river(-64, 42)), list(along_river(-70, 40)), list(along_river(-58, 42))],
    1: [list(along_tract(50, -12)), list(along_tract(62, 4)), list(along_tract(40, 2))],
    6: [list(along_tract(44, 8)), list(along_tract(52, -8)), list(along_tract(36, -8))],
    9: [list(along_river(-62, 20)), list(along_river(-68, 18)), list(along_river(-70, 14))],
    20: [list(along_river(20, -34)), list(along_river(-20, -32)), list(along_river(8, -34))],
    22: [list(along_tract(g0["s"] - 8, 12)), list(along_tract(g0["s"] + 2, -12))],
}
for n in _force_order:
    rec = next(p for p in places if p["n"] == n)
    extra = unary_union([Point(*p["markers"][0]).buffer(MIN_D) for p in places if p is not rec])
    rec["markers"] = [_search(_force[n], extra=extra)]

# light pairwise spread
for _ in range(20):
    moved = False
    for a in places:
        for b in places:
            if a is b:
                continue
            ax, ay = a["markers"][0]; bx, by = b["markers"][0]
            d = math.hypot(ax - bx, ay - by)
            if d >= MIN_D or d < 1e-6:
                continue
            ux, uy = (ax - bx) / d, (ay - by) / d
            for rec, sign in ((a, 1), (b, -1)):
                nx = rec["markers"][0][0] + sign * ux * (MIN_D - d) / 2
                ny = rec["markers"][0][1] + sign * uy * (MIN_D - d) / 2
                extra = unary_union([Point(*p["markers"][0]).buffer(MIN_D) for p in places if p is not rec])
                if _clear(nx, ny, extra=None) and (extra is None or Point(nx, ny).distance(extra) >= ICON_R):
                    rec["markers"] = [[nx, ny]]
                    moved = True
    if not moved:
        break

# last cleanup: if a marker still sits on a roof or water, walk it out
for rec in places:
    x, y = rec["markers"][0]
    if _clear(x, y):
        continue
    extra = unary_union([Point(*p["markers"][0]).buffer(MIN_D) for p in places if p is not rec])
    rec["markers"] = [_search([rec["markers"][0], rec.get("anchor") or rec["markers"][0]], extra=extra)]

# no hard pin for 1/2/3/5/9/11 — those are placed with short clear leaders below
_hard = {10: [86.0, 50.0], 23: [98.0, 80.0], 16: [84.0, 85.5], 12: [-28.0, -16.0]}
for rec in places:
    if rec["n"] in _hard and _clear(*_hard[rec["n"]]):
        rec["markers"] = [_hard[rec["n"]]]
    elif rec["n"] in _hard:
        rec["markers"] = [_search([_hard[rec["n"]]], extra=None)]

# re-check pairwise after pins
for _ in range(12):
    moved = False
    for a in places:
        for b in places:
            if a is b:
                continue
            ax, ay = a["markers"][0]; bx, by = b["markers"][0]
            d = math.hypot(ax - bx, ay - by)
            if d >= MIN_D or d < 1e-6:
                continue
            ux, uy = (ax - bx) / d, (ay - by) / d
            for rec, sign in ((a, 1), (b, -1)):
                nx = rec["markers"][0][0] + sign * ux * (MIN_D - d) / 2
                ny = rec["markers"][0][1] + sign * uy * (MIN_D - d) / 2
                if _clear(nx, ny):
                    rec["markers"] = [[nx, ny]]
                    moved = True
    if not moved:
        break

# final hard pins (after all spreads) — only if still clear
for rec in places:
    if rec["n"] in _hard and _clear(*_hard[rec["n"]]):
        rec["markers"] = [_hard[rec["n"]]]

nums = [p["n"] for p in places]
assert nums == list(range(1, 25)), nums

mind, pair = 1e9, None
for i, a in enumerate(places):
    for b in places[i + 1:]:
        d = math.hypot(a["markers"][0][0] - b["markers"][0][0], a["markers"][0][1] - b["markers"][0][1])
        if d < mind:
            mind, pair = d, (a["n"], b["n"])

def tract_frame_hit(sign):
    last = [0, 0]
    for t in np.linspace(8, 300, 400):
        x, y = sign * t * TX, sign * t * TY
        if not (XM0 < x < XM1 and YM0 < y < YM1):
            return last
        last = [x, y]
    return last

at_ssw = tract_frame_hit(-1)
# v6: north arrow in the NE grass between palisade and copse; shaft along the tract (NNE)
ANG_NNE = 90 - 30.3
at_nne = [95.5, 97.8]
lab_nne = [118.0, 93.0]
lab_ssw = [at_ssw[0] + 32.0, YM0 + 12.5]

arrows = [
    {"name": "polud", "text": "к Полуденке ~34 км", "label": "к Полуденке\n~34 км", "label_pad": 8,
     "bearing_deg": 327.4, "ang_math": ANG_NNE, "L": 38, "tail": 1.08,
     "at": at_nne, "side": "NNE", "label_at": lab_nne, "label_px": 32, "linespacing": 1.02,
     "note": "древко параллельно тракту на ССВ, в траве у края листа; пункт назначения — ССЗ"},
    {"name": "yamy", "text": "к Грибным Ямам ~20 км", "label": "к Грибным Ямам\n~20 км",
     "bearing_deg": 210.3, "ang_math": 90 - 210.3,
     "at": at_ssw, "side": "SSW", "label_at": lab_ssw, "label_pad": 14, "label_px": 34},
]

tract_pts = [list(along_tract(s, 0)) for s in range(-200, 220, 3)]

# race poly
if race_g.geom_type == "Polygon":
    race_poly = pts_of(race_g)
else:
    parts = as_polys(race_g)
    race_poly = pts_of(max(parts, key=lambda q: q.area)) if parts else []

# feature geometries for short leaders that do not cross roofs
_feat_geom = {
    1: Polygon(landmarks["market"]["poly"]),
    2: Polygon(landmarks["inn"]["poly"]),
    3: Polygon(landmarks["warehouse"]["poly"]),
    5: unary_union([Polygon(m["poly"]) for m in mills]),
    6: Polygon(landmarks["starosta"]["poly"]),
    7: Polygon(landmarks["forge"]["poly"]),
    8: Polygon(landmarks["outpost"]["poly"]),
    9: Polygon(dam_pts),
    10: Polygon(millstone_yard["poly"]),
    11: unary_union([Polygon(b["poly"]) for b in miller_barns]),
    13: Polygon(tonya["poly"]) if tonya.get("poly") else None,
    18: Polygon(paddock["poly"]),
    21: Polygon(cemetery["poly"]),
}

def _rim(g, toward, pad=1.3):
    if g is None or g.is_empty:
        return list(toward)
    gg = g.buffer(pad)
    p = nearest_points(gg.exterior, Point(toward[0], toward[1]))[0]
    return [float(p.x), float(p.y)]

def _leader_ok(mx, my, ax, ay, slack=0.45):
    L = math.hypot(mx - ax, my - ay)
    if L < 0.8:
        return True
    seg = LineString([(mx, my), (ax, ay)])
    # ignore the icon interior and a short bit at the rim
    t0 = min(ICON_R * 0.25 / L, 0.25)
    t1 = max(1.0 - 0.6 / L, t0 + 0.05)
    try:
        seg = LineString([seg.interpolate(t0, normalized=True), seg.interpolate(t1, normalized=True)])
    except Exception:
        pass
    inter = seg.intersection(_roofs)
    ln = 0.0 if inter.is_empty else (inter.length if hasattr(inter, "length") else 0.0)
    return ln <= slack

def _place_short(rec, geom, prefer_deg, dmin=9, dmax=18):
    """Put the marker beside the object with a short leader that does not cross roofs."""
    if geom is None or geom.is_empty:
        return
    extra = unary_union([Point(*p["markers"][0]).buffer(MIN_D) for p in places if p is not rec])
    c = geom.centroid
    cands = []
    for ang in prefer_deg:
        a = math.radians(ang)
        for d in range(dmin, dmax + 1, 2):
            x = c.x + d * math.cos(a)
            y = c.y + d * math.sin(a)
            if not _clear(x, y, extra=extra):
                continue
            rim = _rim(geom, [x, y])
            if _leader_ok(x, y, *rim) and math.hypot(x - rim[0], y - rim[1]) <= 22:
                cands.append((math.hypot(x - c.x, y - c.y), [x, y], rim))
    if not cands:
        # slightly looser: ignore other-marker extra, still never on roof/water, still clear leader
        for ang in prefer_deg + list(range(0, 360, 20)):
            a = math.radians(ang)
            for d in range(8, 28, 2):
                x = c.x + d * math.cos(a)
                y = c.y + d * math.sin(a)
                if not _clear(x, y, extra=None):
                    continue
                # keep MIN_D if possible, but accept 0.8*MIN_D as last resort
                if not extra.is_empty and Point(x, y).distance(extra) < ICON_R:
                    continue
                rim = _rim(geom, [x, y])
                if _leader_ok(x, y, *rim):
                    cands.append((math.hypot(x - c.x, y - c.y) + 8, [x, y], rim))
    if cands:
        cands.sort(key=lambda t: t[0])
        _, xy, rim = cands[0]
        rec["markers"] = [xy]
        rec["anchor"] = rim

# preferred world angles (0=east, 90=north): keep lines on grass, not across the mill roofs
_place_short(next(p for p in places if p["n"] == 1), _feat_geom[1], [90, 120, 60, 150, 30, 180], 10, 16)
_place_short(next(p for p in places if p["n"] == 2), _feat_geom[2], [150, 180, 120, 90, 210], 10, 16)
_place_short(next(p for p in places if p["n"] == 3), _feat_geom[3], [150, 180, 120, 90, 210], 10, 16)
_place_short(next(p for p in places if p["n"] == 5), _feat_geom[5], [90, 120, 60, 150, 30], 11, 18)
_place_short(next(p for p in places if p["n"] == 9), _feat_geom[9], [270, 250, 290, 240, 300, 90, 60], 8, 16)
_place_short(next(p for p in places if p["n"] == 11), _feat_geom[11], [90, 60, 120, 30, 150], 10, 16)

# rim anchors for the rest, only if the leader stays short and clear
_feat_anchor = {
    4: [0.0, 0.0],
    6: landmarks["starosta"]["c"],
    7: landmarks["forge"]["c"],
    8: landmarks["outpost"]["c"],
    10: millstone_yard["c"],
    13: tonya["c"],
    14: fish_racks[2]["c"] if len(fish_racks) > 2 else fish_racks[0]["c"],
    18: paddock["c"],
    20: list(Polygon(meadow["poly"]).centroid.coords[0]) if meadow.get("poly") else None,
    21: cemetery["c"],
    22: next((g["c"] for g in gates if g["name"] == "nne"), None),
}
for rec in places:
    if rec["n"] in (1, 2, 3, 5, 9, 11) and rec.get("anchor"):
        continue
    geom = _feat_geom.get(rec["n"])
    mx, my = rec["markers"][0]
    if geom is not None and not geom.is_empty:
        rim = _rim(geom, [mx, my])
        if math.hypot(mx - rim[0], my - rim[1]) <= 28 and _leader_ok(mx, my, *rim):
            rec["anchor"] = rim
        else:
            rec.pop("anchor", None)
        continue
    anc = _feat_anchor.get(rec["n"])
    if anc is None:
        rec.pop("anchor", None)
        continue
    if math.hypot(mx - anc[0], my - anc[1]) <= 28 and _leader_ok(mx, my, anc[0], anc[1]):
        rec["anchor"] = [float(anc[0]), float(anc[1])]
    else:
        rec.pop("anchor", None)

# verified short-leader pins (checked against roofs, water, and spacing)
# tight seat for №11: walk an offset ring around the barn roofs (not the centroid)
_barns_g = _feat_geom[11]
_hits11 = []
for off in (7.0, 7.6, 8.2, 9.0, 10.0):
    ring = _barns_g.buffer(off)
    if ring.is_empty:
        continue
    rl = ring.exterior if ring.geom_type == "Polygon" else max(ring.geoms, key=lambda q: q.area).exterior
    for i in range(36):
        p = rl.interpolate(i / 36, normalized=True)
        x, y = float(p.x), float(p.y)
        if not _clear(x, y, extra=None):
            continue
        if any(math.hypot(x - p_["markers"][0][0], y - p_["markers"][0][1]) < 12.8
               for p_ in places if p_["n"] != 11):
            continue
        rim = _rim(_barns_g, [x, y])
        dwall = math.hypot(x - rim[0], y - rim[1])
        if _leader_ok(x, y, *rim) and dwall <= 11:
            _hits11.append((dwall, [x, y]))
# meadow seat for №20 — on the hay field, never on the cemetery
_me_g = meadow_g if meadow_g is not None else Polygon()
if getattr(_me_g, "geom_type", "") == "MultiPolygon":
    _me_g = max(_me_g.geoms, key=lambda q: q.area)
_hits20 = []
if _me_g is not None and not _me_g.is_empty:
    minx, miny, maxx, maxy = _me_g.bounds
    for x in range(int(minx) + 2, int(maxx) - 1, 3):
        for y in range(int(miny) + 2, int(maxy) - 1, 3):
            if not _me_g.buffer(-2).contains(Point(x, y)):
                continue
            if _cem_g.contains(Point(x, y)) or Point(x, y).distance(_cem_g) < 6:
                continue
            if not _clear(x, y, extra=None):
                continue
            if any(math.hypot(x - p["markers"][0][0], y - p["markers"][0][1]) < 12.8
                   for p in places if p["n"] != 20):
                continue
            _hits20.append((Point(x, y).distance(_me_g.centroid), [float(x), float(y)]))
_hits20.sort()

_final_pins = {
    5: [67.0, 30.0],
    9: [63.0, -3.0],
    11: (_hits11[0][1] if _hits11 else [80.0, 37.0]),
    12: [-10.0, -25.0],
    6: [16.0, 56.0],
    20: (_hits20[0][1] if _hits20 else [-20.0, -28.0]),
    21: [52.8, -54.2],
    22: list(along_tract(next(g["s"] for g in gates if g["name"]=="nne") - 20, -12)),  # inside, west of the NNE gap
}
_final_geom = {
    5: _feat_geom[5],
    6: _feat_geom[6],
    9: _feat_geom[9],
    11: _feat_geom[11],
    20: _me_g,
    21: _feat_geom[21],
    22: Point(*gates[0]["c"]).buffer(0.1) if False else None,
}
if _final_geom[22] is None:
    _ng = next((g for g in gates if g["name"] == "nne"), None)
    if _ng:
        _final_geom[22] = Point(*_ng["c"]).buffer(1.0)
for n, xy0 in _final_pins.items():
    rec = next(p for p in places if p["n"] == n)
    xy = None
    def _sep_ok(x, y, min_d=12.8):
        for p_ in places:
            if p_ is rec:
                continue
            if math.hypot(x - p_["markers"][0][0], y - p_["markers"][0][1]) < min_d:
                return False
        return True
    for rad in (0, 2, 4, 6, 8, 10, 14):
        for k in range(1 if rad == 0 else 16):
            a = 2 * math.pi * k / 16
            x = xy0[0] + rad * math.cos(a)
            y = xy0[1] + rad * math.sin(a)
            ok = _clear(x, y, extra=None) and _sep_ok(x, y)
            if ok:
                geom = _final_geom.get(n)
                if geom is not None:
                    rim = _rim(geom, [x, y])
                    if _leader_ok(x, y, *rim):
                        rec["anchor"] = rim
                    else:
                        rec.pop("anchor", None)
                xy = [x, y]
                break
        if xy:
            break
    if xy:
        rec["markers"] = [xy]

# ---------- v7: dirt lane south of the ford; clip the fan-shaped garden fill off the road corridor ----------
field_roads = []
# вход в кладбище — западная ограда, чуть севернее дерева в юго-западном углу
_cem_g = Polygon(cemetery["poly"])
_gate = [25.4, -47.6]
# ближайшая точка ограды к выбранному входу
if cemetery.get("fence"):
    _fring = LineString(cemetery["fence"] + [cemetery["fence"][0]])
    _gate = list(_fring.interpolate(_fring.project(Point(*_gate))).coords[0])
cemetery["gate"] = [round(_gate[0], 2), round(_gate[1], 2)]
# конец улочки — на полширины снаружи входа, круглая шапка касается разрыва и не заходит на могилы
_gx, _gy = _gate
_prev = (21.2, -48.6)
_dx, _dy = _gx - _prev[0], _gy - _prev[1]
_L = (_dx * _dx + _dy * _dy) ** 0.5
_end = [_gx - 1.62 * _dx / _L, _gy - 1.62 * _dy / _L]
lane_pts = [
    list(along_tract(-26.5, 3.2)),
    [-4.5, -27.0],
    [-0.5, -28.8],
    [6.0, -33.0],
    [14.0, -40.5],
    [18.0, -46.0],
    [21.2, -48.6],
    _end,
]
_lane = LineString(lane_pts)
_roof_u = unary_union([Polygon(y["house"]) for y in yards] +
                      [Polygon(y["shed"]) for y in yards if y.get("shed")])
assert _lane.distance(_roof_u) > 1.8, _lane.distance(_roof_u)
_keep_out = unary_union([
    LineString(tract_pts).buffer(4.0, cap_style=2, join_style=2),
    _lane.buffer(2.2, cap_style=1, join_style=1),
    _roof_u.buffer(1.4),
    riv_line.buffer(3.0) if riv_line is not None else Polygon(),
])
_new_gardens = []
for rec in gardens:
    g = Polygon(rec["poly"]).buffer(0)
    if g.is_empty:
        continue
    g = g.difference(_keep_out).buffer(0)
    # подровнять лоскуты у среза улочки: убрать тонкие обрезки, скруглить край
    if not g.is_empty:
        g = g.buffer(-1.15).buffer(1.45).buffer(0)
    parts = as_polys(g)
    for q in parts:
        if q.area < 24 or q.buffer(-1.05).is_empty:
            continue
        q = q.simplify(0.35, preserve_topology=True)
        if q.is_empty or q.area < 24:
            continue
        _new_gardens.append({"poly": pts_of(q), "c": [q.centroid.x, q.centroid.y]})
gardens = _new_gardens
field_roads.append({"name": "south_yards", "pts": lane_pts, "w": 3.0,
                    "note": "улочка от тракта южнее брода к дворам, огородам и входу в кладбище"})

# №12 и №15 — на траве у своих объектов, не на улочке и не на крышах
_house12 = Polygon(yards[9]["house"])
_pin12, _pin15 = [-17.0, -39.5], [8.2, -47.2]
if not _clear(*_pin12):
    _cand12 = None
    _best12 = 1e9
    for _x in [i * 0.4 - 22 for i in range(20)]:
        for _y in [i * 0.4 - 45 for i in range(25)]:
            if not _clear(_x, _y):
                continue
            if Point(_x, _y).distance(_lane) < 6.5:
                continue
            _d = Point(_x, _y).distance(_house12)
            if _d < 16 and _d < _best12:
                _best12, _cand12 = _d, [_x, _y]
    if _cand12:
        _pin12 = _cand12
_g15 = unary_union([Polygon(g["poly"]) for g in gardens
                    if g["c"][1] < -10 and g["c"][0] > -8])
if _g15 is None or _g15.is_empty:
    _g15 = Polygon()
if (not _g15.is_empty) and (not _g15.contains(Point(*_pin15))):
    _cand, _best = None, 1e9
    _minx, _miny, _maxx, _maxy = _g15.bounds
    _x = _minx
    while _x <= _maxx:
        _y = _miny
        while _y <= _maxy:
            _q = Point(_x, _y)
            if _g15.contains(_q) and _q.distance(_roof_u) >= 5.3 and _q.distance(_lane) >= 6.5:
                _d = _q.distance(Point(*_pin15))
                if _d < _best:
                    _best, _cand = _d, [_x, _y]
            _y += 0.8
        _x += 0.8
    if _cand:
        _pin15 = _cand
for rec in places:
    if rec["n"] == 12:
        rec["markers"] = [_pin12]
        rec["anchor"] = list(nearest_points(Point(*_pin12), _house12.exterior)[1].coords[0])
    elif rec["n"] == 15:
        rec["markers"] = [_pin15]
        rec.pop("anchor", None)
        if not _g15.is_empty:
            _p15 = Point(*_pin15)
            if _g15.contains(_p15):
                _core = _g15.intersection(_p15.buffer(8))
                if not _core.is_empty:
                    _anc = list(_core.centroid.coords[0])
                    if math.hypot(_anc[0] - _pin15[0], _anc[1] - _pin15[1]) >= 5:
                        rec["anchor"] = _anc
            else:
                rec["anchor"] = list(nearest_points(_p15, _g15)[1].coords[0])

data = {
    "meta": {
        "id": "tenisty-brod",
        "title": "Тенистый Брод",
        "subtitle": "водяные мельницы и брод · Сумеречные поля\nчерновик кампании «Пыль под Хребтом», не канон",
        "extent": EXTENT,
        "yards": len(yards),
        "seed": 71,
        "scale_note": "метры, север вверх",
        "version": "v8",
        "origin": "local (0,0) = tract ford; layout brod (130,184) is ~7.5 km NNE and was not moved",
    },
    "color": "#5a4030",
    "tract": {"pts": tract_pts, "w": 6.0},
    "okolina": {"pts": oko_pts, "gates": gates},
    "yards": [
        {k: v for k, v in y.items() if k in ("poly", "house", "shed", "has_garden", "has_cattle", "s", "side")}
        for y in yards
    ],
    "landmarks": {k: {kk: vv for kk, vv in v.items() if kk in ("poly", "kind", "label", "yard", "c")}
                  for k, v in landmarks.items()},
    "river": {"pts": riv_pts, "w": 10.5, "widths": riv_w, "flow_heading": 259.7},
    "ford": {"poly": pts_of(ford_poly), "deck": deck_pts, "shoal": pts_of(shoal)},
    "dam": {"poly": dam_pts, "c": list(dam_c)},
    "pond": {"poly": pts_of(pond)},
    "foam": {"strokes": foam_strokes},
    "race": {"pts": [list(p) for p in race_ctrl], "poly": race_poly},
    "mills": mills,
    "millstone_yard": millstone_yard,
    "miller_barns": miller_barns,
    "gardens": gardens,
    "wells": wells,
    "cattle_pens": cattle_pens,
    "paddock": paddock,
    "cemetery": cemetery,
    "meadow": meadow,
    "tonya": tonya,
    "boats": boats,
    "fish_racks": fish_racks,
    "woodpiles": woodpiles,
    "deco_woodpiles": deco_woodpiles,
    "stacks": stacks,
    "stumps": stumps,
    "mezhi": mezhi,
    "small_cocks": small_cocks,
    "willow": willow,
    "mezh_shrubs": mezh_shrubs,
    "paths": paths,
    "field_roads": field_roads,
    "places": places,
    "arrows": arrows,
}

OUT.write_text(json.dumps(data, ensure_ascii=False))
print("wrote", OUT, "bytes", OUT.stat().st_size)
print("extent", EXTENT, "S_ref", S_REF, "W would be", 96 + int(round((XM1 - XM0) * S_REF)) + 44 + 1120 + 96)
print("yards", len(yards), "cattle", sum(1 for y in yards if y.get("has_cattle")),
      "gardens", len(gardens), "willow", len(willow), "shrubs", len(mezh_shrubs),
      "haycocks", len(haycocks), "boats", len(boats), "racks", len(fish_racks),
      "gates", [(g["name"], [round(c, 1) for c in g["c"]]) for g in gates])
mind, pair = 1e9, None
for i, a in enumerate(places):
    for b in places[i + 1:]:
        d = math.hypot(a["markers"][0][0] - b["markers"][0][0], a["markers"][0][1] - b["markers"][0][1])
        if d < mind:
            mind, pair = d, (a["n"], b["n"])
print("min marker dist", pair, round(mind, 1))
print("places", [(p["n"], [round(p["markers"][0][0], 1), round(p["markers"][0][1], 1)]) for p in places])
hits = 0
for p in places:
    x, y = p["markers"][0]
    disc = Point(x, y).buffer(ICON_R)
    if disc.intersects(_water):
        print("  WATER", p["n"], p["name"])
        hits += 1
    for g in _roof_list:
        if disc.intersects(g):
            print("  ROOF", p["n"], p["name"])
            hits += 1
            break
print("json-level water/roof hits", hits)
