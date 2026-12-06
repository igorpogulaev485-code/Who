#!/usr/bin/env python3
"""Generate cities/poludenka-city.json — local metres, x east, y north.
Livlier village: curved tract, plazas, alleys, irregular plots, strip fields.
"""
import json, math, random
from pathlib import Path
from shapely.geometry import Polygon, LineString, Point, box, MultiPolygon, GeometryCollection, MultiPoint
from shapely.ops import unary_union, nearest_points, voronoi_diagram
from shapely import affinity

OUT = Path("/workspace/new-campaign/map-system/cities/poludenka-city.json")
rng = random.Random(77)

# Local origin = regional polud (108, 206). Tract mid-heading ~-48.7° (SE to Brod).
ANG = math.atan2((-26-22)/2, (20+22)/2)
UX, UY = math.cos(ANG), math.sin(ANG)
NX, NY = -UY, UX

def uxuy(a):
    return math.cos(a), math.sin(a)

def along(s, n, ang=None):
    if ang is None:
        return (s * UX + n * NX, s * UY + n * NY)
    u, v = uxuy(ang)
    return (s * u + n * (-v), s * v + n * u)

def sn_of(x, y):
    return x * UX + y * UY, x * NX + y * NY

def as_polys(g):
    if g is None or g.is_empty:
        return []
    if g.geom_type == "Polygon":
        return [g] if g.area > 0.4 else []
    if hasattr(g, "geoms"):
        return [q for q in g.geoms if q.geom_type == "Polygon" and q.area > 0.4]
    return []

def pts_of(g):
    g = g.buffer(0)
    if g.geom_type == "MultiPolygon":
        g = max(g.geoms, key=lambda q: q.area)
    return list(g.exterior.coords)[:-1]

def jitter_building(cx, cy, w, h, ang_deg, j=0.7, extra=False):
    corners = [(-w/2, -h/2), (w/2, -h/2), (w/2, h/2), (-w/2, h/2)]
    pts = []
    for i, (x, y) in enumerate(corners):
        pts.append((x + rng.uniform(-j, j), y + rng.uniform(-j, j)))
        if extra and i == rng.randrange(4):
            nxt = corners[(i + 1) % 4]
            pts.append(((x + nxt[0]) / 2 + rng.uniform(-j * 0.5, j * 0.5),
                        (y + nxt[1]) / 2 + rng.uniform(-j * 0.4, j * 0.4)))
    a = math.radians(ang_deg)
    ca, sa = math.cos(a), math.sin(a)
    out = [(cx + x * ca - y * sa, cy + x * sa + y * ca) for x, y in pts]
    g = Polygon(out)
    if not g.is_valid or g.area < 4:
        g = affinity.rotate(affinity.translate(box(-w/2, -h/2, w/2, h/2), cx, cy), ang_deg, origin=(cx, cy))
        out = pts_of(g)
    return out

def rotbox_pts(cx, cy, w, h, ang_deg):
    g = affinity.rotate(affinity.translate(box(-w/2, -h/2, w/2, h/2), cx, cy), ang_deg, origin=(cx, cy))
    return pts_of(g)

def smooth_blob(cx, cy, rx, ry, n=22, j=0.28, ang_deg=0, seed=None):
    r = seed if isinstance(seed, random.Random) else (random.Random(seed) if seed is not None else rng)
    a0 = math.radians(ang_deg)
    # two harmonics for a more organic shore
    pts = []
    ph1, ph2 = r.uniform(0, 6.28), r.uniform(0, 6.28)
    for i in range(n):
        t = 2 * math.pi * i / n
        k = 1 + 0.18 * math.sin(t * 2 + ph1) + 0.10 * math.sin(t * 3 + ph2) + r.uniform(-j * 0.35, j * 0.35)
        x, y = rx * k * math.cos(t), ry * k * math.sin(t)
        pts.append((cx + x * math.cos(a0) - y * math.sin(a0),
                    cy + x * math.sin(a0) + y * math.cos(a0)))
    g = Polygon(pts).buffer(3.5).buffer(-3.5)
    if g.is_empty:
        g = Polygon(pts).buffer(0)
    if g.geom_type == "MultiPolygon":
        g = max(g.geoms, key=lambda q: q.area)
    return pts_of(g)

def wave_ring(coords, amp=6.0, waves=5, seed=3):
    """Irregularize a closed ring; keep it simple and valid."""
    r = random.Random(seed)
    ring = LineString(coords + [coords[0]])
    n = 48
    pts = []
    ph = r.uniform(0, 6.28)
    for i in range(n):
        t = i / n
        p = ring.interpolate(t, normalized=True)
        p1 = ring.interpolate((t + 0.01) % 1.0, normalized=True)
        tx, ty = p1.x - p.x, p1.y - p.y
        L = math.hypot(tx, ty) or 1
        nx, ny = -ty / L, tx / L
        off = amp * math.sin(t * waves * 2 * math.pi + ph) + r.uniform(-amp * 0.35, amp * 0.35)
        pts.append((p.x + nx * off, p.y + ny * off))
    g = Polygon(pts).buffer(2.0).buffer(-2.0)
    if g.is_empty:
        g = Polygon(pts).buffer(0)
    if g.geom_type == "MultiPolygon":
        g = max(g.geoms, key=lambda q: q.area)
    return pts_of(g)

def local_angle(s):
    """Heading of the curved tract toward SE, at arc-length-ish s."""
    # slight change of heading along the S-curve
    # base ANG, plus a sine so the street visibly bends
    return ANG + math.radians(11 * math.sin((s + 40) / 210))

# ---------- curved tract (clear S-bend), extends past the frame ----------
# n-offset varies enough to read as a bend, not a straight diagonal
tract_sn = [
    (-460, 28),
    (-340, 22),
    (-240, 14),
    (-150, 2),
    (-70, -10),
    (10, -12),
    (90, -4),
    (170, 10),
    (260, 16),
    (360, 6),
    (460, -8),
]
tract_pts = [list(along(s, n)) for s, n in tract_sn]
tract_ln = LineString(tract_pts)

def on_tract(s):
    # point on the designed curve: interpolate by s along the parametric polyline in s-space
    # use sn table
    if s <= tract_sn[0][0]:
        s0, n0 = tract_sn[0]; s1, n1 = tract_sn[1]
    elif s >= tract_sn[-1][0]:
        s0, n0 = tract_sn[-2]; s1, n1 = tract_sn[-1]
    else:
        for i in range(len(tract_sn) - 1):
            if tract_sn[i][0] <= s <= tract_sn[i + 1][0]:
                s0, n0 = tract_sn[i]; s1, n1 = tract_sn[i + 1]
                break
    t = 0 if s1 == s0 else (s - s0) / (s1 - s0)
    return along(s, n0 + t * (n1 - n0))

def n_street(s):
    """n of the street centerline at s."""
    p = on_tract(s)
    return sn_of(*p)[1]

# ---------- variable-width plots along both sides ----------
S_START, S_END = -230.0, 235.0

def pack_widths(total, n, lo, hi, seed):
    r = random.Random(seed)
    w = [r.uniform(lo, hi) for _ in range(n)]
    sc = total / sum(w)
    return [x * sc for x in w]

# civic reservations by s-interval (center, half-width, side, kind)
# side +1 = NE, -1 = SW
CIVIC_SPEC = [
    (-205, 16, -1, "inn"),
    (-148, 14, +1, "forge"),
    (-35, 15, +1, "starosta"),
    (-8, 12, +1, "oven"),
    (28, 22, -1, "market"),
    (30, 16, +1, "granary"),
]

USED_CIVIC = set()

def civic_at(side, s, half):
    for cs, ch, cside, kind in CIVIC_SPEC:
        if kind in USED_CIVIC:
            continue
        if cside == side and abs(s - cs) < ch + half * 0.55:
            return kind
    return None

yards = []
landmarks = []
houses_count = 0

def plot_quad(s_mid, half, side, depth, front, skew=0.0):
    """Irregular plot quad in s/n, with slight skew and edge jitter."""
    n0 = side * front
    n1 = side * (front + depth)
    s0, s1 = s_mid - half, s_mid + half
    # skew: rear edge shifted along s
    sk = skew
    def jp(s, n, js=0.7, jn=0.6):
        return along(s + rng.uniform(-js, js), n_street(s) + n + rng.uniform(-jn, jn) * side)
    pts = [
        jp(s0, n0),
        jp(s1, n0),
        jp(s1 + sk, n1, 1.1, 1.0),
        jp(s0 + sk, n1, 1.1, 1.0),
    ]
    g = Polygon(pts)
    if not g.is_valid:
        g = g.buffer(0)
    return pts_of(g) if not g.is_empty else pts, s_mid

def rear_garden(pts, house_pts):
    g = Polygon(pts).buffer(0)
    if g.is_empty:
        return None
    h = Polygon(house_pts).buffer(1.6)
    c = g.centroid
    s, n = sn_of(c.x, c.y)
    side = 1 if n >= 0 else -1
    ns = [sn_of(*p)[1] for p in pts]
    n_back = max(ns) if side > 0 else min(ns)
    n_front = min(ns) if side > 0 else max(ns)
    frac = rng.uniform(0.60, 0.74)
    n_cut = n_front + frac * (n_back - n_front)
    ss = [sn_of(*p)[0] for p in pts]
    back = Polygon([
        along(min(ss) - 8, n_cut), along(max(ss) + 8, n_cut),
        along(max(ss) + 8, n_back + 10 * side), along(min(ss) - 8, n_back + 10 * side),
    ])
    q = g.buffer(-0.8).intersection(back).difference(h)
    if q.is_empty:
        q = g.buffer(-0.3).intersection(back).difference(h)
    if q.is_empty:
        return None
    if q.geom_type == "MultiPolygon":
        q = max(q.geoms, key=lambda a: a.area)
    if q.area < 8:
        return None
    q = q.buffer(rng.uniform(-0.5, 0.25)).buffer(0.3)
    if q.is_empty or q.geom_type != "Polygon" or q.area < 8:
        return None
    return pts_of(q)

def house_for_plot(pts, side, bigger=False):
    g = Polygon(pts)
    c = g.centroid
    s, n = sn_of(c.x, c.y)
    setback = rng.uniform(5.5, 13.0)
    # toward the street (n -> street)
    n_front = n_street(s) + side * (abs(n) * 0 + setback + rng.uniform(0, 3))
    # actually: place house closer to the street than the rear
    hx, hy = along(s + rng.uniform(-2.5, 2.5), n_street(s) + side * (rng.uniform(11, 18)))
    # keep inside plot
    if not g.buffer(-2).contains(Point(hx, hy)):
        hx, hy = along(s, n - side * rng.uniform(2, 6))
    w = rng.uniform(7.2, 10.6) * (1.15 if bigger else 1)
    h = rng.uniform(10.0, 15.5) * (1.12 if bigger else 1)
    ang = math.degrees(local_angle(s)) + rng.uniform(-16, 16)
    return jitter_building(hx, hy, w, h, ang, j=rng.uniform(0.45, 0.9), extra=rng.random() < 0.4)

# build side plots
for side, seed in ((+1, 11), (-1, 29)):
    widths = pack_widths(S_END - S_START, 16, 18.0, 36.0, seed)
    s = S_START
    i = 0
    while i < len(widths):
        w = widths[i]
        s_mid = s + w / 2
        kind = civic_at(side, s_mid, w / 2)
        if kind:
            USED_CIVIC.add(kind)
        depth = rng.uniform(34, 56)
        front = rng.uniform(7.2, 10.8)
        skew = rng.uniform(-5, 5)
        if kind == "market":
            # take this and maybe next
            if i + 1 < len(widths):
                w2 = widths[i + 1]
                s_mid = s + (w + w2) / 2
                half = (w + w2) / 2 * 0.96
                i += 1
            else:
                half = w * 0.96 / 2
                half = w / 2 * 0.96
            depth = rng.uniform(46, 56)
            pts, _ = plot_quad(s_mid, half, side, depth, front, skew)
            g = Polygon(pts)
            c = g.centroid
            cs, cn = sn_of(c.x, c.y)
            bx, by = along(cs + 5, cn)
            bpoly = jitter_building(bx, by, 14, 20, math.degrees(local_angle(cs)) + rng.uniform(-8, 8), j=0.5)
            tx, ty = along(cs - 6, n_street(cs) + side * (front + 9))
            tok = smooth_blob(tx, ty, 10.0, 7.2, n=16, j=0.12, ang_deg=math.degrees(local_angle(cs)), seed=4)
            landmarks.append({"id": 1, "kind": "market", "poly": bpoly, "tok": tok, "yard": pts})
        elif kind == "inn":
            pts, _ = plot_quad(s_mid, w * 0.96 / 2, side, rng.uniform(48, 56), front, skew)
            c = Polygon(pts).centroid
            cs, cn = sn_of(c.x, c.y)
            bpoly = jitter_building(*along(cs, cn - side * 4), 11.5, 18, math.degrees(local_angle(cs)) + rng.uniform(-8, 8), j=0.55)
            sx, sy = along(cs + 10, cn + side * 6)
            shed = jitter_building(sx, sy, 6, 9, math.degrees(local_angle(cs)) + 8, j=0.4)
            landmarks.append({"id": 2, "kind": "inn", "poly": bpoly, "shed": shed, "yard": pts})
        elif kind == "forge":
            pts, _ = plot_quad(s_mid, w * 0.96 / 2, side, rng.uniform(40, 50), front, skew)
            c = Polygon(pts).centroid
            cs, cn = sn_of(c.x, c.y)
            bpoly = jitter_building(*along(cs, cn - side * 3), 9, 13, math.degrees(local_angle(cs)) + rng.uniform(-10, 10), j=0.5)
            landmarks.append({"id": 7, "kind": "forge", "poly": bpoly, "yard": pts})
        elif kind == "granary":
            pts, _ = plot_quad(s_mid, w * 0.96 / 2, side, rng.uniform(44, 52), front, skew)
            c = Polygon(pts).centroid
            cs, cn = sn_of(c.x, c.y)
            bpoly = jitter_building(*along(cs, cn - side * 2), 12, 18, math.degrees(local_angle(cs)) + rng.uniform(-5, 5), j=0.35)
            landmarks.append({"id": 3, "kind": "granary", "poly": bpoly, "yard": pts})
        elif kind == "starosta":
            pts, _ = plot_quad(s_mid, w * 0.96 / 2, side, rng.uniform(42, 52), front, skew)
            bpoly = house_for_plot(pts, side, bigger=True)
            garden = rear_garden(pts, bpoly)
            yards.append({"poly": pts, "garden": garden, "house": bpoly, "shed": None, "role": "starosta"})
            houses_count += 1
            landmarks.append({"id": 5, "kind": "starosta", "poly": bpoly, "yard": pts})
        elif kind == "oven":
            pts, _ = plot_quad(s_mid, w * 0.9 / 2, side, rng.uniform(28, 36), front, skew)
            c = Polygon(pts).centroid
            cs, cn = sn_of(c.x, c.y)
            bpoly = jitter_building(*along(cs, n_street(cs) + side * 14), 7.5, 8.5,
                                    math.degrees(local_angle(cs)) + 90 + rng.uniform(-10, 10), j=0.4)
            landmarks.append({"id": 8, "kind": "oven", "poly": bpoly, "yard": pts})
        else:
            pts, _ = plot_quad(s_mid, w * 0.96 / 2, side, depth, front, skew)
            bpoly = house_for_plot(pts, side)
            shed = None
            if rng.random() < 0.42:
                c = Polygon(pts).centroid
                cs, cn = sn_of(c.x, c.y)
                sx, sy = along(cs + rng.choice([-8, 8]), cn + side * rng.uniform(6, 12))
                if Polygon(pts).buffer(-1.2).contains(Point(sx, sy)):
                    shed = jitter_building(sx, sy, rng.uniform(4.2, 6.0), rng.uniform(5.5, 8.0),
                                           math.degrees(local_angle(cs)) + rng.uniform(-18, 18), j=0.35)
            garden = rear_garden(pts, bpoly)
            yards.append({"poly": pts, "garden": garden, "house": bpoly, "shed": shed, "role": "house"})
            houses_count += 1
        s += w
        i += 1

print("living yards after main street:", houses_count, "landmarks", [l["kind"] for l in landmarks])

# ---------- alleys: one toward the mill (NE), one short dead-end SW ----------
# add living yards on them until we reach ~30
def add_alley_yard(s, n, half_s=12, half_n=15):
    global houses_count
    pts = [
        along(s - half_s + rng.uniform(-1, 1), n - half_n + rng.uniform(-1, 1)),
        along(s + half_s + rng.uniform(-1, 1), n - half_n + rng.uniform(-1, 1)),
        along(s + half_s + rng.uniform(-1.2, 1.2), n + half_n + rng.uniform(-1, 1)),
        along(s - half_s + rng.uniform(-1.2, 1.2), n + half_n + rng.uniform(-1, 1)),
    ]
    side = 1 if n >= 0 else -1
    bpoly = house_for_plot(pts, side)
    garden = rear_garden(pts, bpoly)
    yards.append({"poly": pts, "garden": garden, "house": bpoly, "shed": None, "role": "house"})
    houses_count += 1

# NE alley toward knoll: 3-4 yards with irregular spacing
alley_ne = [(-70, 92), (-36, 108), (8, 118), (48, 108)]
# SW dead-end: 2 yards
alley_sw = [(95, -88), (128, -100)]

# We'll add as many as needed to hit 30
need = 30 - houses_count
extra_spots = alley_ne + alley_sw
for spot in extra_spots:
    if houses_count >= 30:
        break
    add_alley_yard(spot[0], spot[1], half_s=rng.uniform(11, 14), half_n=rng.uniform(13, 17))
# if still short, sprinkle
s_try = -160
while houses_count < 30:
    add_alley_yard(s_try, 88 + rng.uniform(-4, 8), 12, 14)
    s_try += 32
    if s_try > 200:
        break
print("living yards total:", houses_count)

# ---------- chapel + cemetery at SE mezh, with a small plaza ----------
ch_s, ch_n = 262, 32
cx, cy = along(ch_s, ch_n)
chapel = jitter_building(cx, cy, 8.5, 14.5, math.degrees(local_angle(ch_s)) + 90, j=0.35)
cem_c = along(ch_s + 18, ch_n + 16)
cemetery_poly = smooth_blob(cem_c[0], cem_c[1], 18, 13, n=16, j=0.16, ang_deg=math.degrees(local_angle(ch_s)), seed=7)
stones = []
crng = random.Random(7)
for k in range(11):
    ang = crng.uniform(0, 360)
    rr = crng.uniform(2, 12)
    sx = cem_c[0] + rr * math.cos(math.radians(ang)) * 0.9
    sy = cem_c[1] + rr * math.sin(math.radians(ang)) * 0.7
    if Polygon(cemetery_poly).buffer(-1.5).contains(Point(sx, sy)):
        stones.append(rotbox_pts(sx, sy, crng.uniform(0.8, 1.4), crng.uniform(1.2, 2.0), crng.uniform(0, 180)))
landmarks.append({"id": 4, "kind": "chapel", "poly": chapel})
cemetery = {"poly": cemetery_poly, "stones": stones}

# chapel plaza (packed earth)
plaza_ch = smooth_blob(*along(ch_s - 8, 8), 16, 11, n=14, j=0.15, ang_deg=math.degrees(local_angle(ch_s)), seed=5)

# market plaza — widening of the street
ms = 28
plaza_mk = smooth_blob(*along(ms, n_street(ms)), 22, 14, n=16, j=0.12, ang_deg=math.degrees(local_angle(ms)), seed=8)
plazas = [plaza_mk, plaza_ch]

# ---------- knoll + mill (NE), irregular contours ----------
kn_s, kn_n = -8, 168
kn_c = along(kn_s, kn_n)
# irregular contour rings stored as polygons
knoll_rings = []
krng = random.Random(13)
for i, sc in enumerate((1.0, 0.78, 0.58, 0.40, 0.24)):
    rx, ry = 82 * sc, 58 * sc
    # drift the center a little per level
    dx, dy = krng.uniform(-4, 4) * (1 - sc), krng.uniform(-3, 3) * (1 - sc)
    knoll_rings.append(smooth_blob(kn_c[0] + dx, kn_c[1] + dy, rx, ry, n=20, j=0.16 + 0.04 * i,
                                   ang_deg=18 + krng.uniform(-8, 8), seed=20 + i))
knoll = {"center": list(kn_c), "rings": knoll_rings}
mill_c = along(kn_s + 3, kn_n + 1)
landmarks.append({"id": 6, "kind": "mill", "c": list(mill_c), "r": 5.2, "vane_len": 16.5, "vane_ang": 28})

# ---------- pond (organic) + pasture SW ----------
pond_c = along(48, -172)
pond = smooth_blob(pond_c[0], pond_c[1], 24, 16, n=24, j=0.22, ang_deg=22, seed=19)

pasture_ring = [
    along(-30, -78), along(90, -74), along(175, -100), along(200, -160),
    along(150, -230), along(40, -250), along(-90, -230), along(-180, -170),
    along(-200, -110), along(-130, -80),
]
pasture_g = Polygon(pasture_ring).buffer(6).buffer(-4)
pasture = wave_ring(pts_of(pasture_g), amp=7.0, waves=4, seed=9)

# cattle trails (worn paths) on the pasture — stored as polylines
cattle_paths = [
    [list(along(40, -90)), list(along(30, -130)), list(along(48, -160)), list(pond_c)],
    [list(along(-80, -100)), list(along(-20, -150)), list(along(20, -190)), list(along(40, -230))],
    [list(along(-120, -120)), list(along(-90, -160)), list(along(-40, -200))],
]

# shrubs on pasture (centers)
pasture_shrubs = []
prng = random.Random(15)
pg = Polygon(pasture)
for _ in range(28):
    s = prng.uniform(-180, 180)
    n = prng.uniform(-240, -90)
    x, y = along(s, n)
    if pg.buffer(-6).contains(Point(x, y)) and Point(x, y).distance(Polygon(pond)) > 10:
        pasture_shrubs.append({"c": [x, y], "r": prng.uniform(1.6, 3.2)})

# sheepfold at pasture edge
sh_c = along(-95, -130)
sheepfold = {"poly": rotbox_pts(sh_c[0], sh_c[1], 22, 16, math.degrees(ANG) + 18),
             "inner": rotbox_pts(sh_c[0], sh_c[1], 16, 11, math.degrees(ANG) + 18)}
pg_c = along(175, -82)
pigsty = rotbox_pts(pg_c[0], pg_c[1], 18, 14, math.degrees(ANG) - 12)

ct1 = along(-85, 82)
ct2 = along(-50, 90)
cattle = [rotbox_pts(ct1[0], ct1[1], 28, 20, math.degrees(local_angle(-85)) + 8),
          rotbox_pts(ct2[0], ct2[1], 20, 16, math.degrees(local_angle(-50)) - 6)]

# gumna / ovins near market, toward SW
gumna = []
for sn, wh, knd, dang in [
    ((32, -80), (8, 14), "ovin", 8),
    ((52, -86), (7.5, 13), "ovin", -6),
    ((42, -66), (9, 16), "riga", 2),
]:
    p = along(*sn)
    if knd == "gumn":
        continue
    gumna.append({"kind": knd, "poly": jitter_building(p[0], p[1], wh[0], wh[1], math.degrees(ANG) + dang, j=0.35)})
gf = along(24, -70)
gumna.append({"kind": "gumn", "poly": smooth_blob(gf[0], gf[1], 8, 6.5, n=12, j=0.1, seed=3)})

barns = []
for sn, wh, knd in [
    ((-145, 80), (9, 14), "barn"),
    ((-122, 86), (8, 12), "barn"),
    ((-132, 70), (7, 11), "hayloft"),
    ((95, 82), (9, 13), "barn"),
    ((118, 76), (7.5, 11), "hayloft"),
    ((205, -52), (8, 12), "barn"),
]:
    p = along(*sn)
    barns.append({"kind": knd, "poly": jitter_building(p[0], p[1], wh[0], wh[1], math.degrees(ANG) + rng.uniform(-12, 12), j=0.4)})
for sn in [(-128, 98), (-110, 102), (104, 96), (122, 90), (218, -38), (232, -48), (-152, 94)]:
    p = along(*sn)
    barns.append({"kind": "stack", "poly": smooth_blob(p[0], p[1], rng.uniform(3.2, 4.6), rng.uniform(2.4, 3.4), n=10, j=0.1, seed=int(abs(sn[0])) % 17)})

# berry + apiary
berry = smooth_blob(*along(215, 58), 16, 10, n=14, j=0.18, ang_deg=28, seed=11)
apiary = []
ap_c = along(248, 78)
for k in range(6):
    ang = k * 60 + 10
    ax = ap_c[0] + (3.2 if k < 5 else 0) * math.cos(math.radians(ang))
    ay = ap_c[1] + (2.6 if k < 5 else 0) * math.sin(math.radians(ang))
    if k == 5:
        ax, ay = ap_c
    apiary.append({"c": [ax, ay], "w": 1.6, "h": 1.2, "ang": 20 + k * 8})

wells = [
    list(along(-160, -16)),
    list(along(-95, 24)),
    list(along(100, -20)),
    list(along(175, 18)),
]

# ---------- okolina: union of yards, then wavy, not a rectangle ----------
core_polys = [Polygon(y["poly"]) for y in yards]
for lm in landmarks:
    if lm.get("yard"):
        core_polys.append(Polygon(lm["yard"]))
core_polys.append(Polygon(chapel).buffer(10))
core = unary_union(core_polys).buffer(8).buffer(4)
if core.geom_type == "MultiPolygon":
    core = max(core.geoms, key=lambda q: q.area)
okolina_pts = wave_ring(pts_of(core), amp=5.5, waves=6, seed=21)
ok_poly = Polygon(okolina_pts)

# gates: tract ∩ okolina ring
inter = tract_ln.intersection(ok_poly.exterior)
gate_pts = []
if inter.geom_type == "Point":
    gate_pts = [inter]
elif hasattr(inter, "geoms"):
    for g in inter.geoms:
        if g.geom_type == "Point":
            gate_pts.append(g)
        elif g.geom_type == "LineString" and g.length > 0:
            gate_pts.append(g.interpolate(0.5, normalized=True))
# one gate per direction — outermost intersection (wavy ring can cross the tract more than once)
by_side = {"NW": [], "SE": []}
for p in gate_pts:
    s, n = sn_of(p.x, p.y)
    by_side["NW" if s < 0 else "SE"].append((s, p))
gates = []
if by_side["NW"]:
    s, p = min(by_side["NW"], key=lambda t: t[0])
    gates.append({"at": [p.x, p.y], "s": s, "side": "NW"})
if by_side["SE"]:
    s, p = max(by_side["SE"], key=lambda t: t[0])
    gates.append({"at": [p.x, p.y], "s": s, "side": "SE"})
print("gates", gates)

# ---------- patchwork fields (organic plots on the rim only) ----------
# provisional box; the designed window is set just below and used to clip
XM0, XM1, YM0, YM1 = -320.0, 300.0, -250.0, 250.0
prov_box = box(XM0, YM0, XM1, YM1)

knoll_g = Polygon(knoll_rings[0]) if knoll_rings else Point(*kn_c).buffer(70)
reserved = unary_union([
    ok_poly.buffer(6),
    Polygon(pasture).buffer(2),
    knoll_g.buffer(4),
    Polygon(pond).buffer(4),
    Polygon(cemetery_poly).buffer(3),
    Polygon(berry).buffer(2),
    unary_union([Polygon(p) for p in cattle]).buffer(4),
    unary_union([Polygon(b["poly"]) for b in barns]).buffer(4),
    unary_union([Polygon(g["poly"]) for g in gumna]).buffer(3),
])
fill_region = prov_box.difference(reserved).buffer(0)

def organic_patches(region, n_seeds=34, mezh=5.2, seed=42):
    """Irregular rounded plots like a quilt, with grass mezh between them."""
    r = random.Random(seed)
    out = []
    if region is None or region.is_empty:
        return out
    minx, miny, maxx, maxy = region.bounds
    seeds = []
    def ok_seed(p, mind=20):
        return region.contains(p) and all(p.distance(Point(*q)) > mind for q in seeds)
    # first along the frame, so corners are not one huge plot
    for i in range(10):
        tt = (i + 0.5) / 10
        for x, y in (
            (minx + 16, miny + tt * (maxy - miny)),
            (maxx - 16, miny + tt * (maxy - miny)),
            (minx + tt * (maxx - minx), miny + 16),
            (minx + tt * (maxx - minx), maxy - 16),
        ):
            p = Point(x + r.uniform(-6, 6), y + r.uniform(-6, 6))
            if not region.contains(p):
                p = nearest_points(region, p)[0]
            if ok_seed(p, 16) and region.contains(p):
                seeds.append((p.x, p.y))
    for _ in range(n_seeds * 40):
        if len(seeds) >= n_seeds:
            break
        p = Point(r.uniform(minx, maxx), r.uniform(miny, maxy))
        if ok_seed(p, 20):
            seeds.append((p.x, p.y))
    if len(seeds) < 3:
        return out
    vd = voronoi_diagram(MultiPoint(seeds), envelope=region.envelope.buffer(120))
    idx = 0
    for poly in vd.geoms:
        g = poly.intersection(region).buffer(0)
        for q in as_polys(g):
            qi = q.buffer(-mezh / 2.0)
            if qi.is_empty or qi.area < 280:
                continue
            qi = qi.buffer(5.0).buffer(-5.0).buffer(0)
            for pgon in as_polys(qi):
                if pgon.area < 320:
                    continue
                kind = "fallow" if (idx % 7 in (2, 5)) else "grain"
                out.append({
                    "kind": kind,
                    "poly": pts_of(pgon),
                    "color": idx % 6,
                    "hatch": bool(kind == "grain" and (idx % 3 != 1)),
                })
                idx += 1
    return out

fields = organic_patches(fill_region, n_seeds=34, mezh=5.0, seed=42)
print("patches", len(fields),
      "grain", sum(1 for f in fields if f["kind"]=="grain"),
      "fallow", sum(1 for f in fields if f["kind"]=="fallow"))

# ---------- field roads: continuous to frame or destinations ----------
field_roads = []
# NE alley to mill — all the way onto the knoll
field_roads.append({"w": 3.0, "kind": "alley",
                    "pts": [list(on_tract(-30)), list(along(-28, 40)), list(along(-20, 90)),
                            list(along(-12, 130)), list(mill_c)]})
# SW to pond shore (stop later at shore in post)
field_roads.append({"w": 3.0, "kind": "to_pond",
                    "pts": [list(on_tract(40)), list(along(36, -50)), list(along(40, -110)),
                            list(along(48, -155)), list(pond_c)]})
# SE to chapel plaza and on into SE fields, to the frame
field_roads.append({"w": 3.0, "kind": "to_fields",
                    "pts": [list(on_tract(230)), list(along(248, 18)), [cx, cy],
                            list(along(300, 40)), list(along(370, 70)), list(along(430, 90))]})
# NW into NW fields, to the frame
field_roads.append({"w": 3.0, "kind": "to_fields",
                    "pts": [list(on_tract(-200)), list(along(-220, 40)), list(along(-260, 100)),
                            list(along(-320, 160)), list(along(-380, 210))]})
# rear NE lane (behind yards) continuing to chapel lane
field_roads.append({"w": 2.6, "kind": "alley",
                    "pts": [list(along(-170, 74)), list(along(-80, 80)), list(along(0, 86)),
                            list(along(90, 80)), list(along(180, 50)), list(along(240, 28))]})
# rear SW / dead-end then continue to pigs and SE
field_roads.append({"w": 2.6, "kind": "alley",
                    "pts": [list(along(-160, -72)), list(along(-40, -78)), list(along(50, -80)),
                            list(along(120, -82)), list(pg_c)]})

# trim pond road to shore
pond_g = Polygon(pond)
for r in field_roads:
    if r.get("kind") != "to_pond":
        continue
    new = []
    for pt in r["pts"]:
        if pond_g.buffer(3.5).contains(Point(*pt)):
            break
        new.append(pt)
    if new:
        nb = pond_g.exterior.interpolate(pond_g.exterior.project(Point(*new[-1])))
        c = pond_g.centroid
        vx, vy = nb.x - c.x, nb.y - c.y
        L = math.hypot(vx, vy) or 1
        new.append([nb.x + vx / L * 2.2, nb.y + vy / L * 2.2])
        r["pts"] = new

# ---------- designed window: village fills the sheet, fields only as a rim ----------
# H=1332, MH=1140, LEG_W=1120. A tighter window around okolina+выгон+пруд+пригорок
# so houses read larger; map pane stays in the same family as Щель/маяк (~½–⅔ ширины).
# 580 × 450 м → S=2.533 px/m, MW≈1469, лист ≈2809, доля карты ≈52%.
XM0, XM1, YM0, YM1 = -300.0, 280.0, -228.0, 222.0  # 580 x 450
frame = box(XM0, YM0, XM1, YM1)
frame_in = box(XM0 + 22, YM0 + 22, XM1 - 22, YM1 - 22)

def inside_pt(x, y):
    return frame.contains(Point(x, y))

# clip fields to frame, drop tiny leftovers
clipped = []
for f in fields:
    g = Polygon(f["poly"]).intersection(frame).buffer(0)
    for q in as_polys(g):
        if q.area > 200:
            nf = dict(f)
            nf["poly"] = pts_of(q)
            clipped.append(nf)
fields = clipped
print("strips in frame", len(fields),
      "grain", sum(1 for f in fields if f["kind"]=="grain"),
      "fallow", sum(1 for f in fields if f["kind"]=="fallow"))

# markers 9/10: one or two on the field rim, not clustered
def marker_on(g, prefer_center=None):
    inner = g.buffer(-8)
    if inner.is_empty:
        inner = g.buffer(-3)
    src = inner if not inner.is_empty else g
    c = g.centroid
    p = c if src.contains(c) else nearest_points(src, c)[0]
    if not frame_in.contains(p):
        keep = src.intersection(frame_in)
        if keep is not None and not keep.is_empty:
            p = nearest_points(keep, p)[0]
    return [p.x, p.y]

def pick_rim_markers(kind, cap=2, min_dist=180, prefer_sides=True):
    cands = sorted((Polygon(f["poly"]) for f in fields if f["kind"] == kind),
                   key=lambda g: g.area, reverse=True)
    marks = []
    sides = (cands,) if not prefer_sides or cap < 2 else (
        [g for g in cands if g.centroid.x < 20],
        [g for g in cands if g.centroid.x >= 20],
    )
    for group in sides:
        placed = False
        for g in group:
            if g.area < 600:
                continue
            p = marker_on(g)
            if not frame_in.contains(Point(*p)):
                continue
            if all(math.hypot(p[0] - m[0], p[1] - m[1]) >= min_dist for m in marks):
                marks.append(p)
                placed = True
                break
        if not placed:
            continue
        if len(marks) >= cap:
            break
    return marks

# v5: каждый номер 1–24 ровно один раз
grain_markers = pick_rim_markers("grain", cap=1, min_dist=180)
fallow_markers = pick_rim_markers("fallow", cap=1, min_dist=180)
filtered = []
for m in fallow_markers:
    if all(math.hypot(m[0] - g[0], m[1] - g[1]) >= 70 for g in grain_markers):
        filtered.append(m)
fallow_markers = filtered[:1]
print("markers 9/10", len(grain_markers), len(fallow_markers))

# shrubs / small trees on the mezh
mezh_shrubs = []
rs_mz = random.Random(91)
for f in fields:
    g = Polygon(f["poly"])
    if g.is_empty:
        continue
    ring = LineString(g.exterior.coords)
    d = rs_mz.uniform(0, 24)
    while d < ring.length:
        p = ring.interpolate(d)
        if frame.contains(p) and reserved.distance(p) > 4 and rs_mz.random() < 0.40:
            mezh_shrubs.append({
                "c": [p.x, p.y],
                "r": rs_mz.uniform(1.5, 3.0),
                "kind": "tree" if rs_mz.random() < 0.28 else "bush",
            })
        d += rs_mz.uniform(16, 36)
print("mezh shrubs", len(mezh_shrubs))

# ---------- other markers beside objects ----------
def street_side_marker(poly, ds=2.0, toward_street=True):
    g = Polygon(poly)
    c = g.centroid
    s, n = sn_of(c.x, c.y)
    for dist in (6, 8, 11, 14, 18):
        mx, my = along(s + ds, n_street(s) + (0 if toward_street else n) + (4 if n >= 0 else -4) * (0 if toward_street else 1))
        # from centroid toward street
        mx, my = along(s + ds, n - math.copysign(dist, n) if abs(n) > 2 else dist)
        if not g.buffer(1.3).contains(Point(mx, my)) and frame.contains(Point(mx, my)):
            return [mx, my]
    return [c.x, c.y]

places = []
def add_place(n, name, group, markers):
    # clamp
    mm = []
    for m in markers:
        pt = Point(*m)
        if not frame_in.contains(pt):
            pt = nearest_points(frame_in, pt)[0]
            m = [pt.x, pt.y]
        mm.append(list(m))
    places.append({"n": n, "name": name, "group": group, "markers": mm})

def lm(i):
    return next(l for l in landmarks if l["id"] == i)

add_place(1, "Ссыпной двор «Серая мера»", "places", [street_side_marker(lm(1)["poly"], ds=4)])
inn_g = Polygon(lm(2)["poly"])
ic = inn_g.centroid
s2, n2 = sn_of(ic.x, ic.y)
# в улицу, не на крышу: к тракту и чуть к центру деревни
add_place(2, "Постоялый двор «Долгая тень»", "places", [list(along(s2 + 8, n_street(s2 + 8) - 16))])
add_place(3, "Казённый амбар под печатью", "places", [street_side_marker(lm(3)["poly"], ds=-3)])
add_place(4, "Часовня у межи", "places", [street_side_marker(chapel, ds=-2)])
add_place(5, "Старшин двор", "places", [street_side_marker(lm(5)["poly"])])
add_place(6, "Ветряк на пригорке", "places", [list(along(kn_s - 18, kn_n - 10))])
add_place(7, "Кузня и колёсная", "places", [street_side_marker(lm(7)["poly"], ds=3)])
add_place(8, "Общая печь", "places", [list(along(-8, n_street(-8) - 16))])
add_place(9, "Поля серого зерна", "farm", grain_markers)
add_place(10, "Пар", "farm", fallow_markers)
add_place(11, "Гумно и овины", "farm", [list(along(52, -48))])
def barn_cluster_markers():
    out = []
    groups = {0: [], 1: []}
    for b in barns:
        c = Polygon(b["poly"]).centroid
        groups[0 if sn_of(c.x, c.y)[0] < 40 else 1].append(c)
    for cs in groups.values():
        if not cs:
            continue
        mx = sum(p.x for p in cs) / len(cs)
        my = sum(p.y for p in cs) / len(cs)
        # step off the roofs toward open ground (not toward the tract if that lands on a roof)
        s, n = sn_of(mx, my)
        cand = [
            along(s, n + (14 if n >= 0 else -14)),
            along(s + 12, n + (10 if n >= 0 else -10)),
            along(s - 12, n + (10 if n >= 0 else -10)),
            (mx + 10, my + 8),
        ]
        roofs = unary_union([Polygon(b["poly"]).buffer(3) for b in barns])
        placed = None
        for p in cand:
            pt = Point(*p) if not hasattr(p, "x") else Point(p.x, p.y)
            if p.__class__.__name__ != "Point" and not isinstance(p, Point):
                pt = Point(*p)
            if not roofs.contains(pt) and frame.contains(pt):
                placed = [pt.x, pt.y]
                break
        if not placed:
            placed = [mx + 12, my + 10]
        out.append(placed)
    return out
add_place(12, "Амбары, сенники и стога", "farm", barn_cluster_markers()[:1])  # NW cluster only
add_place(13, "Скотные дворы", "farm", [list(along(-68, 100))])
add_place(14, "Выгон", "farm", [list(along(-20, -160))])
add_place(15, "Овчарня", "farm", [list(along(-95, -112))])
add_place(16, "Свинарник", "farm", [list(along(175, -66))])
# 17 вплотную к берегу с юга: центр на радиус иконки наружу от уреза
_pond = Polygon(pond)
_pc = _pond.centroid
_foot = Point(*along(72, -172))
_sh = _pond.exterior.interpolate(_pond.exterior.project(_foot))
_vx, _vy = _sh.x - _pc.x, _sh.y - _pc.y
_L = math.hypot(_vx, _vy) or 1
add_place(17, "Пруд-водопой", "farm", [[_sh.x + _vx / _L * 12.0, _sh.y + _vy / _L * 12.0]])
# один типичный колодец (середина улицы); остальные на карте — значок журавля
 _wells_s = sorted(wells, key=lambda w: abs(sn_of(*w)[0]))
add_place(18, "Колодцы", "farm", [list(_wells_s[0] if _wells_s else wells[0])])
# огороды — в глубине участков, подальше от колодцев на улице
gard_m = [list(along(-80, 48)), list(along(110, -50))]
well_pts = [Point(*w) for w in wells]
nudged = []
for m in gard_m:
    pt = Point(*m)
    for w in well_pts:
        if pt.distance(w) < 22:
            s, n = sn_of(pt.x, pt.y)
            pt = Point(*along(s, n + (16 if n >= 0 else -16)))
    nudged.append([pt.x, pt.y])
add_place(19, "Огороды", "farm", nudged[:1])
add_place(20, "Ягодник", "farm", [list(along(215, 42))])
add_place(21, "Пасека", "farm", [list(along(260, 78))])
add_place(22, "Кладбище", "farm", [list(along(ch_s + 16, ch_n + 2))])
roof_u = unary_union(
    [Polygon(l["poly"]) for l in landmarks if l.get("poly")]
    + [Polygon(y["house"]) for y in yards if y.get("house")]
    + [Polygon(y["shed"]) for y in yards if y.get("shed")]
    + [Polygon(b["poly"]) for b in barns]
    + [Polygon(g["poly"]) for g in gumna]
)
gm = []
ok_ext = ok_poly.exterior
ok_c = ok_poly.centroid
for g in gates:
    at = Point(*g["at"])
    d0 = ok_ext.project(at)
    chosen = None
    for delta in (20, -20, 30, -30, 12, -12, 40, -40):
        p = ok_ext.interpolate((d0 + delta) % ok_ext.length)
        vx, vy = p.x - ok_c.x, p.y - ok_c.y
        L = math.hypot(vx, vy) or 1
        q = Point(p.x + vx / L * 10, p.y + vy / L * 10)
        if frame_in.contains(q) and q.distance(roof_u) > 10 and 18 < q.distance(at) < 48:
            chosen = [q.x, q.y]
            break
    if not chosen:
        s, n = sn_of(*g["at"])
        s_in = s + (20 if s < 0 else -20)
        chosen = list(along(s_in, n_street(s_in) + (-22 if s < 0 else 18)))
    gm.append(chosen)
if not gm:
    gm = [list(along(S_START + 26, -22)), list(along(S_END - 26, 18))]
add_place(23, "Околица с воротами", "farm", gm[:1])  # NW gate; SE — значок ворот
add_place(24, "Жилые дворы", "farm", [list(along(135, 32))])  # типичный жилой двор

# arrows: tract ∩ inset frame
hits = tract_ln.intersection(box(XM0 + 10, YM0 + 10, XM1 - 10, YM1 - 10).exterior)
arrow_pts = []
if hits.geom_type == "Point":
    arrow_pts = [hits]
elif hasattr(hits, "geoms"):
    for g in hits.geoms:
        if g.geom_type == "Point":
            arrow_pts.append(g)
        elif g.geom_type == "LineString" and g.length > 0:
            arrow_pts.append(g.interpolate(0, normalized=True))
arrows = []
for p in arrow_pts:
    s, n = sn_of(p.x, p.y)
    if s < 0:
        arrows.append({"side": "NW", "at": [p.x, p.y], "text": "к Якорной Пади ~33 км"})
    else:
        arrows.append({"side": "SE", "at": [p.x, p.y], "text": "к Тенистому Броду ~31 км"})
if not any(a["side"] == "NW" for a in arrows):
    arrows.append({"side": "NW", "at": list(along(-350, 24)), "text": "к Якорной Пади ~33 км"})
if not any(a["side"] == "SE" for a in arrows):
    arrows.append({"side": "SE", "at": list(along(400, -6)), "text": "к Тенистому Броду ~31 км"})
print("arrows", arrows)
print("extent", XM0, XM1, YM0, YM1, "size", XM1 - XM0, YM1 - YM0)
print("markers 9/10", len(grain_markers), len(fallow_markers))

# drop features clearly outside (keep clipped)
# pasture, pond may be partially outside — keep, renderer clips

meta = {
    "title": "Полуденка",
    "subtitle": "серое тенелюбивое зерно · Сумеречные поля\nчерновик кампании «Пыль под Хребтом», не канон",
    "units": "метры; x — восток, y — север. Оси как в layout.json, без поворота. Север вверху. Местная точка (0; 0) совпадает с региональной polud (108; 206). Тракт через деревню — с СЗ (Якорная Падь) на ЮВ (Тенистый Брод), как в layout, с плавным изгибом.",
    "extent": [XM0, XM1, YM0, YM1],
    "layout_point": {"id": "polud", "x": 108, "y": 206},
    "scale_note": "лист 0,58 × 0,45 км; деревня, выгон, пруд и пригорок занимают полотно, поля — кайма по краям; панель как у Щели и маяка.",
    "yakor_km": 32.80,
    "brod_km": 31.11,
    "gribnye_km": 46.69,
    "gribnye_tract_km": 58.90,
    "plateau_km": 41.22,
    "wind": "Крылья ловят западный ветер с моря по открытой прибрежной равнине: плато стоит на востоке и запад не загораживает.",
    "n_yards": houses_count,
}

data = {
    "meta": meta,
    "color": "#6b4524",
    "places": places,
    "tract": {"w": 8.0, "pts": tract_pts},
    "field_roads": field_roads,
    "fields": fields,
    "pasture": pasture,
    "pasture_shrubs": pasture_shrubs,
    "cattle_paths": cattle_paths,
    "pond": pond,
    "knoll": knoll,
    "okolina": {"pts": okolina_pts, "gates": gates},
    "plazas": plazas,
    "yards": yards,
    "landmarks": landmarks,
    "cattle_yards": cattle,
    "sheepfold": sheepfold,
    "pigsty": pigsty,
    "gumna": gumna,
    "barns": barns,
    "wells": wells,
    "berry": berry,
    "apiary": apiary,
    "cemetery": cemetery,
    "mezh_shrubs": mezh_shrubs,
    "arrows": arrows,
}
OUT.write_text(json.dumps(data, ensure_ascii=False, indent=2))
print("wrote", OUT, "yards", houses_count, "places", len(places),
      "markers", sum(len(p["markers"]) for p in places))
