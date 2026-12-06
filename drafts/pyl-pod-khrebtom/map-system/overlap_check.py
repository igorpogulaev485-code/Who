"""Проверка и разрешение наложений ИКОНОК (иконка-иконка, иконка-подпись, иконка-рамка/декор).

Общий модуль для render_art.py (страна) и render_regions.py (8 регионов).
Геометрия иконки берётся из реального набора полигонов, который рисует glyph() (через Art.items),
в пикселях полотна карты, плюс небольшой запас на обводку.

Использование (см. render_art.plan_labels / render_regions.plan_region):
    icons  = build_icons(entries, glyph, Art, px)           # entries: dict(p=, u=, kind=, pri=)
    adj    = resolve_icons(entries, glyph, Art, px, ...)    # масштаб/смещение иконок без правки layout.json
    report = audit(icons, names, obstacles, frame_rect)     # список конфликтов
"""
import math
from shapely.geometry import Polygon, LineString, box, Point
from shapely.ops import unary_union
from shapely.affinity import translate

STROKE = 2.0          # запас на обводку и тень иконки, px
GAP = 3.0             # минимальный просвет между иконками, px


def art_items_geom(items, px, stroke=STROKE):
    geoms = []
    for it in items:
        if it[0] == "p":
            pts = [px(*q) for q in it[1]]
            if len(pts) >= 3:
                g = Polygon(pts).buffer(0)
                if not g.is_empty:
                    geoms.append(g.buffer(stroke))
        else:
            pts = [px(*q) for q in it[1]]
            if len(pts) >= 2:
                geoms.append(LineString(pts).buffer(max(stroke, 1.5)))
    return unary_union(geoms) if geoms else Polygon()


def icon_geom(p, u, glyph, Art, px, seed=0, hanging_r=None):
    """Геометрия значка места p при размере u (км) в пикселях полотна."""
    A = Art()
    glyph(A, p, u, seed=seed)
    g = art_items_geom(A.items, px)
    if hanging_r:
        c = px(p["x"], p["y"])
        g = unary_union([g, Point(*c).buffer(hanging_r)])
    return g


def build_icons(entries, glyph, Art, px):
    """entries: [dict(id, name, p (с учётом смещения), u, kind, pri, hanging_r)] -> [dict(... geom ...)]"""
    out = []
    for i, e in enumerate(entries):
        g = icon_geom(e["p"], e["u"], glyph, Art, px, seed=e.get("seed", i), hanging_r=e.get("hanging_r"))
        d = dict(e); d["geom"] = g
        out.append(d)
    return out


def _rect_geom(r, pad=0.0):
    return box(r[0] - pad, r[1] - pad, r[2] + pad, r[3] + pad)


def text_rect(nm):
    """Реальный (без запаса планировщика) прямоугольник текста подписи."""
    r = nm["rect"]; px_, py_ = nm.get("pad", (0, 0))
    return (r[0] + px_, r[1] + py_, r[2] - px_, r[3] - py_)


def audit(icons, names, obstacles=(), frame_rect=None, reserved=(), gap=GAP, own_label_ok=False):
    """Возвращает список конфликтов (dict(kind, a, b, area))."""
    out = []
    n = len(icons)
    for i in range(n):
        a = icons[i]
        for j in range(i + 1, n):
            b = icons[j]
            if a["geom"].distance(b["geom"]) < gap:
                inter = a["geom"].intersection(b["geom"]).area
                out.append(dict(kind="иконка-иконка", a=a["name"], b=b["name"], area=round(inter, 1), dist=round(a["geom"].distance(b["geom"]), 1)))
    for a in icons:
        ag = a["geom"]
        for nm in names:
            rg = _rect_geom(text_rect(nm), 0.0)
            if ag.intersects(rg):
                inter = ag.intersection(rg).area
                if inter > 4.0:
                    out.append(dict(kind="иконка-подпись", a=a["name"], b=nm["text"].replace("\n", " "), area=round(inter, 1)))
            ld = nm.get("leader")
            if ld:
                ls = LineString([ld[0], ld[1]])
                if ls.length > 1 and ag.intersects(ls) and not _own(a, nm, ld):
                    out.append(dict(kind="иконка-выноска", a=a["name"], b=nm["text"].replace("\n", " "), area=round(ls.intersection(ag).length, 1)))
        if frame_rect is not None:
            fr = box(*frame_rect)
            if not fr.contains(ag):
                out.append(dict(kind="иконка-рамка", a=a["name"], b="край листа/рамка", area=round(ag.difference(fr).area, 1)))
        for nm_, og in reserved:
            if ag.intersects(og):
                out.append(dict(kind="иконка-легенда/орнамент", a=a["name"], b=nm_, area=round(ag.intersection(og).area, 1)))
        for nm_, og, owner in obstacles:
            if owner is not None and owner == a.get("id"):
                continue
            if ag.intersects(og) and ag.intersection(og).area > 2.0:
                out.append(dict(kind="иконка-декор", a=a["name"], b=nm_, area=round(ag.intersection(og).area, 1)))
    # подпись-подпись
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            ra, rb = text_rect(names[i]), text_rect(names[j])
            ox = min(ra[2], rb[2]) - max(ra[0], rb[0]); oy = min(ra[3], rb[3]) - max(ra[1], rb[1])
            if ox > 2 and oy > 2:
                out.append(dict(kind="подпись-подпись", a=names[i]["text"].replace("\n", " "), b=names[j]["text"].replace("\n", " "), area=round(ox * oy, 1)))
    # подпись-декор
    for nm in names:
        rg = _rect_geom(text_rect(nm))
        for nm_, og, owner in obstacles:
            if og.intersects(rg) and og.intersection(rg).area > 6.0:
                out.append(dict(kind="подпись-декор", a=nm["text"].replace("\n", " "), b=nm_, area=round(og.intersection(rg).area, 1)))
        if frame_rect is not None and not box(*frame_rect).contains(rg):
            out.append(dict(kind="подпись-рамка", a=nm["text"].replace("\n", " "), b="край листа/рамка", area=0))
        for nm_, og in reserved:
            if og.intersects(rg) and og.intersection(rg).area > 6.0:
                out.append(dict(kind="подпись-легенда/орнамент", a=nm["text"].replace("\n", " "), b=nm_, area=round(og.intersection(rg).area, 1)))
    return out


def _own(a, nm, ld):
    # начало выноски — собственная точка места: выноска «своей» иконки не считается
    return a.get("name") and (nm["text"].replace("\n", " ") == a["name"] or nm["text"].replace("\n", " ").startswith(a["name"][:6]))


def format_report(conflicts, title):
    lines = [f"== {title}: конфликтов {len(conflicts)} =="]
    for c in conflicts:
        lines.append(f"  [{c['kind']}] {c['a']}  ×  {c['b']}  (площадь/длина {c['area']}" + (f", просвет {c['dist']} px" if "dist" in c else "") + ")")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------
# разрешение конфликтов: уменьшение по свободному месту -> смещение с указателем (layout.json не трогаем)
# ------------------------------------------------------------------------------------------------
def resolve_icons(entries, glyph, Art, px, gap=GAP, fixed_obstacles=(), frame_rect=None, inner_pad=4.0, log=None, max_iter=300):
    """entries: [dict(id, name, p, u, kind, pri, floor, hanging_r)].
    Результат в entries[i]: scale (доля исходного размера, не ниже floor), dx/dy (км, смещение иконки), geom (px).
    Меньший pri — важнее: менее важная иконка уменьшается, затем смещается. Столицы остаются крупнее городов (floor)."""
    frame = box(frame_rect[0] + inner_pad, frame_rect[1] + inner_pad, frame_rect[2] - inner_pad, frame_rect[3] - inner_pad) if frame_rect else None
    for e in entries:
        e.setdefault("scale", 1.0); e.setdefault("dx", 0.0); e.setdefault("dy", 0.0)
        e.setdefault("floor", 0.6); e["_px"] = px

    def geom_of(e, sc=None, dx=None, dy=None):
        q = dict(e["p"]); q["x"] = e["p"]["x"] + (e["dx"] if dx is None else dx); q["y"] = e["p"]["y"] + (e["dy"] if dy is None else dy)
        return icon_geom(q, e["u"] * (e["scale"] if sc is None else sc), glyph, Art, px, seed=e.get("seed", 0), hanging_r=e.get("hanging_r"))

    for e in entries:
        e["geom"] = geom_of(e)

    def is_victim(e, o):
        if e["pri"] != o["pri"]:
            return e["pri"] > o["pri"]
        ae, ao = e["geom"].area, o["geom"].area
        if abs(ae - ao) > 1e-6:
            return ae < ao
        return entries.index(e) > entries.index(o)

    def own_bad(e, g):
        """нарушения иконки в геометрии g со всеми ограничениями (без учёта приоритета)"""
        if frame is not None and not frame.contains(g): return True
        for nm_, og, owner in fixed_obstacles:
            if owner == e.get("id"): continue
            if g.intersects(og) and g.intersection(og).area > 2.0: return True
        for o in entries:
            if o is e: continue
            if g.distance(o["geom"]) < gap: return True
        return False

    def needs_work(e):
        if frame is not None and not frame.contains(e["geom"]): return True
        for nm_, og, owner in fixed_obstacles:
            if owner == e.get("id"): continue
            if e["geom"].intersects(og) and e["geom"].intersection(og).area > 2.0: return True
        for o in entries:
            if o is e: continue
            if e["geom"].distance(o["geom"]) < gap and is_victim(e, o): return True
        return False

    def px_per_km(e):
        a = px(e["p"]["x"], e["p"]["y"]); b = px(e["p"]["x"] + 1.0, e["p"]["y"])
        return abs(b[0] - a[0])

    for it in range(max_iter):
        changed = False
        for e in sorted(entries, key=lambda q: (-q["pri"], q["geom"].area)):
            if not needs_work(e): continue
            # 1) уменьшение
            if e["scale"] > e["floor"] + 1e-6:
                ns = max(e["floor"], e["scale"] * 0.93)
                e["scale"] = ns; e["geom"] = geom_of(e)
                changed = True
                continue
            # 2) смещение (минимальное, во все стороны)
            kpp = 1.0 / px_per_km(e)
            size_px = math.sqrt(e["geom"].area)
            limit = 2.4 * size_px + 40
            best = None
            for ang in range(0, 360, 12):
                ca, sa = math.cos(math.radians(ang)), math.sin(math.radians(ang))
                for sp in range(4, int(limit) + 1, 4):
                    ddx = e["dx"] + ca * sp * kpp; ddy = e["dy"] + sa * sp * kpp
                    g = geom_of(e, dx=ddx, dy=ddy)
                    if own_bad(e, g): continue
                    cost = math.hypot(ddx, ddy)
                    if best is None or cost < best[0]: best = (cost, ddx, ddy, g)
                    break
            if best:
                e["dx"], e["dy"], e["geom"] = best[1], best[2], best[3]
                changed = True
        if not changed: break
    return entries


def debug_overlay(img_path, icons, names, conflicts, out, scale=0.4, extra=()):
    """Рисует поверх готовой карты: иконки (синий), подписи (зелёный), участвующие в конфликтах (красный)."""
    from PIL import Image, ImageDraw
    Image.MAX_IMAGE_PIXELS = None
    im = Image.open(img_path).convert("RGB")
    W0, H0 = im.size
    im = im.resize((int(W0 * scale), int(H0 * scale)), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    bad = set()
    for c in conflicts:
        bad.add(c["a"]); bad.add(c["b"])
    def poly(g, col, w=2):
        gs = [g] if g.geom_type == "Polygon" else list(getattr(g, "geoms", []))
        for q in gs:
            if q.geom_type != "Polygon" or q.is_empty: continue
            d.line([(x * scale, y * scale) for x, y in q.exterior.coords], fill=col, width=w)
    for ic in icons:
        poly(ic["geom"], (255, 0, 0) if ic["name"] in bad else (30, 90, 255))
    for nm in names:
        r = text_rect(nm); t = nm["text"].replace("\n", " ")
        col = (255, 0, 0) if t in bad else (0, 150, 40)
        d.rectangle([r[0] * scale, r[1] * scale, r[2] * scale, r[3] * scale], outline=col, width=2)
    for nm_, g, _ in extra:
        poly(g, (255, 140, 0))
    im.save(out, quality=88)
