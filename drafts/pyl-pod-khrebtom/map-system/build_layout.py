#!/usr/bin/env python3
"""Seed generator for layout.json (RUN ONCE; after that edit layout.json directly).

Builds province/landmass polygons (hand-drawn rough outlines + deterministic
coast wobble) and the full list of places from regions/regions-final.md.
Units: km, x = east, y = north.  NOT canon: draft for the "Пыль под Хребтом" campaign.
"""
import json, hashlib, math, sys
import numpy as np
from shapely.geometry import Polygon, MultiPolygon, box
from shapely.ops import unary_union

OUT = sys.argv[1] if len(sys.argv) > 1 else "layout.json"

# ---------------------------------------------------------------- geometry helpers
def _seed(a, b):
    s = f"{a[0]:.3f},{a[1]:.3f}|{b[0]:.3f},{b[1]:.3f}"
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16)

def wobble_edge(p, q, rough=0.16, depth=4):
    """midpoint displacement; identical result for (p,q) and (q,p) (shared borders)."""
    a, b = (p, q) if tuple(p) <= tuple(q) else (q, p)
    rng = np.random.default_rng(_seed(a, b))
    pts = [np.array(a, float), np.array(b, float)]
    amp = rough
    for _ in range(depth):
        new = [pts[0]]
        for i in range(len(pts) - 1):
            u, v = pts[i], pts[i + 1]
            m = (u + v) / 2
            d = v - u
            L = np.hypot(*d)
            if L > 0:
                n = np.array([-d[1], d[0]]) / L
                m = m + n * rng.normal(0, amp * L * 0.5)
            new += [m, v]
        pts = new
        amp *= 0.8
    pts = [tuple(x) for x in pts]
    if (p, q) != (a, b):
        pts = pts[::-1]
    return pts[:-1]

def wobble_poly(ring, rough=0.16, depth=4):
    out = []
    n = len(ring)
    for i in range(n):
        out += wobble_edge(tuple(ring[i]), tuple(ring[(i + 1) % n]), rough, depth)
    return out

def chaikin(ring, it=2):
    pts = list(ring)
    for _ in range(it):
        new = []
        n = len(pts)
        for i in range(n):
            p, q = np.array(pts[i]), np.array(pts[(i + 1) % n])
            new += [tuple(0.75 * p + 0.25 * q), tuple(0.25 * p + 0.75 * q)]
        pts = new
    return pts

def mk(ring, rough=0.16, depth=4, smooth=2):
    return Polygon(chaikin(wobble_poly(ring, rough, depth), smooth)).buffer(0)

def rings(geom):
    polys = [geom] if isinstance(geom, Polygon) else list(geom.geoms)
    polys = [p for p in polys if p.area > 30]
    return [[[round(x, 2), round(y, 2)] for x, y in p.exterior.coords[:-1]] for p in polys]

# ---------------------------------------------------------------- landmasses
plateau_raw = [(140,128),(152,170),(150,200),(145,260),(150,320),(158,380),(150,430),(175,480),(230,515),
               (310,530),(400,520),(470,500),(540,470),(575,430),(585,370),(582,300),(570,240),
               (540,190),(480,160),(400,150),(320,140),(240,135)]
plateau = mk(plateau_raw, rough=0.10, depth=3, smooth=2)

# partition of the plateau into 4 provinces (shared vertices -> shared borders)
A, B, C = (90, 262), (250, 266), (345, 240)
Dp = (350, 100)
E, F, G = (90, 418), (385, 420), (395, 330)
H, I = (430, 470), (430, 580)
part = {
    "verf": [A, B, C, Dp, (90, 100)],
    "fort": [A, B, C, G, F, E],
    "hor":  [E, F, H, I, (90, 580)],
    "kuz":  [C, Dp, (640, 100), (640, 580), I, H, F, G],
}
part = {k: Polygon(wobble_poly(v, 0.08, 3)).buffer(0) for k, v in part.items()}
prov_geom = {k: plateau.intersection(v) for k, v in part.items()}
# bridgehead of the Rift province (east end of the Chain Bridge) is carved out of Кузня
from shapely.geometry import Point
bridgehead = plateau.intersection(Point(570, 305).buffer(17, 32))

# lower coast (Звёздный Причал province) = rough lowland minus plateau
low_raw = [(138,402),(100,384),(66,364),(45,325),(30,270),(35,225),(55,190),(85,162),(100,142),(82,125),
           (100,108),(115,82),(150,55),(215,42),(260,50),(275,85),(260,120),(200,180),(150,230),
           (150,300),(152,360),(150,405)]
lowland = mk(low_raw, 0.12, 3, 2).difference(plateau.buffer(0.01))
prov_geom["pr"] = lowland

# islands
osk_raw = [(775,335),(800,322),(835,330),(852,375),(850,430),(848,480),(822,505),(792,490),(768,440),(764,380)]
raz_raw = [(607,250),(640,212),(700,205),(745,235),(752,300),(740,365),(700,395),(650,385),(612,345),(603,300)]
pod_raw = [(565,95),(600,58),(670,40),(740,52),(772,95),(748,145),(680,162),(610,152),(575,130)]
osk = mk(osk_raw, 0.10, 3, 2)
raz = mk(raz_raw, 0.10, 3, 2)
pod = mk(pod_raw, 0.10, 3, 2)
prov_geom["osk"] = osk
prov_geom["raz"] = raz
prov_geom["pod"] = pod

plateau_all = unary_union([prov_geom[k] for k in ("verf", "fort", "hor", "kuz")])

# ---------------------------------------------------------------- provinces meta
PROVS = [
    ("pr",   1, "01-zvezdny-prichal",   "Звёздный Причал",  "нижний берег",       "#2fa59b", ("Звёздный Причал", None)),
    ("fort", 2, "02-nebesny-fort",      "Небесный Форт",    "плато",              "#d9a21b", ("Небесный Форт", None)),
    ("verf", 3, "03-verf-efira",        "Верфь Эфира",      "плато",              "#3f78c4", ("Верфь Эфира", "Главный стапель")),
    ("kuz",  4, "04-kuznya-obolochek",  "Кузня Оболочек",   "плато",              "#d2691e", ("Кузня Оболочек", "Великий Горн")),
    ("hor",  5, "05-khor-razuma",       "Хор Разума",       "плато",              "#8c5bb8", ("Хор Разума", "Шпиль Хора")),
    ("osk",  6, "06-oskolok-vostoka",   "Осколок Востока",  "отдельный остров",   "#d6489a", ("Осколок Востока", "Лиловая Башня")),
    ("raz",  7, "07-razlom",            "Разлом",           "отдельный остров",   "#c0243c", ("Разлом", "Под Дозором Раны")),
    ("pod",  8, "08-podtene",           "Подтенье",         "отдельный остров",   "#6f8f55", ("Подтенье", "Первый Узел")),
]

# ---------------------------------------------------------------- places
# (id, name, type, province, x, y, extra)
P = []
def add(id, name, typ, prov, x, y, **kw):
    P.append(dict(id=id, name=name, type=typ, province=prov, x=x, y=y, **kw))

CAP, CITY, TOWN, VIL, RUIN, HANG, NODE, TEMPLE, QUART = (
    "столица провинции", "город", "малый город", "деревня", "руины",
    "висячее/высотное", "узел подъёма", "храм", "квартал")

# 1. Звёздный Причал
add("prichal", "Звёздный Причал", CAP, "pr", 112, 272)
add("luch", "Лучевая Станция", NODE, "pr", 138, 276, quarter_of="prichal", note="узел западного края; держит и Небесный Форт")
add("dom_rospisi", "Дом Росписи", QUART, "pr", 100, 281, quarter_of="prichal")
add("rynok", "Рынок Расписок", QUART, "pr", 92, 264, quarter_of="prichal")
add("hram_tikhoy", "Храм Тихой Воды", TEMPLE, "pr", 110, 259, quarter_of="prichal", region_only=True)
add("mol", "Драконий Мол", CITY, "pr", 108, 322)
add("ruiny_kr", "Руины береговой крепости", RUIN, "pr", 98, 298)
add("nichyi", "Лагерь Ничьих", TOWN, "pr", 134, 254, kind_note="лагерь нерасписанных")
add("sukhoy", "«Сухой Якорь»", "постоялый двор", "pr", 102, 248, note="положение на тракте не задано в плане — выбрано произвольно")
add("yakornaya", "Якорная Падь", VIL, "pr", 88, 232, note="разборщики; в плане вне списков городов/деревень")
add("lom", "Лом Эскадры", RUIN, "pr", 46, 222, note="отмель с остовами флота")
add("sumerki", "Сумеречные поля", "область", "pr", 118, 184, label_only=True)
add("polud", "Полуденка", VIL, "pr", 108, 206)
add("brod", "Тенистый Брод", VIL, "pr", 130, 184)
add("gribnye", "Грибные Ямы", VIL, "pr", 116, 160, note="тайный ход иллитидов к узлу под Лучевой Станцией")
add("nit", "Мёртвая Нить", HANG, "pr", 130, 140, note="заброшенный подъёмник; путь наверх мимо росписи")
add("mys", "Мыс Огней", "место", "pr", 90, 123)
add("hram_ognei", "Храм Упавших Огней", TEMPLE, "pr", 100, 130, note="бог не определён")
add("solyony", "Солёный Ряд", CITY, "pr", 138, 94)
add("shchel", "Щель", "место", "pr", 158, 80, note="тайная гавань")
add("slepoy", "Слепой маяк", "маяк", "pr", 192, 68, note="погашен Хребтом")

# 2. Небесный Форт
add("fort", "Небесный Форт", CAP, "fort", 308, 346)
add("ploshchad", "Площадь Подъёма", QUART, "fort", 300, 339, quarter_of="fort")
add("kupol", "Купол Адмиралтейства", QUART, "fort", 295, 353, quarter_of="fort")
add("dvorets", "Дворец Вентариев", QUART, "fort", 316, 355, quarter_of="fort", note="трон военачальника")
add("nasesty", "Драконьи Насесты", QUART, "fort", 321, 338, quarter_of="fort")
add("sadovy", "Садовый Венец", CITY, "fort", 354, 388)
add("verkh", "Верхний Причал", CITY, "fort", 164, 276, note="сюда приходят лучи снизу; застава Росписи, рынок")
add("gnezdo", "Гнездовье", TOWN, "fort", 184, 402)
add("obryv", "Обрыв-на-Цепях", TOWN, "fort", 150, 335, hanging=True, note="висячий город под кромкой")
add("pashni", "Верхние Пашни", VIL, "fort", 252, 386)
add("cisterny", "Облачные Цистерны", VIL, "fort", 214, 352)
add("mdoki", "Мёртвые Доки", RUIN, "fort", 196, 306)
add("sklep", "Склеп Вентариев", RUIN, "fort", 334, 314)
add("vhram", "Висячий храм", TEMPLE, "fort", 152, 372, hanging=True, note="под кромкой; бог не определён")
add("tsmost", "Цепной мост", HANG, "fort", 268, 262, note="мост Форт — Верфь Эфира")

# 3. Верфь Эфира
add("verf", "Верфь Эфира", CITY, "verf", 178, 224)
add("kopi", "Эфирные Копи", CITY, "verf", 292, 172)
add("posad", "Канатный Посад", CITY, "verf", 236, 240)
add("utyos", "Испытательный Утёс", TOWN, "verf", 262, 147)
add("lager_m", "Лагерь Мастеров", TOWN, "verf", 206, 198, note="инженеры за оградой Хребта")
add("shyolk", "Шёлковые Луга", VIL, "verf", 320, 226)
add("smol", "Смолокурни", VIL, "verf", 262, 210)
add("kilei", "Кладбище Килей", RUIN, "verf", 226, 172)
add("akademia", "Академия Эфира", RUIN, "verf", 188, 252)
add("podves", "Подвесные Стапели", HANG, "verf", 152, 208, hanging=True, note="под кромкой")
add("lebyodki", "Ветряные Лебёдки", HANG, "verf", 208, 141)

# 4. Кузня Оболочек
add("kuznya", "Кузня Оболочек", CITY, "kuz", 480, 322)
add("gorn", "Великий Горн", NODE, "kuz", 474, 314, quarter_of="kuznya", note="узел в глубине горы под Горном")
add("rudnaya", "Рудная Корона", CITY, "kuz", 528, 392)
add("snezh", "Снежный Перевал", CITY, "kuz", 418, 334)
add("ostrog", "Холодный Острог", TOWN, "kuz", 484, 448)
add("klyuchi", "Горячие Ключи", TOWN, "kuz", 436, 398)
add("kozi", "Козьи Выси", VIL, "kuz", 548, 430)
add("ugolnye", "Угольные Хутора", VIL, "kuz", 385, 284)
add("ledorub", "Ледорубы", VIL, "kuz", 512, 478)
add("lishayn", "Лишайниковая Падь", VIL, "kuz", 560, 360)
add("kristall", "Кристальный Ручей", VIL, "kuz", 545, 236)
add("nosilsh", "Носильщики", VIL, "kuz", 442, 296)
add("vdovya", "Вдовья Слобода", VIL, "kuz", 408, 372)
add("pole_pav", "Поле Павших Оболочек", RUIN, "kuz", 510, 184)
add("plavilnya", "Старая Плавильня", RUIN, "kuz", 440, 210)
add("observ", "Ледяная Обсерватория", HANG, "kuz", 462, 352, note="на пике")
add("kanat_rud", "Канатные подъёмники рудников", HANG, "kuz", 542, 404)

# 5. Хор Разума
add("hor", "Хор Разума", CITY, "hor", 262, 478)
add("shpil", "Шпиль Хора", NODE, "hor", 256, 488, quarter_of="hor", note="узел под Шпилем; главный пульт всех узлов")
add("arkh", "Архивариум", CITY, "hor", 336, 462)
add("bezm", "Безмолвный Город", CITY, "hor", 204, 452)
add("dozn", "Дознание", TOWN, "hor", 372, 492)
add("labs", "Старые Лаборатории", TOWN, "hor", 312, 504)
add("pasek", "Пасеки Снов", VIL, "hor", 382, 450)
add("chistye", "Чистые Поля", VIL, "hor", 304, 432)
add("pevch", "Певчая Роща", VIL, "hor", 192, 484)
add("kolyb", "Колыбельная", VIL, "hor", 232, 436)
add("kamnerez", "Камнерезы", VIL, "hor", 398, 512)
add("razb_hor", "Разбитый Хор", RUIN, "hor", 236, 506)
add("kolodets", "Затопленный Колодец Мысли", RUIN, "hor", 340, 514)
add("galerei", "Висячие галереи Шпиля", HANG, "hor", 270, 510, note="над обрывом")

# 6. Осколок Востока
add("oskolok", "Осколок", CITY, "osk", 806, 412)
add("lilovaya", "Лиловая Башня", NODE, "osk", 818, 420, quarter_of="oskolok", note="узел; нестабильна; упадёт башня — упадёт остров")
add("novy_kray", "Новый Край", CITY, "osk", 790, 458)
add("tsport", "Цепной Порт", CITY, "osk", 782, 372)
add("karantin", "Карантин", TOWN, "osk", 834, 388)
add("mayak", "Башня-Маяк", TOWN, "osk", 806, 488)
add("treshch", "Трещинка", VIL, "osk", 828, 446)
add("viselnye", "Висельные Сады", VIL, "osk", 808, 346)
add("oblomki", "Обломки", VIL, "osk", 836, 352)
add("kozlin", "Козлиная Отмель", VIL, "osk", 774, 424)
add("tikhaya", "Тихая Заводь", VIL, "osk", 836, 474)
add("proval", "Провал", RUIN, "osk", 842, 424, note="часть острова рухнула в море")
add("stary_uzel", "Старый Узел", RUIN, "osk", 796, 392)
add("korni", "Корни Осколка", HANG, "osk", 820, 368, note="пещеры на нижней стороне")

# 7. Разлом
add("dozor", "Дозор Раны", CITY, "raz", 684, 318, note="город-крепость; место печати; узел под Дозором")
add("razlom", "Разлом", "разлом", "raz", 722, 292)
add("stupeni", "Ступени в Рану", HANG, "raz", 712, 303)
add("pechat", "Город Печатников", CITY, "raz", 652, 342)
add("priyut", "Последний Приют", CITY, "raz", 626, 306)
add("most_z", "Мост-Застава", TOWN, "raz", 581, 308, outside_ok=True, note="стоит на плато у восточного конца канатного моста; по плану относится к региону Разлом")
add("sbor", "Сборище Охотников", TOWN, "raz", 656, 250)
add("pepel", "Пепельные Хутора", VIL, "raz", 700, 368)
add("kamsto", "Каменные Сторожа", VIL, "raz", 730, 338)
add("zvon", "Звонница", VIL, "raz", 640, 284)
add("mvoda", "Мёртвая Вода", VIL, "raz", 704, 232)
add("perv_pech", "Первая Печать", RUIN, "raz", 738, 312)
add("sernoe", "Серное Поле", RUIN, "raz", 688, 264)
add("kmost", "Канатный мост", HANG, "raz", 599, 306, note="канатный мост плато — остров Разлома")

# 8. Подтенье
add("nizhny", "Нижний Венец", CITY, "pod", 652, 102)
add("gnilaya", "Гнилая Гавань", CITY, "pod", 596, 84)
add("posl_svet", "Последний Свет", CITY, "pod", 742, 112)
add("katorzh", "Каторжный Берег", TOWN, "pod", 748, 66)
add("kopateli", "Лагерь Копателей", TOWN, "pod", 640, 138)
add("plav", "Плавучие Мостки", VIL, "pod", 616, 112)
add("mokrye", "Мокрые Огороды", VIL, "pod", 698, 138)
add("tinnaya", "Тинная Падь", VIL, "pod", 704, 62)
add("shepoty", "Шёпоты", VIL, "pod", 674, 80)
add("ugolya", "Уголья", VIL, "pod", 728, 140)
add("perv_podyom", "Первый Подъём", RUIN, "pod", 630, 118)
add("zatonuv", "Затонувший Собор", RUIN, "pod", 674, 118)
add("pole_obl", "Поле Обломков", RUIN, "pod", 706, 100)
add("zastyvshie", "Застывшие Обломки", HANG, "pod", 668, 152, note="куски города висят в воздухе на полуживых узлах")
add("pervy_uzel", "Первый Узел", NODE, "pod", 642, 96, note="сломанный прототип со старыми чертежами")

pl = {p["id"]: p for p in P}
def xy(i):
    return [pl[i]["x"], pl[i]["y"]] if isinstance(i, str) else list(i)

# ---------------------------------------------------------------- roads
def road(id, name, kind, wp, named=False, days=True):
    return dict(id=id, name=name, kind=kind, pts=[xy(w) for w in wp],
                stops=[w if isinstance(w, str) else None for w in wp], named=named, days=days)

R = [
    road("tract", "Береговой тракт", "road",
         ["mol", "ruiny_kr", "prichal", "sukhoy", "yakornaya", "polud", "brod", "gribnye", "nit", "mys", "solyony"], named=True),
    road("pr_station", "Причал — Лучевая Станция", "road", ["prichal", "luch"]),
    road("pr_nichyi", "Причал — лагерь Ничьих", "road", ["prichal", "nichyi"]),
    road("verkh_fort", "Дорога Верхнего Причала", "road", ["verkh", (215, 310), "fort"]),
    road("fort_most", "Дорога Форт — Цепной мост", "road", ["fort", (285, 300), "tsmost"]),
    road("most_verf", "Дорога к Верфи Эфира", "road", ["tsmost", (215, 250), "verf"]),
    road("verf_posad", "Верфь — Посад", "road", ["verf", "posad"]),
    road("posad_kopi", "Посад — Эфирные Копи", "road", ["posad", (262, 205), "kopi"]),
    road("fort_sadovy", "Форт — Садовый Венец", "road", ["fort", "sadovy"]),
    road("sadovy_arkh", "Садовый Венец — Архивариум", "road", ["sadovy", (345, 425), "arkh"]),
    road("arkh_hor", "Архивариум — Хор Разума", "road", ["arkh", (300, 470), "hor"]),
    road("hor_dozn", "Хор — Дознание", "road", ["arkh", "dozn"]),
    road("hor_bezm", "Хор — Безмолвный Город", "road", ["hor", (230, 462), "bezm"]),
    road("pereval", "Перевал Кузни", "road", ["fort", (355, 340), "snezh", (448, 318), "kuznya"], named=True),
    road("kuz_rud", "Кузня — Рудная Корона", "road", ["kuznya", (505, 360), "rudnaya"]),
    road("kuz_ostrog", "Кузня — Холодный Острог", "road", ["kuznya", (482, 390), "ostrog"]),
    road("kuz_most", "Кузня — Мост-Застава", "road", ["kuznya", (535, 312), "most_z"]),
    road("raz_road", "Последний Приют — Дозор Раны", "road", ["priyut", (650, 320), "dozor"]),
    road("raz_pech", "Приют — Город Печатников", "road", ["priyut", "pechat"]),
    road("osk_road", "Осколок — Цепной Порт", "road", ["oskolok", "tsport"]),
    road("osk_nk", "Осколок — Новый Край", "road", ["oskolok", "novy_kray"]),
    road("pod_road1", "Нижний Венец — Гнилая Гавань", "road", ["nizhny", (625, 92), "gnilaya"]),
    road("pod_road2", "Нижний Венец — Последний Свет", "road", ["nizhny", (700, 112), "posl_svet"]),
    road("pod_road3", "Нижний Венец — Лагерь Копателей", "road", ["nizhny", "kopateli"]),
]
# bridge & lifts
R.append(dict(id="kanatny_most", name="Канатный мост", kind="bridge", pts=[xy("most_z"), xy("priyut")], stops=["most_z", "priyut"], named=True, days=False))
R.append(dict(id="tsepnoy_most_road", name="Цепной мост Форт — Верфь", kind="bridge", pts=[[262, 270], [274, 255]], stops=[None, None], named=True, days=False))
for k, dy in enumerate((-12, -6, 0, 6, 12)):
    R.append(dict(id=f"lift{k+1}", name="Лучи Причала (подъём на плато)", kind="lift",
                  pts=[xy("luch"), [pl["verkh"]["x"] - 4, pl["verkh"]["y"] + dy]],
                  stops=["luch", "verkh" if dy == 0 else None], named=(k == 2), days=False))

river = dict(name="река с плато", pts=[[458, 352], [420, 344], [380, 318], [340, 285], [300, 255], [255, 228], [212, 200], [180, 190], [152, 186]],
             low_pts=[[152, 186], [140, 180], [118, 176], [96, 176], [60, 170]],
             waterfall=[152, 186])

routes = [
    dict(id="air_north", kind="air", label="воздушный путь на север — к Ульфгарду",
         pts=[[300, 524], [296, 560], [296, 598]]),
    dict(id="sea_south", kind="sea", label="морской путь на юг — к Союзу речных долин",
         pts=[[190, 62], [215, 30], [235, 2]]),
]

features = dict(mountains=dict(center=[462, 330], rx=70, ry=58, count=44, seed=11, province="kuz"))

meta = dict(
    title="Империя Звёздной Пыли — схема (черновик, не канон)",
    status="черновик следующей кампании, только при гибели партии; не канон",
    units="km", axes="x — восток, y — север",
    scale=dict(total_km=800, km_per_day=40, province_week_km=[200, 280]),
    canvas=dict(xmin=-10, xmax=880, ymin=0, ymax=600),
    source="regions/regions-final.md",
)

layout = dict(
    meta=meta,
    plateau=rings(plateau_all),
    provinces=[dict(id=i, num=n, slug=s, name=nm, tier=t, color=c,
                    polygons=rings(prov_geom[i]),
                    node=dict(name=nd[1] or "нет (держит узел Лучевой Станции)", x=None, y=None))
               for (i, n, s, nm, t, c, nd) in PROVS],
    places=P, roads=R, river=river, routes=routes, features=features,
)

# nodes
node_xy = {"pr": "luch", "verf": (172, 220), "kuz": "gorn", "hor": "shpil", "osk": "lilovaya", "raz": "dozor", "pod": "pervy_uzel"}
for pr in layout["provinces"]:
    if pr["id"] in node_xy:
        v = node_xy[pr["id"]]
        pr["node"].update(x=xy(v)[0], y=xy(v)[1], place=v if isinstance(v, str) else None)
    else:
        pr["node"].update(x=None, y=None, place=None, note="своего узла нет; Форт держит узел под Лучевой Станцией (Звёздный Причал)")
    pr["node"]["name"] = {"pr": "Лучевая Станция", "verf": "под главным стапелем", "kuz": "Великий Горн (в глубине горы)",
                          "hor": "Шпиль Хора (+ главный пульт всех узлов)", "osk": "Лиловая Башня (нестабильна)",
                          "raz": "под Дозором Раны (Разлом его портит)", "pod": "Первый Узел (сломанный прототип)",
                          "fort": "нет — держит узел под Лучевой Станцией"}[pr["id"]]

json.dump(layout, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("places:", len(P), "roads:", len(R), "->", OUT)
for pid, g in prov_geom.items():
    print(pid, round(g.area), g.bounds)
