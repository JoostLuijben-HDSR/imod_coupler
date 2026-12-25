"""Leest de gewone invoerbestanden van MetaSWAP (area_svat.inp, luse_svat.inp, enzovoort) en zet het model klaar.

model = lees_model(map)            alles uit de map, bodemtabellen uit para_sim.inp of met db=...
weer(model, dag)                   regen en verdamping van een dag, per kolom
gewas_van_dag(model, dag)          gewasfactoren en worteldiepte van een dag
Wat mijn rekenkern niet kan, geeft een duidelijke foutmelding in plaats van een stil verkeerd antwoord.
"""
import os
import re
import numpy as np
import bodem as BO
import penman as PM
import snel as S

GEEN = -9999.


def velden(pad, kolommen):
    """Bestand met vaste kolommen. kolommen = {naam: (eerste, laatste, standaard)}, geteld vanaf 1 zoals in de handleiding."""
    inhoud = open(pad, "rb").read().split(b"\x1a")[0]                  # oude bestanden eindigen soms op een DOS-eindteken
    regels = [r.rstrip() for r in inhoud.split(b"\n") if r.strip() and not r.startswith(b"*")]
    breed = max([len(r) for r in regels] + [k[1] for k in kolommen.values()])
    a = np.array(regels, dtype=f"S{breed}")
    a = a.view("S1").reshape(len(regels), breed) if len(regels) else np.zeros((0, breed), "S1")
    uit = {}
    for naam, (b, e, standaard) in kolommen.items():
        v = np.ascontiguousarray(a[:, b - 1:e]).view(f"S{e - b + 1}")[:, 0]
        v = np.char.strip(v, b" \x00")
        v = np.where(np.char.lower(v) == b"novalue", b"-9999.", v)
        leeg = v == b""
        if leeg.any() and standaard is None:
            raise ValueError(f"{pad}: kolom {naam} is leeg in regel {np.argmax(leeg) + 1}")
        uit[naam] = np.where(leeg, str(standaard).encode(), v).astype(float)
    return uit


def lees_para(pad):
    """para_sim.inp: naam = waarde. De eerste waarde telt."""
    p = {}
    for r in open(pad, encoding="latin-1"):
        m = re.match(r'\s*([^*=!\s]+)\s*=\s*("[^"]*"|[^\s!]+)', r)
        if m and not r.startswith("*"):
            p.setdefault(m.group(1).lower(), m.group(2).strip('"'))
    return p


def controleer(p, map_):
    fout = [f"{k} = {p[k]}" for k, goed in (("vegetation_mdl", (1,)), ("evapotranspiration_mdl", (1, 3)), ("soilevaporation_mdl", (0,)), ("oxygenstress_mdl", (1,)),
                                            ("saltstress_mdl", (0,)), ("bypass_mdl", (0,)), ("subirrigation_mdl", (0,)), ("surfacewater_mdl", (0,))) if k in p and int(float(p[k])) not in goed]
    for f in ("lurota_svat.inp", "fbypass_svat.inp", "dbot_svat.inp"):
        if bestand(map_, f) and os.path.getsize(bestand(map_, f)):
            fout.append(f)
    if fout:
        raise NotImplementedError("Dit onderdeel van MetaSWAP zit niet in de Python-versie: " + ", ".join(fout))


def bestand(map_, naam):
    """Pad van een invoerbestand, hoofdletters maken niet uit (ook op Linux)."""
    for f in os.listdir(map_):
        if f.lower() == naam.lower():
            return os.path.join(map_, f)
    return None


def lees_paden(map_):
    """paden.txt (mag ontbreken): regels "oud = nieuw" voor het begin van paden die op deze computer anders zijn."""
    f = bestand(map_, "paden.txt")
    regels = [r.split("=", 1) for r in open(f, encoding="utf-8-sig")] if f else []
    return [(a.strip().replace("\\", "/"), b.strip().replace("\\", "/")) for a, b in [r for r in regels if len(r) == 2]]


def vertaal(m, pad):
    """Pad uit de invoer, met / en met de vervangingen uit paden.txt. Een los pad geldt vanaf de map met invoer."""
    pad = pad.replace("\\", "/")
    for oud, nieuw in m["paden"]:
        if pad.lower().startswith(oud.lower()):
            return nieuw + pad[len(oud):]
    return pad if os.path.isabs(pad) or pad[1:2] == ":" else os.path.join(m["map"], pad)


def lees_model(map_, db=None):
    """Leest de hele map met MetaSWAP-invoer. db = map met de bodemtabellen, als die niet uit para_sim.inp moet komen."""
    pad = lambda naam: bestand(map_, naam)
    p = lees_para(pad("para_sim.inp"))
    controleer(p, map_)
    a = velden(pad("area_svat.inp"), {"svat": (1, 10, None), "opp": (11, 20, None), "mv": (21, 28, 0.), "bodem": (37, 42, None), "lu": (59, 64, None),
                                     "wortel": (65, 72, None), "station": (73, 82, 1), "fP": (83, 90, 1.), "fE": (91, 98, 1.)})
    n = len(a["svat"])
    if not np.array_equal(a["svat"], np.arange(1, n + 1)):
        raise ValueError("area_svat.inp: de svats moeten 1, 2, 3, ... genummerd zijn")
    m = {"map": map_, "para": p, "n": n, "opp": a["opp"], "mv": a["mv"], "wortel": a["wortel"], "bodem": a["bodem"].astype(int), "lu": a["lu"].astype(int),
         "station": a["station"].astype(int), "fP": a["fP"], "fE": a["fE"], "paden": lees_paden(map_)}
    per_svat = lambda v, k, standaard: vul(n, v["svat"], v[k], standaard)
    m["dtgw"], dtsw = float(p.get("dtgw", 1.)), float(p.get("dtsw", 1.))
    if abs(m["dtgw"] - 1) > 1e-6:
        raise NotImplementedError("De Python-versie rekent met grondwaterstappen van een dag (dtgw = 1)")
    m["stappen"] = int(round(m["dtgw"] / dtsw))
    m["dempen"] = int(float(p.get("iterur1", 3)))
    m["start"] = float(p.get("tdbg", p.get("idbg", 0.))), int(float(p.get("iybg", 0)))
    i = velden(pad("infi_svat.inp"), {"svat": (1, 10, None), "qinf": (11, 18, 1.)})
    m["qinfmax"] = per_svat(i, "qinf", 1.)
    r = velden(pad("svat2swnr_roff.inp"), {"svat": (1, 10, None), "micro": (21, 28, .001), "crun": (29, 36, 1.)}) if pad("svat2swnr_roff.inp") else None
    m["micro"], m["crun"] = (per_svat(r, "micro", .001), per_svat(r, "crun", 1.)) if r else (np.full(n, .001), np.ones(n))
    if pad("uscl_svat.inp") and os.path.getsize(pad("uscl_svat.inp")):
        u = velden(pad("uscl_svat.inp"), {"svat": (1, 10, None), "a": (11, 18, 1.), "b": (19, 26, 1.), "c": (27, 34, 1.), "leem": (35, 42, 0.)})
        m["schaal"] = {k: per_svat(u, k, 1.) for k in "abc"}      # vocht, doorlatendheid, druk van het gewas
        m["leem"] = per_svat(u, "leem", 0.)                       # diepte van een slecht doorlatende laag (m)
        m["leem"] = np.where(m["leem"] > 0, m["leem"], np.inf)
    else:
        m["schaal"], m["leem"] = {k: np.ones(n) for k in "abc"}, np.full(n, np.inf)
    lees_gewassen(m, pad)
    lees_beregening(m, pad)
    lees_begin(m, pad)
    k = velden(pad("mod2svat.inp"), {"id": (1, 10, None), "svat": (13, 22, None), "laag": (23, 27, 1)})
    m["koppel_svat"], m["koppel_laag"] = k["svat"].astype(int) - 1, k["laag"].astype(int)
    m["db"] = db or vertaal(m, p.get("unsa_svat_path", map_).strip())
    lees_bodems(m)
    lees_weer(m, pad)
    return m


def vul(n, svat, waarde, standaard):
    uit = np.full(n, standaard, float)
    ken = svat <= n                                                    # regels voor kolommen die er niet zijn, tellen niet mee
    uit[svat[ken].astype(int) - 1] = waarde[ken]
    return uit


def lees_gewassen(m, pad):
    l = velden(pad("luse_svat.inp"), {"lu": (1, 6, None), "vg": (27, 32, None), "kritw": (33, 35, 1.), "kritd": (36, 38, 1.), "p1": (39, 46, 99.), "p2": (47, 54, 99.),
                                     "p3h": (55, 62, None), "p3l": (63, 70, None), "p4": (71, 78, None), "hoog": (79, 86, 5.), "laag": (87, 94, 1.),
                                     "drempel": (95, 102, 0.), "frev": (103, 110, 0.), "gift": (111, 118, 0.), "duur": (119, 126, 0.), "herhaal": (127, 132, 0.),
                                     "begin": (133, 138, 0.), "eind": (139, 144, 0.), "eic": (193, 198, 0), "albedo": (145, 152, GEEN), "rsc": (153, 160, GEEN), "rsw": (161, 168, 0.),
                                     "rsoil": (169, 176, 0.), "kdif": (177, 184, GEEN), "kdir": (185, 192, GEEN), "vat_lai": (199, 206, 0.), "fmin": (207, 214, 1.), "cofab": (215, 222, .25)})
    plek = np.full(int(l["lu"].max()) + 1, -1)
    plek[l["lu"].astype(int)] = np.arange(len(l["lu"]))
    if m["lu"].max() >= len(plek) or (plek[m["lu"]] < 0).any():
        raise ValueError("area_svat.inp gebruikt een landgebruik dat niet in luse_svat.inp staat")
    l = {k: v[plek[m["lu"]]] for k, v in l.items()}
    soort = set(l["eic"].astype(int))
    if len(soort) > 1 or soort - {0, 1}:
        raise NotImplementedError(f"Interceptie: de Python-versie kan alleen eic_opt 0 (Rutter) of 1 (Von Hoyningen), voor alle gewassen gelijk; gevonden {sorted(soort)}")
    if (l["vat_lai"] > 0).any() and soort == {0}:
        raise NotImplementedError("Interceptie per LAI (vxiclai) zit niet in de Python-versie")
    m["rutter"], m["luse"], m["vg"] = soort == {0}, l, l["vg"].astype(int)
    f = velden(pad("fact_svat.inp"), dict({"vg": (1, 6, None), "dag": (7, 12, None)}, **{k: (13 + 8 * i, 20 + 8 * i, None if k == "cover" else 0.)
               for i, k in enumerate(("cover", "lai", "cap", "fT", "fEic", "fEbs", "fEpd", "ch", "wortel"))}, co2=(85, 92, 1.)))
    m["fact"] = {k: np.full((int(f["vg"].max()) + 1, 367), np.nan) for k in ("cover", "lai", "cap", "fT", "fEic", "fEbs", "fEpd", "ch", "wortel", "co2")}
    for k, t in m["fact"].items():
        t[f["vg"].astype(int), f["dag"].astype(int)] = f[k]
    if m["vg"].max() >= len(m["fact"]["cover"]) or np.isnan(m["fact"]["cover"][np.unique(m["vg"]), 1:]).any():
        raise ValueError("fact_svat.inp mist een gewas of dagen")
    m["penman"] = None
    if int(float(m["para"].get("evapotranspiration_mdl", 1))) == 3 and (l["albedo"] >= 0).any():
        waar = l["albedo"] >= 0                                        # albedo -9999: dat landgebruik houdt de gewasfactoren
        if m["rutter"] or m["stappen"] > 1:
            raise ValueError("Penman-Monteith kan alleen met eic_opt = 1 en rekenstappen van een dag (dtsw = 1)")
        if min(l[k][waar].min() for k in ("rsc", "rsw", "rsoil", "kdif", "kdir")) < 0:
            raise ValueError("luse_svat.inp: bij Penman-Monteith horen ook rsc, rsw, rsoil, kdif en kdir")
        s = velden(pad("mete_stat.inp"), {"nr": (1, 10, None), "breedte": (11, 20, None), "hoogte": (21, 30, None), "meethoogte": (31, 40, None)})
        rij = {int(a): j for j, a in enumerate(s["nr"])}
        if set(m["station"].tolist()) - set(rij):
            raise ValueError("area_svat.inp gebruikt een weerstation dat niet in mete_stat.inp staat")
        k = np.array([rij[a] for a in m["station"]])
        m["penman"] = dict({a: s[a][k] for a in ("breedte", "hoogte", "meethoogte")}, waar=waar)


def lees_beregening(m, pad):
    m["beregening"] = None
    if not pad("scap_svat.inp") or not os.path.getsize(pad("scap_svat.inp")):
        return
    s = velden(pad("scap_svat.inp"), {"svat": (1, 10, None), "gw_mm": (11, 18, 0.), "ow_mm": (19, 26, 0.), "gw_m3": (27, 34, GEEN), "ow_m3": (35, 42, GEEN), "van": (43, 52, GEEN),
                                     "laag": (53, 58, 1), "soort": (69, 74, 0), "begin": (75, 82, 0.), "eind": (83, 90, 366.), "doel": (91, 100, 0)})
    if (s["soort"] != 0).any() or (s["doel"] > 0).any():
        raise NotImplementedError("Druppelbevloeiing en een streefpeil bij beregening zitten niet in de Python-versie")
    k = s["svat"].astype(int) - 1
    opp, l = m["opp"][k], m["luse"]
    b = {"kol": k, "van": np.where(s["van"] > 0, s["van"] - 1, k).astype(int), "laag": s["laag"].astype(int),
         "grond": np.where(s["gw_m3"] != GEEN, s["gw_m3"] / opp * 1000, s["gw_mm"]), "opp": np.where(s["ow_m3"] != GEEN, s["ow_m3"] / opp * 1000, s["ow_mm"])}
    for v in ("drempel", "frev", "gift", "duur", "herhaal"):
        b[v] = l[v][k]
    b["begin"], b["eind"] = np.maximum(l["begin"][k], s["begin"]), np.minimum(l["eind"][k], s["eind"])
    m["beregening"] = b


def lees_begin(m, pad):
    r = open(pad("init_svat.inp"), encoding="latin-1").read().split()
    if r[0].lower() == "equilibrium":
        m["begin_pf"] = None
    elif r[0].lower() == "rootzone_pf":
        m["begin_pf"] = float(r[1])
    else:
        raise NotImplementedError(f"init_svat.inp: {r[0]} zit niet in de Python-versie; gebruik Rootzone_pF, Equilibrium of een eigen herstartbestand")


def diepte(m, dag):
    """Worteldiepte (tabelwaarde) op een dag van het jaar (1 t/m 366)."""
    z = m["fact"]["wortel"][m["vg"], dag]
    return S.op_tabel(np.minimum(np.where(z > 0, z, m["wortel"]), np.minimum(m["wortel"], 1.5)))


def lees_bodems(m):
    """Leest alleen de bodems en worteldieptes die in dit model voorkomen."""
    combi, m["grond"] = np.unique(np.stack([m["bodem"], m["schaal"]["a"], m["schaal"]["b"]]), axis=1, return_inverse=True)
    m["grond"] = m["grond"].ravel()                                    # nummer van de bodem met zijn schaalfactoren
    soort = np.unique(np.stack([m["grond"], m["vg"], np.rint(m["wortel"] * 1000).astype(int)]), axis=1)
    nodig = {}
    for b, vg, w in soort.T:
        z = m["fact"]["wortel"][vg, 1:]
        z = S.op_tabel(np.minimum(np.where(z > 0, z, w / 1000), min(w / 1000, 1.5)))
        nodig.setdefault(int(b), set()).update(np.unique(z).tolist())
    # uitdrogen van kale grond: waarde van de bodem, of de vaste 0,054 als para_sim.inp Penman-Monteith kiest; fact_beta2 is de ijkfactor
    vast = .054 if int(float(m["para"].get("evapotranspiration_mdl", 1))) == 3 else None
    ijk = float(m["para"].get("fact_beta2", 1.))
    m["tabellen"], m["tabel_nr"] = [], np.full((max(nodig) + 1, 32), -1)
    for b in sorted(nodig):
        nummer, vocht, k = combi[:, b]
        for t in BO.lees_bodem(m["db"], int(nummer), sorted(nodig[b])):
            t["beta"] = (vast or t["beta"]) * ijk
            if (vocht, k) != (1., 1.):
                t.update(q=t["q"] * k, instroom=t["instroom"] * k, vol=t["vol"] * vocht, S=[a * vocht for a in t["S"]], dun=[a * vocht for a in t["dun"]])
            m["tabel_nr"][b, int(round(t["zr"] / .05))] = len(m["tabellen"])
            m["tabellen"].append(t)


def tabel_van_dag(m, dag):
    return m["tabel_nr"][m["grond"], np.rint(diepte(m, dag) / .05).astype(int)]


def gewas_van_dag(m, dag):
    l, f, vg = m["luse"], m["fact"], m["vg"]
    g = {k: f[k][vg, dag] for k in ("cover", "lai", "fT", "fEic", "fEbs", "fEpd")}
    if m["rutter"]:
        g["cap"], g["fmin"] = f["cap"][vg, dag] * 1000, l["fmin"]
    else:                                                              # precies 0,1 telt bij weerrasters als te weinig en bij een weerstation niet (afronding)
        g["grens"] = .1 - 1e-6 if "P" in m["weer"] else .1 + 1e-6
    g["cofab"] = l["cofab"]
    c = m["schaal"]["c"]
    g["feddes"], g["krit"] = (l["p3h"] * c, l["p3l"] * c, l["p4"] * c, l["hoog"], l["laag"]), l["kritd"]
    if (l["p1"] < 90).any():
        g["nat"] = (np.where(l["p1"] < 90, l["p1"] * c, l["p1"]), l["p2"] * c, l["kritw"])
    return g


WEER = ("tn", "tx", "t", "zonneduur", "straling", "damp", "wind")         # extra kolommen in mete_svat.inp en mete_grid.inp voor Penman-Monteith


def gewas_penman(m, dag, jaar, g):
    """Mogelijke verdamping van een dag volgens Penman-Monteith erbij, voor de landgebruiken met een albedo. dag = 0 op 1 januari."""
    p, l, f = m["penman"], m["luse"], m["fact"]
    w = dict({k: p[k] for k in ("breedte", "hoogte", "meethoogte")}, **weer_penman(m, jaar, dag))
    e = {k: np.where(p["waar"], l[k], 0.) for k in ("albedo", "rsc", "rsw", "rsoil", "kdif", "kdir")}
    e.update(lai=g["lai"], hoogte=f["ch"][m["vg"], dag + 1], co2=f["co2"][m["vg"], dag + 1])
    bedekt, *mogelijk = PM.verdamping(dag, w, e, float(m["para"].get("rcsoil", .15)))
    g["cover"] = np.where(p["waar"], bedekt, g["cover"])
    g["pm"] = [p["waar"]] + mogelijk
    return g


def weer_penman(m, jaar, dag):
    """Temperatuur, zonneduur, straling, dampdruk en wind van een dag, per kolom."""
    a = np.searchsorted(m["weer"]["tijd"], jaar * 1000 + dag + 1e-6, side="right") - 1
    if "P" in m["weer"]:
        w = {k: m["weer"][k][a][m["station_nr"]] for k in WEER}
    else:
        w = {k: raster_van(m, a, 3 + j) for j, k in enumerate(WEER)}
    w = {k: np.where(v <= -999, np.nan, v) for k, v in w.items()}
    mist = [k for k in WEER if k != "zonneduur" and np.isnan(w[k]).any()]
    if mist:
        raise ValueError(f"Penman-Monteith: op dag {dag} van {jaar} ontbreekt in het weer: {', '.join(mist)}")
    return w


def lees_weer(m, pad):
    if pad("mete_svat.inp"):
        v = velden(pad("mete_svat.inp"), {"td": (1, 15, None), "jaar": (16, 20, None), "P": (21, 30, 0.), "E": (31, 40, 0.), "station": (41, 50, 1)} | ({k: (51 + 10 * j, 60 + 10 * j, GEEN) for j, k in enumerate(WEER)} if m["penman"] else {}))
        stations = np.unique(v["station"]).astype(int)
        tijd = v["jaar"] * 1000 + v["td"]
        t = np.unique(tijd)
        P, E = np.full((len(t), len(stations)), np.nan), np.full((len(t), len(stations)), np.nan)
        rij, kol = np.searchsorted(t, tijd), np.searchsorted(stations, v["station"])
        P[rij, kol], E[rij, kol] = v["P"], v["E"]
        m["weer"] = {"tijd": t, "P": P, "E": E}
        for k in WEER if m["penman"] else ():
            m["weer"][k] = np.full(P.shape, np.nan)
            m["weer"][k][rij, kol] = v[k]
        m["station_nr"] = np.searchsorted(stations, m["station"])
        if (m["station_nr"] >= len(stations)).any() or (stations[m["station_nr"]] != m["station"]).any():
            raise ValueError("area_svat.inp gebruikt een weerstation dat niet in mete_svat.inp staat")
        return
    regels = []
    for r in open(pad("mete_grid.inp"), encoding="latin-1"):
        v = [a or b for a, b in re.findall(r'"([^"]*)"|([^\s,]+)', r)]
        if len(v) >= 4:
            regels.append((int(float(v[1])) * 1000 + float(v[0]), *v[2:11], *["NoValue"] * (11 - len(v))))
    m["weer"] = {"tijd": np.array([r[0] for r in regels]), "bestand": regels, "bewaar": {}}
    for naam, f in (("rijP", "svat2precgrid.inp"), ("rijE", "svat2etrefgrid.inp")):
        v = velden(pad(f), {"svat": (1, 10, None), "rij": (11, 20, None), "kol": (21, 30, None)})
        m[naam] = np.zeros((2, m["n"]), int)
        m[naam][:, v["svat"].astype(int) - 1] = v["rij"] - 1, v["kol"] - 1


def lees_raster(pad):
    """Raster uit een .asc of .idf (iMOD), als rijen van noord naar zuid."""
    if pad.lower().endswith(".idf"):
        r = np.fromfile(pad, "<f4")
        k = r[:3].view("<i4")
        if k[0] != 1271 or r[10:11].view("u1")[0]:
            raise ValueError(f"{pad}: alleen gewone IDF-bestanden met vaste celgrootte")
        extra = 13 + (2 if r[10:11].view("u1")[1] else 0)
        return r[extra - 0:extra + k[1] * k[2]].reshape(k[2], k[1]).astype(float)
    with open(pad) as f:
        kop = 0
        kol = rij = 0
        while True:
            plek = f.tell()
            w = f.readline().split()
            if not w or not w[0][0].isalpha():
                f.seek(plek)
                break
            kol, rij = int(w[1]) if w[0].lower() == "ncols" else kol, int(w[1]) if w[0].lower() == "nrows" else rij
        return np.array(f.read().split(), float).reshape(rij, kol)


def raster_van(m, regel, welke):
    """Waarde per kolom uit een regel van mete_grid.inp: een bestand, een vast getal of == (zelfde als de vorige)."""
    w = m["weer"]
    while w["bestand"][regel][welke] == "==":
        regel -= 1
    naam = w["bestand"][regel][welke]
    if naam.lower() == "novalue":
        return np.full(m["n"], np.nan)
    if (naam, welke) in w["bewaar"]:
        return w["bewaar"][naam, welke]
    try:
        v = np.full(m["n"], float(naam))
    except ValueError:
        v = lees_raster(vertaal(m, naam))[tuple(m["rijP" if welke == 1 else "rijE"])]
    if len(w["bewaar"]) > 60:
        w["bewaar"].clear()
    w["bewaar"][naam, welke] = v
    return v


def weer(m, jaar, dag):
    """Regen en referentieverdamping voor de dag die begint op tijdstip dag (0 = 1 januari 0:00). Een rij per kolom in mm per dag,
    of bij weer binnen de dag een extra as met mm per rekenstap."""
    t, st = m["weer"]["tijd"], m["stappen"]
    begin = jaar * 1000 + dag
    grens = begin + np.arange(st + 1) / st
    a = np.searchsorted(t, begin + 1e-6, side="right") - 1
    if a < 0:
        raise ValueError(f"Geen weer voor dag {dag} van {jaar}")
    b = np.searchsorted(t, begin + 1 - 1e-6, side="left")              # regels a t/m b - 1 vallen in deze dag

    def waarde(regel):
        if "P" in m["weer"]:
            return m["weer"]["P"][regel][m["station_nr"]] * m["fP"], m["weer"]["E"][regel][m["station_nr"]] * m["fE"]
        return raster_van(m, regel, 1) * m["fP"], raster_van(m, regel, 2) * m["fE"]
    if b - a <= 1:
        return waarde(a)
    P, E = np.zeros((st, m["n"])), np.zeros((st, m["n"]))
    for r in range(a, b):                                             # elke waarde geldt tot de volgende
        van, tot = max(t[r], begin), t[r + 1] if r + 1 < b else begin + 1
        deel = np.clip(np.minimum(grens[1:], tot) - np.maximum(grens[:-1], van), 0., None)[:, None]
        p, e = waarde(r)
        P += deel * p
        E += deel * e
    return P, E
