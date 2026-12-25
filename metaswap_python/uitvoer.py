"""Schrijft rasters (IDF) zoals MetaSWAP dat doet: per periode uit tiop_sim.inp, voor de namen die in sel_key_svat_per.inp aan staan.

Fluxen zijn de som over de periode in m, standen en voorraden gelden aan het eind. Meer kolommen in een cel: gemiddelde naar oppervlakte.
"""
import datetime
import os

import numpy as np

import invoer as I

FLUX = {"Pm": ("P", 1), "Psgw": ("Psgw", 1), "Pssw": ("Pssw", 1), "Esp": ("Esp", -1), "Eic": ("Eic", -1), "Epd": ("Epd", -1), "Ebs": ("Ebs", -1), "Tact": ("Tact", -1), "qrun": ("qrun", -1),
        "qinf": ("qinf", 1), "qsim": ("aanvulling", 1), "qmodf": ("qmodf", 1), "ETref": ("ETref", -1), "Tpot": ("Tpot", -1), "Ebspot": ("Ebspot", -1), "ETact": ("ETact", -1),
        "decStot": ("decStot", 1), "qdr": ("nul", 1), "qspgw": ("nul", 1)}        # afvoer via sloten zit niet in MetaSWAP zelf als er geen eigen oppervlaktewater is
STAND = ("Hgw", "S01", "Ssdtot", "sc1", "dprztb")
BALANS = ("Pm", "Psgw", "Pssw", "qrun", "ETact", "qmodf", "qdr", "qspgw", "decStot")                # deze heten bdg..., de rest msw_...


def begin(m):
    """Zoekt uit wat er geschreven moet worden. Geeft None als rasters uit staan (idf_per in para_sim.inp)."""
    p, pad = m["para"], lambda naam: I.bestand(m["map"], naam)
    if int(float(p.get("idf_per", 0))) != 1 or not pad("idf_svat.inp") or "idf_ncol" not in p:
        return None
    namen = [r.split() for r in open(pad("sel_key_svat_per.inp"))] if pad("sel_key_svat_per.inp") else [(k, "1") for k in BALANS]
    aan = [r[0] for r in namen if len(r) > 1 and r[1] == "1"]
    kol, rij = int(float(p["idf_ncol"])), int(float(p["idf_nrow"]))
    v = I.velden(pad("idf_svat.inp"), {"svat": (1, 10, None), "rij": (11, 20, None), "kol": (21, 30, None)})
    vak = [float(p[k]) for k in ("idf_xmin", "idf_ymin", "idf_dx", "idf_dy")]
    r, k = v["rij"].astype(int) - 1, v["kol"].astype(int) - 1
    vak[0], vak[1] = vak[0] + k.min() * vak[2], vak[1] + (rij - 1 - r.max()) * vak[3]      # alleen het deel met kolommen, zoals de dll doet
    rij, kol, r, k = r.max() - r.min() + 1, k.max() - k.min() + 1, r - r.min(), k - k.min()
    cel = np.zeros(m["n"], int)
    cel[v["svat"].astype(int) - 1] = r * kol + k
    grenzen = set()
    if pad("tiop_sim.inp"):
        t = I.velden(pad("tiop_sim.inp"), {"td": (1, 15, None), "jaar": (16, 21, None)})
        grenzen = {datetime.date(int(j), 1, 1) + datetime.timedelta(days=int(d)) for d, j in zip(t["td"], t["jaar"])}
    u = {"namen": [k for k in aan if k in FLUX or k in STAND], "gemist": [k for k in aan if k not in FLUX and k not in STAND], "cel": cel, "vorm": (rij, kol), "grenzen": grenzen,
         "opp": np.bincount(cel, m["opp"], rij * kol), "gewicht": m["opp"], "map": m["map"], "nodata": float(p.get("idf_nodata", -9999.)),
         "vak": vak}
    u["som"] = {k: np.zeros(m["n"]) for k in u["namen"] if k in FLUX}
    for k in u["namen"]:
        os.makedirs(os.path.join(m["map"], mapnaam(k)), exist_ok=True)
        schrijf(u, os.path.join(m["map"], mapnaam(k), "area_L1.IDF"), u["opp"])
    return u


def mapnaam(k):
    return ("bdg" if k in BALANS else "msw_") + k


def dag(u, datum, flux, stand):
    """Telt een dag op en schrijft de rasters als morgen een nieuwe periode begint. stand(naam) geeft een stand of voorraad per kolom."""
    for k, som in u["som"].items():
        naam, teken = FLUX[k]
        som += teken * flux[naam] / 1000
    if u["grenzen"] and datum + datetime.timedelta(days=1) not in u["grenzen"]:
        return
    for k in u["namen"]:
        w = u["som"][k] if k in FLUX else stand(k)
        r = np.bincount(u["cel"], w * u["gewicht"], len(u["opp"])) / np.where(u["opp"] > 0, u["opp"], 1.)
        schrijf(u, os.path.join(u["map"], mapnaam(k), f"{mapnaam(k)}_{datum:%Y%m%d}_L1.IDF"), np.where(u["opp"] > 0, r, u["nodata"]))
        if k in FLUX:
            u["som"][k][:] = 0.


def schrijf(u, pad, waarde):
    rij, kol = u["vorm"]
    x, y, dx, dy = u["vak"]
    w = waarde.astype("<f4")
    goed = w[w != np.float32(u["nodata"])]
    with open(pad, "wb") as f:
        np.array([1271, kol, rij], "<i4").tofile(f)
        np.array([x, x + kol * dx, y, y + rij * dy, goed.min(initial=np.inf), goed.max(initial=-np.inf), u["nodata"]], "<f4").tofile(f)
        np.array([0], "<i4").tofile(f)
        np.array([dx, dy], "<f4").tofile(f)
        w.tofile(f)
