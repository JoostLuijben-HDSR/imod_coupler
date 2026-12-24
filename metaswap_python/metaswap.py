"""Vervanger van MetaSWAP.dll in Python: leest dezelfde invoer en heeft dezelfde functies voor de koppeling met MODFLOW 6.

Los te gebruiken:
    m = MetaSwap("map met de invoer")
    m.initialize()
    m.get_head_ptr()[:] = standen (m NAP, een per regel van mod2svat.inp)
    m.prepare_time_step(1.); m.solve(); ... ; m.finalize_time_step()
In iMOD Coupler: zet bij [driver.kernels.metaswap] dll = "metaswap.py", zie README.md.
"""
import csv
import datetime
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import invoer as I
import snel as S

KLAAR, LAATSTE = 5e-5, 15       # kolom is klaar als de waterbalans binnen 0,05 mm klopt; na zoveel rondes verandert er niets meer
POSTEN = ("P", "Eic", "Epd", "Ebs", "Tact", "Tpot", "qrun", "Psgw", "qinf", "aanvulling")
TOESTAND = ("h", "plas", "op", "fout", "blad", "ep", "ea", "s", "p", "nr", "gewas", "wacht", "tegoed")


class MetaSwap:
    def __init__(self, lib_path=None, lib_dependency=None, working_directory=None, timing=False, db=None, deel_oppervlaktewater=0.):
        """Zelfde volgorde als bij de echte dll. lib_path mag ook meteen de map met invoer zijn."""
        self.working_directory = _map(working_directory or lib_path)
        self.db, self.deel_opp, self.duur = db, deel_oppervlaktewater, 0.

    def initialize(self, config_file=""):
        m = self.model = I.lees_model(str(self.working_directory), self.db)
        k = len(m["koppel_svat"])
        self.stand, self.volume, self.berging = np.zeros(k), np.zeros(k), np.zeros(k)
        self.freatisch = np.flatnonzero(m["koppel_laag"] == 1)
        self.svat = m["koppel_svat"][self.freatisch]
        if len(self.svat) != m["n"] or len(np.unique(self.svat)) != m["n"]:
            raise ValueError("mod2svat.inp: elke svat moet precies een keer aan laag 1 gekoppeld zijn")
        b = m["beregening"]
        if b:                                                          # regels van mod2svat voor de putten in diepere lagen
            regel = {(s, l): i for i, (s, l) in enumerate(zip(m["koppel_svat"].tolist(), m["koppel_laag"].tolist()))}
            diep = np.flatnonzero((b["laag"] > 1) & (b["grond"] > 0))
            self.put = diep, np.array([regel[b["van"][j], b["laag"][j]] for j in diep], int)
        td, jaar = m["start"]
        self.datum = datetime.date(jaar, 1, 1) + datetime.timedelta(days=int(td))
        self.t, self.totaal, self.dagen = None, {p: np.zeros(m["n"]) for p in POSTEN}, []
        self.kies = lees_keuze(m)
        self.per_svat = []

    def begin(self):
        m, h = self.model, self.hoogte()
        dag = self.datum.timetuple().tm_yday
        x = m["begin_pf"]
        self.t = S.klaar(m["tabellen"], I.tabel_van_dag(m, dag), x, h, max(5., -h.min()))
        self.t["plas"][:] = np.minimum(np.maximum(h, 0.), m["micro"]) * 1000      # staat het water boven maaiveld, dan begint de plas vol tot de drempel

    def hoogte(self):
        h = np.empty(self.model["n"])
        h[self.svat] = self.stand[self.freatisch]
        return h - self.model["mv"]

    def prepare_time_step(self, dt=1.):
        klok = time.perf_counter()
        if abs(dt - 1) > 1e-6:
            raise NotImplementedError("De Python-versie rekent met tijdstappen van een dag")
        if self.t is None:
            self.begin()
        m, t, n = self.model, self.t, self.model["n"]
        dag = self.datum.timetuple().tm_yday
        regen, etref = I.weer(m, self.datum.year, dag - 1)
        gift, uit_kolom, b = 0., 0., m["beregening"]
        self.volume[:] = 0.
        S.wortels(t, I.tabel_van_dag(m, dag))
        grond = np.zeros(n)
        if b:
            uit_grond, uit_opp, vraag = S.beregen(t, b, dag - 1, self.deel_opp)
            grond[b["kol"]] = uit_grond
            gift, uit_kolom = np.zeros(n), np.zeros(n)
            gift[b["kol"]] = (uit_grond + uit_opp) * (1 - b["frev"])
            m3 = uit_grond * m["opp"][b["kol"]] / 1000
            f = b["laag"] == 1
            np.add.at(uit_kolom, b["van"][f], m3[f] / m["opp"][b["van"][f]] * 1000)
            np.add.at(self.volume, self.put[1], -m3[self.put[0]])
        f = self.flux = S.voor(t, I.gewas_van_dag(m, dag), regen, etref, m["qinfmax"], m["micro"], m["crun"], m["stappen"], gift, uit_kolom)
        self.volume[self.freatisch] = (t["rest"] * m["opp"])[self.svat]
        f["P"], f["Psgw"], f["aanvulling"] = regen if np.ndim(regen) == 1 else regen.sum(0), grond, t["rest"] * 1000
        self.ronde, self.sc = 0, None
        self.duur += time.perf_counter() - klok

    def prepare_solve(self, component_id=0):
        pass

    def solve(self, component_id=0):
        """Bergingscoefficient bij de nieuwste stand. Kolommen die klaar zijn houden hun waarde, zodat MODFLOW tot rust komt."""
        klok = time.perf_counter()
        self.ronde += 1
        if self.ronde <= LAATSTE:
            h = self.hoogte()
            S.dieper(self.t, -h.min())
            sc = S.berging(self.t, h)
            if self.ronde > 1:
                sc = self.zoek(sc, abs(h - self.t["h"]))
            self.sc = sc
            self.berging[self.freatisch] = (sc * self.model["opp"])[self.svat]
        self.duur += time.perf_counter() - klok
        return True

    def zoek(self, nieuw, dh):
        """Volgende waarde voor de bergingscoefficient. x is wat MODFLOW net gebruikte, f het verschil met wat er bij de nieuwe stand hoort.
        Net onder maaiveld past er bijna niets meer bij en erboven juist veel; daarom wordt het antwoord ingesloten tussen onder en boven."""
        x, f, eerste = self.sc, nieuw - self.sc, self.ronde == 2
        if eerste:
            self.onder, self.boven = np.zeros(len(x)), np.full(len(x), np.inf)
        self.onder, self.boven = np.where(f > 0, np.maximum(self.onder, x), self.onder), np.where(f < 0, np.minimum(self.boven, x), self.boven)
        mis = self.onder >= self.boven                                 # buurkolommen veranderden ook: opnieuw insluiten
        self.onder, self.boven = np.where(mis, 0., self.onder), np.where(mis, np.inf, self.boven)
        y = nieuw
        if not eerste:
            vx, vf = self.vorige
            noemer = f - vf
            y = np.where(abs(noemer) > 1e-12, x - f * (x - vx) / np.where(abs(noemer) > 1e-12, noemer, 1.), nieuw)
        buiten = (y <= self.onder) | (y >= self.boven)
        midden = np.where(np.isfinite(self.boven), (self.onder + np.minimum(self.boven, 1e3)) / 2, nieuw)
        y = np.where(buiten, midden, y)
        self.vorige = x, f
        klaar = (abs(f) * dh < KLAAR) & (self.ronde > self.model["dempen"])      # iterur1 uit para_sim.inp
        return np.where(klaar, x, y)

    def finalize_solve(self, component_id=0):
        pass

    def finalize_time_step(self):
        klok = time.perf_counter()
        h, t, m = self.hoogte(), self.t, self.model
        S.dieper(t, -h.min())
        S.na(t, h, self.sc)
        for p in POSTEN:
            self.totaal[p] += self.flux[p]
        a = m["opp"] / m["opp"].sum()
        self.dagen.append([self.datum.isoformat()] + [float(self.flux[p] @ a) for p in POSTEN] + [float(h @ a)])
        if len(self.kies):
            k = self.kies
            self.per_svat.append(np.stack([self.flux[p][k] for p in POSTEN] + [h[k], t["s"][0, k] * 1000, t["p"][0, k], t["zr"][k]]))
        self.datum += datetime.timedelta(days=1)
        self.duur += time.perf_counter() - klok

    def finalize(self):
        """Schrijft de resultaten naar de map msw_python naast de invoer."""
        map_ = os.path.join(self.working_directory, "msw_python")
        os.makedirs(map_, exist_ok=True)
        with open(os.path.join(map_, "gebied_per_dag.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["datum"] + [f"{p} (mm)" for p in POSTEN] + ["grondwaterstand (m tov maaiveld)"])
            w.writerows([[r[0]] + [f"{v:.4f}" for v in r[1:]] for r in self.dagen])
        if self.per_svat:
            a = np.array(self.per_svat)
            for j, s in enumerate(self.kies):
                with open(os.path.join(map_, f"svat_{s + 1:08d}.csv"), "w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["datum"] + [f"{p} (mm)" for p in POSTEN] + ["grondwaterstand (m tov maaiveld)", "voorraad wortelzone (mm)", "druk wortelzone (m)", "worteldiepte (m)"])
                    w.writerows([[self.dagen[d][0]] + [f"{v:.4f}" for v in a[d, :, j]] for d in range(len(a))])
        np.savez(os.path.join(map_, "totaal.npz"), dagen=len(self.dagen), **self.totaal)
        if self.t is not None:
            self.bewaar(os.path.join(map_, "eindtoestand.npz"))

    def bewaar(self, pad):
        np.savez(pad, datum=self.datum.isoformat(), **{k: self.t[k] for k in TOESTAND if k in self.t})

    def herstel(self, pad):
        """Verdergaan met een eerder bewaarde toestand. Aanroepen na initialize en voor de eerste dag."""
        z = np.load(pad)
        m = self.model
        self.datum = datetime.date.fromisoformat(str(z["datum"]))
        self.t = S.klaar(m["tabellen"], z["nr"], 2., z["h"], S.ONDER[z["s"].shape[0] - 3])
        for k in TOESTAND:
            if k in z:
                self.t[k] = z[k].copy()
        S.tabel_keuze(self.t, z["nr"].copy())
        self.stand[self.freatisch] = (z["h"] + m["mv"])[self.svat]

    def get_version(self):
        return "Python-versie van MetaSWAP, eigen nabouw (geen product van Deltares)"

    def get_head_ptr(self):
        return self.stand

    def get_volume_ptr(self):
        return self.volume

    def get_storage_ptr(self):
        return self.berging

    def get_svat_area_ptr(self):
        return self.model["opp"]

    def report_timing_totals(self):
        return self.duur


def _map(p):
    from pathlib import Path
    p = Path(p)
    return (p if p.is_dir() else p.parent).resolve()


def lees_keuze(m, hoogstens=500):
    """Svats waarvoor een eigen csv gewenst is (sel_svat_csv.inp)."""
    f = I.bestand(m["map"], "sel_svat_csv.inp")
    if not f or not os.path.getsize(f):
        return np.zeros(0, int)
    k = np.array(open(f).read().split(), int) - 1
    return k[k < m["n"]][:hoogstens]


def naar_raster(m, waarde):
    """Waarde per svat naar een raster (rij, kolom uit idf_svat.inp), gemiddeld naar oppervlakte."""
    v = I.velden(I.bestand(m["map"], "idf_svat.inp"), {"svat": (1, 10, None), "rij": (11, 20, None), "kol": (21, 30, None)})
    k, r, c = v["svat"].astype(int) - 1, v["rij"].astype(int) - 1, v["kol"].astype(int) - 1
    som, opp = np.zeros((r.max() + 1, c.max() + 1)), np.zeros((r.max() + 1, c.max() + 1))
    np.add.at(som, (r, c), waarde[k] * m["opp"][k])
    np.add.at(opp, (r, c), m["opp"][k])
    return np.where(opp > 0, som / np.maximum(opp, 1e-30), np.nan)
