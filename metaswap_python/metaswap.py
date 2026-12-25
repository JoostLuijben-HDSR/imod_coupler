"""Vervanger van MetaSWAP.dll in Python: leest dezelfde invoer en heeft dezelfde functies voor de koppeling met MODFLOW 6.

Los te gebruiken:
    m = MetaSwap("map met de invoer")
    m.initialize()
    m.get_head_ptr()[:] = standen (m NAP, een per regel van mod2svat.inp)
    m.prepare_time_step(1.); m.solve(); ... ; m.finalize_time_step()
In iMOD Coupler: zet bij [driver.kernels.metaswap] dll = "metaswap.py", zie LEESMIJ.md.
"""
import atexit
import csv
import datetime
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import invoer as I
import snel as S
import uitvoer as U

KLAAR, LAATSTE = 5e-5, 25       # kolom is klaar als de waterbalans binnen 0,05 mm klopt; na zoveel rondes verandert er niets meer
POSTEN = ("P", "Eic", "Epd", "Ebs", "Tact", "Tpot", "qrun", "Psgw", "Pssw", "qinf", "aanvulling")
TOESTAND = ("h", "plas", "op", "fout", "blad", "ep", "ea", "s", "p", "nr", "gewas", "wacht", "tegoed", "qmodf")


class MetaSwap:
    def __init__(self, lib_path=None, lib_dependency=None, working_directory=None, timing=False, db=None, deel_oppervlaktewater=0.):
        """Zelfde volgorde als bij de echte dll. lib_path mag ook meteen de map met invoer zijn."""
        self.working_directory = _map(working_directory or lib_path)
        self.db, self.deel_opp, self.duur = db, deel_oppervlaktewater, 0.
        self.opp = None                                                # wordt gevuld als er een model voor het oppervlaktewater is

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
        self.per_svat, self.niet_rond = [], [0, 0., ""]               # keren dat een kolom niet rond kwam, de grootste fout (mm) en de dag
        self.rasters = U.begin(m)
        self.af = False
        atexit.register(self.finalize)                                 # iMOD Coupler roept finalize met Ribasim erbij niet aan

    def begin(self):
        m, h = self.model, self.hoogte()
        dag = self.datum.timetuple().tm_yday
        x = m["begin_pf"]
        self.t = S.klaar(m["tabellen"], I.tabel_van_dag(m, dag), x, h, max(5., -h.min()), m["leem"])
        self.t["plas"][:] = np.minimum(np.maximum(h, 0.), m["micro"]) * 1000      # staat het water boven maaiveld, dan begint de plas vol tot de drempel
        if self.opp:                                                              # met oppervlaktewater begint ook de rest van de plas vol
            self.t["op"][:] = np.maximum(h, 0.) * 1000
            self.t["plas"][:] = np.where(h > 0, h + m["micro"], 0.) * 1000

    def hoogte(self):
        h = np.empty(self.model["n"])
        h[self.svat] = self.stand[self.freatisch]
        return h - self.model["mv"]

    def initialize_surface_water_component(self):
        """Er is een model voor het oppervlaktewater (Ribasim): afvoer van het land en sproeiwater gaan per rekenstap heen en weer."""
        n = self.model["n"]
        self.opp = {"af": np.zeros(n), "sproei": np.zeros(n)}           # mm per rekenstap
        self.naar_opp, self.terug_opp = np.zeros(n), np.zeros(n)        # m3 per rekenstap
        self.sproeivraag, self.sproeiwater = np.zeros(n), np.zeros(n)   # m3 per rekenstap, vraag aan het oppervlaktewater is negatief
        self.niveau_2d = np.zeros(n)

    @property
    def delt_sw(self):
        return 1. / self.model["stappen"]

    def prepare_time_step(self, dt=1.):
        if self.opp:                                                   # zonder antwoord van het andere model: afvoer mag weg, sproeiwater is er niet
            self.prepare_time_step_noSW(dt)
            for i in range(1, self.model["stappen"] + 1):
                self.prepare_surface_water_time_step(i)
                self.sproeiwater[:] = 0.
                self.finish_surface_water_time_step(i)
            return
        klok = time.perf_counter()
        self.nieuwe_dag(dt)
        self.volgende()
        self.klaarzetten()
        self.duur += time.perf_counter() - klok

    def prepare_time_step_noSW(self, dt=1.):
        klok = time.perf_counter()
        self.nieuwe_dag(dt)
        self.duur += time.perf_counter() - klok

    def prepare_surface_water_time_step(self, i):
        klok = time.perf_counter()
        m, b = self.model, self.model["beregening"]
        self.volgende()
        self.naar_opp[:] = self.opp["af"] * m["opp"] / 1000
        self.sproeivraag[:] = 0.
        if b:
            self.vraag = S.sproeivraag(self.t, b, "opp", self.delt_sw)
            self.sproeivraag[b["kol"]] = -self.vraag * m["opp"][b["kol"]] / 1000
        self.duur += time.perf_counter() - klok

    def finish_surface_water_time_step(self, i):
        klok = time.perf_counter()
        m, b = self.model, self.model["beregening"]
        self.terug_opp[:] = self.naar_opp
        if b:
            k = b["kol"]
            gift = np.clip(-self.sproeiwater[k] / m["opp"][k] * 1000, 0., self.vraag)
            self.t["tegoed"] = self.t["tegoed"] - gift
            self.opp["sproei"][k] = gift * (1 - b["frev"])
            self.uit_opp[k] += gift
        self.volgende()
        if i == m["stappen"]:
            self.klaarzetten()
        self.duur += time.perf_counter() - klok

    def nieuwe_dag(self, dt):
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
        self.uit_grond, self.uit_opp = np.zeros(n), np.zeros(n)
        if b:
            S.beurt(t, b, dag - 1)
            uit_grond = S.sproeivraag(t, b, "grond")
            uit_opp = 0. if self.opp else S.sproeivraag(t, b, "opp") * self.deel_opp
            t["tegoed"] = t["tegoed"] - uit_grond - uit_opp
            self.uit_grond[b["kol"]], self.uit_opp[b["kol"]] = uit_grond, uit_opp
            gift, uit_kolom = np.zeros(n), np.zeros(n)
            gift[b["kol"]] = (uit_grond + uit_opp) * (1 - b["frev"])
            m3 = uit_grond * m["opp"][b["kol"]] / 1000
            f = b["laag"] == 1
            np.add.at(uit_kolom, b["van"][f], m3[f] / m["opp"][b["van"][f]] * 1000)
            np.add.at(self.volume, self.put[1], -m3[self.put[0]])
        gewas = I.gewas_van_dag(m, dag)
        if m["penman"]:
            I.gewas_penman(m, dag - 1, self.datum.year, gewas)
        self.etref = etref if np.ndim(etref) == 1 else etref.sum(0)
        self.verlies = np.zeros(n)                                     # sproeiwater dat verdampt voor het op het gewas komt
        self.regen = regen if np.ndim(regen) == 1 else regen.sum(0)
        self.flux, self.volgende = S.dag(t, gewas, regen, etref, m["qinfmax"], m["micro"], m["crun"], m["stappen"], gift, uit_kolom, self.opp)

    def klaarzetten(self):
        """De dag is doorgerekend, nu kan het grondwater."""
        m, t, f = self.model, self.t, self.flux
        self.volume[self.freatisch] = (t["rest"] * m["opp"])[self.svat]
        f["P"], f["Psgw"], f["Pssw"], f["aanvulling"] = self.regen, self.uit_grond, self.uit_opp, t["rest"] * 1000
        if m["beregening"]:
            k = m["beregening"]["kol"]
            self.verlies[k] = (self.uit_grond + self.uit_opp)[k] * m["beregening"]["frev"]
        f["ETref"], f["Esp"] = self.etref, self.verlies
        f["ETact"] = f["Eic"] + f["Epd"] + f["Ebs"] + f["Tact"] + f["Esp"]
        self.ronde, self.sc = 0, None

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
            self.breed = np.full((2, len(x)), np.inf)                  # hoe ver onder en boven uit elkaar lagen, een en twee rondes terug
            self.beste = np.full(len(x), np.inf), x                    # kleinste fout tot nu toe en de waarde die daarbij hoort
        self.onder, self.boven = np.where(f > 0, np.maximum(self.onder, x), self.onder), np.where(f < 0, np.minimum(self.boven, x), self.boven)
        fout = abs(f) * dh
        # buurkolommen veranderden ook, dus het antwoord ligt niet meer tussen onder en boven: opnieuw insluiten
        mis = (self.onder >= self.boven) | ((self.boven - self.onder < 1e-3 * x) & (fout > KLAAR))
        self.onder, self.boven = np.where(mis, np.where(f > 0, x, 0.), self.onder), np.where(mis, np.where(f < 0, x, np.inf), self.boven)
        self.breed[:, mis] = np.inf
        beter = fout <= self.beste[0] * 1.5                            # een oude waarde telt steeds minder, want de buren veranderen ook
        self.beste = np.where(beter, fout, self.beste[0] * 1.5), np.where(beter, x, self.beste[1])
        y = nieuw
        if not eerste:
            vx, vf = self.vorige
            noemer = f - vf
            y = np.where(abs(noemer) > 1e-12, x - f * (x - vx) / np.where(abs(noemer) > 1e-12, noemer, 1.), nieuw)
        breed = self.boven - self.onder
        traag = np.isfinite(self.breed[1]) & (breed > self.breed[1] / 2)      # te weinig opgeschoten: dan gewoon halveren
        self.breed = np.stack([breed, self.breed[0]])
        buiten = (y <= self.onder) | (y >= self.boven) | traag
        midden = np.where(np.isfinite(self.boven), (self.onder + np.minimum(self.boven, 1e3)) / 2, nieuw)
        y = np.where(buiten, midden, y)
        self.vorige = x, f
        klaar = (fout < KLAAR) & (self.ronde > self.model["dempen"])      # iterur1 uit para_sim.inp
        return np.where(klaar, x, y if self.ronde < LAATSTE else self.beste[1])

    def finalize_solve(self, component_id=0):
        pass

    def finalize_time_step(self):
        klok = time.perf_counter()
        h, t, m = self.hoogte(), self.t, self.model
        S.dieper(t, -h.min())
        S.na(t, h, self.sc, bool(self.opp))
        f = self.flux
        f["qmodf"], f["nul"] = t["qmodf"] * 1000, np.zeros(m["n"])
        f["decStot"] = f["ETact"] + f["qrun"] - f["P"] - f["Psgw"] - f["Pssw"] - f["qmodf"]      # afname van het water in de kolom
        fout = abs(t["fout"]) * 1000
        if fout.max() > 1:
            aantal, grootste, dag = self.niet_rond
            self.niet_rond = [aantal + int((fout > 1).sum())] + ([fout.max(), self.datum.isoformat()] if fout.max() > grootste else [grootste, dag])
        if self.rasters:
            U.dag(self.rasters, self.datum, self.flux, self.toestand)
        for p in POSTEN:
            self.totaal[p] += self.flux[p]
        a = m["opp"] / m["opp"].sum()
        self.dagen.append([self.datum.isoformat()] + [float(self.flux[p] @ a) for p in POSTEN] + [float(h @ a)])
        if len(self.kies):
            k = self.kies
            self.per_svat.append(np.stack([self.flux[p][k] for p in POSTEN] + [h[k], t["s"][0, k] * 1000, t["p"][0, k], t["zr"][k]]))
        self.datum += datetime.timedelta(days=1)
        self.duur += time.perf_counter() - klok

    def toestand(self, naam):
        """Stand of voorraad per kolom aan het eind van de dag, met de namen van MetaSWAP."""
        t = self.t
        if naam == "Hgw":
            return self.hoogte() + self.model["mv"]
        if naam == "Ssdtot":
            nul = np.zeros(self.model["n"])
            return np.maximum(S.punt2(t["S"][0], t["basis"], nul, 0, None) - t["s"].sum(0), 0.)
        return {"S01": t["s"][0], "sc1": self.sc, "dprztb": t["zr"]}[naam]

    def finalize(self):
        """Schrijft de resultaten naar de map msw_python naast de invoer."""
        if self.af:
            return
        self.af = True
        if self.niet_rond[0]:
            print("Let op: %d keer kwam een kolom niet rond met MODFLOW (meer dan 1 mm, dat telt een dag later mee). Grootste: %.1f mm op %s. "
                  "Zet OUTER_MAXIMUM hoger of OUTER_DVCLOSE lager." % tuple(self.niet_rond), flush=True)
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
            self.t["pool"].shutdown()
            self.bewaar(os.path.join(map_, "eindtoestand.npz"))

    def bewaar(self, pad):
        np.savez(pad, datum=self.datum.isoformat(), **{k: self.t[k] for k in TOESTAND if k in self.t})

    def herstel(self, pad):
        """Verdergaan met een eerder bewaarde toestand. Aanroepen na initialize en voor de eerste dag."""
        z = np.load(pad)
        m = self.model
        self.datum = datetime.date.fromisoformat(str(z["datum"]))
        self.t = S.klaar(m["tabellen"], z["nr"], 2., z["h"], S.ONDER[z["s"].shape[0] - 3], m["leem"])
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

    def get_surfacewater_sprinking_demand_ptr(self):
        return self.sproeivraag

    def get_surfacewater_sprinking_realised_ptr(self):
        return self.sproeiwater

    def get_surfacewater_ponding_allocation_ptr(self):
        return self.naar_opp

    def get_surfacewater_ponding_realised_ptr(self):
        return self.terug_opp

    def get_ponding_level_2d_ptr(self):
        return self.niveau_2d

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
