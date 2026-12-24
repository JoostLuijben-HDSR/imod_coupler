"""Verdamping volgens Penman-Monteith (evapotranspiration_mdl = 3), met de formules uit het openbare SWAP-rapport
(WEnR-rapport 2780, hoofdstuk 3 en bijlage 1) en vergeleken met de uitkomsten van MetaSWAP.dll.

Alles is een getal of een reeks per kolom. Energie in kJ/m2/dag, temperatuur in graden, dampdruk in kPa, verdamping in mm/dag.
"""
import numpy as np

GRAS, KAAL = .12, .001              # gewashoogte (m) van het gras bij het weerstation, en van kale grond
PLAS = .08                          # weerkaatsing van water


def damp(t):
    """Verzadigde dampdruk (kPa) bij temperatuur t."""
    return .611 * np.exp(17.27 * t / (t + 237.3))


def zon(breedte, dag):
    """Zonnestraling boven de dampkring (kJ/m2/dag). dag = 0 op 1 januari."""
    b = np.radians(breedte)
    d = -np.arcsin(np.sin(np.radians(23.45)) * np.cos(2 * np.pi * (dag + 10) / 365))
    u, v = np.sin(b) * np.sin(d), np.cos(b) * np.cos(d)
    w = np.arccos(np.clip(-u / v, -1., 1.))
    return 1370 * 86.4 / np.pi * (1 + .033 * np.cos(2 * np.pi * dag / 365)) * (w * u + v * np.sin(w))


def ruw(hoogte):
    """Verplaatsing en ruwheid (m) van een gewas."""
    return 2 / 3 * hoogte, .123 * hoogte


def weerstand(z, hoogte, wind):
    """Weerstand van de lucht (s/m) tussen het gewas en hoogte z."""
    d, r = ruw(hoogte)
    a = np.log((z - d) / r)
    return a * (a + np.log(10.)) / .41 ** 2 / wind


def wind_bij_gewas(hoogte, wind, meethoogte):
    """Wind van het weerstation (boven gras) naar de wind bij het gewas, via 100 m hoogte."""
    d, r = ruw(hoogte)
    dg, rg = ruw(GRAS)
    return wind * np.log((np.maximum(hoogte, 2.) - d) / r) / np.log((100 - d) / r) * np.log((100 - dg) / rg) / np.log((meethoogte - dg) / rg)


def verdamping(dag, w, gewas, rcsoil=.15):
    """w = weer: tn, tx, t, zonneduur (nan = zelf uitrekenen), straling, damp, wind, breedte, hoogte (m NAP), meethoogte.
    gewas: lai, hoogte, albedo, rsc (droog blad), rsw (nat blad), rsoil, kdif, kdir, co2.
    Geeft de bedekking en de mogelijke verdamping van droog blad, nat blad, natte grond en een plas, elk al met hun deel van het oppervlak."""
    lai, t, rad, ea = gewas["lai"], w["t"], w["straling"], w["damp"]
    bedekt = 1 - np.exp(-gewas["kdif"] * gewas["kdir"] * lai)
    lai_werkt = np.maximum(lai / (.3 * lai + 1.2), 1e-9)
    # langgolvige straling
    duur = np.where(np.isnan(w["zonneduur"]), np.clip((rad / np.maximum(zon(w["breedte"], dag), 1e-9) - .25) / .5, 0., 1.), w["zonneduur"])
    vierde = ((w["tx"] + 273.15) ** 4 + (w["tn"] + 273.15) ** 4) / 2
    lang = 4.9e-6 * vierde * (.34 - .14 * np.sqrt(ea)) * (.1 + .9 * duur)
    # lucht
    warmte = 2501 - 2.361 * t
    vol = (damp(w["tn"]) + damp(w["tx"])) / 2                           # altijd uit de laagste en hoogste temperatuur, net als de dll
    helling = 4098 * vol / (t + 237.3) ** 2
    k = t + 273.15
    druk = 101.3 * ((k - .0065 * w["hoogte"]) / k) ** 5.256
    psy = 1.63 * druk / warmte
    droog = 86400 * 3.486 * druk / (k / (1 - .378 * ea / druk)) * .622 * psy / druk * (vol - ea)      # 86400 * dichtheid * warmtecapaciteit * tekort
    hoog = np.maximum(gewas["hoogte"], GRAS)
    u = wind_bij_gewas(hoog, np.maximum(w["wind"], 1e-4), w["meethoogte"])
    r_blad, r_grond = weerstand(np.maximum(hoog, 2.), hoog, u), weerstand(2., KAAL, u)

    def pm(albedo, deel, r, rs):
        return np.maximum((deel * helling * (rad * (1 - albedo) - lang) / warmte + deel * droog / r) / (helling + psy * (1 + rs * deel / r)), 0.)
    nat = pm(gewas["albedo"], bedekt, r_blad, gewas["rsw"] / lai_werkt)
    blad = np.where(nat < .1, 0., pm(gewas["albedo"], bedekt, r_blad, gewas["rsc"] / lai_werkt) * gewas["co2"])
    return bedekt, blad, nat, pm(rcsoil, 1 - bedekt, r_grond, gewas["rsoil"]), pm(PLAS, 1 - bedekt, r_grond, 0.)
