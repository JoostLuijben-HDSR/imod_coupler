"""Rekenregels voor de onverzadigde zone, nagebouwd uit het theorierapport van MetaSWAP V9. Alle kolommen tegelijk.
Eigen nabouw, geen code van Deltares. Zie LEESMIJ.md voor bronnen en controle.
Eenheden: meter en dag, posten van de waterbalans in mm. Stand h is negatief onder maaiveld. Flux is positief omhoog.
x = 10 * pF van de gemiddelde drukhoogte in de wortelzone.

klaar()   zet de tabellen klaar en maakt de begintoestand
voor()    weer en bodem voor een dag, geeft de fluxen in mm; t["rest"] is de aanvulling voor MODFLOW (m)
berging() bergingscoefficient bij nieuwe standen
na()      werkt de toestand bij met de standen uit MODFLOW
Het werk wordt in blokken over de processorkernen verdeeld.
"""
import os
from concurrent.futures import ThreadPoolExecutor
import numpy as np

GW = np.array([0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2, 2.2, 2.4, 2.6, 2.8,
               3, 3.4, 3.8, 4.2, 4.6, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100])
X = np.arange(-10, 43, 2.)                 # alleen de even knopen worden gebruikt

BLOK = 10000                      # kleinste blok; bij veel kolommen een blok per kern
NG, NX = len(GW), len(X)
DG = 1 / np.diff(GW)
WORTEL = np.exp(-.3 * np.arange(10)) / np.exp(-.3 * np.arange(10)).sum()          # aandeel van de wortels per deel, van boven naar beneden
ONDER = np.array([5., 7, 10, 13, 16, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 100])   # onderkant van laag 3 t/m 18 (m)

VANAF = GW[np.searchsorted(GW, ONDER, side="right") - 1]     # tabelpunt op of net boven die onderkant


def x_van(p):
    return np.clip(10 * np.log10(np.maximum(-p * 100, 1e-10)), -10, 42)


def p_van(x):
    return -10 ** (x / 10) / 100


def plek(h):
    i = np.clip(np.searchsorted(GW, -h, side="right") - 1, 0, NG - 2)
    return i, np.clip((-h - GW[i]) * DG[i], 0., 1.)


def knoop(x):
    y = (x + 10) * .5
    k = np.clip(y.astype(np.int64), 0, NX - 2)
    return k, y - k


def punt(tabel, r, k, f):
    """Waarde uit rij r op plek k + f. tabel is plat: rij na rij, 27 waarden per rij."""
    b = r * NX + k
    a = tabel.take(b)
    return a if f is None else a + f * (tabel.take(b + 1) - a)


def punt2(tabel, r, u, k, f):
    """Hetzelfde, tussen rij r en de rij eronder (aandeel u)."""
    a = punt(tabel, r, k, f)
    return a + u * (punt(tabel, r + 1, k, f) - a)


def los(tabellen, r, u, waarde):
    """Zoek x waarbij de som van de tabellen (S-lagen, min q) gelijk is aan waarde. De som daalt met x; zoeken door halveren."""
    def som(k):
        b, t = r * NX + k, 0.
        for tabel, teken, *extra in tabellen:                         # extra: zoveel rijen verder staat de tabel voor deze kolommen
            c = b + extra[0] * NX if extra else b
            a = tabel.take(c)
            t = t + teken * (a + u * (tabel.take(c + NX, mode="clip") - a))
        return t - 1e-13 * k
    k = np.zeros(len(r), np.int64)
    for stap in (16, 8, 4, 2, 1):
        m = np.minimum(k + stap, NX - 1)
        k = np.where(som(m) >= waarde, m, k)
    k = np.minimum(k, NX - 2)
    a = som(k)
    d = a - som(k + 1)
    return X[k] + 2 * np.clip((a - waarde) / np.where(d > 0, d, 1.), 0., 1.)


def klaar(bodems, nr, pf, h, diepste=5., leem=None):
    """bodems = lijst uit bodem.lees_bodem (een tabel per bodem en worteldiepte), nr = nummer in die lijst per kolom, pf = begin-pF, h = beginstand (m).
    diepste = diepste grondwaterstand (m onder maaiveld) die in de som kan voorkomen; bepaalt het aantal lagen.
    leem = diepte van een slecht doorlatende laag per kolom (m): staat het grondwater dieper, dan stijgt er geen water op."""
    nr, h = np.asarray(nr), np.array(h, float)
    n = len(nr)
    plat = lambda T: np.concatenate([b.ravel() for b in T]).astype(float)
    lagen = int(np.searchsorted(ONDER, diepste) + 3)
    onder = ONDER[:lagen - 2]
    t = {"q": plat([b["q"] for b in bodems]), "S": [plat([b["S"][k] for b in bodems]) for k in range(lagen)], "onder": onder, "P": [plat([b["P"][k] for b in bodems]) for k in range(10)],
         "h": h, "bodems": bodems, "per_nr": {k: np.array([b[k] for b in bodems], float) for k in ("zr", "beta", "weging", "vol", "laag2", "instroom")},
         "x": np.zeros((lagen, n)), "p": np.full((lagen, n), p_van((pf or 2.) * 10.)), "s": np.zeros((lagen, n))}
    for k in ("plas", "op", "gewas", "fout", "sc", "blad", "ep", "ea", "tussen", "rest", "g", "drempel", "qmodf"):
        t[k] = np.zeros(n)
    tabel_keuze(t, nr)
    t["laag"], t["soort"] = np.zeros(n, np.int8), np.zeros(n, np.int8)
    t["schuif"] = np.zeros(n, np.int8)                 # 1 = wortels net langer, -1 = net korter
    t["tekort"] = np.zeros((2, n))                     # tekort van laag 1 (m) na en voor het korter worden
    t["hulp"] = np.zeros((5, n))                       # rijnummer en deel van de stand, flux, evenwicht en voorraad wortelzone
    if pf is None:                                    # begin in evenwicht met het grondwater
        t["p"][:] = np.minimum(np.minimum(h, 0.) + t["zr"] / 2, -1e-3)
    i, u = plek(np.minimum(h, 0.))
    k, f = knoop(x_van(t["p"][0]))
    laag = np.where(-h <= t["zr"], 1, np.where(-h <= t["zr"] + t["laag2"], 2, 3 + np.searchsorted(onder[:-1], -h)))
    for a in range(lagen):                                            # onder de grondwaterstand is er evenwicht
        t["p"][a] = np.where(laag > a, t["p"][a], np.minimum(np.minimum(h, 0.) + t["zr"] / 2, -1e-3))
        k, f = knoop(x_van(t["p"][a]))
        t["s"][a] = punt2(t["S"][a], t["basis"] + i, u, k, f)
    blok = max(BLOK, -(-n // os.cpu_count()))
    if leem is not None and np.isfinite(leem).any():                  # tweede stel fluxen zonder opstijgend water
        t["leem"], t["rijen"] = np.asarray(leem, float), len(t["q"]) // NX
        t["q"] = np.concatenate([t["q"], np.minimum(t["q"], 0.)])
    t["dicht"] = np.zeros(n, np.int64)
    t["blokken"] = [slice(a, min(a + blok, n)) for a in range(0, n, blok)]
    t["pool"] = ThreadPoolExecutor(os.cpu_count())
    return t


def dieper(t, diepste):
    """Zet er lagen bij als het grondwater dieper zakt dan voorzien. Mag ook halverwege een tijdstap."""
    lagen = int(np.searchsorted(ONDER, diepste) + 3)
    if lagen <= len(t["S"]):
        return
    if diepste > ONDER[-1]:
        raise ValueError(f"Grondwaterstand dieper dan {ONDER[-1]:.0f} m onder maaiveld: daar houden de tabellen op")
    n, g = len(t["h"]), np.minimum(t["h"], 0.)
    i, u = plek(g)
    pv = np.minimum(g + t["zr"] / 2, -1e-3)
    for k in range(len(t["S"]), lagen):                               # het grondwater stond nog hoger, dus hier is evenwicht
        t["S"].append(np.concatenate([b["S"][k].ravel() for b in t["bodems"]]).astype(float))
        s = punt2(t["S"][k], t["basis"] + i, u, *knoop(x_van(pv)))
        for naam, a in (("p", pv), ("s", s), ("x", np.zeros(n))):
            t[naam] = np.vstack([t[naam], a])
        t["tussen"] += s
    t["onder"] = ONDER[:lagen - 2]


def tabel_keuze(t, nr):
    t["nr"], t["basis"] = nr, nr * NG
    for k, a in t["per_nr"].items():
        t[k] = a[nr]


def op_tabel(diepte):
    """Worteldiepte afgerond op 5 cm zoals MetaSWAP dat doet (in enkele precisie)."""
    return np.round(np.maximum(np.floor(np.asarray(diepte, np.float32) / np.float32(.05) + np.float32(.5)), 1) * .05, 2)


def wortels(t, nr):
    """Nieuwe worteldiepte aan het begin van een dag. nr = nummer van de nieuwe tabel per kolom (zelfde bodem, andere diepte).
    Het water blijft in de bodem; alleen de grenzen tussen laag 1, 2 en 3 schuiven."""
    k = np.flatnonzero(nr != t["nr"])
    if not len(k):
        return
    if "dun" not in t:                                                # tekort per laagje van 5 cm, alleen nodig als wortels groeien
        t["dun"] = [np.concatenate([b["dun"][a].ravel() for b in t["bodems"]]) for a in range(len(t["bodems"][0]["dun"]))]
    oud, zr0, vol0 = t["basis"][k], t["zr"][k], t["vol"][k]
    alle = t["nr"].copy()
    alle[k] = nr[k]
    tabel_keuze(t, alle)
    r0, zr, vol, h = t["basis"][k], t["zr"][k], t["vol"][k], np.minimum(t["h"][k], 0.)
    i, u = plek(h)
    x1, x2, x3 = [x_van(t["p"][a, k]) for a in range(3)]
    d1, d2, d3 = vol0 - t["s"][0, k], -t["s"][1, k], -t["s"][2, k]     # tekorten
    som = d1 + d2 + d3
    nummer = lambda diepte: np.rint(diepte / .05).astype(int)
    a, b = nummer(zr0), nummer(zr)                                    # de wortelzone bestaat uit laagje 0 t/m a - 1 en wordt b laagjes dik
    c, d = nummer(zr0 + t["laag2"][k]), nummer(zr + t["laag2"][k])    # daaronder ligt laag 2, tot laagje c en straks tot d
    # elk laagje verhuist met het vocht dat er volgens de tabel in zit; gaat laag 2 er helemaal in op, dan telt haar echte tekort
    n1, n2, n3 = d1.copy(), np.zeros(len(k)), d3.copy()
    over2 = d2.copy()
    for laagje in range(min(a.min(), b.min()), max(c.max(), d.max())):
        x = np.where(laagje < a, x1, np.where(laagje < c, x2, x3))
        m = np.flatnonzero(((laagje >= a) | (laagje >= b)) & ((laagje < c) | (laagje < d)))
        if not len(m):
            continue
        dun = punt2(t["dun"][laagje], oud[m] + i[m], u[m], *knoop(x[m]))
        van1, van2 = laagje < a[m], (laagje >= a[m]) & (laagje < c[m])
        naar1, naar2 = laagje < b[m], (laagje >= b[m]) & (laagje < d[m])
        naar3 = ~naar1 & ~naar2
        n1[m] += np.where(naar1 & ~van1, dun, 0.) - np.where(van1 & ~naar1, dun, 0.)
        n2[m] += np.where(naar2, dun, 0.)
        n3[m] += np.where(naar3 & (van1 | van2), dun, 0.) - np.where(~van1 & ~van2 & ~naar3, dun, 0.)
        over2[m] -= np.where(van2, dun, 0.)
    # verschil tussen het echte tekort van laag 2 en dat van haar laagjes
    n1 = np.where((b > a) & (b >= c), n1 + over2, n1)
    n3 = np.where((b < a) & (d <= a), n3 + over2, n3)
    n2 = som - n1 - n3
    k3 = n3
    ev = x_van(np.minimum(h + zr / 2, -1e-3))
    # krimpen: laag 1 houdt minstens haar oude tekort, tot het evenwicht met het grondwater
    k1 = np.maximum(n1, np.minimum(d1, vol - punt2(t["S"][0], r0 + i, u, *knoop(ev))))
    k2 = som - k1 - k3
    t["schuif"][k] = np.sign(b - a)
    t["tekort"][:, k] = n1, d1
    m = b > a
    n1, n2 = np.where(m, n1, k1), np.where(m, n2, k2)
    for laag, s in enumerate((vol - n1, -n2, -(som - n1 - n2))):
        t["s"][laag, k] = s
        t["p"][laag, k] = p_van(los(((t["S"][laag], 1),), r0 + i, u, s))


def verdeel(t, f):
    list(t["pool"].map(f, t["blokken"]))


def intern(t, b, voeding):
    zr, h = t["zr"][b], t["g"][b]
    i, u = plek(h)
    r, q = t["basis"][b] + i, t["q"]
    if "leem" in t:
        t["dicht"][b] = np.where(-h > t["leem"][b], t["rijen"], 0)
    e = t["dicht"][b]
    S0, S1 = t["S"][:2]
    s = t["s"][:, b].copy()
    laag = np.where(-h <= zr, 1, np.where(-h <= zr + t["laag2"][b], 2, 3 + np.searchsorted(t["onder"][:-1], -h)))
    ev = x_van(np.minimum(h + zr / 2, -1e-3))
    schuif = t["schuif"][b]
    vast = np.zeros(len(h), bool)
    k = np.flatnonzero((schuif < 0) & (laag > 1))
    if len(k):                                                        # wortels net korter: mag laag 1 water loslaten?
        na_, voor_ = t["tekort"][:, b][:, k]
        vol = t["vol"][b][k]
        vast[k] = np.minimum(voor_ - voeding[k], vol - punt2(S0, r[k], u[k], *knoop(ev[k]))) > na_ - voeding[k]
        nieuw = vol - np.where(vast[k], voor_, na_)
        s[1, k] += s[0, k] - nieuw
        s[0, k] = nieuw
    x1 = los(((S0, 1), (q, -1, e)), r, u, s[0] + voeding)
    q1 = punt2(q, r + e, u, *knoop(x1))
    x2 = los(((S1, 1), (q, -1, e)), r, u, s[1] - q1)
    q2 = punt2(q, r + e, u, *knoop(x2))
    soort = np.zeros(len(h), np.int8)
    m = np.flatnonzero((laag > 1) & ((x1 > x_van(t["p"][1, b])) | vast))       # wortelzone droger dan laag 2: samen oplossen
    if len(m):
        rm, um, s0, s1, v = r[m], u[m], s[0][m], s[1][m], voeding[m]
        xa = los(((S0, 1), (S1, 1), (q, -1, e[m])), rm, um, s0 + s1 + v)
        xb = xa.copy()
        ka = knoop(xa)
        qb = punt2(q, rm + e[m], um, *ka)
        qa = punt2(S0, rm, um, *ka) - s0 - v
        soort[m] = 1
        d = np.flatnonzero((qa > 0) & (qb < 0) & (schuif[m] < 1))                       # onderin zakt water weg: geen nalevering tot evenwicht
        if len(d):
            rd, ud = rm[d], um[d]
            qd = punt2(S0, rd, ud, *knoop(ev[m[d]])) - s0[d] - v[d]
            qd = np.minimum(np.minimum(np.maximum(qd, 0.), np.where(vast[m[d]], 9., np.maximum(-v[d], 0.))), qa[d])
            xa[d] = los(((S0, 1),), rd, ud, s0[d] + v[d] + qd)
            xb[d] = los(((S1, 1),), rd, ud, s1[d] - qd + qb[d])
            soort[m[d]] = 2
            qb[d] = punt2(S1, rd, ud, *knoop(xb[d])) - s1[d] + qd      # wat laag 2 echt loslaat, ook als die vol is
        x1[m], x2[m], q2[m] = xa, xb, qb
    x = t["x"][:, b]
    x[0], x[1] = x1, x2
    xl, qo = np.where(laag == 1, x1, x2), q2
    for k in range(2, len(t["S"])):                                   # van boven naar beneden, tot de laag met het grondwater
        m = slice(None) if k == 2 else np.flatnonzero(laag > k)
        if k > 2 and not len(m):
            break
        rm, um, S = r[m], u[m], t["S"][k]
        x[k][m] = los(((S, 1), (q, -1, e[m])), rm, um, s[k][m] - qo[m])
        xl[m] = np.where(laag[m] > 2, x[k][m], xl[m])
        qo[m] = punt2(q, rm + e[m], um, *knoop(x[k][m]))
    t["laag"][b], t["soort"][b], t["schuif"][b] = laag, soort, 0
    t["hulp"][:, b] = i, u, punt2(q, r + e, u, *knoop(xl)), ev, punt2(S0, r, u, *knoop(x1))


def voorraad(t, b, h_nieuw):
    """Voorraad per laag (m) bij de nieuwe stand, met het meezakken van de druk."""
    zr, r0, laag, soort = t["zr"][b], t["basis"][b], t["laag"][b], t["soort"][b]
    i, u, q0, ev, s0 = t["hulp"][:, b]
    j, v = plek(h_nieuw)
    r = r0 + j
    pv = x_van(np.minimum(h_nieuw + zr / 2, -1e-3))
    s = []
    for k in range(len(t["S"])):
        if k < 3:
            s.append(punt2(t["S"][k], r, v, *knoop(np.where(laag > k, t["x"][k, b], pv))))
            continue
        # een diepe laag onder het grondwater is vol (tekort 0), dus alleen de kolommen die zo diep komen
        a, m = np.zeros(len(r)), np.flatnonzero(-h_nieuw > VANAF[k - 3])
        if len(m):
            a[m] = punt2(t["S"][k], r[m], v[m], *knoop(np.where(laag[m] > k, t["x"][k, b][m], pv[m])))
        s.append(a)
    m = soort == 2
    s[1] = np.where(m, s[1] + s[0] - s0, s[1])
    s[0] = np.where(m, s0, s[0])
    for a, deel in ((0, 1 - v), (1, v)):                              # tabeldieptes onder de oude stand
        m = np.flatnonzero((j + a > i) & (deel > 0) & ((laag == 1) | (soort == 0)))
        if not len(m):
            continue
        l, rm = laag[m] - 1, r[m] + a
        x = t["x"][:, b][l, m]
        ka, fa = knoop(x)
        rq = rm + t["dicht"][b][m]
        half = los(((t["q"], -1),), rq, 0., -(q0[m] + punt(t["q"], rq, ka, fa)) / 2)
        xn = np.maximum(x, np.where(x > ev[m], x_van(np.minimum(-GW[j[m] + a] + zr[m] / 2, -1e-3)), half))
        kb, fb = knoop(xn)
        for k in range(len(s)):
            w = l == k
            if w.any():
                g = m[w]
                s[k][g] -= deel[g] * (punt(t["S"][k], rm[w], ka[w], fa[w]) - punt(t["S"][k], rm[w], kb[w], fb[w]))
    return s


def totaal(t, b, h):
    s = voorraad(t, b, np.minimum(h, 0.))
    return sum(s) + np.maximum(h, 0.) + np.where(h > 0, t["drempel"][b], 0.)


def blad_dag(regen, bedekking, vat):
    """Interceptie per dag volgens Von Hoyningen-Huene (mm)."""
    return np.where((regen > 0) & (vat > 0) & (bedekking > 0), vat * (1 - 1 / (1 + bedekking * regen / np.maximum(vat, 1e-12))), 0.)


def blad_uur(blad, regen, bedekking, vol, pot, fmin):
    """Interceptie volgens Rutter (mm per stap). blad = water op het blad, vol = inhoud, pot = mogelijke verdamping.
    Geeft de verdamping en het water op het blad na de stap."""
    op = bedekking * regen
    # verdamping altijd even snel zolang er water is
    eind = np.clip(blad + op - pot, 0., vol)
    vast = np.where(eind >= vol, np.minimum(pot, blad + op), blad + op - eind)
    if np.all(fmin >= 1):
        return np.where(vol > 0, vast, 0.), np.where(vol > 0, eind, 0.)
    # verdamping neemt af als het blad droger wordt
    a = np.maximum((1 - fmin) * pot, 1e-12) / np.maximum(vol, 1e-12)      # per stap
    doel = (op - fmin * pot) / a
    e2 = np.maximum((blad - doel) * np.exp(-a) + doel, 0.)
    r = np.maximum(blad - doel, -1e30) / np.where(vol == doel, 1e-30, vol - doel)
    tv = np.clip(np.where(r > 0, np.log(np.maximum(r, 1e-300)), 0.) / a, 0., 1.)       # deel van de stap tot het blad vol is
    los_ = np.where(e2 > vol, blad - vol + tv * op + (1 - tv) * pot, blad + op - e2)
    e2 = np.minimum(e2, vol)
    m = fmin < 1
    return np.where(vol > 0, np.where(m, los_, vast), 0.), np.where(vol > 0, np.where(m, e2, eind), 0.)


def wortel_druk(t, b, nat=None):
    """Druk (m) in tien delen van de wortelzone, gemengd met de druk bij gelijk verdeeld vocht (stand op 100 m diepte).
    nat = (p1, p2, krit): geeft ook de vermindering door zuurstofgebrek (Feddes, natte kant)."""
    i, u = plek(np.minimum(t["h"][b], 0.))
    r = t["basis"][b] + i
    k, f = knoop(x_van(t["p"][0, b]))
    pu = p_van(los(((t["S"][0], 1),), t["basis"][b] + NG - 2, 1., t["s"][0, b]))
    we = t["weging"][b]
    a, c = r * NX + k, (1 - u) * (1 - f)
    d, e, g = (1 - u) * f, u * (1 - f), u * f
    pw, zuur = np.empty((10, len(r))), 1.
    if nat:
        p1, p2, krit = nat
        deler, zuur = 1 / np.maximum(p1 - p2, 1e-9), 0.
    for n, P in enumerate(t["P"]):
        pk = c * P.take(a) + d * P.take(a + 1) + e * P.take(a + NX) + g * P.take(a + NX + 1)
        if nat:
            zuur = zuur + WORTEL[n] * np.where(p1 > 90, 1., np.clip((p1 - pk) * deler, 0., 1.))
        pw[n] = we * pu + (1 - we) * pk
    return pw, np.minimum(zuur / krit, 1.) if nat else 1.


def droogte(pw, vraag, p3h, p3l, p4, hoog, laag, krit):
    """Feddes per deel van de wortelzone, gewogen met de wortels (bovenin de meeste), met de Jarvis-correctie."""
    p3 = p3l + (p3h - p3l) * np.clip((vraag - laag) / (hoog - laag), 0., 1.)
    deler = 1 / np.maximum(p3 - p4, 1e-9)
    alfa = 0.
    for w, p in zip(WORTEL, pw):
        alfa = alfa + w * np.clip((p - p4) * deler, 0., 1.)
    return np.minimum(alfa / krit, 1.)


def beurt(t, ber, dag):
    """Begin van een dag: start een beurt als de wortelzone te droog is. Een beurt duurt hooguit ber["herhaal"] dagen, wat er dan niet gegeven is vervalt.
    ber: drempel (m), gift (mm), duur (d), herhaal (d), begin, eind (dag van het jaar), grond en opp (capaciteit in mm per dag). dag = dagen sinds 1 januari."""
    k = ber["kol"]
    if "wacht" not in t:
        t["wacht"], t["tegoed"] = np.zeros(len(k)), np.zeros(len(k))      # dagen tot een nieuwe beurt mag; wat nog gegeven moet worden (mm)
    seizoen = (dag >= ber["begin"]) & (dag < ber["eind"])
    klaar_ = t["wacht"] <= 0
    start = seizoen & klaar_ & (t["p"][0, k] < ber["drempel"]) & (ber["gift"] > 0)
    t["tegoed"] = np.where(start, ber["gift"], np.where(seizoen & ~klaar_, t["tegoed"], 0.))
    t["wacht"] = np.where(start, ber["herhaal"], t["wacht"]) - 1


def sproeivraag(t, ber, bron, dt=1.):
    """Wat er in een rekenstap van dt dagen gevraagd wordt (mm). bron = "grond" of "opp"; met capaciteit uit oppervlaktewater gebruikt een kolom geen grondwater.
    Trek van t["tegoed"] af wat er echt gegeven is."""
    cap = ber["opp"] if bron == "opp" else np.where(ber["opp"] > 0, 0., ber["grond"])
    return np.minimum(np.minimum(cap, ber["gift"] / np.maximum(ber["duur"], dt)) * dt, t["tegoed"])


def voor(*a, **k):
    """De hele dag ineens, zonder model voor het oppervlaktewater. Zie dag() voor de invoer."""
    uit, volgende = dag(*a, **k)
    volgende()
    return uit


def dag(t, gewas, regen, etref, qinfmax=1., micro=0.001, crun=1., stappen=1, gift=0., uit_kolom=0., opp=None):
    """Alles mag een getal zijn of een reeks per kolom. regen en etref in mm per dag; met een extra eerste as: mm per stap.
    qinfmax in m/d, micro in m, crun in d. gewas["cap"] (mm) aanwezig: Rutter-interceptie, anders Von Hoyningen.
    gift = beregening die het gewas bereikt (mm per dag); uit_kolom = water dat uit het freatische grondwater wordt gepompt (mm per dag).
    Geeft de fluxen van de dag en een functie die verder rekent. Met opp (een dict) gaat dat in twee delen per rekenstap: na het eerste deel
    staat in opp["af"] het water dat naar het oppervlaktewater gaat, voor het tweede deel leest hij opp["sproei"] (beide mm per kolom)."""
    n = len(t["h"])
    vol = lambda a: np.broadcast_to(np.asarray(a, float), (n,))
    cover, ft, fe, fb, fp = [vol(gewas[k]) for k in ("cover", "fT", "fEic", "fEbs", "fEpd")]
    rutter = "cap" in gewas
    vat, fmin = (vol(gewas["cap"]), vol(gewas.get("fmin", 1.))) if rutter else (vol(gewas["lai"]) * gewas.get("cofab", .5), None)
    p3h, p3l, p4, hoog, laag_ = [vol(a) for a in gewas["feddes"]]
    krit = vol(gewas.get("krit", 1.))
    nat_ = [vol(a) for a in gewas["nat"]] if "nat" in gewas else None      # p1, p2 (m) en Jarvis-getal voor zuurstofstress
    if nat_:
        nat_[2] = np.where(nat_[2] > 0, nat_[2], 1.)
    qinfmax, micro, crun = [vol(a) for a in (qinfmax, micro, crun)]
    per_stap = lambda a: np.broadcast_to(a if np.ndim(a) == 2 else np.asarray(a, float)[None] / stappen, (stappen, n))
    regen, etref = per_stap(regen), per_stap(etref)
    ft = np.where(cover > 0, ft, 0.)                                  # geen bedekking: geen gewas dat verdampt
    # mogelijke verdamping van droog blad, nat blad, natte grond en een plas: factor maal referentieverdamping, of volgens Penman-Monteith
    mogelijk = [f * etref for f in (ft, fe, fb * (1 - cover), fp * (1 - cover))]
    if "pm" in gewas:
        waar, *pm = gewas["pm"]
        mogelijk = [np.where(waar, a / stappen, v) for a, v in zip(pm, mogelijk)]
    if "grens" in gewas:                                              # zou een nat blad minder dan 0,1 mm per dag verdampen, dan verdampt het gewas niet
        mogelijk[0] = np.where(mogelijk[1] * stappen < gewas["grens"], 0., mogelijk[0])
    gift, uit_kolom = vol(gift) / stappen, vol(uit_kolom)
    dt = 1 / stappen
    uit = {k: np.zeros(n) for k in ("Eic", "Tpot", "Tact", "Ebs", "Epd", "qrun", "qinf", "Ebspot")}

    def deel(b):
        c, h = cover[b], t["h"][b]
        t["drempel"][b] = np.where(h > 0, micro[b], 0.) if opp else 0.
        b2 = t["beta"][b] ** 2 * 1000
        som = {k: 0. for k in uit}
        op = t["op"][b] / stappen                                     # opkwellend water van gisteren, gelijk verdeeld over de dag
        plas, blad, ep, ea = t["plas"][b] - t["op"][b], t["blad"][b], t["ep"][b], t["ea"][b]
        pw, zuur = wortel_druk(t, b, nat_ and [a[b] for a in nat_])
        # er past niet meer in dan de vrije ruimte in de wortelzone en wat er onderuit kan zakken
        i, u = plek(np.minimum(h, 0.))
        r = t["basis"][b] + i
        ruimte = 1000 * (punt2(t["S"][0], r, u, 0, None) - punt2(t["q"], r, u, 0, None) - t["s"][0, b])
        # kale grond verdampt niet meer als de wortelzone tot 1 mm boven de droogste stand uit de tabel is gezakt
        # (met grondwater tot 10 cm onder maaiveld geldt de stand uit de tabel voor 10 cm)
        i, u = plek(np.minimum(h, -.1))
        r = t["basis"][b] + i
        voorraad1 = 1000 * (t["s"][0, b] - punt2(t["S"][0], r, u, NX - 1, None) + punt2(t["q"], r, u, NX - 1, None)) - 1
        voorraad1 = np.where(h < 0, voorraad1, 1e9)                   # staat het grondwater boven maaiveld, dan is er altijd genoeg
        instroom = np.minimum(qinfmax[b] * 1000, t["instroom"][b]) * dt
        if opp:                                                       # vraag van de bodem: tot alles boven het grondwater vol is, plus wat er gisteren naar het grondwater zakte
            vol_ = punt2(t["S"][0], t["basis"][b], np.zeros(len(h)), 0, None)
            instroom = np.minimum(np.maximum(vol_ - t["s"][:, b].sum(0), 0.) + np.maximum(-t["qmodf"][b], 0.), qinfmax[b]) * 1000 * dt
        oud, alfa = np.full(len(h), -1.), np.ones(len(h))
        for j in range(stappen):
            P = regen[j, b] + gift[b]
            droog_blad, pot, ebpot, water = [a[j, b] for a in mogelijk]

            def op_blad(P):
                if rutter:
                    eic, nieuw = blad_uur(blad, P, c, vat[b], pot, fmin[b])
                    return eic, nieuw, P - eic - (nieuw - blad)
                eic = blad_dag(P, c, vat[b])
                return eic, blad, P - eic
            if opp:                                                   # eerst afvoer met alleen de regen, daarna komt het sproeiwater erbij
                water_ = plas + op_blad(P)[2] + op
                over_ = water_ - np.where(h >= 0, 0., np.clip(water_, 0., instroom)) - micro[b] * 1000
                af = np.maximum(over_, 0.)
                opp["af"][b] = af
                yield
                P = P + opp["sproei"][b]
            eic, blad, netto = op_blad(P)
            nat = np.where(pot > 0, np.minimum(eic / np.maximum(pot, 1e-12), 1.), 0.)
            tpot = droog_blad * (1 - nat)
            plas = plas + netto + op - (af if opp else 0.)
            qinf = np.where(h >= 0, 0., np.clip(np.minimum(plas, ruimte), 0., instroom))
            ruimte = ruimte - qinf
            plas = plas - qinf
            epd = np.where(plas > 1e-9, np.minimum(water, plas), 0.)
            plas = plas - epd
            # kale grond: Boesten en Stroosnijder
            over = netto - ebpot
            ea_n = np.maximum(ea - over, 0.)
            ep_d = ep - over
            ea_d = np.where(ep_d <= b2, ep_d, np.sqrt(np.maximum(b2 * ep_d, 0.)))
            m, w = over >= 0, epd > 0
            ebs = np.where(w, 0., np.where(m, ebpot, netto + ea_d - ea))
            ep = np.where(w, 0., np.where(m, np.where(ea_n <= b2, ea_n, ea_n ** 2 / b2), ep_d))
            ea = np.where(w, 0., np.where(m, ea_n, ea_d))
            run = af if opp else np.maximum(plas - micro[b] * 1000, 0.) * dt / np.maximum(crun[b], dt)
            plas = plas - (0. if opp else run)
            # droogte: alleen opnieuw rekenen waar de vraag van het gewas is veranderd
            vraag = tpot / dt
            m = np.flatnonzero((abs(vraag - oud) > 1e-9) & (tpot > 0))
            if len(m):
                alfa[m] = droogte(pw[:, m], vraag[m], p3h[b][m], p3l[b][m], p4[b][m], hoog[b][m], laag_[b][m], krit[b][m])
                oud[m] = vraag[m]
            voorraad1 = voorraad1 + qinf
            tact = np.minimum(tpot * alfa * zuur, np.maximum(voorraad1 + .9, 0.))      # het gewas stopt op 0,1 mm boven die droogste stand
            voorraad1 = voorraad1 - tact
            ebs = np.minimum(ebs, np.maximum(voorraad1, 0.))
            voorraad1 = voorraad1 - ebs
            for k, a in zip(uit, (eic, tpot, tact, ebs, epd, run, qinf, np.where(w, 0., ebpot))):
                som[k] = som[k] + a
            if opp and j < stappen - 1:
                yield
        t["plas"][b], t["blad"][b], t["ep"][b], t["ea"][b] = plas, blad, ep, ea
        t["gewas"][b] = som["Tact"] + som["Ebs"]
        voeding = (som["qinf"] - som["Ebs"] - som["Tact"]) / 1000
        t["g"][b] = np.minimum(h, 0.)
        intern(t, b, voeding)
        t["tussen"][b] = totaal(t, b, h)
        t["rest"][b] = t["s"][:, b].sum(0) + voeding - t["tussen"][b] - uit_kolom[b] / 1000 + t["fout"][b]
        t["rest"][b] += np.where(h >= 0, plas / 1000, 0.)             # staat het grondwater boven maaiveld, dan is de plas er deel van
        if opp:                                                       # komt het grondwater boven maaiveld, dan loopt ook de laagte tot de drempel vol
            t["drempel"][b] = micro[b] - np.where(h >= 0, 0., np.minimum(plas / 1000, micro[b]))
        for k in uit:
            uit[k][b] = som[k]
        yield
    bezig = [deel(b) for b in t["blokken"]]

    def volgende():
        if opp:
            list(t["pool"].map(next, bezig))
        else:
            list(t["pool"].map(list, bezig))
    return uit, volgende


def berging(t, h_nieuw):
    uit = np.zeros(len(h_nieuw))

    def deel(b):
        d = h_nieuw[b] - t["h"][b]
        d = np.where(abs(d) < 1e-6, -1e-4, d)
        uit[b] = (totaal(t, b, t["h"][b] + d) - t["tussen"][b]) / d
    verdeel(t, deel)
    return uit


def na(t, h_nieuw, sc=None, opp=False):
    """sc = de bergingscoefficient waarmee MODFLOW de laatste keer rekende. Wat door afronding niet klopt, telt morgen mee."""
    def deel(b):
        oud, h, zr = t["h"][b], h_nieuw[b], t["zr"][b]
        g = np.minimum(h, 0.)
        s = voorraad(t, b, g)
        j, v = plek(g)
        pv, laag = np.minimum(g + zr / 2, -1e-3), t["laag"][b]
        for k in range(len(s)):
            t["s"][k, b] = s[k]
            p = pv.copy()
            m = np.flatnonzero(laag > k)
            if len(m):
                p[m] = p_van(los(((t["S"][k], 1),), t["basis"][b][m] + j[m], v[m], s[k][m]))
            t["p"][k, b] = p
        if sc is not None:
            t["fout"][b] = t["tussen"][b] + sc[b] * (h - oud) - sum(s) - np.maximum(h, 0.) - np.where(h > 0, t["drempel"][b], 0.)
            t["qmodf"][b] = sc[b] * (h - oud) - t["rest"][b]          # wat er van buiten bij kwam (m), min is naar beneden
        rest = t["plas"][b]
        plas = np.maximum(h, 0.) * 1000 + np.where(oud < 0, rest, 0.)
        t["op"][b] = np.where(h > 0, np.maximum(plas - rest + t["gewas"][b], 0.), 0.)
        if opp:
            t["op"][b] = np.maximum(h, 0.) * 1000                     # alles boven de drempel gaat morgen, verdeeld over de dag, naar het oppervlaktewater
            plas = np.where(h > 0, h * 1000 + (t["drempel"][b] * 1000 + np.where(oud >= 0, 0., rest)), np.where(oud < 0, rest, 0.))
        t["plas"][b] = plas
        t["h"][b] = h
    verdeel(t, deel)
