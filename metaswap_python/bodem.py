"""Leest de bodemtabellen van MetaSWAP (unsa_svat.bda en de bestanden ernaast)."""
import os
import numpy as np


def getallen(pad):
    return [[float(v) for v in l.split()] for l in open(pad) if l.strip()]


def lees_bodem(map_, bodem, dieptes):
    """Een bodem uit de database, voor een lijst worteldieptes (m, op 5 cm). Geeft per diepte een tabel:
    q     flux onder de wortelzone (m/d)
    S     voorraad in de wortelzone en (min) het tekort in laag 2 t/m 18 (m)
    P     druk in tien delen van de wortelzone (m)
    dun   tekort in laagjes van 5 cm vanaf maaiveld (m), nodig als de wortels groeien
    laag2, instroom   dikte van laag 2 (m) en doorlatendheid van de bovenkant (mm/d), meer water kan er niet in zakken
    vol   voorraad in de wortelzone als die helemaal vol is (m)"""
    r = np.fromfile(f"{map_}/{bodem}/unsa_svat.bda", dtype="<i4").reshape(-1, 215)[1:]
    f = r.view("<f4")
    goed = (r[:, 0] == 1) & (r[:, 1] > 0) & (r[:, 1] <= 60) & (r[:, 3] >= 0) & (r[:, 3] <= 51) & (abs(r[:, 4]) <= 42) & (r[:, 4] % 2 == 0)
    r, f = r[goed], f[goed]
    d = getallen(f"{map_}/{bodem}/thsat_svat.inp")                     # diktes, grote porien en verzadigd vochtgehalte per laagje
    n = int(d[1][0])
    d = np.array([v for l in d[2:] for v in l]).reshape(-1, n)
    dik, vol = d[0, :46], (d[1] + d[2])[:46]
    dik2 = float(open(f"{map_}/{bodem}/box_swap.csv").read().splitlines()[1].split(",")[1])
    beta = [l[1] for l in getallen(f"{map_}/{bodem}/beta2_svat.inp") if len(l) == 2][0]
    w = f"{map_}/1/fprzuni_svat.inp"                                   # staat bij de eerste bodem
    w = [l[1:4] for l in getallen(w) if l[0] == bodem] if os.path.exists(w) else []
    uit = []
    for diepte in dieptes:
        m = abs(f[:, 2] - diepte) < .001
        T = np.full((52, 27, 82), np.nan, np.float32)
        T[r[m, 3], (r[m, 4] + 10) // 2] = f[m, :82]
        if np.isnan(T[:, :, 5:22]).any():
            raise ValueError(f"bodem {bodem}: geen tabel voor worteldiepte {diepte} m")
        tekort = (vol - T[:, :, 36:82].astype(float)) * dik            # 15 laagjes van 1 cm en daarna van 5 cm
        dun = np.concatenate([tekort[:, :, :15].reshape(52, 27, 3, 5).sum(3), tekort[:, :, 15:]], 2)
        k = np.cumsum(np.concatenate([[0], dik]))
        uit.append({"bodem": bodem, "zr": diepte, "q": T[:, :, 23], "S": [T[:, :, 5 + i] for i in range(18)], "P": [T[:, :, 25 + i] for i in range(10)],
                    "dun": [dun[:, :, i] for i in range(dun.shape[2])], "vol": np.interp(diepte, k, np.concatenate([[0], np.cumsum(dik * vol)])),
                    "beta": beta, "laag2": dik2, "instroom": d[3, 0] * 1000, "weging": np.interp(diepte, [0, .5, 1.], w[0]) if w else .9})
    return uit
