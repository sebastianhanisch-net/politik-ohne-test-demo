"""Live-Rechnungen für ein einzelnes Labyrinth (Zufalls-Seed der Seitenleiste): neue Datensätze und die acht Kandidaten."""

import numpy as np

import pot_auswahl as A
import pot_constants as C
import pot_daten as Da
import pot_exakt as E
import pot_schaetzer as S


def datensaetze(seed, eps_b, n, anzahl=C.LIVE_DATENSAETZE):
    """Für das Paar gleicher Entfernung: je Datensatz (Daten-Seed 3001, 3002, …) IS und FQE, dazu die wahren Werte, die exakte Streuung und für den ersten
    Datensatz alle Verfahren. Fehler sind (Schätzung − wahr) / (V(Experte) − V(Zufall)), Horizont 64."""
    inst = Da.welt(seed)
    b = Da.experte_mit_rauschen(inst, eps_b)
    spanne = Da.normierung(inst)
    ziele = C.PAARE[eps_b]
    pits = [Da.experte_mit_rauschen(inst, e) for e in ziele]
    wahr = [inst.wert(p, C.HORIZONT) for p in pits]
    laenge_b = E.mittlere_laenge(inst.welt, b)
    exakt = [E.streuung(E.momente(inst.welt, inst.Rtab, inst.gamma, b, p, C.HORIZONT)[1], laenge_b, n, spanne) for p in pits]
    seeds = list(range(C.DATEN_SEED, C.DATEN_SEED + anzahl))
    fehler = {v: np.zeros((2, anzahl)) for v in ("IS", "FQE")}
    erster = None
    for j, ds in enumerate(seeds):
        D = Da.logdaten(inst, b, n, ds)
        for i, pit in enumerate(pits):
            if j == 0:
                e = S.alle(inst, D, b, pit, C.HORIZONT)
                erster = erster or []
                erster.append({k: (v - wahr[i]) / spanne for k, v in e.items()})
                fehler["IS"][i, j], fehler["FQE"][i, j] = erster[i]["IS"], erster[i]["FQE"]
            else:
                rho = S.gewichte(D, b, pit)
                rd = D["r"][:, :C.HORIZONT] * (inst.gamma ** np.arange(C.HORIZONT))[None, :]
                fehler["IS"][i, j] = (S.is_wert(rho, rd, C.HORIZONT) - wahr[i]) / spanne
                fehler["FQE"][i, j] = (S.fqe_wert(inst, D, pit, C.HORIZONT) - wahr[i]) / spanne
    return {"ziele": ziele, "wahr": wahr, "exakt": exakt, "seeds": seeds, "fehler": fehler, "erster": erster}


def kandidaten_tabelle(seed, art, n):
    """Die acht Kandidaten dieses Labyrinths mit gap und den Schätzungen (Belohnung A), dazu je Verfahren die höchstgeschätzten (bei Gleichstand mehrere;
    „gap“ ist ihr Mittel)."""
    zeilen = A.labyrinth_messung(seed, art, n)
    gaps = [z["gap"] for z in zeilen]
    wahl = {}
    for v in C.VERFAHREN:
        top = [int(j) for j in A.beste([z[f"{v}_A"] for z in zeilen])]
        wahl[v] = {"top": top, "gap": float(np.mean([gaps[j] for j in top])), "gleich": len({zeilen[j]["politik"] for j in top})}
    return zeilen, wahl
