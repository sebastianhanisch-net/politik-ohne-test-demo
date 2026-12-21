"""Die kleinste Instanz zum Nachrechnen (Brüche): drei Zellen, zwei Aktionen, zwei Schritte, γ = 1/2.

Zelle 0: Aktion 0 → Zelle 1, Belohnung −1; Aktion 1 → Zelle 1, Belohnung 0.
Zelle 1: Aktion 0 → Ende, Belohnung −1; Aktion 1 → Ende, Belohnung +3.
Geloggt wird mit je 1/2; bewertet werden soll die Politik „Aktion 0 in Zelle 0, Aktion 1 in Zelle 1“ (Weg 0,1). Wahrer Wert: −1 + 3/2 = 1/2.
"""

from fractions import Fraction as F
from itertools import product
from types import SimpleNamespace

import numpy as np

GAMMA = F(1, 2)
BELOHNUNG = {(0, 0): F(-1), (0, 1): F(0), (1, 0): F(-1), (1, 1): F(3)}
B = F(1, 2)
ZIEL_AKTION = {0: 0, 1: 1}
WAHR = BELOHNUNG[(0, ZIEL_AKTION[0])] + GAMMA * BELOHNUNG[(1, ZIEL_AKTION[1])]
PROTOKOLL = ((0, 0), (0, 1), (1, 1))          # drei geloggte Fahrten (Aktion in Zelle 0, Aktion in Zelle 1)


def ertrag(weg):
    return BELOHNUNG[(0, weg[0])] + GAMMA * BELOHNUNG[(1, weg[1])]


def gewicht(weg, schritte=2):
    """Π π/b über die ersten `schritte` Schritte."""
    rho = F(1)
    for zelle in range(schritte):
        rho *= (F(1) / B) if weg[zelle] == ZIEL_AKTION[zelle] else F(0)
    return rho


def exakte_momente():
    """(E[ρG], Var(ρG)) über alle vier gleich wahrscheinlichen Wege."""
    wege = list(product((0, 1), repeat=2))
    m1 = sum(F(1, 4) * gewicht(w) * ertrag(w) for w in wege)
    m2 = sum(F(1, 4) * (gewicht(w) * ertrag(w)) ** 2 for w in wege)
    return m1, m2 - m1 ** 2


def schaetzer(protokoll=PROTOKOLL):
    """IS, WIS, PDIS, PDWIS, FQE, DR für das Protokoll, in Brüchen (FQE und DR: Zählmodell aus allen Fahrten, DR ohne Aufteilen)."""
    n = len(protokoll)
    IS = sum(gewicht(w) * ertrag(w) for w in protokoll) / n
    WIS = sum(gewicht(w) * ertrag(w) for w in protokoll) / sum(gewicht(w) for w in protokoll)
    PDIS = sum(gewicht(w, 1) * BELOHNUNG[(0, w[0])] + GAMMA * gewicht(w, 2) * BELOHNUNG[(1, w[1])] for w in protokoll) / n
    PDWIS = (sum(gewicht(w, 1) * BELOHNUNG[(0, w[0])] for w in protokoll) / sum(gewicht(w, 1) for w in protokoll)
             + GAMMA * sum(gewicht(w, 2) * BELOHNUNG[(1, w[1])] for w in protokoll) / sum(gewicht(w, 2) for w in protokoll))
    belege = {}
    for w in protokoll:
        belege.setdefault((0, w[0]), []).append(BELOHNUNG[(0, w[0])])
        belege.setdefault((1, w[1]), []).append(BELOHNUNG[(1, w[1])])
    r = {k: sum(v) / len(v) for k, v in belege.items()}
    FQE = r[(0, ZIEL_AKTION[0])] + GAMMA * r[(1, ZIEL_AKTION[1])]
    DR = FQE                                   # das Modell trifft jeden Beleg exakt, die Korrektur ist 0
    return {"IS": IS, "WIS": WIS, "PDIS": PDIS, "PDWIS": PDWIS, "FQE": FQE, "DR": DR}


def instanz_und_daten(protokoll=PROTOKOLL):
    """Dieselbe Welt für die Bewertungsroutinen der Demo: (inst, D, b, pit); Zelle 2 ist das Ende."""
    inst = SimpleNamespace(S=3, gamma=float(GAMMA), bel=SimpleNamespace(schritt=-1.0), welt=SimpleNamespace(endzustand=np.array([False, False, True]), start=0))
    n = len(protokoll)
    D = dict(s=np.array([[0, 1]] * n), a=np.array([list(w) for w in protokoll]), s2=np.array([[1, 2]] * n), v=np.ones((n, 2), dtype=bool),
             r=np.array([[float(BELOHNUNG[(0, w[0])]), float(BELOHNUNG[(1, w[1])])] for w in protokoll]))
    b = np.zeros((3, 4))
    b[:, 0] = b[:, 1] = 0.5
    pit = np.zeros((3, 4))
    pit[0, ZIEL_AKTION[0]] = 1.0
    pit[1, ZIEL_AKTION[1]] = 1.0
    pit[2, 0] = 1.0
    return inst, D, b, pit
