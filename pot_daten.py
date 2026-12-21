"""Brücke zum gemeinsamen Datenkern (`rw_logdaten`): Welten, Logdaten und die Zielpolitiken dieser Demo. Der Kern bleibt unverändert."""

from functools import lru_cache

import numpy as np

import pot_constants as C
import rw_logdaten as L


@lru_cache(maxsize=256)
def welt(seed):
    """Lagerroboter-Welt 8×8 mit Regalen, Rutschen 0,1, Belohnung A (Schritt −1, Ziel +10, γ = 0,99)."""
    return L.Inst(C.ZEILEN, int(seed), C.RUTSCHEN)


def experte_mit_rauschen(inst, eps):
    """(S, 4): mit Wahrscheinlichkeit eps eine gleichverteilte Aktion, sonst die beste Aktion."""
    return L.eps_experte(inst, eps)


def verhalten(inst, art, seed):
    """Die loggende Politik der Datenlage (nur zufall, experte, schlecht: dort ist die Wahrscheinlichkeit je Aktion eine einzige Zahl)."""
    pis, mix = L.verhalten(inst, art, seed, eps=C.EPS_EXPERTE, q=C.Q_SCHLECHT)
    if mix is not None:
        raise ValueError("Für diese Datenlage gibt es keine einzelne Verhaltenswahrscheinlichkeit je Aktion.")
    return pis[0]


def logdaten(inst, b, n, seed):
    """Logdaten (ganze Episoden bis mindestens n Übergänge, höchstens 64 Schritte je Episode) aus der Politik b."""
    return L.logdaten(inst, [b], n, int(seed))


def daten_seed(regel, lab):
    """Daten-Seed = faktor · Labyrinth + verschiebung."""
    faktor, plus = regel
    return faktor * int(lab) + plus


def normierung(inst, h=C.HORIZONT):
    """V(Experte) − V(Zufall) über h Schritte: die Spanne, mit der die Fehler normiert werden."""
    return inst.wert(inst.expert_det, h) - inst.wert(inst.zufall, h)


def stabile_hash_kurz(D):
    """Kurzform der Prüfsumme der ersten 100 Übergänge (nur für Tests)."""
    return L.pruefsumme(D, 100)[:16]


def uebergaenge(D):
    """Zahl der Übergänge im Datensatz."""
    return int(np.asarray(D["v"]).sum())
