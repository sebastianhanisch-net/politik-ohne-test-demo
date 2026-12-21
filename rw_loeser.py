"""Exakte Löser des Reward-Design-Kerns: Politik-Iteration, Wertiteration, Rückwärtsrechnung (endlicher Horizont) und Auswertung einer Politik unter einer
anderen (wahren) Belohnung. Alles tabellarisch, exakt (kein Stichprobenfehler), auch für p > 0.

Gleichstände: Toleranz TOL = 1e-9 (absolut), Tie-Break = kleinster Aktionsindex (N, O, S, W) unter allen Aktionen mit Q >= max - TOL.
Verfahren je Fall (nicht vermischen):
  gamma < 1, Horizont None   : Politik-Iteration (lineares System) oder Wertiteration
  Horizont T (gamma <= 1)    : Rückwärtsrechnung, zeitabhängige Politik pi_t (t = bereits gemachte Schritte); am Horizont ist der Restwert 0
  gamma = 1, Horizont None   : stochastischer kürzester Pfad; Politik-Iteration NUR ab einer eigentlichen Politik (Standard: kuerzeste_politik), sonst Fehler.
BLAS auf einen Thread stellen (OMP_NUM_THREADS=1): np.linalg.solve ist bei Überbuchung der Kerne sehr langsam (gemessen 1378 ms statt 1,6 ms)."""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from rw_welt import Belohnung, Welt, kuerzeste_politik

TOL = 1e-9


@dataclass
class Loesung:
    V: np.ndarray        # (S,) Wert
    Q: np.ndarray        # (S, 4)
    pi: np.ndarray       # (S,) Tie-Break-Politik (kleinster Index unter den optimalen)
    iterationen: int = 0


def greedy(Q: np.ndarray, tol: float = TOL) -> np.ndarray:
    """Fester Tie-Break: kleinster Aktionsindex unter allen Aktionen mit Q >= max - tol."""
    return (Q >= Q.max(axis=-1, keepdims=True) - tol).argmax(axis=-1)


def optimale_menge(Q: np.ndarray, tol: float = TOL) -> np.ndarray:
    return Q >= Q.max(axis=-1, keepdims=True) - tol


def _politik_matrix(pi: np.ndarray, S: int) -> np.ndarray:
    """int-Vektor (S,) oder Wahrscheinlichkeitsmatrix (S, 4) -> Wahrscheinlichkeitsmatrix (S, 4)."""
    pi = np.asarray(pi)
    if pi.ndim == 1:
        m = np.zeros((S, 4))
        m[np.arange(S), pi.astype(np.int64)] = 1.0
        return m
    return pi.astype(float)


def _system(welt: Welt, bel: Belohnung, pi, gamma: float):
    """P_pi (S, S) und r_pi (S,) für eine stationäre Politik."""
    pm = _politik_matrix(pi, welt.n)
    R = bel.erwartet(welt)
    Ppi = np.einsum("sa,sat->st", pm, welt.P)
    rpi = np.einsum("sa,sa->s", pm, R)
    return Ppi, rpi


def wert_stationaer(welt: Welt, bel: Belohnung, pi, gamma: Optional[float] = None) -> np.ndarray:
    """Wert V (S,) einer stationären Politik unter der Belohnung `bel`, unendlicher Horizont. gamma < 1: (I - gamma P) V = r. gamma = 1: Endzustände als
    Senke (V = 0), lösbar nur für eigentliche Politiken; sonst ValueError."""
    gamma = bel.gamma if gamma is None else gamma
    Ppi, rpi = _system(welt, bel, pi, gamma)
    S = welt.n
    if gamma < 1.0:
        return np.linalg.solve(np.eye(S) - gamma * Ppi, rpi)
    nn = np.flatnonzero(~welt.endzustand)
    M = np.eye(len(nn)) - Ppi[np.ix_(nn, nn)]
    try:
        v = np.linalg.solve(M, rpi[nn])
    except np.linalg.LinAlgError as e:
        raise ValueError("Politik ist uneigentlich (erreicht das Ziel nicht sicher).") from e
    # Eigentlich heißt: die erwartete Zahl der Besuche (M^-1 1) ist endlich und nichtnegativ
    besuche = np.linalg.solve(M, np.ones(len(nn)))
    if not np.all(np.isfinite(besuche)) or besuche.min() < -1e-7 or besuche.max() > 1e9:
        raise ValueError("Politik ist uneigentlich (erreicht das Ziel nicht sicher).")
    V = np.zeros(S)
    V[nn] = v
    return V


def politik_iteration(welt: Welt, bel: Belohnung, pi0: Optional[np.ndarray] = None, tol: float = TOL, max_iter: int = 500) -> Loesung:
    """Exakte Lösung für unendlichen Horizont (gamma < 1, oder gamma = 1 ab eigentlicher Politik pi0). Verbesserung nur, wenn Q der alten Aktion um mehr als
    tol unter dem Maximum liegt; dann kleinster Index unter den fast optimalen. Ergebnis-Politik `pi` ist die Tie-Break-Politik zu Q (kleinster Index)."""
    S = welt.n
    R = bel.erwartet(welt)
    gamma = bel.gamma
    if pi0 is None:
        pi = np.zeros(S, dtype=np.int64) if gamma < 1.0 else kuerzeste_politik(welt)
    else:
        pi = np.array(pi0, dtype=np.int64)
    ar = np.arange(S)
    it = 0
    for it in range(1, max_iter + 1):
        V = wert_stationaer(welt, bel, pi)
        Q = R + gamma * (welt.P @ V)
        Q[welt.endzustand, :] = 0.0
        best = Q.max(axis=1)
        change = Q[ar, pi] < best - tol
        if not change.any():
            break
        pi = pi.copy()
        pi[change] = (Q[change] >= best[change, None] - tol).argmax(axis=1)
    return Loesung(V, Q, greedy(Q, tol), it)


def wertiteration(welt: Welt, bel: Belohnung, tol: float = 1e-12, max_iter: int = 100000) -> Loesung:
    """Wertiteration für gamma < 1 (nur Gegenprobe zur Politik-Iteration; langsam bei gamma nahe 1)."""
    if bel.gamma >= 1.0:
        raise ValueError("Wertiteration braucht gamma < 1")
    R = bel.erwartet(welt)
    V = np.zeros(welt.n)
    it = 0
    for it in range(1, max_iter + 1):
        Q = R + bel.gamma * (welt.P @ V)
        Q[welt.endzustand, :] = 0.0
        Vn = Q.max(axis=1)
        if np.abs(Vn - V).max() < tol:
            V = Vn
            break
        V = Vn
    Q = R + bel.gamma * (welt.P @ V)
    Q[welt.endzustand, :] = 0.0
    return Loesung(V, Q, greedy(Q), it)


def rueckwaerts(welt: Welt, bel: Belohnung, T: Optional[int] = None):
    """Endlicher Horizont T: Rückwärtsrechnung. Rückgabe (Qs, V0) mit Qs[t] (S, 4) für t Schritte bereits gemacht (t = 0..T-1), V0 (S,) der Wert zu Beginn."""
    T = bel.horizont if T is None else T
    if T is None:
        raise ValueError("Horizont fehlt")
    R = bel.erwartet(welt)
    V = np.zeros(welt.n)
    Qs = [None] * T
    for t in range(T - 1, -1, -1):
        Q = R + bel.gamma * (welt.P @ V)
        Q[welt.endzustand, :] = 0.0
        Qs[t] = Q
        V = Q.max(axis=1)
    return Qs, V


def zeitpolitik(Qs, tol: float = TOL) -> np.ndarray:
    """Tie-Break-Politik je Zeitpunkt: (T, S) int."""
    return np.array([greedy(Q, tol) for Q in Qs])


def bewerte(welt: Welt, bel_wahr: Belohnung, pi, T: Optional[int] = None, gamma: Optional[float] = None) -> np.ndarray:
    """Wert V (S,) der Politik `pi` unter der (wahren) Belohnung `bel_wahr`, exakt.
    pi: (S,) int, (S, 4) Wahrscheinlichkeiten (stationär), oder (T, S) / (T, S, 4) (zeitabhängig, braucht Horizont).
    T (oder bel_wahr.horizont): endlicher Horizont, Restwert 0. Sonst unendlich: gamma < 1 lineares System; gamma = 1 nur eigentliche Politiken."""
    gamma = bel_wahr.gamma if gamma is None else gamma
    T = bel_wahr.horizont if T is None else T
    pi = np.asarray(pi)
    zeitabh = (pi.ndim == 2 and pi.dtype.kind in "iu") or pi.ndim == 3
    if T is None:
        if zeitabh:
            raise ValueError("zeitabhängige Politik braucht einen Horizont")
        return wert_stationaer(welt, bel_wahr, pi, gamma)
    R = bel_wahr.erwartet(welt)
    V = np.zeros(welt.n)
    ar = np.arange(welt.n)
    Pp = None
    for t in range(T - 1, -1, -1):
        if zeitabh:
            pt = pi[min(t, len(pi) - 1)]
            pm = _politik_matrix(pt, welt.n)
            V = (pm * (R + gamma * (welt.P @ V))).sum(axis=1)
        else:
            if Pp is None:
                pm = _politik_matrix(pi, welt.n)
                Pp = (np.einsum("sa,sat->st", pm, welt.P), np.einsum("sa,sa->s", pm, R))
            V = Pp[1] + gamma * (Pp[0] @ V)
        V = np.where(welt.endzustand, 0.0, V)
    return V


def pfad(welt: Welt, pi, maximal: int = 2000):
    """Weg einer stationären Politik für p = 0 (Zustandsfolge) und Ausgang: 'ende' (Endzustand erreicht), 'kreis' (Zustand wiederholt oder Grenze)."""
    pi = np.asarray(pi)
    s = welt.start
    weg = [s]
    gesehen = {s}
    for _ in range(maximal):
        if welt.endzustand[s]:
            return weg, "ende"
        s = int(welt.bewegung[s, int(pi[s])])
        weg.append(s)
        if s in gesehen and not welt.endzustand[s]:
            return weg, "kreis"
        gesehen.add(s)
    return weg, "kreis"


def pfad_zeit(welt: Welt, Qs, tol: float = TOL):
    """Weg einer zeitabhängigen optimalen Politik für p = 0 (Tie-Break kleinster Index). Rückgabe (Weg, Ausgang 'ende' | 'horizont')."""
    s = welt.start
    weg = [s]
    for Q in Qs:
        if welt.endzustand[s]:
            return weg, "ende"
        a = int(greedy(Q[s], tol))
        s = int(welt.bewegung[s, a])
        weg.append(s)
    return weg, ("ende" if welt.endzustand[s] else "horizont")


def absorption(welt: Welt, pi, ziel: Optional[np.ndarray] = None, quadrierungen: int = 13) -> np.ndarray:
    """Wahrscheinlichkeit je Startzustand, in einem der Zielzustände (Standard: nur das Ziel; sonst bool-Maske) zu enden, unter einer stationären Politik.
    Rechnet P_pi^(2^k) (k Quadrierungen, Standard 8192 Schritte); Zustände, die nie enden (Kreisen), bekommen 0."""
    pm = _politik_matrix(pi, welt.n)
    A = np.einsum("sa,sat->st", pm, welt.P)
    for _ in range(quadrierungen):
        A = A @ A
    if ziel is None:
        return A[:, welt.ziel].copy()
    return A[:, np.asarray(ziel, dtype=bool)].sum(axis=1)


def besuche(welt: Welt, pi, T: int = 400) -> np.ndarray:
    """Erwartete Zahl der Besuche je Zustand (Start eingeschlossen, Endzustände mitgezählt nur beim Eintritt) in den ersten T Schritten ab dem Start;
    pi stationär (S,) / (S, 4) oder zeitabhängig (T, S)."""
    pi = np.asarray(pi)
    zeitabh = pi.ndim == 2 and pi.dtype.kind in "iu"
    d = np.zeros(welt.n)
    d[welt.start] = 1.0
    summe = d.copy()
    Pst = None
    for t in range(T):
        pm = _politik_matrix(pi[min(t, len(pi) - 1)] if zeitabh else pi, welt.n)
        Pp = np.einsum("sa,sat->st", pm, welt.P) if (zeitabh or Pst is None) else Pst
        Pst = Pp
        dn = d @ Pp
        summe += dn - np.where(welt.endzustand, d, 0.0)   # Endzustände zählen nur einmal
        d = dn
    return summe


def ankunft(welt: Welt, pi, T: int):
    """Exakt: (Wahrscheinlichkeit, bis T Schritte im Ziel zu enden; erwartete Ankunftszeit unter den Ankünften) für stationäre oder zeitabhängige Politik."""
    pi = np.asarray(pi)
    zeitabh = pi.ndim == 2 and pi.dtype.kind in "iu"
    d = np.zeros(welt.n)
    d[welt.start] = 1.0
    Pst = None
    zeit = 0.0
    for t in range(T):
        if zeitabh or Pst is None:
            pm = _politik_matrix(pi[min(t, len(pi) - 1)] if zeitabh else pi, welt.n)
            Pst = np.einsum("sa,sat->st", pm, welt.P)
        dn = d @ Pst
        neu = dn[welt.ziel] - d[welt.ziel]
        zeit += (t + 1) * neu
        d = dn
    pz = float(d[welt.ziel])
    return pz, (zeit / pz if pz > 0 else float("nan"))
