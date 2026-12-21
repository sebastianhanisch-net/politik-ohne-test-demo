"""Gemeinsamer Datenkern für Offline-Reinforcement-Learning im Lagerroboter-Labyrinth: Logdaten einer Verhaltenspolitik, Zählmodell, Planen im Zählmodell
(Fitted Q), Verhaltensklonen, exakte Bewertung und Kennzahlen der Lücke zwischen Daten und Politik.

Braucht nur numpy, hashlib und die Kerndateien rw_rng, rw_welt, rw_loeser (gemeinsam und unverändert unter diesen Namen mitkopieren).

Zufall nur SplitMix64 (rw_rng), zählerbasiert, je Zweck ein Strom. Der Wurf hängt nur von (Daten-Seed, Strom, Episode, Schritt) ab.
Zähleinheit: Übergänge (s, a, r, s2). Ein Datensatz besteht aus ganzen Episoden ab dem Start (Ende im Ziel oder nach 64 Schritten), bis mindestens N Übergänge erreicht sind.
Gleichstände: Aktionen mit Q >= Maximum - 1e-9 gelten als gleich; unter ihnen entscheidet der feste Schlüssel `prioritaet(inst, Daten-Seed)`, nie die Listenreihenfolge.
Exakt (ohne Stichprobe) sind V*, der Wert jeder Politik und damit der gap."""

import hashlib

import numpy as np

import rw_rng as rng
from rw_loeser import besuche, bewerte, optimale_menge, politik_iteration
from rw_welt import Belohnung, neue_welt, rutsch_richtung

STROM_AKT, STROM_RUT, STROM_MIX, STROM_TIE = 30, 31, 32, 33    # Aktion, Rutschen, Mischungsmünze, Gleichstandsschlüssel
STROM_BREITE = 41                                              # Parameter des breiten Rasters
STROM_FEHL_ART, STROM_FEHL_AKT = 50, 51                        # Geber mit Fehlern: Fehlerzustände, falsche Aktion (51 auch: schlechter Experte)

T_EPISODE = 64                    # Schritte je Episode, auch auf größeren Rastern
TOL = 1e-9
EPS_EXPERTE = 0.2
N_STUFEN = (500, 1000, 2000, 5000, 10000, 20000, 50000)
DATENLAGEN = ("zufall", "experte", "mix", "schlecht")
DATENARTEN = DATENLAGEN + ("fehl",)
BELOHNUNG_A = Belohnung()                  # Schritt -1, Ziel +10, gamma 0,99; Q in [-100, 9]
BELOHNUNG_B = Belohnung(schritt=0.0)       # Schritt  0, Ziel +10, gamma 0,99; Q in [0, 10]
_FELDER = ("s", "a", "r", "s2", "v")


# ---------------------------------------------------------------- Aufgabe

class Inst:
    """Eine Aufgabe: Welt, Belohnung, exakte Lösung, Zufallswert.

    zeilen, seed, p wie `neue_welt`; `welt` übergibt stattdessen eine fertige Welt (Handinstanzen). `bel` ist die Belohnung (Standard: BELOHNUNG_A)."""

    def __init__(self, zeilen=8, seed=0, p=0.1, bel=None, welt=None):
        if welt is None:
            welt = neue_welt(zeilen, seed=seed, p=p)
        else:
            zeilen, seed, p = welt.zeilen, welt.seed, welt.p
        self.zeilen, self.seed, self.p = zeilen, seed, p
        self.welt = w = welt
        self.bel = BELOHNUNG_A if bel is None else bel
        self.S = w.n
        self.gamma = self.bel.gamma
        lo = politik_iteration(w, self.bel)
        self.vstar_vec, self.qstar, self.pistar = lo.V, lo.Q, lo.pi
        self.vstar = float(lo.V[w.start])
        self.opt = optimale_menge(lo.Q)                                   # (S, 4) bool: optimale Aktionen
        self.nz = ~w.endzustand                                           # Nicht-Endzustände
        self.Rtab = self.bel.tabelle(w)
        self.zufall = np.full((self.S, 4), 0.25)
        self.vzufall = float(bewerte(w, self.bel, self.zufall)[w.start])
        self.spanne = self.vstar - self.vzufall
        self.vmin = self.bel.schritt / (1.0 - self.gamma)                 # untere Schranke jedes Q: A -100, B 0
        self.expert_det = np.zeros((self.S, 4))
        self.expert_det[np.arange(self.S), self.pistar] = 1.0

    def wert(self, pi, h=None):
        """Exakter Wert am Start; pi (S,) int oder (S, 4); h: endlicher Horizont (None: unendlich)."""
        bel = self.bel if h is None else self.bel.mit(horizont=int(h))
        return float(bewerte(self.welt, bel, pi)[self.welt.start])

    def gap(self, pi):
        """(V* - Wert) / (V* - Wert der Zufallspolitik), exakt am Start; 0 = optimal, 1 = so schlecht wie Zufall."""
        return (self.vstar - self.wert(pi)) / self.spanne

    def mit_belohnung(self, bel):
        """Dieselbe Welt mit anderer Belohnung (neu gelöst)."""
        return Inst(bel=bel, welt=self.welt)


def breite_parameter(i):
    """Breites Raster, Instanz i: (Zeilen 6..12, Rutschen 0..0,2). Labyrinth-Seed und Daten-Seed sind 1500 + i."""
    u = rng.uniform(4243, STROM_BREITE, i, np.arange(2))
    return 6 + int(u[0] * 7), float(0.2 * u[1])


def breite_instanz(i, bel=None):
    zeilen, p = breite_parameter(i)
    return Inst(zeilen, 1500 + i, p, bel)


# ---------------------------------------------------------------- Verhaltenspolitiken

def politik_matrix(pi, S):
    """int-Vektor (S,) -> (S, 4) mit 0/1; eine (S, 4)-Matrix wird unverändert (als float) zurückgegeben."""
    pi = np.asarray(pi)
    if pi.ndim == 1:
        m = np.zeros((S, 4))
        m[np.arange(S), pi.astype(np.int64)] = 1.0
        return m
    return pi.astype(float)


def _eps_politik(inst, pi_det, eps):
    """Mit Wahrscheinlichkeit eps gleichverteilte Aktion, sonst pi_det."""
    m = np.full((inst.S, 4), eps / 4.0)
    m[np.arange(inst.S), pi_det] += 1.0 - eps
    return m


def eps_experte(inst, eps=EPS_EXPERTE):
    return _eps_politik(inst, inst.pistar, eps)


def schlechter_experte(inst, q, seed, eps=EPS_EXPERTE):
    """Experte, der in einem Anteil q der Zustände eine feste, zufällig gezogene Aktion nimmt (sie kann zufällig richtig sein), danach eps-Rauschen."""
    ar = np.arange(inst.S)
    u = rng.uniform(seed, STROM_FEHL_AKT, 0, ar)
    ra = rng.ganzzahl(seed, STROM_FEHL_AKT, 1, ar, 4)
    return _eps_politik(inst, np.where(u < q, ra, inst.pistar), eps)


def experte_mit_fehlern(inst, delta, seed, eps=EPS_EXPERTE):
    """Experte, der in einem Anteil delta der Zustände eine feste, sicher falsche Aktion nimmt, danach eps-Rauschen."""
    ar = np.arange(inst.S)
    u = rng.uniform(seed, STROM_FEHL_ART, 0, ar)
    off = 1 + rng.ganzzahl(seed, STROM_FEHL_AKT, 0, ar, 3)
    return _eps_politik(inst, np.where(u < delta, (inst.pistar + off) % 4, inst.pistar), eps)


def verhalten(inst, art, seed, eps=EPS_EXPERTE, f=0.5, q=0.25, delta=0.15):
    """Verhaltenspolitik(en) der Datenart: (Liste von (S, 4)-Matrizen, Mischung je Episode oder None).

    zufall   gleichverteilt
    experte  eps-Experte
    mix      je Episode eine Münze: mit Anteil f eps-Experte, sonst zufällig
    schlecht schlechter_experte(q)
    fehl     experte_mit_fehlern(delta)
    `seed` ist der Daten-Seed (nur bei schlecht und fehl verwendet)."""
    if art == "zufall":
        return [inst.zufall], None
    if art == "experte":
        return [eps_experte(inst, eps)], None
    if art == "mix":
        f = float(f)
        return [eps_experte(inst, eps), inst.zufall], np.array([f, 1.0 - f])
    if art == "schlecht":
        return [schlechter_experte(inst, q, seed, eps)], None
    if art == "fehl":
        return [experte_mit_fehlern(inst, delta, seed, eps)], None
    raise ValueError(art)


# ---------------------------------------------------------------- Logdaten

def logdaten(inst, behav, N, seed, mix=None, T=T_EPISODE, chunk=256):
    """Logdaten aus Verhaltenspolitik(en). behav: Liste von (S, 4)-Matrizen; mix: Wahrscheinlichkeit je Episode (nur bei mehreren, Standard gleich).
    Rückgabe dict mit gepolsterten Feldern (E, T): s, a, r, s2, v (Schritt vorhanden), k (Nummer der Verhaltenspolitik je Episode, (E,)), N (Übergänge);
    E = kleinste Episodenzahl mit mindestens N Übergängen (die letzte Episode wird nicht abgeschnitten). Das Ergebnis hängt nicht von chunk ab."""
    w = inst.welt
    B = np.stack(behav)
    if mix is None:
        mix = np.full(len(behav), 1.0 / len(behav))
    cum = np.cumsum(mix)[:-1]
    teile, gesamt, e0 = [], 0, 0
    while gesamt < N:
        e = np.arange(e0, e0 + chunk, dtype=np.uint64)
        k = (rng.uniform(seed, STROM_MIX, 0, e)[:, None] >= cum[None, :]).sum(axis=1) if len(behav) > 1 else np.zeros(chunk, dtype=np.int64)
        s = np.full(chunk, w.start, dtype=np.int64)
        alive = np.ones(chunk, dtype=bool)
        St = np.zeros((chunk, T), dtype=np.int64)
        Ac = np.zeros((chunk, T), dtype=np.int64)
        Rw = np.zeros((chunk, T))
        S2 = np.zeros((chunk, T), dtype=np.int64)
        V = np.zeros((chunk, T), dtype=bool)
        for t in range(T):
            z = e * np.uint64(T) + np.uint64(t)
            a = rng.auswahl(seed, STROM_AKT, 0, z, B[k, s])
            u = rng.uniform(seed, STROM_RUT, 0, z)
            d = rutsch_richtung(a, u, w.p, w.rutschen)
            s2 = w.bewegung[s, d]
            St[:, t], Ac[:, t], S2[:, t], V[:, t] = s, a, s2, alive
            Rw[:, t] = np.where(alive, inst.Rtab[s, d], 0.0)
            alive = alive & ~w.endzustand[s2]
            s = np.where(alive, s2, s)
        teile.append((St, Ac, Rw, S2, V, k))
        gesamt += int(V.sum())
        e0 += chunk
    St, Ac, Rw, S2, V, k = (np.concatenate([x[i] for x in teile]) for i in range(6))
    cs = np.cumsum(V.sum(axis=1))
    E = int(np.searchsorted(cs, N)) + 1
    return dict(s=St[:E], a=Ac[:E], r=Rw[:E], s2=S2[:E], v=V[:E], k=k[:E], N=int(V[:E].sum()))


def daten(inst, art, N, seed, **parameter):
    """Logdaten der Datenart `art` (siehe `verhalten`, Parameter eps, f, q, delta) mit mindestens N Übergängen."""
    behav, mix = verhalten(inst, art, seed, **parameter)
    return logdaten(inst, behav, N, seed, mix=mix)


def kuerze(D, N):
    """Die ersten Episoden bis mindestens N Übergänge (gleich wie direkt mit N erzeugt)."""
    cs = np.cumsum(D["v"].sum(axis=1))
    E = int(np.searchsorted(cs, N)) + 1
    out = {key: D[key][:E] for key in _FELDER + ("k",)}
    out["N"] = int(out["v"].sum())
    return out


def teilmenge(D, episoden):
    """Nur die genannten Episoden (Indizes oder bool-Maske)."""
    out = {key: D[key][episoden] for key in _FELDER}
    if "k" in D:
        out["k"] = D["k"][episoden]
    out["N"] = int(out["v"].sum())
    return out


def haelfte(D, rest):
    """Episoden mit gerader (rest=0) oder ungerader (rest=1) Nummer."""
    return teilmenge(D, np.arange(D["s"].shape[0]) % 2 == rest)


def flach(D):
    """(s, a, r, s2) aller vorhandenen Übergänge, episodenweise der Reihe nach."""
    m = D["v"]
    return D["s"][m], D["a"][m], D["r"][m], D["s2"][m]


def daten_belohnung_b(D):
    """Daten unter BELOHNUNG_A in Daten unter BELOHNUNG_B umrechnen (je Übergang +1); Wege und Aktionen bleiben."""
    return dict(D, r=D["r"] + D["v"].astype(float))


def daten_aus_liste(uebergaenge):
    """Datensatz aus einer Liste (s, a, r, s2) als eine Episode (Handinstanzen)."""
    s, a, r, s2 = zip(*uebergaenge)
    n = len(uebergaenge)
    return dict(s=np.array([s], dtype=np.int64), a=np.array([a], dtype=np.int64), r=np.array([r], dtype=float), s2=np.array([s2], dtype=np.int64),
                v=np.ones((1, n), dtype=bool), k=np.zeros(1, dtype=np.int64), N=n)


def pruefsumme(D, n=100):
    """sha256 der ersten n Übergänge: Folge s, a (int64), r (float64), s2 (int64), little-endian."""
    s, a, r, s2 = flach(D)
    buf = b"".join(np.ascontiguousarray(x[:n], dtype=t).tobytes() for x, t in ((s, "<i8"), (a, "<i8"), (r, "<f8"), (s2, "<i8")))
    return hashlib.sha256(buf).hexdigest()


# ---------------------------------------------------------------- Zählmodell und Gleichstände

def zaehlmodell(inst, D, episoden=None):
    """dict n (S, 4) Belege je Paar, P (S, 4, S) Anteile der Folgezustände, R (S, 4) mittlere Belohnung. Unbelegte Paare: P und R sind 0."""
    S = inst.S
    if episoden is not None:
        D = teilmenge(D, episoden)
    s, a, r, s2 = flach(D)
    idx = s * 4 + a
    n = np.bincount(idx, minlength=S * 4).reshape(S, 4).astype(float)
    rs = np.bincount(idx, weights=r, minlength=S * 4).reshape(S, 4)
    cnt = np.bincount(idx * S + s2, minlength=S * 4 * S).reshape(S, 4, S).astype(float)
    nn = np.maximum(n, 1.0)
    return dict(n=n, P=cnt / nn[..., None], R=rs / nn)


def prioritaet(inst, seed):
    """Fester Zufalls-Schlüssel (S, 4) je (Zustand, Aktion); seed = Daten-Seed."""
    return rng.uniform(seed, STROM_TIE, 0, np.arange(inst.S * 4)).reshape(inst.S, 4)


def politik_aus_q(Q, prio, tol=TOL):
    """Gierige Politik (S,); unter allen Aktionen mit Q >= Maximum - tol entscheidet der größte Schlüssel. Auch für Q mit -inf."""
    return np.where(Q >= Q.max(axis=-1, keepdims=True) - tol, prio, -1.0).argmax(axis=-1)


# ---------------------------------------------------------------- Planen im Zählmodell

def loese_mdp(P, R, gamma, prio, max_iter=300):
    """Politik-Iteration für ein MDP (P (S, 4, S), R (S, 4)); Zeilen von P, die nicht auf 1 summieren, führen mit dem Rest in einen Endzustand mit Wert 0.
    Rückgabe (pi, V, Q); pi nach der Gleichstandsregel aus dem letzten Q."""
    S = P.shape[0]
    ar = np.arange(S)
    pi = prio.argmax(axis=1)
    eye = np.eye(S)
    V = Q = None
    for _ in range(max_iter):
        V = np.linalg.solve(eye - gamma * P[ar, pi], R[ar, pi])
        Q = R + gamma * (P @ V)
        best = Q.max(axis=1)
        aend = Q[ar, pi] < best - TOL
        if not aend.any():
            break
        neu = np.where(Q >= best[:, None] - TOL, prio, -1.0).argmax(axis=1)
        pi = np.where(aend, neu, pi)
    # Endgültige Politik immer nach dem festen Schlüssel, unabhängig vom Weg der Iteration
    return politik_aus_q(Q, prio), V, Q


def mdp_aus_modell(inst, M, tau=1, c=0.0, unseen="opt0"):
    """Planungs-MDP (P, R) aus dem Zählmodell.

    Paare mit n >= max(tau, 1): Modell, Belohnung R - c / sqrt(n). Übrige Paare:
      unseen="opt0"      Ende mit Wert 0 (Startwert 0)
      unseen=Zahl q0     Ende mit Wert q0 (Startwert q0)
      unseen="falle"     Ende mit Wert V_min (ausgeschlossen, solange belegte Paare darüber liegen)
      unseen="schleife"  bleibt stehen, Schrittbelohnung
    Endzustände: Wert 0."""
    n = M["n"]
    P = M["P"].copy()
    R = M["R"].copy()
    erlaubt = n >= max(tau, 1)
    if c > 0:
        R = R - c / np.sqrt(np.maximum(n, 1.0))
    dis = ~erlaubt
    P[dis] = 0.0
    if not isinstance(unseen, str):
        R[dis] = float(unseen)
    elif unseen == "opt0":
        R[dis] = 0.0
    elif unseen == "falle":
        R[dis] = inst.vmin
    elif unseen == "schleife":
        si, ai = np.nonzero(dis)
        P[si, ai, si] = 1.0
        R[dis] = inst.bel.schritt
    else:
        raise ValueError(unseen)
    end = inst.welt.endzustand
    P[end] = 0.0
    R[end] = 0.0
    return P, R


def plane(inst, M, prio, tau=1, c=0.0, unseen="opt0", deckel=False, tol=1e-11, max_iter=4000):
    """Exaktes Planen im Zählmodell; Rückgabe (pi (S,), V, Q).

    Batch-Q(0): unseen="opt0". Batch-Q(q0): unseen=q0. Batch-Q mit Schleife: unseen="schleife". Beschränkung tau: tau=..., unseen="falle".
    Pessimismus: c=..., unseen="falle". deckel=True (nur mit unseen="falle"): Wertiteration, in der jedes Q nach unten bei V_min gedeckelt wird, sodass
    kein belegtes Paar unter einem ausgeschlossenen liegt (tol, max_iter gelten nur hier)."""
    if not deckel:
        P, R = mdp_aus_modell(inst, M, tau, c, unseen)
        return loese_mdp(P, R, inst.gamma, prio)
    if unseen != "falle":
        raise ValueError("deckel=True gibt es nur mit unseen='falle'")
    n = M["n"]
    end = inst.welt.endzustand
    belegt = n >= max(tau, 1)
    R = np.where(belegt, M["R"] - c / np.sqrt(np.maximum(n, 1.0)), inst.vmin)
    P = np.where(belegt[..., None], M["P"], 0.0)
    P[end] = 0.0
    R[end] = 0.0
    P2 = P.reshape(-1, inst.S)
    g = inst.gamma
    V = np.zeros(inst.S)
    for _ in range(max_iter):
        Q = np.where(belegt, np.maximum(R + g * (P2 @ V).reshape(inst.S, 4), inst.vmin), inst.vmin)
        Q[end] = 0.0
        Vn = Q.max(axis=1)
        if np.abs(Vn - V).max() < tol:
            V = Vn
            break
        V = Vn
    Q = np.where(belegt, np.maximum(R + g * (P2 @ V).reshape(inst.S, 4), inst.vmin), inst.vmin)
    Q[end] = 0.0
    return politik_aus_q(Q, prio), V, Q


def fitted_q(inst, M, q0=0.0, tau=1, c=0.0, ausschluss=False, K=None, tol=1e-12, snaps=None):
    """Fitted Q Iteration im Zählmodell, Iteration für Iteration (für den Verlauf über k).

    ausschluss=False: Paare mit n < max(tau, 1) behalten den festen Wert q0 und gehen in das Maximum ein; Q beginnt überall bei q0.
    ausschluss=True:  harter Ausschluss: diese Paare haben Q = -inf und kommen nicht in das Maximum; ein Zustand ohne erlaubtes Paar hat den Wert V_min; Q beginnt bei 0.
    c: Abzug c / sqrt(n) je Backup. snaps: Iterationsnummern, deren Q zurückgegeben wird; dann läuft die Iteration bis K (Standard max(snaps)) ohne Abbruch,
    sonst bis die größte Änderung unter tol liegt (höchstens K, Standard 6000). Rückgabe dict Q, k (gerechnete Iterationen), snaps {k: Q}."""
    S = inst.S
    n = M["n"]
    end = inst.welt.endzustand
    P2 = M["P"].reshape(S * 4, S)
    upd = n >= max(1, tau)
    if ausschluss:
        fill = -np.inf
        Q = np.where(upd, 0.0, -np.inf)
    else:
        fill = q0
        Q = np.full((S, 4), float(q0))
    pen = c / np.sqrt(np.maximum(n, 1.0))
    snaps = None if snaps is None else set(snaps)
    if K is None:
        K = 6000 if snaps is None else max(snaps)
    out = {}
    k = 0
    for k in range(1, K + 1):
        V = Q.max(axis=1)
        V = np.where(np.isfinite(V), V, inst.vmin)
        V[end] = 0.0
        Qn = np.where(upd, M["R"] + inst.gamma * (P2 @ V).reshape(S, 4) - pen, fill)
        if snaps is not None and k in snaps:
            out[k] = Qn.copy()
        dq = np.abs(Qn[upd] - Q[upd]).max() if upd.any() else 0.0
        Q = Qn
        if dq < tol and snaps is None:
            break
    return dict(Q=Q, k=k, snaps=out)


def fixpunkt(inst, M, prio, q0=0.0, tau=1):
    """Konvergiertes Batch-Q(q0), exakt über das Ersatz-MDP: Rückgabe (pi, Q); Paare mit n < max(tau, 1) tragen in Q den Wert q0."""
    _, _, Q = plane(inst, M, prio, tau, 0.0, float(q0))
    Q = np.where(M["n"] >= max(tau, 1), Q, float(q0))
    return politik_aus_q(Q, prio), Q


def startwert(inst, Q):
    """max_a Q(Start, a); ohne erlaubte Aktion (alle -inf) V_min."""
    v = Q[inst.welt.start].max()
    return float(v) if np.isfinite(v) else float(inst.vmin)


def ueberschaetzung(inst, Q, prio):
    """max_a Q(Start, a) - wahrer Wert der gierigen Politik zu Q."""
    return startwert(inst, Q) - inst.wert(politik_aus_q(Q, prio))


def rand_zustaende(inst, Q, n, pi, tau=1, tol=1e-8):
    """bool (S,): Gleichstand am Rand. Der Wert des Zustands liegt bei V_min und die Politik wählt ein nicht erlaubtes (unbelegtes) Paar."""
    ar = np.arange(inst.S)
    return (np.abs(Q.max(axis=1) - inst.vmin) < tol) & (n[ar, pi] < max(tau, 1)) & ~inst.welt.endzustand


def referenz(inst, n, prio, tau=1):
    """Referenz: beste Politik, die nur Paare mit n >= max(tau, 1) wählt, geplant im WAHREN Modell (kein Schätzfehler). Nicht erlaubte Paare: Wert V_min.
    Keine obere Schranke für jede Politik. Rückgabe (pi, V, Q)."""
    w = inst.welt
    P = w.P.copy()
    R = inst.bel.erwartet(w).copy()
    dis = n < max(tau, 1)
    P[dis] = 0.0
    R[dis] = inst.vmin
    P[w.endzustand] = 0.0
    R[w.endzustand] = 0.0
    return loese_mdp(P, R, inst.gamma, prio)


# ---------------------------------------------------------------- Verhaltensklonen

def _zaehle(inst, D):
    s, a, _, _ = flach(D)
    return np.bincount(s * 4 + a, minlength=inst.S * 4).reshape(inst.S, 4)


def klonen(inst, D, prio, episoden=None):
    """Häufigste Aktion je Zustand; Gleichstand und nie gesehene Zustände nach dem festen Schlüssel."""
    if episoden is not None:
        D = teilmenge(D, episoden)
    n = _zaehle(inst, D)
    return np.where(n >= n.max(axis=1, keepdims=True), prio, -1.0).argmax(axis=1)


def klonen_stoch(inst, D):
    """(S, 4): beobachtete Häufigkeiten der Aktionen; nie gesehene Zustände gleichverteilt."""
    n = _zaehle(inst, D).astype(float)
    tot = n.sum(axis=1, keepdims=True)
    return np.where(tot > 0, n / np.maximum(tot, 1.0), 0.25)


# ---------------------------------------------------------------- Bewertung im Zählmodell (Fitted Q Evaluation)

def fqe(inst, M, pi, unseen="schleife", tau=1, c=0.0):
    """Wert der gegebenen Politik im Zählmodell, unendlicher Horizont: (V, Q). pi (S,) int oder (S, 4); unseen wie in `mdp_aus_modell`."""
    P, R = mdp_aus_modell(inst, M, tau, c, unseen)
    pi = np.asarray(pi)
    if pi.ndim == 1:
        ar = np.arange(inst.S)
        Ppi, Rpi = P[ar, pi], R[ar, pi]
    else:
        Ppi, Rpi = np.einsum("sa,sat->st", pi, P), (pi * R).sum(axis=1)
    V = np.linalg.solve(np.eye(inst.S) - inst.gamma * Ppi, Rpi)
    return V, R + inst.gamma * (P @ V)


def fqe_horizont(inst, M, pi, hmax, unseen="schleife"):
    """Endlicher Horizont: (Vk (hmax+1, S), Qk (hmax+1, S, 4)), Qk[k] = Q bei noch k Schritten. pi (S,) int oder (S, 4).
    Unbelegte Paare: "schleife" bleibt stehen (Schrittbelohnung), "opt0" Wert 0, "falle" Schritt * (1 - gamma^k) / (1 - gamma)."""
    if unseen not in ("schleife", "opt0", "falle"):
        raise ValueError(unseen)
    S, g = inst.S, inst.gamma
    pit = politik_matrix(pi, S)
    n, P, R = M["n"], M["P"], M["R"]
    dis = n < 1
    end = inst.welt.endzustand
    Vk = np.zeros((hmax + 1, S))
    Qk = np.zeros((hmax + 1, S, 4))
    schritt = inst.bel.schritt
    for k in range(1, hmax + 1):
        Q = R + g * (P @ Vk[k - 1])
        if unseen == "schleife":
            Q = np.where(dis, schritt + g * Vk[k - 1][:, None], Q)
        elif unseen == "opt0":
            Q = np.where(dis, 0.0, Q)
        else:
            Q = np.where(dis, schritt * (1.0 - g ** k) / (1.0 - g), Q)
        Q[end] = 0.0
        Qk[k] = Q
        Vk[k] = (pit * Q).sum(axis=1)
        Vk[k][end] = 0.0
    return Vk, Qk


# ---------------------------------------------------------------- Kennzahlen der Daten

def abdeckung(inst, n):
    """Anteil der (Zustand, Aktion)-Paare der Nicht-Endzustände mit mindestens einem Beleg. n = zaehlmodell(...)["n"]."""
    return float((n[inst.nz] > 0).mean())


def zustandsabdeckung(inst, n):
    """Anteil der Nicht-Endzustände mit mindestens einem Beleg."""
    return float((n.sum(axis=1)[inst.nz] > 0).mean())


def dichte(inst, N):
    """N / (4 * Zahl der Nicht-Endzustände): mittlere Übergänge je Paar, mit der Nenngröße N."""
    return float(N / (4 * inst.nz.sum()))


def opt_abdeckung(inst, n):
    """Anteil der Nicht-Endzustände, in denen mindestens eine optimale Aktion belegt ist."""
    return float((((n >= 1) & inst.opt).any(axis=1))[inst.nz].mean())


def besuche_abgezinst(inst, pi):
    """Abgezinste erwartete Besuche je Zustand ab dem Start (exakt, wahres Modell), Endzustände 0; pi (S,) int oder (S, 4)."""
    w = inst.welt
    Pp = np.einsum("sa,sat->st", politik_matrix(pi, inst.S), w.P)
    e0 = np.zeros(inst.S)
    e0[w.start] = 1.0
    d = np.linalg.solve(np.eye(inst.S) - inst.gamma * Pp.T, e0)
    return np.where(w.endzustand, 0.0, d)


def abdeckung_entlang_optimum(inst, n, tau=1):
    """Anteil der abgezinsten Besuche von pi*, deren Paar (s, pi*(s)) mindestens tau-mal belegt ist."""
    d = besuche_abgezinst(inst, inst.expert_det)
    ok = n[np.arange(inst.S), inst.pistar] >= tau
    tot = d.sum()
    return float((d * ok).sum() / tot) if tot > 0 else 1.0


def weg_budget(inst, n):
    """B = Summe d(s) / sqrt(n(s, pi*(s))) über die Zustände mit d > 1e-9 (d: abgezinste Besuche von pi*); nan, wenn dort ein Paar unbelegt ist.
    Der Zählabzug des optimalen Wegs ist c * B."""
    d = besuche_abgezinst(inst, inst.expert_det)
    nopt = n[np.arange(inst.S), inst.pistar]
    auf = d > 1e-9
    if (nopt[auf] < 1).any():
        return float("nan")
    return float((d[auf] / np.sqrt(nopt[auf])).sum())


# ---------------------------------------------------------------- Austrittsgrößen einer Politik

def luecken(inst, M, pi):
    """Anteile unbelegter Paare für die Politik pi (S,); dict:
    L     Anteil der Besuche von pi im WAHREN Modell (400 Schritte, ohne Endzustände), bei denen (s, pi(s)) unbelegt ist
    LZ    Anteil dieser Besuche in Zuständen mit mindestens einer unbelegten Aktion
    Ldat  dieselbe Frage, gewichtet mit den Zustandshäufigkeiten der Daten
    Luni  dieselbe Frage, gleich gewichtet über die Nicht-Endzustände"""
    nz = inst.nz
    n = M["n"]
    unbel = n[np.arange(inst.S), pi] == 0
    vis = besuche(inst.welt, pi, T=400)
    vis = np.where(nz, vis, 0.0)
    tot = vis.sum()
    L = float((vis * unbel).sum() / tot) if tot > 0 else 0.0
    LZ = float((vis * (n == 0).any(axis=1)).sum() / tot) if tot > 0 else 0.0
    ns = n.sum(axis=1) * nz
    Ldat = float((ns * unbel).sum() / ns.sum()) if ns.sum() > 0 else 0.0
    Luni = float(unbel[nz].mean())
    return dict(L=L, LZ=LZ, Ldat=Ldat, Luni=Luni)


def austritt(inst, M, pi, schritte=False):
    """X: Wahrscheinlichkeit, dass pi (S,) im ZÄHLMODELL vom Start aus vor einem Endzustand ein unbelegtes Paar wählt (14 Verdopplungen;
    schritte=True: zweiter Rechenweg mit 16 384 Einzelschritten)."""
    nz = inst.nz
    start = inst.welt.start
    luecke = (M["n"][np.arange(inst.S), pi] == 0) & nz
    if luecke[start]:
        return 1.0
    T = np.flatnonzero(nz & ~luecke)
    L = np.flatnonzero(luecke)
    rows = M["P"][T, pi[T]]
    A = rows[:, T]
    b = rows[:, L].sum(axis=1)
    i = list(T).index(start)
    if schritte:
        x = np.zeros(len(T))
        for _ in range(16384):
            x = b + A @ x
        return float(x[i])
    r = b
    for _ in range(14):
        r = r + A @ r
        A = A @ A
    return float(r[i])
