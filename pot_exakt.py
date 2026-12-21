"""Exakte Größen ohne Stichprobe: die Streuung des IS-Schätzers per Rückwärtsrechnung, die mittlere Weglänge und die Entfernung zweier Politiken.

Je Episode: ρ = Π π/b, G = abgezinster Ertrag der ersten h Schritte. Gesucht ist Var_b(ρG) = E_b[(ρG)²] − V_h², V_h = Wert der Zielpolitik (Horizont h).
Rückwärtsrechnung über (Schritt, Zustand) mit den Momenten Y = E_b[ρ²], X = E_b[ρ²G], U = E_b[ρ²G²].
Der IS-Schätzer über E Episoden hat Varianz Var/E; E = N / mittlere Episodenlänge unter b (exakt, höchstens 64).
"""

import numpy as np

import rw_logdaten as L

T_EPISODE = 64


def momente(welt, rtab, gamma, b, pit, h):
    """Rückgabe (V_h am Start, Var je Episode, E_b[ρ²] am Start). rtab (S, 4d): Belohnung je tatsächlicher Richtung; b, pit (S, 4)."""
    S = welt.n
    W = welt.W
    bew = welt.bewegung
    end = welt.endzustand
    rho = np.where(b > 0, pit / np.where(b > 0, b, 1.0), 0.0)
    Y, X, U, V = np.ones(S), np.zeros(S), np.zeros(S), np.zeros(S)
    wb = b * rho ** 2
    for _ in range(h):
        Yn, Xn, Un, Vn = Y[bew], X[bew], U[bew], V[bew]
        Ya = Yn @ W.T
        Xa = (rtab * Yn + gamma * Xn) @ W.T
        Ua = (rtab ** 2 * Yn + 2.0 * gamma * rtab * Xn + gamma ** 2 * Un) @ W.T
        Va = (rtab + gamma * Vn) @ W.T
        Yneu = (wb * Ya).sum(axis=1)
        Xneu = (wb * Xa).sum(axis=1)
        Uneu = (wb * Ua).sum(axis=1)
        Vneu = (pit * Va).sum(axis=1)
        Y = np.where(end, 1.0, Yneu)
        X, U, V = np.where(end, 0.0, Xneu), np.where(end, 0.0, Uneu), np.where(end, 0.0, Vneu)
    st = welt.start
    return float(V[st]), float(U[st] - V[st] ** 2), float(Y[st])


def mittlere_laenge(welt, pi, h=T_EPISODE):
    """Erwartete Zahl der Übergänge je Episode unter der Politik pi (S, 4), höchstens h."""
    Pp = np.einsum("sa,sat->st", pi, welt.P)
    d = np.zeros(welt.n)
    d[welt.start] = 1.0
    laenge = 0.0
    for _ in range(h):
        laenge += float(d[~welt.endzustand].sum())
        d = d @ Pp
        d[welt.endzustand] = 0.0
    return laenge


def streuung(varianz, laenge_b, n, spanne):
    """Normierte Standardabweichung des IS-Schätzers über einen Datensatz mit n Übergängen."""
    return float(np.sqrt(varianz / (n / laenge_b)) / spanne)


def tv_abstand(inst, b, pit):
    """Mittlere Gesamtvariation zwischen Zielpolitik und loggender Politik, gewichtet mit den abgezinsten Besuchen der loggenden Politik."""
    d = L.besuche_abgezinst(inst, b)
    d = d / d.sum()
    return float((d * 0.5 * np.abs(pit - b).sum(axis=1)).sum())


def groesstes_verhaeltnis(inst, b, pit):
    """Größtes π(a|s)/b(a|s) über alle Nicht-Endzustände."""
    return float((pit / b)[inst.nz].max())


def renyi2(inst, b, pit):
    """Rényi-2-Maß je Schritt: besuchsgewichtetes Mittel von Σ_a π²/b (1 = gleiche Politiken, größer = weiter weg)."""
    d = L.besuche_abgezinst(inst, b)
    d = d / d.sum()
    return float((d * (pit ** 2 / b).sum(axis=1)).sum())


def gewichtetes_mass(b, pit):
    """Die Politik q = π²/b je Zustand (normiert), unter der das zweite Moment E_b[ρ²] entsteht."""
    q = pit ** 2 / b
    return q / q.sum(axis=1, keepdims=True)


def zelle(inst, b, pit, h=T_EPISODE):
    """Alle exakten Größen einer Zelle (Labyrinth, loggende Politik, Zielpolitik) für Belohnung A und B (B: je Übergang +1)."""
    w = inst.welt
    va = momente(w, inst.Rtab, inst.gamma, b, pit, h)
    vb = momente(w, inst.Rtab + 1.0, inst.gamma, b, pit, h)
    return {"wahr_a": va[0], "var_a": va[1], "wahr_b": vb[0], "var_b": vb[1], "laenge_b": mittlere_laenge(w, b, h),
            "laenge_pi": mittlere_laenge(w, pit, h), "laenge_q": mittlere_laenge(w, gewichtetes_mass(b, pit), h),
            "tv": tv_abstand(inst, b, pit), "maxr": groesstes_verhaeltnis(inst, b, pit), "renyi2": renyi2(inst, b, pit)}


def spanne_exakt(inst, h=T_EPISODE, belohnung_b=False):
    """V_h(Experte) − V_h(Zufall), Belohnung A oder B."""
    rtab = inst.Rtab + 1.0 if belohnung_b else inst.Rtab
    oben = momente(inst.welt, rtab, inst.gamma, inst.expert_det, inst.expert_det, h)[0]
    unten = momente(inst.welt, rtab, inst.gamma, inst.zufall, inst.zufall, h)[0]
    return oben - unten
