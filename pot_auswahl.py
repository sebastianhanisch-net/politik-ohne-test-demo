"""Eine Politik aus mehreren gelernten auswählen, ohne sie zu fahren.

Acht Kandidaten werden auf der einen Hälfte der Episoden gelernt (Planen im Zählmodell, unbelegte Paare verschieden behandelt) und auf der anderen Hälfte bewertet
(IS, WIS, PDIS, FQE, DR, Horizont 64). Gewählt wird die höchste Schätzung; Güte ist der gap der gewählten Politik, exakt bei unendlichem Horizont:
gap = (V*(Start) − V(Start)) / (V*(Start) − V_Zufall(Start)); 0 = optimal, 1 = so schlecht wie Zufall.
Gleichstand: Schätzungen höchstens 1e-9 unter dem Maximum. Die Demo zählt das Mittel über die gleich hoch geschätzten Kandidaten (Erwartungswert einer zufälligen
Wahl unter ihnen), damit keine Zahl an einem einzelnen Los oder an der Listenreihenfolge hängt. Die anderen Regeln (fester Zufallsschlüssel, erster, letzter) dienen dem Vergleich.
"""

import numpy as np

import pot_constants as C
import pot_daten as Da
import pot_schaetzer as S
import rw_logdaten as L
import rw_rng as rng


def kandidaten(inst, D_lernen, prio):
    """Acht deterministische Politiken aus dem Zählmodell der Lernhälfte: Q0 (unbelegt = Wert 0), ohne Abzug (nie Belegtes zählt −100), Abzug c/√n."""
    M = L.zaehlmodell(inst, D_lernen)
    pis = []
    for _, c in C.KANDIDATEN:
        if c is None:
            pis.append(L.plane(inst, M, prio, 1, 0.0, "opt0")[0])
        else:
            pis.append(L.plane(inst, M, prio, 1, c, "falle")[0])
    return pis


def schluessel(seed):
    """Fester Zufallsschlüssel je Kandidat (Strom 57, Daten-Seed)."""
    return rng.uniform(seed, C.STROM_AUSWAHL, 0, np.arange(len(C.KANDIDATEN)))


def beste(schaetzungen, tol=C.TOL_GLEICH):
    """Indizes aller Kandidaten, deren Schätzung höchstens tol unter dem Maximum liegt."""
    x = np.asarray(schaetzungen, dtype=float)
    return np.flatnonzero(x >= x.max() - tol)


def waehle(schaetzungen, gaps, tie, regel="zufall"):
    """gap der gewählten Politik unter der genannten Gleichstandsregel (zufall, erster, letzter, mittel = Erwartungswert)."""
    top = beste(schaetzungen)
    gaps = np.asarray(gaps, dtype=float)
    if regel == "zufall":
        return float(gaps[top[np.argmax(np.asarray(tie)[top])]])
    if regel == "erster":
        return float(gaps[top[0]])
    if regel == "letzter":
        return float(gaps[top[-1]])
    if regel == "mittel":
        return float(gaps[top].mean())
    raise ValueError(regel)


def politik_nummer(pis, pi):
    """Nummer des ersten Kandidaten mit genau derselben Politik (verschiedene Nummern = verschiedene Politiken)."""
    return next(j for j, p in enumerate(pis) if np.array_equal(p, pi))


def raenge(gaps):
    """Rang je Kandidat (1 = beste); gleiche gap-Werte behalten die Reihenfolge der Liste."""
    return np.argsort(np.argsort(gaps, kind="stable"), kind="stable") + 1


def labyrinth_messung(lab, art, n):
    """Ein Labyrinth, eine Datenlage, ein N: Liste je Kandidat mit gap und den Schätzungen unter Belohnung A und B.

    Die Daten werden mit der größten N-Stufe erzeugt und auf n gekürzt (ganze Episoden), dann in gerade (Lernen) und ungerade (Bewerten) Episoden geteilt."""
    inst = Da.welt(lab)
    sd = Da.daten_seed(C.SEED_AUSWAHL, lab)
    prio = L.prioritaet(inst, sd)
    b = Da.verhalten(inst, art, sd)
    D = L.kuerze(Da.logdaten(inst, b, max(C.N_AUSWAHL), sd), n)
    lernen, bewerten = L.haelfte(D, 0), L.haelfte(D, 1)
    pis = kandidaten(inst, lernen, prio)
    inst_b = inst.mit_belohnung(L.BELOHNUNG_B)
    bewerten_b = L.daten_belohnung_b(bewerten)
    zeilen = []
    for (name, _), pi in zip(C.KANDIDATEN, pis):
        pit = L.politik_matrix(pi, inst.S)
        z = {"kandidat": name, "politik": politik_nummer(pis, pi), "gap": float(inst.gap(pi))}
        for bel, ins, dat in (("A", inst, bewerten), ("B", inst_b, bewerten_b)):
            e = S.alle(ins, dat, b, pit, C.HORIZONT)
            for v in C.VERFAHREN:
                z[f"{v}_{bel}"] = e[v]
        zeilen.append(z)
    return zeilen
