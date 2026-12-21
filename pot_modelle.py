"""Zwei bewusst vereinfachte (falsche) Modelle und DR mit ihnen.

„ohne Rutschen“: je (Zustand, Aktion) nur der häufigste beobachtete Folgezustand. „Blöcke“: je 2×2 Zellen ein Zustand (das Ziel allein), Zielpolitik je Block besuchsgewichtet.
"""

from types import SimpleNamespace

import numpy as np

import pot_schaetzer as S
import rw_logdaten as L


def modell_ohne_rutschen(inst, D, episoden=None):
    """Zählmodell, in dem jedes belegte Paar mit Sicherheit in den häufigsten Folgezustand führt."""
    M = L.zaehlmodell(inst, D, episoden)
    am = M["P"].argmax(axis=2)
    P = np.zeros_like(M["P"])
    si, ai = np.nonzero(M["n"] >= 1)
    P[si, ai, am[si, ai]] = 1.0
    return dict(n=M["n"], P=P, R=M["R"])


def bloecke(inst):
    """(Block je Zustand, Zahl der Blöcke): 2×2 Zellen je Block, das Ziel ein eigener Block."""
    w = inst.welt
    blk = np.zeros(inst.S, dtype=np.int64)
    for s, (r, c) in enumerate(w.zellen):
        blk[s] = (r // 2) * ((w.spalten + 1) // 2) + c // 2
    kmax = int(blk.max()) + 1
    blk[w.ziel] = kmax
    return blk, kmax + 1


def modell_bloecke(inst, D, pit, blk, K, episoden=None):
    """Blockmodell: (Ersatz-Instanz mit K Zuständen, Zählmodell, Zielpolitik je Block)."""
    if episoden is not None:
        D = L.teilmenge(D, episoden)
    s, a, r, s2 = L.flach(D)
    idx = blk[s] * 4 + a
    n = np.bincount(idx, minlength=K * 4).reshape(K, 4).astype(float)
    rs = np.bincount(idx, weights=r, minlength=K * 4).reshape(K, 4)
    cnt = np.bincount(idx * K + blk[s2], minlength=K * 4 * K).reshape(K, 4, K).astype(float)
    nn = np.maximum(n, 1.0)
    M = dict(n=n, P=cnt / nn[..., None], R=rs / nn)
    ns = np.bincount(s, minlength=inst.S).astype(float)
    pb, summe = np.zeros((K, 4)), np.zeros(K)
    for st in range(inst.S):
        pb[blk[st]] += ns[st] * pit[st]
        summe[blk[st]] += ns[st]
    pb = np.where(summe[:, None] > 0, pb / np.maximum(summe, 1e-300)[:, None], 0.25)
    end = np.zeros(K, dtype=bool)
    end[blk[inst.welt.ziel]] = True
    ersatz = SimpleNamespace(S=K, gamma=inst.gamma, bel=inst.bel, welt=SimpleNamespace(endzustand=end))
    return ersatz, M, pb


def schaetzer_falsch(inst, D, b, pit, h=64):
    """FQE und DR mit den zwei falschen Modellen: dict FQE_ohne, DR_ohne, FQE_block, DR_block."""
    rho = S.gewichte(D, b, pit)
    out = {}
    Vk, _ = L.fqe_horizont(inst, modell_ohne_rutschen(inst, D), pit, h, "schleife")
    out["FQE_ohne"] = float(Vk[h][inst.welt.start])
    out["DR_ohne"] = S.dr_wert(inst, D, rho, pit, h, anpassen=lambda i: L.fqe_horizont(inst, modell_ohne_rutschen(inst, D, i), pit, h, "schleife"))
    blk, K = bloecke(inst)
    ersatz, M, pb = modell_bloecke(inst, D, pit, blk, K)
    Vb, _ = L.fqe_horizont(ersatz, M, pb, h, "schleife")
    out["FQE_block"] = float(Vb[h][blk[inst.welt.start]])

    def anpassen(i):
        e, Mf, pbf = modell_bloecke(inst, D, pit, blk, K, i)
        V, Q = L.fqe_horizont(e, Mf, pbf, h, "schleife")
        return V[:, blk], Q[:, blk, :]

    out["DR_block"] = S.dr_wert(inst, D, rho, pit, h, anpassen=anpassen)
    return out
