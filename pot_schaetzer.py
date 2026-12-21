"""Bewertung einer Zielpolitik aus Logdaten: IS, WIS, PDIS, PDWIS, FQE (Zählmodell) und DR (doppelt robust), Horizont h.

Voraussetzungen: die Wahrscheinlichkeiten b(a|s) der loggenden Politik sind bekannt und in jedem besuchten (s, a) größer als 0; Belohnungen und Zustände sind beobachtet.
Gewicht einer Episode bis Schritt t: ρ_t = Π_{k ≤ t} π(a_k|s_k) / b(a_k|s_k) (nach dem Ende bleibt ρ konstant), Ertrag G = Σ_t γ^t r_t.
"""

import numpy as np

import rw_logdaten as L


def gewichte(D, b, pit):
    """ρ (E, T): kumuliertes Produkt π/b je Episode und Schritt."""
    s, a, v = D["s"], D["a"], D["v"]
    nenner = b[s, a]
    if np.any(nenner[v] <= 0):
        raise ValueError("b(a|s) muss für jede geloggte Aktion größer als 0 sein.")
    w = np.where(v, pit[s, a] / np.where(nenner > 0, nenner, 1.0), 1.0)
    return np.cumprod(w, axis=1)


def _abgezinst(D, h, gamma):
    return D["r"][:, :h] * (gamma ** np.arange(h))[None, :]


def is_wert(rho, rd, h):
    """IS: Mittel über die Episoden von ρ_h · G."""
    return float((rho[:, h - 1] * rd.sum(axis=1)).mean())


def wis_wert(rho, rd, h):
    """WIS: wie IS, aber durch die Summe der Gewichte geteilt; ohne passende Episode (Summe 0) der mittlere Ertrag der Logs."""
    rl = rho[:, h - 1]
    nenner = float(rl.sum())
    g = rd.sum(axis=1)
    return float((rl * g).sum() / nenner) if nenner > 0 else float(g.mean())


def pdis_wert(rho, rd, h):
    """PDIS: jeder Schritt wird nur mit dem Gewicht bis zu diesem Schritt multipliziert."""
    return float((rho[:, :h] * rd).sum(axis=1).mean())


def pdwis_wert(rho, rd, h):
    """PDWIS: PDIS, je Schritt durch die Summe der Gewichte geteilt."""
    rh = rho[:, :h]
    zaehler, nenner = (rh * rd).sum(axis=0), rh.sum(axis=0)
    return float(np.where(nenner > 0, zaehler / np.maximum(nenner, 1e-300), 0.0).sum())


def fqe_wert(inst, D, pit, h, modell=None):
    """FQE: Wert der Zielpolitik im Zählmodell der Logs, Rückwärtsrechnung über h Schritte; unbelegte Paare bleiben stehen (Schrittbelohnung)."""
    M = L.zaehlmodell(inst, D) if modell is None else modell
    Vk, _ = L.fqe_horizont(inst, M, pit, h, "schleife")
    return float(Vk[h][inst.welt.start])


def dr_korrektur(inst, D, rho, h, Vk, Qk, episoden):
    """Modellwert am Start plus Mittel der gewichteten Modellfehler auf den angegebenen Episoden."""
    s, a, r, s2, v = (D[k][episoden, :h] for k in ("s", "a", "r", "s2", "v"))
    g = inst.gamma
    disc = g ** np.arange(h)
    t = np.arange(h)
    v_naechst = Vk[(h - t - 1)[None, :], s2]
    q_jetzt = Qk[(h - t)[None, :], s, a]
    korr = (disc[None, :] * rho[episoden, :h] * np.where(v, r + g * v_naechst - q_jetzt, 0.0)).sum(axis=1)
    return float((Vk[h][inst.welt.start] + korr).mean())


def dr_wert(inst, D, rho, pit, h, anpassen=None, faltung=True):
    """Doppelt robust: Modell aus der einen Hälfte der Episoden, Korrektur auf der anderen (2-fach kreuzvalidiert).

    anpassen(episoden) -> (Vk, Qk) liefert das Modell; Standard ist das Zählmodell. faltung=False: Modell und Korrektur auf allen Episoden."""
    if anpassen is None:
        def anpassen(idx):
            return L.fqe_horizont(inst, L.zaehlmodell(inst, D, idx), pit, h, "schleife")
    n = D["s"].shape[0]
    ep = np.arange(n)
    faelle = [(ep % 2 == 0, ep % 2 == 1), (ep % 2 == 1, ep % 2 == 0)] if faltung else [(ep >= 0, ep >= 0)]
    gesamt = 0.0
    for fit, anw in faelle:
        Vk, Qk = anpassen(np.flatnonzero(fit))
        gesamt += dr_korrektur(inst, D, rho, h, Vk, Qk, np.flatnonzero(anw)) / len(faelle)
    return gesamt


def alle(inst, D, b, pit, h=64, faltung=True, dr=True, fqe=True):
    """Alle Verfahren für die Zielpolitik pit (S, 4) aus Logs D der Politik b: dict Name -> Schätzwert."""
    rho = gewichte(D, b, pit)
    rd = _abgezinst(D, h, inst.gamma)
    out = {"IS": is_wert(rho, rd, h), "WIS": wis_wert(rho, rd, h), "PDIS": pdis_wert(rho, rd, h), "PDWIS": pdwis_wert(rho, rd, h)}
    if fqe:
        out["FQE"] = fqe_wert(inst, D, pit, h)
    if dr:
        out["DR"] = dr_wert(inst, D, rho, pit, h, faltung=faltung)
    return out
