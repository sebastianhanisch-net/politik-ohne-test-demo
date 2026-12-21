"""Die Rückwärtsrechnung gegen eine unabhängige Aufzählung aller Wege (2 × 2-Welt) und gegen eine Stichprobe."""

from functools import lru_cache

import numpy as np
import pytest

import pot_daten as Da
import pot_exakt as E
import pot_schaetzer as S
import rw_logdaten as L
import rw_welt as W


def _klein():
    """2 × 2 ohne Regale, Rutschen 0,2: Start unten links, Ziel oben rechts."""
    return L.Inst(welt=W.baue_welt(np.zeros((2, 2)), p=0.2))


def _politiken(inst):
    return Da.experte_mit_rauschen(inst, 0.3), Da.experte_mit_rauschen(inst, 0.6)


def _aufzaehlen(inst, b, pit, h):
    """(E[ρG], E[(ρG)²], mittlere Länge) über alle Wege; Belohnung aus der Geometrie: −1 je Schritt, +10 beim Betreten des Ziels."""
    w = inst.welt

    @lru_cache(maxsize=None)
    def rek(s, t, rho, G, disc):
        if t == h or w.endzustand[s]:
            return rho * G, (rho * G) ** 2, 0.0
        m1 = m2 = lang = 0.0
        for a in range(4):
            for s2 in np.flatnonzero(w.P[s, a] > 0):
                pr = b[s, a] * w.P[s, a, s2]
                r = -1.0 + (10.0 if (s2 == w.ziel and s != w.ziel) else 0.0)
                x, y, z = rek(int(s2), t + 1, rho * pit[s, a] / b[s, a], G + disc * r, disc * inst.gamma)
                m1 += pr * x
                m2 += pr * y
                lang += pr * (1.0 + z)
        return m1, m2, lang

    return rek(int(w.start), 0, 1.0, 0.0, 1.0)


@pytest.mark.parametrize("h", [3, 5])
def test_momente_gegen_aufzaehlung(h):
    inst = _klein()
    b, pit = _politiken(inst)
    v, var, _ = E.momente(inst.welt, inst.Rtab, inst.gamma, b, pit, h)
    m1, m2, _lang = _aufzaehlen(inst, b, pit, h)
    assert v == pytest.approx(m1, rel=1e-10)
    assert var == pytest.approx(m2 - m1 ** 2, rel=1e-9)
    assert v == pytest.approx(inst.wert(pit, h), rel=1e-10)


@pytest.mark.parametrize("h", [3, 5])
def test_mittlere_laenge_gegen_aufzaehlung(h):
    inst = _klein()
    b, _ = _politiken(inst)
    assert E.mittlere_laenge(inst.welt, b, h) == pytest.approx(_aufzaehlen(inst, b, b, h)[2], rel=1e-10)


def test_stichprobe_trifft_die_exakten_werte_bei_leichtem_schwanz():
    """300 000 Übergänge im Labyrinth 100: bei kleinem Unterschied der Politiken Mittel innerhalb 4 Standardfehlern, Varianz innerhalb 25 %."""
    inst = Da.welt(100)
    b = Da.experte_mit_rauschen(inst, 0.3)
    D = Da.logdaten(inst, b, 300_000, 777)
    G = (D["r"] * (inst.gamma ** np.arange(D["r"].shape[1]))[None, :]).sum(axis=1)
    for eps in (0.0, 0.1, 0.2):
        pit = Da.experte_mit_rauschen(inst, eps)
        v, var, _ = E.momente(inst.welt, inst.Rtab, inst.gamma, b, pit, 64)
        x = S.gewichte(D, b, pit)[:, -1] * G
        assert abs(x.mean() - v) < 4 * np.sqrt(var / len(x))
        assert x.var(ddof=1) == pytest.approx(var, rel=0.25)


def test_streuung_waechst_wie_eins_durch_wurzel_n():
    a = E.streuung(100.0, 20.0, 2000, 5.0)
    assert E.streuung(100.0, 20.0, 8000, 5.0) == pytest.approx(a / 2)


def test_spanne_ist_experte_minus_zufall():
    inst = Da.welt(100)
    assert E.spanne_exakt(inst) == pytest.approx(Da.normierung(inst), rel=1e-10)
    assert E.spanne_exakt(inst, belohnung_b=True) == pytest.approx(Da.normierung(inst.mit_belohnung(L.BELOHNUNG_B)), rel=1e-10)


def test_entfernung_zu_sich_selbst():
    inst = Da.welt(100)
    b = Da.experte_mit_rauschen(inst, 0.3)
    assert E.tv_abstand(inst, b, b) == pytest.approx(0.0, abs=1e-14)
    assert E.renyi2(inst, b, b) == pytest.approx(1.0, rel=1e-12)
    assert E.groesstes_verhaeltnis(inst, b, b) == pytest.approx(1.0, rel=1e-12)
    assert np.allclose(E.gewichtetes_mass(b, b), b)
