"""Handinstanz in Brüchen (drei Zellen, zwei Schritte, γ = 1/2) und dieselbe Welt durch die Bewertungsroutinen der Demo."""

from fractions import Fraction as F
from itertools import product

import numpy as np
import pytest

import pot_hand as H
import pot_schaetzer as S

SOLL = {"IS": F(2, 3), "WIS": F(1, 2), "PDIS": F(2, 3), "PDWIS": F(1, 2), "FQE": F(1, 2), "DR": F(1, 2)}


def test_wahrer_wert_ist_ein_halb():
    assert H.WAHR == F(1, 2)


def test_die_vier_ertraege_und_das_gewicht():
    assert [H.ertrag(w) for w in product((0, 1), repeat=2)] == [F(-3, 2), F(1, 2), F(-1, 2), F(3, 2)]
    assert [H.gewicht(w) for w in product((0, 1), repeat=2)] == [0, 4, 0, 0]
    assert H.gewicht((0, 0), 1) == 2                                     # nach dem ersten Schritt noch passend


def test_is_ist_unverzerrt_und_die_varianz_eines_wegs_ist_drei_viertel():
    mittel, varianz = H.exakte_momente()
    assert mittel == H.WAHR
    assert varianz == F(3, 4)


@pytest.mark.parametrize("name", list(SOLL))
def test_schaetzer_in_bruechen(name):
    assert H.schaetzer()[name] == SOLL[name]


@pytest.mark.parametrize("faltung", [False, True])
def test_die_routinen_der_demo_liefern_dieselben_zahlen(faltung):
    inst, D, b, pit = H.instanz_und_daten()
    e = S.alle(inst, D, b, pit, h=2, faltung=faltung)
    for name, wert in SOLL.items():
        assert e[name] == pytest.approx(float(wert), abs=1e-12), name


def test_dr_korrigiert_ein_falsches_modell_ueber_alle_wege():
    """Protokoll = alle vier Wege einmal (IS-Gewichte passen genau): mit dem Modell „alles 0“ ist DR gleich IS, also der wahre Wert."""
    protokoll = tuple(product((0, 1), repeat=2))
    inst, D, b, pit = H.instanz_und_daten(protokoll)
    rho = S.gewichte(D, b, pit)
    null = (np.zeros((3, 3)), np.zeros((3, 3, 4)))
    dr = S.dr_wert(inst, D, rho, pit, 2, anpassen=lambda idx: null, faltung=False)
    assert dr == pytest.approx(float(H.WAHR), abs=1e-12)
    rd = D["r"][:, :2] * np.array([1.0, 0.5])
    assert S.is_wert(rho, rd, 2) == pytest.approx(float(H.WAHR), abs=1e-12)


def test_gewicht_null_in_der_loggenden_politik_ist_ein_fehler():
    inst, D, b, pit = H.instanz_und_daten()
    b = b.copy()
    b[0, 0] = 0.0
    with pytest.raises(ValueError):
        S.gewichte(D, b, pit)
