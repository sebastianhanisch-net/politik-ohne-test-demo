"""Grenzfälle: äußerste Zufalls-Seeds, beide Rauschstufen, alle Datenlagen, kleinste Datenmenge."""

import numpy as np
import pytest

import pot_constants as C
import pot_daten as Da
import pot_live as Lv


@pytest.mark.parametrize("seed", [C.SEED_MIN, C.SEED_MAX])
@pytest.mark.parametrize("eps_b", C.EPS_B_WERTE)
def test_live_datensaetze_an_den_grenzen(seed, eps_b):
    d = Lv.datensaetze(seed, eps_b, min(C.N_WERTE), anzahl=2)
    assert all(np.isfinite(v).all() for v in d["fehler"].values())
    assert all(np.isfinite(x) and x > 0 for x in d["exakt"])
    assert all(np.isfinite(v) for e in d["erster"] for v in e.values())


@pytest.mark.parametrize("art", C.ARTEN)
def test_kandidaten_tabelle_fuer_jede_datenlage(art):
    zeilen, wahl = Lv.kandidaten_tabelle(C.SEED_MIN, art, min(C.N_AUSWAHL))
    assert [z["kandidat"] for z in zeilen] == [n for n, _ in C.KANDIDATEN]
    assert set(wahl) == set(C.VERFAHREN)
    for w in wahl.values():
        assert w["top"] and all(0 <= i < len(C.KANDIDATEN) for i in w["top"]) and 1 <= w["gleich"] <= len(w["top"]) and np.isfinite(w["gap"])


@pytest.mark.parametrize("seed", [C.SEED_MIN, 1, 4711, C.SEED_MAX])
def test_jede_welt_hat_eine_positive_spanne(seed):
    assert Da.normierung(Da.welt(seed)) > 0


def test_verhalten_ohne_einzelne_wahrscheinlichkeit_ist_ein_fehler():
    with pytest.raises(ValueError):
        Da.verhalten(Da.welt(100), "mix", 1)
