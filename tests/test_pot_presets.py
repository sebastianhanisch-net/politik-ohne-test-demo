"""Beispiele und Permalink: gültige Einstellungen, Einrasten, Unlesbares ignorieren, Beispiel setzt die Regler."""

import os

import pytest
from streamlit.testing.v1 import AppTest

import pot_constants as C
import pot_presets as P
from conftest import ROOT

APP = str(ROOT / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))


def _app(**query):
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    for k, v in query.items():
        at.query_params[k] = v
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_jedes_beispiel_hat_gueltige_werte():
    assert set(C.PRESETS) == set(C.PRESET_HELP) and C.DEFAULT_PRESET in C.PRESETS
    for werte in C.PRESETS.values():
        assert set(werte) == set(P.PRESET_KEYS)
        assert werte["eps_b"] in C.EPS_B_WERTE and werte["n"] in C.N_WERTE and werte["art"] in C.ARTEN and werte["n_auswahl"] in C.N_AUSWAHL
        assert C.SEED_MIN <= werte["seed"] <= C.SEED_MAX


def test_startwerte_sind_der_kernfall():
    at = _app()
    assert at.sidebar.selectbox(key="beispiel").value == C.DEFAULT_PRESET
    assert at.radio(key="eps_b_radio").value == 0.3 and at.radio(key="n_radio").value == 20000
    assert at.radio(key="art_radio").value == "experte" and at.radio(key="n_auswahl_radio").value == 2000
    assert at.sidebar.number_input(key="seed_input").value == C.DEFAULT_SEED


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_beispiel_setzt_die_regler(name):
    at = _app()
    if name != C.DEFAULT_PRESET:
        at.sidebar.selectbox(key="beispiel").set_value(name).run()
    assert not at.exception
    werte = C.PRESETS[name]
    assert at.radio(key="eps_b_radio").value == werte["eps_b"] and at.radio(key="n_radio").value == werte["n"]
    assert at.radio(key="art_radio").value == werte["art"] and at.radio(key="n_auswahl_radio").value == werte["n_auswahl"]


def test_permalink_wird_uebernommen_und_eingerastet():
    at = _app(eb="0.55", n="3000", art="Schlecht", na="9999", seed="12345")
    assert at.radio(key="eps_b_radio").value == 0.6 and at.radio(key="n_radio").value == 2000
    assert at.radio(key="art_radio").value == "schlecht" and at.radio(key="n_auswahl_radio").value == 10000
    assert at.sidebar.number_input(key="seed_input").value == C.SEED_MAX


def test_unlesbare_werte_werden_ignoriert():
    at = _app(eb="nan", n="abc", art="mix", na="inf", seed="x")
    assert at.radio(key="eps_b_radio").value == C.DEFAULT_EPS_B and at.radio(key="n_radio").value == C.DEFAULT_N
    assert at.radio(key="art_radio").value == C.DEFAULT_ART and at.radio(key="n_auswahl_radio").value == C.DEFAULT_N_AUSWAHL
    assert at.sidebar.number_input(key="seed_input").value == C.DEFAULT_SEED


def test_adresszeile_spiegelt_die_einstellungen():
    at = _app()
    assert {k: str(at.query_params[k][0] if isinstance(at.query_params[k], list) else at.query_params[k]) for k in ("eb", "n", "art", "na", "seed")} == {
        "eb": "0.3", "n": "20000", "art": "experte", "na": "2000", "seed": "908"}


def test_einrasten_bei_gleichstand_auf_den_kleineren_wert():
    assert P._naechster((1, 3))("2") == 1
    with pytest.raises(ValueError):
        P._naechster((1, 2))("inf")
