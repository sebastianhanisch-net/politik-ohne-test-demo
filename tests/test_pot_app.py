"""Oberfläche (AppTest): jeder Regler an jedem Wert, Schalter, Live-Teile, Bilder."""

import os

import pytest
from streamlit.testing.v1 import AppTest

import pot_constants as C
import pot_evaluation as Ev
import pot_visualization as V
from conftest import ROOT

APP = str(ROOT / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _texte(at):
    return "\n".join([m.value for m in at.markdown] + [c.value for c in at.caption] + [i.value for i in at.info] + [w.value for w in at.warning])


def test_start_zeigt_die_kernbotschaft():
    text = _texte(_app())
    for stueck in ("Gleich weit weg heißt nicht gleich gut prüfbar", "8,3-mal", "2 438-mal", "39 statt 16", "Offline-Reinforcement-Learning"):
        assert stueck in text, stueck


@pytest.mark.parametrize("eps_b", C.EPS_B_WERTE)
@pytest.mark.parametrize("n", C.N_WERTE)
def test_reiter_eins_jede_einstellung(eps_b, n):
    at = _app()
    at.radio(key="eps_b_radio").set_value(eps_b)
    at.radio(key="n_radio").set_value(n).run()
    assert not at.exception
    assert Ev.urteil_richtung_zelle(eps_b, n)[1] in [w.value for w in at.warning]


@pytest.mark.parametrize("art", C.ARTEN)
@pytest.mark.parametrize("n", C.N_AUSWAHL)
def test_reiter_zwei_jede_einstellung(art, n):
    at = _app()
    at.radio(key="art_radio").set_value(art)
    at.radio(key="n_auswahl_radio").set_value(n).run()
    assert not at.exception
    urteil = Ev.urteil_auswahl_zelle(art, n)[1]
    assert urteil in [w.value for w in at.warning] + [i.value for i in at.info]


def test_schalter_und_live_teile():
    at = _app()
    for key in ("exakt_toggle", "live_toggle", "kandidaten_toggle"):
        at.toggle(key=key).set_value(True).run()
        assert not at.exception, key
    text = _texte(at)
    assert "Labyrinth 908" in text and "Daten-Seeds 3001 bis 3030" in text and "ein Datensatz, kein Befund" in text
    spalten = [list(t.value.columns) for t in at.table]
    assert any("wahrer gap" in s for s in spalten) and any("PDIS" in s for s in spalten)


def test_wuerfel_aendert_nur_die_live_teile():
    at = _app()
    vorher = at.warning[0].value
    at.sidebar.button[0].click().run()
    assert not at.exception
    assert at.sidebar.number_input(key="seed_input").value != C.DEFAULT_SEED or at.warning[0].value == vorher
    assert at.warning[0].value == vorher


def test_bild_richtung_mit_und_ohne_exakte_streuung():
    ohne, mit = V.fig_fehler(0.3, 20000, False), V.fig_fehler(0.3, 20000, True)
    assert [t.name for t in ohne.data[:4]] == [C.VERFAHREN_NAMEN[v] for v in V.LINIEN]
    assert len(mit.data) == len(ohne.data) + 1
    assert list(ohne.layout.yaxis.range) == list(V.Y_BEREICH) and list(mit.layout.yaxis.range) == list(V.Y_BEREICH_EXAKT)


def test_fester_bereich_enthaelt_alle_werte():
    import numpy as np
    for eps_b in C.EPS_B_WERTE:
        for n in C.N_WERTE:
            for v in V.LINIEN:
                for e in C.EPS_ZIEL:
                    wert = np.log10(Ev.fehler(eps_b, n, e, v)[0])
                    assert V.Y_BEREICH[0] <= wert <= V.Y_BEREICH[1], (eps_b, n, v, e)
            assert max(np.log10(Ev.streuung_exakt(eps_b, e, n)) for e in C.EPS_ZIEL) <= V.Y_BEREICH_EXAKT[1]


@pytest.mark.parametrize("art", C.ARTEN)
def test_bild_auswahl(art):
    fig = V.fig_auswahl(art, 2000)
    assert list(fig.data[0].x) == [C.VERFAHREN_NAMEN[v] for v in C.VERFAHREN_BILD]
    assert max(fig.data[0].y) < fig.layout.yaxis.range[1]
