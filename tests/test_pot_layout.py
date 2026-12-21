"""Layout (DEMO-PLAYBOOK §2): fester Kopf, Beispiele oben in der Seitenleiste, jeder Regler steht in SETTING_SPECS, zwei Regler je Bild."""

import os

import pytest
from streamlit.testing.v1 import AppTest

import pot_constants as C
import pot_presets as P
from conftest import ROOT

APP = str(ROOT / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))
ANDERER_WERT = {"eps_b_radio": 0.6, "n_radio": 2000, "art_radio": "zufall", "n_auswahl_radio": 10000, "seed_input": 5001}


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_beispielauswahl_steht_oben_in_der_seitenleiste():
    at = _app()
    assert at.sidebar.selectbox(key="beispiel").options == [C.EIGENE_EINSTELLUNG, *C.PRESETS]
    assert [w.key for w in at.sidebar.selectbox][0] == "beispiel"


def test_titel_steht_im_festen_kopf():
    at = _app()
    assert "st-key-kopf" in " ".join(h.proto.body for h in at.get("html"))
    assert at.title[0].value


def test_jeder_regler_steht_in_setting_specs():
    at = _app()
    schluessel = {w.key for art in ("radio", "number_input", "selectbox", "slider", "select_slider") for w in getattr(at, art) if w.key}
    assert schluessel - {"beispiel"} == set(P.SETTING_SPECS) == set(ANDERER_WERT)


def test_zwei_regler_je_bild():
    at = _app()
    assert {w.key for w in at.main.radio} == {"eps_b_radio", "n_radio", "art_radio", "n_auswahl_radio"}
    assert [w.key for w in at.sidebar.number_input] == ["seed_input"]


@pytest.mark.parametrize("state_key", [k for k in P.SETTING_SPECS])
def test_die_auswahl_folgt_jedem_regler(state_key):
    """Nach einer Änderung zeigt die Auswahl das Beispiel mit genau diesen Werten, sonst „eigene Einstellung“."""
    at = _app()
    regler = at.sidebar.number_input(key=state_key) if state_key == "seed_input" else at.radio(key=state_key)
    regler.set_value(ANDERER_WERT[state_key]).run()
    assert not at.exception
    werte = {key: C.PRESETS[C.DEFAULT_PRESET][key] for key in P.PRESET_KEYS}
    werte[next(k for k, s in P.PRESET_KEYS.items() if s == state_key)] = ANDERER_WERT[state_key]
    soll = next((name for name, preset in C.PRESETS.items() if preset == werte), C.EIGENE_EINSTELLUNG)
    assert at.sidebar.selectbox(key="beispiel").value == soll


def test_beide_reiter_und_vier_abschnitte():
    at = _app()
    assert [t.label for t in at.tabs] == ["Wie schwer ist die Prüfung?", "Welche Politik wählen?"]
    assert [e.label for e in at.expander] == ["So funktioniert die Demo", "🔬 Fachteil: exakte Streuung, Entfernungsmaße, falsches Modell", "✍️ Rechnen von Hand",
                                              "🚧 Wo die Annahmen enden", "📐 Mathematische Formulierung"]
