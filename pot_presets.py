"""Permalink (Begrenzen, Einrasten), Beispiele und Zufalls-Button (Standardmuster aus dem Demo-Portfolio)."""

import math
import random
from dataclasses import dataclass
from typing import Callable

import streamlit as st

import pot_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: Callable
    default: object
    lo: float | None = None
    hi: float | None = None


def _naechster(werte):
    """Auf den nächsten erlaubten Wert einrasten (kleinerer Wert bei Gleichstand); der Rückgabewert ist ein Element von `werte`."""
    def cast(value):
        x = float(value)
        if not math.isfinite(x):
            raise ValueError(value)
        return min(werte, key=lambda w: (abs(w - x), w))
    return cast


def _art(value):
    text = str(value).strip().lower()
    if text not in C.ARTEN:
        raise ValueError(value)
    return text


SETTING_SPECS = {
    "eps_b_radio": SettingSpec("eb", _naechster(C.EPS_B_WERTE), C.DEFAULT_EPS_B, C.EPS_B_WERTE[0], C.EPS_B_WERTE[-1]),
    "n_radio": SettingSpec("n", _naechster(C.N_WERTE), C.DEFAULT_N, C.N_WERTE[0], C.N_WERTE[-1]),
    "art_radio": SettingSpec("art", _art, C.DEFAULT_ART),
    "n_auswahl_radio": SettingSpec("na", _naechster(C.N_AUSWAHL), C.DEFAULT_N_AUSWAHL, C.N_AUSWAHL[0], C.N_AUSWAHL[-1]),
    "seed_input": SettingSpec("seed", int, C.DEFAULT_SEED, C.SEED_MIN, C.SEED_MAX),
}
PRESET_KEYS = {"eps_b": "eps_b_radio", "n": "n_radio", "art": "art_radio", "n_auswahl": "n_auswahl_radio", "seed": "seed_input"}


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, eingerastet und auf die Reglergrenzen begrenzt; Unlesbares wird ignoriert."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = spec.caster(qp[spec.url_param])
            except (ValueError, TypeError):
                continue
            if spec.lo is not None:
                value = max(spec.lo, value)
            if spec.hi is not None:
                value = min(spec.hi, value)
            st.session_state[state_key] = value
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def aktives_beispiel():
    """Name des Beispiels, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None."""
    for name, preset in C.PRESETS.items():
        if all(st.session_state.get(state_key, SETTING_SPECS[state_key].default) == preset[key] for key, state_key in PRESET_KEYS.items()):
            return name
    return None


def beispiel_angleichen():
    """Vor dem Zeichnen des Auswahlfeldes: es zeigt das Beispiel, dessen Werte gerade eingestellt sind, sonst „eigene Einstellung“."""
    st.session_state["beispiel"] = aktives_beispiel() or C.EIGENE_EINSTELLUNG


def beispiel_gewaehlt():
    """on_change des Auswahlfeldes: die Regler auf das gewählte Beispiel setzen."""
    name = st.session_state.get("beispiel")
    if name in C.PRESETS:
        for key, state_key in PRESET_KEYS.items():
            st.session_state[state_key] = C.PRESETS[name][key]


def beispiel_auswahl():
    """Auswahlfeld „Beispiel“ mit Kurzhilfe zum gewählten Beispiel."""
    beispiel_angleichen()
    st.selectbox("Beispiel laden", [C.EIGENE_EINSTELLUNG, *C.PRESETS], key="beispiel", on_change=beispiel_gewaehlt,
                 help="Setzt die Regler beider Reiter und den Zufalls-Seed. Danach sind alle Regler wieder frei.")
    name = st.session_state.get("beispiel")
    if name in C.PRESET_HELP:
        st.caption(C.PRESET_HELP[name])


def randomize_seed():
    st.session_state["seed_input"] = random.randint(C.SEED_MIN, C.SEED_MAX)
