"""Urteilstexte: jeder Zweig mit künstlichen Zahlen, dazu die vier bzw. zwölf echten Zellen."""

import pytest

import pot_constants as C
import pot_evaluation as Ev


def _p(is_, exakt, laenge=20.0, tv=0.225):
    return dict(IS=is_, IS_se=0.01, exakt=exakt, laenge=laenge, tv=tv)


def test_richtung_zufaelliger_viel_schwerer():
    art, text = Ev.urteil_richtung(_p(0.05, 0.05, 16), _p(0.44, 129.0, 39), 20000)
    assert art == "warning" and "8,8-mal" in text and "39 statt 16 Schritte" in text and "einzelner Datensatz" in text


def test_richtung_umgekehrt():
    art, text = Ev.urteil_richtung(_p(0.6, 0.6), _p(0.1, 0.1), 2000)
    assert art == "warning" and "umgekehrt" in text and "6,0-mal" in text


def test_richtung_aehnlich():
    art, text = Ev.urteil_richtung(_p(0.10, 0.10), _p(0.11, 0.11), 2000)
    assert art == "info" and "ähnlich groß" in text and "Schritte" not in text and "einzelner Datensatz" not in text


@pytest.mark.parametrize("eps_b", C.EPS_B_WERTE)
@pytest.mark.parametrize("n", C.N_WERTE)
def test_richtung_echte_zellen(eps_b, n):
    art, text = Ev.urteil_richtung_zelle(eps_b, n)
    assert art == "warning" and "Fehler" in text and Ev.tausend(n) in text


REF = {"Zufallswahl": 0.25, "bester": 0.01, "fest c=1": 0.02}


def test_auswahl_schlechter_als_zufall():
    art, text = Ev.urteil_auswahl(0.40, {"WIS": 0.03, "FQE": 0.01, "DR": 0.02}, REF, 10)
    assert art == "warning" and "schlechter als der Zufall" in text and "mit Modell (FQE)" in text and "gleich hoch" not in text and "Schätzung 0" not in text


def test_auswahl_besser_als_zufall_und_andere_nicht_besser():
    art, text = Ev.urteil_auswahl(0.01, {"WIS": 0.03, "FQE": 0.02, "DR": 0.04}, REF, 0)
    assert art == "info" and "besser als der Zufall" in text and "um mehr als 0,01 unter IS" in text


def test_auswahl_andere_knapp_unter_is():
    """FQE liegt unter IS, aber nicht um mehr als 0,01: nicht behaupten, es liege nichts darunter."""
    ref = {"Zufallswahl": 0.293, "bester": 0.21, "fest c=1": 0.226}
    _, text = Ev.urteil_auswahl(0.272, {"WIS": 0.272, "FQE": 0.266, "DR": 0.27}, ref, 0)
    assert "Keines der anderen Verfahren liegt um mehr als 0,01 unter IS" in text and "nicht darunter" not in text


def test_auswahl_besser_und_andere_nicht_unter_zufall():
    _, text = Ev.urteil_auswahl(0.10, {"WIS": 0.25, "FQE": 0.25, "DR": 0.25}, REF, 0)
    assert "besser als der Zufall" in text and "Auch die anderen" not in text and "tragen die Wahl kaum" not in text


def test_auswahl_wie_zufall_und_daten_tragen_nicht():
    art, text = Ev.urteil_auswahl(0.25, {"WIS": 0.25, "FQE": 0.251, "DR": 0.249}, REF, 60)
    assert art == "info" and "etwa wie der Zufall" in text and "tragen die Wahl kaum" in text and "In 60 von 60" in text and "Mittel über die" in text


def test_auswahl_alle_schaetzungen_null():
    art, text = Ev.urteil_auswahl(0.25, {"WIS": 0.25, "FQE": 0.20, "DR": 0.21}, REF, 60, 60)
    assert art == "warning" and "nicht wählen" in text and "Zufallswahl: gap 0,250" in text and "als der Zufall" not in text and "gleich hoch" not in text


def test_auswahl_viele_schaetzungen_null():
    _, text = Ev.urteil_auswahl(0.40, {"WIS": 0.3, "FQE": 0.05, "DR": 0.06}, REF, 53, 53)
    assert "In 53 von 60 Labyrinthen ist jede IS-Schätzung 0" in text and "schlechter als der Zufall" in text
    _, wenige = Ev.urteil_auswahl(0.40, {"WIS": 0.3, "FQE": 0.05, "DR": 0.06}, REF, 60, 1)
    assert "jede IS-Schätzung 0" not in wenige


# Datenlage -> (Urteil zu IS bei −1 je Schritt, bei 0 je Schritt)
ERWARTET = {"zufall": ("nicht wählen", "nicht wählen"), "experte": ("schlechter als der Zufall", "besser als der Zufall"),
            "schlecht": ("schlechter als der Zufall", "besser als der Zufall")}


@pytest.mark.parametrize("art_daten", C.ARTEN)
@pytest.mark.parametrize("n", C.N_AUSWAHL)
@pytest.mark.parametrize("bel", ("A", "B"))
def test_auswahl_echte_zellen(art_daten, n, bel):
    art, text = Ev.urteil_auswahl_zelle(art_daten, n, bel)
    erwartet = ERWARTET[art_daten][bel == "B"]
    assert erwartet in text
    for anderes in ("nicht wählen", "schlechter als der Zufall", "besser als der Zufall", "etwa wie der Zufall"):
        assert anderes == erwartet or anderes not in text, anderes
    assert art == ("info" if erwartet == "besser als der Zufall" else "warning")
    # jede Aussage des Urteils muss zu den Zahlen passen
    is_ = Ev.auswahl_gap(art_daten, n, "IS", bel)[0]
    zuf = Ev.vergleichswerte(art_daten, n)["Zufallswahl"][0]
    andere = [Ev.auswahl_gap(art_daten, n, v, bel)[0] for v in ("WIS", "FQE", "DR")]
    if "schlechter als der Zufall" in text:
        assert is_ > zuf + 0.01
    if "besser als der Zufall" in text:
        assert is_ < zuf - 0.01 and Ev.alle_schaetzungen_null(art_daten, n, bel) < len(C.LAB_AUSWAHL)
    if "nicht wählen" in text:
        assert is_ == pytest.approx(zuf, abs=1e-9)
    if "um mehr als 0,01 unter IS" in text:
        assert min(andere) >= is_ - 0.01
    if "am besten" in text:
        assert min(andere) < min(is_, zuf) - 0.01


def test_zahlenformat():
    assert Ev.zahl(-0.0001) == "0,000" and Ev.zahl(-0.5, 1) == "−0,5" and Ev.tausend(200000) == "200 000"
    assert Ev.verhaeltnis(3.7) == "3,7-mal" and Ev.verhaeltnis(2437.8) == "2 438-mal" and "10^" in Ev.verhaeltnis(2.0e7)
    assert Ev.gross(0.053) == "0,053" and Ev.gross(129.19) == "129" and Ev.gross(5.8e11) == "5,8·10^11"
