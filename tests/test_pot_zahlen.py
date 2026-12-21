"""Jede Zahl der README und der Kernsätze der App gegen die vorgerechneten Messdaten."""

import re

import numpy as np
import pytest

import pot_constants as C
import pot_evaluation as Ev
import pot_live as Lv
from conftest import ROOT

README = (ROOT / "README.md").read_text(encoding="utf-8")


def ca(x, soll, stellen=3):
    """Gleich im Rahmen der angezeigten Stellen."""
    assert x == pytest.approx(soll, abs=0.51 * 10 ** -stellen), (x, soll)


@pytest.mark.parametrize("eps_b, n, gier, zuf, faktor", [
    (0.3, 20000, (0.053, 0.012, 0.053, 16, 0.001), (0.442, 0.076, 129.2, 39, 0.006), 8.3),
    (0.3, 2000, (0.159, 0.022, 0.168, 16, 0.004), (0.647, 0.179, 408.5, 39, 0.030), 4.1),
    (0.6, 20000, (0.086, 0.027, 0.074, 22, 0.003), (1.456, 0.492, 19.678, 62, 0.003), 17.0),
    (0.6, 2000, (0.185, 0.038, 0.233, 22, 0.009), (1.989, 0.774, 62.226, 62, 0.011), 10.7),
])
def test_paar_gleicher_entfernung(eps_b, n, gier, zuf, faktor):
    g, z = Ev.paar(eps_b, n)
    for p, soll in ((g, gier), (z, zuf)):
        ca(p["IS"], soll[0])
        ca(p["IS_se"], soll[1])
        ca(p["exakt"], soll[2], 1 if soll[2] > 20 else 3)
        ca(p["laenge"], soll[3], 0)
        ca(p["FQE"], soll[4])
        ca(p["tv"], 0.225, 3)
    ca(z["IS"] / g["IS"], faktor, 1)


def test_exaktes_verhaeltnis_im_kernfall():
    g, z = Ev.paar(0.3, 20000)
    ca(z["exakt"] / g["exakt"], 2438, 0)


def test_readme_tabelle_der_richtung():
    for eps_b, eps_pi, tv, schritte, is_, se, exakt, fqe in ((0.3, 0.0, "0,225", 16, "0,053", "0,012", "0,053", "0,001"), (0.3, 0.6, "0,225", 39, "0,442", "0,076", "129", "0,006"),
                                                             (0.6, 0.3, "0,225", 22, "0,086", "0,027", "0,074", "0,003"), (0.6, 0.9, "0,225", 62, "1,456", "0,492", "19,7", "0,003")):
        zeile = f"| {Ev.zahl(eps_b, 1)} | {Ev.zahl(eps_pi, 1)} | {tv} | {schritte} | {is_} ± {se} | {exakt} | {fqe} |"
        assert zeile in README, zeile


def test_zufallsziel_und_verzerrung():
    ca(Ev.fehler(0.3, 20000, 1.0, "IS")[0], 1.144)
    ca(float(Ev.fehler_labyrinthe(0.3, 20000, 1.0, "IS").mean()), 1.143)
    ca(Ev.fehler(0.3, 20000, 1.0, "DR")[0], 0.033)
    ca(Ev.fehler(0.3, 20000, 1.0, "FQE")[0], 0.002)


def test_stichprobe():
    t = Ev.lade("stichprobe.csv")
    je = {round(float(e), 2): i for i, e in enumerate(t["eps_pi"])}
    assert int(t["episoden"][0]) == 13757 and int(t["n"][0]) == 300000
    for e in (0.0, 0.1, 0.2):
        i = je[e]
        assert abs(t["var_stichprobe"][i] / t["var_exakt"][i] - 1) < 0.06
        assert abs(t["mittel"][i] - t["wahr"][i]) < 4 * np.sqrt(t["var_exakt"][i] / t["episoden"][i])
    ca(t["var_stichprobe"][je[0.45]] / t["var_exakt"][je[0.45]], 0.26, 2)
    for e in (0.6, 1.0):
        assert t["var_stichprobe"][je[e]] / t["var_exakt"][je[e]] < 1e-4
    ca(t["mittel"][je[1.0]], -0.09, 2)
    ca(t["wahr"][je[1.0]], -46.8, 1)


def test_horizont_tabelle():
    a, b = Ev.horizont_tabelle("a"), Ev.horizont_tabelle("b")
    soll = {8: (19.97, 19.97, 1.0), 14: (77.05, 64.08, 1.2), 20: (232.2, 63.18, 3.7), 30: (1188, 61.95, 19.2), 64: (158076, 61.96, 2551.2)}
    for h, va, vb, r in a:
        sa, sb, sr = soll[h]
        assert va == pytest.approx(sa, rel=2e-3) and vb == pytest.approx(sb, rel=2e-3)
        ca(r, sr, 1)
    assert np.isnan(b[0][3])
    for (h, va, vb, r), sr, stellen in zip(b[1:], (0.003, 0.03, 0.28, 36.1), (3, 2, 2, 1)):
        ca(r, sr, stellen)
    for zeile in ("| 14 | 77,1 / 64,1 / 1,2 | 0,003 |", "| 20 | 232 / 63,2 / 3,7 | 0,03 |", "| 30 | 1 188 / 61,9 / 19,2 | 0,28 |"):
        assert zeile in README, zeile


def test_belohnung_b():
    ca(Ev.belohnung_b_fehler(20000, 0.6)[0] / Ev.belohnung_b_fehler(20000, 0.0)[0], 1.7, 1)
    ca(Ev.belohnung_b_fehler(2000, 0.6)[0] / Ev.belohnung_b_fehler(2000, 0.0)[0], 0.9, 1)


@pytest.mark.parametrize("bel, soll", [("a", {"tv": 0.796, "maxr": 0.907, "renyi2": 0.899, "laenge_pi": 0.683, "laenge_ln_renyi2": 0.961, "laenge_q_ln_renyi2": 0.979}),
                                       ("b", {"tv": 0.841, "maxr": 0.897, "renyi2": 0.939, "laenge_pi": 0.516, "laenge_ln_renyi2": 0.948, "laenge_q_ln_renyi2": 0.971})])
def test_rangkorrelationen(bel, soll):
    ist = Ev.rang_korrelationen(bel)
    for k, v in soll.items():
        ca(ist[k], v)
    assert len(Ev.rang_zellen()) == 18


@pytest.mark.slow
def test_rang_bootstrap():
    punkt, unten, oben = Ev.rang_bootstrap("laenge_ln_renyi2", "maxr", "a")
    ca(punkt, 0.054)
    ca(unten, 0.048)
    ca(oben, 0.056)


def test_rang_gegenueber_tv_und_renyi_dreht_mit_der_belohnung():
    a, b = Ev.rang_korrelationen("a"), Ev.rang_korrelationen("b")
    assert a["maxr"] > a["renyi2"] and b["maxr"] < b["renyi2"]


MODELL = {
    (0.0, "IS"): (0.238, 0.105, 0.018), (0.0, "FQE"): (0.006, 0.001, 0.000), (0.0, "FQE_ohne"): (0.020, 0.019, 0.018), (0.0, "FQE_block"): (0.017, 0.014, 0.014),
    (0.0, "DR"): (0.018, 0.009, 0.002), (0.0, "DR_ohne"): (0.021, 0.009, 0.002), (0.0, "DR_block"): (0.019, 0.011, 0.007),
    (0.2, "IS"): (0.019, 0.005, 0.002), (0.2, "FQE"): (0.006, 0.002, 0.001), (0.2, "FQE_ohne"): (0.031, 0.030, 0.030), (0.2, "FQE_block"): (0.011, 0.006, 0.005),
    (0.45, "IS"): (0.132, 0.058, 0.029), (0.45, "FQE"): (0.011, 0.004, 0.001), (0.45, "FQE_ohne"): (0.060, 0.053, 0.053), (0.45, "FQE_block"): (0.031, 0.031, 0.031),
}


@pytest.mark.parametrize("schluessel", list(MODELL))
def test_tabelle_des_falschen_modells(schluessel):
    eps, v = schluessel
    for n, soll in zip(C.N_MODELL, MODELL[schluessel]):
        ca(Ev.modell_fehler(n, eps, v)[0], soll)


def test_boden_dr_und_anteil_besser():
    boden = [Ev.modell_fehler(200000, e, "FQE_ohne")[0] for e in C.EPS_ZIEL_MODELL]
    ca(min(boden), 0.018)
    ca(max(boden), 0.053)
    je_lab = np.abs(np.concatenate([Ev.modell_fehler_labyrinthe(200000, e, "FQE_ohne") for e in C.EPS_ZIEL_MODELL]))
    ca(je_lab.min(), 0.010)
    ca(je_lab.max(), 0.070)
    bloecke = [Ev.modell_fehler(200000, e, "FQE_block")[0] for e in C.EPS_ZIEL_MODELL]
    ca(min(bloecke), 0.005)
    ca(max(bloecke), 0.031)
    dr = [Ev.modell_fehler(200000, e, v)[0] for e in C.EPS_ZIEL_MODELL for v in ("DR_ohne", "DR_block")]
    ca(min(dr), 0.001)
    ca(max(dr), 0.009)
    anteile = [Ev.anteil_besser(n, e, "FQE", "IS") for n in C.N_MODELL for e in C.EPS_ZIEL_MODELL]
    ca(min(anteile), 0.73, 2)
    assert max(anteile) == 1.0
    # IS sinkt weiter, der Boden des falschen Modells nicht: bei 200 000 Übergängen liegt IS nirgends darüber
    for e in C.EPS_ZIEL_MODELL:
        assert Ev.modell_fehler(200000, e, "IS")[0] < Ev.modell_fehler(200000, e, "FQE_ohne")[0] + 5e-4


AUSWAHL = {("zufall", 2000): (0.874, 0.874, 0.898, 0.869, 0.874, 0.796, 0.874, 0.801), ("zufall", 10000): (0.293, 0.293, 0.283, 0.256, 0.262, 0.210, 0.293, 0.226),
           ("experte", 2000): (0.594, 0.012, 0.726, 0.003, 0.004, 0.001, 0.242, 0.001), ("experte", 10000): (0.530, 0.005, 0.633, 0.017, 0.019, 0.000, 0.123, 0.000),
           ("schlecht", 2000): (0.391, 0.327, 0.664, 0.049, 0.059, 0.027, 0.354, 0.032), ("schlecht", 10000): (0.213, 0.136, 0.540, 0.003, 0.005, 0.002, 0.161, 0.002)}


@pytest.mark.parametrize("art, n", list(AUSWAHL))
def test_auswahl_tabelle(art, n):
    soll = AUSWAHL[(art, n)]
    for v, s in zip(C.VERFAHREN, soll[:5]):
        ca(Ev.auswahl_gap(art, n, v)[0], s)
    ref = Ev.vergleichswerte(art, n)
    for name, s in zip(("bester", "Zufallswahl", "fest c=1"), soll[5:]):
        ca(ref[name][0], s)
    zeile = f"| {C.ART_NAMEN[art]}, {Ev.tausend(n)} | " + " | ".join(Ev.zahl(x) for x in soll) + " |"
    assert zeile in README, zeile


def test_auswahl_mit_belohnung_b_und_raenge():
    ca(Ev.auswahl_gap("experte", 2000, "IS", "B")[0], 0.008)
    ca(Ev.auswahl_gap("experte", 10000, "IS", "B")[0], 0.002)
    raenge = [Ev.rang_der_wahl("experte", n, v) for n in C.N_AUSWAHL for v in ("IS", "PDIS")]
    ca(min(raenge), 6.7, 1)
    ca(max(raenge), 7.1, 1)
    assert Ev.auswahl_gap("experte", 2000, "IS")[0] > Ev.vergleichswerte("experte", 2000)["Zufallswahl"][0]


def test_gleichstaende_und_regeln():
    for n in C.N_AUSWAHL:
        assert Ev.gleichstaende("zufall", n, "IS") == 60
    assert [Ev.gleichstaende("experte", 2000, v) for v in C.VERFAHREN_BILD] == [60, 31, 14, 11]
    assert Ev.beste_schaetzung_null("experte", 2000) == 60 and Ev.beste_schaetzung_null("experte", 10000) == 58
    for regel, soll in zip(C.REGELN, (0.420, 0.990, 0.848, 0.594)):
        ca(Ev.auswahl_gap("experte", 2000, "IS", "A", regel)[0], soll)
    assert C.REGEL == "mittel" and Ev.auswahl_gap("experte", 2000, "IS") == Ev.auswahl_gap("experte", 2000, "IS", "A", "mittel")
    for n, soll in zip(C.N_AUSWAHL, (0.231, 0.121)):
        ca(Ev.auswahl_gap("schlecht", n, "IS", "A", "zufall")[0], soll)


def test_is_schaetzungen_null():
    for bel in ("A", "B"):
        for n in C.N_AUSWAHL:
            assert Ev.alle_schaetzungen_null("zufall", n, bel) == 60
    assert [Ev.alle_schaetzungen_null("schlecht", n) for n in C.N_AUSWAHL] == [53, 45]
    assert [Ev.alle_schaetzungen_null("experte", n) for n in C.N_AUSWAHL] == [1, 0]


def test_abstimmen():
    a = Ev.abstimmen_zaehlung()
    assert a["kombinationen"] == 240 and a["nicht_besser"] == 238 and a["gewinnt_c1"] == 9
    ca(a["vorsprung_c1"], 0.014)
    ca(a["se_vorsprung"], 0.013)
    assert a["verliert_c1"] == 177
    ca(a["nachteil"]["FQE"], 0.253)
    ca(a["nachteil"]["IS"], 1.035)


def test_welt_908_ein_beispiel():
    d = Lv.datensaetze(908, 0.3, 20000, anzahl=1)
    gier, zuf = d["erster"]
    for v, s in (("IS", 0.077), ("FQE", -0.001)):
        ca(gier[v], s)
    for v, s in (("IS", 0.360), ("WIS", 0.141), ("PDIS", 0.045), ("FQE", 0.001), ("DR", -0.028)):
        ca(zuf[v], s)
    ca(d["exakt"][0], 0.0528, 4)
    ca(d["exakt"][1], 135.5, 1)


def test_readme_nennt_die_kernzahlen():
    for text in ("8,3-mal", "4,1-mal", "2 438-mal", "0,442 gegen 0,053", "39 statt 16 Schritte", "gap 0,594", "Zufallsschlüssel 0,420", "10,7", "1,144", "gap 0,008",
                 "in 53 (N = 2 000) bzw. 45", "177 Kombinationen", "FQE bis 0,253, IS bis 1,035", "Blöcke 0,005 bis 0,031"):
        assert text in README, text
    assert not re.search(r"TESTZAHL", README)
