"""Feste Vergleichswerte: Prüfsummen der Logdaten (nur ganzzahlige Zufallsoperationen) und Nachrechnen einzelner Zeilen der vorgerechneten Tabellen."""

import numpy as np
import pytest

import pot_auswahl as A
import pot_constants as C
import pot_daten as Da
import pot_evaluation as Ev
import pot_exakt as E
import pot_modelle as Mo
import pot_schaetzer as S


def _daten(lab, art, n, seed):
    inst = Da.welt(lab)
    if art == "schlecht":
        b = Da.verhalten(inst, art, seed)
    else:
        b = Da.experte_mit_rauschen(inst, {"experte_eps03": 0.3, "experte_eps06": 0.6}[art])
    return Da.logdaten(inst, b, n, seed)


@pytest.mark.parametrize("schluessel, soll", [((100, "experte_eps03", 2000, 701), "b8b1f228daa63102"), ((908, "experte_eps06", 20000, 3001), "bcfb7c4b00e1784f"),
                                              ((400, "schlecht", 10000, 2813), "b4726b054a8ba445")])
def test_logdaten_bitgleich(schluessel, soll):
    assert Da.stabile_hash_kurz(_daten(*schluessel)) == soll


def _zeile(tabelle, **bedingung):
    m = Ev._zelle(Ev.lade(tabelle), **bedingung)
    assert m.sum() == 1
    i = int(np.flatnonzero(m)[0])
    return {k: v[i] for k, v in Ev.lade(tabelle).items()}


@pytest.mark.parametrize("eps_b, n, eps_pi", [(0.3, 2000, 0.6), (0.6, 20000, 0.9)])
def test_bewertung_nachgerechnet(eps_b, n, eps_pi):
    lab = 100
    inst = Da.welt(lab)
    b, pit = Da.experte_mit_rauschen(inst, eps_b), Da.experte_mit_rauschen(inst, eps_pi)
    D = Da.logdaten(inst, b, max(C.N_WERTE), Da.daten_seed(C.SEED_BEWERTUNG, lab))
    if n < max(C.N_WERTE):
        import rw_logdaten as L
        D = L.kuerze(D, n)
    e = S.alle(inst, D, b, pit, C.HORIZONT)
    soll = _zeile("bewertung.csv", lab=lab, eps_b=eps_b, n=n, eps_pi=eps_pi)
    for v in ("IS", "WIS", "PDIS", "PDWIS", "FQE", "DR"):
        assert e[v] == pytest.approx(soll[v], rel=1e-9, abs=1e-12), v
    assert inst.wert(pit, C.HORIZONT) == pytest.approx(soll["wahr"], rel=1e-9)


def test_exakt_nachgerechnet():
    inst = Da.welt(101)
    b, pit = Da.experte_mit_rauschen(inst, 0.3), Da.experte_mit_rauschen(inst, 0.6)
    z = E.zelle(inst, b, pit)
    soll = _zeile("exakt.csv", lab=101, eps_b=0.3, eps_pi=0.6)
    for k, wert in z.items():
        assert wert == pytest.approx(soll[k], rel=1e-9, abs=1e-12), k


def test_falsches_modell_nachgerechnet():
    import rw_logdaten as L
    lab = 300
    inst = Da.welt(lab)
    b, pit = Da.experte_mit_rauschen(inst, C.EPS_B_MODELL), Da.experte_mit_rauschen(inst, 0.45)
    D = L.kuerze(Da.logdaten(inst, b, max(C.N_MODELL), Da.daten_seed(C.SEED_MODELL, lab)), 2000)
    e = Mo.schaetzer_falsch(inst, D, b, pit, C.HORIZONT)
    soll = _zeile("modelle.csv", lab=lab, n=2000, eps_pi=0.45)
    for k, wert in e.items():
        assert wert == pytest.approx(soll[k], rel=1e-9, abs=1e-12), k


@pytest.mark.parametrize("art, n", [("experte", 2000), ("schlecht", 10000)])
def test_auswahl_nachgerechnet(art, n):
    zeilen = A.labyrinth_messung(400, art, n)
    t = Ev.lade("auswahl.csv")
    m = Ev._zelle(t, lab=400, art=art, n=n)
    assert m.sum() == len(C.KANDIDATEN)
    idx = np.flatnonzero(m)
    for z, i in zip(zeilen, idx):
        assert z["kandidat"] == t["kandidat"][i] and z["politik"] == t["politik"][i]
        assert z["gap"] == pytest.approx(t["gap"][i], rel=1e-9, abs=1e-12)
        for v in C.VERFAHREN:
            for bel in "AB":
                assert z[f"{v}_{bel}"] == pytest.approx(t[f"{v}_{bel}"][i], rel=1e-9, abs=1e-12), (v, bel)


def test_tabellen_haben_die_erwartete_groesse():
    groessen = {"exakt.csv": 60 * 3 * 8, "horizont.csv": 60 * 5 * 2, "bewertung.csv": 60 * 2 * 2 * 8, "belohnung_b.csv": 60 * 2 * 2,
                "modelle.csv": 30 * 3 * 3, "auswahl.csv": 60 * 3 * 2 * 8, "stichprobe.csv": 6}
    for name, zahl in groessen.items():
        assert len(next(iter(Ev.lade(name).values()))) == zahl, name
