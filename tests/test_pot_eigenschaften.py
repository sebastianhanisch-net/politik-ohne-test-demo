"""Eigenschaften, die für jede Welt gelten müssen: Unverzerrtheit, Gewichte 1, WIS im Ertragsbereich, FQE im wahren Modell, DR bei exaktem Modell, Gleichstände."""

import numpy as np
import pytest

import pot_auswahl as A
import pot_constants as C
import pot_daten as Da
import pot_exakt as E
import pot_modelle as Mo
import pot_schaetzer as S
import rw_logdaten as L

LABS = (100, 301, 908)


@pytest.mark.parametrize("lab", LABS)
@pytest.mark.parametrize("eps", [0.0, 0.3, 0.6, 1.0])
def test_e_rho_g_ist_der_exakte_wert_der_neuen_politik(lab, eps):
    inst = Da.welt(lab)
    b, pit = Da.experte_mit_rauschen(inst, 0.3), Da.experte_mit_rauschen(inst, eps)
    v = E.momente(inst.welt, inst.Rtab, inst.gamma, b, pit, 64)[0]
    assert v == pytest.approx(inst.wert(pit, 64), rel=1e-9)


@pytest.mark.parametrize("lab", LABS)
def test_gleiche_politik_gibt_gewicht_eins_und_alle_gewichtsverfahren_den_mittleren_ertrag(lab):
    inst = Da.welt(lab)
    b = Da.experte_mit_rauschen(inst, 0.3)
    D = Da.logdaten(inst, b, 2000, 5)
    rho = S.gewichte(D, b, b)
    assert np.allclose(rho, 1.0)
    e = S.alle(inst, D, b, b, 64, dr=False, fqe=False)
    ertrag = (D["r"] * (inst.gamma ** np.arange(D["r"].shape[1]))[None, :]).sum(axis=1).mean()
    for v in ("IS", "WIS", "PDIS"):
        assert e[v] == pytest.approx(ertrag, rel=1e-12)


@pytest.mark.parametrize("lab", LABS)
@pytest.mark.parametrize("eps", [0.0, 0.6, 1.0])
def test_wis_liegt_zwischen_kleinstem_und_groesstem_ertrag(lab, eps):
    inst = Da.welt(lab)
    b, pit = Da.experte_mit_rauschen(inst, 0.3), Da.experte_mit_rauschen(inst, eps)
    D = Da.logdaten(inst, b, 2000, 7)
    G = (D["r"] * (inst.gamma ** np.arange(D["r"].shape[1]))[None, :]).sum(axis=1)
    wis = S.alle(inst, D, b, pit, 64, dr=False, fqe=False)["WIS"]
    assert G.min() - 1e-9 <= wis <= G.max() + 1e-9


def test_wis_ohne_passenden_weg_faellt_auf_den_mittleren_ertrag_zurueck():
    rho = np.zeros((3, 2))
    rd = np.array([[1.0, 1.0], [2.0, 0.0], [0.0, 3.0]])
    assert S.wis_wert(rho, rd, 2) == pytest.approx(7.0 / 3.0)


@pytest.mark.parametrize("lab", LABS)
@pytest.mark.parametrize("eps", [0.0, 0.3, 0.9])
def test_fqe_im_wahren_modell_ist_der_exakte_wert(lab, eps):
    inst = Da.welt(lab)
    pit = Da.experte_mit_rauschen(inst, eps)
    wahres_modell = dict(n=np.ones((inst.S, 4)), P=inst.welt.P, R=inst.bel.erwartet(inst.welt))
    assert S.fqe_wert(inst, None, pit, 64, modell=wahres_modell) == pytest.approx(inst.wert(pit, 64), rel=1e-9)


def test_dr_ist_fqe_wenn_das_modell_alle_belege_trifft():
    """Ohne Rutschen ist das Zählmodell auf allen geloggten Paaren exakt: die Korrektur verschwindet (Modell und Korrektur auf denselben Fahrten)."""
    inst = L.Inst(C.ZEILEN, 100, 0.0)
    b, pit = Da.experte_mit_rauschen(inst, 0.3), Da.experte_mit_rauschen(inst, 0.2)
    D = Da.logdaten(inst, b, 2000, 3)
    rho = S.gewichte(D, b, pit)
    assert S.dr_wert(inst, D, rho, pit, 64, faltung=False) == pytest.approx(S.fqe_wert(inst, D, pit, 64), rel=1e-9)


@pytest.mark.parametrize("eps_b", C.EPS_B_WERTE)
def test_das_paar_liegt_gleich_weit_weg_und_waechst_je_schritt_gleich(eps_b):
    gier, zuf = C.PAARE[eps_b]
    for lab in (100, 131, 908):
        inst = Da.welt(lab)
        b = Da.experte_mit_rauschen(inst, eps_b)
        pg, pz = Da.experte_mit_rauschen(inst, gier), Da.experte_mit_rauschen(inst, zuf)
        assert E.tv_abstand(inst, b, pg) == pytest.approx(E.tv_abstand(inst, b, pz), rel=1e-12)
        assert np.allclose((pg ** 2 / b).sum(axis=1)[inst.nz], (pz ** 2 / b).sum(axis=1)[inst.nz], rtol=1e-12)
    assert gier < eps_b < zuf


def test_tv_im_kernfall():
    inst = Da.welt(100)
    b = Da.experte_mit_rauschen(inst, 0.3)
    assert E.tv_abstand(inst, b, Da.experte_mit_rauschen(inst, 0.0)) == pytest.approx(0.225, abs=1e-12)
    assert E.renyi2(inst, b, Da.experte_mit_rauschen(inst, 0.6)) == pytest.approx(1 / 0.775, rel=1e-12)


@pytest.mark.parametrize("lab", LABS)
def test_bloecke_und_modell_ohne_rutschen(lab):
    inst = Da.welt(lab)
    blk, K = Mo.bloecke(inst)
    assert blk.shape == (inst.S,) and blk.max() == K - 1
    assert (blk == blk[inst.welt.ziel]).sum() == 1                                    # das Ziel ist ein eigener Block
    D = Da.logdaten(inst, Da.experte_mit_rauschen(inst, 0.3), 2000, 9)
    M = Mo.modell_ohne_rutschen(inst, D)
    belegt = M["n"] >= 1
    assert np.allclose(M["P"].sum(axis=2)[belegt], 1.0)
    assert np.isin(M["P"], (0.0, 1.0)).all()


def test_beste_und_gleichstandsregeln():
    schaetz, gaps, tie = [1.0, 3.0, 3.0 + 1e-12, 0.0], [0.4, 0.1, 0.9, 0.2], [0.9, 0.2, 0.7, 0.1]
    assert list(A.beste(schaetz)) == [1, 2]
    assert A.waehle(schaetz, gaps, tie, "erster") == 0.1
    assert A.waehle(schaetz, gaps, tie, "letzter") == 0.9
    assert A.waehle(schaetz, gaps, tie, "mittel") == pytest.approx(0.5)
    assert A.waehle(schaetz, gaps, tie, "zufall") == 0.9
    with pytest.raises(ValueError):
        A.waehle(schaetz, gaps, tie, "liste")


def test_schluessel_ist_fest_je_daten_seed():
    a, b = A.schluessel(6369), A.schluessel(6369)
    assert np.array_equal(a, b) and len(set(a.tolist())) == len(C.KANDIDATEN)
    assert not np.array_equal(a, A.schluessel(6370))


def test_politik_nummer_und_raenge():
    pis = [np.array([0, 1]), np.array([1, 1]), np.array([0, 1])]
    assert [A.politik_nummer(pis, p) for p in pis] == [0, 1, 0]
    assert list(A.raenge([0.3, 0.1, 0.2])) == [3, 1, 2]


def test_haelften_sind_verschieden_und_zusammen_der_datensatz():
    inst = Da.welt(100)
    D = Da.logdaten(inst, Da.experte_mit_rauschen(inst, 0.3), 2000, 11)
    a, b = L.haelfte(D, 0), L.haelfte(D, 1)
    assert Da.uebergaenge(a) + Da.uebergaenge(b) == Da.uebergaenge(D)
    assert Da.uebergaenge(D) >= 2000
