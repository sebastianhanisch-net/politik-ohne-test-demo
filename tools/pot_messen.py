"""Vorrechnung aller Messdaten in messdaten/ (ein Prozess, ein BLAS-Faden).

Aufruf:  python tools/pot_messen.py <teil> [...]     Teile: exakt horizont bewertung belohnung_b stichprobe modelle auswahl   (ohne Argument: alle)
"""

import csv
import os
import sys
import time

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import pot_auswahl as A  # noqa: E402
import pot_constants as C  # noqa: E402
import pot_daten as Da  # noqa: E402
import pot_exakt as E  # noqa: E402
import pot_modelle as Mo  # noqa: E402
import pot_schaetzer as S  # noqa: E402
import rw_logdaten as L  # noqa: E402

AUS = ROOT / "messdaten"


def schreibe(name, zeilen):
    AUS.mkdir(exist_ok=True)
    with open(AUS / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(zeilen[0]), lineterminator="\n")
        w.writeheader()
        for z in zeilen:
            w.writerow({k: (repr(float(v)) if isinstance(v, (float, np.floating)) else v) for k, v in z.items()})
    print(name, len(zeilen), "Zeilen", flush=True)


def fortschritt(i, n, t0, text):
    if i % 10 == 9 or i == n - 1:
        print(f"  {text}: {i + 1}/{n}, {time.time() - t0:.0f} s", flush=True)


def teil_exakt():
    t0, zeilen = time.time(), []
    for i, lab in enumerate(C.LAB_BEWERTUNG):
        inst = Da.welt(lab)
        sa, sb = E.spanne_exakt(inst), E.spanne_exakt(inst, belohnung_b=True)
        for eb in C.EPS_B_EXAKT:
            b = Da.experte_mit_rauschen(inst, eb)
            for ep in C.EPS_ZIEL:
                z = E.zelle(inst, b, Da.experte_mit_rauschen(inst, ep))
                zeilen.append(dict(lab=lab, eps_b=eb, eps_pi=ep, spanne_a=sa, spanne_b=sb, **z))
        fortschritt(i, len(C.LAB_BEWERTUNG), t0, "exakt")
    schreibe("exakt.csv", zeilen)


def teil_horizont():
    t0, zeilen = time.time(), []
    for i, lab in enumerate(C.LAB_BEWERTUNG):
        inst = Da.welt(lab)
        b = Da.experte_mit_rauschen(inst, 0.3)
        for h in C.HORIZONTE:
            for ep in (0.0, 0.6):
                pit = Da.experte_mit_rauschen(inst, ep)
                va = E.momente(inst.welt, inst.Rtab, inst.gamma, b, pit, h)[1]
                vb = E.momente(inst.welt, inst.Rtab + 1.0, inst.gamma, b, pit, h)[1]
                zeilen.append(dict(lab=lab, h=h, eps_pi=ep, var_a=va, var_b=vb))
        fortschritt(i, len(C.LAB_BEWERTUNG), t0, "horizont")
    schreibe("horizont.csv", zeilen)


def teil_bewertung():
    t0, zeilen = time.time(), []
    for i, lab in enumerate(C.LAB_BEWERTUNG):
        inst = Da.welt(lab)
        sd = Da.daten_seed(C.SEED_BEWERTUNG, lab)
        spanne = Da.normierung(inst)
        for eb in C.EPS_B_WERTE:
            b = Da.experte_mit_rauschen(inst, eb)
            D_max = Da.logdaten(inst, b, max(C.N_WERTE), sd)
            for n in C.N_WERTE:
                D = L.kuerze(D_max, n)
                for ep in C.EPS_ZIEL:
                    pit = Da.experte_mit_rauschen(inst, ep)
                    e = S.alle(inst, D, b, pit, C.HORIZONT)
                    zeilen.append(dict(lab=lab, eps_b=eb, n=n, eps_pi=ep, wahr=inst.wert(pit, C.HORIZONT), spanne=spanne, **e))
        fortschritt(i, len(C.LAB_BEWERTUNG), t0, "bewertung")
    schreibe("bewertung.csv", zeilen)


def teil_belohnung_b():
    t0, zeilen = time.time(), []
    for i, lab in enumerate(C.LAB_BEWERTUNG):
        inst = Da.welt(lab)
        inst_b = inst.mit_belohnung(L.BELOHNUNG_B)
        sd = Da.daten_seed(C.SEED_BEWERTUNG, lab)
        b = Da.experte_mit_rauschen(inst, 0.3)
        D_max = Da.logdaten(inst, b, max(C.N_WERTE), sd)
        spanne = Da.normierung(inst_b)
        for n in C.N_WERTE:
            D = L.daten_belohnung_b(L.kuerze(D_max, n))
            for ep in (0.0, 0.6):
                pit = Da.experte_mit_rauschen(inst, ep)
                e = S.alle(inst_b, D, b, pit, C.HORIZONT, dr=False, fqe=False)
                zeilen.append(dict(lab=lab, n=n, eps_pi=ep, wahr=inst_b.wert(pit, C.HORIZONT), spanne=spanne, IS=e["IS"], WIS=e["WIS"], PDIS=e["PDIS"]))
        fortschritt(i, len(C.LAB_BEWERTUNG), t0, "belohnung_b")
    schreibe("belohnung_b.csv", zeilen)


def teil_stichprobe():
    """Ein Labyrinth, 300 000 Übergänge: Stichprobe gegen exakte Werte; bei großem Rauschen der neuen Politik liegt die Stichprobenvarianz weit unter der exakten."""
    lab, sd, n = 100, 777, 300_000
    inst = Da.welt(lab)
    b = Da.experte_mit_rauschen(inst, 0.3)
    D = Da.logdaten(inst, b, n, sd)
    ep_ = D["s"].shape[0]
    G = (D["r"] * (inst.gamma ** np.arange(D["r"].shape[1]))[None, :]).sum(axis=1)
    zeilen = []
    for ep in (0.0, 0.1, 0.2, 0.45, 0.6, 1.0):
        pit = Da.experte_mit_rauschen(inst, ep)
        v, var, _ = E.momente(inst.welt, inst.Rtab, inst.gamma, b, pit, C.HORIZONT)
        rho = S.gewichte(D, b, pit)[:, -1]
        x = rho * G
        zeilen.append(dict(lab=lab, seed=sd, n=n, eps_pi=ep, episoden=ep_, wahr=v, mittel=float(x.mean()), var_exakt=var, var_stichprobe=float(x.var(ddof=1)), rho_max=float(rho.max())))
    schreibe("stichprobe.csv", zeilen)


def teil_modelle():
    t0, zeilen = time.time(), []
    for i, lab in enumerate(C.LAB_MODELL):
        inst = Da.welt(lab)
        sd = Da.daten_seed(C.SEED_MODELL, lab)
        spanne = Da.normierung(inst)
        b = Da.experte_mit_rauschen(inst, C.EPS_B_MODELL)
        D_max = Da.logdaten(inst, b, max(C.N_MODELL), sd)
        for n in C.N_MODELL:
            D = L.kuerze(D_max, n)
            for ep in C.EPS_ZIEL_MODELL:
                pit = Da.experte_mit_rauschen(inst, ep)
                e = S.alle(inst, D, b, pit, C.HORIZONT)
                e.update(Mo.schaetzer_falsch(inst, D, b, pit, C.HORIZONT))
                zeilen.append(dict(lab=lab, n=n, eps_pi=ep, wahr=inst.wert(pit, C.HORIZONT), spanne=spanne, **e))
        fortschritt(i, len(C.LAB_MODELL), t0, "modelle")
    schreibe("modelle.csv", zeilen)


def teil_auswahl():
    t0, zeilen = time.time(), []
    for i, lab in enumerate(C.LAB_AUSWAHL):
        for art in C.ARTEN:
            for n in C.N_AUSWAHL:
                for z in A.labyrinth_messung(lab, art, n):
                    zeilen.append(dict(lab=lab, art=art, n=n, **z))
        fortschritt(i, len(C.LAB_AUSWAHL), t0, "auswahl")
    schreibe("auswahl.csv", zeilen)


TEILE = {"exakt": teil_exakt, "horizont": teil_horizont, "bewertung": teil_bewertung, "belohnung_b": teil_belohnung_b,
         "stichprobe": teil_stichprobe, "modelle": teil_modelle, "auswahl": teil_auswahl}

if __name__ == "__main__":
    start = time.time()
    for name in (sys.argv[1:] or TEILE):
        print("==", name, flush=True)
        TEILE[name]()
    print(f"fertig nach {time.time() - start:.0f} s", flush=True)
