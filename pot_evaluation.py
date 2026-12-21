"""Auswertung der vorgerechneten Messdaten (messdaten/) und die Urteilstexte der App. Alle Mittel gehen über Labyrinthe; „±“ ist der Standardfehler über Labyrinthe."""

import csv
from functools import lru_cache
from pathlib import Path

import numpy as np

import pot_auswahl as A
import pot_constants as C
import rw_rng as rng

DATEN = Path(__file__).resolve().parent / "messdaten"
TEXTSPALTEN = ("art", "kandidat")


@lru_cache(maxsize=None)
def lade(name):
    """CSV als dict Spalte -> numpy-Feld (Textspalten als Liste von Zeichenketten)."""
    with open(DATEN / name, newline="", encoding="utf-8") as f:
        zeilen = list(csv.DictReader(f))
    out = {}
    for k in zeilen[0]:
        spalte = [z[k] for z in zeilen]
        out[k] = np.array(spalte) if k in TEXTSPALTEN else np.array([float(x) for x in spalte])
    return out


def _zelle(tab, **bedingung):
    """Bool-Maske der Zeilen, die alle Bedingungen erfüllen (Zahlen mit Toleranz)."""
    maske = None
    for k, v in bedingung.items():
        m = tab[k] == v if tab[k].dtype.kind in "US" else np.abs(tab[k] - v) < 1e-9
        maske = m if maske is None else maske & m
    return maske


def rmse_se(x):
    """(RMSE, Standardfehler über Labyrinthe) eines Feldes von Fehlern."""
    x = np.asarray(x, dtype=float)
    m = float(np.sqrt((x ** 2).mean()))
    se = float((x ** 2).std(ddof=1) / (2 * m * np.sqrt(len(x)))) if m > 0 else 0.0
    return m, se


# ---------------------------------------------------------------- Reiter 1: eine Politik bewerten

def fehler_labyrinthe(eps_b, n, eps_pi, verfahren):
    """Normierter Fehler (Schätzung − wahr) / Spanne je Labyrinth (60 Werte)."""
    t = lade("bewertung.csv")
    m = _zelle(t, eps_b=eps_b, n=n, eps_pi=eps_pi)
    return (t[verfahren][m] - t["wahr"][m]) / t["spanne"][m]


def fehler(eps_b, n, eps_pi, verfahren):
    return rmse_se(fehler_labyrinthe(eps_b, n, eps_pi, verfahren))


def _exakt_maske(eps_b, eps_pi):
    t = lade("exakt.csv")
    return t, _zelle(t, eps_b=eps_b, eps_pi=eps_pi)


def streuung_exakt(eps_b, eps_pi, n, belohnung="a"):
    """Exakte IS-Streuung: Wurzel des Mittels über die Labyrinthe von Var / (n / Länge) / Spanne²."""
    t, m = _exakt_maske(eps_b, eps_pi)
    var = t["var_" + belohnung][m] / (n / t["laenge_b"][m]) / t["spanne_" + belohnung][m] ** 2
    return float(np.sqrt(var.mean()))


def weglaenge(eps_b, eps_pi, art="laenge_pi"):
    """Mittlere Zahl der Übergänge je Episode (laenge_pi: neue Politik, laenge_b: loggende Politik, laenge_q: gewichtetes Maß)."""
    t, m = _exakt_maske(eps_b, eps_pi)
    return float(t[art][m].mean())


def exakt_mittel(eps_b, eps_pi, spalte):
    t, m = _exakt_maske(eps_b, eps_pi)
    return float(t[spalte][m].mean())


def paar(eps_b, n):
    """Die zwei Politiken mit gleicher Entfernung: [{eps_pi, tv, is, is_se, exakt, laenge}, ...] in der Reihenfolge gieriger, zufälliger."""
    out = []
    for ep in C.PAARE[eps_b]:
        m, se = fehler(eps_b, n, ep, "IS")
        out.append(dict(eps_pi=ep, tv=exakt_mittel(eps_b, ep, "tv"), IS=m, IS_se=se, exakt=streuung_exakt(eps_b, ep, n), laenge=weglaenge(eps_b, ep),
                        FQE=fehler(eps_b, n, ep, "FQE")[0]))
    return out


def urteil_richtung(g, z, n):
    """(Art, Text) zum Paar gleicher Entfernung; g = gierigere, z = zufälligere Politik (Einträge wie in paar). „Art“ ist eine Streamlit-Meldungsart."""
    r_mess = z["IS"] / g["IS"]
    r_exakt = z["exakt"] / g["exakt"]
    kopf = f"Beide Politiken liegen gleich weit von den Logs entfernt (mittlere Gesamtvariation {zahl(g['tv'], 3)} bzw. {zahl(z['tv'], 3)}). Mit {tausend(n)} Übergängen ist "
    zahlen = f"({zahl(z['IS'], 3)} ± {zahl(z['IS_se'], 3)} gegen {zahl(g['IS'], 3)} ± {zahl(g['IS_se'], 3)})"
    if r_mess >= 1.5:
        art = "warning"
        rumpf = f"der gemessene **Fehler** der Gewichtsmethode (IS) für die zufälligere **{zahl(r_mess, 1)}-mal** so groß wie für die gierigere {zahlen}."
    elif r_mess <= 1 / 1.5:
        art = "warning"
        rumpf = f"es umgekehrt: der gemessene **Fehler** der Gewichtsmethode (IS) ist für die gierigere **{zahl(1 / r_mess, 1)}-mal** so groß {zahlen}."
    else:
        art = "info"
        rumpf = f"der gemessene **Fehler** der Gewichtsmethode (IS) für beide ähnlich groß {zahlen}."
    weg = ""
    if z["laenge"] > 1.2 * g["laenge"]:
        weg = (f" Je Schritt wächst das Gewicht bei beiden im Mittel gleich stark, die zufälligere läuft aber länger: im Mittel "
               f"**{zahl(z['laenge'], 0)} statt {zahl(g['laenge'], 0)} Schritte** je Fahrt.")
    exakt = f" Exakt gerechnet (Mittel über unendlich viele Datensätze) streut die Schätzung für die zufälligere **{verhaeltnis(r_exakt)}** so stark."
    if r_exakt > 2 * max(r_mess, 1.0):
        exakt += " So viel zeigt ein einzelner Datensatz meist nicht: die seltenen sehr großen Gewichte kommen darin meist gar nicht vor."
    return art, kopf + rumpf + weg + exakt


def urteil_richtung_zelle(eps_b, n):
    g, z = paar(eps_b, n)
    return urteil_richtung(g, z, n)


# ---------------------------------------------------------------- Belohnung B, Horizont, Rang

def belohnung_b_fehler(n, eps_pi, verfahren="IS"):
    t = lade("belohnung_b.csv")
    m = _zelle(t, n=n, eps_pi=eps_pi)
    return rmse_se((t[verfahren][m] - t["wahr"][m]) / t["spanne"][m])


def horizont_tabelle(belohnung="a"):
    """Zeilen (h, Std-Abweichung je Episode zufälliger, gieriger, Verhältnis): Wurzel des Mittels der Varianzen über die Labyrinthe."""
    t = lade("horizont.csv")
    out = []
    for h in C.HORIZONTE:
        a = float(np.sqrt(t["var_" + belohnung][_zelle(t, h=h, eps_pi=0.6)].mean()))
        b = float(np.sqrt(t["var_" + belohnung][_zelle(t, h=h, eps_pi=0.0)].mean()))
        out.append((h, a, b, a / b if b > 0 else float("nan")))
    return out


MASSE = (("tv", "mittlere Gesamtvariation"), ("maxr", "größtes π/b"), ("renyi2", "Rényi-2-Maß je Schritt"), ("laenge_pi", "Weglänge der neuen Politik"),
         ("laenge_ln_renyi2", "Weglänge × ln(Rényi-2)"), ("laenge_q_ln_renyi2", "Weglänge unter π²/b × ln(Rényi-2)"))


def _raenge(x):
    """Ränge mit gemittelten Gleichständen (1 = kleinster Wert)."""
    x = np.asarray(x, dtype=float)
    ordnung = np.argsort(x, kind="stable")
    r = np.empty(len(x))
    r[ordnung] = np.arange(1, len(x) + 1)
    for wert in np.unique(x):
        m = x == wert
        r[m] = r[m].mean()
    return r


def spearman(x, y):
    """Rangkorrelation nach Spearman (Gleichstände gemittelt)."""
    a, b = _raenge(x), _raenge(y)
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def rang_zellen():
    """18 Zellen: 3 Verhalten × 7 Ziele ohne Ziel = Verhalten."""
    return [(eb, ep) for eb in C.EPS_B_EXAKT for ep in C.EPS_PLAN if abs(eb - ep) > 1e-12]


@lru_cache(maxsize=None)
def rang_matrix():
    """(Zellen, Labyrinthe) je Maß und je Belohnung (log-Streuung aus var)."""
    zellen = rang_zellen()
    t = lade("exakt.csv")
    masse = {k: [] for k, _ in MASSE}
    var = {"a": [], "b": []}
    for eb, ep in zellen:
        m = _zelle(t, eps_b=eb, eps_pi=ep)
        masse["tv"].append(t["tv"][m])
        masse["maxr"].append(t["maxr"][m])
        masse["renyi2"].append(t["renyi2"][m])
        masse["laenge_pi"].append(t["laenge_pi"][m])
        masse["laenge_ln_renyi2"].append(t["laenge_pi"][m] * np.log(t["renyi2"][m]))
        masse["laenge_q_ln_renyi2"].append(t["laenge_q"][m] * np.log(t["renyi2"][m]))
        for bel in ("a", "b"):
            var[bel].append(t["var_" + bel][m] / (20000 / t["laenge_b"][m]) / t["spanne_" + bel][m] ** 2)
    return {k: np.array(v) for k, v in masse.items()}, {k: np.array(v) for k, v in var.items()}


def rang_korrelationen(belohnung="a"):
    """Spearman(log exakte Streuung bei N = 20 000, Maß) über die 18 Zellen: dict Maß -> ρ."""
    masse, var = rang_matrix()
    y = np.log(np.sqrt(var[belohnung].mean(axis=1)))
    return {k: spearman(masse[k].mean(axis=1), y) for k, _ in MASSE}


def rang_bootstrap(a, b, belohnung="a", ziehungen=1000):
    """(Differenz ρ(a) − ρ(b), 2,5-%-Quantil, 97,5-%-Quantil) beim Wiederziehen der Labyrinthe (feste Zellen, SplitMix64 Strom 61)."""
    masse, var = rang_matrix()
    n = var[belohnung].shape[1]
    idx = (rng.uniform(4711, 61, 0, np.arange(ziehungen * n)) * n).astype(int).reshape(ziehungen, n)
    diff = np.array([spearman(masse[a][:, j].mean(axis=1), np.log(np.sqrt(var[belohnung][:, j].mean(axis=1))))
                     - spearman(masse[b][:, j].mean(axis=1), np.log(np.sqrt(var[belohnung][:, j].mean(axis=1)))) for j in idx])
    punkt = rang_korrelationen(belohnung)
    return punkt[a] - punkt[b], float(np.quantile(diff, 0.025)), float(np.quantile(diff, 0.975))


# ---------------------------------------------------------------- falsches Modell

MODELL_SPALTEN = ("IS", "WIS", "PDIS", "DR", "FQE", "FQE_ohne", "DR_ohne", "FQE_block", "DR_block")


def modell_fehler_labyrinthe(n, eps_pi, verfahren):
    t = lade("modelle.csv")
    m = _zelle(t, n=n, eps_pi=eps_pi)
    return (t[verfahren][m] - t["wahr"][m]) / t["spanne"][m]


def modell_fehler(n, eps_pi, verfahren):
    return rmse_se(modell_fehler_labyrinthe(n, eps_pi, verfahren))


def anteil_besser(n, eps_pi, a, b):
    """Anteil der Labyrinthe, in denen |Fehler| von a kleiner ist als von b (Gleichstand zählt halb)."""
    ea, eb = np.abs(modell_fehler_labyrinthe(n, eps_pi, a)), np.abs(modell_fehler_labyrinthe(n, eps_pi, b))
    return float(np.mean((ea < eb) + 0.5 * (ea == eb)))


# ---------------------------------------------------------------- Reiter 2: auswählen

@lru_cache(maxsize=None)
def auswahl_matrizen(art, n):
    """dict: 'gap' und je '<Verfahren>_<Belohnung>' ein Feld (Labyrinthe, 8 Kandidaten), dazu 'tie' (Zufallsschlüssel)."""
    t = lade("auswahl.csv")
    m = _zelle(t, art=art, n=n)
    anz = len(C.KANDIDATEN)
    out = {"gap": t["gap"][m].reshape(-1, anz), "politik": t["politik"][m].reshape(-1, anz).astype(int)}
    for bel in ("A", "B"):
        for v in C.VERFAHREN:
            out[f"{v}_{bel}"] = t[f"{v}_{bel}"][m].reshape(-1, anz)
    out["tie"] = np.array([A.schluessel(C.SEED_AUSWAHL[0] * int(lab) + C.SEED_AUSWAHL[1]) for lab in t["lab"][m][::anz]])
    return out


def auswahl_gaps(art, n, verfahren, belohnung="A", regel=C.REGEL):
    """gap der gewählten Politik je Labyrinth (60 Werte)."""
    d = auswahl_matrizen(art, n)
    return np.array([A.waehle(e, g, tie, regel) for e, g, tie in zip(d[f"{verfahren}_{belohnung}"], d["gap"], d["tie"])])


def mittel_se(x):
    x = np.asarray(x, dtype=float)
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))


def auswahl_gap(art, n, verfahren, belohnung="A", regel=C.REGEL):
    return mittel_se(auswahl_gaps(art, n, verfahren, belohnung, regel))


def vergleichswerte(art, n):
    """Zufallswahl (Mittel der acht Kandidaten), bester Kandidat, fest c = 1: Mittel und Standardfehler."""
    g = auswahl_matrizen(art, n)["gap"]
    i = [name for name, _ in C.KANDIDATEN].index("c=1")
    return {"Zufallswahl": mittel_se(g.mean(axis=1)), "bester": mittel_se(g.min(axis=1)), "fest c=1": mittel_se(g[:, i])}


def rang_der_wahl(art, n, verfahren, belohnung="A"):
    """Mittlerer Rang (1 = beste) der höchstgeschätzten Kandidaten; gleich geschätzte zählen gemittelt."""
    d = auswahl_matrizen(art, n)
    return float(np.mean([A.raenge(g)[A.beste(e)].mean() for e, g in zip(d[f"{verfahren}_{belohnung}"], d["gap"])]))


def gleichstaende(art, n, verfahren="IS", belohnung="A"):
    """Zahl der Labyrinthe, in denen sich verschiedene Politiken die beste Schätzung teilen."""
    d = auswahl_matrizen(art, n)
    return int(sum(len(set(p[A.beste(e)])) > 1 for e, p in zip(d[f"{verfahren}_{belohnung}"], d["politik"])))


def beste_schaetzung_null(art, n, belohnung="A"):
    """Zahl der Labyrinthe, in denen die höchste IS-Schätzung exakt 0 ist (kein passender Log-Weg)."""
    d = auswahl_matrizen(art, n)
    return int(sum(e.max() == 0.0 for e in d[f"IS_{belohnung}"]))


def alle_schaetzungen_null(art, n, belohnung="A"):
    """Zahl der Labyrinthe, in denen jede der acht IS-Schätzungen exakt 0 ist; dort kann IS die Kandidaten nicht unterscheiden."""
    d = auswahl_matrizen(art, n)
    return int(sum(bool((e == 0.0).all()) for e in d[f"IS_{belohnung}"]))


def urteil_auswahl(is_, andere, ref, gleich, alle_null=0, labyrinthe=60):
    """(Art, Text) zu einer Zelle: is_ = gap der IS-Wahl, andere = {Verfahren: gap}, ref = {"Zufallswahl": .., "bester": .., "fest c=1": ..} (gap),
    gleich = Zahl der Labyrinthe mit Gleichstand verschiedener Politiken bei der besten IS-Schätzung, alle_null = Zahl der Labyrinthe, in denen jede IS-Schätzung 0 ist."""
    zuf = ref["Zufallswahl"]
    bestes = min(andere, key=andere.get)
    if alle_null >= labyrinthe:
        art = "warning"
        kopf = (f"Die Gewichtsmethode (IS) kann hier **nicht wählen**: In allen {labyrinthe} Labyrinthen ist jede IS-Schätzung 0 (kein passender Log-Weg). "
                f"Die Wahl ist eine Zufallswahl: gap {zahl(is_, 3)}.")
    elif is_ > zuf + 0.01:
        art = "warning"
        kopf = f"Die Gewichtsmethode (IS) wählt hier im Mittel **schlechter als der Zufall**: gap {zahl(is_, 3)} gegen {zahl(zuf, 3)} bei der Zufallswahl."
    elif is_ < zuf - 0.01:
        art = "info"
        kopf = f"Die Gewichtsmethode (IS) wählt hier im Mittel besser als der Zufall: gap {zahl(is_, 3)} gegen {zahl(zuf, 3)} bei der Zufallswahl."
    else:
        art = "info"
        kopf = f"Die Gewichtsmethode (IS) wählt hier etwa wie der Zufall: gap {zahl(is_, 3)} gegen {zahl(zuf, 3)}."
    if labyrinthe / 2 <= alle_null < labyrinthe:
        kopf += f" In {alle_null} von {labyrinthe} Labyrinthen ist jede IS-Schätzung 0; dort ist die Wahl eine Zufallswahl unter den acht Kandidaten."
    if andere[bestes] < zuf - 0.01 and andere[bestes] < is_ - 0.01:
        rest = (f" Von den anderen ist **{C.VERFAHREN_NAMEN[bestes]}** am besten: gap {zahl(andere[bestes], 3)} (bester Kandidat {zahl(ref['bester'], 3)}, "
                f"fest c = 1: {zahl(ref['fest c=1'], 3)}).")
    elif andere[bestes] < zuf - 0.01:
        rest = f" Keines der anderen Verfahren liegt um mehr als 0,01 unter IS (bester Kandidat {zahl(ref['bester'], 3)}, fest c = 1: {zahl(ref['fest c=1'], 3)})."
    elif is_ < zuf - 0.01:
        rest = f" Die anderen Verfahren liegen nicht deutlich unter der Zufallswahl (bester Kandidat {zahl(ref['bester'], 3)})."
    else:
        rest = f" Auch die anderen Verfahren liegen nicht deutlich unter der Zufallswahl (bester Kandidat {zahl(ref['bester'], 3)}): die Daten tragen die Wahl kaum."
    if gleich >= labyrinthe / 2 and alle_null < labyrinthe:
        rest += (f" In {gleich} von {labyrinthe} Labyrinthen teilen sich bei IS verschiedene Politiken die beste Schätzung; dann zählt das Mittel über die "
                 "gleich hoch geschätzten Kandidaten.")
    return art, kopf + rest


def urteil_auswahl_zelle(art, n, belohnung="A"):
    ref = {k: v[0] for k, v in vergleichswerte(art, n).items()}
    andere = {v: auswahl_gap(art, n, v, belohnung)[0] for v in ("WIS", "FQE", "DR")}
    return urteil_auswahl(auswahl_gap(art, n, "IS", belohnung)[0], andere, ref, gleichstaende(art, n, "IS", belohnung),
                          alle_schaetzungen_null(art, n, belohnung), len(C.LAB_AUSWAHL))


def abstimmen_zaehlung(rand=0.001):
    """Über alle Kombinationen (2 Belohnungen × Datenlagen × N × 5 Verfahren × 4 Gleichstandsregeln): wie oft ist die Wahl höchstens `rand` besser als der
    beste feste Kandidat der Zelle, und wie oft mehr als `rand` besser als fest c = 1 (mit dem größten Vorsprung und dem Standardfehler seiner
    gepaarten Differenz über die Labyrinthe). Dazu die Gegenrichtung: wie oft mehr als 0,01 schlechter als c = 1 und der größte Nachteil je Verfahren."""
    i_c1 = [name for name, _ in C.KANDIDATEN].index("c=1")
    out = dict(kombinationen=0, nicht_besser=0, gewinnt_c1=0, vorsprung_c1=0.0, se_vorsprung=0.0, verliert_c1=0, nachteil={v: 0.0 for v in C.VERFAHREN})
    for bel in ("A", "B"):
        for art in C.ARTEN:
            for n in C.N_AUSWAHL:
                g = auswahl_matrizen(art, n)["gap"]
                bester_fest, c1 = float(g.mean(axis=0).min()), float(g[:, i_c1].mean())
                for v in C.VERFAHREN:
                    for regel in C.REGELN:
                        gewaehlt = auswahl_gaps(art, n, v, bel, regel)
                        m = float(gewaehlt.mean())
                        out["kombinationen"] += 1
                        out["nicht_besser"] += bester_fest - m <= rand
                        out["verliert_c1"] += m - c1 > 0.01
                        out["nachteil"][v] = max(out["nachteil"][v], m - c1)
                        if c1 - m > rand:
                            out["gewinnt_c1"] += 1
                            if c1 - m > out["vorsprung_c1"]:
                                out["vorsprung_c1"], out["se_vorsprung"] = c1 - m, mittel_se(g[:, i_c1] - gewaehlt)[1]
    return out


# ---------------------------------------------------------------- Zahlenformat

def zahl(x, stellen=3):
    """Dezimalkomma, echtes Minuszeichen."""
    text = f"{x:.{stellen}f}"
    if set(text) <= set("-0."):
        text = text.lstrip("-")
    return text.replace("-", "−").replace(".", ",")


def tausend(n):
    return f"{int(round(n)):,}".replace(",", " ")


def verhaeltnis(r):
    """„2 438-mal“ bzw. „3,7-mal“; große Werte als Zehnerpotenz."""
    if r >= 1e6:
        e = int(np.floor(np.log10(r)))
        return f"{zahl(r / 10 ** e, 1)}·10^{e}-mal"
    if r >= 100:
        return f"{tausend(r)}-mal"
    return f"{zahl(r, 1)}-mal"


def gross(x):
    """Exakte Streuungen: klein mit drei Stellen, groß ohne Nachkommastellen, sehr groß als Zehnerpotenz."""
    if x >= 1e6:
        e = int(np.floor(np.log10(x)))
        return f"{zahl(x / 10 ** e, 1)}·10^{e}"
    if x >= 100:
        return tausend(x)
    return zahl(x, 3)
