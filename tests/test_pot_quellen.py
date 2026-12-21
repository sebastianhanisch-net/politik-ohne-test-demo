"""Text- und Stichwortprüfung: Literatur mit Vorbehalt, keine Planungsbegriffe, keine absoluten Pfade, einheitliche Reihe."""

import re

import pytest

from conftest import ROOT

TEXTE = {p.name: p.read_text(encoding="utf-8") for p in [*ROOT.glob("*.py"), ROOT / "README.md", *(ROOT / "tools").glob("*.py")]}
VERBOTEN = (r"PLAN-\d", r"BAU-", r"[Vv]ormessung", r"rl-erweiterung", r"\bV[12]\b", r"BEGRIFFE", r"ZUSCHNITT", r"[A-Za-z]:\\", r"/Users/", r"Claude Projects")


@pytest.mark.parametrize("muster", VERBOTEN)
def test_keine_planungsbegriffe_und_pfade(muster):
    treffer = [name for name, text in TEXTE.items() if re.search(muster, text)]
    assert not treffer, f"{muster}: {treffer}"


def test_keine_absoluten_pfade_in_den_messdaten():
    for pfad in (ROOT / "messdaten").glob("*.csv"):
        text = pfad.read_text(encoding="utf-8")
        assert not re.search(r"[A-Za-z]:\\|/Users/", text), pfad.name


def test_reihe_heisst_ueberall_gleich_und_verlinkt_die_geschwister():
    for datei in ("app.py", "README.md"):
        text = TEXTE[datei]
        assert "„Offline-Reinforcement-Learning“" in text
        for repo in ("logdaten-lernen-demo", "abdeckungsluecke-demo", "pessimismus-offline-demo", "datenqualitaet-offline-demo"):
            assert repo in text, (datei, repo)


def test_literatur_mit_vorbehalt():
    for datei in ("app.py", "README.md"):
        text = TEXTE[datei]
        for nummer in ("1511.03722", "1810.12429", "2201.12417"):
            assert nummer in text, (datei, nummer)
        assert "nicht am Original geprüft" in text


def test_echte_umlaute():
    for datei in ("app.py", "README.md", "pot_evaluation.py"):
        ohne_adresse = TEXTE[datei].replace("ueber-mich.html", "")
        assert not re.search(r"\b(fuer|ueber|groesser|Fehlerschaetzung|Schaetzer|waehlt|Uebergang)\b", ohne_adresse), datei


def test_zufalls_seed_heisst_so():
    assert "Zufalls-Seed" in TEXTE["app.py"] and "Zufalls-Seed" in TEXTE["README.md"]
