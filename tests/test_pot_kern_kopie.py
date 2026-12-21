"""Die vier Dateien des gemeinsamen Datenkerns (`rw_*.py`) sind unveränderte Kopien; die Zufallsquelle und die Welten sind plattformfest.

* Prüfsummen der vier Dateien (Zeilenenden vereinheitlicht): ändert jemand eine Kopie, schlägt der Test an.
* SplitMix64 gegen eine reine Python-Ganzzahlrechnung.
* Labyrinth (Regale, Zellenzahl) für die Voreinstellung und die Ränder der Seeds: ganzzahlig, damit plattformfest."""

import hashlib

import numpy as np
import pytest

import pot_daten as Da
import rw_rng as R
from conftest import ROOT

SHA256 = {
    "rw_logdaten.py": "52cf68301d457bb68a42cd713d9864b7327d79e8a9bbf985c730758039212cc5",
    "rw_loeser.py": "c457b197468502a6f7df51e4fb7dd60a56e03e680c11ccb1cdc7f5927e20c696",
    "rw_rng.py": "76eb2bca74ed0acf557f780937f4f2bf8b07178ec9a36f6b27da0f28e8cdd186",
    "rw_welt.py": "420e5d031891e0c5cdf60fe2a36ae0497cc3e79c62c54ea7a700675324b72915",
}


@pytest.mark.parametrize("datei", sorted(SHA256))
def test_pruefsumme_der_kopie(datei):
    roh = (ROOT / datei).read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(roh).hexdigest() == SHA256[datei]


def _splitmix_python(seed, i):
    m = (1 << 64) - 1
    z = (seed + (i + 1) * 0x9E3779B97F4A7C15) & m
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & m
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & m
    return z ^ (z >> 31)


def test_splitmix_gegen_ganzzahlrechnung():
    for seed in (0, 908, 6369, 2 ** 63 + 5):
        assert [int(x) for x in R.splitmix_u64(seed, np.arange(50))] == [_splitmix_python(seed, i) for i in range(50)]


@pytest.mark.parametrize("seed", [0, 908, 9999])
def test_labyrinth_ist_reproduzierbar(seed):
    a, b = Da.welt(seed).welt, Da.L.Inst(8, seed, 0.1).welt
    assert np.array_equal(a.wand, b.wand) and a.zellen == b.zellen
    assert a.start == b.start and a.ziel == b.ziel
