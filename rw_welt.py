"""Die Welt des Reward-Design-Kerns: Lagerroboter im Labyrinth, Gefahrzellen, Rutschen und die Belohnung als Funktion.

Raster R x C (6 bis 14, Standard 10 x 10), Regale auf etwa 22 % der Zellen (Zufalls-Seed, SplitMix64, wiederholt bis das Ziel erreichbar ist), Start unten links,
Ziel oben rechts, Aktionen Norden, Osten, Süden, Westen (0..3). Zustände sind nur die vom Start erreichbaren Zellen. Gegen Regal oder Rand bleibt der Roboter stehen.

RUTSCHEN (feste Regel, `Welt.rutschen`):
  "quer"   (Standard, wie im Imitation-Vehikel): mit Wahrscheinlichkeit 1 - p wird die gewählte Aktion a ausgeführt, mit p/2 die Aktion (a + 1) mod 4 und mit p/2
           die Aktion (a - 1) mod 4 (die beiden Querrichtungen), nie die Gegenrichtung.
  "andere": mit Wahrscheinlichkeit p wird a durch eine zufällige der drei anderen Aktionen ersetzt (je p/3, die Gegenrichtung eingeschlossen).
Bei Stichproben entscheidet eine Gleichverteilte u: "quer": u < p/2 -> (a+1) mod 4, sonst u < p -> (a-1) mod 4, sonst a. "andere": u < p -> (a + 1 + k) mod 4 mit k = min(2, floor(3 u / p)).

BELOHNUNG (`Belohnung`, eine Funktion von Zelle und Folgezelle, zusätzlich zu gamma und Horizont):
  schritt     Belohnung je Schritt (Standard -1), auch im Schritt ins Ziel
  ziel        Zusatz beim Betreten des Ziels (Standard +10, netto +9 mit dem Schrittabzug)
  gefahr      Strafe (positiv = Abzug) beim Betreten einer Gefahrzelle
  fortschritt Bonus, wenn der Manhattan-Abstand zum Ziel kleiner wird (kein Abzug beim Entfernen)
  station     Bonus je Betreten einer Stationszelle (jeder Besuch)
  phi         Potenzial je Zustand: Zusatz gamma * phi(Folge) - phi(Zelle) (Gestaltung nach Ng, Harada, Russell)
  zusatz      beliebiger Zusatz (S, 4): Belohnung je (Zelle, tatsächliche Richtung)
Ziel (und eine absorbierende Gefahr) sind absorbierend: danach Belohnung 0 und kein Verlassen. "Betreten" heißt: die Folgezelle ist eine andere Zelle.
Alle Zahlen des Kerns hängen nur von ganzzahligen Zufallsoperationen und Grundrechenarten ab (kein exp, log)."""

from collections import deque
from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np

import rw_rng as rng

NORD, OST, SUED, WEST = range(4)
AKTIONEN = (NORD, OST, SUED, WEST)
AKTION_NAMEN = ("Norden", "Osten", "Süden", "Westen")
AKTION_PFEILE = ("↑", "→", "↓", "←")
_SCHRITT = ((-1, 0), (0, 1), (1, 0), (0, -1))
MAX_VERSUCHE = 10000


def rutsch_matrix(p: float, art: str = "quer") -> np.ndarray:
    """W[a, d] = Wahrscheinlichkeit, dass bei gewählter Aktion a tatsächlich in Richtung d gelaufen wird."""
    W = np.zeros((4, 4))
    for a in range(4):
        if art == "quer":
            W[a, a] += 1.0 - p
            W[a, (a + 1) % 4] += p / 2
            W[a, (a - 1) % 4] += p / 2
        elif art == "andere":
            W[a, a] += 1.0 - p
            for k in (1, 2, 3):
                W[a, (a + k) % 4] += p / 3
        else:
            raise ValueError("rutschen muss 'quer' oder 'andere' sein")
    return W


def rutsch_richtung(a, u, p, art: str = "quer"):
    """Tatsächliche Richtung zur gewählten Aktion a und der Gleichverteilten u (vektorisiert; p Zahl oder Array)."""
    a = np.asarray(a)
    u = np.asarray(u)
    if art == "quer":
        return np.where(u < p / 2, (a + 1) % 4, np.where(u < p, (a + 3) % 4, a))
    if art == "andere":
        with np.errstate(divide="ignore", invalid="ignore"):
            k = np.minimum(2, np.floor(3.0 * u / np.where(p > 0, p, 1.0))).astype(np.int64)
        return np.where(u < p, (a + 1 + k) % 4, a)
    raise ValueError("rutschen muss 'quer' oder 'andere' sein")


def erreichbar(wand: np.ndarray, start: tuple, ziel: tuple, gesperrt: Optional[np.ndarray] = None) -> list:
    """Breitensuche vom Start über freie Zellen (und nicht gesperrte); sortierte Liste der erreichbaren Zellen, leer wenn das Ziel nicht dazugehört."""
    zeilen, spalten = wand.shape
    gesehen = {start}
    schlange = deque([start])
    while schlange:
        r, c = schlange.popleft()
        for dr, dc in _SCHRITT:
            t = (r + dr, c + dc)
            if 0 <= t[0] < zeilen and 0 <= t[1] < spalten and not wand[t] and t not in gesehen and (gesperrt is None or not gesperrt[t]):
                gesehen.add(t)
                schlange.append(t)
    return sorted(gesehen) if ziel in gesehen else []


def ziehe_wand(zeilen: int, spalten: int, seed: int, anteil: float = 0.22) -> np.ndarray:
    """Regale mit dem gegebenen Anteil aus dem Zufalls-Seed; wird mit Versuchsnummer 0, 1, 2, ... wiederholt, bis das Ziel erreichbar ist."""
    start, ziel = (zeilen - 1, 0), (0, spalten - 1)
    zaehler = np.arange(zeilen * spalten)
    for versuch in range(MAX_VERSUCHE):
        u = rng.uniform(seed, rng.STROM_WAND, versuch, zaehler).reshape(zeilen, spalten)
        wand = u < anteil
        wand[start] = wand[ziel] = False
        if erreichbar(wand, start, ziel):
            return wand
    raise RuntimeError("Kein erreichbares Labyrinth gefunden (Regalanteil zu hoch).")


@dataclass(frozen=True, eq=False)
class Welt:
    zeilen: int
    spalten: int
    p: float
    rutschen: str
    wand: np.ndarray            # bool (zeilen, spalten), True = Regal
    zellen: tuple               # erreichbare Zellen (Zeile, Spalte), sortiert; Zeile 0 ist oben
    start: int
    ziel: int
    gefahr: np.ndarray          # bool (S,)
    gefahr_absorbierend: bool
    stationen: np.ndarray       # bool (S,)
    bewegung: np.ndarray        # int (S, 4): Folgezustand bei tatsächlicher Richtung d (Endzustände bleiben stehen)
    geometrie: np.ndarray       # int (S, 4): wie bewegung, aber ohne Absorption (reine Geometrie)
    endzustand: np.ndarray      # bool (S,): Ziel und ggf. absorbierende Gefahr
    W: np.ndarray               # (4, 4) Rutschmatrix
    P: np.ndarray               # (S, 4, S)
    manhattan: np.ndarray       # (S,) Abstand zum Ziel
    entfernung: np.ndarray      # (S,) kürzeste Schrittzahl zum Ziel über die Geometrie (-1: nicht erreichbar)
    xy: np.ndarray              # (S, 2)
    seed: int = 0

    @property
    def n(self) -> int:
        return len(self.zellen)

    @property
    def standard_horizont(self) -> int:
        return 4 * (self.zeilen + self.spalten)

    def zustand(self, zelle) -> int:
        return self.zellen.index(tuple(zelle))

    def mit_rutschen(self, p: float, art: Optional[str] = None) -> "Welt":
        art = self.rutschen if art is None else art
        return replace(self, p=float(p), rutschen=art, W=rutsch_matrix(p, art), P=_uebergang(self.bewegung, rutsch_matrix(p, art)))

    def betreten(self, maske: np.ndarray) -> np.ndarray:
        """(S, 4): 1, wenn die tatsächliche Richtung d aus s in eine andere Zelle der Maske führt (nicht aus Endzuständen), sonst 0."""
        s = np.arange(self.n)[:, None]
        nxt = self.bewegung
        return ((nxt != s) & maske[nxt] & ~self.endzustand[:, None]).astype(float)

    def erwartet(self, tabelle_sd: np.ndarray) -> np.ndarray:
        """Erwartung über das Rutschen: (S, 4) je gewählter Aktion aus einer Tabelle je tatsächlicher Richtung."""
        return tabelle_sd @ self.W.T


def _uebergang(bewegung: np.ndarray, W: np.ndarray) -> np.ndarray:
    S = bewegung.shape[0]
    P = np.zeros((S, 4, S))
    for a in range(4):
        for d in range(4):
            if W[a, d] != 0.0:
                np.add.at(P[:, a, :], (np.arange(S), bewegung[:, d]), W[a, d])
    return P


def baue_welt(wand, p: float = 0.0, rutschen: str = "quer", gefahr_anteil: float = 0.0, gefahr_seed: int = 0, gefahr_absorbierend: bool = True,
              gefahr_offen: bool = True, station_anteil: float = 0.0, station_seed: int = 0, seed: int = 0) -> Welt:
    """Welt aus einer Wandmatrix (True = Regal). Gefahrzellen: round(anteil * S) der erreichbaren Zellen ohne Start und Ziel (mindestens 1, wenn anteil > 0), per
    Rangschlüssel aus dem Seed gezogen; mit `gefahr_offen` wird neu gezogen (Versuchsnummer), bis das Ziel ohne Betreten einer Gefahrzelle erreichbar bleibt.
    Stationszellen ebenso (ohne Start, Ziel, Gefahr)."""
    wand = np.array(wand, dtype=bool)
    zeilen, spalten = wand.shape
    start_z, ziel_z = (zeilen - 1, 0), (0, spalten - 1)
    zellen = erreichbar(wand, start_z, ziel_z)
    if not zellen:
        raise ValueError("Das Ziel ist vom Start aus nicht erreichbar.")
    index = {z: i for i, z in enumerate(zellen)}
    S = len(zellen)
    start, ziel = index[start_z], index[ziel_z]
    kand = np.array([i for i in range(S) if i not in (start, ziel)], dtype=np.int64)

    gefahr = np.zeros(S, dtype=bool)
    if gefahr_anteil > 0 and len(kand):
        k = min(len(kand), max(1, int(gefahr_anteil * S + 0.5)))
        for versuch in range(1000):
            wahl = rng.rang_auswahl(gefahr_seed, rng.STROM_GEFAHR, versuch, kand, k)
            gefahr = np.zeros(S, dtype=bool)
            gefahr[wahl] = True
            if not gefahr_offen:
                break
            sperr = np.zeros((zeilen, spalten), dtype=bool)
            for i in np.flatnonzero(gefahr):
                sperr[zellen[i]] = True
            if erreichbar(wand, start_z, ziel_z, sperr):
                break
        else:
            raise RuntimeError("Keine Gefahrverteilung gefunden, die das Ziel offen lässt.")
    stationen = np.zeros(S, dtype=bool)
    if station_anteil > 0:
        kand2 = np.array([i for i in kand if not gefahr[i]], dtype=np.int64)
        k2 = min(len(kand2), max(1, int(station_anteil * S + 0.5)))
        stationen[rng.rang_auswahl(station_seed, rng.STROM_STATION, 0, kand2, k2)] = True

    geom = np.zeros((S, 4), dtype=np.int64)
    for s, (r, c) in enumerate(zellen):
        for d in range(4):
            geom[s, d] = index.get((r + _SCHRITT[d][0], c + _SCHRITT[d][1]), s)
    end = np.zeros(S, dtype=bool)
    end[ziel] = True
    if gefahr_absorbierend:
        end |= gefahr
    bew = geom.copy()
    bew[end, :] = np.flatnonzero(end)[:, None]

    W = rutsch_matrix(p, rutschen)
    # kürzeste Entfernung zum Ziel über die Geometrie (Rückwärts-Breitensuche)
    pred = [[] for _ in range(S)]
    for s in range(S):
        for d in range(4):
            if geom[s, d] != s:
                pred[geom[s, d]].append(s)
    ent = np.full(S, -1, dtype=np.int64)
    ent[ziel] = 0
    q = deque([ziel])
    while q:
        x = q.popleft()
        for y in pred[x]:
            if ent[y] < 0:
                ent[y] = ent[x] + 1
                q.append(y)
    man = np.array([abs(r - ziel_z[0]) + abs(c - ziel_z[1]) for (r, c) in zellen], dtype=float)
    return Welt(zeilen, spalten, float(p), rutschen, wand, tuple(zellen), start, ziel, gefahr, bool(gefahr_absorbierend), stationen, bew, geom, end, W,
                _uebergang(bew, W), man, ent, np.array(zellen, dtype=float), int(seed))


def neue_welt(zeilen: int = 10, spalten: Optional[int] = None, seed: int = 0, anteil: float = 0.22, p: float = 0.0, rutschen: str = "quer",
              gefahr_anteil: float = 0.0, gefahr_seed: Optional[int] = None, gefahr_absorbierend: bool = True, gefahr_offen: bool = True,
              station_anteil: float = 0.0, station_seed: Optional[int] = None) -> Welt:
    spalten = zeilen if spalten is None else spalten
    return baue_welt(ziehe_wand(zeilen, spalten, seed, anteil), p, rutschen, gefahr_anteil, seed + 777 if gefahr_seed is None else gefahr_seed,
                     gefahr_absorbierend, gefahr_offen, station_anteil, seed + 999 if station_seed is None else station_seed, seed)


@dataclass(frozen=True, eq=False)
class Belohnung:
    schritt: float = -1.0
    ziel: float = 10.0
    gefahr: float = 0.0
    gamma: float = 0.99
    horizont: Optional[int] = None      # None: unendlich (gamma < 1 oder gamma = 1 mit eigentlicher Politik); sonst Zahl der Schritte
    fortschritt: float = 0.0
    station: float = 0.0
    phi: Optional[np.ndarray] = None
    zusatz: Optional[np.ndarray] = None

    def mit(self, **kw) -> "Belohnung":
        return replace(self, **kw)

    def skaliert(self, k: float) -> "Belohnung":
        """Alle Belohnungsterme mit k multipliziert (gamma und Horizont bleiben)."""
        return replace(self, schritt=self.schritt * k, ziel=self.ziel * k, gefahr=self.gefahr * k, fortschritt=self.fortschritt * k, station=self.station * k,
                       phi=None if self.phi is None else self.phi * k, zusatz=None if self.zusatz is None else self.zusatz * k)

    def verschoben(self, c: float) -> "Belohnung":
        """Zu jedem Schritt (auch dem ins Ziel) c addiert."""
        return replace(self, schritt=self.schritt + c)

    def tabelle(self, welt: Welt) -> np.ndarray:
        """R_sd (S, 4): Belohnung für die tatsächliche Richtung d aus s; Endzustände 0."""
        s = np.arange(welt.n)[:, None]
        nxt = welt.bewegung
        R = np.full((welt.n, 4), float(self.schritt))
        neu = nxt != s
        R += self.ziel * (neu & (nxt == welt.ziel))
        if self.gefahr:
            R -= self.gefahr * (neu & welt.gefahr[nxt])
        if self.fortschritt:
            R += self.fortschritt * (welt.manhattan[nxt] < welt.manhattan[:, None] - 0.5)
        if self.station:
            R += self.station * (neu & welt.stationen[nxt])
        if self.phi is not None:
            R += self.gamma * self.phi[nxt] - self.phi[:, None]
        if self.zusatz is not None:
            R += self.zusatz
        R[welt.endzustand, :] = 0.0
        return R

    def erwartet(self, welt: Welt) -> np.ndarray:
        """R (S, 4): erwartete Belohnung je gewählter Aktion (über das Rutschen gemittelt)."""
        return welt.erwartet(self.tabelle(welt))


def kuerzeste_politik(welt: Welt) -> np.ndarray:
    """Eigentliche Politik: in jedem Zustand die Aktion mit kleinstem Index, die die geometrische Entfernung zum Ziel um 1 senkt (Endzustände: 0)."""
    pi = np.zeros(welt.n, dtype=np.int64)
    for s in range(welt.n):
        if welt.endzustand[s] and s != welt.ziel:
            continue
        if s == welt.ziel:
            continue
        for a in range(4):
            if welt.entfernung[welt.geometrie[s, a]] == welt.entfernung[s] - 1:
                pi[s] = a
                break
    return pi
