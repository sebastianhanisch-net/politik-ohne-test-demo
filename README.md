# Eine Politik prüfen, ohne sie zu fahren – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-politik-ohne-test-demo.streamlit.app/)** · [GitHub](https://github.com/sebastianhanisch-net/politik-ohne-test-demo)

*Hinweis: Die Live-Adresse gilt erst nach dem Deploy der App; bis dahin führt sie ins Leere.*

Teil der Reihe „Offline-Reinforcement-Learning“: [Aus Logdaten lernen](https://github.com/sebastianhanisch-net/logdaten-lernen-demo), [Die Lücke in den Logdaten](https://github.com/sebastianhanisch-net/abdeckungsluecke-demo), [Misstrauen gegen Lücken](https://github.com/sebastianhanisch-net/pessimismus-offline-demo) und [Kopieren oder die Belohnung lesen?](https://github.com/sebastianhanisch-net/datenqualitaet-offline-demo).
Das Vehikel ist ein Lagerroboter im Labyrinth; die Demo steht für sich. Verwandt: [Auswertung aus Logdaten: Off-Policy-Evaluation](https://sebastianhanisch-off-policy-demo.streamlit.app/) (vor allem eine Entscheidung je Fall, dazu ein Abschnitt über mehrere Wochen), [Dyna-Q](https://sebastianhanisch-dyna-q-demo.streamlit.app/) (Modell aus Erfahrung) und [Q-Learning](https://sebastianhanisch-q-learning-demo.streamlit.app/).

## Warum dieses Problem

Eine neue Politik (Fahrweise) zu testen, indem man sie fahren lässt, ist teuer oder riskant. Liegen **Logdaten** einer anderen Politik vor, kann man ihren Wert daraus schätzen. Die Demo fragt, **wie gut das geht und woran es liegt**, und misst es gegen den **exakt berechneten Wert**.

Die Antwort: **Gleich weit weg heißt nicht gleich gut prüfbar.** Bei gleicher mittlerer Gesamtvariation (0,225) zur loggenden Politik ist der Fehler der Gewichtsmethode (IS) bei 20 000 Übergängen für die zufälligere Politik **8,3-mal** so groß wie für die gierigere (0,442 gegen 0,053; bei 2 000 Übergängen 4,1-mal). Exakt gerechnet streut ihre Schätzung **2 438-mal** so stark, was ein einzelner Datensatz meist nicht zeigt. Das Gewicht wächst bei beiden je Schritt gleich; die zufälligere läuft aber länger (39 statt 16 Schritte je Fahrt). Ein Modell aus Zählungen bewertet beide gut, solange es stimmt.

Voraussetzungen dieser Zahlen: Raster 8 × 8, Rutschen 0,1, Belohnung −1 je Schritt und +10 am Ziel, γ = 0,99, Horizont 64 Schritte, loggende Politik „Experte mit Zufallsanteil ε = 0,3“, neue Politiken mit ε = 0,0 (gieriger) und ε = 0,6 (zufälliger), 60 Labyrinthe (Zufalls-Seed 100 bis 159), je Labyrinth ein Datensatz.

## Modell

* **Welt:** Lagerroboter im Raster 8 × 8, Regale auf etwa 22 % der Zellen, Start unten links, Ziel oben rechts (Endzustand). Mit Wahrscheinlichkeit 0,1 rutscht der Roboter quer zur gewählten Richtung. Zufall aus SplitMix64.
* **Belohnung:** −1 je Schritt, +10 beim Erreichen des Ziels (netto +9). In einigen Vergleichen (Horizont, IS-Faktor, Entfernungsmaße, Auswahl) zusätzlich 0 je Schritt und +10 am Ziel.
* **Politiken:** „Experte mit Zufallsanteil ε“: mit Wahrscheinlichkeit ε eine gleichverteilte Aktion, sonst die beste.
* **Logdaten:** ganze Fahrten (höchstens 64 Schritte), bis mindestens N Übergänge gesammelt sind; die Wahrscheinlichkeiten der loggenden Politik sind bekannt.
* **Wahrer Wert:** Rückwärtsrechnung über Schritte und Zustände (keine Stichprobe).
* **Fehler:** (Schätzung − wahrer Wert) / (Wert des Experten − Wert der Zufallspolitik), Wurzel aus dem mittleren Quadrat über Labyrinthe (RMSE); „±“ ist der Standardfehler über Labyrinthe.
* **gap** (Auswahl): (V*(Start) − V(Start)) / (V*(Start) − V_zufall(Start)) bei unbegrenzter Fahrtlänge; 0 = optimal, 1 = so schlecht wie Zufall, über 1 schlechter als Zufall.

## Methodik

* **IS** gewichtet jede Fahrt mit dem Produkt der Verhältnisse π/b; **WIS** teilt durch die Summe der Gewichte; **PDIS** gewichtet jeden Schritt nur mit den Gewichten bis dahin. Passt kein Log-Weg (Summe der Gewichte 0), setzt die Demo für WIS den mittleren Ertrag der Logs ein; solche Kandidaten bekommen dieselbe Schätzung.
* **FQE** rechnet die neue Politik in einem Zählmodell der Logdaten durch; **DR** (doppelt robust) korrigiert das Modell mit den Gewichten (2-fach kreuzvalidiert: Modell aus den geraden, Korrektur auf den ungeraden Fahrten und umgekehrt).
* **Exakte Streuung** von IS: Rückwärtsrechnung der Momente E_b[ρ²], E_b[ρ²G], E_b[ρ²G²]; Var = E_b[ρ²G²] − V²; Streuung des Schätzers = √(Var / (N / mittlere Fahrtlänge)).
* **Auswahl:** acht Kandidaten (Q0; ohne Abzug, also nie Belegtes zählt −100 und ist nicht verboten; sechs Abzüge c/√n mit c ∈ {0,3; 1; 3; 10; 30; 100}), gelernt auf der einen Hälfte der Fahrten, geschätzt auf der anderen; die höchste Schätzung gewinnt. Schätzungen höchstens 1e-9 unter dem Maximum gelten als gleich; dann zählt das Mittel über die gleich hoch geschätzten Kandidaten, also der Erwartungswert einer zufälligen Wahl unter ihnen (so hängt keine Zahl an einem einzelnen Los oder an der Listenreihenfolge).

## Befunde

### Richtung der Abweichung (60 Labyrinthe 100 bis 159, N = 20 000, RMSE)

| loggend ε | neu ε | mittlere TV | Schritte je Fahrt | IS gemessen | IS exakte Streuung | FQE |
|---|---|---|---|---|---|---|
| 0,3 | 0,0 | 0,225 | 16 | 0,053 ± 0,012 | 0,053 | 0,001 |
| 0,3 | 0,6 | 0,225 | 39 | 0,442 ± 0,076 | 129 | 0,006 |
| 0,6 | 0,3 | 0,225 | 22 | 0,086 ± 0,027 | 0,074 | 0,003 |
| 0,6 | 0,9 | 0,225 | 62 | 1,456 ± 0,492 | 19,7 | 0,003 |

Bei N = 2 000 ist der Faktor zwischen den ersten beiden Zeilen 4,1, zwischen den letzten beiden 10,7. Für eine neue Politik, die nur noch zufällig wählt (ε = 1, loggend 0,3), hat IS bei N = 20 000 den Fehler 1,144 (Verzerrung +1,143), DR 0,033 und FQE 0,002.

Die exakte Streuung liegt bei leichtem Schwanz nahe am gemessenen Fehler (0,053 gegen 0,053); bei schwerem Schwanz liegt der gemessene Fehler hier weit darunter (0,442 gegen 129). Stichprobenprüfung (Labyrinth 100, 300 000 Übergänge, 13 757 Fahrten): bei ε = 0,0 bis 0,2 stimmen Mittel und Varianz mit den exakten Werten überein (Varianzen innerhalb 6 %), bei ε = 0,45 beträgt die Stichprobenvarianz nur 0,26 der exakten, bei ε = 0,6 und 1,0 unter 10⁻⁴; bei ε = 1,0 liegt das Stichprobenmittel bei −0,09 gegen wahr −46,8, obwohl IS im Mittel über alle Datensätze unverzerrt ist.

### Die Größe hängt an Weglänge und Belohnung

Exakte Standardabweichung je Fahrt (Wurzel aus dem Mittel der Varianzen über 60 Labyrinthe), loggend ε = 0,3, neu ε = 0,6 gegen 0,0:

| Horizont h | −1 je Schritt: zufälliger / gieriger / Verhältnis | 0 je Schritt: Verhältnis |
|---|---|---|
| 8 | 20,0 / 20,0 / 1,0 | – (Ziel nicht erreichbar) |
| 14 | 77,1 / 64,1 / 1,2 | 0,003 |
| 20 | 232 / 63,2 / 3,7 | 0,03 |
| 30 | 1 188 / 61,9 / 19,2 | 0,28 |
| 64 | 158 076 / 62,0 / 2 551 | 36 |

Mit 0 je Schritt (dieselben Politiken und Daten) ist der **gemessene** Faktor zwischen den zwei IS-Fehlern nur 1,7 (N = 20 000) bzw. 0,9 (N = 2 000).

### Welches Entfernungsmaß ordnet die Streuung?

Spearman-Rangkorrelation zwischen log der exakten Streuung und dem Maß über 18 Zellen (3 loggende Politiken ε ∈ {0,1; 0,3; 0,6} × 7 neue ohne die eigene; je Zelle Mittel über 60 Labyrinthe):

| Maß | −1 je Schritt | 0 je Schritt |
|---|---|---|
| mittlere Gesamtvariation | 0,796 | 0,841 |
| größtes π/b | 0,907 | 0,897 |
| Rényi-2-Maß je Schritt | 0,899 | 0,939 |
| Weglänge der neuen Politik | 0,683 | 0,516 |
| Weglänge × ln(Rényi-2) | 0,961 | 0,948 |
| Weglänge unter π²/b × ln(Rényi-2) | 0,979 | 0,971 |

Beim Wiederziehen der Labyrinthe (1 000 Ziehungen, Zellen fest) ist bei −1 je Schritt ρ(Länge × ln Rényi-2) − ρ(größtes π/b) = +0,054 (95 %: +0,048 bis +0,056). Ob größtes π/b oder Rényi-2 vorn liegt, dreht sich mit der Belohnung. Rangaussage über diese 18 (nicht unabhängigen) Zellen, kein Gesetz.

### Falsches Modell (30 Labyrinthe 300 bis 329, loggend ε = 0,3, RMSE)

| neu ε | Schätzer | N = 2 000 | 20 000 | 200 000 |
|---|---|---|---|---|
| 0,0 | IS | 0,238 | 0,105 | 0,018 |
| 0,0 | FQE richtig | 0,006 | 0,001 | 0,000 |
| 0,0 | FQE ohne Rutschen | 0,020 | 0,019 | 0,018 |
| 0,0 | FQE Blöcke 2 × 2 | 0,017 | 0,014 | 0,014 |
| 0,0 | DR richtig / ohne Rutschen / Blöcke | 0,018 / 0,021 / 0,019 | 0,009 / 0,009 / 0,011 | 0,002 / 0,002 / 0,007 |
| 0,2 | IS | 0,019 | 0,005 | 0,002 |
| 0,2 | FQE richtig / ohne Rutschen / Blöcke | 0,006 / 0,031 / 0,011 | 0,002 / 0,030 / 0,006 | 0,001 / 0,030 / 0,005 |
| 0,45 | IS | 0,132 | 0,058 | 0,029 |
| 0,45 | FQE richtig / ohne Rutschen / Blöcke | 0,011 / 0,060 / 0,031 | 0,004 / 0,053 / 0,031 | 0,001 / 0,053 / 0,031 |

Die beiden hier gemessenen falschen Modelle behalten einen Fehler, der mit N kaum weiter sinkt (bei N = 200 000 im Mittel: ohne Rutschen 0,018 bis 0,053, je Labyrinth 0,010 bis 0,070; Blöcke 0,005 bis 0,031). DR mit falschem Modell kommt bei N = 200 000 auf 0,001 bis 0,009. FQE mit richtigem Modell ist je Labyrinth in 73 % bis 100 % der Fälle näher am wahren Wert als IS.

### Auswahl unter acht gelernten Politiken (60 Labyrinthe 400 bis 459, gap der gewählten, −1 je Schritt)

| Datenlage, N | IS | WIS | PDIS | FQE | DR | bester | Zufallswahl | fest c = 1 |
|---|---|---|---|---|---|---|---|---|
| Zufallsdaten, 2 000 | 0,874 | 0,874 | 0,898 | 0,869 | 0,874 | 0,796 | 0,874 | 0,801 |
| Zufallsdaten, 10 000 | 0,293 | 0,293 | 0,283 | 0,256 | 0,262 | 0,210 | 0,293 | 0,226 |
| Experte mit Rauschen, 2 000 | 0,594 | 0,012 | 0,726 | 0,003 | 0,004 | 0,001 | 0,242 | 0,001 |
| Experte mit Rauschen, 10 000 | 0,530 | 0,005 | 0,633 | 0,017 | 0,019 | 0,000 | 0,123 | 0,000 |
| Experte mit Fehlern, 2 000 | 0,391 | 0,327 | 0,664 | 0,049 | 0,059 | 0,027 | 0,354 | 0,032 |
| Experte mit Fehlern, 10 000 | 0,213 | 0,136 | 0,540 | 0,003 | 0,005 | 0,002 | 0,161 | 0,002 |

(„Experte mit Rauschen“: ε = 0,2. „Experte mit Fehlern“: in einem Viertel der Zustände eine feste zufällige Aktion, dazu ε = 0,2.) Bei Gleichstand steht in der Tabelle das Mittel über die höchstgeschätzten Kandidaten. **Bei Zufallsdaten** sind in allen 60 Labyrinthen alle acht IS-Schätzungen 0 (kein passender Log-Weg, N = 2 000 und 10 000): die Wahl mit IS ist dort eine Zufallswahl. **Mit den Daten beider Experten** wählen IS und PDIS bei −1 je Schritt **schlechter als die Zufallswahl** (beim Experten mit Rauschen mit mittlerem Rang 6,7 bis 7,1 von 8): Passt kein Log-Weg zu einer Kandidatin, ist ihre IS-Schätzung 0 und damit höher als die negativen wahren Werte. Beim Experten mit Fehlern sind in 53 (N = 2 000) bzw. 45 (N = 10 000) von 60 Labyrinthen sogar alle acht IS-Schätzungen 0. Mit 0 je Schritt wählt IS beim Experten mit Rauschen gap 0,008 (N = 2 000) bzw. 0,002 (N = 10 000), besser als die Zufallswahl.

**Gleichstände** bestimmen hier Zahlen: bei IS, Experte mit Rauschen, N = 2 000, ergibt die Regel „Mittel“ (oben verwendet) gap 0,594, ein fester Zufallsschlüssel 0,420, „erster“ 0,990, „letzter“ 0,848. Beim Experten mit Fehlern gäbe ein fester Zufallsschlüssel 0,231 bzw. 0,121 und damit scheinbar ein besseres Ergebnis als die Zufallswahl; im Mittel über die Gleichstände ist es schlechter.

**Abstimmen ohne Umgebung ist möglich.** Ob es einen festen Wert schlägt, hängt an Aufbau, Vergleichswert und Gleichstandsregel: über 240 Kombinationen (2 Belohnungen, 6 Datenlagen, 5 Verfahren, 4 Gleichstandsregeln) ist die Wahl in 238 höchstens 0,001 besser als der beste feste Kandidat; gegen den festen Abzug c = 1 gewinnen 9 Kombinationen um bis zu 0,014 (Standardfehler dieses größten Vorsprungs 0,013: nicht von null zu unterscheiden). Schlechter als c = 1 kann die Wahl dagegen deutlich sein: 177 Kombinationen liegen mehr als 0,01 darüber (FQE bis 0,253, IS bis 1,035).

## Ehrliche Grenzen

* Alle Zahlen gelten für Raster 8 × 8, Rutschen 0,1, γ = 0,99, Horizont 64 und die genannten Labyrinth-Mengen. Bei Richtung, Entfernungsmaßen und falschem Modell sind loggende und neue Politik ε-Experten, bei der Auswahl sind die Kandidaten gelernt. Zahlen verschiedener Labyrinth-Mengen nicht vermischen.
* Die Wahrscheinlichkeiten der loggenden Politik sind bekannt; geschätzte Wahrscheinlichkeiten und verdeckte Einflüsse (Konfundierung) sind nicht behandelt.
* Die exakte Streuung ist kein Fehler eines einzelnen Datensatzes; bei schwerem Schwanz liegt der gemessene Fehler weit darunter.
* FQE ist hier so gut, weil das Zählmodell im Raster richtig ist.
* Auswahl-Ergebnisse hängen an Belohnung, Datenlage und Gleichstandsregel; bei Zufallsdaten kann IS die Kandidaten gar nicht unterscheiden (alle Schätzungen 0).
* Nicht gemessen: marginalisierte Gewichte, Bellman-Fehler als Gütemaß, Näherung mit Merkmalen, andere Rutschwahrscheinlichkeiten und Rastergrößen.
* Die Voreinstell-Welt (Labyrinth 908, Daten-Seed 3001) im Live-Teil ist ein ausgesuchtes Beispiel, keine Messung.

## Quellen

Die Angaben zur Literatur sind nicht am Original geprüft.

* Jiang, N.; Li, L. (2016): Doubly Robust Off-policy Value Evaluation for Reinforcement Learning. arXiv 1511.03722. Doppelt robuste Bewertung für Folgen von Entscheidungen.
* Precup, D.; Sutton, R. S.; Singh, S. (2000): Eligibility Traces for Off-Policy Policy Evaluation. Gewichte je Schritt (PDIS).
* Liu, Q.; Li, L.; Tang, Z.; Zhou, D. (2018): Breaking the Curse of Horizon. arXiv 1810.12429. Marginalisierte Gewichte (hier nicht gemessen).
* Fujimoto, S. u. a. (2022): Why Should I Trust You, Bellman? arXiv 2201.12417. Bellman-Fehler als Gütemaß (hier nicht gemessen).
* Sutton, R. S.; Barto, A. G. (2018): Reinforcement Learning, 2. Auflage. IS und WIS.

## Verifikation

Die Suite hat 222 Tests (`pytest --collect-only -q tests`).

* **Handinstanz** in Brüchen (IS 2/3, WIS 1/2, PDIS 2/3, PDWIS 1/2, FQE 1/2, DR 1/2, wahr 1/2; exakte Varianz eines Wegs 3/4), auch durch die Routinen der Demo.
* **Orakel:** die Rückwärtsrechnung der Streuung gegen eine Aufzählung aller Wege einer 2 × 2-Welt (h = 3 und 5) und gegen eine Stichprobe von 300 000 Übergängen.
* **Eigenschaften:** Unverzerrtheit von IS, Gewicht 1 bei gleichen Politiken, WIS im Ertragsbereich, FQE im wahren Modell, DR bei exaktem Modell, gleiche Entfernung und gleiches Gewichtswachstum des Paars, Gleichstandsregeln.
* **Feste Vergleichswerte:** Prüfsummen der Logdaten, nachgerechnete Zeilen der vorgerechneten Tabellen.
* **Zahlen:** die im Befunde-Teil genannten Messwerte gegen die Messdaten; Richtungs- und Auswahltabelle auch im Wortlaut.

## Dateistruktur

| Datei | Inhalt |
|---|---|
| `app.py` | Streamlit-Oberfläche |
| `pot_constants.py`, `pot_presets.py`, `pot_layout.py` | Annahmen, Regler und Beispiele, fester Kopf |
| `pot_daten.py`, `pot_schaetzer.py`, `pot_exakt.py`, `pot_modelle.py`, `pot_auswahl.py` | Logdaten, Schätzer, exakte Größen, falsche Modelle, Auswahl |
| `pot_evaluation.py`, `pot_live.py`, `pot_visualization.py`, `pot_hand.py` | Auswertung und Urteile, Live-Rechnung, Bilder, Handinstanz |
| `rw_logdaten.py`, `rw_welt.py`, `rw_loeser.py`, `rw_rng.py` | gemeinsamer Datenkern der Reihe (unverändert) |
| `tools/pot_messen.py`, `messdaten/` | Vorrechnung und ihre Ergebnisse (CSV) |

Neu rechnen: `python tools/pot_messen.py` (auf einem Kern etwa 6 bis 7 Minuten unter Windows).

## Bewusst nicht umgesetzt

Marginalisierte Gewichte, Bellman-Fehler als Auswahlmaß, FQE mit linearer Näherung, unbekannte Verhaltenswahrscheinlichkeiten, Konfundierung und weitere Rastergrößen.

## Lokal ausführen

```
pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```
pip install -r requirements-dev.txt
pytest tests
```

Gebaut mit Streamlit, Plotly und NumPy.

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
