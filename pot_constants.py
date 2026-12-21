"""Feste Annahmen, Regler-Grenzen, Messaufbau und Farben der Demo „Eine Politik prüfen, ohne sie zu fahren“."""

# ---------------------------------------------------------------- Vehikel (Lagerroboter 8×8, Rutschen 0,1, Belohnung A: Schritt −1, Ziel +10, γ = 0,99)
ZEILEN = 8
RUTSCHEN = 0.1
HORIZONT = 64                      # Episodenlänge der Logdaten und Horizont der Bewertung im Reiter 1
GAMMA = 0.99

# ---------------------------------------------------------------- Reiter 1: eine Politik bewerten
EPS_B_WERTE = (0.3, 0.6)           # Rauschen beim Loggen
DEFAULT_EPS_B = 0.3
N_WERTE = (2000, 20000)            # Übergänge im Logdatensatz
DEFAULT_N = 20000
EPS_ZIEL = (0.0, 0.1, 0.2, 0.3, 0.45, 0.6, 0.9, 1.0)        # Rauschen der neuen Politik: 0 = immer die beste Aktion, 1 = Zufall
EPS_PLAN = (0.6, 0.45, 0.3, 0.2, 0.1, 0.0, 1.0)             # die sieben Ziele, über die die Rangaussage zur Entfernung gerechnet ist
LAB_BEWERTUNG = tuple(range(100, 160))                      # 60 Labyrinthe
SEED_BEWERTUNG = (7, 1)                                     # Daten-Seed = 7 · Labyrinth + 1
EPS_B_EXAKT = (0.1, 0.3, 0.6)                               # zusätzlich 0,1 für die Rangaussage
HORIZONTE = (8, 14, 20, 30, 64)

# Gleiche Entfernung (mittlere Gesamtvariation) in die eine und die andere Richtung: je Rauschen beim Loggen (gieriger, zufälliger)
PAARE = {0.3: (0.0, 0.6), 0.6: (0.3, 0.9)}

# ---------------------------------------------------------------- Reiter 1: falsches Modell (nur vorgerechnet)
LAB_MODELL = tuple(range(300, 330))
SEED_MODELL = (7, 11)
N_MODELL = (2000, 20000, 200000)
EPS_ZIEL_MODELL = (0.0, 0.2, 0.45)
EPS_B_MODELL = 0.3

# ---------------------------------------------------------------- Reiter 2: eine Politik auswählen
LAB_AUSWAHL = tuple(range(400, 460))
SEED_AUSWAHL = (7, 13)
ARTEN = ("zufall", "experte", "schlecht")
ART_NAMEN = {"zufall": "Zufallsdaten", "experte": "Experte mit Rauschen", "schlecht": "Experte mit Fehlern"}
DEFAULT_ART = "experte"
N_AUSWAHL = (2000, 10000)
DEFAULT_N_AUSWAHL = 2000
EPS_EXPERTE = 0.2                  # Rauschen der Experten in den Datenlagen „experte“ und „schlecht“
Q_SCHLECHT = 0.25                  # Anteil der Zustände, in denen der Experte mit Fehlern eine feste zufällige Aktion nimmt
STROM_AUSWAHL = 57                 # fester Zufallsschlüssel für Gleichstände unter den Kandidaten
KANDIDATEN = (("Q0", None), ("Ausschluss", 0.0), ("c=0,3", 0.3), ("c=1", 1.0), ("c=3", 3.0), ("c=10", 10.0), ("c=30", 30.0), ("c=100", 100.0))
# „Ausschluss“ ist nur die Kennung in messdaten/auswahl.csv. Gemeint ist „nie Belegtes zählt −100“ (verboten ist es nicht); angezeigt wird:
KANDIDAT_ANZEIGE = {"Ausschluss": "ohne Abzug"}
VERFAHREN = ("IS", "WIS", "PDIS", "FQE", "DR")             # Reihenfolge der Spalten in messdaten/auswahl.csv
VERFAHREN_BILD = ("IS", "WIS", "FQE", "DR")
VERFAHREN_NAMEN = {"IS": "mit Gewichten (IS)", "WIS": "Gewichte, normiert (WIS)", "PDIS": "Gewichte je Schritt (PDIS)",
                   "FQE": "mit Modell (FQE)", "DR": "beides (DR)"}
REGELN = ("zufall", "erster", "letzter", "mittel")          # Gleichstandsregeln
REGEL = "mittel"                   # Regel der Demo: Mittel über alle gleich hoch geschätzten (Erwartungswert einer zufälligen Wahl unter ihnen)
TOL_GLEICH = 1e-9

# ---------------------------------------------------------------- Live-Teil: ein Labyrinth, neue Datensätze
DEFAULT_SEED = 908                 # Beispielwelt
DATEN_SEED = 3001                  # erster Daten-Seed; die weiteren zählen hoch
LIVE_DATENSAETZE = 30
SEED_MIN, SEED_MAX = 0, 9999

# ---------------------------------------------------------------- Farben
FARBEN = {"IS": "#d62728", "WIS": "#ff9896", "PDIS": "#9467bd", "FQE": "#1f77b4", "DR": "#2ca02c", "exakt": "#d62728", "wahr": "#000000",
          "zufall": "#7f7f7f", "bester": "#2ca02c", "punkt": "#000000"}

# ---------------------------------------------------------------- Beispiele (Auswahlfeld in der Seitenleiste)
EIGENE_EINSTELLUNG = "eigene Einstellung"
PRESETS = {
    "Kernfall (20 000 Übergänge)": {"eps_b": 0.3, "n": 20000, "art": "experte", "n_auswahl": 2000, "seed": 908},
    "Wenige Daten (2 000 Übergänge)": {"eps_b": 0.3, "n": 2000, "art": "experte", "n_auswahl": 2000, "seed": 908},
    "Mehr Rauschen beim Loggen": {"eps_b": 0.6, "n": 20000, "art": "experte", "n_auswahl": 2000, "seed": 908},
    "Auswahl bei Zufallsdaten": {"eps_b": 0.3, "n": 20000, "art": "zufall", "n_auswahl": 2000, "seed": 908},
    "Auswahl: Experte mit Fehlern": {"eps_b": 0.3, "n": 20000, "art": "schlecht", "n_auswahl": 10000, "seed": 908},
}
PRESET_HELP = {
    "Kernfall (20 000 Übergänge)": "Rauschen beim Loggen 0,3, 20 000 Übergänge: zwei gleich weit entfernte Politiken werden sehr unterschiedlich gut bewertet.",
    "Wenige Daten (2 000 Übergänge)": "Wie der Kernfall, aber ein Zehntel der Daten.",
    "Mehr Rauschen beim Loggen": "Die loggende Politik war zufälliger (ε = 0,6): andere Paare mit gleicher Entfernung.",
    "Auswahl bei Zufallsdaten": "Reiter „Welche Politik wählen?“: die Logdaten stammen von zufälligen Fahrten.",
    "Auswahl: Experte mit Fehlern": "Reiter „Welche Politik wählen?“: ein Experte, der in einem Viertel der Zustände eine feste zufällige Aktion nimmt.",
}
DEFAULT_PRESET = "Kernfall (20 000 Übergänge)"
