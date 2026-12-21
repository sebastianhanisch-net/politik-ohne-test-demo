"""Eine Politik prüfen, ohne sie zu fahren: Bewerten und Auswählen aus Logdaten (IS, WIS, FQE, DR) - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Teil der Reihe „Offline-Reinforcement-Learning“. Ein Lagerroboter hat Fahrten aufgezeichnet; eine neue Fahrweise soll bewertet werden, ohne sie zu fahren.
Gleich weit weg von den Logdaten heißt nicht gleich gut prüfbar.

Lauffähig mit: streamlit run app.py
"""

import os

# BLAS auf einen Thread: muss vor dem ersten numpy-Import stehen (lineare Gleichungssysteme sind bei überbuchten Kernen sehr langsam).
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import streamlit as st  # noqa: E402

import pot_constants as C  # noqa: E402
import pot_evaluation as Ev  # noqa: E402
import pot_hand as H  # noqa: E402
import pot_live as Lv  # noqa: E402
import pot_visualization as V  # noqa: E402
from pot_layout import dunkles_design, kopf_css  # noqa: E402
from pot_presets import (  # noqa: E402
    beispiel_auswahl,
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sync_query_params,
)

st.set_page_config(page_title="Eine Politik prüfen, ohne sie zu fahren – Sebastian Hanisch", layout="wide")

GITHUB = "https://github.com/sebastianhanisch-net/"
OFF_POLICY = "https://sebastianhanisch-off-policy-demo.streamlit.app/"
REIHE = (f"Teil der Reihe „Offline-Reinforcement-Learning“: [Aus Logdaten lernen]({GITHUB}logdaten-lernen-demo), [Die Lücke in den Logdaten]({GITHUB}abdeckungsluecke-demo), "
         f"[Misstrauen gegen Lücken]({GITHUB}pessimismus-offline-demo), **diese Demo** und [Kopieren oder die Belohnung lesen?]({GITHUB}datenqualitaet-offline-demo).")


@st.cache_data(show_spinner=False, max_entries=8)
def _datensaetze(seed, eps_b, n):
    return Lv.datensaetze(seed, eps_b, n)


@st.cache_data(show_spinner=False, max_entries=8)
def _kandidaten(seed, art, n):
    return Lv.kandidaten_tabelle(seed, art, n)


@st.cache_data(show_spinner=False)
def _rang(belohnung):
    return Ev.rang_korrelationen(belohnung)


@st.cache_data(show_spinner=False)
def _abstimmen():
    return Ev.abstimmen_zaehlung()


z = Ev.zahl
tsd = Ev.tausend

# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in pot_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🔍 Eine Politik prüfen, ohne sie zu fahren")

gier_20, zuf_20 = Ev.paar(C.DEFAULT_EPS_B, 20000)
gier_2, zuf_2 = Ev.paar(C.DEFAULT_EPS_B, 2000)
st.markdown(
    f"""
Ein Lagerroboter hat seine Fahrten aufgezeichnet (**Logdaten**). Jetzt soll eine **neue Fahrweise** (Politik) bewertet werden, **ohne sie zu fahren**.
Die Kernfrage: **Wie gut geht das, und woran liegt es?**

**Gleich weit weg heißt nicht gleich gut prüfbar.** Zwei neue Politiken, die gleich weit von der aufgezeichneten entfernt liegen (mittlere Gesamtvariation {z(gier_20['tv'], 3)}),
werden mit der **Gewichtsmethode** sehr verschieden genau bewertet: bei 20 000 Übergängen ist der Fehler für die zufälligere **{z(zuf_20['IS'] / gier_20['IS'], 1)}-mal** so groß wie für die gierigere
({z(zuf_20['IS'])} gegen {z(gier_20['IS'])}), bei 2 000 Übergängen {z(zuf_2['IS'] / gier_2['IS'], 1)}-mal. Exakt gerechnet streut sie sogar **{Ev.verhaeltnis(zuf_20['exakt'] / gier_20['exakt'])}** so stark.
Das Gewicht wächst bei beiden je Schritt gleich, die zufälligere Politik läuft aber länger ({z(zuf_20['laenge'], 0)} statt {z(gier_20['laenge'], 0)} Schritte je Fahrt).
Ein **Modell aus Zählungen** bewertet beide gut, solange das Modell stimmt.
"""
)
st.info("Vorgerechnet auf Labyrinthen 8 × 8 mit Rutschen 0,1 (je Messung 60, beim falschen Modell 30). Belohnung: **−1 je Schritt, +10 am Ziel**, Horizont 64 Schritte. Ein **Übergang** ist ein Schritt der Logdaten "
        "(Zustand, Aktion, Belohnung, Folgezustand). Im ersten Reiter hat eine Politik geloggt, die meist die beste Aktion wählt und mit der Wahrscheinlichkeit ε eine zufällige; "
        "im zweiten wählt man die Datenlage.")

with st.expander("So funktioniert die Demo", expanded=True):
    st.markdown(
        f"""
1. **Die Welt:** ein Raster 8 × 8 mit Regalen; der Roboter startet unten links, das Ziel liegt oben rechts. Mit Wahrscheinlichkeit 0,1 rutscht er quer zur gewählten Richtung.
2. **Die Logdaten:** eine loggende Politik fährt, bis mindestens so viele Übergänge gesammelt sind wie eingestellt (ganze Fahrten, höchstens 64 Schritte).
3. **Die neue Politik:** dieselbe Art, mit anderem Zufallsanteil ε. Gesucht ist ihr Wert, also der erwartete Ertrag vom Start aus.
4. **Vier Wege, ihn zu schätzen:**
   * **mit Gewichten (IS):** jede geloggte Fahrt zählt mit einem Gewicht: Produkt über alle Schritte von „Chance der Aktion unter der neuen Politik geteilt durch Chance unter der loggenden“.
   * **Gewichte, normiert (WIS):** dasselbe, geteilt durch die Summe der Gewichte. Passt kein Log-Weg (Summe 0), setzt die Demo den mittleren Ertrag der Logs ein.
   * **mit Modell (FQE):** aus den Logdaten zählen, wohin jede Aktion führt, und in diesem Modell die neue Politik durchrechnen.
   * **beides (DR, doppelt robust):** Modell plus gewichtete Korrektur seiner Fehler.
5. **Fehler:** Abstand zum wahren Wert (Wurzel aus dem mittleren quadratischen Abstand über 60 Labyrinthe, je Labyrinth ein Datensatz), geteilt durch den Abstand zwischen Experte und Zufall. 0 = genau, 1 = so groß wie dieser Abstand.

Wer die Frage zuerst an einer Entscheidung je Fall kennenlernen will: [Auswertung aus Logdaten: Off-Policy-Evaluation]({OFF_POLICY}) (ein Abschnitt dort geht auch über mehrere Wochen).
"""
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Beispiel zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    st.header("🎯 Beispiele")
    beispiel_auswahl()
    st.header("⚙️ Einstellungen")
    seed = st.number_input("Zufalls-Seed", *bounds("seed_input"), key="seed_input", step=1,
                           help="Wählt das Labyrinth für die Live-Teile („Datensätze live ziehen“ und „Ein Labyrinth ansehen“). Die Bilder der Reiter zeigen Mittel über 60 Labyrinthe und ändern sich damit nicht.")
    st.button("🎲 Anderes Labyrinth", width="stretch", on_click=randomize_seed)

tab_pruefen, tab_waehlen = st.tabs(["Wie schwer ist die Prüfung?", "Welche Politik wählen?"])

# ---------------------------------------------------------------- Reiter 1
with tab_pruefen:
    st.markdown("Der Roboter will eine neue Fahrweise prüfen, ohne sie zu fahren. **Wie groß ist der Fehler**, wenn man nur Logdaten einer anderen Fahrweise hat?")
    c1, c2 = st.columns(2)
    eps_b = c1.radio("Rauschen beim Loggen", list(C.EPS_B_WERTE), format_func=lambda x: f"ε = {z(x, 1)}", key="eps_b_radio", horizontal=True,
                     help="Zufallsanteil der Politik, die die Logdaten erzeugt hat.")
    n = c2.radio("Datenmenge (Übergänge)", list(C.N_WERTE), format_func=tsd, key="n_radio", horizontal=True)
    exakt_an = st.toggle("zeige die exakte Streuung", key="exakt_toggle",
                         help="Gestrichelt: wie stark die Schätzung der Gewichtsmethode über unendlich viele Datensätze gleicher Größe streut (ohne Stichprobe gerechnet).")
    st.markdown("**Fehler je Verfahren** · Belohnung −1 je Schritt, +10 am Ziel · Mittel über 60 Labyrinthe, Balken: Standardfehler")
    st.plotly_chart(V.fig_fehler(eps_b, n, exakt_an), width="stretch", key="fig_fehler")
    art, text = Ev.urteil_richtung_zelle(eps_b, n)
    getattr(st, art)(text)
    g, zuf = Ev.paar(eps_b, n)
    st.caption(f"Die zwei Ringe liegen gleich weit von der loggenden Politik (ε = {z(g['eps_pi'], 1)} und {z(zuf['eps_pi'], 1)}). Exakte Streuung der Gewichtsmethode bei {tsd(n)} Übergängen: "
               f"gierigere {Ev.gross(g['exakt'])}, zufälligere {Ev.gross(zuf['exakt'])}. Fehler mit Modell (FQE): {z(g['FQE'])} bzw. {z(zuf['FQE'])}.")
    if exakt_an:
        st.markdown("Die gestrichelte Linie zeigt, dass der **gemessene** Fehler weit **unter** der wahren Streuung liegen kann: die seltenen riesigen Gewichte, die sie "
                    "bestimmen, kommen in einem einzelnen Datensatz meist nicht vor. Gemessen sieht es dann harmloser aus, als es ist.")

    if st.toggle("Datensätze live ziehen (ein Labyrinth)", key="live_toggle",
                 help=f"Zieht {C.LIVE_DATENSAETZE} neue Datensätze im Labyrinth des Zufalls-Seeds (Daten-Seeds {C.DATEN_SEED} bis {C.DATEN_SEED + C.LIVE_DATENSAETZE - 1})."):
        with st.spinner("Rechnet …"):
            d = _datensaetze(int(seed), eps_b, n)
        st.plotly_chart(V.fig_live(d), width="stretch", key="fig_live")
        hinweis = " Labyrinth 908 ist ein ausgewähltes Beispiel, keine Messung." if int(seed) == C.DEFAULT_SEED else ""
        st.caption(f"Labyrinth {int(seed)}, je Datensatz {tsd(n)} Übergänge, Daten-Seeds {d['seeds'][0]} bis {d['seeds'][-1]}. Exakte Streuung der Gewichtsmethode in diesem Labyrinth: "
                   f"gierigere {Ev.gross(d['exakt'][0])}, zufälligere {Ev.gross(d['exakt'][1])}.{hinweis}")
        st.markdown(f"**Der erste Datensatz (Daten-Seed {d['seeds'][0]}): Fehler je Verfahren** (Schätzung − wahr, normiert)")
        st.table([{"Politik": f"{name} (ε = {z(e, 1)})", **{v: z(d["erster"][i][v]) for v in ("IS", "WIS", "PDIS", "FQE", "DR")}}
                  for i, (name, e) in enumerate(zip(("gierigere", "zufälligere"), d["ziele"]))])

# ---------------------------------------------------------------- Reiter 2
with tab_waehlen:
    st.markdown("**Acht Fahrweisen sind gelernt. Welche ist die beste, ohne sie auszuprobieren?** Jede wird auf zurückgehaltenen Logdaten geschätzt, die höchste Schätzung gewinnt.")
    c1, c2 = st.columns(2)
    art_wahl = c1.radio("Datenlage", list(C.ARTEN), format_func=C.ART_NAMEN.get, key="art_radio", horizontal=True,
                        help="Zufallsdaten: gleichverteilte Aktionen. Experte mit Rauschen: meist beste Aktion, ε = 0,2 zufällig. Experte mit Fehlern: in einem Viertel der Zustände eine feste zufällige Aktion, dazu ε = 0,2.")
    n_wahl = c2.radio("Datenmenge (Übergänge)", list(C.N_AUSWAHL), format_func=tsd, key="n_auswahl_radio", horizontal=True)
    st.markdown("**gap der gewählten Politik** · Belohnung −1 je Schritt, +10 am Ziel · Mittel über 60 Labyrinthe, Balken: Standardfehler · bei Gleichstand Mittel über die höchstgeschätzten")
    st.plotly_chart(V.fig_auswahl(art_wahl, n_wahl), width="stretch", key="fig_auswahl")
    art, text = Ev.urteil_auswahl_zelle(art_wahl, n_wahl)
    getattr(st, art)(text)
    is_a, is_b = Ev.auswahl_gap(art_wahl, n_wahl, "IS")[0], Ev.auswahl_gap(art_wahl, n_wahl, "IS", "B")[0]
    st.markdown(f"**Und mit anderer Belohnung?** Mit 0 je Schritt und +10 am Ziel wählt die Gewichtsmethode (IS) hier gap **{z(is_b)}** (mit −1 je Schritt: {z(is_a)}). "
                "Passt kein Log-Weg zu einer Fahrweise, ist ihre IS-Schätzung 0. Bei −1 je Schritt ist 0 viel höher als jeder echte Wert, bei 0 je Schritt ist 0 der schlechteste mögliche Wert.")
    st.caption("Gleichstände an der Spitze (verschiedene Politiken mit derselben höchsten Schätzung), Zahl der Labyrinthe von 60: "
               + ", ".join(f"{v} {Ev.gleichstaende(art_wahl, n_wahl, v)}" for v in C.VERFAHREN_BILD)
               + ". Bei Gleichstand zählt das Mittel über alle gleich hoch geschätzten Kandidaten, also der Erwartungswert einer zufälligen Wahl unter ihnen; so hängt keine Zahl "
               "an einem einzelnen Los oder an der Reihenfolge der Liste. Passt kein Log-Weg (Summe der Gewichte 0), setzt die Demo für WIS den mittleren Ertrag der Logs ein; "
               "solche Kandidaten bekommen dieselbe Schätzung.")
    st.caption("gap = wie weit die gewählte Politik vom Optimum entfernt ist: 0 = optimal, 1 = so schlecht wie Zufall (hier mit unbegrenzter Fahrtlänge gerechnet). Die acht Kandidaten: Q0 (unbelegte Paare gelten als Wert 0), "
               "ohne Abzug (nie Belegtes zählt −100, ist aber nicht verboten) und sechs Abzüge c/√n mit c von 0,3 bis 100. Gelernt auf der einen Hälfte der Fahrten, geschätzt auf der anderen (Horizont 64).")
    a = _abstimmen()
    st.markdown(f"**Abstimmen ohne Umgebung ist möglich.** Ob es einen festen Wert schlägt, hängt an Aufbau, Vergleichswert und Gleichstandsregel: über {a['kombinationen']} Kombinationen "
                f"aus Belohnung, Daten, Verfahren und Gleichstandsregel ist die Wahl in {a['nicht_besser']} höchstens 0,001 besser als der beste feste Kandidat. Gegen den festen Abzug c = 1 "
                f"gewinnen {a['gewinnt_c1']} Kombinationen um bis zu {z(a['vorsprung_c1'])} (Standardfehler dieses Vorsprungs {z(a['se_vorsprung'])}: nicht von null zu unterscheiden). "
                f"Schlechter als c = 1 kann die Wahl dagegen deutlich sein: {a['verliert_c1']} Kombinationen liegen mehr als 0,01 darüber (FQE bis {z(a['nachteil']['FQE'])}, "
                f"IS bis {z(a['nachteil']['IS'])}).")

    if st.toggle("Ein Labyrinth ansehen (Kandidaten und Schätzungen)", key="kandidaten_toggle"):
        with st.spinner("Rechnet …"):
            zeilen, wahl = _kandidaten(int(seed), art_wahl, n_wahl)
        st.table([{"Kandidat": C.KANDIDAT_ANZEIGE.get(r["kandidat"], r["kandidat"]), "wahrer gap": z(r["gap"]), **{v: z(r[f"{v}_A"], 2) + (" ◀" if i in wahl[v]["top"] else "") for v in C.VERFAHREN_BILD}}
                  for i, r in enumerate(zeilen)])
        gleich = [f"{v}: {wahl[v]['gleich']} verschiedene Politiken" for v in C.VERFAHREN_BILD if wahl[v]["gleich"] > 1]
        st.caption(f"Labyrinth {int(seed)} (Daten-Seed {7 * int(seed) + 13}), ein Datensatz, kein Befund. Spalten: Schätzung des Ertrags; ◀ = höchste Schätzung (bei mehreren zählt das Mittel ihrer gap). "
                   + ("Gleichstand an der Spitze bei " + "; ".join(gleich) + "." if gleich else "Kein Gleichstand an der Spitze."))

# ---------------------------------------------------------------- Fachteil
with st.expander("🔬 Fachteil: exakte Streuung, Entfernungsmaße, falsches Modell"):
    st.markdown("**Warum wächst die Streuung mit der Weglänge?** Die exakte Streuung wird ohne Stichprobe per Rückwärtsrechnung über Schritte und Zustände ermittelt. "
                "Mit dem Horizont h wächst sie für die zufälligere Politik (ε = 0,6, loggend ε = 0,3), für die gierigere (ε = 0) ab h = 14 kaum noch (Standardabweichung je Fahrt in Belohnungseinheiten):")
    tab_a, tab_b = Ev.horizont_tabelle("a"), Ev.horizont_tabelle("b")

    def _zf(x):
        return "–" if x != x else (z(x, 1) if x < 100 else tsd(x))

    def _vh(r):
        """Verhältnis mit so vielen Stellen, dass kleine Werte nicht als 0,0 erscheinen."""
        return "–" if r != r else z(r, 3 if r < 0.01 else 2 if r < 1 else 1)

    st.table([{"Horizont h": h, "zufälliger (−1/Schritt)": _zf(va), "gieriger (−1/Schritt)": _zf(vb), "Verhältnis": _vh(r),
               "zufälliger (0/Schritt)": _zf(wa), "gieriger (0/Schritt)": _zf(wb), "Verhältnis (0/Schritt)": _vh(s)}
              for (h, va, vb, r), (_, wa, wb, s) in zip(tab_a, tab_b)])
    st.caption("Bei h = 8 ist das Ziel nicht erreichbar (vom Start aus sind mindestens 14 Schritte nötig); mit 0 je Schritt sind dann alle Erträge 0.")
    bz20, bg20 = Ev.belohnung_b_fehler(20000, 0.6)[0], Ev.belohnung_b_fehler(20000, 0.0)[0]
    bz2, bg2 = Ev.belohnung_b_fehler(2000, 0.6)[0], Ev.belohnung_b_fehler(2000, 0.0)[0]
    st.markdown(f"**Die Größe gehört zur Belohnung −1 je Schritt.** Mit 0 je Schritt (dieselben Politiken und Daten) ist der gemessene Faktor zwischen den beiden IS-Fehlern nur "
                f"**{z(bz20 / bg20, 1)}** (20 000 Übergänge) bzw. **{z(bz2 / bg2, 1)}** (2 000): kein großer Unterschied, obwohl die exakte Streuung bei Horizont 64 noch {z(tab_b[-1][3], 0)}-mal so groß ist.")
    ra, rb = _rang("a"), _rang("b")
    st.markdown("**Welches Entfernungsmaß ordnet die Streuung am besten?** Rangkorrelation (Spearman) zwischen log der exakten Streuung und dem Maß über 18 Zellen "
                "(3 loggende Politiken × 7 neue Politiken ohne die eigene; je Zelle Mittel über 60 Labyrinthe). Größtes π/b und Rényi-2 sagen, wie stark das Gewicht "
                "je Schritt wächst; die Weglänge sagt, über wie viele Schritte. Das ist eine Aussage über diese Zellen, kein allgemeines Gesetz.")
    st.table([{"Maß": name, "−1 je Schritt": z(ra[k]), "0 je Schritt": z(rb[k])} for k, name in Ev.MASSE])

    st.markdown("**Wenn das Modell falsch ist** (30 Labyrinthe 300 bis 329, loggend ε = 0,3; normierter Fehler). Das Zählmodell im Raster ist richtig; dagegen stehen zwei "
                "Vereinfachungen: **ohne Rutschen** (je Zustand und Aktion nur der häufigste Folgezustand) und **Blöcke** (je 2 × 2 Zellen ein Zustand).")
    zeilen_m = []
    namen = {"IS": "Gewichte (IS)", "FQE": "Modell richtig", "FQE_ohne": "Modell ohne Rutschen", "FQE_block": "Modell Blöcke", "DR": "DR (Modell richtig)",
             "DR_ohne": "DR (ohne Rutschen)", "DR_block": "DR (Blöcke)"}
    for ep in C.EPS_ZIEL_MODELL:
        for v, name in namen.items():
            zeilen_m.append({"ε neue Politik": z(ep, 2), "Schätzer": name, **{f"N = {tsd(m)}": z(Ev.modell_fehler(m, ep, v)[0]) for m in C.N_MODELL}})
    st.table(zeilen_m)
    boden = [Ev.modell_fehler(C.N_MODELL[-1], e, "FQE_ohne")[0] for e in C.EPS_ZIEL_MODELL]
    dr_alle = [Ev.modell_fehler(C.N_MODELL[-1], e, v)[0] for e in C.EPS_ZIEL_MODELL for v in ("DR_ohne", "DR_block")]
    st.markdown(f"Die beiden hier gemessenen falschen Modelle behalten einen **Fehler, der mit mehr Daten kaum weiter sinkt** (ohne Rutschen bei {tsd(C.N_MODELL[-1])} Übergängen noch {z(min(boden))} bis {z(max(boden))}). "
                f"IS sinkt dagegen weiter. **DR** korrigiert das falsche Modell mit den Gewichten und bleibt bei {tsd(C.N_MODELL[-1])} Übergängen bei {z(min(dr_alle))} bis {z(max(dr_alle))}.")

    st.markdown(
        """
**Gewichte je Schritt (PDIS)** gewichtet jeden Schritt nur mit den Gewichten bis dahin. Weiter gibt es **marginalisierte Gewichte** (Liu u. a. 2018, arXiv 1810.12429), die statt des Produkts
die Häufigkeiten der Zustände vergleichen und den Fluch langer Wege umgehen sollen, und den **Bellman-Fehler** als Gütemaß (Fujimoto u. a. 2022, arXiv 2201.12417: er ist nur lose mit dem Wertfehler verbunden).
Beides ist hier **nicht gemessen**; die Angaben zur Literatur sind nicht am Original geprüft. Zu DR: Jiang und Li 2016 (arXiv 1511.03722), ebenfalls nicht am Original geprüft.

**Nicht verwechseln mit „Off-policy“:** beim Q-Learning heißt Off-policy, dass gelernt wird, während anders gehandelt wird. Die Demo
[Off-Policy-Evaluation](https://sebastianhanisch-off-policy-demo.streamlit.app/) behandelt vor allem die Bewertung einer Entscheidung je Fall und zeigt in einem Abschnitt, wie Gewichte über
mehrere Wochen wachsen. Hier geht es um Wege über viele Schritte: Modell (FQE), falsches Modell, exakte Streuung und die Auswahl unter gelernten Politiken. Das falsche Modell „ohne Rutschen“
ist wie das der [Dyna-Q-Demo](https://sebastianhanisch-dyna-q-demo.streamlit.app/) deterministisch: dort gilt der zuletzt beobachtete Ausgang, hier der häufigste.
"""
    )

with st.expander("✍️ Rechnen von Hand"):
    h = H.schaetzer()
    _, var = H.exakte_momente()
    st.markdown(
        f"""
Drei Zellen, zwei Aktionen, zwei Schritte, Abzinsung 1/2. In Zelle 0 gibt Aktion 0 die Belohnung −1, Aktion 1 die Belohnung 0; beide führen nach Zelle 1. Dort gibt Aktion 0 −1, Aktion 1 +3, dann ist Schluss.
Geloggt wird mit je 1/2. Bewertet werden soll: „Aktion 0 in Zelle 0, Aktion 1 in Zelle 1“. Wahrer Wert: −1 + ½ · 3 = **{H.WAHR}**.

Ein Weg zählt mit Gewicht 4 nur, wenn er genau diese Aktionen nimmt (2 · 2), sonst mit 0. Über alle vier gleich wahrscheinlichen Wege ist E[ρG] = **{H.exakte_momente()[0]}** (unverzerrt), die Varianz eines Wegs **{var}**.

Drei geloggte Wege, (0,0), (0,1), (1,1) (Aktion in Zelle 0, Aktion in Zelle 1):
"""
    )
    st.table([{"Verfahren": k, "Schätzung": str(v)} for k, v in h.items()])
    st.caption("IS springt neben den wahren Wert, die normierte Fassung trifft ihn, das Modell trifft ihn, weil beide Zielschritte belegt sind (DR korrigiert dann um 0).")

with st.expander("🚧 Wo die Annahmen enden"):
    st.markdown(
        """
* Alle Zahlen gelten für das Raster 8 × 8 mit Rutschen 0,1, Abzinsung 0,99, Horizont 64 und die genannten Labyrinth-Mengen. Im ersten Reiter und im Fachteil sind loggende und neue Politik Experten mit Zufallsanteil ε, im zweiten Reiter sind die Kandidaten gelernt. Zahlen verschiedener Labyrinth-Mengen nicht vermischen.
* Die Wahrscheinlichkeiten der loggenden Politik sind **bekannt**. Unbekannt oder geschätzt, oder mit verdeckten Einflüssen (Konfundierung), ist hier nicht behandelt.
* Der gemessene Fehler der Gewichtsmethode kann weit unter der wahren Streuung liegen: IS ist im Mittel über alle Datensätze unverzerrt, ein einzelner Datensatz liegt bei schwerem Schwanz meist daneben.
* Die mittlere Gesamtvariation allein reicht nicht, um die Prüfbarkeit zu beurteilen; es zählen auch die Weglänge und das Wachstum je Schritt.
* Das Modell (FQE) ist hier so gut, weil das Zählmodell im Raster **richtig** ist. Die beiden hier gemessenen falschen Modelle haben einen Fehlerboden.
* Die Auswahl-Ergebnisse hängen an Belohnung, Datenlage und Gleichstandsregel; bei Zufallsdaten kann die Gewichtsmethode die Kandidaten gar nicht unterscheiden (alle Schätzungen 0).
* Nicht gemessen: marginalisierte Gewichte, Bellman-Fehler, Näherung mit Merkmalen, andere Rutschwahrscheinlichkeiten und Rastergrößen.
"""
    )

with st.expander("📐 Mathematische Formulierung"):
    st.markdown("Loggende Politik $b(a\\mid s)$, neue Politik $\\pi(a\\mid s)$, Abzinsung $\\gamma = 0{,}99$, Horizont $h = 64$. Gewicht bis Schritt $t$ und Ertrag einer Fahrt:")
    st.latex(r"\rho_t = \prod_{k\le t} \frac{\pi(a_k\mid s_k)}{b(a_k\mid s_k)}, \qquad G = \sum_{t<h} \gamma^t r_t")
    st.latex(r"\hat V_{\mathrm{IS}} = \frac1E\sum_{i} \rho^{(i)}_{h} G^{(i)}, \quad \hat V_{\mathrm{WIS}} = \frac{\sum_i \rho^{(i)}_h G^{(i)}}{\sum_i \rho^{(i)}_h}, \quad "
             r"\hat V_{\mathrm{PDIS}} = \frac1E\sum_i\sum_{t<h}\gamma^t \rho^{(i)}_t r^{(i)}_t")
    st.markdown("**FQE** rechnet im Zählmodell $\\hat P, \\hat R$ rückwärts (unbelegte Paare bleiben stehen): $Q_k(s,a) = \\hat R(s,a) + \\gamma\\sum_{s'}\\hat P(s'\\mid s,a) V_{k-1}(s')$, $V_k(s) = \\sum_a \\pi(a\\mid s) Q_k(s,a)$. "
                "**DR** (2-fach kreuzvalidiert: Modell aus der einen Hälfte der Fahrten, Korrektur auf der anderen):")
    st.latex(r"\hat V_{\mathrm{DR}} = \frac1E\sum_i\Big(V_h(s_0) + \sum_{t<h}\gamma^t\rho^{(i)}_t\big[r_t + \gamma V_{h-t-1}(s_{t+1}) - Q_{h-t}(s_t,a_t)\big]\Big)")
    st.markdown("**Exakte Streuung** (je Fahrt): mit $Y = E_b[\\rho^2]$, $X = E_b[\\rho^2 G]$, $U = E_b[\\rho^2 G^2]$, rückwärts über Schritte und Zustände gerechnet, ist")
    st.latex(r"\mathrm{Var}_b(\rho G) = U(s_0) - V_h(s_0)^2, \qquad \sigma(\hat V_{\mathrm{IS}}) \approx \sqrt{\mathrm{Var}_b(\rho G) / (N / \bar L_b)}")
    st.markdown("mit $\\bar L_b$ = mittlere Fahrtlänge unter $b$. **Gesamtvariation:** $\\mathrm{TV} = \\sum_s d_b(s)\\,\\tfrac12\\sum_a |\\pi(a\\mid s) - b(a\\mid s)|$; **Rényi-2** je Schritt: "
                "$\\sum_s d_b(s) \\sum_a \\pi(a\\mid s)^2 / b(a\\mid s)$; $d_b$ = auf Summe 1 normierte abgezinste Besuche der loggenden Politik. "
                "Ist die Summe der Gewichte 0, setzt die Demo für $\\hat V_{\\mathrm{WIS}}$ den mittleren Ertrag der Logs ein.")

st.markdown(REIHE)
st.markdown(f"Code: [politik-ohne-test-demo auf GitHub]({GITHUB}politik-ohne-test-demo).")
st.caption("Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning "
           "([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).")

sync_query_params({"eps_b_radio": eps_b, "n_radio": n, "art_radio": art_wahl, "n_auswahl_radio": n_wahl, "seed_input": int(seed)})
