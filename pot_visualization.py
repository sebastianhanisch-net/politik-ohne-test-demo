"""Die drei Bilder der App (Plotly). Die y-Achsen sind je Ansicht fest, damit beim Umschalten nichts springt."""

import numpy as np
import plotly.graph_objects as go

import pot_constants as C
import pot_evaluation as Ev

LINIEN = ("IS", "WIS", "FQE", "DR")
Y_BEREICH = (-3.6, 0.6)            # log10, ohne exakte Streuung
Y_BEREICH_EXAKT = (-3.6, 13.0)     # log10, mit exakter Streuung


def _achsen(fig, hoehe):
    fig.update_layout(height=hoehe, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.22))


def fig_fehler(eps_b, n, exakt_an=False):
    """Normierter Fehler (RMSE über 60 Labyrinthe) je Verfahren über das Rauschen der neuen Politik; die zwei Punkte gleicher Entfernung sind markiert."""
    fig = go.Figure()
    x = list(C.EPS_ZIEL)
    for v in LINIEN:
        werte = [Ev.fehler(eps_b, n, e, v) for e in x]
        fig.add_trace(go.Scatter(x=x, y=[w[0] for w in werte], mode="lines+markers", name=C.VERFAHREN_NAMEN[v],
                                 line=dict(color=C.FARBEN[v]), error_y=dict(type="data", array=[w[1] for w in werte], thickness=1, width=2),
                                 hovertemplate="ε = %{x}<br>Fehler %{y:.3f}<extra>" + v + "</extra>"))
    if exakt_an:
        fig.add_trace(go.Scatter(x=x, y=[Ev.streuung_exakt(eps_b, e, n) for e in x], mode="lines", name="exakte Streuung von IS",
                                 line=dict(color=C.FARBEN["exakt"], dash="dash"), hovertemplate="ε = %{x}<br>exakte Streuung %{y:.3g}<extra></extra>"))
    g, z = Ev.paar(eps_b, n)
    for p, ax, name in ((g, 40, "gierigere"), (z, -40, "zufälligere")):
        fig.add_trace(go.Scatter(x=[p["eps_pi"]], y=[p["IS"]], mode="markers", showlegend=False, hoverinfo="skip",
                                 marker=dict(symbol="circle-open", size=18, color=C.FARBEN["punkt"], line=dict(width=2))))
        fig.add_annotation(x=p["eps_pi"], y=np.log10(p["IS"]), ax=ax, ay=-48, text=f"{name}: {Ev.zahl(p['IS'])}<br>{Ev.zahl(p['laenge'], 0)} Schritte je Fahrt",
                           showarrow=True, arrowhead=2, font=dict(size=12), bgcolor="rgba(255,255,255,0.85)", bordercolor="rgba(128,128,128,0.6)")
    fig.add_vline(x=eps_b, line_dash="dot", line_color="gray", annotation_text="so wurde geloggt", annotation_position="bottom right")
    fig.update_xaxes(title="Rauschen ε der neuen Politik (0 = immer die beste Aktion, 1 = reiner Zufall)", tickvals=x, range=[-0.04, 1.04])
    bereich = Y_BEREICH_EXAKT if exakt_an else Y_BEREICH
    fig.update_yaxes(title="Fehler (normiert, logarithmisch)", type="log", range=list(bereich))
    _achsen(fig, 470)
    return fig


def fig_live(daten):
    """Fehler je Datensatz (ein Labyrinth): IS und FQE für die gierigere und die zufälligere Politik des Paars; die Linie bei 0 ist der wahre Wert."""
    fig = go.Figure()
    namen = ["gierigere", "zufälligere"]
    anzahl = len(daten["seeds"])
    for v, versatz in (("IS", -0.17), ("FQE", 0.17)):
        xs, ys, txt = [], [], []
        for i in range(2):
            xs += list(i + versatz + 0.22 * (np.arange(anzahl) / max(anzahl - 1, 1) - 0.5))
            ys += list(daten["fehler"][v][i])
            txt += [f"Daten-Seed {s}" for s in daten["seeds"]]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", name=C.VERFAHREN_NAMEN[v], text=txt, marker=dict(color=C.FARBEN[v], size=7, opacity=0.75),
                                 hovertemplate="%{text}<br>Fehler %{y:.3f}<extra>" + v + "</extra>"))
    fig.add_hline(y=0, line_color=C.FARBEN["wahr"], line_width=1, annotation_text="wahrer Wert", annotation_position="top left")
    fig.update_xaxes(tickvals=[0, 1], ticktext=[f"{n} (ε = {Ev.zahl(e, 1)})" for n, e in zip(namen, daten["ziele"])], range=[-0.5, 1.5])
    fig.update_yaxes(title="Schätzung − wahr (normiert)")
    _achsen(fig, 380)
    return fig


def fig_auswahl(art, n):
    """gap der gewählten Politik je Auswahlverfahren; Linien: Zufallswahl und bester Kandidat."""
    ref = Ev.vergleichswerte(art, n)
    werte = [Ev.auswahl_gap(art, n, v) for v in C.VERFAHREN_BILD]
    fig = go.Figure(go.Bar(x=[C.VERFAHREN_NAMEN[v] for v in C.VERFAHREN_BILD], y=[w[0] for w in werte], marker_color=[C.FARBEN[v] for v in C.VERFAHREN_BILD],
                           error_y=dict(type="data", array=[w[1] for w in werte], thickness=1, width=4), text=[Ev.zahl(w[0]) for w in werte], textposition="outside",
                           hovertemplate="%{x}<br>gap %{y:.3f}<extra></extra>", showlegend=False))
    fig.add_hline(y=ref["Zufallswahl"][0], line_dash="dash", line_color=C.FARBEN["zufall"], annotation_text=f"Zufall gewählt {Ev.zahl(ref['Zufallswahl'][0])}",
                  annotation_position="top right")
    fig.add_hline(y=ref["bester"][0], line_dash="dot", line_color=C.FARBEN["bester"], annotation_text=f"bester Kandidat {Ev.zahl(ref['bester'][0])}",
                  annotation_position="top left")
    fig.update_yaxes(title="gap der gewählten Politik (0 = optimal, 1 = wie Zufall)", range=[0, 1.05])
    _achsen(fig, 420)
    return fig
