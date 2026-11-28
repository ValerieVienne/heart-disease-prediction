"""Charts for the app. Colours were checked with a colour-blindness and contrast validator.

Tiers use one blue from light to dark (an ordered scale). Green and red are avoided for tiers,
because green would suggest that "low risk" means "safe".
"""
import altair as alt
import pandas as pd

BLUE, ORANGE, RED = "#2a78d6", "#eb6834", "#e34948"
TIER_COLORS = {"low": "#86b6ef", "medium": "#2a78d6", "high": "#104281"}
INK, SECONDARY, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
PERCENT = alt.Axis(format=".0%", tickCount=6)


def style(chart):
    return (chart.configure_view(stroke=None)
            .configure_axis(gridColor=GRID, domainColor="#c3c2b7", tickColor="#c3c2b7",
                            labelColor=SECONDARY, titleColor=SECONDARY, labelFontSize=13,
                            titleFontSize=13, labelLimit=320)
            .configure_legend(labelColor=SECONDARY, titleColor=SECONDARY, orient="top", labelFontSize=13))


def risk_scale(probability, low_edge, threshold):
    """The three tiers on a 0 to 100% line, with a marker for this estimate.

    Tier names sit above the line, so no legend is needed. The two narrow tiers are named together
    with their ranges in the line of text below.
    """
    bands = pd.DataFrame([
        {"tier": "Low", "from": 0.0, "to": low_edge - 0.002, "range": "up to 10%"},
        {"tier": "Medium", "from": low_edge + 0.002, "to": threshold - 0.002, "range": "above 10%, up to 30%"},
        {"tier": "High", "from": threshold + 0.002, "to": 1.0, "range": "above 30%"},
    ])
    bands["middle"] = (bands["from"] + bands["to"]) / 2
    x = alt.X("from:Q", scale=alt.Scale(domain=[0, 1]), axis=None)
    bars = alt.Chart(bands).mark_rect().encode(
        x=x, x2="to:Q", y=alt.value(38), y2=alt.value(66),
        color=alt.Color("tier:N", legend=None,
                        scale=alt.Scale(domain=["Low", "Medium", "High"], range=list(TIER_COLORS.values()))),
        tooltip=[alt.Tooltip("tier:N", title="Tier"), alt.Tooltip("range:N", title="Estimate")])
    names = alt.Chart(bands).mark_text(color=SECONDARY, fontSize=13).encode(
        x="middle:Q", y=alt.value(80), text="tier:N")
    point = pd.DataFrame({"p": [probability], "label": [f"This estimate: {probability:.1%}"]})
    rule = alt.Chart(point).mark_rule(color=INK, strokeWidth=3).encode(
        x="p:Q", y=alt.value(26), y2=alt.value(70), tooltip=[alt.Tooltip("label:N", title="Marker")])
    align = "left" if probability < 0.3 else "right" if probability > 0.7 else "center"
    label = alt.Chart(point).mark_text(color=INK, fontSize=14, fontWeight="bold", align=align).encode(
        x="p:Q", y=alt.value(14), text="label:N")
    return style(alt.layer(bars, names, rule, label).properties(height=90))


def signed_bars(table, x_title, value_title):
    """Horizontal bars around zero. `table`: name, value, direction, detail."""
    order = table.sort_values("value", key=abs, ascending=False)["name"].tolist()
    bars = alt.Chart(table).mark_bar(cornerRadiusEnd=4, height=16).encode(
        x=alt.X("value:Q", title=x_title),
        y=alt.Y("name:N", sort=order, title=None),
        color=alt.Color("direction:N", legend=alt.Legend(title=None),
                        scale=alt.Scale(domain=["Raises the score", "Lowers the score"], range=[RED, BLUE])),
        tooltip=[alt.Tooltip("name:N", title="Input"), alt.Tooltip("detail:N", title="Detail"),
                 alt.Tooltip("direction:N", title="Effect"),
                 alt.Tooltip("value:Q", title=value_title, format="+.2f")])
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=SECONDARY).encode(x="x:Q")
    return style(alt.layer(bars, zero).properties(height=26 * len(table) + 10))


def intervals(table, y_order, with_reference=True, x_title="Share", percent=True):
    """A dot with a 95% interval per row, and optionally a reference value from cross-validation.

    `table`: name, value, low, high, and `reference` if with_reference.
    """
    fmt = ".1%" if percent else ".3f"
    y = alt.Y("name:N", sort=y_order, title=None)
    x_scale = alt.Scale(domain=[0, 1])
    axis = PERCENT if percent else alt.Axis(tickCount=6)
    base = alt.Chart(table)
    tips = [alt.Tooltip("name:N", title="Row"), alt.Tooltip("value:Q", title="Estimate", format=fmt),
            alt.Tooltip("low:Q", title="95% from", format=fmt), alt.Tooltip("high:Q", title="95% to", format=fmt)]
    layers = [base.mark_rule(strokeWidth=2, color=BLUE).encode(
        x=alt.X("low:Q", scale=x_scale, axis=axis, title=x_title), x2="high:Q", y=y, tooltip=tips),
        base.mark_point(filled=True, size=130, color=BLUE, opacity=1).encode(x="value:Q", y=y, tooltip=tips)]
    if with_reference:
        layers.append(base.mark_tick(color=ORANGE, thickness=4, size=24, opacity=1).encode(
            x="reference:Q", y=y,
            tooltip=[alt.Tooltip("name:N", title="Row"),
                     alt.Tooltip("reference:Q", title="Cross-validation", format=fmt)]))
    return style(alt.layer(*layers).properties(height=52 * len(table) + 10))


def threshold_lines(table, chosen):
    """Recall and specificity across thresholds. `table`: threshold, measure, value."""
    color = alt.Color("measure:N", legend=alt.Legend(title=None),
                      scale=alt.Scale(domain=["Recall", "Specificity"], range=[BLUE, ORANGE]))
    x = alt.X("threshold:Q", title="Threshold", axis=alt.Axis(format=".2f"), scale=alt.Scale(domain=[0.05, 0.5], zero=False, nice=False))
    lines = alt.Chart(table).mark_line(strokeWidth=2).encode(
        x=x, y=alt.Y("value:Q", title="Share", axis=PERCENT, scale=alt.Scale(domain=[0, 1])), color=color)
    points = alt.Chart(table).mark_point(filled=True, size=90, opacity=1).encode(
        x=x, y="value:Q", color=color,
        tooltip=[alt.Tooltip("threshold:Q", title="Threshold", format=".2f"),
                 alt.Tooltip("measure:N", title="Measure"), alt.Tooltip("value:Q", title="Value", format=".1%")])
    marker = alt.Chart(pd.DataFrame({"t": [chosen]})).mark_rule(color=SECONDARY, strokeDash=[4, 4]).encode(x="t:Q")
    return style(alt.layer(marker, lines, points).properties(height=300))


def share_bars(table, y_order):
    """One bar per row with its share written at the end. `table`: name, value, detail."""
    base = alt.Chart(table).encode(y=alt.Y("name:N", sort=y_order, title=None))
    bars = base.mark_bar(color=BLUE, cornerRadiusEnd=4, height=22).encode(
        x=alt.X("value:Q", axis=alt.Axis(format=".0%", values=[0, 0.2, 0.4, 0.6, 0.8, 1.0]),
                scale=alt.Scale(domain=[0, 1.12], nice=False), title="Recall"),
        tooltip=[alt.Tooltip("name:N", title="Situation"), alt.Tooltip("value:Q", title="Recall", format=".1%"),
                 alt.Tooltip("detail:N", title="Detail")])
    labels = base.mark_text(align="left", dx=6, color=INK, fontSize=13).encode(
        x="value:Q", text=alt.Text("value:Q", format=".1%"))
    return style(alt.layer(bars, labels).properties(height=40 * len(table) + 10))
