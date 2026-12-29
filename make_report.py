"""Build report.pdf from results/validation.csv and the scorer's December chart."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from freight_rate.data import load

INK, MUTED, GRID, BLUE = "#0b0b0b", "#52514e", "#e1e0d9", "#2a78d6"


def quote_signal_chart(path):
    rows = pd.concat([load("train_test.csv"), load("validation.csv")])
    corr = rows.groupby(rows["date"].dt.month)[["quote_signal", "distance"]].apply(
        lambda d: d["quote_signal"].corr(np.log(d["distance"])))
    labels = [pd.Timestamp(2025, m, 1).strftime("%b") for m in corr.index]
    figure, axis = plt.subplots(figsize=(8, 2.9), dpi=180)
    axis.bar(labels, corr, width=0.55, color=BLUE)
    for x, value in enumerate(corr):
        axis.text(x, value + (0.05 if value >= 0 else -0.05), f"{value:.2f}", ha="center",
                  va="bottom" if value >= 0 else "top", fontsize=8, color=MUTED)
    axis.axhline(0, color="#c3c2b7", linewidth=1)
    axis.axvline(9.5, color=MUTED, linewidth=1, linestyle=":")
    axis.text(9.58, 0.82, "validation.csv", fontsize=8, color=MUTED)
    axis.set_ylim(-1.1, 1.1)
    axis.set_ylabel("Correlation", color=MUTED, fontsize=9)
    axis.set_title("quote_signal vs log(distance), by month", loc="left", fontsize=11, color=INK)
    axis.tick_params(colors=MUTED, labelsize=8, length=0)
    axis.set_axisbelow(True)
    axis.grid(axis="y", color=GRID, linewidth=0.7)
    axis.spines[:].set_visible(False)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def table(data, widths):
    t = Table(data, colWidths=[w * cm for w in widths], hAlign="LEFT")
    t.setStyle(TableStyle([
        ("FONTSIZE", (0, 0), (-1, -1), 8.5), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(MUTED)),
        ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor(GRID)),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    return t


def main():
    quote_signal_chart("results/quote_signal.png")
    res = pd.read_csv("results/validation.csv")
    folds = ["May-Jun", "Aug-Sep", "Sep-Oct"]
    names = {"baseline": "Baseline: median rate per mile", "trees + quote_signal": "Boosted trees with quote_signal",
             "trees": "Boosted trees", "structured": "Structured model (chosen)",
             "structured, no lanes": "  without lane effects",
             "structured, no trimming": "  without outlier trimming"}

    def pivot(metric, splits, fmt):
        p = res.pivot(index="model", columns="split", values=metric)
        return [[label] + [fmt.format(p.loc[m, s]) for s in splits] for m, label in names.items()]

    css = getSampleStyleSheet()
    body, h1, h2 = css["BodyText"], css["Title"], css["Heading2"]
    body.fontSize, body.leading, body.spaceAfter = 9.5, 13, 5
    h1.alignment = 0
    P = lambda text: Paragraph(text, body)
    H = lambda text: Paragraph(text, h2)
    story = [
        Paragraph("Freight rate prediction: validation report", h1),
        P("The final model predicts log(rate) with a penalised linear model. Tested on future months, its "
          "median error is 1.1-1.2%. The main decision was to exclude <b>quote_signal</b>, which looks "
          "excellent under a random split and fails when the model is asked about later months."),
        H("1. How the data was split"),
        P("The labelled data covers 1 January to 31 October 2025, and the loads to predict fall in November and "
          "December. The split therefore has to be by time. I used three folds, each training only on "
          "earlier days and testing on the next two months:"),
        table([["Fold", "Train", "Test"], ["May-Jun", "1 Jan - 30 Apr", "1 May - 30 Jun"],
               ["Aug-Sep", "1 Jan - 31 Jul", "1 Aug - 30 Sep"], ["Sep-Oct", "1 Jan - 31 Aug", "1 Sep - 31 Oct"]],
              [3, 4.5, 4.5]), Spacer(1, 6),
        P("The first two folds cover months two and three of a quarter, as November-December does. This matters "
          "because rates climb towards each quarter end. The folds overlap in September, so they are not "
          "fully independent."),
        P("Eight cities in validation.csv (1,447 loads, 12%) never appear in the labelled data. To test this, "
          "each fold was repeated with eight randomly chosen cities removed from training and scored alone. A random 80/20 "
          "split was run only to show how misleading it is here."),
        P("As in the final run, missing market_index values are filled using the features of both periods. "
          "Test-period labels are never used."),
        H("2. Results"), P("Median absolute percentage error, on all test loads:"),
        table([["Model"] + folds + ["Random 80/20"]] + pivot("median_APE", folds + ["Random 80/20"], "{:.2f}%"),
              [6.2, 2.5, 2.5, 2.5, 3]), Spacer(1, 8),
        P("Mean absolute error in dollars, and median error on unseen cities, for the same models:"),
        table([["Model"] + [f"MAE\n{f}" for f in folds] + [f"Unseen\n{f}" for f in folds]] +
              [a + b[1:] for a, b in zip(pivot("MAE", folds, "${:.0f}"),
                                         pivot("median_APE", ["Unseen cities " + f for f in folds], "{:.2f}%"))],
              [5.2, 2.1, 2.1, 2.1, 2.35, 2.35, 2.35]), Spacer(1, 6),
        P("About 1.4% of rates are corrupted, and those rows remain in the test sets. They dominate the average "
          "metrics: RMSE is $611-628 for the chosen model, and no model can predict them."),
        H("3. Why quote_signal was excluded"),
        P("Within a month, quote_signal is almost a copy of the rate per mile: the correlation is about +0.99 in "
          "January-March, June and September, and -0.99 in April, May, July and October. In August it is "
          "zero. Rate per mile falls with distance, so the correlation with distance reveals the state of the "
          "signal without needing labels. In November and December it is close to zero, as in August."),
        Image("results/quote_signal.png", 16.5 * cm, 6 * cm),
        P("Trees given this column have the lowest median error on the random split and lose to the same trees "
          "without it on every forward fold."),
        H("4. Data-quality issues"),
        table([["Issue", "Extent (labelled / validation)", "Treatment"],
               ["Corrupted posted_rate (about 0.2x or 2-5x)", "677 loads / unknown", "Ignored in fitting, kept in test scores"],
               ["Negative weight", "292 / 145 loads", "Sign removed; they then behave normally"],
               ["Missing weight", "300 / 165 loads", "Training median"],
               ["Missing market_index", "374 / 249 loads", "Average for the same day"],
               ["Cities absent from training", "- / 8 cities", "Smooth location surface from coordinates"]],
              [6.2, 5, 6.3]), Spacer(1, 6),
        P("Corrupted rates are easy to separate: normal loads are within about 7% of the fitted value, and the "
          "corrupted ones are off by a factor of two or more."),
        H("5. Model"),
        P("The inputs are distance, weight, equipment, market_index, a linear time trend, a ramp over the last "
          "31 days of each quarter (stronger for flatbed), a smooth location surface, and shrunken city and lane "
          "effects. Boosted trees were the main alternative. They cannot extend a trend beyond the training dates, "
          "and they were less accurate on every forward fold."),
        PageBreak(),
        H("6. December prediction chart"),
        P("Produced by the provided score.py for Lexington to Fort Wayne, 360 miles, dry van, 32,000 lb. The chart "
          "inputs have no market_index, so each day uses the average market_index of that day's loads in "
          "validation.csv. The weekly wave comes from the market index and the upward drift mostly from the "
          "quarter-end ramp."),
        Image("scorer_results/candidate_december.png", 16.5 * cm, 16.5 * cm * 0.327),
        H("7. Limitations"),
        P("The forward folds show a drift of up to about 1% in either direction over whole weeks, so the "
          "November-December level could be off by a similar amount. The December ramp is learned from three earlier quarter ends. "
          "With no December in the training data, any holiday effect is not modelled."),
    ]
    SimpleDocTemplate("report.pdf", pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm,
                      bottomMargin=1.6 * cm, title="Freight rate prediction: validation report").build(story)
    print("Wrote report.pdf")


if __name__ == "__main__":
    main()
