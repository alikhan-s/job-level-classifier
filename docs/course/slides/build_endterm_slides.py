"""Build docs/course/slides/Endterm_Slides.pptx (Endterm defense deck, 8 slides, 16:9, 7-minute talk).

Run from anywhere:

    python docs/course/slides/build_endterm_slides.py

Reuses the helpers and the layout check of build_slides.py (the Midterm deck). The figures are
read from reports/figures/ (files e01 ... e13, written by notebooks/Endterm_Experience_Level.ipynb).
Every number on the slides is copied from the executed Endterm notebook; change them here if the
notebook changes.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_slides as B  # noqa: E402
from build_slides import (  # noqa: E402
    ACCENT,
    ACCENT_LIGHT,
    CW,
    GREY,
    MX,
    SH,
    SW,
    P,
    caption,
    card,
    new_slide,
    picture,
    rect,
    table,
    text,
)
from pptx import Presentation  # noqa: E402
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN  # noqa: E402
from pptx.util import Inches  # noqa: E402

OUT = Path(__file__).resolve().parent / "Endterm_Slides.pptx"
B.N_SLIDES = 8
B.FOOTER = "Experience level of non-IT job postings  |  Machine Learning Algorithms, Endterm"
C = PP_ALIGN.CENTER
L = PP_ALIGN.LEFT


def big_number(s, x, y, w, h, head, before, after, note):
    card(s, x, y, w, h, [
        P(head, size=16, bold=True, color=ACCENT, after=2),
        P(f"{before}  ->  **{after}**", size=28, after=2),
        P(note, size=14, color=GREY, after=0),
    ])


def slide_1(prs):
    s = new_slide(prs, 1, notes=(
        "Alizhan Toleukhan (about 40 s).\n"
        "- Same project and same question as at the Midterm: can we tell whether a non-IT job posting is entry-level "
        "or experienced from the posting itself?\n"
        "- The Endterm keeps the data and the saved train/test split and adds three things: tuned ensembles, "
        "an unsupervised analysis and a neural network.\n"
        "- The result in one sentence: a tuned random forest replaces the Midterm SVM. Cross-validation macro-F1 "
        "goes from 0.720 to 0.766, the test score from 0.769 to 0.815, and the model now finds 60% of the "
        "entry-level postings instead of 42%.\n"
        "- We will also show what did not work, and where every model fails.\n"
        "Transition: first, what stayed the same."))
    rect(s, 0, 0, 0.35, SH, fill=ACCENT, rounded=False)
    x, w = 0.95, SW - 0.95 - MX
    text(s, x, 0.5, w, 1.4, [P("Predicting the Experience Level of Non-IT Job Postings", size=38, bold=True)],
         anchor=MSO_ANCHOR.MIDDLE, after=0)
    text(s, x, 1.95, w, 0.45, [P("Alikhan Serik  |  Altynay Ayazbayeva  |  Alizhan Toleukhan", size=20, bold=True,
                                 color=ACCENT)], after=0)
    text(s, x, 2.4, w, 0.4, [P("Machine Learning Algorithms  |  Astana IT University  |  Endterm: ensembles, "
                               "unsupervised analysis, MLP", size=16, color=GREY)], after=0)
    card(s, x, 3.0, w, 1.3, [
        P("THE QUESTION (unchanged)", size=14, bold=True, color=ACCENT, after=3),
        P("Can the experience level (entry-level vs experienced) of a non-IT vacancy be predicted from its "
          "title, company, location, tags, publication date and description?", size=20),
    ], fill=ACCENT_LIGHT, accent_bar=True)
    gap = 0.25
    cw = (w - 2 * gap) / 3
    y, h = 4.55, 1.55
    big_number(s, x, y, cw, h, "CV macro-F1 (5 folds)", "0.720", "0.766", "Midterm SVM -> tuned random forest")
    big_number(s, x + cw + gap, y, cw, h, "Test macro-F1 (353 rows)", "0.769", "0.815", "same saved split as the Midterm")
    big_number(s, x + 2 * (cw + gap), y, cw, h, "Entry-level postings found (CV)", "42%", "60%", "recall for the rare class")
    text(s, x, 6.25, w, 0.7, [P("Same data, same split, same folds, same metric. New: tuned forest and boosting, "
                                "PCA and KMeans, an MLP, and an error analysis across all models.", size=16)], after=0)


def slide_2(prs):
    s = new_slide(prs, 2, "Continuity: the same data and split, and what we fixed", notes=(
        "Alizhan Toleukhan (about 55 s).\n"
        "- Nothing was re-collected or re-split. The notebook checks this by code: a sha256 fingerprint of split.csv "
        "equals the Midterm one, and the six Midterm models give exactly the Midterm cross-validation and test numbers again.\n"
        "- The change log links the feedback from our Midterm defense and each weakness we named ourselves to a fix "
        "and to a before/after number.\n"
        "- Feedback one: make the classes equal. We tried class weights, oversampling and undersampling inside the "
        "training folds. Class weights lift the forest from 0.709 to 0.766 in all five folds; undersampling hurts.\n"
        "- Feedback two: collect more data. We collected a second snapshot, 909 new postings, used only as extra "
        "training rows so the saved split stays untouched. It gave no gain, 0.766 to 0.758, and the new postings are "
        "again only 10.6% entry-level. The job board itself is imbalanced.\n"
        "- The grids were small: we now use GridSearchCV over the whole pipeline. For the SVM this changed nothing, "
        "0.720 to 0.724.\n"
        "- We chose and compared on the same folds: nested cross-validation shows the optimism is 0.002 for the forest "
        "and about 0.02 to 0.03 for the others.\n"
        "- The single tree overfitted: the forest scores 0.766 instead of 0.716, but the train-CV gap did not shrink. We say that openly.\n"
        "- Recall was 0.42: it is now 0.60, with more false alarms.\n"
        "Hand over to Altynay: the ensembles."))
    y0 = 1.4
    lw = 4.15
    card(s, MX, y0, lw, 5.4, [
        P("Unchanged since the Midterm", size=18, bold=True, color=ACCENT, after=6),
        P("**1761** postings, **22** features, 78 columns after preprocessing", bullet=True, after=6),
        P("**split.csv**: 1408 train / 353 test; fingerprint (sha256) checked by code", bullet=True, after=6),
        P("Same pipeline, same 5 folds, same metric (macro-F1), same decision rule", bullet=True, after=6),
        P("All six Midterm models **reproduce their Midterm CV and test scores exactly**", bullet=True, after=6),
        P("Restart and run all: 8 to 10 minutes, no network", bullet=True, after=0),
    ], size=16, fill=ACCENT_LIGHT, accent_bar=True)
    tx = MX + lw + 0.25
    tw = SW - MX - tx
    cols = [3.05, 2.75, tw - 5.8]
    rows = [
        ["Weakness at the Midterm", "Fix", "Before -> after"],
        ["Feedback: make the classes equal", "Class weights, over- and undersampling", "Forest 0.709 -> 0.766 with class weights"],
        ["Feedback: collect more data", "Second snapshot, 909 new training rows", "No gain: 0.766 -> 0.758 (10.6% entry)"],
        ["Small hand-written grids", "GridSearchCV over the whole pipeline", "SVM 0.720 -> 0.724: no real gain"],
        ["Tuned and compared on the same folds", "Nested cross-validation", "Optimism: forest 0.002, others 0.02 to 0.03"],
        ["Single tree overfits, varies", "Random forest, boosting", "CV 0.716 -> 0.766; gap 0.19 -> 0.23 (not fixed)"],
        ["Fewer than half of entry-level found", "Class weights, threshold check", "Recall 0.42 -> 0.60; false alarms 43 -> 74"],
    ]
    table(s, tx, y0, cols, [0.42] + [0.78] * 6, rows, size=14, header_size=14, bold_cols=(0,), highlight=None)
    caption(s, tx, y0 + 0.42 + 6 * 0.78 + 0.05, tw, "Change log: Midterm feedback first, then our own weaknesses (notebook section 8)",
            align=L)


def slide_3(prs):
    s = new_slide(prs, 3, "Tuned ensembles: the forest beats the Midterm SVM in every fold", notes=(
        "Altynay Ayazbayeva (about 60 s).\n"
        "- Both ensembles are tuned by grid search with 5-fold cross-validation on the training rows only. "
        "The preprocessing is inside the pipeline, so it is refitted in every training fold.\n"
        "- Random forest: 54 candidates over depth, leaf size, columns per split and class weights. The forest wants "
        "fully grown trees with balanced class weights. The number of trees is fixed at 300; the figure shows the "
        "score is flat from 50 trees on.\n"
        "- Gradient boosting: 54 candidates over stages, learning rate, depth and subsample. The best has 400 stages; "
        "we followed the score up to 600 stages and nothing more is gained.\n"
        "- Against the Midterm SVM on the same folds: the forest is better in 5 of 5 folds, on average by 0.046. "
        "Boosting in 4 of 5, by 0.030.\n"
        "- Nested cross-validation, where the search never sees the fold it is scored on: forest 0.764, so its score "
        "is not selection luck. Boosting drops to 0.725 and the re-tuned SVM to 0.697.\n"
        "- Honest point: both ensembles reach a train score of 1.00. They predict better but still memorise."))
    y0 = 1.4
    cols = [1.85, 3.3, 0.85, 0.75, 0.85]
    rows = [
        ["Model", "Selected by grid search (5-fold CV, training rows)", "CV macro-F1", "Fold SD", "Nested CV"],
        ["SVM (Midterm best)", "C=10, gamma=scale (Midterm setting)", "0.720", "0.062", "-"],
        ["SVM re-tuned", "C=3, gamma=0.1, balanced; 60 candidates", "0.724", "0.033", "0.697"],
        ["Random forest", "300 trees, full depth, leaf 1, sqrt columns, balanced; 54 candidates", "0.766", "0.039", "0.764"],
        ["Gradient boosting", "400 stages, rate 0.1, depth 4; 54 candidates", "0.749", "0.032", "0.725"],
    ]
    table(s, MX, y0, cols, [0.62, 0.5, 0.56, 0.78, 0.56], rows, size=14, header_size=12, highlight=3,
          aligns=[L, L, C, C, C])
    caption(s, MX, y0 + 3.02 + 0.04, sum(cols),
            "Same 5 folds for every row. Nested CV: the search runs inside each outer training part.", align=L)
    fx0 = MX + sum(cols) + 0.25
    fx, fy, fw, fh = picture(s, "e01_rf_trees_curve.png", fx0, y0, SW - MX - fx0, 2.75)
    caption(s, fx0, fy + fh + 0.02, SW - MX - fx0, "Forest: CV macro-F1 by number of trees (bars: fold SD)")
    yb, hb = 4.95, 1.95
    half = (CW - 0.25) / 2
    card(s, MX, yb, half, hb, [
        P("Fair comparison with the Midterm best", size=17, bold=True, color=ACCENT, after=4),
        P("Forest minus SVM: **+0.046**, better in **5 of 5** folds", bullet=True, after=3),
        P("Boosting minus SVM: **+0.030**, better in 4 of 5 folds", bullet=True, after=3),
        P("Forest recall for entry-level **0.60** (SVM 0.42), precision 0.60 (SVM 0.65)", bullet=True, after=0),
    ], size=16, fill=ACCENT_LIGHT, accent_bar=True)
    card(s, MX + half + 0.25, yb, half, hb, [
        P("What tuning showed", size=17, bold=True, color=ACCENT, after=4),
        P("Forest: deep trees and class weights help; flat from 50 trees", bullet=True, after=3),
        P("Boosting: flat search table; no gain beyond 400 stages", bullet=True, after=3),
        P("Both reach train macro-F1 **1.00**: they still memorise", bullet=True, after=0),
    ], size=16)


def slide_4(prs):
    s = new_slide(prs, 4, "Unsupervised: weak structure, but it shows where the models fail", notes=(
        "Altynay Ayazbayeva (about 55 s).\n"
        "- We ran PCA and KMeans on the 78 preprocessed columns of the training rows, without the label.\n"
        "- Scaling matters: without it two columns carry almost all the variance. With it, PCA needs 21 components for "
        "90% of the variance: there is no small set of axes. Only the first component is stable when we refit on halves "
        "of the data: it means a long, detailed posting.\n"
        "- KMeans: the silhouette is about 0.1 for every k, so these are dense regions, not separate groups. We took "
        "k = 4, the largest k that is stable under refits on 80% of the rows.\n"
        "- Two groups mean something: long senior postings with 1% entry-level, and postings with entry wording with 40%. "
        "The other two differ only by the hour at which the job board imported them. That is an artefact, not a kind of job.\n"
        "- Link to the models: PCA components and cluster distances as features do not improve the SVM or the forest. "
        "But the entry-wording group is 15% of the data and holds about 40% of all errors, and that is where the forest "
        "gains over the SVM.\n"
        "- A map or a cluster is a description, not proof of real groups.\n"
        "Hand over to Alikhan: the neural network."))
    y0 = 1.4
    fx, fy, fw, fh = picture(s, "e06_kmeans_choose_k.png", MX, y0, CW, 2.2)
    caption(s, MX, fy + fh + 0.02, CW,
            "KMeans for k = 2 to 10: inertia, silhouette and stability (adjusted Rand index between refits on 80% of the rows)")
    ty = fy + fh + 0.45
    cols = [2.75, 0.6, 0.95, 3.3]
    rows = [
        ["Group (k = 4)", "n", "Entry", "What sets it apart"],
        ["Long, senior postings", "314", "0.01", "long text, senior cues, 3.9 tags"],
        ["Postings with entry wording", "209", "0.40", "entry cue phrases in every posting"],
        ["Plain, imported at night", "408", "0.13", "import hour about 2:30"],
        ["Plain, imported in the evening", "477", "0.10", "import hour about 19:40"],
    ]
    table(s, MX, ty, cols, [0.4] + [0.42] * 4, rows, size=14, header_size=12, highlight=2, aligns=[L, C, C, L],
          bold_cols=(0,))
    cx = MX + sum(cols) + 0.25
    card(s, cx, ty, SW - MX - cx, 7.0 - ty - 0.15, [
        P("What it means", size=17, bold=True, color=ACCENT, after=3),
        P("PCA: 21 components for 90% of variance; only PC1 is stable", bullet=True, after=2),
        P("Silhouette about **0.1**: regions, not groups", bullet=True, after=2),
        P("PCA or cluster features: **no gain** for SVM or forest", bullet=True, after=2),
        P("Entry-wording group: 15% of rows, **40% of all errors**", bullet=True, after=0),
    ], size=15, fill=ACCENT_LIGHT, accent_bar=True)


def slide_5(prs):
    s = new_slide(prs, 5, "MLP: it learns and reaches a plateau, but does not beat the forest", notes=(
        "Alikhan Serik (about 60 s).\n"
        "- The MLP sits in the same pipeline. We searched 32 networks. The smallest wins: one hidden layer of 16 units "
        "with an L2 penalty of 0.1. Even this network has 1281 weights for about 1100 training postings.\n"
        "- Before comparing, we checked the learning. The figure shows the tuned network on the left: the training loss "
        "keeps falling, the validation loss is lowest at epoch 48 and then rises slowly. On the right a larger network "
        "with almost no penalty: its validation loss explodes while the training loss goes to zero. That is memorising.\n"
        "- On the five folds the validation macro-F1 reaches a plateau at about 200 epochs: 0.730, then 0.723 and 0.733. "
        "So the network is compared at its plateau.\n"
        "- Two warnings. sklearn's early stopping watches accuracy, which is useless with 87% in one class: the score "
        "falls to 0.572, so we do not use it. And the seed alone moves the score between 0.688 and 0.735; our seed 42 is the best of six.\n"
        "- Comparison: the best earlier model is the forest with 0.766. The MLP has 0.735, is worse in 4 of 5 folds, and "
        "falls to 0.687 on the test rows.\n"
        "- Why: little data, and hand-made features leave a network nothing to build on. Trees handle flags better."))
    y0 = 1.4
    fw_box = 7.6
    fx, fy, fw, fh = picture(s, "e07_mlp_learning_curves.png", MX, y0, fw_box, 4.15)
    caption(s, MX, fy + fh + 0.02, fw_box,
            "Loss and macro-F1 per epoch on 80% / 20% of the training rows. Left: tuned MLP. Right: larger, almost no penalty.",
            h=0.55)
    cx = MX + fw_box + 0.25
    cwid = SW - MX - cx
    card(s, cx, y0, cwid, 2.55, [
        P("Learning check", size=17, bold=True, color=ACCENT, after=4),
        P("Tuned: (16,), alpha 0.1; **1281 weights**, about 1100 rows per fold", bullet=True, after=3),
        P("Validation loss lowest at **epoch 48**, then rises slowly", bullet=True, after=3),
        P("CV macro-F1 plateau from **200 epochs**: 0.730, 0.723, 0.733", bullet=True, after=0),
    ], size=15)
    card(s, cx, y0 + 2.7, cwid, 2.7, [
        P("Against the best earlier model", size=17, bold=True, color=ACCENT, after=4),
        P("MLP **0.735** vs forest **0.766**: worse in 4 of 5 folds", bullet=True, after=3),
        P("Six seeds: 0.688 to 0.735; test **0.687**", bullet=True, after=3),
        P("Early stopping on accuracy: 0.572, not used", bullet=True, after=3),
                P("Few rows, hand-made flags: little to learn", bullet=True, after=0),
    ], size=15, fill=ACCENT_LIGHT, accent_bar=True)


def slide_6(prs):
    s = new_slide(prs, 6, "All models in one table: the forest is first in CV and on test", notes=(
        "Alikhan Serik (about 60 s).\n"
        "- One table for everything: two dummies, four Midterm models, four Endterm models. Same folds, same split, same metric.\n"
        "- Why macro-F1: always predicting experienced gives accuracy 0.867 and finds nothing. KNN and the re-tuned SVM "
        "have an accuracy at or below that dummy although they find more than 40% of the entry-level postings.\n"
        "- The choice was made on training data by the Midterm rule, highest mean CV macro-F1, and saved to a file before "
        "the test rows were loaded. It is the random forest.\n"
        "- On the test rows the forest reaches 0.815, with a bootstrap 95% interval from 0.751 to 0.870. Against the "
        "Midterm SVM the test difference is +0.045 with an interval from -0.014 to +0.106: the test alone does not prove it, "
        "but it agrees with 5 of 5 folds in cross-validation.\n"
        "- Honest points: only the first place is stable. Boosting is second in CV and fourth on test, the MLP third and last. "
        "And several models score higher on test than in CV, so this test set is probably a little easy; we quote the CV score as the careful estimate.\n"
        "Hand over to Alizhan: error analysis and conclusions."))
    y0 = 1.35
    hdr = ["Model", "Stage", "CV macro-F1", "Fold SD", "Test macro-F1", "Test recall entry", "Test precision entry"]
    rows = [
        hdr,
        ["dummy most_frequent", "baseline", "0.464", "0.000", "0.464", "0.000", "0.000"],
        ["dummy stratified", "baseline", "0.491", "0.041", "0.449", "0.043", "0.043"],
        ["LogisticRegression", "Midterm", "0.708", "0.053", "0.716", "0.404", "0.633"],
        ["DecisionTree", "Midterm", "0.716", "0.044", "0.694", "0.383", "0.562"],
        ["KNN", "Midterm", "0.673", "0.035", "0.733", "0.511", "0.558"],
        ["SVM (Midterm best)", "Midterm", "0.720", "0.062", "0.769", "0.489", "0.742"],
        ["SVM re-tuned", "Endterm", "0.724", "0.033", "0.775", "0.574", "0.643"],
        ["Random forest (chosen)", "Endterm", "0.766", "0.039", "0.815", "0.617", "0.744"],
        ["Gradient boosting", "Endterm", "0.749", "0.032", "0.749", "0.447", "0.724"],
        ["MLP", "Endterm", "0.735", "0.047", "0.687", "0.319", "0.682"],
    ]
    tw = [2.45, 0.95] + [0.86] * 5
    table(s, MX, y0, tw, [0.66] + [0.39] * 10, rows, size=14, header_size=12, highlight=8, aligns=[L, L] + [C] * 5)
    caption(s, MX, y0 + 0.66 + 3.9 + 0.04, sum(tw),
            "CV: 5 folds on the 1408 training rows. Test: the saved 353 rows, loaded after the choice was saved.", align=L)
    cx = MX + sum(tw) + 0.25
    cwid = SW - MX - cx
    card(s, cx, y0, cwid, 2.75, [
        P("Decision on training data only", size=17, bold=True, color=ACCENT, after=4),
        P("Rule: highest mean CV macro-F1 (the Midterm rule)", bullet=True, after=3),
        P("Forest wins **5 of 5** folds against every Midterm model", bullet=True, after=3),
        P("Test **0.815**, 95% interval **0.751 to 0.870**", bullet=True, after=3),
        P("Forest minus SVM on test: +0.045, interval -0.014 to +0.106", bullet=True, after=0),
    ], size=15, fill=ACCENT_LIGHT, accent_bar=True)
    card(s, cx, y0 + 2.9, cwid, 2.6, [
        P("Read with care", size=17, bold=True, color=ACCENT, after=4),
        P("Accuracy misleads: the dummy has 0.867", bullet=True, after=3),
        P("Only first place is stable: boosting 2nd -> 4th, MLP 3rd -> last", bullet=True, after=3),
        P("Test scores above CV for several models: an easy test set; CV is the careful estimate", bullet=True, after=0),
    ], size=15)


def slide_7(prs):
    s = new_slide(prs, 7, "Errors: the same number of mistakes, but a different kind", notes=(
        "Alizhan Toleukhan (about 60 s).\n"
        "- The figure shows the confusion matrices on the test rows for four models. The forest finds 29 of the 47 "
        "entry-level postings, the Midterm SVM 23, with 10 and 8 false alarms.\n"
        "- On the training rows, out of fold, the total number of errors hardly changed: 152 for the SVM, 150 for the forest. "
        "But the SVM's errors are 72% missed entry-level postings; the forest's are split half and half. Because the class "
        "is small, finding 33 more postings matters more for macro-F1 than 31 more false alarms.\n"
        "- Where the forest gains: titles without any keyword. Recall there goes from 27% to 52%, and that is also where "
        "its false alarms are.\n"
        "- A ceiling: 44 of the 188 entry-level training postings, and 13 of 47 on test, are missed by all eight models. "
        "Titles like Founders Associate, Investment Banking Analyst, Partnership Manager. Our keyword lists do not know these words.\n"
        "- Label noise: Junior Art Director and Junior PR Manager are labelled experienced by the employer. All models "
        "call them entry-level, and count as wrong.\n"
        "- Trade-off: the forest for suggesting candidates to a person; boosting, the most precise, if a wrong label costs more."))
    y0 = 1.35
    fx, fy, fw, fh = picture(s, "e13_confusion_test.png", MX, y0, CW, 2.75)
    caption(s, MX, fy + fh + 0.02, CW,
            "Confusion matrices on the 353 test rows (47 entry-level): Midterm SVM, random forest (chosen), gradient boosting, MLP")
    yb = fy + fh + 0.45
    hb = 7.0 - yb - 0.15
    gap = 0.2
    cw3 = (CW - 2 * gap) / 3
    card(s, MX, yb, cw3, hb, [
        P("Forest vs Midterm SVM (training, out-of-fold)", size=16, bold=True, color=ACCENT, after=3),
        P("Errors: 152 -> **150**", bullet=True, after=2),
        P("Missed entry-level: 109 -> **76**", bullet=True, after=2),
        P("False alarms: 43 -> **74**", bullet=True, after=2),
        P("Titles without a keyword: recall 27% -> **52%**", bullet=True, after=0),
    ], size=15, fill=ACCENT_LIGHT, accent_bar=True)
    card(s, MX + cw3 + gap, yb, cw3, hb, [
        P("Missed by all eight models", size=16, bold=True, color=ACCENT, after=3),
        P("**44 of 188** entry-level in training, **13 of 47** on test", bullet=True, after=2),
        P("\"Founders Associate\", \"Investment Banking Analyst\"", bullet=True, after=2),
        P("No junior word, no cue phrase", bullet=True, after=0),
    ], size=15)
    card(s, MX + 2 * (cw3 + gap), yb, cw3, hb, [
        P("Label noise and trade-off", size=16, bold=True, color=ACCENT, after=3),
        P("\"Junior Art Director\", \"Junior PR Manager\" are labelled experienced", bullet=True, after=2),
        P("Forest: finds more, for suggestions to a person", bullet=True, after=2),
        P("Boosting: most precise, if a wrong label costs more", bullet=True, after=0),
    ], size=15)


def slide_8(prs):
    s = new_slide(prs, 8, "Conclusions, limitations and the plan for the Final", notes=(
        "Alizhan Toleukhan (about 50 s).\n"
        "- The answer to our question is: partly yes, and better than at the Midterm. The forest reaches macro-F1 0.766 "
        "in cross-validation and 0.815 on test, and finds about six in ten entry-level postings. It is good enough to "
        "suggest postings to a person, not to fill in the level automatically.\n"
        "- What changed and why: the model family. The forest uses the same few features as the SVM but acts on a single "
        "weak signal. More flexible models did not find new information.\n"
        "- Limitations come from the data: about a quarter of the entry-level postings look experienced to our features; "
        "labels are sometimes wrong; only 47 entry-level postings in test; the forest still memorises; the MLP depends on "
        "the seed; and part of the forest's lead, 0.016, comes from the import hour.\n"
        "- The Final: we add the text itself, the title and the description, from the same API snapshot we already hold, "
        "linked by the same id and the same split. TF-IDF inside the same pipeline.\n"
        "- We test it the same way: same folds, an ablation, the same acceptance rule, and one targeted question: how many "
        "of the 44 postings that every model misses does the text model find?\n"
        "Thank you. We are ready for questions."))
    y0 = 1.4
    gap = 0.25
    lw = (CW - gap) / 2
    card(s, MX, y0, lw, 2.5, [
        P("Answer: partly yes, better than at the Midterm", size=18, bold=True, color=ACCENT, after=5),
        P("Random forest: CV **0.766**, test **0.815** (dummy 0.49, Midterm SVM 0.720 / 0.769)", bullet=True, after=4),
        P("Finds about **6 in 10** entry-level postings (was 4 in 10)", bullet=True, after=4),
        P("Good enough to suggest postings to a person, not to label automatically", bullet=True, after=0),
    ], size=16, fill=ACCENT_LIGHT, accent_bar=True)
    card(s, MX, y0 + 2.5 + 0.2, lw, 2.7, [
        P("Limitations, from the data and the errors", size=18, bold=True, color=ACCENT, after=5),
        P("About a quarter of entry-level postings look experienced to our features", bullet=True, after=3),
        P("Employer labels are sometimes wrong", bullet=True, after=3),
        P("47 entry-level test postings: wide intervals, unstable middle ranks", bullet=True, after=3),
        P("909 new postings gave no gain; forest memorises; MLP unstable", bullet=True, after=0),
    ], size=15)
    rx = MX + lw + gap
    card(s, rx, y0, lw, 5.4, [
        P("Plan for the Final: read the text", size=18, bold=True, color=ACCENT, after=6),
        P("**Source:** title and description of the same postings, already in our Arbeitnow snapshot of 2026-10-10 "
          "(public API, terms followed, nothing new to collect)", bullet=True, after=6),
        P("**Link:** same rows, same id, same split.csv", bullet=True, after=6),
        P("**Why:** the missed postings say \"Associate\", \"Analyst\", \"Volontär\": words our fixed lists do not contain", bullet=True, after=6),
        P("**Next step:** TF-IDF of title and description inside the same pipeline; LogisticRegression, then the forest", bullet=True, after=6),
        P("**Test of value:** same folds and rule; ablation structured -> + title -> + description; how many of the "
          "44 postings missed by all models are found", bullet=True, after=0),
    ], size=15)


def build():
    prs = Presentation()
    prs.slide_width = Inches(SW)
    prs.slide_height = Inches(SH)
    for fn in (slide_1, slide_2, slide_3, slide_4, slide_5, slide_6, slide_7, slide_8):
        fn(prs)
    prs.core_properties.title = "Predicting the Experience Level of Non-IT Job Postings (Endterm)"
    prs.core_properties.author = "Alikhan Serik, Altynay Ayazbayeva, Alizhan Toleukhan"
    prs.core_properties.subject = "Machine Learning Algorithms, Endterm defense"
    prs.save(str(OUT))
    return OUT


if __name__ == "__main__":
    out = build()
    print(f"saved {out}")
    problems = B.check(out)
    if problems:
        print("LAYOUT CHECK: problems found")
        for line in problems:
            print("  -", line)
        sys.exit(1)
    print(f"LAYOUT CHECK: ok ({B.N_SLIDES} slides, no shape outside the slide, no likely text overflow)")
