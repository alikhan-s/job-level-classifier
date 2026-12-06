"""Build docs/course/slides/Final_Slides.pptx (Final defense deck, 11 slides, 16:9, about 10 minutes with the app demo).

Run from anywhere (needs python-pptx, Pillow, pandas):

    python docs/course/slides/build_final_slides.py

Reuses the helpers and the layout check of build_slides.py (the Midterm deck). Figures are read from
reports/figures/ (f01-f04, written by notebooks/Final_Text_Experience_Level.ipynb and the app screenshot).
The model scores are read from reports/final_results.csv and reports/chosen_model_final.json, so the
slides always show the numbers of the last notebook run; the few other numbers are copied from the
notebook and marked "nb section N" in the code.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_slides as B  # noqa: E402
from build_slides import (  # noqa: E402
    ACCENT,
    ACCENT_LIGHT,
    CW,
    FIG,
    GREY,
    MX,
    PANEL,
    SH,
    SW,
    P,
    arrow,
    caption,
    card,
    footer,
    picture,
    table,
    text,
)
from pptx import Presentation  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN  # noqa: E402
from pptx.util import Inches  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "Final_Slides.pptx"
B.N_SLIDES = 11
B.FOOTER = "Experience level of non-IT job postings  |  Machine Learning Algorithms, Final"
C, L = PP_ALIGN.CENTER, PP_ALIGN.LEFT
GREEN = RGBColor(0x2E, 0x7D, 0x32)
ORANGE = RGBColor(0xC0, 0x5A, 0x00)

R = pd.read_csv(ROOT / "reports" / "final_results.csv", index_col=0)
D = json.loads((ROOT / "reports" / "chosen_model_final.json").read_text(encoding="utf-8"))
REF = "RF structured (Endterm, threshold 0.5)"
TUNED = "RF structured"
TF, E5 = "TF-IDF + LR", "e5 + LR"
ST, STE, ST3 = "Stack: RF + TF-IDF", "Stack: RF + e5", "Stack: RF + TF-IDF + e5"
ND = D["no_description"]
G = D["best_text_model_vs_endterm"]
# text-only models at threshold 0.5, the same footing as the forest (nb section 4e, table "pv")
TEXT_AT_05 = {TF: "0.753", E5: "0.710"}


def v(name, col, nd=3):
    return f"{R.loc[name, col]:.{nd}f}"


def cand(name, key, nd=3):
    return f"{D['candidates'][name][key]:.{nd}f}"


def new_slide(prs, n, title=None, notes=""):
    """Blank slide with a plain title (no decorative bars), footer and speaker notes."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    if title:
        text(slide, MX, 0.38, CW, 0.82, [P(title, size=30, bold=True)], anchor=MSO_ANCHOR.MIDDLE, after=0)
    footer(slide, n)
    slide.notes_slide.notes_text_frame.text = notes
    return slide


def stat(s, x, y, w, h, head, value, note, color=ACCENT, fill=PANEL):
    card(s, x, y, w, h, [P(head, size=15, bold=True, color=color, after=2),
                         P(value, size=30, bold=True, after=2),
                         P(note, size=14, color=GREY, after=0)], fill=fill)


# ------------------------------------------------------------------------------------------------ 1
def slide_1(prs):
    s = new_slide(prs, 1, notes=(
        "Alikhan Serik (about 45 s).\n"
        "- Same project, same question as at the Midterm and the Endterm: can we tell from a non-IT job posting "
        "whether it is entry-level or experienced?\n"
        "- The Final adds the text of the postings as a new source, read by a pretrained transformer and by a "
        "simple model we trained ourselves, plus a local app.\n"
        f"- Our answer in one sentence: the text holds almost the same information as our 22 hand-made features "
        f"(0.753 vs 0.766); together they are better in four folds and equal in the fifth, but by +{G['mean gain']:.3f}, "
        "less than the bar we set at the Endterm, so the Endterm forest stays the final model.\n"
        "Transition: where we started."))
    x, w = MX, CW
    text(s, x, 0.4, w, 1.2, [P("Does the Posting Text Help? Predicting the Experience Level of Non-IT Job Postings",
                               size=32, bold=True)], anchor=MSO_ANCHOR.MIDDLE, after=0)
    text(s, x, 1.62, w, 0.45, [P("Alikhan Serik  |  Altynay Ayazbayeva  |  Alizhan Toleukhan", size=20, bold=True,
                                 color=ACCENT)], after=0)
    text(s, x, 2.07, w, 0.4, [P("Machine Learning Algorithms  |  Astana IT University  |  Final: text as a new source, "
                                "local app", size=16, color=GREY)], after=0)
    card(s, x, 2.6, w, 1.35, [
        P("THE QUESTION (unchanged)", size=14, bold=True, color=ACCENT, after=3),
        P("Can the experience level (entry-level vs experienced) of a non-IT job posting be predicted from what the "
          "posting says, and does reading its text help?", size=20),
    ], fill=ACCENT_LIGHT)
    gap, y, h = 0.3, 4.2, 2.05
    cw = (w - 2 * gap) / 3
    stat(s, x, y, cw, h, "Text alone (our TF-IDF model)", f"{TEXT_AT_05[TF]}  vs  {cand(REF, 'cv_f1_macro')}",
         "CV macro-F1 at threshold 0.5: text alone vs the Endterm forest on 22 hand-made features")
    stat(s, x + cw + gap, y, cw, h, "Forest + text (stacking)", f"+{G['mean gain']:.3f} in {G['folds better']} of 5 folds",
         f"CV macro-F1 {cand(ST, 'cv_f1_macro')}; below our bar of one fold SD ({G['fold SD of reference']:.3f})",
         color=ORANGE)
    stat(s, x + 2 * (cw + gap), y, cw, h, "Final model", "Endterm forest stays",
         "the app shows its answer next to the text models and explains the words", color=GREEN)
    text(s, x, 6.35, w, 0.55, [P("Same data, same split, same folds, same metric as the Midterm and the Endterm. Test rows "
                                 "used once, after the decision was saved.", size=15, color=GREY)], after=0)


# ------------------------------------------------------------------------------------------------ 2
def slide_2(prs):
    s = new_slide(prs, 2, "Where we started and what the Final had to answer", notes=(
        "Alikhan Serik (about 50 s).\n"
        "- After the Endterm: a random forest on 22 hand-made features, CV macro-F1 0.766 and 0.815 on the test rows.\n"
        "- Its weakness: 44 of the 188 entry-level training postings were missed by all eight Endterm models, because "
        "their wording was not in our keyword lists. Our Endterm plan: let models read the text itself.\n"
        "- The proctor's feedback: entry-level is only 13 % of the data, so report PR-AUC next to F1 and choose the "
        "threshold on the training folds. Both are done for every model.\n"
        "- The table maps each requirement to our answer. Nothing was re-collected or re-split: the notebook checks the "
        "split fingerprint and reproduces the Endterm forest exactly.\n"
        "Hand over to Altynay: the new source."))
    lw, y0 = 4.2, 1.45
    card(s, MX, y0, lw, 5.35, [
        P("After the Endterm", size=18, bold=True, color=ACCENT, after=6),
        P("**1761** postings, **22** hand-made features, split **1408 / 353**", bullet=True, after=6),
        P("Random forest: CV macro-F1 **0.766**, test **0.815**", bullet=True, after=6),
        P("Finds about **60 %** of entry-level postings", bullet=True, after=6),
        P("**44 of 188** entry-level training postings missed by all 8 models: their words are not in our lists",
          bullet=True, after=10),
        P("Proctor's feedback", size=18, bold=True, color=ACCENT, after=6),
        P("“Entry-level postings are only 13% of the data, so report PR-AUC for this class next to F1 and choose "
          "the decision threshold on the training folds.”", size=15, italic=True, after=0),
    ], size=16, fill=ACCENT_LIGHT)
    tx = MX + lw + 0.3
    tw = SW - MX - tx
    rows = [["Requirement", "Our answer"],
            ["Text as a new source, deep-learning / pretrained part", "Multilingual-e5 transformer (frozen embeddings)"],
            ["Compare with a simple model we trained", "TF-IDF + logistic regression, same folds"],
            ["Compare with the best structured model", "Stacking, ablation, Endterm acceptance rule, test rows"],
            ["Test the Endterm hypothesis", "How many of the 44 missed postings does the text find?"],
            ["PR-AUC next to F1; threshold on training folds", "In every table; threshold chosen inside each training part"],
            ["Local app with the saved model", "Streamlit app, live demo"]]
    table(s, tx, y0, [3.65, tw - 3.65], [0.45] + [0.8] * 6, rows, size=15, header_size=15, bold_cols=(0,))


# ------------------------------------------------------------------------------------------------ 3
def slide_3(prs):
    s = new_slide(prs, 3, "The new source: the text of every posting", notes=(
        "Altynay Ayazbayeva (about 60 s).\n"
        "- The new source is the job title and the full description, exactly as the employer wrote them.\n"
        "- They come from the same API response as all other columns, so they are joined by the same id, label and "
        "split row. Nothing was collected again.\n"
        "- Lawful: public API without key or login, robots.txt allows it, the terms ask only not to abuse it and to link "
        "back; one run, 1.5 s between requests, educational use. The pretrained model is MIT-licensed.\n"
        "- Privacy: 189 descriptions give a recruiter's phone number. Phone numbers, e-mails and links become PHONE, "
        "EMAIL and URL before any model sees the text; this is the first step of every text pipeline, also in the app.\n"
        "- Missing text: none. All 1761 postings have a title and a description, so the comparison runs on exactly the "
        "same objects. For the app we built a separate model for postings without a description.\n"
        "- The transformer reads 512 tokens at a time; cutting would lose 37 % of the text, so we read descriptions in "
        "pieces and average them. 100 % of the text is read.\n"
        "Hand over to Alikhan: the two text models."))
    gap, y, h = 0.3, 1.5, 2.55
    cw = (CW - gap) / 2
    card(s, MX, y, cw, h, [
        P("Same objects, same split", size=18, bold=True, color=ACCENT, after=6),
        P("Title + full description of each posting, from the **same API response** (snapshot 2026-10-10)", bullet=True),
        P("Joined by the same posting **id**, label and **split.csv** row; nothing collected again", bullet=True),
        P("Split fingerprint and Endterm scores checked by code", bullet=True, after=0),
    ])
    card(s, MX + cw + gap, y, cw, h, [
        P("Lawful access", size=18, bold=True, color=ACCENT, after=6),
        P("Public API, no key; robots.txt allows it; terms followed (one run, 1.5 s apart, link back)", bullet=True),
        P("Ads published by companies; used only inside the course project", bullet=True),
        P("Pretrained model: multilingual-e5-small, **MIT licence**, fixed revision", bullet=True, after=0),
    ])
    y2 = y + h + 0.3
    card(s, MX, y2, cw, h, [
        P("Personal data", size=18, bold=True, color=ACCENT, after=6),
        P("**189** descriptions give a recruiter's phone number, **53** contain links", bullet=True),
        P("Masked as **PHONE / EMAIL / URL** before any text model (first pipeline step, also in the app)",
          bullet=True),
        P("Salaries and years are kept (tested)", bullet=True, after=0),
    ])
    card(s, MX + cw + gap, y2, cw, h, [
        P("Matching and missing text", size=18, bold=True, color=ACCENT, after=6),
        P("**1761 / 1761** postings have title and description (shortest: 324 characters)", bullet=True),
        P("Descriptions read in 510-token pieces: **100 %** read; cutting at 512 would lose **37 %** of the text",
          bullet=True),
        P("No description (app input): a separate model, section 10c", bullet=True, after=0),
    ])


# ------------------------------------------------------------------------------------------------ 4
def slide_4(prs):
    s = new_slide(prs, 4, "Two text models: pretrained transformer vs our own TF-IDF", notes=(
        "Alikhan Serik (about 70 s).\n"
        "- Our own model: TF-IDF of title words, title letter groups for German compounds, and description words, "
        "with logistic regression. Fitted inside every training fold.\n"
        "- The pretrained part: multilingual-e5-small, a 118-million-parameter transformer that turns a text into 384 "
        "numbers, in about 100 languages. We use it frozen and train only a logistic regression on top: with 188 "
        "entry-level postings, fine-tuning 118 million parameters would memorise them.\n"
        "- Checks: translations are close (Buchhalter / Accountant 0.90), the nearest titles of 'Trainee Einkauf' are "
        "four trainee programmes.\n"
        f"- Result: our simple model wins, {TEXT_AT_05[TF]} vs {TEXT_AT_05[E5]} macro-F1 (4 of 5 folds), "
        f"PR-AUC {cand(TF, 'cv_pr_auc_entry')} vs {cand(E5, 'cv_pr_auc_entry')} (5 of 5 folds).\n"
        "- Why: the level of a job is signalled by a few words: trainee, junior, Leiter, Berufserfahrung. TF-IDF keeps "
        "them. A sentence embedding summarises the topic; the plot shows its main directions separate German from "
        "English, not entry from experienced.\n"
        "Hand over to Alizhan: the feedback."))
    gap = 0.3
    lw = 4.6
    card(s, MX, 1.45, lw, 2.2, [
        P("Ours: TF-IDF + logistic regression", size=17, bold=True, color=ACCENT, after=4),
        P("Title words, title letter groups (German compounds), description words", bullet=True),
        P("58 311 terms; vocabulary fitted in each training fold", bullet=True, after=0),
    ], size=15)
    card(s, MX, 3.85, lw, 2.2, [
        P("Pretrained: multilingual-e5-small", size=17, bold=True, color=ACCENT, after=4),
        P("118M-parameter transformer, ~100 languages, used **frozen**", bullet=True),
        P("Title + description (pieces averaged) → 768 numbers → logistic regression", bullet=True),
        P("No fine-tuning: only 188 entry-level examples", bullet=True, after=0),
    ], size=15)
    rx = MX + lw + gap
    rw = SW - MX - rx
    rows = [["CV, 5 folds, threshold 0.5", "macro-F1", "PR-AUC entry"],
            ["TF-IDF + LR (ours)", TEXT_AT_05[TF], cand(TF, "cv_pr_auc_entry")],
            ["e5 + LR (pretrained)", TEXT_AT_05[E5], cand(E5, "cv_pr_auc_entry")],
            ["Endterm forest (structured)", cand(REF, "cv_f1_macro"), cand(REF, "cv_pr_auc_entry")]]
    table(s, rx, 1.45, [3.5, (rw - 3.5) / 2, (rw - 3.5) / 2], [0.42, 0.42, 0.42, 0.42], rows, size=15,
          header_size=15, highlight=1, aligns=[L, C, C])
    px, py, pw, ph = picture(s, "f01_e5_pca_map.png", rx, 3.35, rw, 2.75)
    caption(s, rx, py + ph + 0.02, rw, "e5 embedding space (PCA): colour = class (left) and language (right)")
    text(s, MX, 6.3, CW, 0.5, [P("**Our simple model wins:** the level is said in a few words (trainee, junior, "
                                 "Leiter), which TF-IDF keeps.", size=16)], after=0)


# ------------------------------------------------------------------------------------------------ 5
def slide_5(prs):
    s = new_slide(prs, 5, "Feedback: PR-AUC next to F1, threshold chosen on the training folds", notes=(
        "Alizhan Toleukhan (about 60 s).\n"
        "- PR-AUC is the area under the precision-recall curve for entry-level. Guessing scores 0.134, the share of "
        "entry-level postings. It does not depend on a threshold. Left: the stack of forest and text ranks entry-level "
        "postings best.\n"
        "- Threshold: scikit-learn's TunedThresholdClassifierCV. Inside each training part, 5 inner folds give "
        "out-of-fold probabilities, we keep the threshold with the best macro-F1 and refit. The validation fold and "
        "the test rows never touch it.\n"
        "- Right: for the stack the right threshold is about 0.3, not 0.5, because its probabilities follow the 13 % base "
        "rate. For the forest the curve has a narrow peak at 0.5; a threshold chosen on fewer rows lands beside it, so "
        f"it scores {cand(TUNED, 'cv_f1_macro')} instead of {cand(REF, 'cv_f1_macro')}. The forest keeps 0.5 and we "
        "report both.\n"
        "Hand over to Altynay: combining text and structured features."))
    picture(s, "f02_pr_curves_and_thresholds_cv.png", MX, 1.35, CW, 4.1)
    gap, y, h = 0.3, 5.5, 1.2
    cw = (CW - 2 * gap) / 3
    card(s, MX, y, cw, h, [P("PR-AUC (guessing 0.134)", size=15, bold=True, color=ACCENT, after=2),
                           P(f"Forest {cand(REF, 'cv_pr_auc_entry')} → stack {cand(ST, 'cv_pr_auc_entry')}",
                             size=17, bold=True, after=0)])
    card(s, MX + cw + gap, y, cw, h, [P("Thresholds chosen in training parts", size=15, bold=True, color=ACCENT, after=2),
                                      P("Stacks 0.24–0.35, forest 0.45–0.59", size=17, bold=True,
                                        after=0)])
    card(s, MX + 2 * (cw + gap), y, cw, h, [P("Forest: tuned threshold does not help", size=15, bold=True,
                                              color=ACCENT, after=2),
                                            P(f"{cand(REF, 'cv_f1_macro')} at 0.5 vs {cand(TUNED, 'cv_f1_macro')} tuned",
                                              size=17, bold=True, after=0)])


# ------------------------------------------------------------------------------------------------ 6
def slide_6(prs):
    s = new_slide(prs, 6, "Text + structured features: consistent, but below our bar", notes=(
        "Altynay Ayazbayeva (about 70 s).\n"
        "- Stacking: the forest and a text model each give a probability; a small logistic regression learns how to "
        "combine them, fitted on out-of-fold probabilities so it never sees a model's own training rows.\n"
        "- The ablation we planned at the Endterm: the title text gives most of the gain in macro-F1, the description "
        "improves the ranking (PR-AUC). e5 adds nothing on top.\n"
        f"- The best candidate, forest + TF-IDF, is better in {G['folds better']} folds and equal in the fifth, by +{G['mean gain']:.3f} on average. Our Endterm "
        f"rule asks for at least one fold SD, {G['fold SD of reference']:.3f}. So the text is not accepted, the forest stays.\n"
        "- Robustness: with companies never seen in training the gain is the same (+0.015 macro-F1, +0.040 PR-AUC), so "
        "it is not company memorisation. 909 extra postings do not help the text models either.\n"
        "Hand over to Alizhan: the test rows."))
    rows = [["Model (CV, 5 folds)", "macro-F1", "folds better", "PR-AUC"],
            ["Endterm forest (structured)", cand(REF, "cv_f1_macro"), "–", cand(REF, "cv_pr_auc_entry")],
            ["+ title text (TF-IDF)", cand("Stack: RF + TF-IDF (title only)", "cv_f1_macro"), "5 of 5",
             cand("Stack: RF + TF-IDF (title only)", "cv_pr_auc_entry")],
            ["+ title and description text (TF-IDF)", cand(ST, "cv_f1_macro"), f"{G['folds better']} of 5",
             cand(ST, "cv_pr_auc_entry")],
            ["+ e5 embeddings instead", cand(STE, "cv_f1_macro"), "3 of 5", cand(STE, "cv_pr_auc_entry")],
            ["+ TF-IDF and e5", cand(ST3, "cv_f1_macro"), "3 of 5", cand(ST3, "cv_pr_auc_entry")]]
    tw = 8.1
    table(s, MX, 1.5, [4.2, 1.3, 1.4, 1.2], [0.46] + [0.55] * 5, rows, size=16, header_size=15, highlight=3,
          aligns=[L, C, C, C])
    caption(s, MX, 1.5 + 0.46 + 5 * 0.55 + 0.05, tw, "folds better = folds in which the model beats the Endterm forest "
            "(nb section 6)", align=L)
    rx = MX + tw + 0.35
    rw = SW - MX - rx
    card(s, rx, 1.5, rw, 3.2, [
        P("The Endterm acceptance rule", size=17, bold=True, color=ACCENT, after=4),
        P("mean gain ≥ one fold SD, in ≥ 4 of 5 folds", size=15, after=8),
        P(f"+{G['mean gain']:.3f}  <  {G['fold SD of reference']:.3f}", size=30, bold=True, color=ORANGE, after=4),
        P(f"better in **{G['folds better']} of 5** folds, equal in the fifth: consistent but small", size=15, after=6),
        P("→ text **not accepted**; final model = Endterm forest", size=16, bold=True, after=0),
    ], fill=ACCENT_LIGHT)
    card(s, MX, 5.2, CW, 1.35, [
        P("Robustness", size=17, bold=True, color=ACCENT, after=4),
        P("**Unseen companies** (company-grouped folds): stack still +0.015 macro-F1 and +0.040 PR-AUC → not "
          "memorising employers", bullet=True),
        P("**909 extra postings** (second snapshot) in the training folds: −0.004 to +0.011 → no gain",
          bullet=True, after=0),
    ], size=15)


# ------------------------------------------------------------------------------------------------ 7
def slide_7(prs):
    s = new_slide(prs, 7, "Test rows, used once: within noise, as expected", notes=(
        "Alizhan Toleukhan (about 60 s).\n"
        f"- The Endterm forest gives exactly its Endterm score again, {v(REF, 'test_f1_macro')}.\n"
        f"- The forest + TF-IDF stack: {v(ST, 'test_f1_macro')} macro-F1, PR-AUC {v(ST, 'test_pr_auc_entry')}. It finds "
        "35 instead of 29 of the 47 entry-level postings but raises 22 instead of 10 false alarms. The bootstrap "
        "intervals of both differences include zero, as the training folds predicted.\n"
        f"- Honest note: the e5 stack scores highest on test, {v(STE, 'test_f1_macro')}. But on the training folds it was "
        "no better than the forest. With 47 entry-level test postings one lucky split moves the score by several "
        "points; switching now would mean choosing on the test rows. We report it and keep the decision.\n"
        "- McNemar: no model's errors differ significantly from the forest's.\n"
        "Next: the errors."))
    picture(s, "f03_test_pr_and_confusion.png", MX, 1.35, CW, 3.6)
    rows = [["Test (353 rows, 47 entry)", "macro-F1", "PR-AUC", "entry found", "false alarms", "threshold"],
            ["Endterm forest (final model)", v(REF, "test_f1_macro"), v(REF, "test_pr_auc_entry"), "29 of 47", "10",
             f"{R.loc[REF, 'threshold']:.2f}"],
            ["Stack: forest + TF-IDF", v(ST, "test_f1_macro"), v(ST, "test_pr_auc_entry"), "35 of 47", "22",
             f"{R.loc[ST, 'threshold']:.2f}"],
            ["Stack: forest + e5 (not chosen on CV)", v(STE, "test_f1_macro"), v(STE, "test_pr_auc_entry"), "36 of 47",
             "10", f"{R.loc[STE, 'threshold']:.2f}"]]
    table(s, MX, 5.05, [4.4, 1.45, 1.45, 1.55, 1.6, CW - 10.45], [0.42] * 4, rows, size=15, header_size=14,
          highlight=1, aligns=[L, C, C, C, C, C])
    text(s, MX, 6.75 - 0.03, CW, 0.3, [P("Differences to the forest: all bootstrap intervals include 0, except the e5 "
                                         "stack, which was no better on the training folds (nb section 9)", size=12,
                                         color=GREY, italic=True)], after=0)


# ------------------------------------------------------------------------------------------------ 8
def slide_8(prs):
    s = new_slide(prs, 8, "Errors: what the text finds, and what it cannot", notes=(
        "Alizhan Toleukhan (about 60 s).\n"
        "- The Endterm hypothesis: the 44 postings missed by every model use entry-level words that are not in our lists. "
        "Partly true: TF-IDF alone finds 12 of them, e5 alone 9; in test 3 to 5 of the 13.\n"
        "- What it finds are job types: customer-service agents, consultants, junior project roles. And real test "
        "examples: Start im Consulting, Trainee Influencer Marketing, Quereinstieg, Investment Banking Analyst.\n"
        "- New false alarms: service and technical roles like Servicetechniker or Technical Consultant, whose words are "
        "entry signals in training.\n"
        "- Still missed: titles that look experienced, like Projektleiter or Marketing Manager, often label noise.\n"
        "- Missing description: a forest on metadata and title features stacked with the title text scores 0.767 in CV, "
        "as good as the full forest with descriptions. The app uses it when no description is pasted.\n"
        "Hand over to Alikhan: the app."))
    lw = 4.0
    stat(s, MX, 1.5, lw, 1.9, "Endterm hypothesis: partly confirmed", "12 of 44",
         "postings missed by all 8 Endterm models are found by TF-IDF alone (e5: 9; test: 3–5 of 13)")
    card(s, MX, 3.65, lw, 3.1, [
        P("Missing description (app input)", size=16, bold=True, color=ACCENT, after=4),
        P(f"Forest on metadata + title features, stacked with title TF-IDF: CV **{cand(ND, 'cv_f1_macro')}**, "
          f"test **{v(ND, 'test_f1_macro')}**", bullet=True),
        P("Full forest fed an empty description: worse (out-of-range features)", bullet=True),
        P("→ the app switches model and says so", bullet=True, after=0),
    ], size=15)
    rx = MX + lw + 0.3
    rw = SW - MX - rx
    cw = (rw - 0.3) / 2
    card(s, rx, 1.5, cw, 2.4, [
        P("Found only with the text", size=16, bold=True, color=GREEN, after=4),
        P("Start im Consulting", bullet=True, after=2), P("Trainee – Influencer Marketing", bullet=True, after=2),
        P("Quereinstieg – Social Media Ads", bullet=True, after=2),
        P("Customer Care & Claims Agent", bullet=True, after=2), P("Investment Banking Analyst", bullet=True, after=0),
    ], size=15)
    card(s, rx + cw + 0.3, 1.5, cw, 2.4, [
        P("New false alarms with the text", size=16, bold=True, color=ORANGE, after=4),
        P("Servicetechniker / Monteur", bullet=True, after=2), P("Technical Consultant", bullet=True, after=2),
        P("Sachbearbeitung Wertpapiere", bullet=True, after=2),
        P("→ words that are entry signals in training", size=14, color=GREY, after=0),
    ], size=15)
    card(s, rx, 4.2, rw, 2.55, [
        P("Still missed by every model", size=16, bold=True, color=ACCENT, after=4),
        P("Titles that look experienced: Projektleiter, Marketing Manager, Finanzbuchhalter: often label noise",
          bullet=True),
        P("Rare words: Founders Associate, Volontär/in; “associate” is mostly experienced in our data",
          bullet=True),
        P("Text helps most in titles **without** a level word: recall 0.50 → 0.58, false alarms 7 → 17",
          bullet=True, after=0),
    ], size=15)


# ------------------------------------------------------------------------------------------------ 9
def slide_9(prs):
    s = new_slide(prs, 9, "Local app: the saved model on a new posting", notes=(
        "Alikhan Serik (about 30 s, then the live demo, about 2 min).\n"
        "- streamlit run app/streamlit_app.py. It loads models/final_model.joblib: fitted pipelines with all their "
        "preprocessing and the thresholds chosen on the training rows.\n"
        "- The input goes through src/predict.py: checks, then the same feature code that built our training table "
        "(a test proves the features of 40 real postings match exactly), then the model.\n"
        "- DEMO: (1) load an example from the November snapshot, Predict: probability, threshold, the employer's label; "
        "(2) scroll: words towards entry-level, how the stack weighs forest and text, the hand-made features, the other "
        "models; (3) type a new posting: 'Junior Sachbearbeiter Buchhaltung (m/w/d)' with a short German description; "
        "(4) delete the description: warning, the no-description model is used; (5) empty title: error.\n"
        "Hand over to Altynay: conclusions."))
    steps = [("1  Input", "title, company, location, tags, description (text or HTML)"),
             ("2  Checks", "title required; warnings: no / short description, other language, IT or student job"),
             ("3  Features", "src/features.py, the code that built the training table"),
             ("4  Saved model", "models/final_model.joblib: pipelines + thresholds"),
             ("5  Answer", "P(entry-level), decision, words, parts, other models")]
    lw, y, h, gap = 4.3, 1.45, 0.92, 0.12
    for i, (head, body) in enumerate(steps):
        yy = y + i * (h + gap)
        card(s, MX, yy, lw, h, [P(head, size=15, bold=True, color=ACCENT, after=1), P(body, size=13, after=0)],
             vpad=0.05)
        if i < len(steps) - 1:
            arrow(s, MX + lw / 2 - 0.06, yy + h + 0.0, direction="down", size=0.12)
    rx = MX + lw + 0.35
    rw = SW - MX - rx
    if (FIG / "f04_app_screenshot.png").exists():
        px, py, pw, ph = picture(s, "f04_app_screenshot.png", rx, 1.45, rw, 4.9)
        caption(s, rx, py + ph + 0.03, rw, "The app on a posting of the second snapshot (never used for training)")
    else:
        card(s, rx, 1.45, rw, 4.9, [P("[app screenshot]", size=20, color=GREY)], align=C, anchor=MSO_ANCHOR.MIDDLE)


# ------------------------------------------------------------------------------------------------ 10
def slide_10(prs):
    s = new_slide(prs, 10, "Conclusions and limitations", notes=(
        "Altynay Ayazbayeva (about 50 s).\n"
        "- The text holds almost the same information as our hand-made features; our simple TF-IDF model beats the "
        "pretrained transformer for this question.\n"
        "- Text plus structured features is better in every fold, but by less than our bar, and on the test rows the "
        "difference is within noise. So the Endterm forest stays, and the app shows the text models next to it.\n"
        "- The feedback: PR-AUC everywhere; the threshold from the training folds is essential for the stacks and does "
        "not help the class-weighted forest.\n"
        "- Limitations: 47 entry-level test postings; labels are the employer's choice; seed 42 is a lucky seed for the "
        "forest (seeds 0-9 give 0.752-0.764), the stack's gain is larger with other seeds and still below the bar; one board, "
        "one week, mostly German.\n"
        "- Use: suggest candidate entry-level postings to a person, not label them automatically."))
    gap = 0.3
    cw = (CW - gap) / 2
    card(s, MX, 1.45, cw, 4.15, [
        P("Conclusions", size=19, bold=True, color=ACCENT, after=8),
        P("Text alone ≈ 22 hand-made features (0.753 vs 0.766)", bullet=True, after=6),
        P("**Our TF-IDF model beats the pretrained transformer** (0.753 vs 0.710; PR-AUC 0.612 vs 0.509)",
          bullet=True, after=6),
        P(f"Forest + text: better in **{G['folds better']} of 5 folds** (+{G['mean gain']:.3f}), below our bar "
          "→ **Endterm forest stays**", bullet=True, after=6),
        P("Test: more entry-level found (35 vs 29), more false alarms (22 vs 10), within noise", bullet=True, after=6),
        P("Feedback: threshold from training folds essential for stacks, not for the forest", bullet=True, after=0),
    ], size=16, fill=ACCENT_LIGHT)
    card(s, MX, 5.85, CW, 0.9, [
        P("**Use:** suggest candidate entry-level postings to a person; the app shows the forest's answer, what the "
          "text models say, and the words behind it.", size=17, after=0)], anchor=MSO_ANCHOR.MIDDLE)
    card(s, MX + cw + gap, 1.45, cw, 4.15, [
        P("Limitations", size=19, bold=True, color=ACCENT, after=8),
        P("Only **47** entry-level test postings: a few points are noise (the e5 stack on test)", bullet=True, after=6),
        P("Labels are the employer's choice; some are wrong", bullet=True, after=6),
        P("Seed 42 is a lucky seed for the forest; conclusions hold for other seeds", bullet=True, after=6),
        P("One job board, one week, 82 % German", bullet=True, after=6),
        P("Text models learn the employer's wording, not the real job", bullet=True, after=6),
        P("Transformer used frozen: fine-tuning needs far more labels", bullet=True, after=0),
    ], size=16)


# ------------------------------------------------------------------------------------------------ 11
def slide_11(prs):
    s = new_slide(prs, 11, "Who did what, and AI tools", notes=(
        "All three (about 15 s). Each of us can explain any part: the text models, the comparison and the app.\n"
        "AI: Claude Code drafted most of the new code, the notebook, the report and these slides from our plan; we "
        "reviewed, re-ran and checked every number."))
    rows = [["Team member", "Final stage"],
            ["Alikhan Serik", "Pretrained component (multilingual-e5, chunked encoding, cache, checks); local app and demo"],
            ["Altynay Ayazbayeva", "TF-IDF model and contact masking; stacking and ablation; grouped and extra-data "
                                   "checks; report"],
            ["Alizhan Toleukhan", "Threshold search and PR-AUC protocol; decision; hypothesis test; test evaluation and "
                                  "error analysis; seeds; slides"]]
    table(s, MX, 1.5, [3.0, CW - 3.0], [0.46, 0.8, 0.8, 0.8], rows, size=16, header_size=15, bold_cols=(0,))
    card(s, MX, 4.7, CW, 1.6, [
        P("AI tools", size=17, bold=True, color=ACCENT, after=4),
        P("**Claude Code (Anthropic)** drafted most of the new code (src/, app/, tests), the Final notebook, the report "
          "and the slide builder, following our Endterm plan and the feedback. The team reviewed the code, re-ran the "
          "notebook and tests, checked every number against the outputs and tried the app on new postings. No other AI "
          "tools.", size=15, after=0),
    ], fill=ACCENT_LIGHT)


def build():
    prs = Presentation()
    prs.slide_width = Inches(SW)
    prs.slide_height = Inches(SH)
    for fn in (slide_1, slide_2, slide_3, slide_4, slide_5, slide_6, slide_7, slide_8, slide_9, slide_10, slide_11):
        fn(prs)
    prs.core_properties.title = "Does the Posting Text Help? Predicting the Experience Level of Non-IT Job Postings"
    prs.core_properties.author = "Alikhan Serik, Altynay Ayazbayeva, Alizhan Toleukhan"
    prs.core_properties.subject = "Machine Learning Algorithms, Final defense"
    prs.save(str(OUT))
    return OUT


if __name__ == "__main__":
    out = build()
    print(f"saved {out}")
    issues = B.check(out)
    print("layout check:", "no issues" if not issues else "")
    for i in issues:
        print("  -", i)
