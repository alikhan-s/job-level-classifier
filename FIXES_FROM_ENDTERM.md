# List of fixes from the Endterm (pre-final) defense, and how the Final addresses them

The proctor's feedback on our Endterm project, quoted in full:

> "Entry-level postings are only 13% of the data, so report PR-AUC for this class next to F1 and choose the decision threshold on the training folds."

| # | fix asked for | what we did | where | result |
|---|---|---|---|---|
| 1 | Report **PR-AUC for the entry-level class** next to F1 | Every model in every table of the Final reports PR-AUC (average precision of the entry-level class) next to macro-F1, F1, precision and recall, on the training folds and on the test rows; precision–recall curves are plotted. Guessing scores 0.134 | `notebooks/Final_Text_Experience_Level.ipynb` sections 3–10; `src/evaluation.py`; `reports/final_results.csv`; figures `f02`, `f03`; report sections 5–6 | Endterm forest: PR-AUC 0.653 (CV), 0.749 (test). Best model with text (forest + TF-IDF stack): 0.686 (CV), 0.772 (test) |
| 2 | Choose the **decision threshold on the training folds** | Every model is wrapped in scikit-learn's `TunedThresholdClassifierCV`: inside its training data, 5 inner folds give out-of-fold probabilities, and the threshold (0.02–0.98) with the best macro-F1 is chosen. In cross-validation this happens inside each outer training part (no optimism); the thresholds used on the test rows and in the app come from the 1408 training rows only and are saved with the model | `src/modeling.py` (`tuned_threshold`), notebook section 5, `reports/chosen_model_final.json` (thresholds per fold), `models/model_card.json` | Essential for the stacked models (thresholds 0.21–0.35). For the class-weighted Endterm forest a threshold chosen on the training folds gives CV macro-F1 0.738 against 0.766 at 0.5, so the forest keeps 0.5; both versions are reported |

The Final requirements (text with a pretrained component, comparison with a simple model and with the structured model, local app, report) are answered in `docs/Final_Report.md` (table in section 10).
