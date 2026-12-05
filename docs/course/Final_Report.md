# Does the posting text help? Predicting the experience level of non-IT job postings

**Final report.** Machine Learning Algorithms, Astana IT University (Final stage)

**Authors:** Alikhan Serik, Altynay Ayazbayeva, Alizhan Toleukhan

**Where everything is:** analysis `notebooks/Final_Text_Experience_Level.ipynb` (executed, with outputs); shared code `src/`; local app `app/streamlit_app.py`; saved model `models/final_model.joblib` and `models/model_card.json`; decision `reports/chosen_model_final.json`; results `reports/final_results.csv`. Every number in this report is copied from the executed notebook or from these files.

## 1. The question, and the answer in brief

**Question (unchanged since the Midterm).** Can the experience level of a non-IT job posting, entry-level (1) or experienced (0), be predicted from what the posting says?

**Why it matters.** On Arbeitnow, as on most job boards, the employer chooses the level, and 46 % of the postings in our snapshot (3122 of 6790) leave it empty. A graduate who filters for entry-level jobs never sees those postings. A model that reads the posting could fill the gap or flag postings whose stated level does not match the text.

**Where the project stood after the Endterm.** A random forest on 22 hand-made features (metadata, keyword flags of the title, counts and cues from the description) reached cross-validated macro-F1 0.766 and test macro-F1 0.815, and found about 60 % of the entry-level postings. Its weakness: 44 of the 188 entry-level training postings were missed by all eight Endterm models, because their wording was not in our hand-made keyword lists. The Endterm plan was therefore to let models read the text itself.

**Answer of the Final.**

- **Text alone vs hand-made features.** The posting text holds almost the same information as the 22 hand-made features: TF-IDF + logistic regression reaches CV macro-F1 0.753 (forest 0.766).
- **Our own model vs the pretrained one.** Our own simple text model clearly beats the pretrained multilingual transformer for this question: 0.753 vs 0.710 macro-F1, and 0.612 vs 0.509 PR-AUC.
- **Text and structured features together.** They are better in four of five folds and equal in the fifth (+0.015 macro-F1, +0.032 PR-AUC), but the gain is smaller than the acceptance rule we fixed at the Endterm, so **the Endterm forest remains the final model**.
- **Test rows.** On the 353 test postings, the combined model finds more entry-level postings (35 vs 29 of 47) with more false alarms (22 vs 10). The macro-F1 difference is within noise.
- **The Endterm hypothesis.** It is partly confirmed: the text model finds 12 of the 44 postings that every Endterm model missed.

## 2. Existing solutions

**On job boards.** Arbeitnow, LinkedIn, Indeed and StepStone all let the employer set the level. When the field is empty, filters cannot use it. Large platforms infer missing attributes with in-house models that are not public, so there is no open reference solution for our exact task.

**Research on job postings** mostly maps postings to occupations or skills rather than levels:

- occupation taxonomies such as ESCO (European Commission);
- JobBERT, which learns job-title representations from the skills that co-occur with them (Decorte et al., 2021);
- SkillSpan, a benchmark for extracting skills from English postings with BERT-type models (Zhang et al., 2022).

Public datasets of job postings sometimes carry an experience-level field and are used for classification exercises, almost always on English text.

**Text classification methods** fall into three families that we place our work against:

1. **Bag-of-words or TF-IDF with a linear classifier.** The classic strong baseline for document classification (Joachims, 1998; Wang and Manning, 2012): fast, needs no pretraining, interpretable word by word.
2. **Fine-tuned transformers** (BERT, Devlin et al., 2019; German BERT, Chan et al., 2020). The most accurate when thousands of labelled examples and a GPU are available, but prone to memorising a small training set.
3. **Frozen sentence embeddings with a linear classifier** (Sentence-BERT, Reimers and Gurevych, 2019; multilingual E5, Wang et al., 2024). A cheap middle ground that works across languages.

**Structured data and combinations.** For tabular features, tree ensembles remain hard to beat (Grinsztajn et al., 2022), which is why the Endterm forest stays our structured model. Combining models trained on different inputs by stacking goes back to Wolpert (1992). For a rare positive class, precision–recall analysis is more informative than ROC analysis (Saito and Rehmsmeier, 2015).

**Our position.** Our data are German-language (82 %), non-IT, small (188 entry-level training postings) and mix structured fields with free text. We compare family 1 (trained by us) with family 3 (pretrained), combine each with the structured forest by stacking, and do not fine-tune (family 2) because of the data size; sections 4 and 9 give the reasons.

## 3. Data and the new source of information

**Objects and split (unchanged).** 1761 non-IT postings from one snapshot of the public Arbeitnow Job Board API (2026-10-10, 69 requests); 235 entry-level (13.3 %). Target from the employer's `job_types` field only; student jobs excluded. The split is the Midterm's `split.csv` (stratified 80/20, seed 42): 1408 training rows (188 entry-level) and 353 test rows (47 entry-level). The notebook checks a SHA-256 fingerprint of the split file and reproduces the Endterm forest's numbers exactly before doing anything new (CV macro-F1 0.7658, fold SD 0.0386).

**The new source: the text.** The job title and the full description, as published by the employer (columns `title` and `description_text` of `jobs_main.csv`). They come from the same API response as every other column of the row, so they are linked to the same posting `id`, label and split row; nothing was collected again.

**Rights and lawful access.**

- **API terms.** The API is public and needs no key or login. Its terms ask users not to abuse it and to link back to the site. We made one run of 69 requests, 1.5 s apart, link to arbeitnow.com in the README, and use the data for a non-commercial course project. `robots.txt` allows the API path.
- **The texts.** They are job ads that companies published for anyone to read. We use them to train models within the project and do not republish them outside the submission.
- **The pretrained model.** `intfloat/multilingual-e5-small` is MIT-licensed, downloaded from Hugging Face at a fixed revision and used for inference only.

**Personal data.** The postings contain no applicant data, but 189 descriptions give a recruiter's phone number and 53 contain links. Before any text model sees the text, phone numbers, e-mail addresses and links are replaced by the words PHONE, EMAIL and URL (`src/text_prep.py`, the first step of every text pipeline, so the saved app model does the same). The masking keeps salaries and years ("45.000 – 55.000 €", "seit 2007"); tests check both cases.

**Matching and missing text.**

- **Matching.** Every one of the 1761 postings has a title and a description (shortest description 324 characters) in both splits, and every cleaned text has its embedding in the cache (checked by text hash). No posting is dropped or imputed, so the comparison runs on exactly the same objects as the Endterm.
- **Truncation.** The median description has 726 tokens. Cutting at the transformer's 512-token limit would cut 79 % of the descriptions and lose 37 % of the description text, so descriptions are encoded in pieces and read completely.
- **Missing descriptions.** They occur only for new input in the app. Section 7 evaluates a separate model for that case.

## 4. Methods

**Structured reference (Endterm, unchanged).** The 22 hand-made features with the Midterm preprocessing (log, median imputation and scaling for numbers, one-hot encoding for categories), and a RandomForest with 300 trees, `class_weight="balanced"` and threshold 0.5. It is rebuilt from `src/modeling.py` and checked against the Endterm decision file.

**Our own text model: TF-IDF + logistic regression** (`make_tfidf_lr`). Title words (unigrams and bigrams), title character 3–5-grams for German compounds (*Sachbearbeiter**in***, *Einkaufs**leiter***), description words (unigrams and bigrams, in at least 3 and at most 90 % of the training descriptions, at most 50 000 terms), sublinear term frequency, then logistic regression with class weights and C = 10. The vocabulary and the idf weights are fitted inside each training fold.

**Pretrained component: multilingual-e5-small, frozen** (`src/text_embed.py`, `make_embedding_lr`).

- **The encoder.** A 12-layer, 118M-parameter transformer trained to produce sentence embeddings in about 100 languages; it is suited to our German/English mix and runs on a laptop CPU.
- **Encoding.** Each title is encoded once ("query: " prefix, as the model authors recommend for classification features). Each description is cut into consecutive pieces of at most 510 tokens; the pieces are encoded and their embeddings averaged. This gives 384 + 384 dimensions.
- **Classifier.** Standardised embeddings feed a logistic regression with class weights. C = 0.03 was chosen by CV from {0.01, 0.03, 0.1, 0.3, 1}.
- **No fine-tuning.** The encoder is not fine-tuned. With 188 entry-level postings, updating 118M parameters would mostly memorise them, and every fold would need its own GPU run. A linear probe keeps the learned part small (769 parameters) and entirely inside the training folds.
- **Encoding time.** All 2670 postings (main and second snapshot) take about 23 minutes on a 20-thread CPU, stored once in `data/processed/text_embeddings_e5_small.npz` with a hash of every text.

**Combining text with structured features: stacking** (`make_stack`). The forest and a text model each output a probability of entry-level; a logistic regression combines them. It is fitted on out-of-fold probabilities from 5 folds inside the training part, so it never sees a probability that a base model made for its own training rows. Stacking keeps each source with the learner that suits it: trees for mixed structured features, linear models for 50 000 sparse terms or 768 dense dimensions.

**Endterm feedback: PR-AUC and a threshold chosen on the training folds.**

- **PR-AUC.** Every table reports PR-AUC for the entry-level class (average precision; guessing scores 0.134) next to macro-F1, F1, precision and recall.
- **Threshold.** Every model except the fixed Endterm reference is wrapped in scikit-learn's `TunedThresholdClassifierCV`: inside its training data, 5 inner folds give out-of-fold probabilities, the threshold (0.02–0.98 in steps of 0.01) with the best macro-F1 is chosen, and the model is refitted with it. In cross-validation this happens inside each outer training part, so the reported scores are not flattered. For the test rows and the app, the threshold comes from the 1408 training rows only.

**Protocol.** The same 5 stratified folds (seed 42) as the Midterm and the Endterm, all preprocessing inside pipelines, and the same main metric (mean CV macro-F1). The decision rules were fixed before the comparison:

1. The text is accepted only if the best model with text beats the Endterm forest by at least one fold SD of the forest, in at least 4 of 5 folds (the Endterm acceptance rule).
2. The final model is the best accepted model.

The decision was saved in `reports/chosen_model_final.json` before the test rows were loaded; the test rows were then used once.

## 5. Results on the training folds

| model | CV macro-F1 | fold SD | PR-AUC entry | recall entry | precision entry | threshold (mean) |
|---|---|---|---|---|---|---|
| Endterm forest, threshold 0.5 | 0.766 | 0.039 | 0.653 | 0.596 | 0.602 | 0.50 |
| Endterm forest, threshold from training folds | 0.738 | 0.038 | 0.653 | 0.499 | 0.610 | 0.53 |
| TF-IDF + LR (text only, ours) | 0.743 | 0.030 | 0.612 | 0.538 | 0.569 | 0.41 |
| e5 + LR (text only, pretrained) | 0.701 | 0.039 | 0.509 | 0.469 | 0.507 | 0.62 |
| **Stack: forest + TF-IDF** | **0.781** | 0.036 | **0.686** | 0.601 | 0.660 | 0.30 |
| Stack: forest + e5 | 0.765 | 0.045 | 0.661 | 0.607 | 0.598 | 0.31 |
| Stack: forest + TF-IDF + e5 | 0.775 | 0.039 | 0.682 | 0.612 | 0.613 | 0.30 |

![Out-of-fold precision-recall curves and macro-F1 against the threshold](../../reports/figures/f02_pr_curves_and_thresholds_cv.png)

*Figure 1. Left: out-of-fold precision–recall curves of the training rows. Right: macro-F1 against the threshold; thin lines are the thresholds chosen inside the five training parts.*

**Pretrained versus our own model.** At threshold 0.5, TF-IDF beats e5 in 4 of 5 folds on macro-F1 (0.753 vs 0.710) and in all 5 folds on PR-AUC (0.612 vs 0.509).

The checks on the embeddings explain why:

- They behave sensibly: translations of a job title are closer than different jobs, and the nearest training titles of *Trainee Einkauf* are four trainee programmes.
- But the main directions of the embedding space separate German from English and one occupation from another, not entry-level from experienced (Figure 2).
- The level of a job is signalled by a few specific words (*trainee*, *junior*, *Leiter*, *Berufserfahrung*). TF-IDF keeps these words; a sentence embedding summarises the topic and averages them away.

![e5 embeddings of the training postings, PCA](../../reports/figures/f01_e5_pca_map.png)

*Figure 2. The first two principal components of the e5 embeddings, coloured by class (left) and by language (right).*

**Thresholds.** For the stacks, a threshold chosen on the training folds is essential: they choose 0.21–0.35, because the combiner outputs calibrated probabilities around the 13 % base rate.

For the class-weighted forest, choosing the threshold on four inner folds lowers CV macro-F1 from 0.766 to 0.738. Its macro-F1 curve has a narrow peak at 0.5, and a threshold estimated from fewer rows lands beside it. The forest keeps 0.5; the tuned version stays in the table.

**Ablation planned at the Endterm.**

- **+ title text.** CV macro-F1 0.783, better in all 5 folds.
- **+ title and description text.** 0.781, better in 4 of 5 folds and equal in the fifth; PR-AUC rises from 0.668 to 0.686.
- **e5 instead of TF-IDF.** 0.765, no gain.

**The acceptance rule.** The best model with text, the forest + TF-IDF stack, gains +0.015 macro-F1 (between 0.000 and +0.024 per fold: better in 4 folds, equal in the fifth) and +0.032 PR-AUC (4 of 5 folds). The title-only variant gains +0.018 in all 5 folds. The rule asks for at least one fold SD of the forest (0.039). **The text is not accepted, and the Endterm forest remains the final model.**

**Robustness.**

- **Unseen companies.** With company-grouped folds, every score drops, but the stack still gains +0.015 macro-F1 (4 of 5 folds) and +0.040 PR-AUC (5 of 5). The text's gain is not company memorisation.
- **More data.** The 909 postings of the second snapshot (added to the training folds only) change the text models by −0.004 to +0.011: no gain, as for the forest at the Endterm.

## 6. Test results (353 postings, used once)

| model | macro-F1 [95 % interval] | PR-AUC entry | entry-level found (of 47) | false alarms (of 306) | threshold |
|---|---|---|---|---|---|
| **Endterm forest (final model)** | **0.815** [0.751, 0.870] | 0.749 | 29 | 10 | 0.50 |
| TF-IDF + LR | 0.750 [0.679, 0.813] | 0.643 | 26 | 19 | 0.50 |
| e5 + LR | 0.739 [0.668, 0.804] | 0.633 | 23 | 15 | 0.74 |
| Stack: forest + TF-IDF | 0.808 [0.745, 0.862] | 0.772 | 35 | 22 | 0.21 |
| Stack: forest + e5 | 0.870 [0.814, 0.921] | 0.786 | 36 | 10 | 0.27 |
| Stack: forest + TF-IDF + e5 | 0.839 [0.778, 0.894] | 0.773 | 32 | 10 | 0.32 |

![Precision-recall curves and confusion matrices on the test rows](../../reports/figures/f03_test_pr_and_confusion.png)

*Figure 3. Test rows: precision–recall curves (left) and confusion matrices of the final forest and of the forest + TF-IDF stack.*

The forest scores exactly its Endterm result again (0.815).

**The stack chosen as the best text model on the training folds.**

- Macro-F1 0.808 and PR-AUC 0.772.
- It finds six more entry-level postings and raises twelve more false alarms.
- Both differences are inside the noise: macro-F1 −0.006, bootstrap interval −0.058 to +0.049; PR-AUC +0.023, −0.035 to +0.086. This is what the training folds predicted.

**The e5 stack scores highest on test (0.870)**, with an interval of the difference to the forest of +0.004 to +0.112. But it was no better than the forest on the training folds (0.765 vs 0.766, better in only 3 of 5 folds). With 47 entry-level test postings, one favourable split moves macro-F1 by several points, so switching to it after seeing the test rows would be choosing on the test set. We report it and keep the decision; it is the first thing we would re-check on new data.

McNemar tests find no model whose errors differ significantly from the forest's (all p > 0.06).

## 7. Error analysis

**The Endterm hypothesis.** The plan said that the 44 entry-level training postings missed by every Endterm model use entry-level wording that our keyword lists lack. Out-of-fold, the result is mixed:

- **Found.** TF-IDF alone finds 12 of the 44 and e5 alone 9; the stacks find 4–8, because the combiner leans on the forest, which misses all 44. On the test rows, the text models find 3–5 of the 13 postings that all Endterm models missed.
- **What gets found.** Customer-service agents, junior project roles, consultants, *Mitarbeiter im Kundenservice*: job types rather than level words.
- **Words named in the plan.** *Consultant* (weight +2.29) and *analyst* (+1.10) point to entry-level. *Associate* points to experienced in our data (1 entry-level vs 11 experienced training postings), and *Volontär* is too rare to enter the vocabulary.
- **Still missed.** These postings look experienced in title and text (*Projektleiter*, *Marketing Manager*, *Finanzbuchhalter / Bilanzbuchhalter*); some are probably label noise.

**Real test errors** (notebook section 10a):

- **Found only with the text.** *Start im Consulting*, *Trainee – Influencer Marketing*, *Quereinstieg – Weiterbildung Social Media Ads Manager*, *Customer Care & Claims Agent Netherlands*, *Investment Banking Analyst*: entry wording outside our cue lists.
- **New false alarms.** Mostly service and technical roles whose words are entry-level signals in training (*Servicetechniker / Monteur*, *Technical Consultant*, *Sachbearbeitung Wertpapierabwicklung*).
- **Still missed by both.** *Founders Associate*, *Volontär/in für Redaktion*, *Fahrer*, *Digital Marketing & E-Commerce Assistenz*.

**Where the text helps.**

- **Titles without a level word.** Entry-level recall rises from 0.50 to 0.58, but false alarms rise from 7 to 17.
- **English descriptions.** Recall rises from 0.33 to 0.50, but these contain only 6 entry-level postings.
- **Titles with a level word.** Both models are good (macro-F1 0.885 and 0.920).

**Missing description.** A model built for postings without a description works much better than feeding the full forest an empty description:

| model (no description needed) | CV macro-F1 | test macro-F1 |
|---|---|---|
| TF-IDF of the title + LR | 0.713 | 0.700 |
| e5 of the title + LR | 0.683 | 0.718 |
| forest on the 14 metadata and title features | 0.736 | 0.756 |
| **stack: that forest + TF-IDF of the title** | **0.767** | **0.792** |

Its CV score equals the full forest's with descriptions. Feeding the full forest the test postings with their descriptions deleted gives 0.779, because its description features become out-of-range values. The app therefore uses the stack whenever the description is missing.

## 8. The local app

`streamlit run app/streamlit_app.py` opens a local web page. It loads `models/final_model.joblib`, takes a new posting (title, company, location, tags, remote, description as plain text or HTML, and optionally the posting time, because two Endterm features use the weekday and hour of publication; default: now) and shows:

- the probability that the posting is entry-level and the decision at the threshold saved with the model;
- which model was used;
- the words of the posting that push the TF-IDF model towards each class;
- how the stack weighs the forest and the text;
- the hand-made features found in the posting;
- the answers of the other saved models.

Eight postings from the second snapshot (November 2026, never used for training) can be loaded with one click, and the app shows the employer's own label next to the prediction.

![The app on a posting of the second snapshot](../../reports/figures/f04_app_screenshot.png)

*Figure 4. The app on "Customer Service Advisor", an entry-level posting of the second snapshot. The final forest says experienced (P = 0.47 < 0.50). The words of the TF-IDF model and the stack's parts are shown below it; the saved forest + TF-IDF stack calls this posting entry-level.*

**Prediction path** (`src/predict.py`):

1. `validate()` checks the input:
   - **Errors:** empty title, a title without letters, a title over 250 characters, a description over 50 000 characters.
   - **Warnings:** missing or very short description, text that is neither German nor English, IT postings and student jobs (both outside the training scope).
2. `to_frame()` converts pasted text to HTML (bullet lines become list items) and computes the 22 features with `src.features.build_features`, the same function that built the training table.
3. The bundle holds fitted scikit-learn pipelines with all preprocessing (imputation, scaling, one-hot encoding, contact masking, TF-IDF vocabulary, stacking weights) and the threshold of each model.
4. The model's own `predict()` gives the label.

Without a description, the no-description stack is used and a warning says so. The same function runs from the command line (`python -m src.predict --title ... --description-file ...`).

**Traceability.**

- The notebook refits the saved models through `src/train_final.py` and checks that their test predictions equal those in the notebook.
- A test rebuilds the features of 40 real postings from the raw API fields through the app's path and checks that they equal the stored training features.
- A third test predicts with the saved bundle on new input, on input without a description, and on invalid input.

## 9. Limitations

- **Small rare class.** With 188 entry-level training and 47 test postings, differences of a few points are within noise, and the test ranking of the models differs from the cross-validation ranking (the e5 stack).
- **Label noise.** Labels are the employer's choice; some "entry-level" postings (*Projektleiter*) are probably mislabelled.
- **Seed luck.** The forest's CV score depends on its seed (0.752–0.764 for seeds 0–9, mean 0.757); seed 42 (0.766), used since the Midterm, is above all of them. The stack's gain is larger with other seeds (about +0.03) and still below the rule's bar, so the conclusions do not depend on the seed.
- **Scope.** One job board, one week of postings, 82 % German.
- **What text models learn.** The employer's wording, not the real requirements of the job. Only phone numbers, e-mails and links are masked; a recruiter's name could enter the TF-IDF vocabulary only if it appeared in at least three training ads.
- **Import-time features.** The Endterm forest uses the weekday and hour of publication, which mostly describe the job board's import schedule; in the app the same posting can therefore get a slightly different probability at a different posting time (the time can be set).
- **No fine-tuning.** The pretrained encoder was used frozen; fine-tuning or a German-specific encoder might do better with far more labelled data.
- **Test rows read three times.** They have now been read at three stages. The decision was always saved before they were loaded, but the authors know the earlier results.

## 10. How the feedback was addressed

| feedback | what we did | result |
|---|---|---|
| Endterm: entry-level is 13 % of the data, report PR-AUC for this class next to F1 | PR-AUC in every table, PR curves on training folds and test | Forest 0.653 (CV) / 0.749 (test); best stack 0.686 / 0.772; guessing 0.134 |
| Endterm: choose the decision threshold on the training folds | `TunedThresholdClassifierCV` inside every training part; the test and app thresholds come from the training rows only | Essential for the stacks (0.21–0.35); for the class-weighted forest it does not beat 0.5 (0.738 vs 0.766), so 0.5 stays and both rows are reported |
| Midterm: make the classes equal | (Endterm) class weights | kept in every model of the Final |
| Midterm: collect more data | (Endterm) second snapshot of 909 postings; Final: retested with the text models | no gain for the text models either (−0.004 to +0.011) |
| Final (1): text with a deep-learning or pretrained component, compared with a simple model we trained | multilingual-e5 embeddings vs TF-IDF + LR, same folds | the simple model wins (0.753 vs 0.710) |
| Final (1): compare with the best structured model | stacking, ablation, acceptance rule, test rows | small consistent gain, not accepted; the forest stays |
| Final (2): local app | Streamlit app with the saved model | section 8 |
| Final (3): report with existing solutions and who did what | this report | sections 2 and 12 |

## 11. Reproducibility

```
python -m venv .venv && .venv\Scripts\activate          (Linux/macOS: source .venv/bin/activate)
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m pytest                                        # tests, about 30 s
python -m src.text_embed                                # optional: rebuilds the embedding cache (about 25 min on CPU, downloads the model once)
jupyter nbconvert --to notebook --execute --inplace notebooks/Final_Text_Experience_Level.ipynb   # about 40-50 min
python -m src.train_final                               # optional: refits the app's models from the saved decision
streamlit run app/streamlit_app.py                      # the app
```

- **Fixed inputs.** Fixed seed 42 everywhere, the saved split with its fingerprint check, pinned library versions in `requirements.txt`, the embedding cache with model name, revision and text hashes, and the saved app bundle with the versions it was built with (`models/model_card.json`).
- **Raw data.** Included (`data/raw/`, with SHA-256 manifests), and the dataset can be rebuilt with `python -m src.build_dataset`.
- **Remaining variation.**
  - The forest's seed (section 9).
  - The fold assignment (forest 0.746–0.767, stack 0.767–0.781; the stack is better for every fold seed).
  - The embeddings: deterministic on one machine, and reproducible to 4·10⁻⁵ against the float16 cache; other CPUs or library versions can change the last digits.
  - Logistic regression, TF-IDF and the threshold search are deterministic.

## 12. Who did what, and AI tools

| team member | Final stage |
|---|---|
| Alikhan Serik | Pretrained text component: choice of multilingual-e5, chunked encoding and embedding cache (`src/text_embed.py`), embedding checks (notebook section 4), local app (`app/streamlit_app.py`, `src/predict.py`), app demo |
| Altynay Ayazbayeva | TF-IDF text model and contact masking (`src/text_prep.py`, `src/modeling.py`), stacking and the ablation (sections 3 and 6), company-grouped and extra-data checks, this report |
| Alizhan Toleukhan | Continuity checks, threshold search and PR-AUC protocol (`src/evaluation.py`, section 5), decision file, hypothesis test, test evaluation and error analysis (sections 7–10), run-to-run variation, slides |

Contributions at the Midterm and the Endterm are listed in `docs/methodology.md`.

**AI tools.** Claude Code (Anthropic) was used throughout the Final stage. It drafted most of the new code (`src/text_prep.py`, `src/text_embed.py`, `src/modeling.py`, `src/evaluation.py`, `src/predict.py`, `src/train_final.py`, `app/streamlit_app.py`, the new tests), the Final notebook, this report and the slide builder, following our Endterm plan and the proctor's feedback. The team reviewed the code, re-ran the notebook and the tests, checked the numbers in this report and on the slides against the notebook outputs, and tried the app on new postings. No other AI tools were used. We are responsible for every result and can explain every part of the work.

## References

- Chan, B., Schweter, S., and Möller, T. (2020). German's Next Language Model. *Proceedings of COLING 2020*.
- Decorte, J.-J., Van Hautte, J., Demeester, T., and Develder, C. (2021). JobBERT: Understanding Job Titles through Skills. *FEAST workshop, ECML-PKDD 2021*. arXiv:2109.09605.
- Devlin, J., Chang, M.-W., Lee, K., and Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. *Proceedings of NAACL 2019*.
- European Commission. ESCO: European Skills, Competences, Qualifications and Occupations. https://esco.ec.europa.eu
- Grinsztajn, L., Oyallon, E., and Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on typical tabular data? *NeurIPS 2022 Datasets and Benchmarks*.
- Joachims, T. (1998). Text Categorization with Support Vector Machines: Learning with Many Relevant Features. *ECML 1998*.
- Reimers, N., and Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. *Proceedings of EMNLP 2019*.
- Saito, T., and Rehmsmeier, M. (2015). The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. *PLoS ONE* 10(3): e0118432.
- Wang, L., Yang, N., Huang, X., Yang, L., Majumder, R., and Wei, F. (2024). Multilingual E5 Text Embeddings: A Technical Report. arXiv:2402.05672.
- Wang, S., and Manning, C. D. (2012). Baselines and Bigrams: Simple, Good Sentiment and Topic Classification. *Proceedings of ACL 2012*.
- Wolpert, D. H. (1992). Stacked Generalization. *Neural Networks* 5(2), 241–259.
- Zhang, M., Jensen, K. N., Sonniks, S. D., and Plank, B. (2022). SkillSpan: Hard and Soft Skill Extraction from English Job Postings. *Proceedings of NAACL 2022*.
- Data: Arbeitnow Job Board API, https://www.arbeitnow.com/api/job-board-api (accessed 2026-10-10).
