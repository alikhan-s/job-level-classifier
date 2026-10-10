# Defense Script: Predicting the Experience Level of Non-IT Job Postings

Machine Learning, Astana IT University (midterm project). Speakers: Alikhan Serik, Altynay Ayazbayeva, Alizhan Toleukhan.

Total speaking time: 10 minutes (about 130 words per minute). Q&A comes after. "Section N" means the numbered section of `notebooks/Midterm_Experience_Level.ipynb`.

## Speaker 1: Alikhan Serik (question, data, target, scope, leakage, final dataset)

**Target time:** 3 min 20 s. **Word count:** 422 spoken words (about 3 min 15 s at 130 words per minute).

> **Show on screen:** the title cell of the notebook (section 0).

Good morning. We are Alikhan, Altynay and Alizhan. Our question is simple. Can we predict from a job posting whether it is an entry-level job or a job for experienced people? We look only at non-IT jobs, such as marketing, finance, sales and customer service. Many postings do not state a level, and people who are starting their career need to find these jobs.

> **Show on screen:** section 1, the snapshot table and the API terms.

Our data comes from the public Arbeitnow job board API. It needs no key, and its terms only ask users not to abuse it and to link back. We wrote our own collector. It goes page by page, waits one and a half seconds between requests, and retries when the server is busy. It saves every response exactly as received, together with a fingerprint of each file. We collected one snapshot on the 10th of October: 69 pages with 7,291 job objects. That gave 6,790 unique postings.

> **Show on screen:** `reports/job_types_mapping.csv` (top rows), then section 3.

Where does the label come from? Each posting has a field called job types, filled in by the employer. It contains words like "berufserfahren", which means experienced, or "Berufseinstieg", which means career start. We mapped all 89 distinct strings into four groups: entry, experienced, student and other. "Other" means contract words like "full time". We removed postings without any level. We also removed student postings, like internships and working-student jobs. They are a different kind of job, and their titles give the answer away. We kept them in a separate file for one check later.

> **Show on screen:** `reports/it_filter_audit.md`, the "Title rule" part.

Next, the non-IT filter. It is a set of fixed rules on the title and the tags only. Titles with role words like "developer", or with domain words like "SAP", count as IT. Sales titles stay non-IT unless a real IT role remains, so "Software Sales Consultant" is non-IT. We checked the rules on random samples of titles, and we only ever changed rules, never single rows.

> **Show on screen:** `reports/leakage_checks.md`, check 1 and check 3.

We also protected the model against leakage, which means the answer sneaking into the inputs. The job types field is never a feature. Tags that repeat the level, like "senior" or "management", are ignored. And descriptions almost never copy the level field: only 2 rows have such a line.

> **Show on screen:** section 4, the table of rows and entry-level shares.

After all these steps we have 1,761 postings. Only 235 of them, about 13 percent, are entry-level. We made one fixed stratified split: 1,408 rows for training and 353 for testing. The test rows stayed locked away until the very end.

**Hand-over:** Altynay will now explain the features and how we chose the model.

## Speaker 2: Altynay Ayazbayeva (features, preprocessing, models, cross-validation, model choice, title and description)

**Target time:** 3 min 20 s. **Word count:** 428 spoken words (about 3 min 18 s at 130 words per minute).

> **Show on screen:** the feature list (README "Features" table or section 2, the feature groups).

Thank you. We built 22 features by hand, in three groups. The metadata group has remote, city, company, the main tag, the number of tags, and the day and hour of posting. The title group has the number of words and flags for words like junior, senior, manager, assistant or student, and for a gender marker like "m/w/d". The description group has its length, the number of bullet points, the language, the years of experience it asks for, and counts of entry, senior and degree phrases. All keyword lists were fixed before modelling and never tuned on results.

> **Show on screen:** section 6, the preprocessing recipe and the output of the fitted recipe.

All preprocessing sits inside one scikit-learn pipeline, so it is fitted again inside every fold. The description length has a long right tail, so we take its logarithm. Numeric features are scaled. Binary flags are not scaled, because they are already zero or one. Scaling a rare flag would blow it up and let it dominate the distances in KNN and SVM. Text categories are one-hot encoded, and values seen fewer than 10 times go into one "infrequent" column. That is also where a new, unknown company goes.

> **Show on screen:** section 8, the scoring set-up; then section 9, the baselines.

We compared two dummy baselines and four models: logistic regression, a decision tree, k-nearest neighbours and an SVM. We tuned each model family on a small grid with 5-fold stratified cross-validation on the training rows only. All models used the same folds.

Which metric? Accuracy is misleading here. A model that always says "experienced" already gets 87 percent accuracy, but it finds no entry-level job at all. So we use macro-F1, the average of the F1 scores of both classes. F1 combines precision and recall. Our rule, fixed before modelling, was to choose the highest mean cross-validated macro-F1.

> **Show on screen:** section 11, the comparison table and the fold table.

The SVM with an RBF kernel scored 0.72, the tree 0.716, logistic regression 0.708 and KNN 0.673. The dummies scored 0.46 and 0.49. Every model beat both dummies in all five folds. But the top three are practically tied. The SVM leads the tree by only 0.003, much less than one fold standard deviation of 0.062. So the pre-stated rule decided, not a strong difference.

> **Show on screen:** section 12, the table for A, A+B and A+B+C and the fold gains.

What do the title and the description add? With metadata only, the SVM reaches 0.53. Adding the title raises it to 0.68, in every fold. Adding the description brings it to 0.72, better in four of five folds. So the title carries most of the signal. Scaling matters too: without it, the SVM just predicts "experienced" for everything.

**Hand-over:** Alizhan will now show what happened when we opened the test set.

## Speaker 3: Alizhan Toleukhan (test result, extra checks, limitations, answer, next steps)

**Target time:** 3 min 20 s. **Word count:** 424 spoken words (about 3 min 16 s at 130 words per minute).

> **Show on screen:** section 21, the test table and the confusion matrix.

Thank you. We opened the test set only once, after the decision was saved. On the 353 test postings, the SVM reached a macro-F1 of 0.77. The dummies scored 0.46 and 0.45. On the test set the model finds 23 of the 47 entry-level postings, so about half. When it says "entry-level", it is right about three times out of four.

> **Show on screen:** section 21, the bootstrap interval printout.

Because the test set is small, we also computed a bootstrap interval. We resample the test rows many times and look at the spread of the scores. The 95 percent interval goes from about 0.70 to 0.84. Our cross-validation estimate of 0.72 lies inside it. So the test score is a bit higher, but it is one draw from a small sample, and we report both numbers.

> **Show on screen:** section 19, the table of ordinary and company-grouped CV.

We ran three extra checks. First, unseen companies. Many companies post several jobs. When we keep all postings of a company in the same fold, the score drops from 0.72 to 0.69. So part of the score comes from recognising companies, but most of it remains for new employers.

> **Show on screen:** section 20, then section 18.

Second, students. If we add the student postings as entry-level, the score jumps to 0.90. That is because their titles give them away, and it supports our decision to exclude them. Third, one improvement attempt. Most errors are missed entry-level postings, and they gather in some tags. In customer service, for example, 14 entry-level postings were missed. So we tried balanced class weights. Recall went up, but precision went down, and macro-F1 stayed the same. It did not meet our rule, so we changed nothing.

> **Show on screen:** section 24, the limitations.

Our limitations are clear. We used one job board and one day of collection, mostly German postings, and labels chosen by employers, which are sometimes wrong. The features are hand-made keyword lists, and the non-IT filter is rule-based, so it makes some mistakes. And with only 47 entry-level postings in the test set, every test number has a wide margin.

> **Show on screen:** section 23, the evidence statement.

So, the answer to our question. Yes, the experience level of a non-IT posting can be predicted clearly better than chance: macro-F1 0.72 in cross-validation and 0.77 on the test set, against 0.49 for the best dummy. Most of the signal is in the job title. But the model still misses about half of the entry-level postings.

As next steps, we would tune the decision threshold to find more entry-level jobs, try TF-IDF on the title and description, and collect more snapshots over several weeks.

Thank you. We are happy to answer your questions.

## Key numbers

| number used in the talk | exact value | where to find it |
|---|---|---|
| collection date | 2026-10-10, 04:03:28–04:05:53 UTC | section 1 |
| pages | 69 | section 1 |
| job objects | 7291 | section 1 |
| unique postings | 6790 | `reports/collection_report.md` (funnel) |
| delay between requests | 1.5 s | README, "Sources and terms" |
| distinct job_types strings | 89 | `reports/job_types_mapping.csv` |
| rows with a structured level line | 2 (0.1%) | `reports/leakage_checks.md`, check 3 |
| final main rows | 1761 | section 2 / section 4 |
| entry-level rows and share | 235, 0.133 (13.3%) | section 3 |
| train / test rows | 1408 / 353 | section 4 |
| features | 22 | section 2 |
| min_frequency of the one-hot encoder | 10 | section 6 |
| folds | 5 | section 8 |
| accuracy of always predicting "experienced" | 0.867 | section 3 |
| CV macro-F1 SVM | 0.720 (fold SD 0.062) | section 11 |
| CV macro-F1 tree / LogisticRegression / KNN | 0.716 / 0.708 / 0.673 | section 11 |
| CV macro-F1 dummies (most_frequent / stratified) | 0.464 / 0.491 | section 9 |
| SVM lead over the tree | 0.003 (3 of 5 folds) | section 11 |
| CV macro-F1 with groups A / A+B / A+B+C | 0.528 / 0.677 / 0.720 | section 12 |
| test macro-F1 SVM | 0.769 | section 21 |
| test macro-F1 dummies (most_frequent / stratified) | 0.464 / 0.449 | section 21 |
| test entry-level found / total | 23 / 47 | section 21 |
| test recall and precision for entry-level | 0.489 / 0.742 | section 21 |
| bootstrap 95% interval | [0.695, 0.835] | section 21 |
| company-grouped CV macro-F1 | 0.690 | section 19 |
| CV macro-F1 with students added | 0.897 | section 20 |
| entry-level postings missed in "customer service" (out of fold) | 14 | section 17 |
| balanced class weights: recall / precision / macro-F1 | 0.537 / 0.503 / 0.720 (mean gain 0.001, 2 of 5 folds) | section 18 |

## Terms in one sentence

| term | meaning |
|---|---|
| macro-F1 | The average of the F1 score of the entry-level class and the F1 score of the experienced class, so both classes count equally. |
| precision | Of the postings the model calls entry-level, the share that really is entry-level. |
| recall | Of the real entry-level postings, the share that the model finds. |
| stratified split | A split into training and test rows that keeps the class shares the same in both parts. |
| cross-validation | Splitting the training rows into folds and fitting the model several times, each time validating on a different fold. |
| fold | One of the 5 parts of the training rows; each part is the validation set once. |
| baseline (dummy) | A model that ignores the inputs, such as always predicting "experienced"; a real model must beat it. |
| leakage | Information about the answer that gets into the inputs and makes the model look better than it is. |
| out-of-fold prediction | The prediction for a training row made by a model that did not see this row during fitting. |
| one-hot encoding | Turning a text column such as city into one 0/1 column per value. |
| scaling | Subtracting the mean and dividing by the standard deviation, so numeric features have similar ranges. |
| SVM with RBF kernel | A model that separates the classes with a curved boundary built from similarities between postings. |
| bootstrap interval | The range of scores we get by drawing many new test sets from the test rows with replacement; it shows how much the score could change. |
| class imbalance | One class is much rarer than the other; here only 13% of the postings are entry-level. |
| label noise | Some labels are wrong, for example because the employer picked an unusual level. |

## Q&A preparation

**1. Why macro-F1 and not accuracy?** (Altynay)
Only 13% of the postings are entry-level. A model that always says "experienced" gets an accuracy of 0.867 and still finds no entry-level job. Macro-F1 averages the F1 of both classes, so the small class counts as much as the large one. That is why it is our decision metric, and we report accuracy only next to it.

**2. Why were student postings excluded?** (Alikhan)
Internships and working-student jobs are a different kind of job, and their titles give the answer away. Including them would make the task much easier without telling us anything about ordinary entry-level jobs. We kept the 755 non-IT student postings in a separate file. When we add them as entry-level in section 20, macro-F1 jumps to 0.897, which shows how easy they are.

**3. Why the SVM and not the decision tree?** (Altynay)
We fixed the rule before modelling: highest mean CV macro-F1. The SVM scored 0.720 and the tree 0.716. The difference is only 0.003, much smaller than the fold SD of 0.062, so they are practically tied. We did not pick by taste or by test results; the rule decided.

**4. Why is the test score higher than the CV score?** (Alizhan)
The test macro-F1 is 0.769 and the CV estimate 0.720. The test set has only 353 rows and 47 entry-level postings, so one sample can easily come out higher or lower. The bootstrap interval goes from 0.695 to 0.835, and the CV value lies inside it. We see it as luck of the draw, not as a better model.

**5. How did you prevent leakage?** (Alikhan)
The job_types field, which the label comes from, is never a feature, and the code checks this. Tags that repeat the level, like "senior" or "management", are ignored when tag features are built. We checked the descriptions for template level lines: only 2 rows have one. Preprocessing is fitted inside each fold, and the test rows were opened only once.

**6. Why is the non-IT filter rule-based, and how accurate is it?** (Alikhan)
We had no labelled data for "IT or not", so a model could not learn it. Rules on the title and tags are transparent, and we can audit them. We checked random samples of 40 IT and 40 non-IT titles, changed only rules, and fixed them before modelling. Known errors: 117 entry/experienced postings are IT only by their tags, and a French developer posting passed the filter.

**7. What happens with companies the model has never seen?** (Alizhan)
A new company goes into the one-hot column for infrequent values, so the model still works. To measure this, we used company-grouped cross-validation in section 19, where the validation folds contain only unseen companies. Macro-F1 drops from 0.720 to 0.690. So part of the score comes from known companies, but most of it remains.

**8. Why are the binary flags not scaled?** (Altynay)
They are already 0 or 1, like the one-hot columns. Scaling a rare flag would turn its 1s into large numbers. Then this single flag would dominate the distances in KNN and SVM. Keeping all 0/1 columns on the same scale avoids that.

**9. Why did you not adopt class_weight="balanced"?** (Alizhan)
It raised recall for entry-level from 0.420 to 0.537, but precision fell from 0.652 to 0.503. Macro-F1 stayed at 0.720, with a mean gain of 0.001 and better results in only 2 of 5 folds. Our rule, set before the test, required a gain of at least one fold SD in at least 4 of 5 folds. It did not qualify, so we made no change.

**10. How noisy are the labels?** (Alizhan)
The label is one choice by the employer. In section 17, the most confident mistakes are postings labelled entry-level with titles like "Projektleiter" or "Bezirksleiter". Some are probably wrong labels, others are real entry-level jobs with senior-sounding titles. We cannot measure the exact noise rate, so we kept every row and list label noise as a limitation.

**11. Why only one snapshot and fewer than 2,000 rows?** (Alikhan)
We collected one snapshot on 2026-10-10. After removing IT jobs, postings without a level and students, 1761 rows remained. That is above our minimum of 1500, which was the condition for staying with one source. More snapshots over several weeks are our first next step.

**12. How are the raw data and the collection date kept?** (Alikhan)
Every API response is saved byte for byte in `data/raw/arbeitnow/20261010T040328Z/`. A `manifest.json` stores the start and end time in UTC and a sha256 hash of every page. The loader checks every hash before reading. So anyone can rebuild our dataset without the network and verify that nothing was changed.

**13. What would TF-IDF or threshold tuning change?** (Alizhan)
TF-IDF would use all the words of the title and description instead of our hand-made keyword lists, so it could find wording we did not think of. Threshold tuning would move the cut-off on the SVM score. Today the model finds only 23 of the 47 entry-level test postings; a lower threshold would find more of them at the cost of more false alarms.

**14. What is the model actually useful for?** (Alizhan)
It could suggest a level for postings where the employer left the field empty, or flag postings whose stated level does not match the text. With a test precision of 0.742 and recall of 0.489, it is a helper for sorting, not an automatic decision. A job seeker would still read the posting.

**15. Are the posting day and hour useful features?** (Altynay)
Probably not much. The created_at field looks like the time the posting was imported into the board, not when the employer published it. So post_dow and post_hour mostly describe the import schedule. We kept them because they were fixed before modelling, and we list this as a limitation.

**16. Why did you keep tags like "team leader"?** (Alikhan)
They are job-function categories, not the job_types field: only 59 of the 102 "team leader" rows also have "teamleitung" in job_types, and 3 are entry-level. We measured their effect in section 12 by replacing them with "none". Macro-F1 changed only from 0.720 to 0.716, so the model does not depend on them.

**17. Why one fixed split instead of a new split each time?** (Alikhan)
A fixed split, stored in `split.csv`, means the test rows are always the same and are never seen during model choice. It is stratified, so the entry-level share is 0.134 in train and 0.133 in test. The build stops with an error if the data change, so the split is never regenerated silently.

**18. KNN chose k = 1. Is that not overfitting?** (Altynay)
Yes. With k = 1, KNN reproduces the training rows perfectly (train macro-F1 1.000), but its CV macro-F1 is only 0.673. Larger k values lowered both scores, because entry-level rows are rare and most neighbourhoods are dominated by experienced postings. KNN was the weakest of the four models.

**19. How did you choose the hyperparameter grids?** (Altynay)
We used small grids around common values, one loop per family: C for logistic regression and SVM, max_depth for the tree, k for KNN, and class_weight where it applies. Every candidate ran on the same 5 folds. Ties at 3 decimals went to the simpler candidate, for example a smaller C or a larger k.

**20. What does the bootstrap interval tell us?** (Alizhan)
We drew many new test sets of 353 rows from the test rows, with replacement, and computed macro-F1 on each. The middle 95% of these scores goes from 0.695 to 0.835. It shows that with another sample of the same size the score could easily be several points lower or higher. That is why we never quote the test score alone.

## 30-second summary answer

Yes, we can predict it clearly better than chance. On non-IT postings from Arbeitnow, our SVM reaches a macro-F1 of 0.72 in cross-validation and 0.77 on the untouched test set, while the best dummy reaches 0.49. Most of the signal comes from the job title; the description adds a smaller gain, and the result holds, a bit lower at 0.69, for companies the model has never seen. The model still misses about half of the entry-level postings, so it is a sorting helper, not a final decision.

## Speaker summary

| speaker | part | target time | spoken words |
|---|---|---|---|
| Alikhan Serik | question, data, target, scope, leakage, dataset | 3 min 20 s | 422 |
| Altynay Ayazbayeva | features, preprocessing, models, CV, choice, feature groups | 3 min 20 s | 428 |
| Alizhan Toleukhan | test, extra checks, limitations, answer, next steps | 3 min 20 s | 424 |
| **total** | | **10 min** | **1274 (about 9 min 48 s)** |
