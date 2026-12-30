CyberGuard AI - Source-Backed TRAC-1 Package
=============================================

What this version implements
----------------------------
1. The classifier is TF-IDF word unigrams/bigrams plus Logistic Regression.
2. The training source is the official 12,000-row TRAC-1 English Facebook
   training corpus. NAG is mapped to class 0; CAG and OAG are combined as
   class 1.
3. The cyberbullying probability threshold is exactly 0.50:
   - probability >= 0.50: Cyberbullying
   - probability < 0.50: Non-Cyberbullying
4. Severity is NOT created from new probability bands. For positive results:
   - Sexual or Appearance category: High
   - Political or Racial category: Medium
   - Intelligence category: Low
5. A positive result that does not match one of those five source categories
   is shown honestly as Unmapped Category. It is not assigned an invented
   High/Medium/Low rule.
6. A negative result uses Non-Cyberbullying as both its classification and
   displayed severity; Non-Cyberbullying is not called Low.

Sources used by the implementation
----------------------------------
- Dataset: TRAC-1 official repository
  https://github.com/kmi-linguistics/trac-1
- Binary 0.50 threshold: Ho et al. (2020), Detecting Cyberbullying
  "Hotspots" on Twitter
  https://doi.org/10.1016/j.fsidi.2020.300906
- Severity mapping: Talpur and O'Sullivan (2020), Cyberbullying Severity
  Detection: A Machine Learning Approach
  https://doi.org/10.1371/journal.pone.0240924
- Category-labelled terms: Rezvan et al. harassment lexicon
  https://github.com/Mrezvan94/Harassment-Corpus
- Four supplemental source examples (fat, ugly, dumb, stupid) are narrowly
  documented in app/classification_rules.py from Rezvan et al. and Wan Ali
  et al. (2021). Unknown terms stay Unmapped Category.

Dataset and generated keyword database
--------------------------------------
- Training corpus:
  data/social_media_cyberbullying/agr_en_train.csv
- Category lexicon:
  data/social_media_cyberbullying/harassment_lexicon_rezvan.csv
- Generated lecturer-requested keyword database:
  data/social_media_cyberbullying/model_keyword_database.csv

The keyword database is generated during training. It contains the 15
single-word features with the strongest positive Logistic Regression
coefficients and the 15 with the strongest negative coefficients. It records
the coefficient, predicted-side classification, source category where a
lexicon match exists, severity, and category source.

The older Twitter/X and Facebook-style CSV files remain in the uploaded
project only as legacy files. app/train_model.py does not read them.

How a pasted sentence is analysed
---------------------------------
Example input:
  She looks fat and ugly.

1. The whole sentence is transformed using the fitted TF-IDF vectorizer.
2. Logistic Regression returns the probability of class 1.
3. Ho's 0.50 rule decides Cyberbullying or Non-Cyberbullying.
4. The source lexicon checks whole terms in the sentence. Here, fat and ugly
   map to Appearance.
5. If the probability is at least 0.50, Appearance produces High according to
   Talpur and O'Sullivan. If the probability is below 0.50, the result remains
   Non-Cyberbullying even when a category term appears.

This design lets a trained feature contribute to the Logistic Regression
probability, while still displaying the source-backed keyword/category match.
A word match alone does not override a probability below 0.50.

Training and running
--------------------
1. Open a terminal in the CyberGuard-AI folder.
2. Install requirements:
     pip install -r requirements.txt
3. Train and generate the keyword database:
     python app/train_model.py
4. Run checks:
     python tests/run_regression.py
5. Start the dashboard:
     streamlit run app/app.py

Training/evaluation method
--------------------------
- The official TRAC-1 English training corpus is cleaned and exact cleaned
  duplicates are removed.
- A reproducible stratified 80/20 internal holdout (random state 42) is used
  for benchmark metrics and the evaluation images.
- The deployment model is then refitted on all cleaned, deduplicated TRAC-1
  training rows.
- Exact counts and benchmark results are saved to
  models/model_metrics.json.

Database changes
----------------
Detection and reported-case records now store:
- Classification
- Cyberbullying Probability
- Source Category
- Matched Keywords
- Risk/Severity

Existing SQLite databases are migrated safely by adding the new columns with
defaults. Existing historical predictions are not deleted or silently
rewritten. Clear old test rows manually from the administrator dashboard if a
report should contain only results from the new model.

Important academic limitation
-----------------------------
TRAC-1 is an aggression corpus, not a complete ground-truth cyberbullying
corpus. This project treats CAG/OAG as a cyberbullying-content proxy. A single
message classifier cannot by itself prove repetition, intent, power imbalance,
the age of the writer/target, or actual harm. State this limitation in the
methodology, evaluation, discussion and viva.

Security note
-------------
The real .streamlit/secrets.toml file is private and is excluded from the
returned package. Use .streamlit/secrets.toml.example to configure SMTP.
