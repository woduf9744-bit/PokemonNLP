# Model artifacts

## Official submission models

- \`python -m src.train\` creates the official B and C Logistic Regression models.
- B is saved as \`B_word_tfidf.joblib\`.
- Official C is saved as \`C_word_char_tfidf.joblib\`. It uses Word TF-IDF + Character TF-IDF + Logistic Regression.
- The official A/B/C comparison uses the same Logistic Regression classifier for B and C. The C experiment adds character TF-IDF features as the one changed factor.

## Additional D1 experiment

- \`python -m src.tune_d_char_weight\` creates the supplementary D1 LinearSVC model.
- D1 is saved as \`D_word_char_linearsvc_char2_min_df2_weight_tuned.joblib\`.
- \`python -m src.evaluate_d1_test\` evaluates the already-selected D1 model on the fixed Test split.

Model binaries are excluded from Git. Regenerate them with the commands in the root README. \`A_baseline.json\` stores the majority-class baseline label.
