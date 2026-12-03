# Model artifacts

`python -m src.train` creates the B Logistic Regression model and keeps the former Word+Character Logistic Regression model as `C_word_char_logistic_experiment.joblib` for experiment history. `python -m src.train_c` creates the official C model, `C_word_char_linearsvc.joblib`, selected using Train/Validation only. Model binaries are excluded from Git; regenerate them by running the commands in the root README. `A_baseline.json` stores the majority-class baseline label.
