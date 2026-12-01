"""Compare the current best D1 pipeline with one additional word-bigram feature.

Run from the PokemonNLP_Start project root:
    python -m src.tune_d_word_bigram

Only Train and Valid are loaded. Test is intentionally never read.
The baseline uses the current best D1 settings; the candidate adds a word
bigram TF-IDF branch (whitespace tokenization, min_df=2) while keeping all
other settings fixed.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

LABEL_ORDER = ["불꽃", "물", "풀", "전기"]
TRAIN_EXPECTED = 766
VALID_EXPECTED = 168
TRAIN_SPECIES_EXPECTED = 120
VALID_SPECIES_EXPECTED = 26
VOCAB_EXPECTED = 1495

FIXED_C = 1.0
FIXED_CLASS_WEIGHT = "balanced"
FIXED_CHAR_ANALYZER = "char"
FIXED_CHAR_NGRAM_RANGE = (2, 2)
FIXED_CHAR_MIN_DF = 2
FIXED_WORD_WEIGHT = 1.0
FIXED_CHAR_WEIGHT = 1.25
BIGRAM_MIN_DF = 2
BIGRAM_WEIGHT = 1.0


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"데이터 파일이 없습니다: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                raise ValueError(f"{path}:{line_no}: 빈 JSONL 줄이 있습니다.")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: JSON 형식 오류입니다.") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: JSON 객체가 필요합니다.")
            text = row.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"{path}:{line_no}: text가 비어 있습니다.")
            if row.get("label") not in LABEL_ORDER:
                raise ValueError(f"{path}:{line_no}: 올바르지 않은 label입니다.")
            if "group_id" not in row:
                raise ValueError(f"{path}:{line_no}: group_id가 없습니다.")
            rows.append(row)
    if not rows:
        raise ValueError(f"데이터가 비어 있습니다: {path}")
    return rows


def load_train_vocabulary(path: Path) -> dict[str, int]:
    if not path.is_file():
        raise FileNotFoundError(f"단어 사전이 없습니다: {path}")
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or data.get("<PAD>") != 0 or data.get("<UNK>") != 1:
        raise ValueError("vocab.json의 특수 토큰 구조가 예상과 다릅니다.")
    tokens = [token for token in data if token not in {"<PAD>", "<UNK>"}]
    return {token: index for index, token in enumerate(tokens)}


def make_model(vocabulary: dict[str, int], use_bigram: bool, seed: int) -> Pipeline:
    word = TfidfVectorizer(
        analyzer="word",
        tokenizer=str.split,
        preprocessor=None,
        token_pattern=None,
        lowercase=False,
        vocabulary=vocabulary,
        sublinear_tf=True,
    )
    char = TfidfVectorizer(
        analyzer=FIXED_CHAR_ANALYZER,
        ngram_range=FIXED_CHAR_NGRAM_RANGE,
        lowercase=False,
        sublinear_tf=True,
        min_df=FIXED_CHAR_MIN_DF,
    )
    transformers: list[tuple[str, Any]] = [("word", word)]
    weights: dict[str, float] = {
        "word": FIXED_WORD_WEIGHT,
        "char": FIXED_CHAR_WEIGHT,
    }
    if use_bigram:
        bigram = TfidfVectorizer(
            analyzer="word",
            tokenizer=str.split,
            preprocessor=None,
            token_pattern=None,
            lowercase=False,
            ngram_range=(2, 2),
            min_df=BIGRAM_MIN_DF,
            sublinear_tf=True,
        )
        transformers.append(("word_bigram", bigram))
        weights["word_bigram"] = BIGRAM_WEIGHT
    transformers.append(("char", char))
    features = FeatureUnion(transformers, transformer_weights=weights)
    classifier = LinearSVC(
        C=FIXED_C,
        class_weight=FIXED_CLASS_WEIGHT,
        max_iter=20000,
        random_state=seed,
    )
    return Pipeline([("features", features), ("classifier", classifier)])


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"저장할 데이터가 없습니다: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/config.json"))
    args = parser.parse_args()
    if not args.config.is_file():
        raise FileNotFoundError(f"설정 파일이 없습니다: {args.config}")
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))

    # Deliberately load only Train and Valid. There is no Test-path access here.
    train_rows = read_jsonl(Path(config["data"]["train"]))
    valid_rows = read_jsonl(Path(config["data"]["valid"]))

    if len(train_rows) != TRAIN_EXPECTED or len(valid_rows) != VALID_EXPECTED:
        raise ValueError(
            f"고정 분할 수가 예상과 다릅니다: Train={len(train_rows)}, Valid={len(valid_rows)} "
            f"(예상 {TRAIN_EXPECTED}/{VALID_EXPECTED})"
        )
    train_groups = {str(row["group_id"]) for row in train_rows}
    valid_groups = {str(row["group_id"]) for row in valid_rows}
    overlap = train_groups & valid_groups
    if overlap:
        raise ValueError(f"Train/Valid에 동일 포켓몬 종이 있습니다: {sorted(overlap)[:10]}")
    if len(train_groups) != TRAIN_SPECIES_EXPECTED or len(valid_groups) != VALID_SPECIES_EXPECTED:
        raise ValueError(
            f"포켓몬 종 수가 예상과 다릅니다: Train={len(train_groups)}, Valid={len(valid_groups)}"
        )
    if {row["label"] for row in train_rows} != set(LABEL_ORDER):
        raise ValueError("Train에 4개 타입이 모두 포함되어 있지 않습니다.")

    vocabulary = load_train_vocabulary(Path(config["vocab"]["output"]))
    if len(vocabulary) != VOCAB_EXPECTED:
        raise ValueError(
            f"Train 전용 어휘 크기가 예상과 다릅니다: {len(vocabulary)} (예상 {VOCAB_EXPECTED})"
        )

    x_train = [row["text"] for row in train_rows]
    y_train = [row["label"] for row in train_rows]
    x_valid = [row["text"] for row in valid_rows]
    y_valid = [row["label"] for row in valid_rows]
    seed = int(config.get("seed", 42))

    results_dir = Path(config.get("results_dir", "results"))
    models_dir = Path("models")
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    experiments = [("D1_baseline_no_word_bigram", False), ("D2_plus_word_bigram", True)]
    rows: list[dict[str, Any]] = []
    fitted: dict[str, Pipeline] = {}
    predictions: dict[str, list[str]] = {}

    for name, use_bigram in experiments:
        model = make_model(vocabulary, use_bigram, seed)
        model.fit(x_train, y_train)  # All TF-IDF vocabularies/IDF are fitted on Train only.
        pred = model.predict(x_valid).tolist()
        acc = float(accuracy_score(y_valid, pred))
        macro = float(f1_score(y_valid, pred, labels=LABEL_ORDER, average="macro", zero_division=0))
        rows.append({
            "experiment": name,
            "word_bigram_added": use_bigram,
            "word_bigram_ngram_range": "2-2" if use_bigram else "not_used",
            "word_bigram_min_df": BIGRAM_MIN_DF if use_bigram else "not_used",
            "word_bigram_weight": BIGRAM_WEIGHT if use_bigram else "not_used",
            "word_weight": FIXED_WORD_WEIGHT,
            "character_analyzer": FIXED_CHAR_ANALYZER,
            "character_ngram_range": "2-2",
            "character_min_df": FIXED_CHAR_MIN_DF,
            "character_weight": FIXED_CHAR_WEIGHT,
            "classifier": "LinearSVC",
            "C": FIXED_C,
            "class_weight": FIXED_CLASS_WEIGHT,
            "train_descriptions": len(train_rows),
            "valid_descriptions": len(valid_rows),
            "valid_accuracy": acc,
            "valid_macro_f1": macro,
            "selected": False,
        })
        fitted[name] = model
        predictions[name] = pred

    # Highest Macro-F1 wins; then Accuracy. Preserve the simpler D1 on an exact tie.
    best = max(rows, key=lambda r: (r["valid_macro_f1"], r["valid_accuracy"], not r["word_bigram_added"]))
    best_name = str(best["experiment"])
    best["selected"] = True
    best_predictions = predictions[best_name]
    best_model = fitted[best_name]

    model_path = models_dir / "D_word_char_linearsvc_word_bigram_experiment.joblib"
    table_path = results_dir / "d_word_bigram_tuning_validation.csv"
    selection_path = results_dir / "d_word_bigram_tuning_selection.json"
    predictions_path = results_dir / "d_word_bigram_validation_predictions.csv"
    report_path = results_dir / "d_word_bigram_validation_report.json"

    joblib.dump(best_model, model_path)
    write_csv(table_path, rows)
    pred_rows = [{
        "id": row.get("id", ""),
        "group_id": row["group_id"],
        "text": row["text"],
        "true_label": row["label"],
        "D_word_bigram_prediction": pred,
    } for row, pred in zip(valid_rows, best_predictions)]
    write_csv(predictions_path, pred_rows)

    report = classification_report(y_valid, best_predictions, labels=LABEL_ORDER, output_dict=True, zero_division=0)
    matrix = confusion_matrix(y_valid, best_predictions, labels=LABEL_ORDER).tolist()
    selection = {
        "status": "D_word_bigram_validation_completed_test_not_loaded",
        "selection_metric": "validation_macro_f1",
        "tie_breakers": ["validation_accuracy", "prefer_simpler_no_bigram_on_exact_tie"],
        "changed_factor_only": "addition_of_word_bigram_tfidf_branch",
        "experiments": [r["experiment"] for r in rows],
        "selected_experiment": best_name,
        "selected_valid_accuracy": best["valid_accuracy"],
        "selected_valid_macro_f1": best["valid_macro_f1"],
        "fixed_train_descriptions": len(train_rows),
        "fixed_valid_descriptions": len(valid_rows),
        "train_species": len(train_groups),
        "valid_species": len(valid_groups),
        "train_valid_group_overlap": len(overlap),
        "train_only_vocabulary_size_excluding_special_tokens": len(vocabulary),
        "word_idf_fit_split": "train_only",
        "character_idf_fit_split": "train_only",
        "bigram_idf_fit_split": "train_only_if_branch_enabled",
        "fixed_word_weight": FIXED_WORD_WEIGHT,
        "fixed_character_analyzer": FIXED_CHAR_ANALYZER,
        "fixed_character_ngram_range": list(FIXED_CHAR_NGRAM_RANGE),
        "fixed_character_min_df": FIXED_CHAR_MIN_DF,
        "fixed_character_weight": FIXED_CHAR_WEIGHT,
        "fixed_classifier": "LinearSVC",
        "fixed_C": FIXED_C,
        "fixed_class_weight": FIXED_CLASS_WEIGHT,
        "test_used": False,
        "label_order": LABEL_ORDER,
        "valid_confusion_matrix": matrix,
        "saved_model": str(model_path),
        "saved_tuning_table": str(table_path),
        "saved_validation_predictions": str(predictions_path),
        "saved_validation_report": str(report_path),
        "candidate_results": rows,
    }
    selection_path.write_text(json.dumps(selection, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(selection, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
