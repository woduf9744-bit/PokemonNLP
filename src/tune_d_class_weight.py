"""Tune only class-weight strength for the selected D1 LinearSVC model.

Run from the PokemonNLP_Start project root:
    python -m src.tune_d_class_weight

This script reads only the fixed Train and Valid files. It never opens Test.
It keeps the D1 feature representation and all other model settings unchanged.
Only the class-weight strength beta is varied:
    beta=0.0: no class weighting
    beta=0.5: softened inverse-frequency weighting
    beta=1.0: standard balanced class weighting

For beta=1.0, the computed class weights equal sklearn's "balanced" weights.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

LABEL_ORDER = ["불꽃", "물", "풀", "전기"]
BETA_CANDIDATES = [0.0, 0.5, 1.0]
FIXED_C = 1.0
FIXED_WORD_WEIGHT = 1.0
FIXED_CHAR_WEIGHT = 1.25
FIXED_CHAR_ANALYZER = "char"
FIXED_CHAR_NGRAM_RANGE = (2, 2)
FIXED_CHAR_MIN_DF = 2
EXPECTED_TRAIN = 766
EXPECTED_VALID = 168
EXPECTED_TRAIN_SPECIES = 120
EXPECTED_VALID_SPECIES = 26
EXPECTED_VOCAB_SIZE = 1495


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
            if not isinstance(row.get("text"), str) or not row["text"].strip():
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
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict) or raw.get("<PAD>") != 0 or raw.get("<UNK>") != 1:
        raise ValueError("vocab.json의 <PAD>/<UNK> 구조가 올바르지 않습니다.")
    tokens = [token for token in raw if token not in {"<PAD>", "<UNK>"}]
    return {token: index for index, token in enumerate(tokens)}


def make_class_weights(y_train: list[str], beta: float) -> dict[str, float]:
    """Inverse-frequency weights with a tunable exponent, normalized by row mean."""
    counts = {label: y_train.count(label) for label in LABEL_ORDER}
    n = len(y_train)
    k = len(LABEL_ORDER)
    raw = {label: (n / (k * counts[label])) ** beta for label in LABEL_ORDER}
    # Normalize so the average weight over training examples is exactly 1.
    row_mean = sum(counts[label] * raw[label] for label in LABEL_ORDER) / n
    if row_mean <= 0:
        raise ValueError("클래스 가중치 정규화 값이 올바르지 않습니다.")
    return {label: value / row_mean for label, value in raw.items()}


def make_model(
    vocabulary: dict[str, int], class_weights: dict[str, float], seed: int
) -> Pipeline:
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
    features = FeatureUnion(
        [("word", word), ("char", char)],
        transformer_weights={
            "word": FIXED_WORD_WEIGHT,
            "char": FIXED_CHAR_WEIGHT,
        },
    )
    classifier = LinearSVC(
        C=FIXED_C,
        class_weight=class_weights,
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
    # Deliberately read only Train and Valid. Do not access config['data']['test'].
    train_rows = read_jsonl(Path(config["data"]["train"]))
    valid_rows = read_jsonl(Path(config["data"]["valid"]))

    if len(train_rows) != EXPECTED_TRAIN or len(valid_rows) != EXPECTED_VALID:
        raise ValueError(
            f"고정 분할 수가 다릅니다: Train={len(train_rows)}, Valid={len(valid_rows)} "
            f"(예상 {EXPECTED_TRAIN}/{EXPECTED_VALID})"
        )

    train_groups = {str(row["group_id"]) for row in train_rows}
    valid_groups = {str(row["group_id"]) for row in valid_rows}
    if train_groups & valid_groups:
        raise ValueError("Train/Valid에 동일 포켓몬 종이 포함되어 있습니다.")
    if len(train_groups) != EXPECTED_TRAIN_SPECIES or len(valid_groups) != EXPECTED_VALID_SPECIES:
        raise ValueError(
            f"포켓몬 종 수가 예상과 다릅니다: Train={len(train_groups)}, Valid={len(valid_groups)}"
        )

    y_train = [row["label"] for row in train_rows]
    y_valid = [row["label"] for row in valid_rows]
    if set(y_train) != set(LABEL_ORDER):
        raise ValueError("Train에 4개 타입이 모두 포함되어 있지 않습니다.")

    vocabulary = load_train_vocabulary(Path(config["vocab"]["output"]))
    if len(vocabulary) != EXPECTED_VOCAB_SIZE:
        raise ValueError(
            f"Train 전용 어휘 크기가 예상과 다릅니다: {len(vocabulary)} "
            f"(예상 {EXPECTED_VOCAB_SIZE})"
        )

    x_train = [row["text"] for row in train_rows]
    x_valid = [row["text"] for row in valid_rows]
    seed = int(config.get("seed", 42))

    results_dir = Path(config.get("results_dir", "results"))
    models_dir = Path("models")
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    candidate_rows: list[dict[str, Any]] = []
    fitted_models: dict[float, Pipeline] = {}
    predictions_by_beta: dict[float, list[str]] = {}
    weights_by_beta: dict[float, dict[str, float]] = {}

    for beta in BETA_CANDIDATES:
        class_weights = make_class_weights(y_train, beta)
        model = make_model(vocabulary, class_weights, seed)
        model.fit(x_train, y_train)  # Word and character IDF are fitted on Train only.
        predictions = model.predict(x_valid).tolist()
        accuracy = float(accuracy_score(y_valid, predictions))
        macro_f1 = float(
            f1_score(y_valid, predictions, labels=LABEL_ORDER, average="macro", zero_division=0)
        )
        candidate_rows.append({
            "experiment": "D1_class_weight_strength",
            "class_weight_beta": beta,
            "class_weight_rule": "(N / (K * class_count)) ** beta, normalized_row_mean_1",
            "class_weights": json.dumps(class_weights, ensure_ascii=False, sort_keys=True),
            "C": FIXED_C,
            "word_feature_weight": FIXED_WORD_WEIGHT,
            "character_feature_weight": FIXED_CHAR_WEIGHT,
            "character_analyzer": FIXED_CHAR_ANALYZER,
            "character_ngram_range": "2-2",
            "character_min_df": FIXED_CHAR_MIN_DF,
            "train_descriptions": len(train_rows),
            "valid_descriptions": len(valid_rows),
            "valid_accuracy": accuracy,
            "valid_macro_f1": macro_f1,
            "is_standard_balanced": beta == 1.0,
            "selected": False,
        })
        fitted_models[beta] = model
        predictions_by_beta[beta] = predictions
        weights_by_beta[beta] = class_weights

    best_row = max(
        candidate_rows,
        key=lambda row: (
            row["valid_macro_f1"],
            row["valid_accuracy"],
            row["is_standard_balanced"],
            -row["class_weight_beta"],
        ),
    )
    best_beta = float(best_row["class_weight_beta"])
    best_row["selected"] = True
    best_model = fitted_models[best_beta]
    best_predictions = predictions_by_beta[best_beta]

    model_path = models_dir / "D_word_char_linearsvc_class_weight_tuned.joblib"
    table_path = results_dir / "d_class_weight_tuning_validation.csv"
    selection_path = results_dir / "d_class_weight_tuning_selection.json"
    predictions_path = results_dir / "d_class_weight_validation_predictions.csv"
    report_path = results_dir / "d_class_weight_validation_report.json"

    joblib.dump(best_model, model_path)
    write_csv(table_path, candidate_rows)
    prediction_rows = [{
        "id": row.get("id", ""),
        "group_id": row["group_id"],
        "text": row["text"],
        "true_label": row["label"],
        "D_class_weight_prediction": prediction,
    } for row, prediction in zip(valid_rows, best_predictions)]
    write_csv(predictions_path, prediction_rows)

    report = classification_report(
        y_valid, best_predictions, labels=LABEL_ORDER, output_dict=True, zero_division=0
    )
    matrix = confusion_matrix(y_valid, best_predictions, labels=LABEL_ORDER).tolist()
    selected_class_weights = weights_by_beta[best_beta]
    selection = {
        "status": "D_class_weight_strength_tuning_validation_completed_test_not_loaded",
        "selection_metric": "validation_macro_f1",
        "tie_breakers": [
            "validation_accuracy",
            "prefer_standard_balanced_on_exact_tie",
            "smaller_beta",
        ],
        "changed_factor_only": "LinearSVC_class_weight_strength",
        "candidate_beta": BETA_CANDIDATES,
        "class_weight_formula": "(N / (K * class_count)) ** beta, normalized_row_mean_1",
        "selected_beta": best_beta,
        "selected_class_weights": selected_class_weights,
        "selected_valid_accuracy": best_row["valid_accuracy"],
        "selected_valid_macro_f1": best_row["valid_macro_f1"],
        "fixed_classifier": "LinearSVC",
        "fixed_C": FIXED_C,
        "fixed_word_feature_weight": FIXED_WORD_WEIGHT,
        "fixed_character_feature_weight": FIXED_CHAR_WEIGHT,
        "fixed_character_analyzer": FIXED_CHAR_ANALYZER,
        "fixed_character_ngram_range": list(FIXED_CHAR_NGRAM_RANGE),
        "fixed_character_min_df": FIXED_CHAR_MIN_DF,
        "train_descriptions": len(train_rows),
        "valid_descriptions": len(valid_rows),
        "train_species": len(train_groups),
        "valid_species": len(valid_groups),
        "train_valid_group_overlap": 0,
        "train_only_vocab_size_excluding_special_tokens": len(vocabulary),
        "word_vocabulary_and_idf_fit_on": "train_only",
        "character_idf_fit_on": "train_only",
        "test_used": False,
        "saved_model": str(model_path),
        "saved_tuning_table": str(table_path),
        "saved_validation_predictions": str(predictions_path),
        "saved_validation_report": str(report_path),
        "candidate_results": candidate_rows,
    }
    selection_path.write_text(
        json.dumps(selection, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    report_obj = {
        **selection,
        "label_order": LABEL_ORDER,
        "valid_confusion_matrix": matrix,
        "classification_report": report,
    }
    report_path.write_text(
        json.dumps(report_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(selection, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
