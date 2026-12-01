"""Compare only character TF-IDF analyzer='char' vs 'char_wb' for tuned D.

Run from the PokemonNLP_Start project root:
    python -m src.tune_d_char_analyzer

This script reads Train and Valid only. It deliberately never reads Test.
All other D1 settings remain fixed to the best validation configuration:
- train-only word vocabulary from vocab.json
- word TF-IDF IDF fitted on Train only
- character ngram_range=(2, 2), min_df=2, IDF fitted on Train only
- FeatureUnion weights: word=1.0, character=1.25
- LinearSVC(C=1.0, class_weight='balanced')
Only changed factor: character TfidfVectorizer analyzer ('char' vs 'char_wb').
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
ANALYZER_CANDIDATES = ["char", "char_wb"]
FIXED_CHAR_NGRAM_RANGE = (2, 2)
FIXED_CHAR_MIN_DF = 2
FIXED_CHAR_WEIGHT = 1.25
FIXED_WORD_WEIGHT = 1.0
FIXED_C = 1.0
FIXED_CLASS_WEIGHT = "balanced"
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


def make_model(vocabulary: dict[str, int], analyzer: str, seed: int) -> Pipeline:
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
        analyzer=analyzer,
        ngram_range=FIXED_CHAR_NGRAM_RANGE,
        lowercase=False,
        sublinear_tf=True,
        min_df=FIXED_CHAR_MIN_DF,
    )
    features = FeatureUnion(
        [("word", word), ("char", char)],
        transformer_weights={"word": FIXED_WORD_WEIGHT, "char": FIXED_CHAR_WEIGHT},
    )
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
    # Deliberately read only Train and Valid. Do not access the Test path.
    train_rows = read_jsonl(Path(config["data"]["train"]))
    valid_rows = read_jsonl(Path(config["data"]["valid"]))

    if len(train_rows) != EXPECTED_TRAIN or len(valid_rows) != EXPECTED_VALID:
        raise ValueError(
            f"고정 분할 수가 예상과 다릅니다: Train={len(train_rows)}, Valid={len(valid_rows)} "
            f"(예상 {EXPECTED_TRAIN}/{EXPECTED_VALID})"
        )
    train_groups = {str(row["group_id"]) for row in train_rows}
    valid_groups = {str(row["group_id"]) for row in valid_rows}
    overlap = train_groups & valid_groups
    if overlap:
        raise ValueError(f"Train/Valid에 동일 포켓몬 종이 있습니다: {sorted(overlap)[:10]}")
    if len(train_groups) != EXPECTED_TRAIN_SPECIES or len(valid_groups) != EXPECTED_VALID_SPECIES:
        raise ValueError(
            f"포켓몬 종 수가 예상과 다릅니다: Train={len(train_groups)}, Valid={len(valid_groups)}"
        )
    if {row["label"] for row in train_rows} != set(LABEL_ORDER):
        raise ValueError("Train에 4개 타입이 모두 포함되어 있지 않습니다.")

    vocab_path = Path(config["vocab"]["output"])
    vocabulary = load_train_vocabulary(vocab_path)
    if len(vocabulary) != EXPECTED_VOCAB_SIZE:
        raise ValueError(
            f"Train 전용 어휘 크기가 예상과 다릅니다: {len(vocabulary)} (예상 {EXPECTED_VOCAB_SIZE})"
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

    rows: list[dict[str, Any]] = []
    fitted: dict[str, Pipeline] = {}
    pred_by_analyzer: dict[str, list[str]] = {}
    for analyzer in ANALYZER_CANDIDATES:
        model = make_model(vocabulary, analyzer, seed)
        model.fit(x_train, y_train)  # Word and character IDF are fitted on Train only.
        preds = model.predict(x_valid).tolist()
        accuracy = float(accuracy_score(y_valid, preds))
        macro_f1 = float(f1_score(y_valid, preds, labels=LABEL_ORDER, average="macro", zero_division=0))
        rows.append({
            "model": "D1_word_char_linearsvc_char2gram_min_df2_weight1.25",
            "character_analyzer": analyzer,
            "character_ngram_range": "2-2",
            "character_min_df": FIXED_CHAR_MIN_DF,
            "word_feature_weight": FIXED_WORD_WEIGHT,
            "character_feature_weight": FIXED_CHAR_WEIGHT,
            "C": FIXED_C,
            "class_weight": FIXED_CLASS_WEIGHT,
            "train_descriptions": len(train_rows),
            "valid_descriptions": len(valid_rows),
            "valid_accuracy": accuracy,
            "valid_macro_f1": macro_f1,
            "is_existing_char_baseline": analyzer == "char",
            "selected": False,
        })
        fitted[analyzer] = model
        pred_by_analyzer[analyzer] = preds

    # Prefer the existing analyzer on an exact metric tie, preserving the simpler established setup.
    best = max(rows, key=lambda row: (
        row["valid_macro_f1"], row["valid_accuracy"], row["is_existing_char_baseline"]
    ))
    selected_analyzer = str(best["character_analyzer"])
    best["selected"] = True
    best_model = fitted[selected_analyzer]
    best_predictions = pred_by_analyzer[selected_analyzer]

    model_path = models_dir / "D_word_char_linearsvc_char_analyzer_tuned.joblib"
    table_path = results_dir / "d_char_analyzer_tuning_validation.csv"
    selection_path = results_dir / "d_char_analyzer_tuning_selection.json"
    predictions_path = results_dir / "d_char_analyzer_validation_predictions.csv"
    report_path = results_dir / "d_char_analyzer_validation_report.json"

    joblib.dump(best_model, model_path)
    write_csv(table_path, rows)
    prediction_rows = [{
        "id": row.get("id", ""),
        "group_id": row["group_id"],
        "text": row["text"],
        "true_label": row["label"],
        "D_analyzer_prediction": pred,
    } for row, pred in zip(valid_rows, best_predictions)]
    write_csv(predictions_path, prediction_rows)

    report = classification_report(
        y_valid, best_predictions, labels=LABEL_ORDER, output_dict=True, zero_division=0
    )
    matrix = confusion_matrix(y_valid, best_predictions, labels=LABEL_ORDER).tolist()
    selection = {
        "status": "D_character_analyzer_tuning_validation_completed_test_not_loaded",
        "selection_metric": "validation_macro_f1",
        "tie_breakers": ["validation_accuracy", "keep_existing_char_on_exact_tie"],
        "changed_factor_only": "character_tfidf_analyzer",
        "candidate_analyzers": ANALYZER_CANDIDATES,
        "fixed_character_ngram_range": list(FIXED_CHAR_NGRAM_RANGE),
        "fixed_character_min_df": FIXED_CHAR_MIN_DF,
        "fixed_word_feature_weight": FIXED_WORD_WEIGHT,
        "fixed_character_feature_weight": FIXED_CHAR_WEIGHT,
        "fixed_C": FIXED_C,
        "fixed_class_weight": FIXED_CLASS_WEIGHT,
        "selected_analyzer": selected_analyzer,
        "selected_valid_accuracy": best["valid_accuracy"],
        "selected_valid_macro_f1": best["valid_macro_f1"],
        "train_descriptions": len(train_rows),
        "valid_descriptions": len(valid_rows),
        "train_species": len(train_groups),
        "valid_species": len(valid_groups),
        "train_valid_group_overlap": len(overlap),
        "train_only_vocab_size_excluding_special_tokens": len(vocabulary),
        "word_idf_fit_split": "train_only",
        "character_idf_fit_split": "train_only",
        "test_used": False,
        "confusion_matrix_label_order": LABEL_ORDER,
        "valid_confusion_matrix": matrix,
        "saved_model": str(model_path),
        "saved_tuning_table": str(table_path),
        "saved_validation_predictions": str(predictions_path),
        "saved_validation_report": str(report_path),
        "candidate_results": rows,
    }
    selection_path.write_text(json.dumps(selection, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report_payload = {
        "selection_metric": "validation_macro_f1",
        "selected_analyzer": selected_analyzer,
        "accuracy": float(accuracy_score(y_valid, best_predictions)),
        "macro_f1": float(f1_score(y_valid, best_predictions, labels=LABEL_ORDER, average="macro", zero_division=0)),
        "label_order": LABEL_ORDER,
        "confusion_matrix": matrix,
        "classification_report": report,
    }
    report_path.write_text(json.dumps(report_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(selection, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
