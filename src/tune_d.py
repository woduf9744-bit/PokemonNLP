"""Tune only LinearSVC.C for D on the fixed Train/Valid split.

Run from the project root:
    python -m src.tune_d

This script reads ONLY the configured train and valid JSONL files.
It does not open or evaluate test.jsonl.

Fixed experiment settings:
- existing Train/Valid split (766 / 168 examples in the supplied project)
- Pokémon-species group split; overlap is checked
- vocabulary loaded from vocab.json (built from Train only)
- word TF-IDF + character TF-IDF with char 2-3 grams, matching D
- LinearSVC(class_weight='balanced')
- only C is varied: 0.1, 1, 3, 10, 30, 100

Selection priority: validation Macro-F1, then Accuracy, then smaller C.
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
C_CANDIDATES = [0.1, 1.0, 3.0, 10.0, 30.0, 100.0]
CLASS_WEIGHT = "balanced"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read one JSON object per line, with strict text/label/group checks."""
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
            label = row.get("label")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"{path}:{line_no}: text가 비어 있거나 문자열이 아닙니다.")
            if not isinstance(label, str) or label not in LABEL_ORDER:
                raise ValueError(f"{path}:{line_no}: 올바르지 않은 label입니다: {label!r}")
            if "group_id" not in row:
                raise ValueError(f"{path}:{line_no}: group_id가 없습니다.")
            rows.append(row)

    if not rows:
        raise ValueError(f"데이터가 비어 있습니다: {path}")
    return rows


def load_train_vocabulary(path: Path) -> dict[str, int]:
    """Load the existing Train-only vocab.json; do not rebuild from Valid."""
    if not path.is_file():
        raise FileNotFoundError(
            f"단어 사전이 없습니다: {path}\n먼저 python -m src.build_vocab 를 실행하세요."
        )

    vocab_data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(vocab_data, dict):
        raise ValueError("vocab.json은 JSON 객체여야 합니다.")
    if vocab_data.get("<PAD>") != 0 or vocab_data.get("<UNK>") != 1:
        raise ValueError("vocab.json 형식이 예상과 다릅니다. build_vocab 결과를 확인하세요.")

    # Match src/train.py: remove special tokens and create sklearn's zero-based indices.
    words = [token for token, _idx in vocab_data.items() if token not in {"<PAD>", "<UNK>"}]
    return {token: index for index, token in enumerate(words)}


def make_model(vocabulary: dict[str, int], c_value: float, seed: int) -> Pipeline:
    """Build D exactly as before; only LinearSVC.C changes across candidates."""
    word_features = TfidfVectorizer(
        analyzer="word",
        tokenizer=str.split,
        preprocessor=None,
        token_pattern=None,
        lowercase=False,
        vocabulary=vocabulary,
        sublinear_tf=True,
    )

    char_features = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 3),
        lowercase=False,
        sublinear_tf=True,
        min_df=1,
    )

    feature_union = FeatureUnion(
        [
            ("word", word_features),
            ("char", char_features),
        ]
    )

    classifier = LinearSVC(
        C=c_value,
        class_weight=CLASS_WEIGHT,
        max_iter=20000,
        random_state=seed,
    )

    return Pipeline(
        [
            ("features", feature_union),
            ("classifier", classifier),
        ]
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"저장할 CSV 결과가 없습니다: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/config.json"),
        help="프로젝트 설정 파일 경로",
    )
    args = parser.parse_args()

    if not args.config.is_file():
        parser.error(f"설정 파일이 없습니다: {args.config}")

    config = json.loads(args.config.read_text(encoding="utf-8-sig"))

    # IMPORTANT: intentionally read only Train and Valid paths.
    # config['data']['test'] is never accessed and test.jsonl is never opened.
    train_rows = read_jsonl(Path(config["data"]["train"]))
    valid_rows = read_jsonl(Path(config["data"]["valid"]))

    train_groups = {str(row["group_id"]) for row in train_rows}
    valid_groups = {str(row["group_id"]) for row in valid_rows}
    overlap = train_groups & valid_groups
    if overlap:
        raise ValueError(
            "Train/Valid에 동일 포켓몬 group_id가 있습니다: "
            + ", ".join(sorted(overlap)[:10])
        )

    if {row["label"] for row in train_rows} != set(LABEL_ORDER):
        raise ValueError("Train에는 불꽃·물·풀·전기 4개 타입이 모두 있어야 합니다.")

    # Keep the assignment's existing fixed split counts intact.
    if len(train_rows) != 766 or len(valid_rows) != 168:
        raise ValueError(
            "예상한 고정 분할 수와 다릅니다. "
            f"현재 Train={len(train_rows)}, Valid={len(valid_rows)}; "
            "기존 분할 파일이 변경되지 않았는지 확인하세요."
        )

    vocabulary = load_train_vocabulary(Path(config["vocab"]["output"]))
    if not vocabulary:
        raise ValueError("Train에서 구축한 단어 사전에 일반 토큰이 없습니다.")

    x_train = [row["text"] for row in train_rows]
    y_train = [row["label"] for row in train_rows]
    x_valid = [row["text"] for row in valid_rows]
    y_valid = [row["label"] for row in valid_rows]
    seed = int(config.get("seed", 42))

    results_dir = Path(config.get("results_dir", "results"))
    models_dir = Path("models")
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    tuning_rows: list[dict[str, Any]] = []
    candidate_models: dict[float, Pipeline] = {}

    for c_value in C_CANDIDATES:
        model = make_model(vocabulary, c_value, seed)
        # Vectorizers are fitted only on Train inside this Pipeline.
        model.fit(x_train, y_train)
        valid_predictions = model.predict(x_valid).tolist()

        accuracy = float(accuracy_score(y_valid, valid_predictions))
        macro_f1 = float(
            f1_score(
                y_valid,
                valid_predictions,
                labels=LABEL_ORDER,
                average="macro",
                zero_division=0,
            )
        )

        tuning_rows.append(
            {
                "model": "D_word_char_tfidf_linearsvc",
                "C": c_value,
                "class_weight": CLASS_WEIGHT,
                "train_descriptions": len(train_rows),
                "valid_descriptions": len(valid_rows),
                "valid_accuracy": accuracy,
                "valid_macro_f1": macro_f1,
                "selected": False,
            }
        )
        candidate_models[c_value] = model

    # Macro-F1 first, Accuracy second, smaller C third.
    best_row = max(
        tuning_rows,
        key=lambda row: (row["valid_macro_f1"], row["valid_accuracy"], -row["C"]),
    )
    best_c = float(best_row["C"])
    best_row["selected"] = True
    best_model = candidate_models[best_c]

    # Keep the previous D checkpoint intact by saving under a new filename.
    model_path = models_dir / "D_word_char_linearsvc_tuned.joblib"
    joblib.dump(best_model, model_path)

    best_predictions = best_model.predict(x_valid).tolist()
    prediction_rows = [
        {
            "id": row.get("id", ""),
            "group_id": row["group_id"],
            "text": row["text"],
            "true_label": row["label"],
            "D_tuned_prediction": prediction,
        }
        for row, prediction in zip(valid_rows, best_predictions)
    ]

    tuning_csv = results_dir / "d_c_tuning_validation.csv"
    predictions_csv = results_dir / "d_tuned_validation_predictions.csv"
    selection_json = results_dir / "d_c_tuning_selection.json"
    report_json = results_dir / "d_tuned_validation_report.json"

    write_csv(tuning_csv, tuning_rows)
    write_csv(predictions_csv, prediction_rows)

    report = classification_report(
        y_valid,
        best_predictions,
        labels=LABEL_ORDER,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_valid, best_predictions, labels=LABEL_ORDER).tolist()

    selection = {
        "status": "D_C_tuning_validation_completed_test_not_loaded",
        "model": "D_word_char_tfidf_linearsvc",
        "selection_metric": "validation_macro_f1",
        "tie_breakers": ["validation_accuracy", "smaller_C"],
        "C_candidates": C_CANDIDATES,
        "selected_C": best_c,
        "class_weight": CLASS_WEIGHT,
        "selected_valid_accuracy": best_row["valid_accuracy"],
        "selected_valid_macro_f1": best_row["valid_macro_f1"],
        "train_descriptions": len(train_rows),
        "valid_descriptions": len(valid_rows),
        "train_species": len(train_groups),
        "valid_species": len(valid_groups),
        "train_valid_group_overlap": 0,
        "vocabulary_size_excluding_special_tokens": len(vocabulary),
        "features": {
            "word_vocabulary": "existing Train-only vocab.json",
            "word_idf": "fitted on Train only",
            "character_analyzer": "char",
            "character_ngram_range": [2, 3],
            "character_idf": "fitted on Train only",
        },
        "test_used": False,
        "saved_model": str(model_path),
        "saved_tuning_table": str(tuning_csv),
        "saved_validation_predictions": str(predictions_csv),
        "saved_validation_report": str(report_json),
    }

    selection_json.write_text(
        json.dumps(selection, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    report_with_metrics = {
        **selection,
        "label_order": LABEL_ORDER,
        "valid_confusion_matrix": matrix,
        "classification_report": report,
        "candidate_results": tuning_rows,
    }
    report_json.write_text(
        json.dumps(report_with_metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(
        json.dumps(
            {**selection, "candidate_results": tuning_rows},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
