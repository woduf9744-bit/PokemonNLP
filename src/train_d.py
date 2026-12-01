"""Train and validate D: same TF-IDF features as C, LinearSVC classifier.

Run from the project root:
    python -m src.train_d

Only train.jsonl and valid.jsonl are read. test.jsonl is never opened here.
The train/valid split, whitespace vocabulary, word TF-IDF and character
2-3-gram settings are kept fixed. Only the classifier changes from C.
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


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"데이터 파일이 없습니다: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                raise ValueError(f"{path}:{line_no}: 빈 JSONL 줄")
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: JSON 객체가 필요합니다.")
            if not isinstance(row.get("text"), str) or not row["text"].strip():
                raise ValueError(f"{path}:{line_no}: text가 비어 있습니다.")
            if not isinstance(row.get("label"), str):
                raise ValueError(f"{path}:{line_no}: label 문자열이 필요합니다.")
            if "group_id" not in row:
                raise ValueError(f"{path}:{line_no}: group_id가 없습니다.")
            rows.append(row)
    if not rows:
        raise ValueError(f"데이터가 비어 있습니다: {path}")
    return rows


def load_train_vocabulary(path: Path) -> dict[str, int]:
    if not path.is_file():
        raise FileNotFoundError(
            f"단어 사전이 없습니다: {path}\n먼저 python -m src.build_vocab 를 실행하세요."
        )
    vocab = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(vocab, dict) or vocab.get("<PAD>") != 0 or vocab.get("<UNK>") != 1:
        raise ValueError("vocab.json 형식이 올바르지 않습니다. build_vocab를 다시 실행하세요.")
    real_tokens = [token for token in vocab if token not in {"<PAD>", "<UNK>"}]
    # sklearn's fixed vocabulary uses indices starting at zero.
    return {token: index for index, token in enumerate(real_tokens)}


def make_word_vectorizer(vocabulary: dict[str, int]) -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer="word",
        tokenizer=str.split,
        preprocessor=None,
        token_pattern=None,
        lowercase=False,
        vocabulary=vocabulary,
        sublinear_tf=True,
    )


def calculate_metrics(y_true: list[str], y_pred: list[str]) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=LABEL_ORDER, average="macro", zero_division=0)
        ),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/config.json"))
    args = parser.parse_args()

    if not args.config.is_file():
        parser.error(f"설정 파일이 없습니다: {args.config}")

    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    train_rows = read_jsonl(Path(config["data"]["train"]))
    valid_rows = read_jsonl(Path(config["data"]["valid"]))

    # Check split integrity at the Pokémon-species level.
    train_groups = {str(row["group_id"]) for row in train_rows}
    valid_groups = {str(row["group_id"]) for row in valid_rows}
    overlap = train_groups & valid_groups
    if overlap:
        raise ValueError(f"Train/Valid에 중복 group_id가 있습니다: {sorted(overlap)[:10]}")

    train_labels = {row["label"] for row in train_rows}
    valid_labels = {row["label"] for row in valid_rows}
    if train_labels != set(LABEL_ORDER):
        raise ValueError(f"Train 타입 구성이 올바르지 않습니다: {sorted(train_labels)}")
    if not valid_labels.issubset(set(LABEL_ORDER)):
        raise ValueError(f"Valid에 알 수 없는 타입이 있습니다: {sorted(valid_labels)}")

    vocab_path = Path(config["vocab"]["output"])
    vocabulary = load_train_vocabulary(vocab_path)
    if not vocabulary:
        raise ValueError("학습 데이터에서 만든 단어 사전이 비어 있습니다.")

    results_dir = Path(config.get("results_dir", "results"))
    best_params_path = results_dir / "best_params.json"
    if not best_params_path.is_file():
        raise FileNotFoundError(
            f"기존 C 모델 설정이 없습니다: {best_params_path}\n"
            "먼저 python -m src.train 을 실행하세요."
        )
    best_params = json.loads(best_params_path.read_text(encoding="utf-8-sig"))
    selected_c = best_params.get("models", {}).get("C")
    if not isinstance(selected_c, dict) or "C" not in selected_c:
        raise ValueError("best_params.json에서 models.C 설정을 찾지 못했습니다.")

    c_value = float(selected_c["C"])
    class_weight = selected_c.get("class_weight")
    if class_weight == "none":
        class_weight = None
    if class_weight not in (None, "balanced"):
        raise ValueError(f"지원하지 않는 class_weight 값입니다: {class_weight}")

    # Match C's features exactly. Only the classifier is changed.
    word_features = make_word_vectorizer(vocabulary)
    char_features = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 3),
        lowercase=False,
        sublinear_tf=True,
        min_df=1,
    )
    combined_features = FeatureUnion([
        ("word", word_features),
        ("char", char_features),
    ])
    classifier = LinearSVC(
        C=c_value,
        class_weight=class_weight,
        max_iter=20000,
        random_state=int(config.get("seed", 42)),
    )
    model = Pipeline([
        ("features", combined_features),
        ("classifier", classifier),
    ])

    x_train = [row["text"] for row in train_rows]
    y_train = [row["label"] for row in train_rows]
    x_valid = [row["text"] for row in valid_rows]
    y_valid = [row["label"] for row in valid_rows]

    model.fit(x_train, y_train)
    valid_predictions = model.predict(x_valid).tolist()
    scores = calculate_metrics(y_valid, valid_predictions)
    report = classification_report(
        y_valid, valid_predictions, labels=LABEL_ORDER,
        output_dict=True, zero_division=0,
    )
    matrix = confusion_matrix(y_valid, valid_predictions, labels=LABEL_ORDER).tolist()

    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "D_word_char_linearsvc.joblib"
    joblib.dump(model, model_path)

    prediction_rows = []
    for row, predicted in zip(valid_rows, valid_predictions):
        prediction_rows.append({
            "id": row.get("id", ""),
            "group_id": row.get("group_id", ""),
            "text": row["text"],
            "true_label": row["label"],
            "D_prediction": predicted,
        })
    predictions_path = results_dir / "d_validation_predictions.csv"
    write_csv(predictions_path, prediction_rows)

    output = {
        "status": "D_validation_completed_test_not_loaded",
        "model": "D_word_char_tfidf_linearsvc",
        "train_descriptions": len(train_rows),
        "valid_descriptions": len(valid_rows),
        "train_species": len(train_groups),
        "valid_species": len(valid_groups),
        "test_used": False,
        "feature_extractor": "same_word_and_char_2_3gram_as_C",
        "classifier": "LinearSVC",
        "C_reused_from_C_selection": c_value,
        "class_weight_reused_from_C_selection": class_weight or "none",
        "valid_accuracy": scores["accuracy"],
        "valid_macro_f1": scores["macro_f1"],
        "label_order": LABEL_ORDER,
        "valid_confusion_matrix": matrix,
        "classification_report": report,
        "saved_model": str(model_path),
        "saved_predictions": str(predictions_path),
    }
    report_path = results_dir / "d_validation_report.json"
    report_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
