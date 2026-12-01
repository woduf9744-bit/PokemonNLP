"""Build a train-only vocabulary. No third-party packages are required."""

import argparse
from collections import Counter
import json
from pathlib import Path

from .tokenization import encode, tokenize


def read_texts(path: Path):
    """Reject incomplete preprocessing rather than silently changing split counts."""
    with path.open(encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                raise ValueError(f"{path}:{line_number}: empty JSONL line")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from error
            if not isinstance(row, dict) or not isinstance(row.get("text"), str):
                raise ValueError(f"{path}:{line_number}: string field 'text' required")
            if not tokenize(row["text"]):
                raise ValueError(f"{path}:{line_number}: remove empty text in preprocessing")
            yield row["text"]


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def build(config: dict) -> dict:
    settings = config["vocab"]
    if settings["tokenizer"] != "whitespace":
        raise ValueError("Only whitespace is implemented; update tokenization.py first")
    min_freq = settings["min_freq"]
    max_size = settings["max_size"]
    if type(min_freq) is not int or min_freq < 1:
        raise ValueError("min_freq must be a positive integer")
    if max_size is not None and (type(max_size) is not int or max_size < 2):
        raise ValueError("max_size must be null or an integer >= 2 (including special tokens)")

    train_path = Path(config["data"]["train"])
    valid_path = Path(config["data"]["valid"])
    if train_path.resolve() == valid_path.resolve():
        raise ValueError("train and valid must be different files")
    output_path = Path(settings["output"])
    results_path = Path(config["results_dir"])
    outputs = [output_path, results_path / "vocab_stats.json", results_path / "tokenization_examples.json"]
    input_paths = {Path(value).resolve() for value in config["data"].values()}
    if any(path.resolve() in input_paths for path in outputs):
        raise ValueError("Output files must not overwrite input datasets")
    if len({path.resolve() for path in outputs}) != len(outputs):
        raise ValueError("Output paths must be distinct")

    counts = Counter()
    examples = []
    train_sentences = 0
    for text in read_texts(train_path):
        train_sentences += 1
        counts.update(tokenize(text))
        if len(examples) < 3:
            examples.append(text)
    if not train_sentences:
        raise ValueError("train is empty")
    reserved = {"<PAD>", "<UNK>"}
    if reserved.intersection(counts):
        raise ValueError("Literal <PAD>/<UNK> in train: define an escaping policy before building")

    words = sorted((word for word, count in counts.items() if count >= min_freq),
                   key=lambda word: (-counts[word], word))
    if max_size is not None:
        words = words[:max_size - 2]
    vocab = {"<PAD>": 0, "<UNK>": 1}
    vocab.update({word: index for index, word in enumerate(words, 2)})

    valid_sentences = valid_tokens = unknown_tokens = 0
    for text in read_texts(valid_path):
        tokens = tokenize(text)
        if reserved.intersection(tokens):
            raise ValueError("Literal <PAD>/<UNK> in valid: use the same escaping policy as train")
        valid_sentences += 1
        valid_tokens += len(tokens)
        unknown_tokens += sum(token not in vocab for token in tokens)
    if valid_tokens == 0:
        raise ValueError("valid is empty; cannot calculate an unknown-token ratio")

    stats = {
        "status": "vocabulary_built_only_not_model_evaluated",
        "tokenizer": "whitespace", "min_freq": min_freq, "max_size": max_size,
        "fit_split": "train", "train_path": str(train_path), "valid_path": str(valid_path),
        "train_sentences": train_sentences, "train_tokens": sum(counts.values()),
        "train_unique_tokens": len(counts), "vocab_size_including_specials": len(vocab),
        "special_token_ids": {"<PAD>": 0, "<UNK>": 1},
        "valid_sentences": valid_sentences, "valid_tokens": valid_tokens,
        "valid_unknown_tokens": unknown_tokens,
        "valid_unknown_token_ratio": unknown_tokens / valid_tokens,
    }
    token_examples = [{"text": text, "tokens": tokenize(text), "ids": encode(text, vocab)}
                      for text in examples]
    write_json(output_path, vocab)
    write_json(results_path / "vocab_stats.json", stats)
    write_json(results_path / "tokenization_examples.json", token_examples)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/config.json"))
    args = parser.parse_args()
    try:
        config = json.loads(args.config.read_text(encoding="utf-8-sig"))
        stats = build(config)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Vocabulary build failed: {error}\n")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
