"""Shared tokenizer for the starter's own vocabulary baseline."""


def tokenize(text: str) -> list[str]:
    """Split on whitespace; preserve punctuation and case."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return text.split()


def encode(text: str, vocab: dict[str, int]) -> list[int]:
    """Map unseen tokens to the saved UNK ID without modifying the vocabulary."""
    return [vocab.get(token, vocab["<UNK>"]) for token in tokenize(text)]
