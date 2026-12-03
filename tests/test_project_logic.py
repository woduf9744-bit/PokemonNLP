import unittest

from src.preprocess import LABELS, make_splits
from src.tokenization import encode, tokenize


class TokenizationTests(unittest.TestCase):
    def test_whitespace_tokenization_preserves_punctuation(self):
        self.assertEqual(
            tokenize("불꽃은  활활\n타오른다."),
            ["불꽃은", "활활", "타오른다."],
        )

    def test_unseen_token_uses_unk_id(self):
        vocab = {"<PAD>": 0, "<UNK>": 1, "불꽃은": 2, "활활": 3}
        self.assertEqual(encode("불꽃은 미등록 활활", vocab), [2, 1, 3])


class SpeciesSplitTests(unittest.TestCase):
    def test_species_never_cross_splits(self):
        labels = {}
        by_species = {}
        for label_index, label in enumerate(LABELS.values()):
            for offset in range(20):
                species_id = label_index * 100 + offset
                labels[species_id] = label
                by_species[species_id] = [f"{label} 설명 {species_id}"]

        splits = make_splits(by_species, labels, seed=42)

        self.assertEqual(set(splits), {"train", "valid", "test"})
        all_assigned = set().union(*splits.values())
        self.assertEqual(all_assigned, set(by_species))
        self.assertEqual(sum(len(ids) for ids in splits.values()), len(by_species))

        for left, right in (
            ("train", "valid"),
            ("train", "test"),
            ("valid", "test"),
        ):
            self.assertFalse(splits[left] & splits[right])

        for split in ("train", "valid", "test"):
            for label in LABELS.values():
                actual = sum(labels[species_id] == label for species_id in splits[split])
                self.assertGreater(actual, 0)


if __name__ == "__main__":
    unittest.main()
