"""Build species-disjoint splits from the Korean Pokédex, using only the standard library."""

import argparse
import csv
import json
import random
import re
import shutil
import tempfile
import urllib.request
from collections import defaultdict
from pathlib import Path

BASE_URL = "https://raw.githubusercontent.com/PokeAPI/pokeapi"
COLUMNS = {
    "pokemon": {"id", "species_id", "is_default"},
    "pokemon_types": {"pokemon_id", "type_id"},
    "pokemon_species_flavor_text": {"species_id", "language_id", "flavor_text"},
    "languages": {"id", "identifier"},
}
LABELS = {"10": "불꽃", "11": "물", "12": "풀", "13": "전기"}
SPLITS = ("train", "valid", "test")


def read_csv(path, name):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not COLUMNS[name].issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: expected columns {sorted(COLUMNS[name])}")
        yield from reader


def cached_csv(cache, revision, name):
    path = cache / f"{name}.csv"
    if path.is_file():
        return path
    url = f"{BASE_URL}/{revision}/data/v2/csv/{name}.csv"
    cache.mkdir(parents=True, exist_ok=True)
    # Finish the download and basic validation before publishing the cached file.
    with tempfile.TemporaryDirectory(dir=cache) as temp_dir:
        temp = Path(temp_dir) / path.name
        with urllib.request.urlopen(url, timeout=60) as response, temp.open("wb") as out:
            shutil.copyfileobj(response, out)
            size = response.headers.get("Content-Length")
            if size is not None and out.tell() != int(size):
                raise OSError(f"Incomplete download: {url}")
        if next(read_csv(temp, name), None) is None:
            raise ValueError(f"No data rows in {url}")
        temp.replace(path)
    return path


def get_species_labels(files):
    types = defaultdict(set)
    for row in read_csv(files["pokemon_types"], "pokemon_types"):
        types[row["pokemon_id"]].add(row["type_id"])

    forms = defaultdict(list)
    default_type = {}
    for row in read_csv(files["pokemon"], "pokemon"):
        species = int(row["species_id"])
        form_type = types[row["id"]]
        forms[species].append(form_type)
        if row["is_default"] == "1":
            default_type[species] = form_type

    labels = {}
    for species, form_type in default_type.items():
        if len(form_type) == 1 and all(other == form_type for other in forms[species]):
            type_id = next(iter(form_type))
            if type_id in LABELS:
                labels[species] = LABELS[type_id]
    return labels


def get_texts(files, labels):
    languages = read_csv(files["languages"], "languages")
    ko = next((row["id"] for row in languages if row["identifier"] == "ko"), None)
    if ko is None:
        raise ValueError("Korean language identifier 'ko' is missing")
    owners = defaultdict(set)
    raw_count = empty_count = 0
    for row in read_csv(files["pokemon_species_flavor_text"], "pokemon_species_flavor_text"):
        species = int(row["species_id"])
        if row["language_id"] != ko or species not in labels:
            continue
        raw_count += 1
        text = " ".join(row["flavor_text"].split())
        if text:
            owners[text].add(species)
        else:
            empty_count += 1

    by_species = defaultdict(list)
    for text, species_ids in owners.items():
        if len(species_ids) == 1:
            by_species[next(iter(species_ids))].append(text)
    counts = {
        "korean_rows_before_cleaning": raw_count,
        "empty_rows": empty_count,
        "repeated_rows_within_species": raw_count - empty_count - sum(map(len, owners.values())),
        "cross_species_shared_texts_excluded": sum(len(ids) > 1 for ids in owners.values()),
    }
    return by_species, counts


def make_splits(by_species, labels, seed):
    rng = random.Random(seed)
    split_ids = {key: set() for key in SPLITS}
    for label in LABELS.values():
        ids = sorted(species for species in by_species if labels[species] == label)
        if len(ids) < 3:
            raise ValueError(f"Need at least 3 species with descriptions for {label}, found {len(ids)}")
        rng.shuffle(ids)
        # Each held-out split gets approximately 15% of this type's species.
        n = max(1, round(len(ids) * 0.15))
        split_ids["valid"].update(ids[:n])
        split_ids["test"].update(ids[n:2 * n])
        split_ids["train"].update(ids[2 * n:])
    all_ids = set().union(*split_ids.values())
    if all_ids != set(by_species) or len(all_ids) != sum(map(len, split_ids.values())):
        raise ValueError("A species is missing or appears in more than one split")
    return split_ids


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prepare(config):
    revision = config["pokeapi_revision"]
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", revision):
        raise ValueError("Expected a Git revision in pokeapi_revision")
    cache = Path("data/raw") / revision
    files = {name: cached_csv(cache, revision, name) for name in COLUMNS}
    labels = get_species_labels(files)
    by_species, counts = get_texts(files, labels)
    split_ids = make_splits(by_species, labels, config["seed"])
    counts.update({
        "pokeapi_revision": revision,
        "seed": config["seed"],
        "species": len(by_species),
        "descriptions": sum(map(len, by_species.values())),
        "splits": {},
    })
    for split, ids in split_ids.items():
        path = Path(config["data"][split])
        path.parent.mkdir(parents=True, exist_ok=True)
        by_type = {label: {"species": 0, "descriptions": 0} for label in LABELS.values()}
        with path.open("w", encoding="utf-8", newline="\n") as out:
            for species in sorted(ids):
                label = labels[species]
                by_type[label]["species"] += 1
                by_type[label]["descriptions"] += len(by_species[species])
                for i, text in enumerate(sorted(by_species[species]), start=1):
                    row = {"id": f"{species}-{i}", "group_id": species, "text": text, "label": label}
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
        counts["splits"][split] = {
            "species": len(ids),
            "descriptions": sum(len(by_species[s]) for s in ids),
            "by_type": by_type,
        }
    write_json(Path(config["results_dir"]) / "data_stats.json", counts)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/config.json"))
    args = parser.parse_args()
    try:
        config = json.loads(args.config.read_text(encoding="utf-8-sig"))
        counts = prepare(config)
    except (OSError, ValueError, KeyError, csv.Error) as error:
        parser.exit(1, f"Preprocessing failed: {error}\n")
    print(json.dumps(counts, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
