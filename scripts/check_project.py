"""Check local artifacts without importing torch or accessing the network."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check(root=ROOT):
    checks = []
    for name, columns in {
        "reviews_train.csv": {"parent_asin", "bert_text", "classical_text", "rating"},
        "reviews_val.csv": {"parent_asin", "bert_text", "classical_text", "rating"},
        "reviews_test.csv": {"parent_asin", "bert_text", "classical_text", "rating"},
        "absa_train.csv": {"text", "span", "label"},
    }.items():
        path = root / "data" / "processed" / name
        if not path.is_file():
            checks.append({"artifact": str(path.relative_to(root)), "ready": False, "detail": "Missing"})
            continue
        try:
            with path.open(encoding="utf-8-sig", newline="") as file:
                reader = csv.DictReader(file)
                missing = columns - set(reader.fieldnames or [])
                has_row = next(reader, None) is not None
            checks.append({"artifact": str(path.relative_to(root)), "ready": not missing and has_row,
                           "detail": f"Missing columns: {sorted(missing)}" if missing else ("Header and first row valid" if has_row else "Empty CSV")})
        except (OSError, UnicodeError, csv.Error) as exc:
            checks.append({"artifact": str(path.relative_to(root)), "ready": False, "detail": str(exc)})
    for name in ("notebook-2-v3/distilbert-sentiment", "notebook-3-v3/distilbert-absa"):
        folder = root / "models" / name
        config = folder / "config.json"
        weights = any(folder.glob("*.safetensors")) or any(folder.glob("pytorch_model*.bin"))
        tokenizer = (folder / "tokenizer_config.json").is_file() and (
            (folder / "tokenizer.json").is_file() or (folder / "vocab.txt").is_file())
        checks.append({"artifact": str(folder.relative_to(root)),
                       "ready": config.is_file() and weights and tokenizer,
                       "detail": f"config={config.is_file()}, weights={weights}, tokenizer={tokenizer}"})
    notebooks_dir = root / 'outputs/notebooks' if (root / 'outputs/notebooks').is_dir() else root / 'results/notebooks'
    notebooks = sorted(notebooks_dir.glob('*.ipynb'))
    valid_notebooks = len(notebooks) == 4
    for path in notebooks:
        notebook = json.loads(path.read_text(encoding='utf-8'))
        outputs = [o for c in notebook['cells'] if c['cell_type']=='code' for o in c.get('outputs',[])]
        valid_notebooks &= bool(outputs) and not any(o.get('output_type')=='error' for o in outputs)
    checks.append({'artifact':str(notebooks_dir.relative_to(root)).replace('\\', '/'), 'ready':bool(valid_notebooks),
                   'detail':f'{len(notebooks)} notebooks; saved outputs checked'})
    return {"ready": all(item["ready"] for item in checks), "checks": checks,
            "note": "This checks artifact structure, not model loadability or dataset leakage."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = check()
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        for item in result["checks"]:
            print(f"{'OK' if item['ready'] else 'MISSING/INVALID'} {item['artifact']}: {item['detail']}")
        print(result["note"])
    raise SystemExit(0 if result["ready"] else 1)
