"""Phase 5: label the Indian sample with OPP-115's ten categories, and measure agreement.

The labeller sees only the paragraph text and the category definitions (the same ones the
prompted classifier uses), never a model's output. Labels go to `indian/labels.csv`; a later
label for the same item and labeller replaces the earlier one.

    python finetune/label_indian.py next --labeller AS             # all 300, in sample order
    python finetune/label_indian.py next --labeller XY --second    # the 60 double items only
    python finetune/label_indian.py fix --labeller AS --item 17    # relabel one item
    python finetune/label_indian.py agreement --first AS --second XY
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import textwrap
from pathlib import Path

from sklearn.metrics import cohen_kappa_score

from noticetrail.categorize import DEFINITIONS
from noticetrail.opp115 import CATEGORIES

HERE = Path(__file__).resolve().parent / "indian"
SAMPLE, TEXT, LABELS = HERE / "sample.csv", HERE / "text.jsonl", HERE / "labels.csv"
COLUMNS = ("item", "labeller", "categories", "labelled_at")


def read_sample() -> list[dict[str, str]]:
    with SAMPLE.open(newline="", encoding="utf-8") as f:
        return sorted(csv.DictReader(f), key=lambda r: int(r["order"]))


def read_labels(labeller: str) -> dict[int, frozenset[str]]:
    """Latest label per item for one labeller."""
    if not LABELS.exists():
        return {}
    out: dict[int, frozenset[str]] = {}
    with LABELS.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["labeller"] == labeller:
                out[int(r["item"])] = frozenset(c for c in r["categories"].split("; ") if c)
    return out


def parse_answer(answer: str) -> frozenset[str] | None:
    """'0 2 9' -> those categories; '-' -> none; anything else -> None (ask again)."""
    if answer == "-":
        return frozenset()
    picks = answer.replace(",", " ").split()
    if not picks or not all(p.isdigit() and int(p) < len(CATEGORIES) for p in picks):
        return None
    return frozenset(CATEGORIES[int(p)] for p in picks)


def codebook() -> str:
    return "\n".join(
        textwrap.fill(f"{i}  {c}: {DEFINITIONS[c]}", 100, subsequent_indent="     ")
        for i, c in enumerate(CATEGORIES)
    )


def ask(item: int, text: str, left: int, labeller: str) -> bool:
    """Label one item; False when the labeller quits."""
    print(f"\n{'=' * 100}\nitem {item}  [{left} left]\n{'-' * 100}\n{text}\n{'-' * 100}")
    while True:
        answer = input("categories (e.g. 0 2 9; - for none; ? codebook; q quit): ").strip()
        if answer == "q":
            return False
        if answer == "?":
            print(codebook())
            continue
        cats = parse_answer(answer)
        if cats is None:
            continue
        new = not LABELS.exists()
        with LABELS.open("a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(COLUMNS)
            now = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
            w.writerow([item, labeller, "; ".join(sorted(cats)), now])
        return True


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    nxt = sub.add_parser("next")
    nxt.add_argument("--labeller", required=True)
    nxt.add_argument("--second", action="store_true", help="only the double-labelled items")
    fix = sub.add_parser("fix")
    fix.add_argument("--labeller", required=True)
    fix.add_argument("--item", type=int, required=True)
    agr = sub.add_parser("agreement")
    agr.add_argument("--first", required=True)
    agr.add_argument("--second", required=True)
    args = ap.parse_args()

    sample = read_sample()
    texts = {
        int(d["item"]): d["text"]
        for d in map(json.loads, TEXT.read_text(encoding="utf-8").splitlines())
    }

    if args.cmd == "next":
        done = read_labels(args.labeller)
        todo = [
            int(r["item"])
            for r in sample
            if int(r["item"]) not in done and (r["double"] == "1" or not args.second)
        ]
        print(codebook())
        for k, item in enumerate(todo):
            if not ask(item, texts[item], len(todo) - k, args.labeller):
                break
        else:
            print("every item is labelled")
    elif args.cmd == "fix":
        ask(args.item, texts[args.item], 1, args.labeller)
    else:
        a, b = read_labels(args.first), read_labels(args.second)
        items = [
            int(r["item"])
            for r in sample
            if r["double"] == "1" and int(r["item"]) in a.keys() & b.keys()
        ]
        if not items:
            raise SystemExit("no item labelled by both")
        kappa = {}
        for c in CATEGORIES:
            x, y = [c in a[i] for i in items], [c in b[i] for i in items]
            # Kappa is undefined when both labellers never (or always) use a category.
            kappa[c] = (
                None if len(set(x) | set(y)) < 2 else round(float(cohen_kappa_score(x, y)), 3)
            )
        defined = [k for k in kappa.values() if k is not None]
        result = {
            "items": len(items),
            "exact_set_agreement": round(sum(a[i] == b[i] for i in items) / len(items), 3),
            "mean_kappa": round(sum(defined) / len(defined), 3) if defined else None,
            "kappa": kappa,
        }
        (HERE / "agreement.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
