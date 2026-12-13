"""Make a sheet for checking the judge by hand.

    python -m eval.spot_check data/runs/<market>/run.json

Writes a random sample of accepted and judge-rejected quotes. Mark each one
"yes" or "no" (is it a real problem with that product?) and compare.
"""
import json
import random
import sys
from pathlib import Path

from gapscout.models import Document
from gapscout.retrieval import chunk_document


def sheet(run: dict, per_group: int = 15, seed: int = 0) -> tuple[str, list[str]]:
    """Return the sheet (verdicts hidden, order shuffled) and the answer key."""
    passages = {k.id: k.text for d in run["documents"] for k in chunk_document(Document(**d))}
    rng = random.Random(seed)
    accepted = [(c, "accepted") for c in run["complaints"]]
    rejected = [(r["complaint"], "rejected") for r in run["rejected"] if r["reason"].startswith("judge")]
    sample = [x for group in (accepted, rejected) for x in rng.sample(group, min(per_group, len(group)))]
    rng.shuffle(sample)
    lines, key = [f"# Spot check: {run['market']}", ""], []
    for n, (c, verdict) in enumerate(sample, 1):
        lines += [f"## {n}. {c['competitor']}: {c['problem']}", "", f"> {c['quote']}", "",
                  f"Passage: {passages.get(c['chunk_id'], '(missing)')}", "",
                  f"Source: {c['url']}", "", "Your answer (yes/no): ", ""]
        key.append(f"{n}. {verdict}")
    return "\n".join(lines), key


def main():
    path = Path(sys.argv[1])
    text, key = sheet(json.loads(path.read_text()))
    (path.parent / "spot_check.md").write_text(text)
    (path.parent / "spot_check_key.txt").write_text("\n".join(key) + "\n")
    print(f"fill in {path.parent / 'spot_check.md'}, then compare with spot_check_key.txt")


if __name__ == "__main__":
    main()
