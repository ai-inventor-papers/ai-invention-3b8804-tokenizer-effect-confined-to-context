"""MorphyNet labels for the withheld word types.

Writes data/morph_{corpus}_r{r}.parquet (word, morph_group, sub_flag, suffix) for every word with in_W
in the sets table, and results/morph_summary.json.
"""
import argparse
import json
import re
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

import pandas as pd
from loguru import logger

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MDIR = ROOT / "scratch" / "morphynet"
URL = "https://raw.githubusercontent.com/kbatsuren/MorphyNet/main/eng/"
AZ = re.compile(r"[a-z]+")


def fetch(name):
    path = MDIR / name
    if not path.exists():
        MDIR.mkdir(parents=True, exist_ok=True)
        logger.info(f"downloading {name}")
        urllib.request.urlretrieve(URL + name, path)
    return path


def load_morphynet():
    """Return (pairs: form -> list of (base, kind, suffix), set of every listed a-z form)."""
    pairs, listed = defaultdict(list), set()

    def add(base, form, kind, suffix):
        for w in (base, form):
            if AZ.fullmatch(w):
                listed.add(w)
        if base != form and AZ.fullmatch(base) and AZ.fullmatch(form):
            pairs[form].append((base, kind, suffix if AZ.fullmatch(suffix) else ""))

    with open(fetch("eng.inflectional.v1.tsv"), encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 4:
                continue
            seg = p[3].lower()
            add(p[0].lower(), p[1].lower(), "inflected", seg.rsplit("|", 1)[1] if "|" in seg else "")
    with open(fetch("eng.derivational.v1.tsv"), encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 6:
                continue
            add(p[0].lower(), p[1].lower(), "derived", p[4].lower() if p[5] == "suffix" else "")
    return pairs, listed


def label(word, train_words, pairs, listed):
    ok = [(k, s) for b, k, s in pairs.get(word, ()) if b in train_words]
    if ok:
        flag = "inflected" if any(k == "inflected" for k, _ in ok) else "derived"
        sufs = sorted({s for _, s in ok if s and len(s) < len(word) and word.endswith(s)}, key=len)
        return "base_in_training", flag, sufs[-1] if sufs else ""
    return ("other_listed" if word in listed else "not_listed"), "", ""


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpora", nargs="+", default=["wikitext", "gutenberg"])
    ap.add_argument("--reps", nargs="+", type=int, default=list(range(5)))
    args = ap.parse_args()
    logger.remove()
    logger.add(sys.stdout)
    logger.add(ROOT / "logs" / "morph.log")
    pairs, listed = load_morphynet()
    logger.info(f"MorphyNet: {len(listed)} listed forms, {len(pairs)} forms with a base")
    summary = {}
    for c in args.corpora:
        for r in args.reps:
            df = pd.read_parquet(DATA / f"sets_{c}_r{r}.parquet", columns=["word", "train_reduced", "in_W", "half"])
            train = set(df.word[df.train_reduced >= 1])
            sub = df[df.in_W]
            out = pd.DataFrame([(w, *label(w, train, pairs, listed)) for w in sub.word],
                               columns=["word", "morph_group", "sub_flag", "suffix"])
            out.to_parquet(DATA / f"morph_{c}_r{r}.parquet", index=False)
            summary[f"{c}_r{r}"] = {
                "n_withheld": len(out),
                "morph_group": out.morph_group.value_counts().to_dict(),
                "sub_flag": out.sub_flag[out.sub_flag != ""].value_counts().to_dict(),
                "n_with_suffix": int((out.suffix != "").sum()),
                "morph_group_test_half": out.morph_group[(sub.half == 1).to_numpy()].value_counts().to_dict(),
            }
            logger.info(f"{c} r{r}: {summary[f'{c}_r{r}']['morph_group']}")
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "morph_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
