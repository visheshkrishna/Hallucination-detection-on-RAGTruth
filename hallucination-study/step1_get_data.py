"""Step 1: download RAGTruth and draw a balanced sample.

"Balanced" (stratified) means: the sample keeps the same mix of task type and
hallucinated / clean answers as the full dataset.
RAGTruth already separates train and test by source document. We keep that
split, so no source document appears on both sides.

Run:  python step1_get_data.py --seed 42
Full data:  python step1_get_data.py --train 15090 --test 2700
"""
import argparse, json, urllib.request
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

URL = "https://raw.githubusercontent.com/ParticleMedia/RAGTruth/main/dataset/"
DATA = Path("data")

def load(name):
    DATA.mkdir(exist_ok=True)
    path = DATA / name
    if not path.exists():
        print("Downloading", name)
        urllib.request.urlretrieve(URL + name, path)
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]

def as_text(source):
    # Some sources are plain text, others are small tables stored as a dict.
    return source if isinstance(source, str) else json.dumps(source, ensure_ascii=False)

def sample(df, n, seed):
    if n >= len(df):
        return df.reset_index(drop=True)          # use everything
    groups = df.task + "_" + df.label.astype(str)
    picked, _ = train_test_split(df, train_size=n, stratify=groups, random_state=seed)
    return picked.reset_index(drop=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train", type=int, default=1200)
    ap.add_argument("--test", type=int, default=600)
    a = ap.parse_args()

    sources = {s["source_id"]: s for s in load("source_info.jsonl")}
    rows = []
    for r in load("response.jsonl"):
        s = sources[r["source_id"]]
        rows.append(dict(id=r["id"], source_id=r["source_id"], split=r["split"],
                         task=s["task_type"], model=r["model"],
                         source=as_text(s["source_info"]), response=r["response"],
                         label=int(len(r["labels"]) > 0)))   # 1 = has a marked hallucination
    df = pd.DataFrame(rows)
    train, test = df[df.split == "train"], df[df.split == "test"]
    print("Full data:", len(train), "train,", len(test), "test")
    assert not set(train.source_id) & set(test.source_id), "a source is in both splits"

    train, test = sample(train, a.train, a.seed), sample(test, a.test, a.seed)
    train.to_json(DATA / "train.json", orient="records")
    test.to_json(DATA / "test.json", orient="records")
    print("Sample:", len(train), "train,", len(test), "test")
    print("Hallucinated in test:", test.label.sum(), "of", len(test))
