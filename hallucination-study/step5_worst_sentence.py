"""Step 5: does looking at the least supported sentence help?

with_context (step 2) compares the WHOLE answer with its source. One made-up
sentence inside a long, correct answer hardly changes those averages.
Here we also compare each sentence with the source on its own, and give the
model the numbers for the worst sentence.

Uses all 15,090 training and 2,700 test answers. It reads the original download
and saves to results_step5, so it does not touch your other results.
Nothing is tuned on the test answers.

Run:  python step5_worst_sentence.py
"""
import re
from pathlib import Path
import numpy as np, pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from step1_get_data import as_text, load
from step2_word_models import build, classifier, numbers, score, within_task, words

def sentences(text):
    parts = [s for s in re.split(r"(?<=[.!?])\s+|\n+", text) if len(words(s)) > 2]
    return parts or [text]

def worst_sentence(df):
    rows = []
    for source, answer in zip(df.source, df.response):
        w = words(source)
        known, pairs, nums = set(w), set(zip(w, w[1:])), set(numbers(source))
        found, linked, new_numbers = [], [], []
        for s in sentences(answer):
            sw = words(s)
            main = [x for x in sw if x not in ENGLISH_STOP_WORDS]
            two = list(zip(sw, sw[1:]))
            found.append(np.mean([x in known for x in main]) if main else 1)
            linked.append(np.mean([x in pairs for x in two]) if two else 1)
            new_numbers.append(sum(x not in nums for x in numbers(s)))
        rows.append([min(found),                       # main words found, worst sentence
                     min(linked),                      # word pairs found, worst sentence
                     max(new_numbers),                 # most new numbers in one sentence
                     np.mean(np.array(found) < 0.5)])  # share of sentences with under half found
    return np.array(rows, float)

if __name__ == "__main__":
    src = {s["source_id"]: s for s in load("source_info.jsonl")}
    df = pd.DataFrame([dict(id=r["id"], source_id=r["source_id"], split=r["split"],
                            task=src[r["source_id"]]["task_type"],
                            source=as_text(src[r["source_id"]]["source_info"]), response=r["response"],
                            label=int(len(r["labels"]) > 0)) for r in load("response.jsonl")])
    train, test = (df[df.split == s].reset_index(drop=True) for s in ("train", "test"))
    _, (tr, te) = build(train, test)
    scale = StandardScaler()
    wtr = scale.fit_transform(worst_sentence(train)); wte = scale.transform(worst_sentence(test))
    p = test[["id", "source_id", "task"]].assign(truth=test.label)
    p["with_context"] = classifier().fit(tr, train.label).predict(te)
    p["plus_worst"] = classifier().fit(hstack([tr, csr_matrix(wtr)]).tocsr(), train.label
                          ).predict(hstack([te, csr_matrix(wte)]).tocsr())
    Path("results_step5").mkdir(exist_ok=True)
    p.to_csv("results_step5/predictions.csv", index=False)
    table = pd.DataFrame([score(m, p.truth, p[m], p.task) for m in ("with_context", "plus_worst")])
    table.to_csv("results_step5/scores.csv", index=False)
    print(table.round(3).to_string(index=False))

    print("\nHallucinations caught, by task:")
    print(p[p.truth == 1].groupby("task")[["with_context", "plus_worst"]].mean().round(3).to_string())

    truth, a, b, task = (p[c].to_numpy() for c in ("truth", "with_context", "plus_worst", "task"))
    groups, rng = [np.array(g) for g in p.groupby("source_id").indices.values()], np.random.default_rng(0)
    f1 = lambda y, i: f1_score(truth[i], y[i], average="macro")
    inside = lambda y, i: within_task(truth[i], y[i], task[i])
    draws = [np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))]) for _ in range(1000)]
    every = np.arange(len(p))
    print("\nplus_worst minus with_context")
    for name, f in (("macro_f1", f1), ("within_task", inside)):
        low, high = np.percentile([f(b, i) - f(a, i) for i in draws], [2.5, 97.5])
        print(f"  {name:12s} {f(b, every) - f(a, every):+.3f}   95% range {low:+.3f} to {high:+.3f}  ",
              "not conclusive" if low <= 0 <= high else "conclusive at the 95% level")
