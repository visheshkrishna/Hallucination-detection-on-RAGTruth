"""Step 2: simple detectors that never use a language model.

THE NEW IDEA IN THIS STUDY is "task_only". It never reads the answer. It only
knows which kind of job the answer came from (question answering, summary, or
data-to-text). If a real detector barely beats it, that detector may have
learned to spot the job, not the hallucination.

So every model gets two scores:
  macro_f1      over all answers mixed together (what the first study used)
  within_task   macro F1 worked out inside each job, then averaged

A. majority      always answers "clean"
T. task_only     knows only the kind of job
B. response_only TF-IDF word weights from the answer, then logistic regression
C. with_context  B plus five numbers that compare the answer with its source

Run:  python step2_word_models.py
"""
import re
from pathlib import Path
import numpy as np, pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def words(text):   return re.findall(r"[a-z0-9]+", text.lower())
def numbers(text): return re.findall(r"\d+(?:\.\d+)?", text)

def context_features(df):
    rows = []
    for source, answer in zip(df.source, df.response):
        sw, aw, sn, an = set(words(source)), words(answer), set(numbers(source)), numbers(answer)
        pairs = list(zip(aw, aw[1:]))
        source_words = words(source)
        source_pairs = set(zip(source_words, source_words[1:]))
        rows.append([
            np.mean([w in sw for w in aw]) if aw else 0,               # share of words found in source
            np.mean([p in source_pairs for p in pairs]) if pairs else 0, # share of word pairs found
            np.mean([n in sn for n in an]) if an else 1,               # share of numbers found
            len(aw),                                                   # answer length
            len(aw) / max(len(source_words), 1),                       # length compared with source
        ])
    return np.array(rows, float)

def classifier():
    return LogisticRegression(max_iter=3000, class_weight="balanced")

def within_task(truth, pred, task):
    truth, pred, task = map(np.asarray, (truth, pred, task))
    return np.mean([f1_score(truth[task == t], pred[task == t], average="macro", labels=[0, 1],
                             zero_division=0) for t in np.unique(task)])

def score(name, truth, pred, task):
    tn, fp, fn, tp = confusion_matrix(truth, pred, labels=[0, 1]).ravel()
    return dict(model=name, accuracy=(tp + tn) / len(truth),
                precision=tp / (tp + fp) if tp + fp else 0, recall=tp / (tp + fn),
                macro_f1=f1_score(truth, pred, average="macro"),
                within_task=within_task(truth, pred, task),
                missed=fn, false_alarms=fp)

def build(train, test):
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    xtr, xte = tfidf.fit_transform(train.response), tfidf.transform(test.response)
    scale = StandardScaler()
    ctr = csr_matrix(scale.fit_transform(context_features(train)))
    cte = csr_matrix(scale.transform(context_features(test)))
    return (xtr, xte), (hstack([xtr, ctr]).tocsr(), hstack([xte, cte]).tocsr())

if __name__ == "__main__":
    train, test = pd.read_json("data/train.json"), pd.read_json("data/test.json")
    (b_tr, b_te), (c_tr, c_te) = build(train, test)
    preds = pd.DataFrame({"id": test.id, "source_id": test.source_id, "task": test.task, "truth": test.label})
    preds["majority"] = 0
    job = OneHotEncoder().fit(train[["task"]])
    preds["task_only"] = classifier().fit(job.transform(train[["task"]]), train.label
                                          ).predict(job.transform(test[["task"]]))
    preds["response_only"] = classifier().fit(b_tr, train.label).predict(b_te)
    preds["with_context"] = classifier().fit(c_tr, train.label).predict(c_te)
    Path("results").mkdir(exist_ok=True)
    preds.to_csv("results/predictions.csv", index=False)
    table = pd.DataFrame([score(m, preds.truth, preds[m], preds.task)
                          for m in ["majority", "task_only", "response_only", "with_context"]])
    table.to_csv("results/step2_scores.csv", index=False)
    print(table.round(3).to_string(index=False))
    same = (preds.response_only == preds.task_only).mean()
    print(f"response_only gives the same answer as task_only on {same:.1%} of test answers")
