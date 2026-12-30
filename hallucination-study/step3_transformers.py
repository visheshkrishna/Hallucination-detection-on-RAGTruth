"""Step 3: two pretrained language models, plus a hybrid of everything.

What changed from the first study: that one asked the NLI model about a whole
answer at once and cut long text off. NLI models are trained on short sentence
pairs. Here each sentence is checked alone against its closest source text.

D. sbert   how similar in meaning is each answer sentence to its closest source sentence?
E. nli     does the closest source text support each answer sentence, or contradict it?
F. hybrid  with_context (step 2) plus the D and E numbers

Nothing is fine-tuned: a logistic regression learns from the scores.
Needs internet the first time, to download the two models. Expect this to take
a while on a laptop. Scores are saved, so a second run is fast.

Run:  python step3_transformers.py            (add --limit 20 for a quick trial)
"""
import argparse, re
from pathlib import Path
import numpy as np, pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.preprocessing import StandardScaler
from step2_word_models import build, classifier, score

SBERT = "sentence-transformers/all-MiniLM-L6-v2"
NLI = "cross-encoder/nli-deberta-v3-small"   # label order: contradiction, entailment, neutral

def sentences(text):
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if len(s.split()) > 2]
    return parts or [text]

def chunks(text, size=80, step=40):
    w = text.split()
    return [" ".join(w[i:i + size]) for i in range(0, max(len(w) - step, 1), step)]

def model_scores(df, name):
    path = Path(f"results/scores_{name}.npz")
    if path.exists():
        saved = np.load(path)
        if list(saved["ids"]) == list(df.id):
            return saved["sb"], saved["nl"]
    from sentence_transformers import CrossEncoder, SentenceTransformer
    sbert, nli = SentenceTransformer(SBERT, device="cpu"), CrossEncoder(NLI, device="cpu", max_length=256)
    sb, nl = [], []
    for i, (source, answer) in enumerate(zip(df.source, df.response), 1):
        sents, evidence = sentences(answer), chunks(source)
        sim = (sbert.encode(sents, normalize_embeddings=True)
               @ sbert.encode(evidence, normalize_embeddings=True).T)
        best = sim.max(1)
        pairs = [(evidence[j], s) for j, s in zip(sim.argmax(1), sents)]
        p = nli.predict(pairs, apply_softmax=True)
        sb.append([best.mean(), best.min()])
        nl.append([p[:, 1].mean(), p[:, 1].min(), p[:, 0].mean(), p[:, 0].max()])
        if i % 50 == 0: print(name, i, "of", len(df))
    sb, nl = np.array(sb), np.array(nl)
    Path("results").mkdir(exist_ok=True)
    np.savez(path, ids=df.id.to_numpy(), sb=sb, nl=nl)
    return sb, nl

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    train, test = pd.read_json("data/train.json"), pd.read_json("data/test.json")
    if a.limit:
        for name, df in [("trial_train", train), ("trial_test", test)]:
            sb, nl = model_scores(df.head(a.limit), name)
            print(name, "ok", sb.shape, nl.shape)
        raise SystemExit
    (sb_tr, nl_tr), (sb_te, nl_te) = model_scores(train, "train"), model_scores(test, "test")
    _, (c_tr, c_te) = build(train, test)
    both_tr, both_te = np.hstack([sb_tr, nl_tr]), np.hstack([sb_te, nl_te])
    preds = pd.read_csv("results/predictions.csv")
    assert list(preds.id) == list(test.id), "run step 2 again first"
    def fit(tr, te):
        s = StandardScaler().fit(tr); return s.transform(tr), s.transform(te)
    for name, (tr, te) in {"sbert": fit(sb_tr, sb_te), "nli": fit(nl_tr, nl_te)}.items():
        preds[name] = classifier().fit(tr, train.label).predict(te)
    tr, te = fit(both_tr, both_te)
    preds["hybrid"] = classifier().fit(hstack([c_tr, csr_matrix(tr)]).tocsr(), train.label
                       ).predict(hstack([c_te, csr_matrix(te)]).tocsr())
    preds.to_csv("results/predictions.csv", index=False)
    table = pd.DataFrame([score(m, preds.truth, preds[m], preds.task) for m in preds.columns[4:]])
    table.to_csv("results/step3_scores.csv", index=False)
    print(table.round(3).to_string(index=False))
