"""Noisy relevance labels in retrieval: does `blameworthy flag` find them, and
does cleaning them improve ranking?

SciFact (BEIR): 5,183 abstracts, scientific claims as queries, expert
relevance judgments. For each training query, the top 20 abstracts by TF-IDF
plus any judged-relevant ones become (query, document) pairs, labelled 1 if
judged relevant. Each pair is described by a few standard lexical features
(TF-IDF cosine, word and character level; BM25; LSA cosine; title overlap;
retrieval rank; lengths), and a logistic-regression reranker is trained on
them: a small learning-to-rank setup.

Noise, the kind relevance labels get: 20% of the relevant pairs are relabelled
non-relevant (missed judgments) and as many non-relevant pairs relevant (bad
clicks or crowd errors). Three noise seeds. The training queries are split
80/20; the 20% with clean labels is the --val set.

Reported: flag precision/recall (top 8% of pairs), AUROC, vs cleanlab; and
nDCG@10 of the reranker over each test query's top 100 TF-IDF candidates
(clean test judgments), trained on noisy labels, after dropping the flagged
pairs, after dropping a random 8%, and after dropping exactly the corrupted pairs.

Usage: uv run python scripts/p4_retrieval.py   (~5 min; downloads ~5 MB)
"""

import json
import re

import numpy as np
import pandas as pd
import torch
from cleanlab.rank import get_label_quality_scores
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

from blameworthy.benchmark import _fetch, data_root
from blameworthy.detect import suspicion_scores
from blameworthy.tabular import fit_converged

HF = "https://huggingface.co/datasets/BeIR"
FILES = {
    "corpus.parquet": f"{HF}/scifact/resolve/main/corpus/corpus-00000-of-00001.parquet",
    "queries.parquet": f"{HF}/scifact/resolve/main/queries/queries-00000-of-00001.parquet",
    "train.tsv": f"{HF}/scifact-qrels/resolve/main/train.tsv",
    "test.tsv": f"{HF}/scifact-qrels/resolve/main/test.tsv",
}
SEEDS = (201, 202, 203)
FRAC, L2, TOP_TRAIN, TOP_TEST = 0.08, 1e-3, 20, 100


def tokens(s):
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def main():
    root = data_root() / "scifact"
    for name, url in FILES.items():
        if not (root / name).exists():
            _fetch(url, root / name)
    corpus = pd.read_parquet(root / "corpus.parquet")
    queries = pd.read_parquet(root / "queries.parquet").set_index("_id")["text"]
    qrels = {
        split: pd.read_csv(root / f"{split}.tsv", sep="\t", dtype=str)
        for split in ("train", "test")
    }
    corpus["_id"] = corpus["_id"].astype(str)
    doc_ids = corpus["_id"].to_numpy()
    doc_pos = {d: i for i, d in enumerate(doc_ids)}
    texts = (corpus["title"].fillna("") + ". " + corpus["text"].fillna("")).tolist()

    word = TfidfVectorizer(sublinear_tf=True, stop_words="english").fit(texts)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True).fit(texts)
    dw, dc = word.transform(texts), char.transform(texts)
    svd = TruncatedSVD(128, random_state=0).fit(dw)
    dl = svd.transform(dw)
    dl /= np.linalg.norm(dl, axis=1, keepdims=True) + 1e-12
    # BM25 (k1 1.2, b .75) on the word vocabulary
    from sklearn.feature_extraction.text import CountVectorizer

    cv = CountVectorizer(vocabulary=word.vocabulary_)
    tf = cv.transform(texts).tocsc().astype(float)
    dlen = np.asarray(tf.sum(1)).ravel()
    idf = np.log(1 + (len(texts) - tf.getnnz(0) + 0.5) / (tf.getnnz(0) + 0.5))
    title_tok = [tokens(t) for t in corpus["title"].fillna("")]

    def bm25(q):
        cols = cv.transform([q]).indices
        out = np.zeros(len(texts))
        for c in cols:
            col = tf[:, c]
            f = col.toarray().ravel()
            out += idf[c] * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * dlen / dlen.mean()))
        return out

    def pairs(qids, top, rel_map, add_rel=True):
        rows = []
        for q in qids:
            qt = queries[q]
            sw = (dw @ word.transform([qt]).T).toarray().ravel()
            cand = list(np.argsort(-sw)[:top])
            rel = {doc_pos[d] for d in rel_map.get(q, ()) if d in doc_pos}
            if add_rel:  # training: judged-relevant docs join the candidates
                cand += [d for d in rel if d not in cand]
            sc = (dc[cand] @ char.transform([qt]).T).toarray().ravel()
            lq = svd.transform(word.transform([qt]))[0]
            lq /= np.linalg.norm(lq) + 1e-12
            b = bm25(qt)
            qtok = tokens(qt)
            rank = {d: r for r, d in enumerate(np.argsort(-sw)[: max(top, 200)])}
            for j, d in enumerate(cand):
                rows.append(
                    {
                        "qid": q,
                        "doc": d,
                        "tfidf": sw[d],
                        "char": sc[j],
                        "bm25": b[d],
                        "lsa": float(dl[d] @ lq),
                        "title_overlap": len(qtok & title_tok[d]) / max(1, len(qtok)),
                        "log_rank": np.log1p(rank.get(d, 200)),
                        "log_doclen": np.log1p(dlen[d]),
                        "log_qlen": np.log1p(len(qtok)),
                        "label": int(d in rel),
                    }
                )
        return pd.DataFrame(rows)

    feats = ["tfidf", "char", "bm25", "lsa", "title_overlap", "log_rank", "log_doclen", "log_qlen"]
    report = {}
    for split in ("train", "test"):
        q = qrels[split]
        qrel_by_q = q.groupby("query-id")["corpus-id"].apply(set).to_dict()
        report[f"{split}_queries"] = len(qrel_by_q)
        if split == "train":
            train_df = pairs(list(qrel_by_q), TOP_TRAIN, qrel_by_q)
            train_rel = qrel_by_q
        else:
            test_df = pairs(list(qrel_by_q), TOP_TEST, qrel_by_q, add_rel=False)
            test_rel = qrel_by_q

    mu, sd = train_df[feats].mean(), train_df[feats].std() + 1e-12

    def x_of(df):
        return torch.tensor(((df[feats] - mu) / sd).to_numpy(), dtype=torch.float64)

    qids = np.array(sorted(train_rel))
    rng0 = np.random.default_rng(0)
    val_q = set(rng0.choice(qids, len(qids) // 5, replace=False))
    is_val = train_df.qid.isin(val_q).to_numpy()
    tr, va = train_df[~is_val].reset_index(drop=True), train_df[is_val].reset_index(drop=True)
    x_tr, x_va, x_te = x_of(tr), x_of(va), x_of(test_df)
    y_clean = torch.tensor(tr.label.to_numpy())
    y_va = torch.tensor(va.label.to_numpy())
    report |= {
        "train_pairs": len(tr),
        "val_pairs": len(va),
        "test_pairs": len(test_df),
        "positive_rate": round(float(y_clean.double().mean()), 4),
    }

    def ndcg10(keep, y):
        m = fit_converged(x_tr[keep], y[keep], l2=L2)
        with torch.no_grad():
            s = torch.log_softmax(m(x_te), 1)[:, 1].numpy()
        out = []
        for _, g in test_df.assign(s=s).groupby("qid"):
            top = g.sort_values("s", ascending=False).label.to_numpy()[:10]
            n_rel = len(test_rel[g.qid.iloc[0]])  # all judged, retrieved or not
            ideal = np.ones(min(10, n_rel))
            disc = 1 / np.log2(np.arange(2, 12))
            idcg = (ideal * disc[: len(ideal)]).sum()
            out.append((top * disc[: len(top)]).sum() / idcg if idcg else 0.0)
        return float(np.mean(out))

    n = len(tr)
    k_drop = int(FRAC * n)
    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        pos, neg = np.flatnonzero(y_clean == 1), np.flatnonzero(y_clean == 0)
        n_flip = int(0.2 * len(pos))
        flip = np.concatenate(
            [rng.choice(pos, n_flip, replace=False), rng.choice(neg, n_flip, replace=False)]
        )
        y = y_clean.clone()
        y[flip] = 1 - y[flip]
        is_flip = np.zeros(n, bool)
        is_flip[flip] = True
        probs = cross_val_predict(
            LogisticRegression(max_iter=2000), x_tr.numpy(), y.numpy(), cv=5, method="predict_proba"
        )
        scores = {
            "oof": suspicion_scores(x_tr, y, l2=L2),
            "si+val": suspicion_scores(x_tr, y, x_va, y_va, l2=L2),
            "cleanlab": -get_label_quality_scores(y.numpy(), probs),
        }
        all_rows = np.arange(n)
        r = {
            "seed": seed,
            "n_flipped": int(is_flip.sum()),
            "ndcg_clean_labels": ndcg10(all_rows, y_clean),
            "ndcg_noisy": ndcg10(all_rows, y),
            "ndcg_drop_flips": ndcg10(np.flatnonzero(~is_flip), y),
            "ndcg_drop_random": float(
                np.mean([ndcg10(rng.permutation(n)[k_drop:], y) for _ in range(5)])
            ),
        }
        for name, s in scores.items():
            order = np.argsort(-s, kind="stable")
            top = order[:k_drop]
            r[name] = {
                "auroc": roc_auc_score(is_flip, s),
                "precision": float(is_flip[top].mean()),
                "recall": float(is_flip[top].sum() / is_flip.sum()),
                "ndcg_after_drop": ndcg10(order[k_drop:], y),
            }
        rows.append(r)
        print(seed, json.dumps(r), flush=True)

    def mean(*path):
        vals = rows
        for p in path:
            vals = [v[p] for v in vals]
        return round(float(np.mean(vals)), 4)

    report["mean_over_seeds"] = {
        k: mean(k)
        for k in (
            "n_flipped",
            "ndcg_clean_labels",
            "ndcg_noisy",
            "ndcg_drop_flips",
            "ndcg_drop_random",
        )
    } | {
        s: {m: mean(s, m) for m in ("auroc", "precision", "recall", "ndcg_after_drop")}
        for s in ("oof", "si+val", "cleanlab")
    }
    report["runs"] = rows
    print(json.dumps(report["mean_over_seeds"], indent=1))
    (data_root() / "p4_retrieval.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
