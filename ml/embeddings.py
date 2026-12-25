"""Self-supervised random-walk embeddings with protected downstream evaluation."""

import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch_geometric.nn import GCNConv

from ml.gnn_train import ROOT

REPORT = ROOT / "reports/embedding_suite.json"


def load_graph():
    base = ROOT / "data/raw/amlsim/20K_cycle200"
    nodes = pd.read_csv(base / "nodes.csv")
    edges = pd.read_csv(base / "transactions.csv")
    cutoff = float(np.quantile(edges.time, 0.6))
    edges = edges[edges.time <= cutoff]
    adj = [[] for _ in range(len(nodes))]
    for u, v in edges[["sourceNodeId", "targetNodeId"]].itertuples(index=False):
        adj[u].append(v)
        adj[v].append(u)
    idx = np.arange(len(nodes))
    tr, ho = train_test_split(idx, test_size=0.4, stratify=nodes.isFraud, random_state=42)
    va, te = train_test_split(ho, test_size=0.5, stratify=nodes.isFraud.iloc[ho], random_state=42)
    return (
        nodes.isFraud.to_numpy(),
        adj,
        (tr, va, te),
        {
            "cutoff": cutoff,
            "nodes": len(nodes),
            "edges": len(edges),
            "protocol": "random walks use only edges through train cutoff; downstream classifier fit on train mask",
        },
    )


def walks(adj, seed, p=1.0, q=1.0, walks_per_node=2, length=8):
    rng = np.random.default_rng(seed)
    result = []
    for start in range(len(adj)):
        for _ in range(walks_per_node):
            walk = [start]
            for _ in range(length - 1):
                choices = adj[walk[-1]]
                if not choices:
                    break
                if len(walk) == 1:
                    nxt = int(rng.choice(choices))
                else:
                    prev = walk[-2]
                    weights = np.array(
                        [1 / p if x == prev else (1 if x in adj[prev] else 1 / q) for x in choices],
                        dtype=float,
                    )
                    nxt = int(rng.choice(choices, p=weights / weights.sum()))
                walk.append(nxt)
            result.append(walk)
    return result


def train_embedding(adj, seed, p, q, dim=32, epochs=4):
    rng = np.random.default_rng(seed)
    pairs = []
    for walk in walks(adj, seed, p, q):
        for i, u in enumerate(walk):
            for v in walk[max(0, i - 2) : min(len(walk), i + 3)]:
                if u != v:
                    pairs.append((u, v))
    pairs = np.asarray(pairs, dtype=np.int64)
    rng.shuffle(pairs)
    pairs = pairs[:300000]
    n = len(adj)
    emb = torch.nn.Embedding(n, dim)
    ctx = torch.nn.Embedding(n, dim)
    opt = torch.optim.AdamW(list(emb.parameters()) + list(ctx.parameters()), lr=0.01)
    batch = 4096
    start = time.perf_counter()
    for _ in range(epochs):
        for i in range(0, len(pairs), batch):
            b = torch.tensor(pairs[i : i + batch])
            neg = torch.tensor(rng.integers(0, n, len(b)))
            pos = (emb(b[:, 0]) * ctx(b[:, 1])).sum(1)
            negs = (emb(b[:, 0]) * ctx(neg)).sum(1)
            loss = -(F.logsigmoid(pos).mean() + F.logsigmoid(-negs).mean())
            opt.zero_grad()
            loss.backward()
            opt.step()
    return emb.weight.detach().numpy(), time.perf_counter() - start, len(pairs)


class AutoEncoder(torch.nn.Module):
    def __init__(self, features, dim, variational=False):
        super().__init__()
        self.variational = variational
        self.conv1 = GCNConv(features, dim)
        self.mu = GCNConv(dim, dim)
        self.logvar = GCNConv(dim, dim)

    def encode(self, x, edge):
        hidden = torch.relu(self.conv1(x, edge))
        mu = self.mu(hidden, edge)
        if not self.variational:
            return mu, None
        logvar = self.logvar(hidden, edge)
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar), (mu, logvar)


def train_autoencoder(y, adj, split, variational=False, epochs=8):
    n = len(adj)
    edge_pairs = np.array([(u, v) for u, ns in enumerate(adj) for v in ns if u < v], dtype=np.int64)
    edge = torch.tensor(edge_pairs.T, dtype=torch.long)
    x = torch.tensor(
        np.column_stack([np.arange(n) % 8, np.log1p([len(a) for a in adj])]), dtype=torch.float32
    )
    model = AutoEncoder(x.shape[1], 32, variational)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    rng = np.random.default_rng(42)
    start = time.perf_counter()
    for _ in range(epochs):
        z, extra = model.encode(x, edge)
        negative_edges = torch.tensor(
            np.column_stack(
                [rng.integers(0, n, len(edge_pairs)), rng.integers(0, n, len(edge_pairs))]
            ).T,
            dtype=torch.long,
        )
        positive = (z[edge[0]] * z[edge[1]]).sum(1)
        negative = (z[negative_edges[0]] * z[negative_edges[1]]).sum(1)
        loss = -(F.logsigmoid(positive).mean() + F.logsigmoid(-negative).mean())
        if extra is not None:
            mu, logvar = extra
            loss = loss + 0.001 * (-0.5 * torch.mean(1 + logvar - mu.square() - logvar.exp()))
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        z, _ = model.encode(x, edge)
    tr, _, te = split
    scaler = StandardScaler().fit(z[tr].numpy())
    clf = LogisticRegression(class_weight="balanced", max_iter=200, random_state=42).fit(
        scaler.transform(z[tr].numpy()), y[tr]
    )
    p = clf.predict_proba(scaler.transform(z[te].numpy()))[:, 1]
    return {
        "architecture": "vgae" if variational else "gae",
        "training_seconds": time.perf_counter() - start,
        "downstream": {
            "pr_auc": float(average_precision_score(y[te], p)),
            "roc_auc": float(roc_auc_score(y[te], p)),
        },
    }


def evaluate(z, y, split):
    tr, _, te = split
    model = LogisticRegression(class_weight="balanced", max_iter=200, random_state=42).fit(
        StandardScaler().fit_transform(z[tr]), y[tr]
    )
    p = model.predict_proba(StandardScaler().fit(z[tr]).transform(z[te]))[:, 1]
    return {
        "pr_auc": float(average_precision_score(y[te], p)),
        "roc_auc": float(roc_auc_score(y[te], p)),
    }


def main():
    y, adj, split, info = load_graph()
    results = {"dataset": "ibm_amlsim_20k_cycle200", "split": info, "models": []}
    for name, p, q in [("deepwalk", 1.0, 1.0), ("node2vec_biased", 1.0, 0.5)]:
        z, seconds, pairs = train_embedding(adj, 42, p, q)
        tr, _, te = split
        scaler = StandardScaler().fit(z[tr])
        clf = LogisticRegression(class_weight="balanced", max_iter=200, random_state=42).fit(
            scaler.transform(z[tr]), y[tr]
        )
        prob = clf.predict_proba(scaler.transform(z[te]))[:, 1]
        results["models"].append(
            {
                "architecture": name,
                "embedding_dim": z.shape[1],
                "pairs": pairs,
                "training_seconds": seconds,
                "downstream": {
                    "pr_auc": float(average_precision_score(y[te], prob)),
                    "roc_auc": float(roc_auc_score(y[te], prob)),
                },
            }
        )
    results["models"].extend(
        [train_autoencoder(y, adj, split, False), train_autoencoder(y, adj, split, True)]
    )
    REPORT.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
