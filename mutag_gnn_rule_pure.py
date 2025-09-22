#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MUTAG (chemical compounds) × GIN (pure PyTorch; no torch-sparse / PyG / RDKit)

- Downloads and parses MUTAG from TU Graph Kernel datasets (MUTAG.zip).
- Graph classification (mutagenic: +1 vs -1 -> {1,0}).
- Baseline: ERM (CE).
- Proposed: ERM + λ_t * clip( KL(pθ || r_struct), c ), where r_struct is a class
  prior computed from simple structure stats S(G) = [
    #nodes, #edges, avg_deg, hetero_ratio, num_6cycles ] learned on labeled subset.
- Ramp-up during the first ramp_frac of epochs. Inference does NOT use rules.
- Plots: mean ± std shaded bands in requested colors.

Deps: torch, numpy, matplotlib, networkx, requests
"""

import os, io, zipfile, argparse, random, json, math, requests
import numpy as np
import networkx as nx
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

# ---- Colors (requested) ----
C_BASE = (135/255, 206/255, 235/255)  # light blue: ERM
C_RULE = (244/255, 164/255,  96/255)  # light orange: Rule
C_AUX  = (60/255, 179/255, 113/255)   # light green (spare)

MUTAG_URL = "https://www.chrsmrrs.com/graphkerneldatasets/MUTAG.zip"

# ---------------- Utilities ----------------
def set_seed(s):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def linear_rampup(epoch_idx, ramp_epochs):
    if ramp_epochs <= 0: return 1.0
    return min(1.0, float(epoch_idx+1)/float(ramp_epochs))

def clipped(x, c):
    return torch.clamp(x, max=c)

# ---------------- Data loading (MUTAG.zip) ----------------
def ensure_mutag(root):
    """
    Returns:
      graphs: list of dict {x, edge_index, y, S}
      n_classes: 2
      in_dim: node feature dimension (one-hot over node labels)
    """
    os.makedirs(root, exist_ok=True)
    zip_path = os.path.join(root, "MUTAG.zip")
    if not os.path.exists(zip_path):
        print(f"Downloading MUTAG.zip to {zip_path} ...")
        r = requests.get(MUTAG_URL, timeout=60)
        r.raise_for_status()
        with open(zip_path, "wb") as f:
            f.write(r.content)

    with zipfile.ZipFile(zip_path, "r") as zf:
        def read_txt(name):
            with zf.open(f"MUTAG/{name}") as f:
                return f.read().decode("utf-8").strip().splitlines()
        A_lines  = read_txt("MUTAG_A.txt")                    # edges (u,v) global 1-based
        GI_lines = read_txt("MUTAG_graph_indicator.txt")      # node_id -> graph_id
        GL_lines = read_txt("MUTAG_graph_labels.txt")         # graph_id -> label (+1/-1)
        NL_lines = read_txt("MUTAG_node_labels.txt")          # node_id -> categorical label (int)
        # edge labels may exist, but we don't need them here

    node2graph = np.array([int(x) for x in GI_lines], dtype=np.int64)  # 1..G
    G = int(node2graph.max())
    N = len(node2graph)

    # graph labels: +1/-1 -> map to {1,0}
    raw_lab = np.array([int(x) for x in GL_lines], dtype=np.int64)
    graph_labels = np.where(raw_lab > 0, 1, 0).astype(np.int64)
    assert len(graph_labels) == G

    # node labels => one-hot features
    node_lbl = np.array([int(x) for x in NL_lines], dtype=np.int64)  # starts at 1
    n_cat = int(node_lbl.max())
    X_nodes = np.eye(n_cat, dtype=np.float32)[node_lbl - 1]  # [N, n_cat]

    # edges: convert to 0-based
    edges = []
    for ln in A_lines:
        u, v = ln.strip().split(",")
        u = int(u)-1; v = int(v)-1
        edges.append((u, v))
    edges = np.array(edges, dtype=np.int64)

    # build per-graph tensors + precompute structural stats S(G)
    graphs = []
    for g in range(1, G+1):
        node_idx = np.where(node2graph == g)[0]
        id_map = {int(n): i for i, n in enumerate(node_idx)}
        x = torch.from_numpy(X_nodes[node_idx]).float()
        y = torch.tensor( int(graph_labels[g-1]), dtype=torch.long )

        # edges of this graph
        mask_u = np.isin(edges[:,0], node_idx)
        mask_v = np.isin(edges[:,1], node_idx)
        mask = mask_u & mask_v
        e = edges[mask]
        if e.size > 0:
            u = np.array([id_map[int(a)] for a in e[:,0]], dtype=np.int64)
            v = np.array([id_map[int(b)] for b in e[:,1]], dtype=np.int64)
            # undirected -> bidirected
            uv = np.stack([u, v], axis=1)
            vu = np.stack([v, u], axis=1)
            e2 = np.concatenate([uv, vu], axis=0)
            edge_index = torch.from_numpy(e2.T).long()  # [2, E*2]
        else:
            edge_index = torch.zeros((2,0), dtype=torch.long)

        # --- structural stats S(G) ---
        # undirected edges count
        E_undir = int(e.shape[0])  # each undirected edge listed once in _A
        n_nodes = int(x.size(0))
        avg_deg = (2.0 * E_undir / n_nodes) if n_nodes > 0 else 0.0

        # hetero_ratio: assume majority node label ~ carbon-ish; count non-majority fraction
        labels_local = node_lbl[node_idx]  # 1..n_cat
        # most common id
        if labels_local.size > 0:
            vals, cnts = np.unique(labels_local, return_counts=True)
            majority = vals[np.argmax(cnts)]
            hetero_ratio = float((labels_local != majority).sum() / labels_local.size)
        else:
            hetero_ratio = 0.0

        # num_6cycles via networkx.cycle_basis (undirected simple graph)
        Gnx = nx.Graph()
        Gnx.add_nodes_from(range(n_nodes))
        if e.size > 0:
            Gnx.add_edges_from(list(zip(u, v)))
        cyc_basis = nx.cycle_basis(Gnx)
        num6 = sum(1 for c in cyc_basis if len(c) == 6)

        S = torch.tensor([float(n_nodes), float(E_undir), float(avg_deg),
                          float(hetero_ratio), float(num6)], dtype=torch.float)

        graphs.append({"x": x, "edge_index": edge_index, "y": y, "S": S})

    return graphs, 2, X_nodes.shape[1], 5  # n_classes, in_dim, stat_dim

def stratified_split(graphs, seed, train_ratio=0.7, val_ratio=0.1):
    set_seed(seed)
    y = np.array([int(g["y"].item()) for g in graphs])
    idx = np.arange(len(graphs))
    tr, va, te = [], [], []
    for k in np.unique(y):
        k_idx = idx[y == k]
        np.random.shuffle(k_idx)
        n = len(k_idx)
        n_tr = int(train_ratio * n)
        n_va = int(val_ratio * n)
        tr.extend(k_idx[:n_tr])
        va.extend(k_idx[n_tr:n_tr+n_va])
        te.extend(k_idx[n_tr+n_va:])
    return np.array(tr), np.array(va), np.array(te)

# ---------------- Mini-batch & GIN (pure torch) ----------------
def collate_graphs(graph_list):
    xs, eis, batch, ys, Slist = [], [], [], [], []
    base = 0
    for b, g in enumerate(graph_list):
        x = g["x"]; ei = g["edge_index"]; y = g["y"]; S = g["S"]
        xs.append(x)
        if ei.numel() > 0:
            eis.append(ei + base)
        ys.append(y)
        n = x.size(0)
        batch.append(torch.full((n,), b, dtype=torch.long))
        Slist.append(S)
        base += n
    x = torch.cat(xs, dim=0)
    edge_index = torch.cat(eis, dim=1) if len(eis)>0 else torch.zeros((2,0), dtype=torch.long)
    batch = torch.cat(batch, dim=0)
    y = torch.stack(ys, dim=0)
    S = torch.stack(Slist, dim=0)
    return x, edge_index, batch, y, S

class GINLayer(nn.Module):
    def __init__(self, dim, hidden, eps=0.0):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden)
        )
        self.eps = nn.Parameter(torch.tensor([eps], dtype=torch.float))
    def forward(self, x, edge_index):
        if edge_index.numel() == 0:
            agg = torch.zeros_like(x)
        else:
            src, dst = edge_index[0], edge_index[1]
            agg = torch.zeros_like(x)
            agg.index_add_(0, dst, x[src])
        out = (1 + self.eps) * x + agg
        return self.mlp(out)

class GINNet(nn.Module):
    def __init__(self, in_dim, hidden=64, layers=4, dropout=0.5, n_classes=2):
        super().__init__()
        self.layers = nn.ModuleList()
        dim = in_dim
        for _ in range(layers):
            self.layers.append(GINLayer(dim, hidden))
            dim = hidden
        self.bn = nn.BatchNorm1d(hidden)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, n_classes)
    def forward(self, x, edge_index, batch):
        h = x
        for gin in self.layers:
            h = gin(h, edge_index); h = F.relu(h)
        h = self.bn(h); h = self.dropout(h)
        B = int(batch.max().item()) + 1
        g = torch.zeros((B, h.size(1)), device=h.device)
        g.index_add_(0, batch, h)  # global add pooling
        return self.head(g)

# ---------------- Structure-based rule ----------------
@torch.no_grad()
def fit_rule_gaussians(train_batches, n_classes, device):
    per_class = [[] for _ in range(n_classes)]
    for (x, ei, b, y, S) in train_batches:
        S = S.to(device); y = y.view(-1).to(device)
        for i in range(S.size(0)):
            per_class[int(y[i].item())].append(S[i].detach().cpu().numpy())
    mu = np.zeros((n_classes, S.size(1)), dtype=np.float32)
    var = np.ones((n_classes, S.size(1)), dtype=np.float32)
    for k in range(n_classes):
        if len(per_class[k]) > 0:
            X = np.vstack(per_class[k])
            mu[k]  = X.mean(axis=0)
            var[k] = X.var(axis=0) + 1e-6
    return torch.tensor(mu, device=device), torch.tensor(var, device=device)

def rule_prior_from_stats(S, mu, var):
    # S: [B, stat_dim]; mu/var: [C, stat_dim]
    B = S.size(0); C = mu.size(0); D = S.size(1)
    S_exp = S.unsqueeze(1).expand(B, C, D)
    mu = mu.unsqueeze(0).expand(B, C, D)
    var = var.unsqueeze(0).expand(B, C, D)
    ll = -0.5 * ((S_exp - mu)**2 / var + torch.log(var)).sum(dim=-1)
    r = F.softmax(ll, dim=-1)
    return r

def kl_p_q(p, q, eps=1e-8):
    p = p.clamp(min=eps); q = q.clamp(min=eps)
    return (p * (p.log() - q.log())).sum(dim=-1).mean()

@torch.no_grad()
def accuracy(logits, labels):
    pred = logits.argmax(dim=-1)
    return float((pred == labels).float().mean().item())

@torch.no_grad()
def rule_violation_rate(logits, r_prior):
    pred = logits.argmax(dim=-1)
    rule = r_prior.argmax(dim=-1)
    return float((pred != rule).float().mean().item())

# ---------------- Training utilities ----------------
def make_loader(graphs, indices, batch_size, shuffle, seed):
    idx = list(indices)
    rng = random.Random(seed)
    if shuffle:
        rng.shuffle(idx)
    batches = []
    for i in range(0, len(idx), batch_size):
        gs = [graphs[j] for j in idx[i:i+batch_size]]
        batches.append(collate_graphs(gs))
    return batches

def train_once(args, graphs, n_classes, in_dim, stat_dim, seed, frac):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)
    tr_idx, va_idx, te_idx = stratified_split(graphs, seed)

    # labeled subset on train
    n_lab = max(40, int(len(tr_idx) * (frac/100.0)))
    rng = np.random.RandomState(seed)
    rng.shuffle(tr_idx)
    lab_idx = tr_idx[:n_lab]

    train_batches = make_loader(graphs, lab_idx, args.batch, shuffle=True, seed=seed)
    val_batches   = make_loader(graphs, va_idx,  args.batch, shuffle=False, seed=seed)
    test_batches  = make_loader(graphs, te_idx,  args.batch, shuffle=False, seed=seed)

    mu, var = fit_rule_gaussians(train_batches, n_classes, device)

    results = {}
    for method in ["erm", "rule"]:
        set_seed(seed + (0 if method=="erm" else 123))
        model = GINNet(in_dim, hidden=args.hidden, layers=args.layers,
                       dropout=args.dropout, n_classes=n_classes).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        ramp_epochs = max(1, int(args.epochs * args.ramp_frac))
        best_acc = 0.0; best_state = None

        for ep in range(args.epochs):
            model.train()
            ramp = linear_rampup(ep, ramp_epochs)
            for (x, ei, b, y, S) in train_batches:
                x, ei, b = x.to(device), ei.to(device), b.to(device)
                y, S = y.view(-1).to(device), S.to(device)
                logits = model(x, ei, b)
                sup = F.cross_entropy(logits, y)
                loss = sup
                if method == "rule":
                    p = F.softmax(logits, dim=-1)
                    r_prior = rule_prior_from_stats(S, mu, var)
                    rloss = kl_p_q(p, r_prior)
                    loss = loss + (args.lam * ramp) * clipped(rloss, args.clip_c)
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            # validation
            model.eval()
            with torch.no_grad():
                accs = []
                for (x, ei, b, y, S) in val_batches:
                    x, ei, b = x.to(device), ei.to(device), b.to(device)
                    y, S = y.view(-1).to(device), S.to(device)
                    logits = model(x, ei, b)
                    accs.append(accuracy(logits, y))
                vacc = float(np.mean(accs)) if accs else 0.0
                if vacc > best_acc:
                    best_acc = vacc
                    best_state = {k: v.detach().cpu() for k,v in model.state_dict().items()}
            if (ep+1)%10==0 or ep==0:
                print(f"[{method}] seed={seed} frac={frac}% ep={ep+1}/{args.epochs} val_acc={vacc:.4f} ramp={ramp:.2f}")

        # test
        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            accs, vios = [], []
            for (x, ei, b, y, S) in test_batches:
                x, ei, b = x.to(device), ei.to(device), b.to(device)
                y, S = y.view(-1).to(device), S.to(device)
                logits = model(x, ei, b)
                r_prior = rule_prior_from_stats(S, mu, var)
                accs.append(accuracy(logits, y))
                vios.append(rule_violation_rate(F.softmax(logits, dim=-1), r_prior))
            acc = float(np.mean(accs)) if accs else 0.0
            vio = float(np.mean(vios)) if vios else 0.0
        results[method] = {"Accuracy": acc, "RuleViolation": vio}
    return results

# ---------------- Plot helper (mean ± std shaded) ----------------
def plot_band(xs, mean_std_dict, out_png, ylabel):
    plt.figure()
    for name, (means, stds, col) in mean_std_dict.items():
        means = np.array(means); stds = np.array(stds)
        plt.plot(xs, means, marker="o", linewidth=2.0, label=name, color=col)
        plt.fill_between(xs, means-stds, means+stds, color=col, alpha=0.2)
    all_y = np.concatenate([np.concatenate([np.array(m)-np.array(s), np.array(m)+np.array(s)]) for (m,s,_) in mean_std_dict.values()])
    y0, y1 = float(all_y.min()), float(all_y.max()); span = max(1e-6, y1-y0)
    plt.ylim(y0-0.06*span, y1+0.06*span)
    plt.xlabel("Labeled fraction (%)"); plt.ylabel(ylabel); plt.legend()
    plt.tight_layout(); plt.savefig(out_png, dpi=180); plt.close()

# ---------------- Main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="data/MUTAG_pure")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--seeds", type=str, default="0,1,2,3,4")
    ap.add_argument("--fracs", type=str, default="5,10,20,40,80")
    # rule
    ap.add_argument("--lam", type=float, default=0.2)
    ap.add_argument("--ramp-frac", type=float, default=0.1)
    ap.add_argument("--clip-c", type=float, default=0.5)
    ap.add_argument("--out", type=str, default="artifacts/MUTAG_RULES")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    graphs, n_classes, in_dim, stat_dim = ensure_mutag(args.data)
    print(f"Loaded MUTAG: {len(graphs)} graphs, in_dim={in_dim}, n_classes={n_classes}, stat_dim={stat_dim}")

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()!=""]
    fracs = [int(f) for f in args.fracs.split(",") if f.strip()!=""]

    acc_erm = [[] for _ in fracs]
    acc_rule = [[] for _ in fracs]
    viol_erm = [[] for _ in fracs]
    viol_rule = [[] for _ in fracs]

    for j, frac in enumerate(fracs):
        for sd in seeds:
            res = train_once(args, graphs, n_classes, in_dim, stat_dim, seed=sd, frac=frac)
            acc_erm[j].append(res["erm"]["Accuracy"])
            acc_rule[j].append(res["rule"]["Accuracy"])
            viol_erm[j].append(res["erm"]["RuleViolation"])
            viol_rule[j].append(res["rule"]["RuleViolation"])

    # mean/std & plots
    def ms(vs): return [float(np.mean(v)) for v in vs], [float(np.std(v)) for v in vs]
    acc_erm_m, acc_erm_s = ms(acc_erm); acc_rule_m, acc_rule_s = ms(acc_rule)
    viol_erm_m, viol_erm_s = ms(viol_erm); viol_rule_m, viol_rule_s = ms(viol_rule)

    plot_band(
        fracs,
        {"ERM": (acc_erm_m, acc_erm_s, C_BASE),
         "Rule+Struct": (acc_rule_m, acc_rule_s, C_RULE)},
        os.path.join(args.out, "acc_vs_frac.png"),
        "Accuracy (higher is better)"
    )
    plot_band(
        fracs,
        {"ERM": (viol_erm_m, viol_erm_s, C_BASE),
         "Rule+Struct": (viol_rule_m, viol_rule_s, C_RULE)},
        os.path.join(args.out, "rule_violation_vs_frac.png"),
        "Rule violation rate (lower is better)"
    )

    summary = {
        "fracs": fracs,
        "ACC_ERM_mean": acc_erm_m, "ACC_ERM_std": acc_erm_s,
        "ACC_Rule_mean": acc_rule_m, "ACC_Rule_std": acc_rule_s,
        "Viol_ERM_mean": viol_erm_m, "Viol_ERM_std": viol_erm_s,
        "Viol_Rule_mean": viol_rule_m, "Viol_Rule_std": viol_rule_s
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()

