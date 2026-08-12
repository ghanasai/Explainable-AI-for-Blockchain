"""
XAI layer for the GNN (optimized + cleaner figures).
"""
import os
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import networkx as nx
import shap
from torch_geometric.utils import k_hop_subgraph
from tqdm import tqdm

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

N_SHAP_SAMPLES = 30
N_BACKGROUND = 20
N_HOPS = 2
MAX_SUBGRAPH_NODES = 400
KERNEL_NSAMPLES = 60


def _bounded_subgraph(node_idx, edge_index, num_nodes_total):
    subset, sub_ei, mapping, _ = k_hop_subgraph(
        node_idx, N_HOPS, edge_index, relabel_nodes=True, num_nodes=num_nodes_total
    )
    if subset.numel() > MAX_SUBGRAPH_NODES:
        subset, sub_ei, mapping, _ = k_hop_subgraph(
            node_idx, 1, edge_index, relabel_nodes=True, num_nodes=num_nodes_total
        )
    if subset.numel() > MAX_SUBGRAPH_NODES:
        others = subset[subset != node_idx]
        perm = torch.randperm(others.numel())[: MAX_SUBGRAPH_NODES - 1]
        kept = torch.cat([torch.tensor([node_idx]), others[perm]])
        kept_set = set(kept.tolist())
        id_map = {orig: i for i, orig in enumerate(kept.tolist())}
        src, dst = edge_index
        mask = torch.tensor([
            (s.item() in kept_set) and (d.item() in kept_set) for s, d in zip(src, dst)
        ])
        f_src, f_dst = src[mask], dst[mask]
        new_src = torch.tensor([id_map[s.item()] for s in f_src])
        new_dst = torch.tensor([id_map[d.item()] for d in f_dst])
        sub_ei = torch.stack([new_src, new_dst])
        subset = kept
        mapping = torch.tensor([id_map[node_idx]])
    local_pos = int(mapping[0].item()) if mapping.numel() > 0 else 0
    return subset, sub_ei, local_pos


def run_shap(model, data, feature_cols, device="cpu",
             n_samples=N_SHAP_SAMPLES, n_background=N_BACKGROUND):
    model.eval()
    x_full = data.x.to(device)
    edge_index = data.edge_index.to(device)
    num_nodes_total = data.num_nodes
    test_idx = data.test_mask.nonzero(as_tuple=True)[0].cpu().numpy()

    rng = np.random.default_rng(42)
    sample_idx = rng.choice(test_idx, size=min(n_samples, len(test_idx)), replace=False)
    bg_idx = rng.choice(test_idx, size=min(n_background, len(test_idx)), replace=False)
    background = x_full[bg_idx].cpu().numpy()

    def make_predict_fn(node_idx):
        subset, sub_ei, local_pos = _bounded_subgraph(node_idx, edge_index, num_nodes_total)
        sub_x_base = x_full[subset].clone()

        def predict_fn(x_perturbed_batch):
            outs = []
            with torch.no_grad():
                for row in x_perturbed_batch:
                    sub_x = sub_x_base.clone()
                    sub_x[local_pos] = torch.tensor(row, dtype=torch.float, device=device)
                    out = model(sub_x, sub_ei)
                    prob = F.softmax(out, dim=1)[local_pos, 1].item()
                    outs.append(prob)
            return np.array(outs)
        return predict_fn

    explainer_expected_value = None
    all_shap_values = []
    explained_node_idx = []
    for node_idx in tqdm(sample_idx, desc="SHAP nodes"):
        node_idx = int(node_idx)
        predict_fn = make_predict_fn(node_idx)
        explainer = shap.KernelExplainer(predict_fn, background)
        node_features = x_full[node_idx].cpu().numpy().reshape(1, -1)
        sv = explainer.shap_values(node_features, nsamples=KERNEL_NSAMPLES, silent=True)
        all_shap_values.append(np.array(sv).reshape(-1))
        explained_node_idx.append(node_idx)
        if explainer_expected_value is None:
            explainer_expected_value = explainer.expected_value

    shap_values = np.array(all_shap_values)
    sample_features = x_full[sample_idx].cpu().numpy()

    plt.figure()
    shap.summary_plot(shap_values, sample_features, feature_names=feature_cols,
                       show=False, max_display=15)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "shap_summary.png"), dpi=200, bbox_inches="tight")
    plt.close()

    with torch.no_grad():
        out = model(x_full, edge_index)
        probs = F.softmax(out, dim=1)[:, 1].cpu().numpy()

    # Compute node degrees to pick a richly-connected, illustrative example
    deg = torch.zeros(num_nodes_total, dtype=torch.long)
    src = edge_index[0].cpu()
    deg.scatter_add_(0, src, torch.ones_like(src))
    deg_np = deg.numpy()

    illicit_in_sample = [i for i, n in enumerate(explained_node_idx) if probs[n] > 0.5]
    candidates = illicit_in_sample if illicit_in_sample else list(range(len(explained_node_idx)))
    local_i = max(candidates, key=lambda i: deg_np[explained_node_idx[i]])
    local_node = explained_node_idx[local_i]

    exp = shap.Explanation(
        values=shap_values[local_i],
        base_values=explainer_expected_value,
        data=sample_features[local_i],
        feature_names=feature_cols,
    )
    plt.figure(figsize=(10, 6))
    shap.plots.waterfall(exp, max_display=12, show=False)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "shap_local_explanation.png"), dpi=200, bbox_inches="tight")
    plt.close()

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    ranking = sorted(zip(feature_cols, mean_abs_shap), key=lambda t: -t[1])[:15]
    return ranking, local_node


def visualize_attention(model, data, target_node_idx, device="cpu", k_hop=1):
    model.eval()
    x = data.x.to(device)
    edge_index = data.edge_index.to(device)

    with torch.no_grad():
        _, attn = model(x, edge_index, return_attention=True)
    edge_index_1, alpha_1 = attn["layer1"]
    alpha_1 = alpha_1.mean(dim=1).cpu().numpy()
    ei = edge_index_1.cpu().numpy()

    mask = (ei[0] == target_node_idx) | (ei[1] == target_node_idx)
    sub_edges = ei[:, mask]
    sub_weights = alpha_1[mask]

    G = nx.Graph()
    G.add_node(target_node_idx, target=True)
    for (s, d), w in zip(sub_edges.T, sub_weights):
        other = d if s == target_node_idx else s
        if other == target_node_idx:
            continue
        G.add_node(other, target=False)
        G.add_edge(target_node_idx, other, weight=float(w))

    pos = nx.spring_layout(G, seed=42, k=0.8)
    weights = [G[u][v]["weight"] * 8 for u, v in G.edges()]
    colors = ["#d62728" if G.nodes[n].get("target") else "#1f77b4" for n in G.nodes()]

    plt.figure(figsize=(7, 7))
    nx.draw_networkx_nodes(G, pos, node_color=colors, node_size=350)
    nx.draw_networkx_edges(G, pos, width=weights, alpha=0.7, edge_color="#555555")
    nx.draw_networkx_labels(G, pos, font_size=7)
    plt.title(f"GAT Attention Weights (Neighborhood of Node {target_node_idx})")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "attention_subgraph.png"), dpi=200)
    plt.close()
