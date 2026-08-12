"""
Load the Elliptic Bitcoin dataset and build a PyTorch Geometric graph.

Expected files in ../data (relative to this file's parent's parent):
    elliptic_txs_features.csv   (no header; col0=txId, col1=time_step, rest=166 features)
    elliptic_txs_classes.csv    (header: txId,class ; class in {'1','2','unknown'})
    elliptic_txs_edgelist.csv   (header: txId1,txId2)

Label convention used downstream:
    1 = illicit
    0 = licit
    (unknown-labeled nodes are excluded from supervised train/test, but kept
     in the graph for message passing)
"""
import os
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def load_elliptic(data_dir: str = DATA_DIR):
    feat_path = os.path.join(data_dir, "elliptic_txs_features.csv")
    class_path = os.path.join(data_dir, "elliptic_txs_classes.csv")
    edge_path = os.path.join(data_dir, "elliptic_txs_edgelist.csv")

    for p in [feat_path, class_path, edge_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"Missing {p}. Download the Elliptic dataset from Kaggle and "
                f"place the 3 CSVs into the data/ folder. See README.md."
            )

    # Features: no header in the original release
    feats = pd.read_csv(feat_path, header=None)
    n_feat_cols = feats.shape[1] - 2
    feats.columns = ["txId", "time_step"] + [f"feat_{i}" for i in range(1, n_feat_cols + 1)]

    classes = pd.read_csv(class_path)
    classes.columns = ["txId", "class"]

    edges = pd.read_csv(edge_path)
    edges.columns = ["txId1", "txId2"]

    df = feats.merge(classes, on="txId", how="left")

    # Map labels: '1' -> illicit -> 1, '2' -> licit -> 0, 'unknown' -> -1
    label_map = {"1": 1, "2": 0, "unknown": -1}
    df["label"] = df["class"].map(label_map)
    df["label"] = df["label"].fillna(-1).astype(int)

    # Build contiguous node index
    tx_id_to_idx = {tx: i for i, tx in enumerate(df["txId"].values)}
    df["node_idx"] = df["txId"].map(tx_id_to_idx)

    feature_cols = [c for c in df.columns if c.startswith("feat_")]
    x = torch.tensor(df[feature_cols].values, dtype=torch.float)

    y = torch.tensor(df["label"].values, dtype=torch.long)
    time_step = torch.tensor(df["time_step"].values, dtype=torch.long)

    # Build edge_index, dropping edges referencing unknown/missing tx ids
    src = edges["txId1"].map(tx_id_to_idx)
    dst = edges["txId2"].map(tx_id_to_idx)
    valid = src.notna() & dst.notna()
    src = src[valid].astype(int).values
    dst = dst[valid].astype(int).values
    # Make undirected for message passing
    edge_index = torch.tensor(
        np.concatenate([np.stack([src, dst]), np.stack([dst, src])], axis=1),
        dtype=torch.long,
    )

    data = Data(x=x, edge_index=edge_index, y=y)
    data.time_step = time_step
    data.tx_id = torch.tensor(df["txId"].values, dtype=torch.long)

    # Standard Elliptic temporal split: train on steps 1-34, test on 35-49
    labeled_mask = y != -1
    train_mask = labeled_mask & (time_step <= 34)
    test_mask = labeled_mask & (time_step > 34)

    data.train_mask = train_mask
    data.test_mask = test_mask

    print(f"Loaded graph: {data.num_nodes} nodes, {data.num_edges} edges, "
          f"{n_feat_cols} features")
    print(f"Labeled nodes: {labeled_mask.sum().item()} "
          f"(illicit={int((y==1).sum())}, licit={int((y==0).sum())})")
    print(f"Train nodes: {int(train_mask.sum())}, Test nodes: {int(test_mask.sum())}")

    return data, feature_cols


if __name__ == "__main__":
    data, feature_cols = load_elliptic()
    print(data)
