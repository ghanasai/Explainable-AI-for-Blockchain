"""Train the GAT classifier and produce evaluation metrics + plots."""
import os
import json
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc,
)

from model import GAT

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def train_model(data, feature_dim, epochs=100, lr=0.005, weight_decay=5e-4, device="cpu"):
    model = GAT(in_channels=feature_dim, hidden_channels=64, heads=4, num_classes=2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    x = data.x.to(device)
    edge_index = data.edge_index.to(device)
    y = data.y.to(device)
    train_mask = data.train_mask.to(device)
    test_mask = data.test_mask.to(device)

    # Class weighting to handle illicit << licit imbalance
    n_pos = (y[train_mask] == 1).sum().item()
    n_neg = (y[train_mask] == 0).sum().item()
    weight = torch.tensor([1.0, max(n_neg / max(n_pos, 1), 1.0)], dtype=torch.float, device=device)

    history = {"train_loss": [], "train_f1": [], "test_f1": []}

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        out = model(x, edge_index)
        loss = F.cross_entropy(out[train_mask], y[train_mask], weight=weight)
        loss.backward()
        optimizer.step()

        if epoch % 5 == 0 or epoch == epochs:
            model.eval()
            with torch.no_grad():
                out = model(x, edge_index)
                pred = out.argmax(dim=1)
                train_f1 = f1_score(y[train_mask].cpu(), pred[train_mask].cpu(), zero_division=0)
                test_f1 = f1_score(y[test_mask].cpu(), pred[test_mask].cpu(), zero_division=0)
            history["train_loss"].append(loss.item())
            history["train_f1"].append(train_f1)
            history["test_f1"].append(test_f1)
            print(f"Epoch {epoch:3d} | loss {loss.item():.4f} | "
                  f"train F1 {train_f1:.4f} | test F1 {test_f1:.4f}")

    return model, history


def evaluate(model, data, device="cpu"):
    model.eval()
    x = data.x.to(device)
    edge_index = data.edge_index.to(device)
    y = data.y.to(device)
    test_mask = data.test_mask.to(device)

    with torch.no_grad():
        out = model(x, edge_index)
        probs = F.softmax(out, dim=1)[:, 1]
        pred = out.argmax(dim=1)

    y_true = y[test_mask].cpu().numpy()
    y_pred = pred[test_mask].cpu().numpy()
    y_prob = probs[test_mask].cpu().numpy()

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }

    cm = confusion_matrix(y_true, y_pred)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    metrics["roc_auc"] = roc_auc

    # --- Plots ---
    plt.figure(figsize=(5, 4))
    import seaborn as sns
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Licit", "Illicit"], yticklabels=["Licit", "Illicit"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrix.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "roc_curve.png"), dpi=200)
    plt.close()

    print("Test metrics:", json.dumps(metrics, indent=2))
    return metrics, (y_true, y_pred, y_prob)


def plot_training_curve(history):
    epochs = np.arange(1, len(history["train_f1"]) + 1) * 5
    plt.figure(figsize=(5, 4))
    plt.plot(epochs, history["train_f1"], label="Train F1")
    plt.plot(epochs, history["test_f1"], label="Test F1")
    plt.xlabel("Epoch")
    plt.ylabel("F1 score")
    plt.title("Training Progress")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "training_curve.png"), dpi=200)
    plt.close()
