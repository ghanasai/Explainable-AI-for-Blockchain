import os
import json
import torch

from data_prep import load_elliptic
from train import train_model, evaluate, plot_training_curve, RESULTS_DIR
from explain import run_shap, visualize_attention

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    data, feature_cols = load_elliptic()

    model, history = train_model(data, feature_dim=data.x.shape[1], epochs=100, device=device)
    plot_training_curve(history)

    metrics, (y_true, y_pred, y_prob) = evaluate(model, data, device=device)

    print("\nRunning SHAP explanation (this can take several minutes)...")
    top_features, local_node_idx = run_shap(model, data, feature_cols, device=device)

    print("\nVisualizing GAT attention weights...")
    visualize_attention(model, data, target_node_idx=local_node_idx, device=device)

    all_results = {
        "metrics": metrics,
        "top_shap_features": [{"feature": f, "mean_abs_shap": float(v)} for f, v in top_features],
        "num_nodes": data.num_nodes,
        "num_edges": data.num_edges,
        "num_features": data.x.shape[1],
        "num_train": int(data.train_mask.sum()),
        "num_test": int(data.test_mask.sum()),
    }

    with open(os.path.join(RESULTS_DIR, "metrics.json"), "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\nDone. All metrics saved to {os.path.join(RESULTS_DIR, 'metrics.json')}")
    print(f"All plots saved to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
