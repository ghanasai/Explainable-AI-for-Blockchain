# Explainable AI for Blockchain — GNN + SHAP + Attention on the Elliptic Dataset

This project trains a Graph Attention Network (GAT) to classify Bitcoin
transactions as licit/illicit using the real, public **Elliptic dataset**,
then explains its predictions using SHAP (feature-level) and GAT attention
weights (graph-level).

## 1. Get the dataset (real, public, ~5 min)

1. Go to Kaggle: search **"Elliptic Data Set"** (by ellipticco), or use this
   direct search URL: https://www.kaggle.com/datasets/ellipticco/elliptic-data-set
2. Download the zip. It contains 3 files:
   - `elliptic_txs_features.csv`
   - `elliptic_txs_classes.csv`
   - `elliptic_txs_edgelist.csv`
3. Put all three files into the `data/` folder of this project (unzipped,
   directly, no subfolder).

(If you have a Kaggle API token set up, you can instead run
`kaggle datasets download -d ellipticco/elliptic-data-set -p data --unzip`.)

## 2. Set up your Python environment (in VS Code terminal)

```bash
cd blockchain-xai-gnn
python -m venv venv
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

pip install -r requirements.txt
```

> Note: `torch_geometric` install can occasionally be finicky depending on
> your OS/CUDA. If `pip install torch_geometric` fails, first install torch
> alone (`pip install torch`), confirm `python -c "import torch;
> print(torch.__version__)"`, then install torch_geometric matching that
> version — see https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html

## 3. Run everything

```bash
python src/main.py
```

This will:
1. Load and preprocess the Elliptic graph (temporal train/test split — train
   on time steps 1–34, test on 35–49, the standard protocol used in the
   original Elliptic paper)
2. Train a 2-layer GAT for illicit/licit classification
3. Evaluate it (accuracy, precision, recall, F1, confusion matrix, ROC curve)
4. Run SHAP (perturbation-based, `KernelExplainer` on a sample of test
   nodes) to get global + local feature importance
5. Extract and visualize GAT attention weights on a sample subgraph
   (illustrating which neighbor transactions most influenced a specific
   prediction)

All numeric results go to `results/metrics.json`. All plots (training curve,
confusion matrix, ROC curve, SHAP summary, SHAP local explanation, attention
subgraph) are saved as PNGs in `results/`.

Runtime: ~10–20 minutes on CPU for the full pipeline (SHAP on GNNs is the
slow part — the script only samples 100 test nodes for SHAP by default;
adjust `N_SHAP_SAMPLES` in `src/explain.py` if you want more/fewer).

## 4. What to send back to me

Once it finishes, just share (paste path, upload, or copy values from):
- `results/metrics.json`
- All PNGs in `results/`

I'll write the full Springer LNCS paper directly around these real numbers
and plots.

## Project structure

```
blockchain-xai-gnn/
├── data/                      <- put the 3 Elliptic CSVs here
├── results/                   <- outputs land here
├── src/
│   ├── data_prep.py           <- load CSVs, build PyG graph, temporal split
│   ├── model.py                <- GAT architecture
│   ├── train.py                <- training loop + evaluation + plots
│   ├── explain.py              <- SHAP + attention visualization
│   └── main.py                 <- orchestrates the full pipeline
├── requirements.txt
└── README.md
```
