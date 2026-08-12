# Explainable AI for Blockchain 🔗🧠

## Graph Attention Network Framework with SHAP and Attention-Based Interpretability for Illicit Transaction Detection

This project presents an **Explainable Artificial Intelligence (XAI) framework for blockchain transaction analysis** that combines **Graph Neural Networks (GNNs)**, **Graph Attention Networks (GATs)**, and **SHAP-based explanations** to detect potentially illicit cryptocurrency transactions while providing interpretable explanations for model predictions.

The objective is not only to identify suspicious transactions but also to make the predictions of the deep learning model more **transparent, interpretable, and trustworthy**.

---

## 🎯 Project Objective

Blockchain networks contain large volumes of transaction data represented naturally as graphs. Although deep learning models can detect suspicious transaction patterns, their predictions are often difficult to interpret.

This project addresses that limitation by developing an explainable graph-based framework that:

- Detects illicit blockchain transactions.
- Models relationships between transactions using graph structures.
- Uses Graph Attention Networks to learn transaction relationships.
- Provides attention-based explanations for important neighboring transactions.
- Uses SHAP to explain feature-level contributions.
- Generates visual explanations for individual predictions.
- Improves transparency of AI-based blockchain fraud detection.

---

## 🧠 Proposed Framework

The overall pipeline follows:

```text
Blockchain Transaction Dataset
            ↓
     Data Preprocessing
            ↓
      Graph Construction
            ↓
   Graph Attention Network
            ↓
 Transaction Classification
            ↓
   ┌────────┴─────────┐
   ↓                  ↓
SHAP Explanation   Attention Analysis
   ↓                  ↓
Feature-Level      Graph-Level
Explanation        Explanation
   └────────┬─────────┘
            ↓
   Explainable Prediction
```

---

## 📊 Dataset

The project uses the **Elliptic Bitcoin Transaction Dataset**, which represents Bitcoin transactions as a graph.

The dataset contains:

- Transaction features
- Transaction relationships/edges
- Transaction class labels
- Licit transactions
- Illicit transactions
- Unknown/unlabelled transactions

> **Note:** The complete `elliptic_txs_features.csv` dataset is not included in this GitHub repository because its size exceeds GitHub's standard file-size limit.

Users should obtain the dataset separately and place:

```text
elliptic_txs_features.csv
```

inside the:

```text
data/
```

directory before running the complete pipeline.

---

## 🏗️ Project Structure

```text
Explainable-AI-for-Blockchain/
│
├── data/
│   ├── elliptic_txs_classes.csv
│   └── elliptic_txs_edgelist.csv
│
├── src/
│   ├── data_prep.py
│   ├── model.py
│   ├── train.py
│   ├── explain.py
│   └── main.py
│
├── results/
│   ├── attention_subgraph.png
│   ├── confusion_matrix.png
│   ├── metrics.json
│   ├── roc_curve.png
│   ├── shap_local_explanation.png
│   ├── shap_summary.png
│   └── training_curve.png
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ Methodology

### 1. Data Preprocessing

Blockchain transaction data is loaded and transformed into a graph-compatible representation.

Transactions represent **nodes**, while relationships between transactions form **edges**.

### 2. Graph Construction

The Elliptic transaction network is represented as:

```text
G = (V, E)
```

where:

- `V` represents blockchain transactions.
- `E` represents relationships between transactions.

Each transaction contains associated feature information used during model training.

### 3. Graph Attention Network

A **Graph Attention Network (GAT)** is used to learn representations of blockchain transactions.

Unlike conventional graph models, GAT assigns different importance weights to neighboring nodes through an **attention mechanism**.

This allows the model to identify which neighboring transactions contribute most strongly to a classification.

### 4. Transaction Classification

The trained model classifies transactions based on graph structure and transaction features.

The primary objective is to distinguish between legitimate and potentially illicit blockchain activity.

### 5. SHAP-Based Explainability

**SHAP (SHapley Additive exPlanations)** is used to interpret feature-level model behavior.

SHAP helps identify:

- Features that increase illicit-transaction probability.
- Features that decrease illicit-transaction probability.
- Globally important features.
- Feature contributions for individual predictions.

### 6. Attention-Based Interpretability

Attention weights learned by the GAT model provide another level of interpretability.

They help identify which neighboring transactions receive greater attention when the model makes a prediction.

This provides **graph-level interpretability** in addition to SHAP's feature-level explanations.

---

## 📈 Results and Visualizations

The project automatically generates several evaluation and explainability outputs.

### Confusion Matrix

![Confusion Matrix](results/confusion_matrix.png)

The confusion matrix provides a detailed view of correct and incorrect transaction classifications.

### ROC Curve

![ROC Curve](results/roc_curve.png)

The ROC curve evaluates the model's ability to distinguish between transaction classes across different classification thresholds.

### Training Performance

![Training Curve](results/training_curve.png)

The training curve provides insight into model learning and convergence.

### SHAP Global Explanation

![SHAP Summary](results/shap_summary.png)

The SHAP summary visualization identifies features with the greatest overall influence on model predictions.

### SHAP Local Explanation

![SHAP Local Explanation](results/shap_local_explanation.png)

Local SHAP explanations demonstrate why the model produced a particular prediction for an individual blockchain transaction.

### Attention-Based Transaction Explanation

![Attention Subgraph](results/attention_subgraph.png)

The attention subgraph visualizes influential transaction relationships identified through the Graph Attention Network.

---

## 🛠️ Technologies Used

- Python
- PyTorch
- Graph Neural Networks
- Graph Attention Networks
- SHAP
- Network/Graph Analysis
- Scikit-learn
- NumPy
- Pandas
- Matplotlib

---

## 🚀 Installation

### 1. Clone the Repository

```bash
git clone https://github.com/ghanasai/Explainable-AI-for-Blockchain.git
```

Move into the project:

```bash
cd Explainable-AI-for-Blockchain
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the Dataset

Download the required Elliptic transaction dataset and place the required files inside:

```text
data/
```

The large feature file should be located at:

```text
data/elliptic_txs_features.csv
```

### 5. Run the Project

```bash
python src/main.py
```

---

## 🔍 Why Explainable AI?

AI models used for financial crime and blockchain analysis should provide more than a binary prediction.

A prediction such as:

```text
Transaction → Illicit
```

provides limited insight.

An explainable framework instead aims to answer:

```text
Transaction → Illicit

Why?

→ Which transaction features influenced the decision?
→ Which neighboring transactions influenced the model?
→ How strongly did individual features contribute?
→ What graph relationships were considered important?
```

Combining **GAT attention mechanisms with SHAP** therefore provides complementary levels of model interpretation.

---

## 🔬 Research Significance

The project explores the intersection of:

**Blockchain Analytics + Graph Neural Networks + Explainable Artificial Intelligence**

The framework demonstrates how explainability techniques can be integrated with graph-based deep learning models to improve the transparency of AI-assisted blockchain transaction analysis.

Potential applications include:

- Cryptocurrency transaction monitoring
- Blockchain fraud detection
- Anti-money-laundering analytics
- Financial crime investigation
- Explainable financial AI
- Blockchain risk assessment

---

## 👥 Authors

**Ghana Sai Reddy Kodumuru**  
Symbiosis Institute of Technology, Hyderabad Campus  
Symbiosis International (Deemed University), Hyderabad, India

**Rajanikanth Aluvalu**  
Symbiosis Institute of Technology, Hyderabad Campus  
Symbiosis International (Deemed University), Hyderabad, India

**Mallellu Sai Prashanth**  
Symbiosis Institute of Technology, Hyderabad Campus  
Symbiosis International (Deemed University), Hyderabad, India

---

## 📄 Research Work

**Title:**  
*Explainable AI for Blockchain: A Graph Attention Network Framework with SHAP and Attention-Based Interpretability for Illicit Transaction Detection*

This repository contains the implementation, experimental outputs, and explainability visualizations associated with the research work.

---

## ⚠️ Disclaimer

This project is intended for **academic and research purposes**. Predictions generated by the model should not be treated as definitive evidence of illicit financial activity without appropriate investigation and domain-specific validation.

---

## ⭐ Support

If you find this project useful for research or learning, consider starring the repository.

**Repository:**  
`github.com/ghanasai/Explainable-AI-for-Blockchain`
