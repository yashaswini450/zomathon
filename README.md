# 🍱 Zomathon PS2 — Cart-Stage Add-On Recommendation Engine

A context-aware, persona-driven recommendation system that suggests complementary items to users during the cart stage on Zomato.

## 🏗️ Architecture

**DeepFM (Deep Factorization Machine)** trained on 1.6M enriched interactions.

| Component | Description |
|---|---|
| **Sparse Features** | Persona, Dietary Pref, Meal Type, Weather, Occasion, Item Category, Hour, Day, Missing Category |
| **Dense Features** | Item Price, Cart Item Count, Cart Total Value |
| **Semantic Embeddings** | 384-dim vectors from `all-MiniLM-L6-v2` for item complementarity |
| **XAI Engine** | Multi-factor reasoning engine for human-readable explanations |

## 📂 Project Structure

```
src/
├── generate_data.py        # Synthetic data generator (multi-core)
├── ai_edge_embeddings.py   # Semantic embedding generator
├── train_model_v2.py       # DeepFM training pipeline
├── explain_ai.py           # XAI Reasoning Engine
└── interactive_demo.py     # Interactive CLI demo

data/                       # Generated datasets & embeddings
models/                     # Trained model weights & preprocessors
submission/                 # System design & business impact docs
```

## 🚀 Quick Start

```bash
# 1. Setup
python -m venv venv && source venv/bin/activate
pip install pandas numpy torch scikit-learn sentence-transformers tqdm faker

# 2. Generate Data
python src/generate_data.py

# 3. Generate Embeddings
python src/ai_edge_embeddings.py

# 4. Train Model
python src/train_model_v2.py

# 5. Play with the model!
python src/interactive_demo.py
```

## 📊 Results

| Metric | Value |
|---|---|
| **Val AUC** | 0.697 |
| **Projected AOV Lift** | ₹7.2 - ₹15.0 per order |
| **Projected Attach Rate** | 28% (vs 12% baseline) |
