"""
Zomathon PS2 — V2 Advanced Modeling (DeepFM)
=============================================
This script implements a Deep Factorization Machine (DeepFM) model using PyTorch.
It captures both low-order and high-order feature interactions, including:
1. Sparse Embeddings (User persona, item category, context)
2. Dense Features (Price, cart value)
3. Semantic Embeddings (AI Edge - Item complementary)
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import roc_auc_score, log_loss
import pickle
import os
from tqdm import tqdm

# Settings
DATA_DIR = "data"
MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# ============================================================================
# 1. LOAD DATA & EMBEDDINGS
# ============================================================================

def load_data():
    print("📂 Loading enriched datasets...")
    df_interactions = pd.read_csv(os.path.join(DATA_DIR, "csao_interactions.csv"))
    df_users = pd.read_csv(os.path.join(DATA_DIR, "users.csv"))
    df_menu = pd.read_csv(os.path.join(DATA_DIR, "menu_items.csv"))
    
    with open(os.path.join(DATA_DIR, "item_embeddings.pkl"), "rb") as f:
        embedding_data = pickle.load(f)
    
    return df_interactions, df_users, df_menu, embedding_data

# ============================================================================
# 2. FEATURE ENGINEERING
# ============================================================================

class CSAODataset(Dataset):
    def __init__(self, X_sparse, X_dense, X_semantic, y):
        self.X_sparse = torch.LongTensor(X_sparse)
        self.X_dense = torch.FloatTensor(X_dense)
        self.X_semantic = torch.FloatTensor(X_semantic)
        self.y = torch.FloatTensor(y)
        
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        return self.X_sparse[idx], self.X_dense[idx], self.X_semantic[idx], self.y[idx]

def preprocess_features(df_interactions, df_users, df_menu, embedding_data):
    print("🛠 Preprocessing features for DeepFM...")
    
    # Merge user and item info
    df = df_interactions.merge(df_users[['user_id', 'persona', 'dietary_pref']], on='user_id', how='left')
    # menu_items info already in interactions (price, category, etc.)
    
    # Identify feature types
    sparse_cols = ['persona', 'dietary_pref', 'meal_type', 'weather', 'occasion', 'item_category', 'hour', 'day_of_week', 'missing_category']
    dense_cols = ['item_price', 'cart_item_count', 'cart_total_value']
    
    # Label Encoding for Sparse Features
    encoders = {}
    sparse_dims = []
    X_sparse = []
    
    for col in sparse_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le
        sparse_dims.append(len(le.classes_))
        X_sparse.append(df[col].values)
    
    X_sparse = np.stack(X_sparse, axis=1)
    
    # Normalization for Dense Features
    scaler = StandardScaler()
    X_dense = scaler.fit_transform(df[dense_cols].values)
    
    # Semantic Embeddings (AI Edge)
    # Map item_id -> item_name -> embedding index
    id_to_name = df_menu.set_index('item_id')['item_name'].to_dict()
    
    # Generate semantic features matrix
    embeddings = embedding_data['embeddings']
    item_to_emb_idx = embedding_data['item_to_idx']
    
    X_semantic = []
    for item_id in tqdm(df_interactions['item_id'], desc="Mapping semantic embeddings"):
        name = id_to_name.get(item_id)
        idx = item_to_emb_idx.get(name, 0)
        X_semantic.append(embeddings[idx])
    
    X_semantic = np.array(X_semantic)
    
    y = df['was_added'].values
    
    return X_sparse, X_dense, X_semantic, y, sparse_dims, len(dense_cols), embeddings.shape[1], encoders, scaler

# ============================================================================
# 3. DEEPFM MODEL ARCHITECTURE
# ============================================================================

class DeepFM(nn.Module):
    def __init__(self, sparse_dims, dense_dim, semantic_dim, embed_dim=16, hidden_dims=[128, 64]):
        super(DeepFM, self).__init__()
        self.sparse_dims = sparse_dims
        self.dense_dim = dense_dim
        self.semantic_dim = semantic_dim
        
        # 1. FM Part: First-order (Linear)
        self.linear_sparse = nn.ModuleList([nn.Embedding(d, 1) for d in sparse_dims])
        self.linear_dense = nn.Linear(dense_dim, 1)
        self.linear_semantic = nn.Linear(semantic_dim, 1)
        
        # 2. FM Part: Second-order (Interactions)
        self.embed_sparse = nn.ModuleList([nn.Embedding(d, embed_dim) for d in sparse_dims])
        
        # 3. Deep Part (DNN)
        input_dim = len(sparse_dims) * embed_dim + dense_dim + semantic_dim
        layers = []
        curr_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(curr_dim, h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.2))
            curr_dim = h_dim
        layers.append(nn.Linear(curr_dim, 1))
        self.dnn = nn.Sequential(*layers)
        
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x_sparse, x_dense, x_semantic):
        # 1. FM First-order (Linear)
        linear_out = torch.zeros(x_sparse.size(0), 1).to(DEVICE)
        for i in range(len(self.sparse_dims)):
            linear_out += self.linear_sparse[i](x_sparse[:, i])
        
        linear_out += self.linear_dense(x_dense)
        linear_out += self.linear_semantic(x_semantic)
        
        # 2. FM Second-order (Feature Interactions)
        # Embed sparse features
        embeddings = [self.embed_sparse[i](x_sparse[:, i]) for i in range(len(self.sparse_dims))]
        embeddings = torch.stack(embeddings, dim=1) # (B, F, K)
        
        # Cross interactions: (Sum of E)^2 - Sum of (E^2)
        sum_of_embed = torch.sum(embeddings, dim=1) # (B, K)
        square_of_sum = sum_of_embed * sum_of_embed # (B, K)
        sum_of_square = torch.sum(embeddings * embeddings, dim=1) # (B, K)
        fm_out = 0.5 * torch.sum(square_of_sum - sum_of_square, dim=1, keepdim=True) # (B, 1)
        
        # 3. Deep Part
        # Flatten embeddings and concat with dense
        flat_embed = embeddings.view(x_sparse.size(0), -1)
        dnn_input = torch.cat([flat_embed, x_dense, x_semantic], dim=1)
        dnn_out = self.dnn(dnn_input)
        
        # Final output
        y_out = linear_out + fm_out + dnn_out
        return self.sigmoid(y_out)

# ============================================================================
# 4. TRAINING & EVALUATION
# ============================================================================

def train_model():
    df_interactions, df_users, df_menu, embedding_data = load_data()
    
    # Use up to 500K records for training speed
    if len(df_interactions) > 500000:
        print("💡 Sampling 500K records for training...")
        df_interactions = df_interactions.sample(500000, random_state=42)
        
    X_sparse, X_dense, X_semantic, y, sparse_dims, n_dense, n_semantic, encoders, scaler = preprocess_features(
        df_interactions, df_users, df_menu, embedding_data
    )
    
    # Temporal split (80/20 using order ordering)
    split_idx = int(len(y) * 0.8)
    train_ds = CSAODataset(X_sparse[:split_idx], X_dense[:split_idx], X_semantic[:split_idx], y[:split_idx])
    test_ds = CSAODataset(X_sparse[split_idx:], X_dense[split_idx:], X_semantic[split_idx:], y[split_idx:])
    
    train_loader = DataLoader(train_ds, batch_size=1024, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=4096, shuffle=False)
    
    model = DeepFM(sparse_dims, n_dense, n_semantic, embed_dim=32, hidden_dims=[256, 128, 64]).to(DEVICE)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.002, weight_decay=1e-5)
    
    epochs = 8
    print("\n🚀 Training DeepFM V3 on Realistic Dataset...")
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for x_s, x_d, x_sem, y_true in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            x_s, x_d, x_sem, y_true = x_s.to(DEVICE), x_d.to(DEVICE), x_sem.to(DEVICE), y_true.to(DEVICE)
            
            optimizer.zero_grad()
            y_pred = model(x_s, x_d, x_sem).squeeze()
            loss = criterion(y_pred, y_true)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        # Validation
        model.eval()
        all_preds = []
        all_trues = []
        with torch.no_grad():
            for x_s, x_d, x_sem, y_true in test_loader:
                x_s, x_d, x_sem = x_s.to(DEVICE), x_d.to(DEVICE), x_sem.to(DEVICE)
                y_pred = model(x_s, x_d, x_sem).squeeze()
                all_preds.extend(y_pred.cpu().numpy())
                all_trues.extend(y_true.numpy())
        
        auc = roc_auc_score(all_trues, all_preds)
        print(f"   Epoch {epoch+1} Loss: {total_loss/len(train_loader):.4f} | Val AUC: {auc:.4f}")

    # ============================================================
    # COMPREHENSIVE EVALUATION METRICS
    # ============================================================
    print("\n📊 Computing Detailed Evaluation Metrics...")
    
    all_preds = np.array(all_preds)
    all_trues = np.array(all_trues)
    
    # 1. AUC
    final_auc = roc_auc_score(all_trues, all_preds)
    
    # 2. Binary classification metrics at threshold 0.5
    binary_preds = (all_preds > 0.5).astype(int)
    from sklearn.metrics import precision_score, recall_score, f1_score, log_loss
    precision = precision_score(all_trues, binary_preds, zero_division=0)
    recall = recall_score(all_trues, binary_preds, zero_division=0)
    f1 = f1_score(all_trues, binary_preds, zero_division=0)
    logloss = log_loss(all_trues, all_preds)
    
    # 3. Ranking metrics: Precision@K, Recall@K, NDCG@K
    # Group by order_id (use test split of the interactions)
    test_interactions = df_interactions.iloc[split_idx:].copy()
    test_interactions["pred_score"] = all_preds
    test_interactions["label"] = all_trues
    
    def precision_at_k(group, k=5):
        top_k = group.nlargest(k, "pred_score")
        return top_k["label"].mean()
    
    def recall_at_k(group, k=5):
        n_relevant = group["label"].sum()
        if n_relevant == 0: return 0.0
        top_k = group.nlargest(k, "pred_score")
        return top_k["label"].sum() / n_relevant
    
    def ndcg_at_k(group, k=10):
        top_k = group.nlargest(k, "pred_score")
        relevances = top_k["label"].values
        # DCG
        dcg = sum(rel / np.log2(i + 2) for i, rel in enumerate(relevances))
        # Ideal DCG
        ideal_rels = sorted(group["label"].values, reverse=True)[:k]
        idcg = sum(rel / np.log2(i + 2) for i, rel in enumerate(ideal_rels))
        return dcg / idcg if idcg > 0 else 0.0
    
    order_groups = test_interactions.groupby("order_id")
    
    p_at_3 = order_groups.apply(lambda g: precision_at_k(g, 3)).mean()
    p_at_5 = order_groups.apply(lambda g: precision_at_k(g, 5)).mean()
    r_at_5 = order_groups.apply(lambda g: recall_at_k(g, 5)).mean()
    r_at_10 = order_groups.apply(lambda g: recall_at_k(g, 10)).mean()
    ndcg_5 = order_groups.apply(lambda g: ndcg_at_k(g, 5)).mean()
    ndcg_10 = order_groups.apply(lambda g: ndcg_at_k(g, 10)).mean()
    
    results = {
        "model": "DeepFM V3",
        "dataset": "V3 Realistic (500K orders, 1.57M interactions)",
        "auc": round(float(final_auc), 4),
        "log_loss": round(float(logloss), 4),
        "precision_0.5": round(float(precision), 4),
        "recall_0.5": round(float(recall), 4),
        "f1_0.5": round(float(f1), 4),
        "precision_at_3": round(float(p_at_3), 4),
        "precision_at_5": round(float(p_at_5), 4),
        "recall_at_5": round(float(r_at_5), 4),
        "recall_at_10": round(float(r_at_10), 4),
        "ndcg_at_5": round(float(ndcg_5), 4),
        "ndcg_at_10": round(float(ndcg_10), 4),
    }

    
    print("\n" + "=" * 50)
    print("📊 EVALUATION RESULTS (DeepFM V3)")
    print("=" * 50)
    for k, v in results.items():
        print(f"   {k:>18}: {v}")
    print("=" * 50)
    
    # Save results
    import json
    with open(os.path.join(DATA_DIR, "evaluation_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Save model & preprocessor
    torch.save(model.state_dict(), os.path.join(MODELS_DIR, "deepfm_v2.pth"))
    
    preprocessor = {
        "encoders": encoders,
        "scaler": scaler,
        "sparse_dims": sparse_dims,
        "n_dense": n_dense,
        "n_semantic": n_semantic,
        "sparse_cols": ['persona', 'dietary_pref', 'meal_type', 'weather', 'occasion', 'item_category', 'hour', 'day_of_week', 'missing_category'],
        "dense_cols": ['item_price', 'cart_item_count', 'cart_total_value']
    }
    with open(os.path.join(MODELS_DIR, "preprocessor_v2.pkl"), "wb") as f:
        pickle.dump(preprocessor, f)
        
    print("\n✅ Model saved to models/deepfm_v2.pth")
    print("✅ Preprocessor saved to models/preprocessor_v2.pkl")
    print("✅ Evaluation results saved to data/evaluation_results.json")
    return model, results

if __name__ == "__main__":
    train_model()
