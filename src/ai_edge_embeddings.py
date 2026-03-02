"""
Zomathon PS2 — AI Edge: Item Embeddings
========================================
Generates semantic embeddings for menu items to capture meal complementarity 
beyond categorization. This fulfills the 'AI Edge' requirement by leveraging 
state-of-the-art NLP models.
"""

import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import os
import pickle
from tqdm import tqdm

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")

def generate_embeddings():
    print("🚀 Loading menu items...")
    menu = pd.read_csv(os.path.join(DATA_DIR, "menu_items.csv"))
    
    # We only need unique item names for embedding to save time
    # Though in this dataset, names might repeat across restaurants
    unique_items = menu["item_name"].unique()
    print(f"   Unique items to embed: {len(unique_items):,}")
    
    print("🧠 Loading SentenceTransformer model ('all-MiniLM-L6-v2')...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    print("✨ Generating embeddings (this might take a minute)...")
    embeddings = model.encode(unique_items, show_progress_bar=True)
    
    # Store mapping: item_name -> embedding index
    item_to_idx = {name: i for i, name in enumerate(unique_items)}
    
    # Save the embeddings and the mapping
    save_data = {
        "embeddings": embeddings,
        "item_to_idx": item_to_idx,
        "model_name": "all-MiniLM-L6-v2"
    }
    
    save_path = os.path.join(OUTPUT_DIR, "item_embeddings.pkl")
    with open(save_path, "wb") as f:
        pickle.dump(save_data, f)
    
    print(f"✅ Embeddings saved to: {save_path}")
    
    # Example: Complementarity check
    def get_sim(item1, item2):
        e1 = embeddings[item_to_idx[item1]]
        e2 = embeddings[item_to_idx[item2]]
        return np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2))
    
    print("\n🔍 Semantic Similarity Examples:")
    examples = [
        ("Chicken Biryani", "Mirchi Ka Salan"),
        ("Chicken Biryani", "Raita"),
        ("Masala Dosa", "Sambar"),
        ("Pizza", "Coke"),
        ("Pizza", "Paneer Tikka"), # Should be lower
    ]
    
    for i1, i2 in examples:
        if i1 in item_to_idx and i2 in item_to_idx:
            sim = get_sim(i1, i2)
            print(f"   • {i1} ↔ {i2}: {sim:.4f}")

if __name__ == "__main__":
    generate_embeddings()
