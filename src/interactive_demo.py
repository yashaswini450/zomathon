"""
Zomathon PS2 — Interactive Model Demo
=======================================
This script allows you to interact with the trained DeepFM model.
Select a user, a context, and see what the model recommends!
"""

import pandas as pd
import numpy as np
import torch
import os
import pickle
from train_model_v2 import DeepFM
import explain_ai

# Settings
DATA_DIR = "data"
MODELS_DIR = "models"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_artifacts():
    print("⏳ Loading model and preprocessors...")
    
    # Load data
    df_users = pd.read_csv(os.path.join(DATA_DIR, "users.csv"))
    df_menu = pd.read_csv(os.path.join(DATA_DIR, "menu_items.csv"))
    df_rests = pd.read_csv(os.path.join(DATA_DIR, "restaurants.csv"))
    
    with open(os.path.join(DATA_DIR, "item_embeddings.pkl"), "rb") as f:
        embedding_data = pickle.load(f)
        
    with open(os.path.join(MODELS_DIR, "preprocessor_v2.pkl"), "rb") as f:
        prep = pickle.load(f)
        
    # Reconstruct model
    model = DeepFM(
        prep["sparse_dims"], 
        prep["n_dense"], 
        prep["n_semantic"], 
        embed_dim=32, 
        hidden_dims=[256, 128, 64]
    ).to(DEVICE)
    
    model.load_state_dict(torch.load(os.path.join(MODELS_DIR, "deepfm_v2.pth"), map_location=DEVICE))
    model.eval()
    
    return df_users, df_menu, df_rests, embedding_data, prep, model

def get_prediction(model, prep, user_row, item_row, cart_items, context, embedding_data, id_to_name):
    """
    Constructs the feature vector and gets a prediction from the model.
    """
    weather, occasion, meal_type, hour, day_of_week = context
    
    # 1. Sparse Features
    # ['persona', 'dietary_pref', 'meal_type', 'weather', 'occasion', 'item_category', 'hour', 'day_of_week', 'missing_category']
    cart_cats = set(cart_items['category'].unique())
    missing_cat = item_row['category'] not in cart_cats
    
    sparse_vals = {
        'persona': str(user_row['persona']),
        'dietary_pref': str(user_row['dietary_pref']),
        'meal_type': meal_type,
        'weather': weather,
        'occasion': occasion,
        'item_category': str(item_row['category']),
        'hour': str(hour),
        'day_of_week': str(day_of_week),
        'missing_category': str(missing_cat)
    }
    
    x_sparse = []
    for col in prep["sparse_cols"]:
        le = prep["encoders"][col]
        val = sparse_vals[col]
        # Handle unseen labels by mapping to first class if necessary (shouldn't happen here)
        try:
            enc_val = le.transform([val])[0]
        except:
            enc_val = 0
        x_sparse.append(enc_val)
        
    # 2. Dense Features
    # ['item_price', 'cart_item_count', 'cart_total_value']
    dense_vals = [
        float(item_row['price']),
        float(len(cart_items)),
        float(cart_items['price'].sum())
    ]
    x_dense = prep["scaler"].transform([dense_vals])[0]
    
    # 3. Semantic Features
    name = id_to_name.get(item_row['item_id'])
    idx = embedding_data['item_to_idx'].get(name, 0)
    x_semantic = embedding_data['embeddings'][idx]
    
    # Tensors
    t_sparse = torch.LongTensor([x_sparse]).to(DEVICE)
    # t_dense = torch.FloatTensor([x_dense]).to(DEVICE)
    t_dense = torch.tensor(np.array([x_dense]), dtype=torch.float32).to(DEVICE)
    t_semantic = torch.FloatTensor([x_semantic]).to(DEVICE)
    
    with torch.no_grad():
        prob = model(t_sparse, t_dense, t_semantic).item()
        
    return prob, missing_cat

def main():
    print("=" * 60)
    print("🍱 ZOMATHON V2 INTERACTIVE RECOMMENDATION DEMO")
    print("=" * 60)
    
    if not os.path.exists(os.path.join(MODELS_DIR, "preprocessor_v2.pkl")):
        print("❌ Preprocessor not found. Please run src/train_model_v2.py first.")
        return
        
    df_users, df_menu, df_rests, embedding_data, prep, model = load_artifacts()
    id_to_name = df_menu.set_index('item_id')['item_name'].to_dict()
    
    while True:
        print("\n" + "-" * 30)
        print("STEP 1: Pick a User Persona")
        personas = df_users['persona'].unique()
        for i, p in enumerate(personas):
            print(f"{i+1}. {p}")
        p_idx = int(input("Select persona (1-4) or 0 to exit: ")) - 1
        if p_idx == -1: break
        
        persona = personas[p_idx]
        user_subset = df_users[df_users['persona'] == persona]
        user_row = user_subset.iloc[0].copy()
        
        # Dietary pref
        diet_val = str(user_row['dietary_pref'])
        if diet_val == 'nan': diet_val = "None"
        print(f"\nDefault dietary preference for this user: {diet_val}")
        change_diet = input("Change dietary preference? (n/Vegan/Vegetarian/Keto/GF): ")
        if change_diet.lower() != 'n':
            user_row['dietary_pref'] = change_diet

        # print("\nSTEP 2: Setup Cart Context")
        # rest_id = df_rests.sample(1).iloc[0]['restaurant_id']
        # rest_name = df_rests[df_rests['restaurant_id'] == rest_id].iloc[0]['name']
        # print(f"Restaurant: {rest_name}")
        
        # # rest_menu = df_menu[df_menu['restaurant_id'] == rest_id]
        # # mains = rest_menu[rest_menu['category'] == 'main']
        # rest_menu = df_menu[df_menu['restaurant_id'] == rest_id]
        
        # # --- FIX: Filter the menu by the user's chosen diet first ---
        # user_diet = str(user_row['dietary_pref'])
        # if user_diet == "Vegan":
        #     rest_menu = rest_menu[rest_menu['dietary_tags'].str.contains("Vegan", na=False)]
        # elif user_diet == "Vegetarian":
        #     rest_menu = rest_menu[rest_menu['is_veg'] == True]
        
        # if rest_menu.empty:
        #     print(f"⚠️ This restaurant has no {user_diet} options. Try another!")
        #     continue
            
        # mains = rest_menu[rest_menu['category'] == 'main']
        
        # if mains.empty: mains = rest_menu
        
        # cart_item = mains.sample(1).iloc[0]
        # print(f"Item already in cart: {cart_item['item_name']} (₹{cart_item['price']})")
        # cart_df = pd.DataFrame([cart_item])


        # print("\nSTEP 2: Setup Cart Context")
        # rest_id = df_rests.sample(1).iloc[0]['restaurant_id']
        # rest_name = df_rests[df_rests['restaurant_id'] == rest_id].iloc[0]['name']
        # print(f"Restaurant: {rest_name}")
        
        # # Filter menu by user's chosen diet immediately
        # user_diet = str(user_row['dietary_pref'])
        # rest_menu = df_menu[df_menu['restaurant_id'] == rest_id]
        
        # if user_diet == "Vegan":
        #     rest_menu = rest_menu[rest_menu['dietary_tags'].str.contains("Vegan", na=False)]
        # elif user_diet == "Vegetarian":
        #     rest_menu = rest_menu[rest_menu['is_veg'] == True]

        # if rest_menu.empty:
        #     print(f"⚠️ This restaurant has no {user_diet} options. Try another!")
        #     continue

        # # Display menu so you can pick
        # print("\n--- Available Menu ---")
        # for _, row in rest_menu.iterrows():
        #     print(f"ID: {row['item_id']} | {row['item_name']} (₹{row['price']})")
        
        # selected_id = int(input("\nEnter Item ID to add to cart: "))
        # cart_item = rest_menu[rest_menu['item_id'] == selected_id].iloc[0]
        
        # print(f"\n✅ Added to cart: {cart_item['item_name']}")
        # cart_df = pd.DataFrame([cart_item])
        
        # print("\nSTEP 3: Select Contextual Signals")
        # weather = input("Weather (Clear/Rainy/Hot) [Clear]: ") or "Clear"
        # occasion = input("Occasion (None/Match Day/Festival) [None]: ") or "None"
        # meal_type = input("Meal Type (lunch/dinner/snack) [dinner]: ") or "dinner"
        
        # context = (weather, occasion, meal_type, 20, 5) # hour=20, day=5 (Sat)

        print("\nSTEP 2: Setup Cart Context")
        rest_id = df_rests.sample(1).iloc[0]['restaurant_id']
        rest_name = df_rests[df_rests['restaurant_id'] == rest_id].iloc[0]['name']
        print(f"Restaurant: {rest_name}")
        
        user_diet = str(user_row['dietary_pref'])
        rest_menu = df_menu[df_menu['restaurant_id'] == rest_id]
        
        # Initial Filter
        if user_diet == "Vegan":
            rest_menu = rest_menu[rest_menu['dietary_tags'].str.contains("Vegan", na=False)]
        elif user_diet == "Vegetarian":
            rest_menu = rest_menu[rest_menu['is_veg'] == True]

        if rest_menu.empty:
            print(f"⚠️ This restaurant has no {user_diet} options. Try another!")
            continue

        cart_list = []
        while True:
            print("\n--- Available Menu ---")
            # Only show items NOT already in cart
            available_items = rest_menu[~rest_menu['item_id'].isin([i['item_id'] for i in cart_list])]
            for _, row in available_items.iterrows():
                print(f"ID: {row['item_id']} | {row['item_name']} (₹{row['price']})")
            
            choice = input("\nEnter Item ID to add to cart (or 'done' to see recommendations): ")
            if choice.lower() == 'done':
                if not cart_list:
                    print("Cart is empty! Add at least one item.")
                    continue
                break
            
            try:
                sel_id = int(choice)
                item_to_add = rest_menu[rest_menu['item_id'] == sel_id].iloc[0]
                cart_list.append(item_to_add)
                print(f"✅ Added: {item_to_add['item_name']}")
            except:
                print("Invalid ID. Please try again.")

        cart_df = pd.DataFrame(cart_list)

        print("\nSTEP 3: Select Contextual Signals")
        weather = input("Weather (Clear/Rainy/Hot) [Clear]: ") or "Clear"
        occasion = input("Occasion (None/Match Day/Festival) [None]: ") or "None"
        meal_type = input("Meal Type (lunch/dinner/snack) [dinner]: ") or "dinner"
        
        context = (weather, occasion, meal_type, 20, 5)
        
        print("\n" + "=" * 60)
        print(f"🔍 SCANNING {rest_name} MENU FOR ADD-ONS...")
        print("=" * 60)
        
        # Score all other items in the menu
        # candidates = rest_menu[rest_menu['item_id'] != cart_item['item_id']]
        # results = []
        # for _, item in candidates.iterrows():
        #     prob, m_cat = get_prediction(model, prep, user_row, item, cart_df, context, embedding_data, id_to_name)
        #     results.append((item, prob, m_cat))
        # Score all other items in the menu
        # candidates = rest_menu[rest_menu['item_id'] != cart_item['item_id']]
        # Exclude all items that are currently in the cart from the recommendation candidates
        candidates = rest_menu[~rest_menu['item_id'].isin(cart_df['item_id'])]
        results = []
        
        user_diet = str(user_row['dietary_pref']) # Get current preference
        
        for _, item in candidates.iterrows():
            # --- ADD HARD FILTER HERE ---
            item_tags = str(item.get('dietary_tags', 'None'))
            
            if user_diet == "Vegan" and "Vegan" not in item_tags:
                continue # Model never sees this item
                
            if user_diet == "Vegetarian" and not item.get('is_veg', True):
                continue
            # ----------------------------

            prob, m_cat = get_prediction(model, prep, user_row, item, cart_df, context, embedding_data, id_to_name)
            results.append((item, prob, m_cat))
            
        # Select top 3
        results.sort(key=lambda x: x[1], reverse=True)
        top_3 = results[:3]
        
        for i, (item, prob, m_cat) in enumerate(top_3):
            print(f"\n{i+1}. RECOMMENDED: {item['item_name']} (₹{item['price']})")
            print(f"   Score: {prob:.4f}")
            
            # Generate explanation
            explanation = explain_ai.generate_explanation(
                user_row['persona'], user_row['dietary_pref'], item['item_name'], 
                item['category'], item['price'], item['is_veg'], m_cat, context[:2]
            )
            print(f"   AI Logic: {explanation}")
            
        cont = input("\nTry another scenario? (y/n): ")
        if cont.lower() != 'y': break

if __name__ == "__main__":
    main()
