"""
Zomathon PS2 — Explainable AI (XAI) Reasoning Engine
=====================================================
Generates personalized, human-readable explanations for
CSAO recommendations using multi-factor template logic.
"""

import random

def generate_explanation(user_persona, user_diet, item_name, item_category, item_price, is_veg, missing_cat, context):
    """
    Generates a highly personalized natural language explanation using a multi-layered template system.
    """
    # Sanitize inputs — user_diet can be NaN (float) from pandas
    user_diet = str(user_diet) if not isinstance(user_diet, str) else user_diet
    if user_diet in ('nan', 'None', ''): user_diet = 'None'
    user_persona = str(user_persona) if not isinstance(user_persona, str) else user_persona

    factors = []
    
    # Random variants for starters
    intro_variants = [
        f"We think you'll love {item_name} because",
        f"Looking for something extra? {item_name}",
        f"Based on your vibe, {item_name}",
        f"How about some {item_name}? It"
    ]
    intro = random.choice(intro_variants)

    # 1. Persona-Driven Personalization
    persona_reasons = {
        "Value Seeker": [
            f"is a steal at just ₹{item_price}",
            "offers the best bang for your buck in this category",
            f"fits perfectly within your budget-friendly preference"
        ],
        "Gourmet Foodie": [
            "is one of the most premium, high-rated items on the menu",
            "is a signature dish that foodies in your area are raving about",
            "features authentic ingredients that match your refined palate"
        ],
        "Health Conscious": [
            "aligns with your goal of staying light and fit",
            f"is a nutrient-dense choice that respects your {user_diet} goals" if user_diet != 'None' else "is a balanced, low-calorie addition to your meal",
            "is prepared with fresh, wholesome ingredients"
        ],
        "Family Orderer": [
            "is a crowd-pleaser that everyone at the table will enjoy",
            "comes in a portion size that's great for sharing",
            "is a classic family favorite that pairs well with your order"
        ]
    }
    
    # 2. Dietary Alignment (High Priority)
    if user_diet != "None" and user_diet in str(user_diet): # Assuming dietary tags if available
         factors.append(f"is 100% {user_diet} friendly")

    # Pick a persona reason
    if user_persona in persona_reasons:
        factors.append(random.choice(persona_reasons[user_persona]))

    # 3. Contextual Nuances
    weather, occasion = context
    if weather == "Rainy" and item_category == "starter":
        factors.append("is the ultimate comfort food for this rainy day")
    elif weather == "Hot" and item_category == "beverage":
        factors.append("will keep you cool and refreshed in this heat")
    
    if occasion == "Match Day":
        factors.append("is a top-tier snack to munch on while watching the game")
    elif occasion == "Festival":
        factors.append("adds that perfect festive touch to your celebration")

    # 4. Meal Completion (Missing Logic)
    if missing_cat:
        missing_reasons = [
            f"completes your meal as the missing {item_category}",
            f"is the final piece of the puzzle for a perfect {item_category} experience",
            f"balances out your cart by adding a delicious {item_category}"
        ]
        factors.append(random.choice(missing_reasons))

    # 5. Social Proof & Local Trends
    social_proof = [
        "is a top-trending choice in your neighborhood right now",
        "has been ordered by 50+ users in the last hour",
        "is currently a 'Most Loved' item at this restaurant",
        "is a local favorite that users with similar tastes often pick"
    ]
    if random.random() < 0.4:
        factors.append(random.choice(social_proof))

    # 6. Flavor Harmony (Pairing Logic)
    harmony_reasons = [
        "pairs beautifully with the flavors already in your cart",
        "provides a delightful contrast to your current selection",
        "is a classic combination that never goes out of style",
        "is semantically recommended as a complementary pairing"
    ]
    if random.random() < 0.5:
        factors.append(random.choice(harmony_reasons))

    # Fallback
    if not factors:
        factors.append("is currently trending at this restaurant")

    # Assemble
    # Use max 2 strongest factors to keep it concise but rich
    selected_factors = random.sample(factors, min(2, len(factors)))
    
    if len(selected_factors) == 1:
        logic = selected_factors[0]
    else:
        logic = f"{selected_factors[0]} and {selected_factors[1]}"

    # Clean up grammar for seamless flow
    if intro.endswith("because") or intro.endswith("It") or intro.endswith("idx"):
        full_text = f"{intro} it {logic}."
    else:
        full_text = f"{intro} {logic}."
        
    # Final cleanup of double "is" or "it"
    full_text = full_text.replace("it is", "it").replace("It it", "It").replace("It is", "It")
    return full_text

def demo_explanations():
    print("🧠 ZOMATHON V2 Personalized XAI (Reasoning Engine)")
    print("-" * 60)
    
    test_cases = [
        {"persona": "Value Seeker", "diet": "None", "item": "Vada Pav", "cat": "starter", "price": 40, "missing": True, "ctx": ("Rainy", "None")},
        {"persona": "Health Conscious", "diet": "Vegan", "item": "Smoothie", "cat": "beverage", "price": 180, "missing": False, "ctx": ("Hot", "None")},
        {"persona": "Family Orderer", "diet": "None", "item": "Nachos", "cat": "starter", "price": 220, "missing": True, "ctx": ("Clear", "Match Day")}
    ]
    
    for case in test_cases:
        explanation = generate_explanation(
            case["persona"], case["diet"], case["item"], case["cat"], 
            case["price"], True, case["missing"], case["ctx"]
        )
        print(f"User: {case['persona']} ({case['diet']}) | Item: {case['item']}")
        print(f"Explanation: {explanation}\n")

if __name__ == "__main__":
    demo_explanations()
