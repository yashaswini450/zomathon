"""
Zomathon PS2 — Synthetic Data Generation
=========================================
Generates realistic food delivery data for the CSAO Rail Recommendation System.
Outputs: users.csv, restaurants.csv, menu_items.csv, orders.csv, csao_interactions.csv
"""

import numpy as np
import pandas as pd
from faker import Faker
from tqdm import tqdm
import os
import random
from datetime import datetime, timedelta
from collections import defaultdict
import multiprocessing as mp
from functools import partial

fake = Faker("en_IN")
Faker.seed(42)
np.random.seed(42)
random.seed(42)

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================================
# 1. CITY & CUISINE CONFIGURATION
# ============================================================================

CITIES = {
    "Mumbai":    {"population_weight": 0.18, "top_cuisines": ["North Indian", "Street Food", "Chinese", "South Indian", "Mughlai", "Continental"]},
    "Delhi":     {"population_weight": 0.17, "top_cuisines": ["North Indian", "Mughlai", "Chinese", "Street Food", "Italian", "Continental"]},
    "Bangalore": {"population_weight": 0.15, "top_cuisines": ["South Indian", "North Indian", "Chinese", "Biryani", "Continental", "Cafe"]},
    "Hyderabad": {"population_weight": 0.12, "top_cuisines": ["Biryani", "South Indian", "North Indian", "Chinese", "Street Food", "Mughlai"]},
    "Chennai":   {"population_weight": 0.10, "top_cuisines": ["South Indian", "North Indian", "Chinese", "Biryani", "Cafe", "Street Food"]},
    "Kolkata":   {"population_weight": 0.07, "top_cuisines": ["Bengali", "North Indian", "Chinese", "Mughlai", "Street Food", "Continental"]},
    "Pune":      {"population_weight": 0.08, "top_cuisines": ["North Indian", "South Indian", "Street Food", "Chinese", "Italian", "Cafe"]},
    "Jaipur":    {"population_weight": 0.05, "top_cuisines": ["North Indian", "Rajasthani", "Street Food", "Chinese", "Mughlai", "South Indian"]},
    "Ahmedabad": {"population_weight": 0.04, "top_cuisines": ["Gujarati", "North Indian", "Street Food", "Chinese", "South Indian", "Cafe"]},
    "Lucknow":   {"population_weight": 0.04, "top_cuisines": ["Mughlai", "North Indian", "Awadhi", "Street Food", "Chinese", "Biryani"]},
}

# Full menu templates per cuisine — realistic items with categories and price ranges
CUISINE_MENUS = {
    "North Indian": {
        "starter":   [("Paneer Tikka", 220, False), ("Hara Bhara Kabab", 180, True), ("Chicken Tikka", 250, False), ("Tandoori Mushroom", 200, True), ("Aloo Tikki", 120, True), ("Seekh Kabab", 260, False)],
        "main":      [("Butter Chicken", 320, False), ("Dal Makhani", 250, True), ("Paneer Butter Masala", 280, True), ("Chicken Curry", 290, False), ("Rajma Chawal", 200, True), ("Chole Bhature", 180, True), ("Kadai Paneer", 270, True), ("Mutton Rogan Josh", 380, False), ("Shahi Paneer", 260, True), ("Egg Curry", 200, False)],
        "side":      [("Butter Naan", 50, True), ("Garlic Naan", 60, True), ("Tandoori Roti", 30, True), ("Laccha Paratha", 55, True), ("Jeera Rice", 140, True), ("Steamed Rice", 120, True), ("Raita", 80, True), ("Green Salad", 70, True), ("Onion Rings", 60, True)],
        "beverage":  [("Lassi", 90, True), ("Masala Chaas", 60, True), ("Sweet Lassi", 100, True), ("Coca Cola", 50, True), ("Thumbs Up", 50, True), ("Lime Soda", 60, True), ("Mango Shake", 120, True), ("Water Bottle", 20, True)],
        "dessert":   [("Gulab Jamun", 80, True), ("Rasmalai", 100, True), ("Kheer", 90, True), ("Gajar Ka Halwa", 110, True), ("Kulfi", 80, True), ("Jalebi", 70, True)],
    },
    "South Indian": {
        "starter":   [("Medu Vada", 100, True), ("Onion Pakoda", 90, True), ("Masala Vada", 90, True), ("Paniyaram", 110, True), ("Chicken 65", 220, False)],
        "main":      [("Masala Dosa", 130, True), ("Idli Sambar", 100, True), ("Uttapam", 120, True), ("Pongal", 110, True), ("Rava Dosa", 140, True), ("Set Dosa", 120, True), ("Mysore Masala Dosa", 150, True), ("Egg Dosa", 140, False), ("Chicken Chettinad", 300, False), ("Thali Meals", 200, True)],
        "side":      [("Coconut Chutney", 30, True), ("Sambar", 50, True), ("Tomato Chutney", 30, True), ("Curd Rice", 100, True), ("Lemon Rice", 110, True), ("Papad", 20, True)],
        "beverage":  [("Filter Coffee", 50, True), ("Buttermilk", 40, True), ("Tender Coconut", 60, True), ("Coca Cola", 50, True), ("Lime Juice", 50, True), ("Water Bottle", 20, True)],
        "dessert":   [("Payasam", 80, True), ("Mysore Pak", 70, True), ("Kesari Bath", 60, True), ("Double Ka Meetha", 90, True)],
    },
    "Biryani": {
        "starter":   [("Chicken 65", 200, False), ("Paneer 65", 190, True), ("Kebab Platter", 280, False), ("Apollo Fish", 260, False), ("Mushroom 65", 180, True)],
        "main":      [("Chicken Biryani", 280, False), ("Mutton Biryani", 360, False), ("Veg Biryani", 220, True), ("Egg Biryani", 230, False), ("Prawn Biryani", 350, False), ("Chicken Dum Biryani", 300, False), ("Hyderabadi Biryani", 320, False), ("Paneer Biryani", 250, True)],
        "side":      [("Mirchi Ka Salan", 80, True), ("Raita", 60, True), ("Onion Raita", 70, True), ("Shorba", 90, False), ("Papad", 20, True), ("Green Salad", 60, True)],
        "beverage":  [("Thumbs Up", 50, True), ("Coca Cola", 50, True), ("Mint Chaas", 60, True), ("Lassi", 90, True), ("Mango Shake", 120, True), ("Water Bottle", 20, True)],
        "dessert":   [("Gulab Jamun", 70, True), ("Double Ka Meetha", 90, True), ("Phirni", 80, True), ("Qubani Ka Meetha", 100, True), ("Kulfi", 80, True)],
    },
    "Chinese": {
        "starter":   [("Veg Manchurian", 180, True), ("Chicken Manchurian", 220, False), ("Spring Rolls", 160, True), ("Crispy Corn", 150, True), ("Dragon Chicken", 240, False), ("Chilli Paneer", 200, True), ("Chilli Chicken", 230, False)],
        "main":      [("Veg Fried Rice", 180, True), ("Chicken Fried Rice", 220, False), ("Veg Noodles", 170, True), ("Chicken Noodles", 210, False), ("Schezwan Fried Rice", 200, True), ("Egg Fried Rice", 190, False), ("Manchurian Rice Combo", 250, True)],
        "side":      [("Manchow Soup", 120, True), ("Sweet Corn Soup", 110, True), ("Hot & Sour Soup", 120, True), ("Fried Momos", 140, True), ("Steamed Momos", 130, True)],
        "beverage":  [("Coca Cola", 50, True), ("Iced Tea", 70, True), ("Lime Soda", 60, True), ("Thumbs Up", 50, True), ("Water Bottle", 20, True)],
        "dessert":   [("Honey Noodles", 120, True), ("Fried Ice Cream", 140, True), ("Date Pancake", 100, True)],
    },
    "Street Food": {
        "starter":   [("Pani Puri", 60, True), ("Bhel Puri", 70, True), ("Sev Puri", 70, True), ("Dahi Puri", 80, True)],
        "main":      [("Pav Bhaji", 120, True), ("Vada Pav", 40, True), ("Misal Pav", 100, True), ("Dabeli", 50, True), ("Samosa", 30, True), ("Kachori", 40, True), ("Egg Roll", 80, False), ("Chicken Roll", 110, False), ("Frankie", 90, True), ("Dosa", 80, True)],
        "side":      [("French Fries", 100, True), ("Coleslaw", 60, True), ("Extra Pav", 20, True)],
        "beverage":  [("Masala Chai", 30, True), ("Cutting Chai", 20, True), ("Nimbu Pani", 40, True), ("Sugarcane Juice", 50, True), ("Coca Cola", 50, True), ("Mango Lassi", 80, True)],
        "dessert":   [("Kulfi", 50, True), ("Rabri", 60, True), ("Malpua", 70, True)],
    },
    "Mughlai": {
        "starter":   [("Galouti Kebab", 280, False), ("Shami Kebab", 220, False), ("Tandoori Chicken", 300, False), ("Reshmi Kebab", 260, False), ("Paneer Tikka", 220, True)],
        "main":      [("Nihari", 320, False), ("Haleem", 280, False), ("Butter Chicken", 310, False), ("Mutton Korma", 360, False), ("Chicken Biryani", 290, False), ("Mughlai Paratha", 160, False), ("Keema Naan", 120, False), ("Dal Gosht", 300, False)],
        "side":      [("Rumali Roti", 40, True), ("Sheermal", 60, True), ("Garlic Naan", 60, True), ("Raita", 70, True), ("Salad", 50, True)],
        "beverage":  [("Rooh Afza", 70, True), ("Shikanji", 60, True), ("Lassi", 90, True), ("Coca Cola", 50, True), ("Water Bottle", 20, True)],
        "dessert":   [("Shahi Tukda", 100, True), ("Firni", 80, True), ("Gulab Jamun", 80, True), ("Kulfi Falooda", 120, True)],
    },
    "Italian": {
        "starter":   [("Garlic Bread", 140, True), ("Bruschetta", 180, True), ("Soup of the Day", 150, True), ("Cheesy Fries", 160, True)],
        "main":      [("Margherita Pizza", 250, True), ("Pepperoni Pizza", 320, False), ("Farmhouse Pizza", 300, True), ("Penne Arrabiata", 240, True), ("Alfredo Pasta", 260, True), ("Spaghetti Bolognese", 280, False), ("White Sauce Pasta", 220, True), ("Chicken Tikka Pizza", 340, False)],
        "side":      [("Extra Cheese Dip", 40, True), ("Oregano Seasoning", 10, True), ("Chilli Flakes", 10, True), ("Coleslaw", 80, True)],
        "beverage":  [("Coca Cola", 50, True), ("Pepsi", 50, True), ("Iced Tea", 80, True), ("Mojito", 120, True), ("Cold Coffee", 130, True), ("Water Bottle", 20, True)],
        "dessert":   [("Choco Lava Cake", 160, True), ("Tiramisu", 200, True), ("Brownie", 140, True), ("Cheesecake", 180, True)],
    },
    "Cafe": {
        "starter":   [("Nachos", 180, True), ("Loaded Fries", 160, True), ("Paneer Wrap", 170, True), ("Chicken Wings", 220, False)],
        "main":      [("Club Sandwich", 200, True), ("Chicken Burger", 180, False), ("Veg Burger", 150, True), ("Grilled Sandwich", 160, True), ("Panini", 190, True), ("Caesar Salad", 220, True), ("Chicken Caesar Wrap", 230, False)],
        "side":      [("French Fries", 110, True), ("Onion Rings", 120, True), ("Coleslaw", 70, True), ("Hash Browns", 100, True)],
        "beverage":  [("Cappuccino", 150, True), ("Latte", 160, True), ("Cold Coffee", 140, True), ("Hot Chocolate", 170, True), ("Iced Americano", 150, True), ("Green Tea", 100, True), ("Mango Smoothie", 180, True), ("Oreo Shake", 200, True)],
        "dessert":   [("Brownie", 130, True), ("Cheesecake", 200, True), ("Waffle", 180, True), ("Pancakes", 160, True), ("Cookie", 80, True)],
    },
    "Continental": {
        "starter":   [("Caesar Salad", 220, True), ("Mushroom Soup", 160, True), ("Garlic Bread", 130, True), ("Fish Fingers", 240, False)],
        "main":      [("Grilled Chicken", 320, False), ("Fish and Chips", 300, False), ("Pasta Alfredo", 260, True), ("Steak", 450, False), ("Risotto", 280, True), ("Veg Au Gratin", 240, True)],
        "side":      [("Mashed Potatoes", 120, True), ("Steamed Veggies", 100, True), ("Garlic Bread", 90, True), ("French Fries", 110, True)],
        "beverage":  [("Iced Tea", 90, True), ("Lemonade", 80, True), ("Coca Cola", 50, True), ("Sparkling Water", 80, True), ("Cold Coffee", 140, True)],
        "dessert":   [("Brownie", 150, True), ("Tiramisu", 220, True), ("Panna Cotta", 200, True), ("Ice Cream Sundae", 160, True)],
    },
    "Bengali": {
        "starter":   [("Fish Fry", 180, False), ("Beguni", 80, True), ("Alur Chop", 60, True), ("Mochar Chop", 90, True)],
        "main":      [("Maach Bhaat", 240, False), ("Luchi Alur Dom", 150, True), ("Kosha Mangsho", 320, False), ("Shorshe Ilish", 350, False), ("Chingri Malai Curry", 300, False), ("Aloo Posto", 160, True), ("Macher Jhol", 220, False), ("Bengali Thali", 250, True)],
        "side":      [("Steamed Rice", 80, True), ("Papad", 20, True), ("Achar", 30, True), ("Salad", 50, True)],
        "beverage":  [("Mishti Doi Shake", 100, True), ("Aam Pora Shorbot", 80, True), ("Coca Cola", 50, True), ("Lemon Water", 40, True)],
        "dessert":   [("Rasgulla", 70, True), ("Sandesh", 80, True), ("Mishti Doi", 60, True), ("Chomchom", 70, True), ("Payesh", 80, True)],
    },
    "Rajasthani": {
        "starter":   [("Pyaaz Kachori", 60, True), ("Mirchi Vada", 50, True), ("Dal Bati Churma", 200, True), ("Ghevar", 120, True)],
        "main":      [("Dal Baati Churma", 250, True), ("Gatte Ki Sabzi", 180, True), ("Laal Maas", 350, False), ("Ker Sangri", 200, True), ("Bajra Roti Thali", 220, True), ("Papad Ki Sabzi", 150, True)],
        "side":      [("Bajra Roti", 30, True), ("Missi Roti", 40, True), ("Raita", 60, True), ("Onion Salad", 40, True)],
        "beverage":  [("Chaas", 40, True), ("Lassi", 80, True), ("Jaljeera", 50, True), ("Masala Chai", 30, True)],
        "dessert":   [("Ghevar", 100, True), ("Malpua", 80, True), ("Mohan Thal", 90, True), ("Churma Ladoo", 70, True)],
    },
    "Gujarati": {
        "starter":   [("Dhokla", 80, True), ("Khandvi", 90, True), ("Fafda Jalebi", 100, True), ("Khaman", 70, True)],
        "main":      [("Gujarati Thali", 250, True), ("Undhiyu", 200, True), ("Sev Tameta", 150, True), ("Ringan No Olo", 160, True), ("Handvo", 120, True), ("Khichdi Kadhi", 180, True)],
        "side":      [("Rotli", 30, True), ("Papad", 20, True), ("Raita", 60, True), ("Pickle", 30, True)],
        "beverage":  [("Chaas", 40, True), ("Masala Chai", 30, True), ("Aam Ras", 80, True), ("Coca Cola", 50, True)],
        "dessert":   [("Shrikhand", 80, True), ("Basundi", 90, True), ("Jalebi", 60, True), ("Mohanthal", 80, True)],
    },
    "Awadhi": {
        "starter":   [("Lucknowi Seekh Kebab", 260, False), ("Galouti Kebab", 280, False), ("Shami Kebab", 220, False), ("Tunde Kebab", 300, False)],
        "main":      [("Lucknowi Biryani", 320, False), ("Nihari", 300, False), ("Korma", 280, False), ("Roomali Roti Wrap", 160, False), ("Chicken Stew", 260, False), ("Nalli Nihari", 350, False)],
        "side":      [("Rumali Roti", 40, True), ("Warqi Paratha", 60, True), ("Sheermal", 50, True), ("Raita", 60, True)],
        "beverage":  [("Thandai", 90, True), ("Rooh Afza", 60, True), ("Shikanji", 50, True), ("Lassi", 80, True)],
        "dessert":   [("Shahi Tukda", 100, True), ("Kulfi", 80, True), ("Muzaffar", 90, True)],
    },
}

# Meal-time mapping: which categories are more relevant at which time
MEAL_TIME_SLOTS = {
    "breakfast":  {"hours": range(7, 11),  "weight": 0.12},
    "lunch":      {"hours": range(11, 15), "weight": 0.28},
    "snack":      {"hours": range(15, 18), "weight": 0.12},
    "dinner":     {"hours": range(18, 23), "weight": 0.35},
    "late_night": {"hours": range(23, 24), "weight": 0.08},  # 23-2 AM
    "early_morning": {"hours": range(0, 3), "weight": 0.05},
}

# Restaurant name fragments
RESTAURANT_PREFIXES = [
    "Royal", "Spice", "Taste of", "Flavors of", "Saffron", "Golden", "Silver", 
    "Annapurna", "Tandoor", "Mirch Masala", "Green", "Red", "Blue",
    "Paradise", "Bawarchi", "Meghana", "Empire", "Anjappar", "Saravana",
    "Khan's", "Sharma's", "Patel's", "Gupta's", "Singh's",
    "The Great", "New", "Sri", "Shri", "Cafe", "Hotel"
]
RESTAURANT_SUFFIXES = [
    "Kitchen", "Restaurant", "Dhaba", "Cafe", "Bistro", "House", "Point",
    "Corner", "Palace", "Express", "Hub", "Junction", "Delight", "Garden"
]

CHAIN_RESTAURANTS = [
    "Domino's Pizza", "Pizza Hut", "McDonald's", "KFC", "Subway",
    "Burger King", "Haldiram's", "Barbeque Nation", "Chai Point",
    "Starbucks", "CCD", "Wow Momo", "Faasos", "Behrouz Biryani"
]

# ============================================================================
# ITEM-LEVEL CO-PURCHASE PAIRING RULES
# ============================================================================
# These encode real-world Indian food pairing knowledge.
# Format: "anchor_item": [("paired_item", affinity_score), ...]
# Affinity score 0.0-1.0 represents how likely the pair is co-purchased.

ITEM_PAIRINGS = {
    # Biryani pairings (the most important — Hyderabadi meal structure)
    "Chicken Biryani":       [("Mirchi Ka Salan", 0.75), ("Raita", 0.70), ("Shorba", 0.40), ("Coca Cola", 0.35), ("Gulab Jamun", 0.30), ("Thumbs Up", 0.30), ("Onion Raita", 0.60)],
    "Mutton Biryani":        [("Mirchi Ka Salan", 0.75), ("Raita", 0.65), ("Shorba", 0.45), ("Coca Cola", 0.30), ("Double Ka Meetha", 0.35), ("Onion Raita", 0.55)],
    "Veg Biryani":           [("Raita", 0.70), ("Mirchi Ka Salan", 0.60), ("Papad", 0.40), ("Gulab Jamun", 0.30), ("Lassi", 0.35)],
    "Hyderabadi Biryani":    [("Mirchi Ka Salan", 0.80), ("Raita", 0.70), ("Shorba", 0.50), ("Double Ka Meetha", 0.40), ("Thumbs Up", 0.30)],
    "Egg Biryani":           [("Raita", 0.65), ("Mirchi Ka Salan", 0.55), ("Coca Cola", 0.35), ("Papad", 0.35)],
    "Chicken Dum Biryani":   [("Mirchi Ka Salan", 0.75), ("Raita", 0.70), ("Shorba", 0.45), ("Phirni", 0.35)],
    "Prawn Biryani":         [("Raita", 0.60), ("Mirchi Ka Salan", 0.55), ("Shorba", 0.40), ("Coca Cola", 0.30)],
    "Paneer Biryani":        [("Raita", 0.70), ("Mirchi Ka Salan", 0.55), ("Lassi", 0.35), ("Gulab Jamun", 0.30)],
    "Lucknowi Biryani":      [("Raita", 0.70), ("Shorba", 0.50), ("Shami Kebab", 0.40), ("Shahi Tukda", 0.35)],

    # North Indian main course pairings
    "Butter Chicken":        [("Butter Naan", 0.85), ("Garlic Naan", 0.70), ("Jeera Rice", 0.55), ("Raita", 0.40), ("Lassi", 0.35), ("Gulab Jamun", 0.25)],
    "Dal Makhani":           [("Butter Naan", 0.80), ("Jeera Rice", 0.60), ("Tandoori Roti", 0.50), ("Raita", 0.35), ("Lassi", 0.30)],
    "Paneer Butter Masala":  [("Butter Naan", 0.85), ("Garlic Naan", 0.65), ("Jeera Rice", 0.50), ("Raita", 0.35), ("Sweet Lassi", 0.25)],
    "Chicken Curry":         [("Steamed Rice", 0.70), ("Butter Naan", 0.65), ("Raita", 0.40), ("Coca Cola", 0.30)],
    "Rajma Chawal":          [("Raita", 0.55), ("Green Salad", 0.40), ("Onion Rings", 0.30), ("Lassi", 0.25)],
    "Chole Bhature":         [("Lassi", 0.55), ("Onion Rings", 0.40), ("Masala Chaas", 0.35), ("Gulab Jamun", 0.25)],
    "Kadai Paneer":          [("Butter Naan", 0.80), ("Garlic Naan", 0.65), ("Jeera Rice", 0.45), ("Raita", 0.35)],
    "Mutton Rogan Josh":     [("Steamed Rice", 0.70), ("Butter Naan", 0.65), ("Raita", 0.45), ("Kheer", 0.25)],
    "Shahi Paneer":          [("Butter Naan", 0.80), ("Laccha Paratha", 0.55), ("Jeera Rice", 0.45), ("Sweet Lassi", 0.30)],
    "Egg Curry":             [("Steamed Rice", 0.70), ("Tandoori Roti", 0.55), ("Raita", 0.35)],

    # South Indian pairings
    "Masala Dosa":           [("Filter Coffee", 0.70), ("Coconut Chutney", 0.65), ("Sambar", 0.60), ("Medu Vada", 0.45)],
    "Idli Sambar":           [("Filter Coffee", 0.75), ("Coconut Chutney", 0.55), ("Medu Vada", 0.40), ("Buttermilk", 0.30)],
    "Uttapam":               [("Filter Coffee", 0.60), ("Coconut Chutney", 0.55), ("Sambar", 0.50)],
    "Rava Dosa":             [("Filter Coffee", 0.65), ("Coconut Chutney", 0.60), ("Sambar", 0.50)],
    "Mysore Masala Dosa":    [("Filter Coffee", 0.65), ("Sambar", 0.55), ("Coconut Chutney", 0.55)],
    "Thali Meals":           [("Buttermilk", 0.50), ("Papad", 0.45), ("Payasam", 0.35)],
    "Chicken Chettinad":     [("Steamed Rice", 0.65), ("Appam", 0.40), ("Buttermilk", 0.35)],

    # Pizza/Italian pairings
    "Margherita Pizza":      [("Garlic Bread", 0.70), ("Coca Cola", 0.60), ("Pepsi", 0.50), ("Brownie", 0.35), ("Iced Tea", 0.30)],
    "Pepperoni Pizza":       [("Garlic Bread", 0.65), ("Coca Cola", 0.60), ("Choco Lava Cake", 0.30)],
    "Farmhouse Pizza":       [("Garlic Bread", 0.65), ("Coca Cola", 0.55), ("Cheesy Fries", 0.40), ("Pepsi", 0.45)],
    "Chicken Tikka Pizza":   [("Garlic Bread", 0.60), ("Coca Cola", 0.55), ("Pepsi", 0.45)],
    "Penne Arrabiata":       [("Garlic Bread", 0.60), ("Iced Tea", 0.40), ("Brownie", 0.30)],
    "Alfredo Pasta":         [("Garlic Bread", 0.60), ("Cold Coffee", 0.35), ("Tiramisu", 0.30)],
    "White Sauce Pasta":     [("Garlic Bread", 0.55), ("Iced Tea", 0.35), ("Brownie", 0.30)],

    # Chinese pairings
    "Veg Fried Rice":        [("Manchow Soup", 0.60), ("Veg Manchurian", 0.55), ("Spring Rolls", 0.45), ("Coca Cola", 0.35)],
    "Chicken Fried Rice":    [("Hot & Sour Soup", 0.55), ("Chicken Manchurian", 0.50), ("Chilli Chicken", 0.40), ("Coca Cola", 0.35)],
    "Veg Noodles":           [("Sweet Corn Soup", 0.55), ("Spring Rolls", 0.50), ("Crispy Corn", 0.40), ("Iced Tea", 0.30)],
    "Chicken Noodles":       [("Manchow Soup", 0.55), ("Dragon Chicken", 0.40), ("Coca Cola", 0.35)],
    "Schezwan Fried Rice":   [("Hot & Sour Soup", 0.55), ("Chilli Paneer", 0.45), ("Spring Rolls", 0.40)],
    "Manchurian Rice Combo": [("Manchow Soup", 0.50), ("Spring Rolls", 0.40), ("Coca Cola", 0.35)],

    # Street Food pairings
    "Pav Bhaji":             [("Masala Chai", 0.55), ("Lassi", 0.35), ("Extra Pav", 0.50), ("Coca Cola", 0.30)],
    "Vada Pav":              [("Cutting Chai", 0.65), ("Masala Chai", 0.50), ("Coca Cola", 0.25)],
    "Samosa":                [("Masala Chai", 0.70), ("Cutting Chai", 0.55), ("Nimbu Pani", 0.30)],
    "Pani Puri":             [("Bhel Puri", 0.50), ("Sev Puri", 0.45), ("Nimbu Pani", 0.40), ("Masala Chai", 0.30)],
    "Misal Pav":             [("Cutting Chai", 0.55), ("Masala Chai", 0.45), ("Lassi", 0.30)],

    # Mughlai pairings
    "Nihari":                [("Rumali Roti", 0.75), ("Sheermal", 0.60), ("Raita", 0.40), ("Rooh Afza", 0.35)],
    "Haleem":                [("Rumali Roti", 0.65), ("Sheermal", 0.50), ("Garlic Naan", 0.45), ("Shikanji", 0.30)],
    "Mutton Korma":          [("Rumali Roti", 0.70), ("Sheermal", 0.55), ("Raita", 0.45), ("Firni", 0.30)],
    "Galouti Kebab":         [("Rumali Roti", 0.65), ("Sheermal", 0.50), ("Shikanji", 0.35)],

    # Cafe pairings
    "Club Sandwich":         [("French Fries", 0.70), ("Cappuccino", 0.45), ("Iced Tea", 0.40), ("Cold Coffee", 0.35)],
    "Chicken Burger":        [("French Fries", 0.75), ("Coca Cola", 0.60), ("Onion Rings", 0.40), ("Oreo Shake", 0.30)],
    "Veg Burger":            [("French Fries", 0.75), ("Coca Cola", 0.55), ("Iced Tea", 0.35)],
    "Grilled Sandwich":      [("French Fries", 0.55), ("Cappuccino", 0.45), ("Cold Coffee", 0.40)],

    # Bengali pairings
    "Maach Bhaat":           [("Steamed Rice", 0.50), ("Papad", 0.40), ("Mishti Doi Shake", 0.35), ("Rasgulla", 0.30)],
    "Kosha Mangsho":         [("Steamed Rice", 0.65), ("Luchi Alur Dom", 0.40), ("Mishti Doi Shake", 0.30), ("Sandesh", 0.30)],
    "Shorshe Ilish":         [("Steamed Rice", 0.75), ("Papad", 0.35), ("Mishti Doi Shake", 0.30)],

    # Gujarati pairings
    "Gujarati Thali":        [("Chaas", 0.60), ("Papad", 0.50), ("Shrikhand", 0.40), ("Rotli", 0.35)],
    "Dhokla":                [("Masala Chai", 0.65), ("Khandvi", 0.40), ("Jalebi", 0.30)],
}

# Reverse lookup: for any item, find what it commonly anchors TO
# (used to boost pairing items in CSAO rail)
def build_reverse_pairings():
    """Build a reverse index: item_name -> list of items it's commonly paired WITH."""
    reverse = defaultdict(list)
    for anchor, pairs in ITEM_PAIRINGS.items():
        for paired_item, score in pairs:
            reverse[paired_item].append((anchor, score))
    return reverse

REVERSE_PAIRINGS = build_reverse_pairings()


# ============================================================================
# 2. GENERATOR FUNCTIONS
# ============================================================================

def generate_users(n_users=50000):
    print("👤 Generating users...")
    users = []
    faker = Faker('en_IN')
    
    segments = ["budget", "mid", "premium"]
    segment_weights = [0.4, 0.4, 0.2]
    
    personas = ["Value Seeker", "Gourmet Foodie", "Health Conscious", "Family Orderer"]
    persona_weights = [0.3, 0.2, 0.2, 0.3]
    
    dietary_prefs = ["None", "Vegetarian", "Vegan", "Keto", "Gluten-Free"]
    dietary_weights = [0.6, 0.25, 0.05, 0.05, 0.05]
    
    city_names = list(CITIES.keys())
    city_weights = [CITIES[c]["population_weight"] for c in city_names]

    for i in tqdm(range(n_users)):
        segment = np.random.choice(segments, p=segment_weights)
        persona = np.random.choice(personas, p=persona_weights)
        dietary_pref = np.random.choice(dietary_prefs, p=dietary_weights)
        
        city = np.random.choice(city_names, p=city_weights)
        
        # Cold start logic: some users have 0 orders
        is_cold = random.random() < 0.3
        
        if is_cold:
            order_count = 0
            avg_ov = 0
            freq = 0
            days_since = random.randint(1, 30)
        else:
            order_count = int(np.clip(np.random.exponential(15), 3, 200))
            if segment == "budget":
                avg_ov = random.uniform(150, 400)
            elif segment == "mid":
                avg_ov = random.uniform(400, 800)
            else:
                avg_ov = random.uniform(800, 2000)
            freq = round(order_count / max(random.randint(30, 365) / 30, 1), 2)
            days_since = random.randint(30, 365)
        
        signup_date = datetime(2025, 3, 1) - timedelta(days=days_since)

        # Preferred cuisines from city's top
        top_cuisines = CITIES[city]["top_cuisines"]
        n_pref = random.randint(1, 3)
        pref_cuisines = random.sample(top_cuisines, min(n_pref, len(top_cuisines)))

        users.append({
            "user_id": i + 1,
            "city": city,
            "segment": segment,
            "persona": persona,
            "dietary_pref": dietary_pref,
            "signup_date": signup_date.strftime("%Y-%m-%d"),
            "preferred_cuisines": "|".join(pref_cuisines),
            "avg_order_value": round(avg_ov, 2),
            "order_count": order_count,
            "order_frequency_per_month": round(freq, 2),
            "is_cold_start": is_cold
        })
        
    df_users = pd.DataFrame(users)
    print(f"   ✅ {len(df_users)} users ({df_users['is_cold_start'].sum()} cold-start)")
    return df_users


def generate_restaurants(n_restaurants=5000):
    print("🏪 Generating restaurants...")
    rests = []
    menu_items = []
    faker = Faker('en_IN')
    
    city_names = list(CITIES.keys())
    city_weights = [CITIES[c]["population_weight"] for c in city_names]
    
    item_id_counter = 1
    
    for i in tqdm(range(n_restaurants)):
        city = np.random.choice(city_names, p=city_weights)
        city_info = CITIES[city]

        # pick cuisine — bias toward city's top cuisines
        top = city_info["top_cuisines"]
        cuisine_weights = [0.35, 0.25, 0.15, 0.10, 0.08, 0.07]
        cuisine_weights = cuisine_weights[:len(top)]
        cuisine_weights = [w / sum(cuisine_weights) for w in cuisine_weights]
        cuisine = np.random.choice(top, p=cuisine_weights)
        
        # 10% chance it's a chain restaurant
        is_chain = random.random() < 0.10
        if is_chain:
            name = random.choice(CHAIN_RESTAURANTS)
            cuisine = random.choice(["Italian", "Chinese", "North Indian", "Street Food", "Cafe"])
        else:
            prefix = random.choice(RESTAURANT_PREFIXES)
            suffix = random.choice(RESTAURANT_SUFFIXES)
            name = f"{prefix} {suffix}"
        
        price_tier = np.random.choice(["budget", "mid", "premium"], p=[0.35, 0.45, 0.20])
        price_multiplier = {"budget": 0.7, "mid": 1.0, "premium": 1.5}[price_tier]
        
        rating = round(np.clip(np.random.normal(3.9, 0.5), 2.5, 5.0), 1)
        avg_delivery_time = int(np.clip(np.random.normal(35, 10), 15, 60))
        
        rest_id = i + 1
        rests.append({
            "restaurant_id": rest_id,
            "name": name,
            "city": city,
            "cuisine": cuisine,
            "price_tier": price_tier,
            "rating": rating,
            "is_chain": is_chain,
            "avg_delivery_time": avg_delivery_time,
        })
        
        # Generate Menu for this restaurant
        template = CUISINE_MENUS.get(cuisine, CUISINE_MENUS["North Indian"])
        
        # Dietary focus for restaurant
        # Some restaurants are "Health Focused" or "Pure Veg"
        is_pure_veg_restaurant = random.random() < 0.15
        is_health_focused_restaurant = random.random() < 0.1
        
        for cat, items in template.items():
            # Pick a subset of items for this restaurant
            n_items = random.randint(min(3, len(items)), min(8, len(items)))
            selected_items = random.sample(items, n_items)
            
            for item_name, base_price_template, is_veg_template in selected_items:
                price = int(base_price_template * price_multiplier * random.uniform(0.85, 1.15))
                
                is_veg = is_veg_template
                if is_pure_veg_restaurant:
                    is_veg = True
                elif not is_veg_template and random.random() < 0.1: # Small chance non-veg restaurant has a veg item
                    is_veg = True
                
                # V2: Dietary Tags
                dietary_tags = []
                if is_veg: dietary_tags.append("Vegetarian")
                if is_veg and random.random() < 0.3: dietary_tags.append("Vegan")
                if (is_health_focused_restaurant or (is_veg and random.random() < 0.4)) and random.random() < 0.5: dietary_tags.append("Gluten-Free")
                if (not is_veg) and random.random() < 0.2: dietary_tags.append("Keto")
                
                menu_items.append({
                    "item_id": item_id_counter,
                    "restaurant_id": rest_id,
                    "item_name": item_name,
                    "category": cat,
                    "price": price,
                    "is_veg": is_veg,
                    "dietary_tags": "|".join(dietary_tags) if dietary_tags else "None",
                    "popularity_score": round(random.uniform(0.1, 1.0), 2),
                    "avg_rating": round(np.clip(np.random.normal(rating, 0.3), 2.0, 5.0), 1)
                })
                item_id_counter += 1
                
    df_rests = pd.DataFrame(rests)
    df_menu = pd.DataFrame(menu_items)

    # Compute menu_size for each restaurant
    menu_sizes = df_menu.groupby("restaurant_id").size().reset_index(name="menu_size")
    df_rests = df_rests.merge(menu_sizes, on="restaurant_id", how="left")
    df_rests["menu_size"] = df_rests["menu_size"].fillna(0).astype(int)
    
    print(f"   ✅ {len(df_rests)} restaurants, {len(df_menu)} menu items")
    return df_rests, df_menu


def get_meal_type(hour):
    """Determine meal type from hour of day."""
    if 7 <= hour < 11:
        return "breakfast"
    elif 11 <= hour < 15:
        return "lunch"
    elif 15 <= hour < 18:
        return "snack"
    elif 18 <= hour < 23:
        return "dinner"
    else:
        return "late_night"


def safe_sample(df, n, weight_col="popularity_score"):
    """Sample n rows from df using normalized weights, safely."""
    if df.empty or n <= 0:
        return df.iloc[:0]
    n = min(n, len(df))
    weights = df[weight_col].values.astype(float)
    if weights.sum() == 0:
        weights = np.ones(len(weights))
    weights = weights / weights.sum()
    chosen = np.random.choice(len(df), size=n, replace=False, p=weights)
    return df.iloc[chosen]


def pick_cart_items(menu_df, meal_type, user):
    """
    Pick items for a cart with realistic meal composition patterns.
    Uses ITEM_PAIRINGS for item-level co-purchase affinity.
    Returns list of item_ids and total value.
    """
    if menu_df.empty:
        return [], 0
    
    items_by_cat = {}
    for cat in ["starter", "main", "side", "beverage", "dessert"]:
        items_by_cat[cat] = menu_df[menu_df["category"] == cat]
    
    cart_items_df = pd.DataFrame()
    
    # --- STEP 0: Determine cart size (power-law distribution) ---
    # 5% of orders are single-item (just a drink or snack)
    if random.random() < 0.05:
        single_cat = random.choice(["beverage", "starter", "main"])
        if not items_by_cat[single_cat].empty:
            item = safe_sample(items_by_cat[single_cat], 1)
            return item["item_id"].tolist(), item["price"].sum()
        return [], 0
    
    # Target cart size: power-law skewed toward 2-3 items
    target_size = min(int(np.random.pareto(1.5) + 2), 8)
    
    # --- STEP 1: Pick 1-2 main items (core of the order) ---
    if not items_by_cat["main"].empty:
        n_mains = np.random.choice([1, 2], p=[0.65, 0.35])
        mains = safe_sample(items_by_cat["main"], n_mains)
        cart_items_df = pd.concat([cart_items_df, mains])
    
    # --- STEP 2: Use ITEM_PAIRINGS to add co-purchased items ---
    cart_item_names = set(cart_items_df["item_name"].values) if not cart_items_df.empty else set()
    menu_name_to_row = {row["item_name"]: row for _, row in menu_df.iterrows()}
    
    for anchor_name in list(cart_item_names):
        if anchor_name in ITEM_PAIRINGS:
            pairs = ITEM_PAIRINGS[anchor_name]
            for paired_name, affinity in pairs:
                if len(cart_items_df) >= target_size:
                    break
                if paired_name in cart_item_names:
                    continue  # Already in cart
                if paired_name not in menu_name_to_row:
                    continue  # Not on this restaurant's menu
                    
                # Affinity is the probability of adding this paired item
                # Add noise: ±20% variation
                noisy_affinity = affinity * random.uniform(0.8, 1.2)
                if random.random() < noisy_affinity:
                    paired_row = menu_name_to_row[paired_name]
                    cart_items_df = pd.concat([cart_items_df, pd.DataFrame([paired_row])])
                    cart_item_names.add(paired_name)
    
    # --- STEP 3: Fill remaining slots by category if cart is small ---
    if len(cart_items_df) < 2:
        # Side probability
        if not items_by_cat["side"].empty and random.random() < 0.60:
            n_sides = np.random.choice([1, 2], p=[0.7, 0.3])
            sides = safe_sample(items_by_cat["side"], n_sides)
            cart_items_df = pd.concat([cart_items_df, sides])
        
        # Beverage
        bev_prob = 0.35
        if meal_type in ["breakfast", "snack"]: bev_prob = 0.50
        if not items_by_cat["beverage"].empty and random.random() < bev_prob:
            bev = safe_sample(items_by_cat["beverage"], 1)
            cart_items_df = pd.concat([cart_items_df, bev])
    
    # --- STEP 4: Persona and segment adjustments ---
    segment = user["segment"]
    persona = user.get("persona", "Value Seeker")
    
    # Starter — more likely for dinner/premium/gourmet
    starter_prob = 0.15
    if meal_type == "dinner": starter_prob = 0.30
    if segment == "premium": starter_prob += 0.15
    if persona == "Gourmet Foodie": starter_prob += 0.10
    if not items_by_cat["starter"].empty and random.random() < starter_prob and len(cart_items_df) < target_size:
        starter = safe_sample(items_by_cat["starter"], 1)
        cart_items_df = pd.concat([cart_items_df, starter])
    
    # Dessert — more likely for dinner/premium/family
    dessert_prob = 0.18
    if meal_type == "dinner": dessert_prob = 0.28
    if segment == "premium": dessert_prob += 0.10
    if persona == "Family Orderer": dessert_prob += 0.10
    if not items_by_cat["dessert"].empty and random.random() < dessert_prob and len(cart_items_df) < target_size:
        dessert = safe_sample(items_by_cat["dessert"], 1)
        cart_items_df = pd.concat([cart_items_df, dessert])
    
    # --- STEP 5: Add noise item (10% of orders) ---
    if random.random() < 0.10 and len(cart_items_df) < target_size:
        noise_item = menu_df.sample(1)
        cart_items_df = pd.concat([cart_items_df, noise_item])
    
    if cart_items_df.empty:
        return [], 0

    # Filter based on user dietary preferences
    user_diet = user.get("dietary_pref", "None")
    if user_diet != "None" and user_diet != "nan":
        if user_diet == "Vegetarian":
            filtered = cart_items_df[cart_items_df["is_veg"] == True]
        elif user_diet == "Vegan":
            filtered = cart_items_df[cart_items_df["dietary_tags"].str.contains("Vegan", na=False)]
        elif user_diet == "Gluten-Free":
            filtered = cart_items_df[cart_items_df["dietary_tags"].str.contains("Gluten-Free", na=False)]
        elif user_diet == "Keto":
            filtered = cart_items_df[cart_items_df["dietary_tags"].str.contains("Keto", na=False)]
        else:
            filtered = cart_items_df
        if not filtered.empty:
            cart_items_df = filtered

    # Deduplicate by item_id
    cart_items_df = cart_items_df.drop_duplicates(subset=["item_id"])
    
    if cart_items_df.empty:
        return [], 0

    return cart_items_df["item_id"].tolist(), cart_items_df["price"].sum()



def generate_orders_chunk(chunk_size, user_data, city_to_rests, menu_by_rest, start_date, meal_probs, weathers, occasions, active_users, user_weights, user_favorites, user_history):
    """Generate a chunk of orders with loyalty, repeat-order, and temporal realism."""
    orders = []
    local_history = {}  # Track orders within this chunk for repeat detection
    
    for _ in range(chunk_size):
        idx = np.random.choice(len(active_users), p=user_weights)
        user = active_users.iloc[idx]
        user_id = user["user_id"]
        
        city = user["city"]
        if city not in city_to_rests: continue
        
        # --- LOYALTY: 60% of orders go to favorite restaurants ---
        favs = user_favorites.get(user_id, [])
        if favs and random.random() < 0.60:
            rest_id = random.choice(favs)
        else:
            rest_id = random.choice(city_to_rests[city])
        
        # --- TEMPORAL REALISM ---
        days_offset = random.randint(0, 180)
        order_date = datetime(2025, 3, 1) - timedelta(days=days_offset)
        
        # Weekend dinner bias: Fri/Sat orders skew to dinner and premium
        is_weekend = order_date.weekday() >= 4  # Fri, Sat, Sun
        
        # Payday effect: 1st and 15th have higher AOV orders
        is_payday = order_date.day in [1, 2, 15, 16]
        
        # Time of day: weighted by meal bell curves  
        if is_weekend:
            _hp = [0.015, 0.01, 0.005, 0.003, 0.002, 0.002, 0.01, 0.02, 0.04, 0.06,
                   0.07, 0.08, 0.09, 0.08, 0.05, 0.03, 0.04, 0.05, 0.06, 0.08,
                   0.09, 0.07, 0.04, 0.025]
        else:
            _hp = [0.01, 0.005, 0.003, 0.002, 0.002, 0.003, 0.01, 0.03, 0.06, 0.07,
                   0.06, 0.08, 0.10, 0.09, 0.05, 0.03, 0.03, 0.04, 0.06, 0.09,
                   0.08, 0.06, 0.03, 0.015]
        _hp = np.array(_hp); _hp /= _hp.sum()
        hour = int(np.random.choice(24, p=_hp))

        
        ts = order_date.replace(hour=hour, minute=random.randint(0, 59))
        
        m_probs = [meal_probs[m][hour] for m in meal_probs]
        if sum(m_probs) == 0:
            meal_type = "snack"
        else:
            m_probs = [p/sum(m_probs) for p in m_probs]
            meal_type = np.random.choice(list(meal_probs.keys()), p=m_probs)
        
        # --- SEASONAL WEATHER ---
        month = order_date.month
        if month in [6, 7, 8, 9]:  # Monsoon
            weather = np.random.choice(weathers, p=[0.3, 0.55, 0.15])
        elif month in [3, 4, 5, 10]:  # Summer / early autumn
            weather = np.random.choice(weathers, p=[0.5, 0.1, 0.4])
        else:  # Winter
            weather = np.random.choice(weathers, p=[0.8, 0.1, 0.1])
        
        occasion = np.random.choice(occasions, p=[0.80, 0.10, 0.10])
        # Festivals more likely in Oct-Nov (Diwali/Dussehra season)
        if month in [10, 11]:
            occasion = np.random.choice(occasions, p=[0.60, 0.10, 0.30])
        
        rest_menu = menu_by_rest.get(rest_id, pd.DataFrame())
        if rest_menu.empty: continue
        
        # --- REPEAT ORDER: 35% chance of reordering previous meal ---
        prev_items = local_history.get(f"{user_id}_{rest_id}", None)
        if prev_items and random.random() < 0.35:
            # Reorder same items with ±1 item variation
            items_ordered = list(prev_items)
            if random.random() < 0.3 and len(items_ordered) > 1:
                items_ordered.pop(random.randint(0, len(items_ordered)-1))
            if random.random() < 0.2:
                extra = rest_menu.sample(1).iloc[0]["item_id"]
                items_ordered.append(extra)
            total_val = rest_menu[rest_menu["item_id"].isin(items_ordered)]["price"].sum()
        else:
            items_ordered, total_val = pick_cart_items(rest_menu, meal_type, user)
        
        if not items_ordered: continue
        
        # Save to local history for repeat detection
        local_history[f"{user_id}_{rest_id}"] = items_ordered

        orders.append({
            "user_id": user_id,
            "restaurant_id": rest_id,
            "city": city,
            "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "hour": hour,
            "day_of_week": ts.weekday(),
            "meal_type": meal_type,
            "weather": weather,
            "occasion": occasion,
            "items_ordered": "|".join(map(str, items_ordered)),
            "item_count": len(items_ordered),
            "total_value": round(total_val, 2),
            "is_weekend": is_weekend,
            "is_payday": is_payday,
        })
    return orders

def generate_orders(df_users, df_rests, df_menu, n_orders=500000):
    print(f"📦 Generating orders using {mp.cpu_count()} cores...")
    
    # Pre-group data for speed
    menu_by_rest = {rid: group for rid, group in df_menu.groupby("restaurant_id")}
    city_to_rests = {city: group["restaurant_id"].tolist() for city, group in df_rests.groupby("city")}
    user_data = df_users.set_index("user_id").to_dict(orient="index")
    
    # --- BUILD USER FAVORITES (Restaurant Loyalty) ---
    print("   🔗 Building user-restaurant loyalty graph...")
    user_favorites = {}
    for _, user in df_users[df_users["order_count"] > 0].iterrows():
        city = user["city"]
        if city not in city_to_rests: continue
        city_rests = city_to_rests[city]
        # Each user has 2-5 favorite restaurants
        n_favs = min(random.randint(2, 5), len(city_rests))
        
        # Bias toward restaurants matching user's preferred cuisine
        pref_cuisines = str(user["preferred_cuisines"]).split("|")
        matching_rests = df_rests[
            (df_rests["city"] == city) & 
            (df_rests["cuisine"].isin(pref_cuisines))
        ]["restaurant_id"].tolist()
        
        if matching_rests and len(matching_rests) >= n_favs:
            favs = random.sample(matching_rests, n_favs)
        else:
            favs = random.sample(city_rests, n_favs)
        
        user_favorites[user["user_id"]] = favs
    
    start_date = datetime(2025, 1, 1)
    
    meal_probs = {
        "breakfast": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.6, 0.8, 0.6, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "lunch":     [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.8, 1.0, 0.8, 0.4, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "snack":     [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.6, 0.8, 0.6, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0],
        "dinner":    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.6, 0.9, 1.0, 0.8, 0.4, 0.1],
        "late_night":[0.4, 0.3, 0.2, 0.1, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.4]
    }
    
    weathers = ["Clear", "Rainy", "Hot"]
    occasions = ["None", "Match Day", "Festival"]
    
    active_users = df_users[df_users["order_count"] > 0].copy()
    user_weights = active_users["order_count"].values.astype(float)
    user_weights /= user_weights.sum()

    num_cores = mp.cpu_count()
    chunk_size = n_orders // num_cores
    chunks = [chunk_size] * num_cores
    chunks[-1] += n_orders % num_cores
    
    with mp.Pool(num_cores) as pool:
        func = partial(generate_orders_chunk, user_data=user_data, city_to_rests=city_to_rests, 
                       menu_by_rest=menu_by_rest, start_date=start_date, meal_probs=meal_probs, 
                       weathers=weathers, occasions=occasions, active_users=active_users, 
                       user_weights=user_weights, user_favorites=user_favorites, user_history={})
        results = list(tqdm(pool.imap(func, chunks), total=len(chunks)))
    
    all_orders = [item for sublist in results for item in sublist]
    df_orders = pd.DataFrame(all_orders)
    df_orders["order_id"] = range(1, len(df_orders) + 1)
    
    print(f"   ✅ {len(df_orders)} orders generated")
    if "is_weekend" in df_orders.columns:
        print(f"   📊 Weekend orders: {df_orders['is_weekend'].mean():.1%}")
    return df_orders


def _sigmoid(x):
    """Numerically stable sigmoid."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))


def generate_interactions_chunk(orders_chunk, menu_by_rest, user_data, category_set, n_interactions_per_order):
    """Generate CSAO interactions using a logistic probability model."""
    interactions = []
    for _, order in orders_chunk.iterrows():
        rest_id = order["restaurant_id"]
        if rest_id not in menu_by_rest: continue
        
        rest_menu = menu_by_rest[rest_id]
        cart_item_ids = set(map(int, str(order["items_ordered"]).split("|")))
        
        cart_items_df = rest_menu[rest_menu["item_id"].isin(cart_item_ids)]
        cart_categories = set(cart_items_df["category"].unique())
        cart_item_names = set(cart_items_df["item_name"].values)
        missing_categories = category_set - cart_categories
        
        candidates = rest_menu[~rest_menu["item_id"].isin(cart_item_ids)]
        if candidates.empty: continue
        
        n_show = min(n_interactions_per_order, len(candidates))
        missing_mask = candidates["category"].isin(missing_categories)
        if missing_mask.any():
            n_missing = min(int(n_show * 0.7), missing_mask.sum())
            n_other = n_show - n_missing
            shown_missing = safe_sample(candidates[missing_mask], n_missing) if n_missing > 0 else pd.DataFrame()
            rest_candidates = candidates[~missing_mask]
            shown_other = safe_sample(rest_candidates, n_other) if n_other > 0 and not rest_candidates.empty else pd.DataFrame()
            shown = pd.concat([shown_missing, shown_other])
        else:
            shown = safe_sample(candidates, n_show)
        
        for _, item in shown.iterrows():
            user = user_data.get(order["user_id"], {})
            persona = user.get("persona", "Value Seeker")
            segment = user.get("segment", "mid")
            user_diet = str(user.get("dietary_pref", "None"))
            item_diet_tags = str(item.get("dietary_tags", ""))
            
            # ==========================================
            # LOGISTIC PROBABILITY MODEL
            # ==========================================
            # Instead of additive base_prob, use a logistic function:
            # logit = sum of weighted features → sigmoid → probability
            
            logit = -1.8  # Base intercept (gives ~14% base add rate)
            
            # Feature 1: Missing category (strongest signal)
            is_missing = item["category"] in missing_categories
            if is_missing:
                logit += 1.2  # Strong boost
            
            # Feature 2: Item-level pairing affinity 
            pairing_score = 0.0
            for cart_name in cart_item_names:
                if cart_name in ITEM_PAIRINGS:
                    for paired, aff in ITEM_PAIRINGS[cart_name]:
                        if paired == item["item_name"]:
                            pairing_score = max(pairing_score, aff)
            logit += pairing_score * 2.5  # Very strong when item is a known pair
            
            # Feature 3: Non-linear price sensitivity (sigmoid curve per segment)
            price = item["price"]
            if segment == "budget":
                price_logit = -_sigmoid((price - 100) / 30) * 1.5
            elif segment == "mid":
                price_logit = -_sigmoid((price - 200) / 50) * 1.0
            else:  # premium
                price_logit = -_sigmoid((price - 400) / 80) * 0.5
            logit += price_logit
            
            # Feature 4: Persona alignment
            if persona == "Value Seeker" and price < 100: logit += 0.5
            elif persona == "Gourmet Foodie" and item["avg_rating"] > 4.3: logit += 0.6
            elif persona == "Health Conscious" and "Gluten-Free" in item_diet_tags: logit += 0.7
            elif persona == "Family Orderer" and order["item_count"] > 2: logit += 0.4
            
            # # Feature 5: Dietary fit
            # if user_diet != "None" and user_diet != "nan":
            #     if user_diet in item_diet_tags: logit += 0.8
            #     elif user_diet == "Vegetarian" and item["is_veg"]: logit += 0.5
            #     elif user_diet == "Vegan" and "Vegan" not in item_diet_tags: logit -= 2.0
            # Feature 5: Dietary fit (HARD FILTER)
            if user_diet != "None" and user_diet != "nan":
                # If the user is Vegan and the item is NOT tagged Vegan, SKIP IT
                if user_diet == "Vegan" and "Vegan" not in item_diet_tags:
                    continue 
                
                # If the user is Vegetarian and the item is NOT Veg, SKIP IT
                if user_diet == "Vegetarian" and not item["is_veg"]:
                    continue
                    
                # Boost the score for items that explicitly match the diet
                if user_diet in item_diet_tags:
                    logit += 1.2
            
            # Feature 6: Contextual signals
            weather = order.get("weather", "Clear")
            occasion = order.get("occasion", "None")
            meal_type = order.get("meal_type", "dinner")
            
            if weather == "Rainy" and item["category"] in ["starter", "beverage"]: logit += 0.5
            if weather == "Hot" and item["category"] == "beverage": logit += 0.6
            if occasion == "Match Day" and item["category"] in ["beverage", "starter"]: logit += 0.6
            if occasion == "Festival" and item["category"] == "dessert": logit += 0.5
            if meal_type == "dinner" and item["category"] == "dessert": logit += 0.3
            if meal_type in ["breakfast", "snack"] and item["category"] == "beverage": logit += 0.4
            
            # Feature 7: Popularity
            logit += item["popularity_score"] * 0.5
            
            # Feature 8: Random noise (captures unexplained variance)
            logit += np.random.normal(0, 0.4)
            
            # Convert to probability via sigmoid
            add_prob = float(_sigmoid(logit))
            click_prob = min(add_prob * 2.2, 0.95)
            
            was_clicked = random.random() < click_prob
            was_added = random.random() < add_prob if was_clicked else False
            
            interactions.append({
                "order_id": order["order_id"],
                "user_id": order["user_id"],
                "restaurant_id": rest_id,
                "item_id": item["item_id"],
                "item_category": item["category"],
                "item_price": item["price"],
                "item_is_veg": item["is_veg"],
                "cart_item_count": order["item_count"],
                "cart_total_value": order["total_value"],
                "meal_type": order.get("meal_type", "dinner"),
                "weather": order.get("weather", "Clear"),
                "occasion": order.get("occasion", "None"),
                "hour": order["hour"],
                "day_of_week": order["day_of_week"],
                "missing_category": is_missing,
                "was_clicked": was_clicked,
                "was_added": was_added,
            })
    return interactions


def generate_csao_interactions(df_orders, df_menu, df_users, n_interactions_per_order=8, max_orders=200000):
    print(f"🎯 Generating CSAO interactions using {mp.cpu_count()} cores...")
    
    menu_by_rest = {rid: group for rid, group in df_menu.groupby("restaurant_id")}
    user_data = df_users.set_index("user_id").to_dict(orient="index")
    category_set = set(["starter", "main", "side", "beverage", "dessert"])
    
    if len(df_orders) > max_orders:
        sampled_orders = df_orders.sample(max_orders, random_state=42)
    else:
        sampled_orders = df_orders

    num_cores = mp.cpu_count()
    chunk_size = len(sampled_orders) // num_cores
    order_chunks = [sampled_orders.iloc[i:i + chunk_size] for i in range(0, len(sampled_orders), chunk_size)]
    
    with mp.Pool(num_cores) as pool:
        func = partial(generate_interactions_chunk, menu_by_rest=menu_by_rest, user_data=user_data, 
                       category_set=category_set, n_interactions_per_order=n_interactions_per_order)
        results = list(tqdm(pool.imap(func, order_chunks), total=len(order_chunks)))
        
    all_interactions = [item for sublist in results for item in sublist]
    df_interactions = pd.DataFrame(all_interactions)
    
    print(f"   ✅ {len(df_interactions)} CSAO interactions")
    print(f"   📊 Click rate: {df_interactions['was_clicked'].mean():.2%}")
    print(f"   📊 Add rate:   {df_interactions['was_added'].mean():.2%}")
    return df_interactions


# ============================================================================
# 3. MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("🚀 ZOMATHON PS2 — Synthetic Data Generator")
    print("=" * 60)
    
    # 1. Restaurants
    df_rests, df_menu = generate_restaurants(n_restaurants=5000)
    df_rests.to_csv(os.path.join(OUTPUT_DIR, "restaurants.csv"), index=False)
    df_menu.to_csv(os.path.join(OUTPUT_DIR, "menu_items.csv"), index=False)
    
    # 2. Users
    df_users = generate_users(n_users=50000)
    df_users.to_csv(os.path.join(OUTPUT_DIR, "users.csv"), index=False)
    
    # 3. Orders
    df_orders = generate_orders(df_users, df_rests, df_menu, n_orders=500000)
    df_orders.to_csv(os.path.join(OUTPUT_DIR, "orders.csv"), index=False)
    
    # 4. CSAO Interactions
    df_interactions = generate_csao_interactions(df_orders, df_menu, df_users)
    df_interactions.to_csv(os.path.join(OUTPUT_DIR, "csao_interactions.csv"), index=False)
    
    print("\n" + "=" * 60)
    print("✅ ALL DATA GENERATED SUCCESSFULLY!")
    print("=" * 60)
    print(f"Files saved to: {OUTPUT_DIR}")
    print(f"  • restaurants.csv     — {len(df_rests):,} rows")
    print(f"  • menu_items.csv      — {len(df_menu):,} rows")
    print(f"  • users.csv           — {len(df_users):,} rows")
    print(f"  • orders.csv          — {len(df_orders):,} rows")
    print(f"  • csao_interactions.csv — {len(df_interactions):,} rows")
