# 🍕 Zomathon: Problem Statement 2 — Complete Deep-Dive Guide
## Cart Super Add-On (CSAO) Rail Recommendation System

> **Deadline:** 2nd March, 2:00 PM  
> **Format:** Single PDF, Max 1 MB, No page limit  
> **One submission per team. One problem statement only.**

---

## 1. Understanding the Problem (In Plain English)

Imagine you open Zomato and add a **Chicken Biryani** to your cart. Right now, Zomato might not suggest anything useful — or it suggests something random like a pizza. That's a missed opportunity.

What Zomato *wants* is a smart rail (a horizontal scrollable strip) that appears in the cart screen and says:

> *"People who ordered Chicken Biryani also added: Mirchi Ka Salan, Raita, Gulab Jamun, Thumbs Up"*

But it goes deeper than simple "frequently bought together." The system must:
- **Understand the meal composition** — Biryani needs salan, not another biryani.
- **React in real-time** — Once you add salan, the next suggestion should shift to dessert or drinks, not suggest salan again.
- **Be contextual** — A late-night order should suggest different items than a lunch order. A budget user should see ₹30 add-ons, not ₹300 ones.
- **Be blazing fast** — The entire recommendation must load in **under 200-300 milliseconds**.

**In short:** You're building a production-grade, context-aware, real-time food recommendation engine that maximizes cart value without annoying the customer.

---

## 2. What Exactly You Need to Deliver

Your final PDF submission must contain these four pillars:

### Pillar 1: Model Development
| Component | What to Include |
|---|---|
| Data Preprocessing | How you cleaned, transformed, and prepared your synthetic data |
| Feature Engineering | What features you created and *why* each one matters |
| Model Training Code | Public link to a notebook/repo with well-documented code |
| Hyperparameter Tuning | What parameters you tuned, what method you used (grid search, Bayesian, etc.) |

### Pillar 2: Evaluation Results
| Component | What to Include |
|---|---|
| Hold-out Test Metrics | AUC, Precision@K, Recall@K, NDCG on a temporally-split test set |
| Error Analysis | Where your model fails — which segments, which times, which cuisines |
| Baseline Comparison | Compare your model against a simple baseline (e.g., popularity-based, random) |

### Pillar 3: Technical Architecture
| Component | What to Include |
|---|---|
| System Architecture Diagram | End-to-end flow from user action to recommendation display |
| Design Decisions | Why you chose this architecture over alternatives |
| Scalability Plan | How it handles millions of requests during peak dinner rush |
| Latency Breakdown | How each component (feature retrieval, model inference, ranking) fits within 300ms |

### Pillar 4: Business Impact Analysis
| Component | What to Include |
|---|---|
| Projected AOV Lift | Estimate how much average order value increases |
| Segment Breakdown | Performance across user types (new, premium, budget) |
| A/B Testing Plan | How you'd test this live against the current system |
| Deployment Recommendation | Phased rollout strategy |

---

## 3. The Data Problem (Critical — No Dataset Provided!)

Zomato will **NOT** give you any data. You must generate your own synthetic dataset. This is worth **20% of your score**, so treat it seriously.

### What Your Dummy Data Must Simulate

**User Profiles (~50K-100K users):**
- `user_id`, `city`, `segment` (budget/premium/occasional), `signup_date`
- `preferred_cuisines`, `avg_order_value`, `order_frequency`
- Some users should have rich history; others should be "cold start" users with 0-2 orders

**Restaurants (~5K-10K):**
- `restaurant_id`, `name`, `city`, `cuisine_type`, `price_range` (₹, ₹₹, ₹₹₹)
- `rating`, `is_chain`, `avg_delivery_time`, `menu_size`
- Menu items for each restaurant with categories (starters, mains, sides, beverages, desserts)

**Menu Items (~50K-100K items across all restaurants):**
- `item_id`, `restaurant_id`, `item_name`, `category`, `price`, `is_veg`
- `popularity_score`, `avg_rating`

**Orders (~500K-1M historical orders):**
- `order_id`, `user_id`, `restaurant_id`, `timestamp`, `city`, `total_value`
- `items_ordered` (list of item_ids with quantities)
- `meal_type` (breakfast/lunch/snack/dinner/late-night) — derived from timestamp

**CSAO Interactions (the gold standard label):**
- `order_id`, `item_shown_in_rail`, `was_clicked`, `was_added_to_cart`
- This is what your model ultimately predicts: **will the user add this recommended item?**

### Making Data Realistic (What Judges Look For)

| Realism Factor | How to Simulate |
|---|---|
| **Meal patterns** | Biryani orders should correlate with raita/salan. Pizza should correlate with coke/garlic bread. Don't make items randomly co-occur. |
| **Time patterns** | More tea/coffee orders in morning. More dessert at dinner. Late-night = comfort food. |
| **City behavior** | South Indian food dominant in Chennai/Bangalore. North Indian in Delhi. |
| **Price sensitivity** | Budget users rarely add items > ₹100. Premium users add desserts freely. |
| **Sparse histories** | 30% of users should have < 3 orders (cold start). Don't give everyone 100 orders. |
| **Cart size variation** | Some orders have 1 item, some have 8+. Average should be ~2-3 items. |
| **Noise** | Some users add random items. Don't make every pattern perfect. |

---

## 4. Model Architecture — What Approach to Take

### 4a. Problem Framing Options

You can frame this problem in multiple ways. The judges care about **why** you chose your framing.

| Framing | Description | Pros | Cons |
|---|---|---|---|
| **Binary Classification** | For each candidate item, predict P(user adds item to cart) | Simple, interpretable | Doesn't model item-to-item relationships |
| **Learning-to-Rank (LTR)** | Rank all candidate items by relevance | Directly optimizes ranking quality (NDCG) | Needs pairwise/listwise training data |
| **Sequential Recommendation** | Model cart as a sequence; predict next item | Captures the dynamic "meal completion" logic | More complex to build and serve |
| **Two-Tower / Retrieval + Ranking** | Fast retrieval of candidates → precise ranking | Production-proven at scale, low latency | Requires separate training of both stages |

> **Recommended:** Use a **Two-Stage architecture (Retrieval + Ranking)** as the production backbone, with a sequential component to handle cart transitions. This is what real-world recommendation systems at Zomato/Uber/DoorDash actually use.

### 4b. Suggested Architecture (Two-Stage)

```
User opens cart
    │
    ▼
┌──────────────────────────┐
│  STAGE 1: CANDIDATE      │   ← Fast retrieval (~50-100ms)
│  RETRIEVAL               │
│  - ANN (Approximate      │
│    Nearest Neighbors)     │
│  - Pre-computed item      │
│    embeddings             │
│  - Filter by restaurant,  │
│    dietary preference     │
│  Output: ~50-100 candidates│
└──────────────────────────┘
    │
    ▼
┌──────────────────────────┐
│  STAGE 2: RANKING        │   ← Precise scoring (~100-150ms)
│  - Deep ranking model     │
│    (DeepFM / DCN / GBDT) │
│  - Uses rich features:    │
│    user, cart, context,   │
│    item                   │
│  Output: Top 8-10 items   │
│  with P(add) scores       │
└──────────────────────────┘
    │
    ▼
┌──────────────────────────┐
│  STAGE 3: RE-RANKING     │   ← Business rules (~10-20ms)
│  - Diversity filter       │
│  - Price range filter     │
│  - Already-in-cart filter │
│  Output: Final 8-10 items │
│  displayed on CSAO rail   │
└──────────────────────────┘
```

**Total latency: ~160-270ms ✅ (under 300ms)**

### 4c. The "AI Edge" — Using LLMs (Bonus Points!)

The evaluation criteria **explicitly** say:

> *"Extra weight will be given to teams that creatively leverage modern, state-of-the-art AI (LLMs)"*

Here are concrete ways to use LLMs:

| Use Case | How |
|---|---|
| **Synthetic Data Generation** | Use an LLM to generate realistic restaurant menus with proper meal pairings. Much better than random item names. |
| **Item Embeddings** | Use a text embedding model (e.g., `sentence-transformers`) to embed dish names + descriptions. "Paneer Butter Masala" will be close to "Naan" in embedding space. |
| **Meal Completion Logic** | Prompt an LLM: *"Given a cart with [Biryani, Raita], what complementary items would complete this meal?"* Use the output as training signal or as a fallback. |
| **Cold Start Handling** | For new restaurants with no order history, use LLM to analyze the menu text and infer likely pairings. |
| **Explainability** | Generate natural language reasons: *"Added because most biryani lovers pair it with salan"* |

> ⚠️ **Important:** LLMs are too slow for real-time inference at 300ms. Use them **offline** (data generation, embedding pre-computation, training signal augmentation) not in the live serving path.

---

## 5. The Sequential Cart Logic (Critical Differentiator)

This is one of the **hardest and most important** parts. You must show that your model dynamically adapts as items are added.

### Example Flow:
```
Cart State 1: [Chicken Biryani]
  → Recommend: Mirchi Ka Salan, Raita, Dal, Gulab Jamun, Coke, Lassi, Papad, Salad

User adds Mirchi Ka Salan.

Cart State 2: [Chicken Biryani, Mirchi Ka Salan]
  → Recommend: Raita, Gulab Jamun, Coke, Lassi, Papad, Salad, Double Ka Meetha, Phirni
  (Note: Salan is gone. Desserts and drinks are now ranked higher because the main+side combo is complete.)

User adds Gulab Jamun.

Cart State 3: [Chicken Biryani, Mirchi Ka Salan, Gulab Jamun]
  → Recommend: Coke, Lassi, Raita, Papad, Salad, Phirni, Buttermilk, Water
  (Now drinks dominate because main + side + dessert are all covered.)
```

### How to Implement This:
1. **Re-run the model on every cart change** — The entire retrieval + ranking pipeline re-executes with the updated cart features.
2. **Cart-aware features:** Calculate what "meal slots" are filled (has_main, has_side, has_dessert, has_beverage) and use these as input features.
3. **Attention mechanisms:** If using a neural model, use attention over cart items so the model learns which items in the cart influence the next recommendation.

---

## 6. Evaluation Criteria — Detailed Breakdown & What Judges Want

### Criterion 1: Data Preparation & Feature Engineering (20%)

| What They Want | How to Score High |
|---|---|
| Realistic dummy data | Model city-level food preferences, time-based patterns, price sensitivity |
| Contextual features | Cart-level aggregates (total price, item count, categories present), session features |
| Feature pipeline clarity | Draw a diagram showing: raw data → feature store → real-time features → model |
| Cold start strategy | Separate pipeline for new users (use popularity-based fallback + LLM-inferred menu pairings) |

### Criterion 2: Ideation & Problem Formulation (15%)

| What They Want | How to Score High |
|---|---|
| Clear mathematical framing | State explicitly: "We frame this as a pointwise ranking problem where..." |
| Constraint handling | Describe your cold start approach, diversity enforcement, and incomplete meal detection |

### Criterion 3: Model Architecture & AI Edge (20%)

| What They Want | How to Score High |
|---|---|
| Justified architecture | Don't just say "We used XGBoost." Show a comparison table of alternatives and explain trade-offs |
| Sequential cart handling | Show the re-ranking flow as cart state changes. Include a worked example |
| LLM usage (bonus) | Use LLMs for data generation, embeddings, or offline augmentation — show it concretely |

### Criterion 4: Model Evaluation & Fine-Tuning (15%)

| What They Want | How to Score High |
|---|---|
| Temporal split | Split by time: train on orders before date X, test on orders after date X. Never random split. |
| Multiple metrics | Report AUC, Precision@5, Recall@10, NDCG@10. Don't just report one number. |
| Error analysis | Show which segments underperform. "Model struggles with cold-start users in Tier-2 cities" |
| Hyperparameter strategy | Show tuning curves. Discuss accuracy vs. latency trade-off |

### Criterion 5: System Design & Production Readiness (15%)

| What They Want | How to Score High |
|---|---|
| Latency budget breakdown | Show a table: Feature retrieval = 30ms, Candidate generation = 50ms, Ranking = 100ms, etc. |
| Scalability | "At 10M daily orders with 3 cart updates each = 30M inference calls/day. Our system handles X QPS." |
| Benchmarking strategy | Propose load testing with tools like Locust or k6 before production deployment |

### Criterion 6: Business Impact & A/B Testing (15%)

| What They Want | How to Score High |
|---|---|
| Metric translation | "Our model's Precision@5 of 0.35 means 35% of shown items get added → projected AOV lift of ₹25 per order" |
| A/B testing design | Control group (current system) vs. treatment (your model). Define guardrail metrics (cart abandonment rate must not increase by > 1%) |
| Baseline comparison | Show your model vs. a simple popularity-based baseline. Quantify the improvement. |

---

## 7. Penalties to Avoid

| Penalty | How to Avoid |
|---|---|
| No connection to success metrics | Always map back to AOV, C2O ratio, acceptance rate, and attach rate |
| Purely model-focused submission | You MUST include system design, data pipeline, and business analysis |
| Irrelevant recommendations shown | Include diversity and relevance filters in your re-ranking stage |
| Ignoring latency constraints | Provide a concrete latency budget; don't just say "it's fast" |

---

## 8. Submission Checklist

- [ ] **Chose Problem Statement 2** (you can only pick one)
- [ ] Single PDF, under 1 MB
- [ ] All links (GitHub, Colab, dataset) set to **public access**
- [ ] Clear problem understanding and framing
- [ ] Synthetic dataset with realistic patterns
- [ ] Feature engineering pipeline documented
- [ ] Model architecture with justification
- [ ] LLM/AI usage for bonus points
- [ ] Sequential cart logic demonstrated
- [ ] Offline evaluation with temporal split
- [ ] Error analysis across segments
- [ ] System architecture diagram with latency breakdown
- [ ] Business impact projections (AOV lift, acceptance rate)
- [ ] A/B testing framework proposed
- [ ] Baseline comparison included
- [ ] Submitted on BlockseBlock before **2nd March, 2:00 PM**

---

## 9. Winning Formula (TL;DR)

```
WINNING SUBMISSION = 
    Realistic Synthetic Data (city/time/price patterns)
  + Two-Stage Architecture (Retrieval → Ranking → Re-ranking)  
  + Sequential Cart Logic (dynamic re-recommendation)
  + Creative LLM Usage (embeddings, data gen, cold start)
  + Latency Budget Proof (< 300ms with breakdown)
  + Business Impact Math (Precision → AOV → Revenue)
  + Rigorous A/B Testing Design (with guardrails)
  + Clean, Well-Documented Code (public links)
```

> **Remember:** There is no single "correct" answer. The judges value your **creativity, depth of thinking, and end-to-end approach** more than any one specific model choice. Show that you understand the *business* as much as the *math*.
