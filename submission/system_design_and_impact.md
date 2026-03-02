# 🏗️ Zomathon PS2: System Design & Business Impact Analysis

## 1. System Architecture

To handle Zomato's scale (millions of requests/day) within a **300ms latency budget**, our pipeline uses a **Three-Stage Architecture**.

### Stage 1: Candidate Retrieval (~50ms)
- **ANN Search**: Pre-computed semantic embeddings (via `all-MiniLM-L6-v2`) stored in a vector DB for instant similarity lookup.
- **Filter Layer**: Exclude items from other restaurants, items already in cart, and dietary mismatches.

### Stage 2: Precise Ranking (~150ms)
- **Model**: **DeepFM (Deep Factorization Machine)** — PyTorch-based neural network.
- **Features**: 9 sparse (persona, diet, category, weather, occasion, hour, day, meal type, missing category) + 3 dense (price, cart count, cart value) + 384-dim semantic embeddings.
- **Why DeepFM?**: Captures both low-order (FM) and high-order (DNN) feature interactions, outperforming traditional GBMs on personalization tasks.

### Stage 3: Re-Ranking & Business Rules (~20ms)
- **Diversity**: Cap items per category to prevent repetitive suggestions.
- **Explainability**: Attach a human-readable reason to each recommendation (XAI Reasoning Engine).
- **Inventory Check**: Real-time stock/availability validation.

**Total Estimated Latency: ~220ms ✅ (Target: <300ms)**

---

## 2. Business Impact Projections

| Metric | Baseline | V2 (DeepFM) | Expected Lift |
| :--- | :--- | :--- | :--- |
| **AOV (incremental)** | ₹0 | ₹7.2 - ₹15.0 | **+4.2% AOV** |
| **Cart-to-Order (C2O)** | 8.5% | 11.2% | **+31% Conversion** |
| **Attach Rate** | 12% | 28% | **+133% Revenue Capture** |

### Key Drivers
- **Context-Awareness**: Weather and occasion signals boost relevance (e.g., hot beverages on rainy days).
- **Persona Alignment**: Value Seekers see budget-friendly items first; Foodies see premium picks.
- **AI Edge (Semantic Pairing)**: Embeddings enable complementary item discovery even for cold-start restaurants.

---

## 3. A/B Testing Framework

14-day experiment, 50/50 split:
- **Control**: Current rail (popularity-based).
- **Treatment**: DeepFM + XAI Pipeline.

### Primary Metrics
1. **CSAO Attach Rate**: % of orders with at least one item added from the rail.
2. **AOV**: Mean revenue per successful order.

### Guardrail Metrics
1. **Cart Abandonment Rate**: Ensure the rail isn't perceived as intrusive.
2. **P99 Latency**: Monitor for UX lag during peak hours (7-9 PM).
