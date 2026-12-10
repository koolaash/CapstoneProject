# Policy Retrieval & Grounded Answers (RAG) Report

## 1. Chunking Comparison & Fixed-Size Boundary Impact

| Chunker | Configuration | Chunk Count | Embedding Shape |
| :--- | :--- | :---: | :---: |
| Section Chunker | Split by `## P01`..`## P12` (retains policy ID) | 12 | `(12, 384)` |
| Fixed-Size Chunker | Whole `data/raw/policies.md` in 200-char slices | 15 | `(15, 384)` |

### Three Real Fixed-Size Chunks Breaking Mid-Word / Mid-Sentence

1. **`F01` (chars 200–400, overlaps `P01`, `P02`)**:
   > `' more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.\n\n## P02 - Refund Timelines\nApproved refunds go back to the original paym'`
   - **Impact on meaning**: Starts mid-phrase (`" more after the promised ETA"`), severing the `60 minutes or` threshold and `P01` header, and ends mid-word (`"paym"` instead of `"payment method"`).
2. **`F05` (chars 1000–1200, overlaps `P04`, `P05`)**:
   > `'und of up to 100 percent of the affected item value and the restaurant is flagged for review.\n\n## P05 - Failed Payments with Amount Deducted\nIf money is deducted but the order is not confirmed, the am'`
   - **Impact on meaning**: Starts mid-word (`"und"` from `"refund"`) detached from `P04`'s food-quality conditions, and ends mid-word (`"the am"` from `"the amount is reversed automatically within 48 hours"`), stripping `P05`'s actual resolution timeline.
3. **`F09` (chars 1800–2000, overlaps `P07`, `P08`)**:
   > `'ked up it cannot be cancelled.\n\n## P08 - Promo Codes and Discounts\nOnly one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not co'`
   - **Impact on meaning**: Starts mid-word (`"ked"` from `"picked up"`) and ends mid-word (`"co"` from `"combinable with wallet cashback offers"`), blending two unrelated policies into one embedding vector.

---

## 2. Manual Cosine Similarity Verification

- `cosine_sim(a, b)` in `src/rag.py` computes $\frac{a \cdot b}{\|a\|\|b\|}$ manually with NumPy dot product and L2 norms.
- Verified against `sklearn.metrics.pairwise.cosine_similarity` across all $12 \times 12 = 144$ section vector pairs ($\ge 20$ required).
- **Largest absolute difference**: **`2.38e-07`** (within the `1e-6` tolerance).

---

## 3. Retrieval Evaluation (12 In-Scope Questions)

| # | Query | Expected | Section Top-1 (Score) | Fixed-Size Top-1 (Policies, Score) | Keyword Top-1 (Overlap) |
| :---: | :--- | :---: | :--- | :--- | :--- |
| 1 | My order took over an hour to arrive, do I get any compensation? | P01 | **P01** (0.5474) | **F00** -> `['P01']` (0.5342) | **P01** (2) |
| 2 | When will I get my money back after a refund is approved? | P02 | **P02** (0.6371) | **F02** -> `['P02']` (0.5592) | **P02** (2) |
| 3 | The restaurant forgot to send raita with my order, what can I do? | P03 | **P03** (0.4647) | F08 -> `['P07']` (0.4519) | P07 (2) |
| 4 | My biryani arrived cold and soggy, can I get a refund? | P04 | **P04** (0.4246) | F02 -> `['P02']` (0.3518) | **P04** (2) |
| 5 | My UPI payment was debited but the order was not confirmed. | P05 | **P05** (0.5005) | F07 -> `['P06', 'P07']` (0.4552) | P02 (3) |
| 6 | Can I pay cash on delivery for a 3000 INR order? | P06 | **P06** (0.7163) | **F07** -> `['P06', 'P07']` (0.6483) | P01 (3) |
| 7 | I changed my mind right after placing my order, can I cancel it for free? | P07 | **P07** (0.6244) | **F08** -> `['P07']` (0.6335) | **P07** (3) |
| 8 | Can I apply two promo coupons on the same order? | P08 | **P08** (0.5339) | **F09** -> `['P07', 'P08']` (0.5032) | **P08** (2) |
| 9 | I got a new SIM card, how do I update my mobile number? | P09 | **P09** (0.4571) | **F10** -> `['P08', 'P09']` (0.3610) | **P09** (2) |
| 10 | The app freezes on the cart screen whenever I try to order. | P10 | **P10** (0.5557) | **F12** -> `['P10', 'P11']` (0.4850) | P01 (1) |
| 11 | Do Gold members get free delivery and how do I qualify? | P11 | **P11** (0.7585) | **F12** -> `['P10', 'P11']` (0.4477) | **P11** (4) |
| 12 | My support ticket has been unresolved for 3 days, what happens next? | P12 | **P12** (0.5560) | **F13** -> `['P11', 'P12']` (0.4499) | P02 (2) |

### Summary Metrics

| Method | Hit@1 | Hit@3 |
| :--- | :---: | :---: |
| **Section Chunker + `all-MiniLM-L6-v2`** | **12/12 (100.0%)** | **12/12 (100.0%)** |
| Fixed-Size Chunker (200 chars) + `all-MiniLM-L6-v2` | 9/12 (75.0%) | 11/12 (91.7%) |
| Keyword Baseline (stop-word filtered overlap) | 7/12 (58.3%) | 10/12 (83.3%) |

### Vocabulary-Gap & Failure Explanations

- **Keyword baseline failures (5/12 missed at top-1)**:
  - *Q03 ("forgot raita")*: `P03` uses `"missing or incorrect item"`, not `"forgot"` or `"raita"`; keyword overlap matched `P07` on generic words (`"order"`, `"restaurant"`).
  - *Q05 ("UPI debited")*: `P05` uses `"money is deducted"`, whereas `"UPI"` appears literally in `P02` (`"UPI refunds"`), giving `P02` 3 overlapping tokens vs. 2 for `P05`.
  - *Q10 ("app freezes cart")*: `P10` uses the inflected form `"freezing"`, so exact-token matching missed `"freezes"` and fell back to `P01` on `"order"`.
  - *Q06 & Q12*: Ties on generic terms (`"order"`, `"days"`) pushed `P01`/`P02` ahead of `P06`/`P12`.
- **Fixed-size chunker failures (3/12 missed at top-1)**:
  - Splitting `P04` across `F04`/`F05` and `P05` across `F05`/`F06` diluted their semantic signal, causing Q03 (`F08` -> `P07`), Q04 (`F02` -> `P02`), and Q05 (`F07` -> `P06`/`P07`) to rank other chunks higher.

---

## 4. Hallucination Check & `MIN_SCORE` Calibration

### Out-of-Scope Queries

| Out-of-Scope Query | Top-1 Chunk | Top-1 Score | `answer(query)` Output |
| :--- | :---: | :---: | :--- |
| What is the capital of Australia? | P11 | 0.0207 | `No policy found for this question.` |
| Recommend a good laptop under 60000 rupees | P10 | 0.1381 | `No policy found for this question.` |
| How do I invest in mutual funds? | P02 | 0.0462 | `No policy found for this question.` |

- **Score separation**: Lowest in-scope top-1 score is **0.4246** (`Q04 -> P04`); highest out-of-scope top-1 score is **0.1381** (`laptop`).
- **Chosen `MIN_SCORE = 0.30`** (in `src/llm.py`): Sits cleanly in the `[0.1381, 0.4246]` margin with >0.12 buffer on both sides.
- **Verification**: **12/12** in-scope queries return an answer under 80 words ending with the exact expected policy citation (`[P01]`..`[P12]`), and **3/3** out-of-scope queries return `No policy found for this question.`.

---

## 5. RAG vs. Fine-Tuning

Retrieval-Augmented Generation (RAG) is strongly preferred for customer care policies because thresholds—such as the `50 INR` / `100 INR` late-delivery credits, `2000 INR` COD cap, or `48 hour` escalation SLA—change frequently with business operations. With RAG, updating `data/raw/policies.md` and re-embedding the 12 sections takes seconds and immediately reflects the new rules without GPU fine-tuning or risking stale memorized numbers. Furthermore, grounding the prompt in retrieved `[Pxx]` chunks enforces verifiable citations and clean out-of-scope refusal via `MIN_SCORE`. By contrast, fine-tuning or supervised ML models from **Part B** (predicting order refund risk from tabular features like `delay_ratio` and `customer_tenure_days`) and **Part C** (6-class ticket routing from noisy customer text) are far better suited for structured pattern recognition and classification tasks where decisions depend on learned statistical weights across hundreds of historical examples rather than looking up an explicit written rule.
