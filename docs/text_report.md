# Part C: Ticket Text Classification Report

## 1. Text Cleaning & Preprocessing

`clean_text(s)` in [src/text.py](file:///e:/capstone%20masai/src/text.py) applies transformations in strict order:
1. Lowercase (`s.lower()`)
2. Regex removal of URLs, `@mentions`, `#hashtags`, and order references (e.g., `order #ORD000123`)
3. Removal of all remaining punctuation and digits (`[^a-z\s]`)
4. Whitespace tokenization into clean alphabetic words

Verified across all 900 tickets in `data/raw/tickets.csv`: zero URLs, mentions, hashtags, order references, punctuation, or digits remain. `preprocess(s)` additionally removes English stop words (`sklearn.feature_extraction.text.ENGLISH_STOP_WORDS`) and applies deterministic suffix stemming.

### Sample Tickets: Original vs. Cleaned & Preprocessed

| Ticket ID | Original `ticket_text` | `clean_text` Output | `preprocess` Output |
| :--- | :--- | :--- | :--- |
| `T0545` | `I was promised a refund but nothing has come back to my account, very disappointed!!!` | `i was promised a refund but nothing has come back to my account very disappointed` | `promis refund come account disappoint` |
| `T0261` | `incomplete order delivered, the raita is absent https://help.example.com/t/6474` | `incomplete order delivered the raita is absent` | `incomplete order deliver raita absent` |
| `T0542` | `how many more days will the refund take to reflect, also why is my dinner so delayed, please help order #ORD003456` | `how many more days will the refund take to reflect also why is my dinner so delayed please help` | `day refund reflect dinner delay help` |
| `T0814` | `kyc verification is stuck and I cannot continue @support #worstservice` | `kyc verification is stuck and i cannot continue` | `kyc verificate stuck continue` |
| `T0617` | `THE COLD COFFEE WAS SPILLED EVERYWHERE AND THE PACKING WAS LEAKING, ALSO MY ITEM WAS NOT IN THE PACKAGE AT ALL` | `the cold coffee was spilled everywhere and the packing was leaking also my item was not in the package at all` | `cold coffee spill pack leak item package` |

### Stemming vs. Lemmatization

| Original Word | Stemmed Form (`_stem_word`) | Lemmatized Form |
| :--- | :--- | :--- |
| `promised` | `promis` | `promise` |
| `verification` | `verificate` | `verification` |
| `disappointed` | `disappoint` | `disappointed` (adj) / `disappoint` (verb) |

**Why this choice suits customer-care routing:** Suffix stemming is fast, zero-dependency, and collapses morphological variants (`deliver`/`delivered`/`delivery`, `delay`/`delayed`, `leak`/`leaking`) into shared tokens for sparse TF-IDF features without requiring POS tagging, while Classifier 2 uses `clean_text` (un-stemmed natural phrasing) so the pretrained `all-MiniLM-L6-v2` transformer preserves full semantic context.

---

## 2. Bag of Words, TF-IDF & Manual Calculation

Over all 900 preprocessed tickets:

| Representation | Vocabulary Size | Matrix Shape | Zero Cells (%) |
| :--- | ---: | :---: | ---: |
| Bag of Words (`CountVectorizer`) | 173 | `(900, 173)` | 96.1927% |
| TF-IDF (`TfidfVectorizer`) | 173 | `(900, 173)` | 96.1927% |

### Step-by-Step `tfidf_manual` Calculation (`doc_index = 0`, Ticket `T0545`)

- **Preprocessed document (`corpus[0]`):** `"promis refund come account disappoint"` ($N_{\text{terms}} = 5$)
- **Total corpus size:** $N_{\text{docs}} = 900$
- **Target term:** `"come"`
  - $\text{count}(\text{"come"}, d_0) = 1$
  - $\text{TF} = \frac{1}{5} = 0.200000$
  - $\text{df}(\text{"come"}) = 25$ documents contain `"come"`
  - $\text{IDF} = \ln\left(\frac{900}{25}\right) = \ln(36) = 3.583519$
  - $\text{TF-IDF} = 0.200000 \times 3.583519 = 0.716704$
  - `tfidf_manual(corpus, 0, "come")` returns **`0.716704`** (exact match to 6 decimal places).

#### Top 5 Terms for Ticket `T0545` (`doc_index = 0`)

| Rank | Term | Count in Doc | Docs Containing Term | TF | IDF | `tfidf_manual` Score |
| :---: | :--- | :---: | :---: | :---: | :---: | ---: |
| 1 | `come` | 1 | 25 | 0.200000 | 3.583519 | **0.716704** |
| 2 | `promis` | 1 | 54 | 0.200000 | 2.813411 | **0.562682** |
| 3 | `account` | 1 | 66 | 0.200000 | 2.612740 | **0.522548** |
| 4 | `disappoint` | 1 | 71 | 0.200000 | 2.539714 | **0.507943** |
| 5 | `refund` | 1 | 129 | 0.200000 | 1.942581 | **0.388516** |

---

## 3. Dataset Class Balance & Split

The dataset contains 900 tickets evenly balanced across 6 categories (80/20 stratified split with `random_state=42` yields 720 train / 180 test):

| Category | Total Count | Train Count (80%) | Test Count (20%) |
| :--- | ---: | ---: | ---: |
| `app_or_account` | 150 | 120 | 30 |
| `food_quality` | 150 | 120 | 30 |
| `late_delivery` | 150 | 120 | 30 |
| `payment_failure` | 150 | 120 | 30 |
| `refund_status` | 150 | 120 | 30 |
| `wrong_or_missing_item` | 150 | 120 | 30 |
| **Total** | **900** | **720** | **180** |

---

## 4. Classifier 1: TF-IDF + LogisticRegression

- **Pipeline:** `TfidfVectorizer()` + `LogisticRegression(max_iter=1000, random_state=42)` fitted on train only; saved to [models/ticket_tfidf_v1.pkl](file:///e:/capstone%20masai/models/ticket_tfidf_v1.pkl).
- **Test Macro-F1:** **0.9500** (Accuracy: **0.9500**, exceeds 0.85 threshold).

### Per-Class Test Metrics (Classifier 1)

| Category | Precision | Recall | F1-Score | Support |
| :--- | ---: | ---: | ---: | ---: |
| `app_or_account` | 0.9032 | 0.9333 | 0.9180 | 30 |
| `food_quality` | 1.0000 | 0.9333 | 0.9655 | 30 |
| `late_delivery` | 0.9355 | 0.9667 | 0.9508 | 30 |
| `payment_failure` | 0.9375 | 1.0000 | 0.9677 | 30 |
| `refund_status` | 1.0000 | 0.9000 | 0.9474 | 30 |
| `wrong_or_missing_item` | 0.9355 | 0.9667 | 0.9508 | 30 |
| **Macro Avg** | **0.9519** | **0.9500** | **0.9500** | **180** |

### 6x6 Confusion Matrix (Classifier 1, Rows = True, Cols = Predicted)

| True \ Predicted | `app_or_account` | `food_quality` | `late_delivery` | `payment_failure` | `refund_status` | `wrong_or_missing_item` | Row Sum |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `app_or_account` | **28** | 0 | 1 | 1 | 0 | 0 | 30 |
| `food_quality` | 1 | **28** | 0 | 0 | 0 | 1 | 30 |
| `late_delivery` | 1 | 0 | **29** | 0 | 0 | 0 | 30 |
| `payment_failure` | 0 | 0 | 0 | **30** | 0 | 0 | 30 |
| `refund_status` | 1 | 0 | 0 | 1 | **27** | 1 | 30 |
| `wrong_or_missing_item` | 0 | 0 | 1 | 0 | 0 | **29** | 30 |

---

## 5. Classifier 2: `all-MiniLM-L6-v2` + PyTorch MLP

- **Embeddings:** `all-MiniLM-L6-v2` on `clean_text` (asserted 384 columns: `(720, 384)` train, `(180, 384)` test).
- **Architecture:** `Linear(384, 128) -> ReLU -> Dropout(0.3) -> Linear(128, 64) -> ReLU -> Dropout(0.2) -> Linear(64, 6)` (raw logits).
- **Training:** `nn.CrossEntropyLoss`, `Adam(lr=0.001, weight_decay=0.0001)`, 120 epochs, explicit 5-step loop; evaluated in `model.eval()` with `torch.no_grad()`. Saved to [models/ticket_mlp_v1.pt](file:///e:/capstone%20masai/models/ticket_mlp_v1.pt).
- **Test Macro-F1:** **0.9777** (Accuracy: **0.9778**).

### Per-Class Test Metrics (Classifier 2)

| Category | Precision | Recall | F1-Score | Support |
| :--- | ---: | ---: | ---: | ---: |
| `app_or_account` | 0.9667 | 0.9667 | 0.9667 | 30 |
| `food_quality` | 1.0000 | 0.9667 | 0.9831 | 30 |
| `late_delivery` | 1.0000 | 1.0000 | 1.0000 | 30 |
| `payment_failure` | 0.9677 | 1.0000 | 0.9836 | 30 |
| `refund_status` | 0.9655 | 0.9333 | 0.9492 | 30 |
| `wrong_or_missing_item` | 0.9677 | 1.0000 | 0.9836 | 30 |
| **Macro Avg** | **0.9779** | **0.9778** | **0.9777** | **180** |

### 6x6 Confusion Matrix (Classifier 2, Rows = True, Cols = Predicted)

| True \ Predicted | `app_or_account` | `food_quality` | `late_delivery` | `payment_failure` | `refund_status` | `wrong_or_missing_item` | Row Sum |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `app_or_account` | **29** | 0 | 0 | 1 | 0 | 0 | 30 |
| `food_quality` | 0 | **29** | 0 | 0 | 1 | 0 | 30 |
| `late_delivery` | 0 | 0 | **30** | 0 | 0 | 0 | 30 |
| `payment_failure` | 0 | 0 | 0 | **30** | 0 | 0 | 30 |
| `refund_status` | 1 | 0 | 0 | 0 | **28** | 1 | 30 |
| `wrong_or_missing_item` | 0 | 0 | 0 | 0 | 0 | **30** | 30 |

### Training Loss History (Every 10 Epochs)

| Epoch | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 100 | 110 | 120 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Loss** | 1.7332 | 1.5863 | 1.3073 | 0.9200 | 0.5818 | 0.3727 | 0.2498 | 0.1762 | 0.1556 | 0.1309 | 0.1105 | 0.0930 |

**Overfitting Assessment:** Training loss decreases smoothly from 1.7332 at epoch 10 to 0.0930 at epoch 120 while test macro-F1 reaches 0.9777 (only 4 misclassifications out of 180 test tickets), indicating strong generalization without harmful overfitting. Dropout (0.3 and 0.2) and L2 weight decay (`1e-4`) prevent the MLP from memorizing idiosyncratic phrasing in the 720-ticket training set.

---

## 6. Model Comparison, Error Analysis & Selection

### Classifier Comparison

| Metric / Aspect | Classifier 1: TF-IDF + LogisticRegression | Classifier 2: `all-MiniLM-L6-v2` + PyTorch MLP |
| :--- | :---: | :---: |
| Input Representation | Sparse 173-dim TF-IDF (`preprocess`) | Dense 384-dim MiniLM embeddings (`clean_text`) |
| Test Accuracy | 0.9500 (171/180) | **0.9778 (176/180)** |
| Test Macro-F1 | 0.9500 | **0.9777** |
| Test Errors | 9 | **4** |
| Artifact | [models/ticket_tfidf_v1.pkl](file:///e:/capstone%20masai/models/ticket_tfidf_v1.pkl) | [models/ticket_mlp_v1.pt](file:///e:/capstone%20masai/models/ticket_mlp_v1.pt) |

### Misclassified Test Tickets (Error Analysis)

| Ticket ID | Ticket Text | True Category | Predicted Category | Classifier | Likely Cause |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `T0596` | `"Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!!"` | `refund_status` | `wrong_or_missing_item` | Both (C1 & C2) | Multi-issue ticket: mentions both missing/wrong item and unreturned refund; second clause dominates. |
| `T0514` | `"cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice"` | `refund_status` | `app_or_account` | Both (C1 & C2) | Multi-issue ticket: app crash symptom ("app crashes every time I open the cart") outweighs refund clause. |
| `T0756` | `"unable to update my delivery address in the application, also the wallet payment did not go through yet money is gone order #ORD001761"` | `app_or_account` | `payment_failure` | Both (C1 & C2) | Multi-issue ticket: wallet payment failure phrasing ("payment did not go through yet money is gone") is stronger than address-update issue. |
| `T0646` | `"The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!!"` | `food_quality` | `refund_status` | Classifier 2 (MLP) | Multi-issue ticket: secondary refund complaint overrides initial food quality issue. |
| `T0547` | `"refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced, thanks"` | `refund_status` | `payment_failure` | Classifier 1 (TF-IDF) | Lexical overlap between `refund` and `transaction declined`/`balance reduced` pulls sparse linear weights toward `payment_failure`. |
| `T0177` | `"MY COLD COFFEE WAS NOT IN THE PACKAGE AT ALL, ALSO THE DELIVERY PARTNER IS TAKING FOREVER AND THE TRACKER IS STUCK order #ORD000288 @support #worstservice"` | `wrong_or_missing_item` | `late_delivery` | Classifier 1 (TF-IDF) | Strong `delivery partner` / `tracker stuck` n-grams outweigh `not in the package`. |
| `T0744` | `"FOUND A HAIR IN MY BUTTER NAAN, THIS IS UNHYGIENIC, ALSO THE APP CRASHES EVERY TIME I OPEN THE CART"` | `food_quality` | `app_or_account` | Classifier 1 (TF-IDF) | Multi-issue ticket where `app`/`crashes`/`cart` TF-IDF weights outweigh food-hygiene terms. |

### Choice of Classifier for Parts E & F

**Chosen Classifier:** **Classifier 2 (`all-MiniLM-L6-v2` + PyTorch MLP)**. It achieves higher test macro-F1 (**0.9777** vs. **0.9500**), achieves 100% F1 on `late_delivery`, and makes less than half as many errors (4 vs. 9) because dense semantic embeddings generalize better across multi-clause and paraphrased customer complaints. Verified `classify_ticket("my order has not arrived and it is late")` returns `('late_delivery', 0.9903)`.
