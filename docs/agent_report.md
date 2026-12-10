# Part E — Care Agent Report

## 1. Tool-Routing Rules

| Input Condition / Intent | Validation / Guard | Tools Triggered | Context / Grounding Behavior |
|---|---|---|---|
| Empty or whitespace-only message | Fails Perceive validation | None (0 calls) | Polite refusal asking for an order ID or policy question. |
| Malformed order ID (e.g., `ORD00026`, fails `^ORD\d{6}$`) | Fails order ID regex validation | None (0 calls) | Polite refusal explaining the expected `ORD` + 6 digits format. |
| Well-formed unknown order ID (e.g., `ORD999999`) | Passes regex, fails CSV lookup | `get_order_details` (1 call) | Stops immediately on `{"error": ...}`; calls no other tool; polite refusal. |
| Well-formed valid order ID in message | Passes regex and CSV lookup | `get_order_details`, `check_delay_compensation` (+ `predict_refund_risk` if refund/risk/escalation mentioned) | Grounded response with delay and Policy `P01` compensation (and risk probability if requested). |
| No order ID in message, lateness/compensation intent, `order_id` in `key_facts` | Reads `session.get_fact("order_id")` | `get_order_details`, `check_delay_compensation` (+ `predict_refund_risk` if relevant) | Uses remembered `order_id` to look up order and compute Policy `P01` compensation. |
| Memory / recall question (e.g., name, earlier order, earlier question) | Matches memory-question patterns | None (0 calls) | Places `key_facts` or top vector-recalled turn first in Context tagged `[MEMORY]`. |
| Pure greeting / introduction | Intro without question | None (0 calls) | Greets user using `[MEMORY]` tag with extracted name/city. |
| Policy / general care question | Default fallback route | `search_policy` (1 call, `k=3`) | Grounded in top policy chunk if score >= `MIN_SCORE` (`0.30`); else `REFUSAL_TEXT`. |

---

## 2. Invalid-Input Validation Outputs

| Case | Input Message | Tool Call Count | Tools Called | Agent Answer |
|---|---|---|---|---|
| Empty / whitespace | `"   "` | 0 | `[]` | `I'm sorry, I received an empty message. Please let me know how I can help with your order or a policy question.` |
| Malformed order ID | `"Check my order ORD00026 please"` | 0 | `[]` | `I'm sorry, 'ORD00026' is not a valid order ID. Please provide a valid order ID in the format ORD followed by 6 digits (for example, ORD000266).` |
| Well-formed unknown order ID | `"My order ORD999999 was late"` | 1 | `["get_order_details"]` | `I'm sorry, I could not find order ORD999999 in our records. Please double-check the order ID and try again.` |

---

## 3. 12-Turn Scripted Session Transcript

Session configuration: `MAX_CONTEXT_TOKENS = 150` (whitespace-separated words in `Memory.history_for_prompt()`), vector memory using `all-MiniLM-L6-v2` (`k=2`), and persistent `key_facts` dict.

| Turn | User Text | Answer | Tools Called | Buffer View Tokens (Total Buffer) | Older Turns Dropped? | Recalled Turns (`turn`, `score`, `text`) |
|---|---|---|---|---|---|---|
| 1 | `Hi, I am Aarav from Pune.` | `Hello Aarav from Pune, how can I assist you with your order today? [MEMORY]` | `[]` | 22 (22) | No | `[]` |
| 2 | `My order ORD000266 was very late.` | `Order ORD000266 in Bengaluru had a delay of 104 minutes (promised 30 min, actual 134 min). Under Policy P01, the delay compensation is 100 INR. [P01]` | `get_order_details`, `check_delay_compensation` | 56 (56) | No | `(1, 0.152351, "Hi, I am Aarav from Pune.")` |
| 3 | `Will I get any compensation for it?` | `Order ORD000266 in Bengaluru had a delay of 104 minutes (promised 30 min, actual 134 min). Under Policy P01, the delay compensation is 100 INR. [P01]` | `get_order_details`, `check_delay_compensation` | 91 (91) | No | `(2, 0.113161, "My order ORD000266 was very late.")`, `(1, 0.045136, "Hi, I am Aarav from Pune.")` |
| 4 | `Also what is the refund timeline for UPI?` | `Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]` | `search_policy` | 146 (146) | No | `(2, 0.270697, "My order ORD000266 was very late.")`, `(3, 0.217788, "Will I get any compensation for it?")` |
| 5 | `Can I use two promo codes next time?` | `Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]` | `search_policy` | 127 (183) | Yes | `(2, 0.239860, "My order ORD000266 was very late.")`, `(3, 0.153262, "Will I get any compensation for it?")` |
| 6 | `How do I change my registered mobile number?` | `The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]` | `search_policy` | 136 (227) | Yes | `(5, 0.220298, "Can I use two promo codes next time?")`, `(2, 0.134728, "My order ORD000266 was very late.")` |
| 7 | `Do Gold members get free delivery?` | `Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]` | `search_policy` | 121 (267) | Yes | `(2, 0.192119, "My order ORD000266 was very late.")`, `(3, 0.187873, "Will I get any compensation for it?")` |
| 8 | `The app freezes on the cart page.` | `For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]` | `search_policy` | 127 (310) | Yes | `(2, 0.188172, "My order ORD000266 was very late.")`, `(7, 0.129605, "Do Gold members get free delivery?")` |
| 9 | `What is the cancellation fee after the restaurant accepts?` | `An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]` | `search_policy` | 137 (364) | Yes | `(4, 0.324125, "Also what is the refund timeline for UPI?")`, `(7, 0.306508, "Do Gold members get free delivery?")` |
| 10 | `Is Cash on Delivery allowed for a 2500 rupee order?` | `Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06]` | `search_policy` | 140 (407) | Yes | `(7, 0.419972, "Do Gold members get free delivery?")`, `(9, 0.230250, "What is the cancellation fee after the restaurant accepts?")` |
| 11 | `Remind me which order I complained about and what is my name?` | `Your name is Aarav from Pune, and the order you complained about is ORD000266. [MEMORY]` | `[]` | 126 (436) | Yes | `(2, 0.492157, "My order ORD000266 was very late.")`, `(3, 0.188001, "Will I get any compensation for it?")` |
| 12 | `What did I ask earlier about changing my number?` | `Earlier in Turn 6 you asked How do I change my registered mobile number? (similarity 0.5552). [MEMORY]` | `[]` | 144 (464) | Yes | `(6, 0.555209, "How do I change my registered mobile number?")`, `(11, 0.305899, "Remind me which order I complained about and what is my name?")` |

Final `key_facts`: `{'name': 'Aarav', 'city': 'Pune', 'order_id': 'ORD000266'}`.

---

## 4. Eight Single-Message Scenarios Evaluation

| # | Input Message | Tools Called | Key Observed Values | Agent Answer |
|---|---|---|---|---|
| 1 | `My order ORD000266 was very late.` | `get_order_details`, `check_delay_compensation` | `delay_min=104`, `compensation_inr=100`, `policy_id="P01"` | `Order ORD000266 in Bengaluru had a delay of 104 minutes (promised 30 min, actual 134 min). Under Policy P01, the delay compensation is 100 INR. [P01]` |
| 2 | `Check delay compensation for ORD000047.` | `get_order_details`, `check_delay_compensation` | `delay_min=58`, `compensation_inr=50`, `policy_id="P01"` | `Order ORD000047 in Bengaluru had a delay of 58 minutes (promised 41 min, actual 99 min). Under Policy P01, the delay compensation is 50 INR. [P01]` |
| 3 | `Check delay compensation for ORD000009.` | `get_order_details`, `check_delay_compensation` | `delay_min=30`, `compensation_inr=50`, `policy_id="P01"` | `Order ORD000009 in Coimbatore had a delay of 30 minutes (promised 37 min, actual 67 min). Under Policy P01, the delay compensation is 50 INR. [P01]` |
| 4 | `Check delay compensation for ORD000001.` | `get_order_details`, `check_delay_compensation` | `delay_min=29`, `compensation_inr=0`, `policy_id="P01"` | `Order ORD000001 in Bengaluru had a delay of 29 minutes (promised 31 min, actual 60 min). Under Policy P01, the delay compensation is 0 INR. [P01]` |
| 5 | `Check delay compensation for ORD000002.` | `get_order_details`, `check_delay_compensation` | `delay_min=8`, `compensation_inr=0`, `policy_id="P01"` | `Order ORD000002 in Hyderabad had a delay of 8 minutes (promised 29 min, actual 37 min). Under Policy P01, the delay compensation is 0 INR. [P01]` |
| 6 | `Check order ORD999999.` | `get_order_details` | `{"error": "Order ORD999999 was not found in orders_clean.csv."}` | `I'm sorry, I could not find order ORD999999 in our records. Please double-check the order ID and try again.` |
| 7 | `Check order ORD00026.` | None (0 calls) | Validation refusal (`^ORD\d{6}$`) | `I'm sorry, 'ORD00026' is not a valid order ID. Please provide a valid order ID in the format ORD followed by 6 digits (for example, ORD000266).` |
| 8 | `What is the refund timeline for card payments?` | `search_policy` | Top hit `P02` (followed by `P05`, `P01`) | `Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]` |

---

## 5. Single Agent vs. Several Agents

A single Care agent with deterministic routing and shared session memory is well suited for this domain because every customer turn shares one conversation buffer, one `key_facts` dictionary, and one vector memory store.
Using a single Perceive-Reason-Act-Observe loop avoids inter-agent handoff latency, duplicate model loading, and state synchronization bugs across turns.
Multi-agent architectures become worthwhile only when sub-tasks require distinct permissions, parallel external I/O, or specialized reasoning (for example, an independent fraud/refund-escalation reviewer or a separate technical-triage agent).
Even then, splitting a simple lookup-and-policy flow across multiple agents adds orchestration overhead, extra token cost, and harder-to-debug traces.
Here, keeping order lookup, Policy P01 compensation, refund-risk scoring, and policy RAG as plain Python tools under one agent preserves full auditability via `trace`.
In production, we would keep a single primary Care agent for low-latency Tier-1 resolution and delegate only high-risk escalations (`is_high_risk=True` under Policy P12) to a specialized human-in-the-loop review workflow.
