"""End-to-end verification tests for Parts A-F of the Swiggy Care Copilot."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app import app
from src.agent import run_agent
from src.data import audit_orders, clean_orders, read_orders, read_tickets
from src.features import build_features
from src.llm import MIN_SCORE, answer, build_prompt, mock_llm
from src.memory import MAX_CONTEXT_TOKENS, Memory
from src.predict import RISK_THRESHOLD, load_model, predict_batch, predict_one
from src.rag import chunk_by_section, chunk_fixed_size, cosine_sim, load_store, retrieve
from src.text import classify_ticket, clean_text, preprocess, tfidf_manual
from src.tools import (
    check_delay_compensation,
    get_order_details,
    predict_refund_risk,
    search_policy,
)


class TestPartADataAndFeatures(unittest.TestCase):
    def test_clean_orders_and_features(self) -> None:
        raw = read_orders("data/raw/orders.csv")
        self.assertEqual(raw.shape, (4080, 21))
        audit = audit_orders(raw)
        self.assertEqual(audit["duplicate_rows"], 80)

        clean = clean_orders(raw)
        self.assertEqual(len(clean), 4000)
        self.assertEqual(int(clean.isna().sum().sum()), 0)
        self.assertEqual(clean["order_id"].nunique(), 4000)
        self.assertIn("is_high_value_order", clean.columns)

        feat = build_features(clean, output_path=None)
        self.assertEqual(len(feat), 4000)
        self.assertEqual(int(feat["distance_band"].isna().sum()), 0)
        self.assertEqual(set(feat["membership_level_code"].unique()), {0, 1, 2})


class TestPartBModelsAndPredict(unittest.TestCase):
    def test_models_and_batch_realtime_parity(self) -> None:
        m1 = load_model("v1")
        m2 = load_model("v2")
        self.assertIn("model", m1)
        self.assertIn("model", m2)
        self.assertEqual(RISK_THRESHOLD, 0.2)

        seg_df = pd.read_csv("data/processed/customer_segments.csv")
        self.assertEqual(len(seg_df), 1048)

        clean_df = pd.read_csv("data/processed/orders_clean.csv").drop(
            columns=["refund_requested"]
        )
        sample_20 = clean_df.head(20).copy()
        tmp_dir = Path("data/processed/_tmp_test")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        in_csv = tmp_dir / "in.csv"
        out_csv = tmp_dir / "out.csv"
        try:
            sample_20.to_csv(in_csv, index=False)
            batch_probs = predict_batch(in_csv, out_csv, version="v2")
            single_probs = np.array(
                [predict_one(row, version="v2") for row in sample_20.to_dict(orient="records")]
            )
            self.assertLess(float(np.max(np.abs(batch_probs - single_probs))), 1e-9)
        finally:
            if in_csv.exists():
                in_csv.unlink()
            if out_csv.exists():
                out_csv.unlink()
            if tmp_dir.exists():
                tmp_dir.rmdir()


class TestPartCTextClassification(unittest.TestCase):
    def test_clean_text_all_tickets_and_classify(self) -> None:
        tk = read_tickets("data/raw/tickets.csv")
        self.assertEqual(len(tk), 900)
        for raw_text in tk["ticket_text"]:
            cleaned = clean_text(raw_text)
            self.assertNotIn("http", cleaned)
            self.assertNotIn("@", cleaned)
            self.assertNotIn("#", cleaned)
            self.assertIsNone(re.search(r"\d", cleaned))

        corpus = [preprocess(t) for t in tk["ticket_text"].head(10)]
        val = tfidf_manual(corpus, 0, corpus[0].split()[0])
        self.assertGreater(val, 0.0)

        cat, conf = classify_ticket("my order has not arrived and it is late")
        self.assertEqual(cat, "late_delivery")
        self.assertGreater(conf, 0.5)


class TestPartDRagAndLlm(unittest.TestCase):
    def test_rag_store_similarity_and_refusal(self) -> None:
        policies = Path("data/raw/policies.md").read_text(encoding="utf-8")
        sec = chunk_by_section(policies)
        self.assertEqual(len(sec), 12)
        fixed = chunk_fixed_size(policies, chunk_size=200)
        self.assertGreater(len(fixed), 12)

        store = load_store()
        self.assertEqual(store["vectors"].shape, (12, 384))
        self.assertAlmostEqual(cosine_sim(store["vectors"][0], store["vectors"][0]), 1.0, places=5)

        hits = retrieve("How long does a card refund take?", k=3, store=store)
        self.assertEqual(hits[0][0], "P02")
        self.assertGreaterEqual(hits[0][1], "" if isinstance(hits[0][1], str) else "x")
        self.assertGreaterEqual(hits[0][2], hits[1][2])
        self.assertGreaterEqual(hits[1][2], hits[2][2])
        self.assertEqual(MIN_SCORE, 0.30)

        for oos in [
            "What is the capital of Australia?",
            "Recommend a good laptop under 60000 rupees",
            "How do I invest in mutual funds?",
        ]:
            self.assertEqual(answer(oos), "No policy found for this question.")

        prompt = build_prompt("Test", [{"id": "P01", "text": "Delay credit is 50 INR."}], [])
        self.assertEqual(mock_llm(prompt), mock_llm(prompt))


class TestPartEAgentAndMemory(unittest.TestCase):
    def test_tools_and_scenarios(self) -> None:
        self.assertIn("error", get_order_details("ORD00026"))
        self.assertIn("error", get_order_details("ORD999999"))

        c1 = check_delay_compensation("ORD000266")
        self.assertEqual((c1["delay_min"], c1["compensation_inr"], c1["policy_id"]), (104, 100, "P01"))
        c2 = check_delay_compensation("ORD000047")
        self.assertEqual((c2["delay_min"], c2["compensation_inr"]), (58, 50))
        c3 = check_delay_compensation("ORD000009")
        self.assertEqual((c3["delay_min"], c3["compensation_inr"]), (30, 50))
        c4 = check_delay_compensation("ORD000001")
        self.assertEqual((c4["delay_min"], c4["compensation_inr"]), (29, 0))
        c5 = check_delay_compensation("ORD000002")
        self.assertEqual((c5["delay_min"], c5["compensation_inr"]), (8, 0))

        risk = predict_refund_risk("ORD000266")
        self.assertTrue(risk["is_high_risk"])
        self.assertEqual(search_policy("card refund")["results"][0]["policy_id"], "P02")

        # Invalid inputs
        r_empty = run_agent("   ", Memory())
        self.assertEqual(len(r_empty["trace"]), 0)
        r_malformed = run_agent("Where is ORD00026?", Memory())
        self.assertEqual(len(r_malformed["trace"]), 0)
        r_missing = run_agent("ORD999999 never reached me", Memory())
        self.assertEqual(len(r_missing["trace"]), 1)
        self.assertEqual(r_missing["trace"][0]["action"], "get_order_details")

    def test_memory_token_guard_and_recall(self) -> None:
        mem = Memory()
        for i in range(15):
            mem.add_turn("user", f"Turn {i} message about my order delay and refund status.")
            mem.add_turn("AI", f"Reply {i} acknowledging your support request.")
        hist = mem.history_for_prompt()
        total_words = sum(len(t.split()) for t in hist)
        self.assertLessEqual(total_words, MAX_CONTEXT_TOKENS)
        self.assertTrue(mem.dropped_older_turns())
        self.assertIsNone(mem.get_fact("missing_key"))
        recalled = mem.recall("order delay", k=2)
        self.assertEqual(len(recalled), 2)


class TestPartFFastAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_health_and_post_endpoints(self) -> None:
        h = self.client.get("/health")
        self.assertEqual(h.status_code, 200)
        self.assertEqual(h.json()["model_version"], "v2")

        clean_row = (
            pd.read_csv("data/processed/orders_clean.csv")
            .drop(columns=["refund_requested"])
            .iloc[0]
            .to_dict()
        )
        r_risk = self.client.post("/predict-risk", json=clean_row)
        self.assertEqual(r_risk.status_code, 200)
        self.assertIn("risk_probability", r_risk.json())
        self.assertEqual(self.client.post("/predict-risk", json={"order_id": "bad"}).status_code, 422)

        r_triage = self.client.post("/triage", json={"ticket_text": "My order is 40 minutes late"})
        self.assertEqual(r_triage.status_code, 200)
        self.assertEqual(r_triage.json()["category"], "late_delivery")
        self.assertEqual(self.client.post("/triage", json={"ticket_text": "   "}).status_code, 422)

        r_ask = self.client.post(
            "/ask", json={"message": "How long does a card refund take?", "session_id": "test-s1"}
        )
        self.assertEqual(r_ask.status_code, 200)
        self.assertIn("P02", r_ask.json()["answer"])
        self.assertEqual(
            self.client.post("/ask", json={"message": "  ", "session_id": "test-s1"}).status_code, 422
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
