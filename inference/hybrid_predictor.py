"""Hybrid predictor: XGBoost primary + LLM fallback for uncertain cases.

This implements the production architecture where XGBoost is the decision-maker
and the LLM is used selectively for ambiguous or low-confidence predictions.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import config
from dataset_prep.serialize import serialize
from inference.narration_layer import NarrationLayer


class HybridPredictor:
    """XGBoost + optional LLM narration for uncertain cases."""

    def __init__(self, llm_threshold: float = 0.7):
        self.llm_threshold = llm_threshold
        self.narrator = NarrationLayer()
        self._llm_model = None
        self._llm_tokenizer = None

    def _load_llm(self):
        if self._llm_model is None:
            from mlx_lm import load
            model_path = config.find_model_path()
            adapter_path = str(config.ADAPTER_DIR)
            if (config.ADAPTER_DIR / "adapters.safetensors").exists():
                self._llm_model, self._llm_tokenizer = load(str(model_path), adapter_path=adapter_path)
            else:
                self._llm_model, self._llm_tokenizer = load(str(model_path))
            print(f"LLM loaded: {model_path}")

    def _llm_narrate(self, prompt_text: str) -> str:
        self._load_llm()
        from mlx_lm import generate
        messages = [
            {"role": "system", "content": config.SYSTEM_PROMPT},
            {"role": "user", "content": prompt_text},
        ]
        model_prompt = self._llm_tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        return generate(self._llm_model, self._llm_tokenizer, prompt=model_prompt,
                       max_tokens=config.MAX_NEW_TOKENS).strip()

    def predict(self, customer: dict | pd.Series, use_llm_if_uncertain: bool = True) -> dict:
        """Predict with XGBoost; optionally enhance with LLM if uncertain."""
        if isinstance(customer, dict):
            customer = pd.Series(customer)

        # Always get XGBoost prediction
        xgb_result = self.narrator.narrate(customer)

        # Check if LLM enhancement is needed
        if use_llm_if_uncertain and xgb_result["confidence"] < self.llm_threshold:
            try:
                prompt_text = serialize(customer)
                llm_output = self._llm_narrate(prompt_text)

                # Parse LLM output
                from utils import parse_category
                llm_category = parse_category(llm_output)

                # If LLM agrees, use its rationale; if disagrees, flag for review
                if llm_category == xgb_result["category"]:
                    xgb_result["rationale"] = llm_output
                    xgb_result["source"] = "xgb + llm (agreement)"
                else:
                    xgb_result["source"] = "xgb (llm disagreed)"
                    xgb_result["llm_category"] = llm_category
                    xgb_result["llm_output"] = llm_output
                    xgb_result["review_flag"] = "LLM disagrees with XGBoost"
            except Exception as e:
                xgb_result["source"] = "xgb (llm unavailable)"
                xgb_result["llm_error"] = str(e)
        else:
            xgb_result["source"] = "xgb"

        return xgb_result

    def batch_predict(self, customers: list[dict | pd.Series]) -> list[dict]:
        """Predict for multiple customers."""
        return [self.predict(c) for c in customers]


def main():
    """Demo: compare XGBoost-only vs hybrid prediction."""
    sample = {
        "customer_id": "DEMO_001",
        "tenure_months": 72,
        "cc_limit": 250000,
        "util_pct": 24,
        "spend_6m": 180000,
        "spend_trend_pct": 8,
        "n_txn_6m": 64,
        "top_merchants": "Amazon|Swiggy|Airtel",
        "pay_behaviour": "full",
        "repay_ratio_pct": 100,
        "autopay": True,
        "has_savings": True,
        "savings_avg_bal": 450000,
        "salary_credit": True,
        "digital_share_pct": 78,
        "intl_share_pct": 6,
        "cash_adv_6m": 0,
        "emi_active": False,
        "dpd_12m": 0,
    }

    predictor = HybridPredictor(llm_threshold=0.7)

    print("=" * 60)
    print("HYBRID PREDICTOR DEMO")
    print("=" * 60)

    # High confidence case — LLM not needed
    result = predictor.predict(sample, use_llm_if_uncertain=True)
    print(f"\nHigh confidence case (threshold={predictor.llm_threshold}):")
    print(f"  Category: {result['category']}")
    print(f"  Confidence: {result['confidence']:.1%}")
    print(f"  Source: {result['source']}")
    print(f"  Rationale: {result['rationale']}")

    # XGBoost only: the LLM is never consulted, whatever the confidence
    result_llm = predictor.predict(sample, use_llm_if_uncertain=False)
    print(f"\nXGBoost-only case:")
    print(f"  Category: {result_llm['category']}")
    print(f"  Source: {result_llm['source']}")


if __name__ == "__main__":
    main()