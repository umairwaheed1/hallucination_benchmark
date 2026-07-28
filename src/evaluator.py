import numpy as np

class HallucinationEvaluator:
    def __init__(self, config: dict):
        self.cfg = config["detection"]
        self.entropy_threshold = self.cfg["entropy_threshold"]
        self.confidence_threshold = self.cfg["confidence_threshold"]

    def evaluate_batch(self, results: list) -> dict:
        total = len(results)
        if total == 0:
            return {"accuracy": 0.0, "flagged_hallucinations": 0}

        correct_predictions = 0
        flagged_count = 0

        for res in results:
            # Simple evaluation logic: check if fact checker marked it valid/invalid
            # and couple it with uncertainty metrics (entropy/confidence)
            is_accurate = res.get("is_factually_correct", False)
            if is_accurate:
                correct_predictions += 1

            # Flagged as potential hallucination if entropy is high or confidence is low
            if res["entropy"] > self.entropy_threshold or res["confidence"] < self.confidence_threshold:
                flagged_count += 1

        accuracy = (correct_predictions / total) * 100
        flag_rate = (flagged_count / total) * 100

        return {
            "total_samples": total,
            "factual_accuracy_pct": round(accuracy, 2),
            "uncertainty_flag_rate_pct": round(flag_rate, 2)
        }