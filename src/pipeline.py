import yaml
from tqdm import tqdm
from src.data_loader import BenchmarkDataLoader
from src.generator import UncertaintyGenerator
from src.fact_checker import FactChecker
from src.evaluator import HallucinationEvaluator


class BenchmarkPipeline:
    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        print("[*] Initializing components...")
        self.data_loader = BenchmarkDataLoader(self.config)
        self.generator = UncertaintyGenerator(self.config)
        self.fact_checker = FactChecker(self.config)
        self.evaluator = HallucinationEvaluator(self.config)

    def run(self):
        print("[*] Loading benchmark dataset...")
        samples = self.data_loader.load_qa_pairs()

        results = []
        print(f"[*] Running evaluation across {len(samples)} samples...")

        for sample in tqdm(samples):
            gen_result = self.generator.generate_with_uncertainty(sample["prompt"])
            fc_result = self.fact_checker.evaluate_output(gen_result["response"], sample["ground_truth"])

            combined_record = {**gen_result, **fc_result}
            results.append(combined_record)

        metrics = self.evaluator.evaluate_batch(results)

        print("\n" + "=" * 40)
        print(" HALLUCINATION DETECTION BENCHMARK RESULTS ")
        print("=" * 40)
        for k, v in metrics.items():
            print(f"{k.upper():<20}: {v}")
        print("=" * 40)

        return metrics


if __name__ == "__main__":
    pipeline = BenchmarkPipeline()
    pipeline.run()