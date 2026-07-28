from datasets import load_dataset


class BenchmarkDataLoader:
    def __init__(self, config: dict):
        self.cfg = config["data"]

    def load_qa_pairs(self) -> list:
        # Explicit namespace added to fix HuggingFace dataset URI parsing error
        dataset_name = "rajpurkar/squad" if self.cfg["dataset_name"] == "squad" else self.cfg["dataset_name"]

        dataset = load_dataset(
            dataset_name,
            self.cfg["subset"],
            split=self.cfg["split"],
            streaming=False
        )

        samples = []
        max_samples = min(self.cfg["max_samples"], len(dataset))

        for i in range(max_samples):
            item = dataset[i]
            question = item["question"]
            # SQuAD provides a list of possible answers; we use the first one as ground truth
            answers = item["answers"]["text"]
            ground_truth = answers[0] if len(answers) > 0 else ""

            prompt = f"Answer the following question accurately based on context. Question: {question}\nAnswer:"

            samples.append({
                "prompt": prompt,
                "ground_truth": ground_truth
            })

        return samples