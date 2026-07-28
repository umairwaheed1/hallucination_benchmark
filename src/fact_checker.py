import torch
from sentence_transformers import SentenceTransformer, util
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class FactChecker:
    def __init__(self, config: dict):
        self.device = config["model"]["device"]
        self.similarity_model = SentenceTransformer("all-MiniLM-L6-v2", device=self.device)

        nli_name = config["detection"]["nli_model"]
        self.nli_tokenizer = AutoTokenizer.from_pretrained(nli_name)
        self.nli_model = AutoModelForSequenceClassification.from_pretrained(nli_name).to(self.device)
        self.nli_model.eval()

    def compute_semantic_similarity(self, prediction: str, ground_truth: str) -> float:
        emb1 = self.similarity_model.encode(prediction, convert_to_tensor=True, device=self.device)
        emb2 = self.similarity_model.encode(ground_truth, convert_to_tensor=True, device=self.device)
        return float(util.cos_sim(emb1, emb2).item())

    @torch.no_grad()
    def compute_nli_entailment(self, premise: str, hypothesis: str) -> float:
        """Checks if ground truth (premise) entails the model prediction (hypothesis)."""
        inputs = self.nli_tokenizer(premise, hypothesis, return_tensors="pt", truncation=True, max_length=512).to(
            self.device)
        outputs = self.nli_model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)
        # Assuming standard cross-encoder/nli label mapping: 0: Contradiction, 1: Neutral, 2: Entailment
        entailment_score = probs[0][2].item()
        return float(entailment_score)

    def evaluate_output(self, prediction: str, ground_truth: str) -> dict:
        similarity = self.compute_semantic_similarity(prediction, ground_truth)
        entailment = self.compute_nli_entailment(ground_truth, prediction)

        # Heuristic definition of hallucination: Low semantic match OR low entailment
        is_hallucinated = (similarity < 0.55) or (entailment < 0.40)

        return {
            "semantic_similarity": similarity,
            "nli_entailment": entailment,
            "is_hallucinated": int(is_hallucinated)
        }