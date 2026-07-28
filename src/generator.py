import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer


class UncertaintyGenerator:
    def __init__(self, config: dict):
        self.device = config["model"]["device"]
        self.tokenizer = AutoTokenizer.from_pretrained(config["model"]["name_or_path"])
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            config["model"]["name_or_path"],
            torch_dtype=getattr(torch, config["model"]["torch_dtype"]),
            device_map="auto"
        )
        self.max_new_tokens = config["model"]["max_new_tokens"]

    @torch.no_grad()
    def generate_with_uncertainty(self, prompt: str) -> dict:
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            return_dict_in_generate=True,
            output_scores=True,
            temperature=0.01,  # Near-zero for stability
            do_sample=False
        )

        transition_scores = self.model.compute_transition_scores(
            outputs.sequences, outputs.scores, normalize_logits=True
        )

        # Calculate token-level probabilities and entropy
        token_probs = []
        token_entropies = []

        for score in outputs.scores:
            probs = torch.softmax(score, dim=-1)
            entropy = -torch.sum(probs * torch.log(probs + 1e-10), dim=-1)
            token_entropies.append(entropy.item())

        generated_tokens = outputs.sequences[0][inputs.input_ids.shape[1]:]
        generated_text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)

        # Extract transition scores for generated tokens
        for ts in transition_scores[0]:
            token_probs.append(np.exp(ts.item()))

        avg_confidence = float(np.mean(token_probs)) if token_probs else 0.0
        avg_entropy = float(np.mean(token_entropies)) if token_entropies else 0.0

        return {
            "response": generated_text.strip(),
            "confidence": avg_confidence,
            "entropy": avg_entropy,
            "token_probabilities": token_probs,
            "token_entropies": token_entropies
        }