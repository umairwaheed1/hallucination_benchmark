# LLM Hallucination Benchmark Pipeline

An automated benchmarking framework designed to evaluate, measure, and detect hallucinations in Large Language Models (LLMs) using uncertainty quantification, semantic similarity checking, and Natural Language Inference (NLI) cross-encoders.

---

## 🚀 Features
- **Model Support:** Optimized for open-weight instruction models (e.g., `Qwen/Qwen2.5-3B-Instruct`).
- **Dataset Integration:** Evaluates performance against standardized QA benchmarks like SQuAD (`rajpurkar/squad`).
- **Uncertainty Metrics:** Computes token-level entropy and generation confidence scores to flag potential hallucinations.
- **Cross-Encoder Fact-Checking:** Integrates semantic similarity and NLI verification models to validate responses against ground-truth context.
- **Hardware Agnostic:** Easily switchable between CPU local execution and cloud GPU acceleration (Kaggle T4/P100).

---

## 🛠️ Project Structure
```text
hallucination_benchmark/
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py       # Handles SQuAD dataset ingestion & formatting
│   ├── generator.py         # Manages LLM generation, token probabilities & entropy
│   ├── fact_checker.py      # Evaluates semantic similarity & factuality
│   ├── evaluator.py         # Aggregates metrics (accuracy, flag rates)
│   └── pipeline.py          # Core execution loop
│
├── config.yaml              # Hyperparameters and threshold configurations
├── requirements.txt         # Project dependencies
├── run_benchmark.py         # Entry point script
└── README.md                # Project documentation
```

---

## ⚙️ Installation & Setup

1. **Clone the Repository:**
   ```bash
   git clone https://github.com/umairwaheed1/hallucination_benchmark.git
   cd hallucination_benchmark
   ```

2. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 🚀 Running on Kaggle (Recommended for GPU Acceleration)

1. Create a **New Notebook** on Kaggle.
2. Set the right-side panel **Accelerator** to **GPU T4** and ensure **Internet** is turned **On**.
3. Run the following cells:
   ```python
   !git clone https://github.com/umairwaheed1/hallucination_benchmark.git
   %cd hallucination_benchmark
   !pip install -r requirements.txt
   !python run_benchmark.py
   ```

---

## 📊 Configuration (`config.yaml`)

You can modify model behavior, dataset sample sizes, and detection thresholds in `config.yaml`:
```yaml
model:
  name_or_path: "Qwen/Qwen2.5-3B-Instruct"
  device: "cuda"            # Use "cpu" or "cuda"
  torch_dtype: "float16"    # Use "float32" for CPU, "float16" for GPU
  max_new_tokens: 64
  temperature: 0.0

data:
  dataset_name: "rajpurkar/squad"
  subset: "plain_text"
  split: "validation"
  max_samples: 100

detection:
  entropy_threshold: 0.45
  confidence_threshold: 0.75
  nli_model: "cross-encoder/nli-deberta-v3-small"
  semantic_similarity_threshold: 0.65
```

---

## 📄 License
This project is open-source and available under the MIT License.
