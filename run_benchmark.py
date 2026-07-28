from src.pipeline import BenchmarkPipeline

if __name__ == "__main__":
    pipeline = BenchmarkPipeline("config.yaml")
    pipeline.run()