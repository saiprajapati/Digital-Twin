from src.review3.data import prepare_demo_data
from src.review3.train import run_experiments
from src.review3.explain import generate_shap
from src.review3.benchmark import benchmark

path = prepare_demo_data()
print("EXPERIMENTS")
print(run_experiments(path))
print("SHAP OUTPUTS")
print(generate_shap(path))
print("BENCHMARK")
print(benchmark(path))
