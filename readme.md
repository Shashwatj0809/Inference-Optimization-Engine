# AutoInfer

**Inference Optimization Engine — find the most efficient way to deploy any trained model.**

AutoInfer automatically benchmarks a model, applies multiple optimization strategies, evaluates accuracy vs. latency trade-offs, and outputs the single best configuration for deployment.

---

## What problem does it solve?

After training a model you are left with a question:

> "How should I actually run this in production?"

There are many variables: quantization level, batch size, thread count. Each one changes latency, throughput, memory usage, and accuracy in a different way. Testing all combinations by hand is slow and error-prone.

AutoInfer answers the question automatically.

---

## What it is NOT

- It does not train models.
- It does not download datasets.
- It does not require a GPU.
- It does not use any paid API.

Training code lives in `tests_env/` (gitignored) only to provide controlled test cases.

---

## How it works

```
Your ONNX model
       |
       v
  Config Search -------- tries every combination of:
       |                   quantization level (FP32 / FP16 / INT8)
       |                   batch size (1, 2, 4, 8, 16, 32)
       |                   thread count
       |
       v
  Benchmark Engine ------ measures per config:
       |                   avg / p50 / p95 latency
       |                   throughput (req/s)
       |                   memory delta
       |
       v
  Evaluator ------------- computes:
       |                   accuracy (vs. ground-truth labels)
       |                   composite score = alpha * accuracy - beta * latency
       |
       v
  Ranked Output --------- prints a table + best config panel
       |
       v
  results/*.json -------- saves everything for later comparison
```

---

## Project structure

```
autoinfer/
  core/
    loader/          load ONNX or PyTorch models into a unified session
    benchmark/       timed inference: latency, throughput, memory
    optimizations/   quantization (FP32/FP16/INT8) and runtime tuning
    evaluator/       accuracy metrics and composite scoring
    search/          grid-search engine over all config combinations
    utils/           JSON save / load helpers

  cli/
    commands.py      Click CLI: optimize, benchmark, compare

tests_env/           (gitignored — separate test environment)
  training/          PyTorch training scripts -> ONNX export
  datasets/          generated CSV datasets
  trained_models/    exported ONNX files
  inference_data/    test JSON files with inputs + expected outputs

results/             saved run JSON files
main.py              entry point
```

---

## Core concepts

### Quantization levels

| Level | What changes | Typical effect |
|-------|-------------|----------------|
| FP32 | baseline, no change | full precision |
| FP16 | weights converted to 16-bit float | smaller model, may be faster on GPU |
| INT8 | weights quantized to 8-bit integer | smallest model, faster on CPUs with AVX-512/VNNI |

### Composite score

Every configuration is ranked by:

```
score = alpha * accuracy - beta * normalized_latency
```

- `alpha` controls how much accuracy matters (default 0.7)
- `beta` controls how much latency matters (default 0.3)
- Latency is normalized across all configs so no unit mismatch

You can tune `alpha` and `beta` to match your deployment priority. If you are latency-sensitive, increase `beta`. If accuracy must be preserved, increase `alpha`.

### Accuracy metrics

| Task type | Metric | How it maps to 0-1 |
|-----------|--------|--------------------|
| classification | accuracy | fraction of correct predictions |
| regression | normalized RMSE | `1 - (RMSE / value_range)`, higher = better |

The task type is detected automatically from the label values in your test data.

### Batch size effect

Larger batch sizes increase throughput (items per second) but also increase per-call latency. The search engine tests multiple batch sizes so you can see the full trade-off curve instead of guessing.

---

## CLI commands

### optimize

Runs the full grid search and outputs the best configuration.

```
python main.py optimize <model.onnx> [options]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--data` | None | Test data JSON for accuracy measurement |
| `--quant-levels` | FP32,FP16,INT8 | Quantization levels to test |
| `--batch-sizes` | 1,2,4,8,16,32 | Batch sizes to test |
| `--threads` | 1 | Comma-separated thread counts |
| `--alpha` | 0.7 | Accuracy weight in score |
| `--beta` | 0.3 | Latency weight in score |
| `--task-type` | auto | auto / classification / regression |
| `--iterations` | 50 | Benchmark iterations per config |
| `--warmup` | 10 | Warm-up iterations (excluded from measurement) |
| `--top` | 10 | Rows to show in the result table |
| `--output-dir` | results | Where to save the JSON result |
| `--no-save` | off | Do not write results to disk |

### benchmark

Measures latency and throughput across batch sizes. No test data required.

```
python main.py benchmark <model.onnx> [options]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--batch-sizes` | 1,2,4,8,16,32 | Batch sizes to test |
| `--iterations` | 50 | Benchmark iterations |
| `--warmup` | 10 | Warm-up iterations |
| `--threads` | 1 | ONNX Runtime thread count |
| `--parallel` | off | Use ThreadPoolExecutor for concurrent inference (stress test) |
| `--no-save` | off | Do not write results to disk |

### compare

Loads two saved result JSON files and prints a side-by-side comparison table with delta columns.

```
python main.py compare <run_a.json> <run_b.json>
```

---

## Test data format

AutoInfer reads test data as a JSON array where each item has an `input` field and an `expected_output` field.

```json
[
  { "input": [0.12, -0.43, 0.87, ...], "expected_output": 1 },
  { "input": [0.55,  0.10, -0.22, ...], "expected_output": 0 }
]
```

- `input` is a flat list of floats matching the model's input dimension.
- `expected_output` is a scalar: an integer for classification, a float for regression.

---

## Test models included

Two models are provided in `tests_env/` to let you verify the system immediately.

### Sentiment classifier

| Property | Value |
|----------|-------|
| Input | 50-dimensional float vector (simulated bag-of-words) |
| Output | Probability in [0, 1]; rounded to class 0 or 1 |
| Task | Binary classification |
| Architecture | Linear(50, 64) -> ReLU -> Dropout -> Linear(64, 32) -> ReLU -> Linear(32, 1) -> Sigmoid |
| Train accuracy | ~100% on separable synthetic data |

### Stock predictor

| Property | Value |
|----------|-------|
| Input | 10-dimensional float vector (rolling window features) |
| Output | Single float (predicted next value) |
| Task | Regression |
| Architecture | Linear(10, 64) -> ReLU -> Linear(64, 32) -> ReLU -> Linear(32, 1) |
| Target function | sum(sin(features)) + noise |
| Train RMSE | ~0.11 |

---

## Extending the system

### Add a new quantization strategy

Add a function to [autoinfer/core/optimizations/quantization.py](autoinfer/core/optimizations/quantization.py) and register its name in `SUPPORTED_LEVELS`.

### Add a new metric

Add a function to [autoinfer/core/evaluator/metrics.py](autoinfer/core/evaluator/metrics.py) and include it in `EvaluationResult.to_dict()`.

### Add a new CLI command

Add a function decorated with `@cli.command()` in [autoinfer/cli/commands.py](autoinfer/cli/commands.py).

### Bring your own model

Any ONNX model works. Export from PyTorch with:

```python
torch.onnx.export(
    model, dummy_input, "my_model.onnx",
    input_names=["input"], output_names=["output"],
    dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
    dynamo=False,
)
```

Then create a test JSON file and point `--data` at it.

---

## Dependencies

| Package | Purpose |
|---------|---------|
| onnxruntime | ONNX model inference and INT8 quantization |
| onnx | ONNX graph loading and manipulation |
| onnxconverter-common | FP16 weight conversion |
| onnxscript | Required by PyTorch 2.x ONNX export |
| torch | Training scripts and PyTorch model loading |
| numpy | Array operations |
| click | CLI framework |
| rich | Terminal tables, progress bars, panels |
| psutil | Process memory measurement |
| scikit-learn | Accuracy / F1 metrics |
| pandas | Dataset CSV handling in training scripts |

---

## Sample results

All numbers below are from actual runs on this machine (Windows 11, CPU-only, no GPU).

---

### Benchmark — sentiment model across batch sizes

Command run:

```
python main.py benchmark tests_env/trained_models/sentiment.onnx --batch-sizes 1,4,8,16 --iterations 30 --warmup 5
```

```
+---------------------------------------------------------------------+
| Batch | Avg Latency | p50 Latency | p95 Latency | Throughput        |
|-------+-------------+-------------+-------------+-------------------|
|     1 |     0.02 ms |     0.02 ms |     0.02 ms |    49,858  req/s  |
|     4 |     0.01 ms |     0.01 ms |     0.02 ms |   277,264  req/s  |
|     8 |     0.01 ms |     0.01 ms |     0.01 ms |   588,379  req/s  |
|    16 |     0.01 ms |     0.01 ms |     0.01 ms | 1,092,398  req/s  |
+---------------------------------------------------------------------+
```

**Key insight:** throughput scales roughly linearly with batch size while average latency stays flat, confirming the model is compute-bound rather than memory-bound.

---

### Optimize — sentiment classifier (FP32 vs INT8)

Command run:

```
python main.py optimize tests_env/trained_models/sentiment.onnx \
  --data tests_env/inference_data/sentiment_test.json \
  --quant-levels FP32,INT8 --batch-sizes 1,4,8 \
  --alpha 0.7 --beta 0.3 --iterations 30 --warmup 5
```

Full ranked output (6 configs tested):

```
+---------------------------------------------------------------------+
|  # | Quant | Batch | Thr |   Acc % | AvgLat | p95Lat |         RPS |  Score |
|----+-------+-------+-----+---------+--------+--------+-------------+--------|
|  1 | FP32  |     1 |   1 | 100.00% | 0.01ms | 0.02ms |  69,428 r/s | 0.5030 |
|  2 | FP32  |     4 |   1 | 100.00% | 0.02ms | 0.02ms | 260,529 r/s | 0.4900 |
|  3 | FP32  |     8 |   1 | 100.00% | 0.02ms | 0.02ms | 518,403 r/s | 0.4889 |
|  4 | INT8  |     4 |   1 | 100.00% | 0.02ms | 0.02ms | 203,493 r/s | 0.4312 |
|  5 | INT8  |     1 |   1 | 100.00% | 0.02ms | 0.02ms |  46,948 r/s | 0.4087 |
|  6 | INT8  |     8 |   1 | 100.00% | 0.02ms | 0.02ms | 364,697 r/s | 0.4000 |
+---------------------------------------------------------------------+
```

Best configuration panel:

```
+--------------------------------------------------+
| Best Configuration                               |
| Quantization : FP32                              |
| Batch Size   : 1                                 |
| Threads      : 1                                 |
| Accuracy     : 100.00%                           |
| Avg Latency  : 0.01 ms                           |
| p95 Latency  : 0.02 ms                           |
| Throughput   : 69,428 req/s                      |
| Score        : 0.5030                            |
+--------------------------------------------------+
```

**Key insight:** FP32 consistently outscores INT8 on this small model. INT8 dynamic quantization adds dequantization overhead at inference time that exceeds the savings from smaller weight tensors. INT8 benefits are more pronounced on larger models and hardware with VNNI instructions.

---

### Optimize — stock predictor (regression, FP32 vs INT8)

Command run:

```
python main.py optimize tests_env/trained_models/stock.onnx \
  --data tests_env/inference_data/stock_test.json \
  --quant-levels FP32,INT8 --batch-sizes 1,8,32 \
  --task-type regression --iterations 20 --warmup 5
```

Full ranked output (6 configs tested):

```
+---------------------------------------------------------------------+
|  # | Quant | Batch | Thr |  Acc % | AvgLat | p95Lat |           RPS |  Score |
|----+-------+-------+-----+--------+--------+--------+---------------+--------|
|  1 | FP32  |     1 |   1 | 95.38% | 0.02ms | 0.02ms |    68,027 r/s | 0.5224 |
|  2 | FP32  |     8 |   1 | 96.84% | 0.02ms | 0.02ms |   502,197 r/s | 0.5205 |
|  3 | FP32  |    32 |   1 | 97.01% | 0.02ms | 0.03ms | 1,612,904 r/s | 0.4831 |
|  4 | INT8  |     1 |   1 | 95.16% | 0.03ms | 0.04ms |    39,200 r/s | 0.4141 |
|  5 | INT8  |     8 |   1 | 96.82% | 0.03ms | 0.04ms |   282,835 r/s | 0.3983 |
|  6 | INT8  |    32 |   1 | 97.00% | 0.03ms | 0.04ms | 1,053,671 r/s | 0.3790 |
+---------------------------------------------------------------------+
```

Best configuration panel:

```
+--------------------------------------------------+
| Best Configuration                               |
| Quantization : FP32                              |
| Batch Size   : 1                                 |
| Threads      : 1                                 |
| Accuracy     : 95.38%                            |
| Avg Latency  : 0.02 ms                           |
| p95 Latency  : 0.02 ms                           |
| Throughput   : 68,027 req/s                      |
| Score        : 0.5224                            |
+--------------------------------------------------+
```

**Key insight:** INT8 accuracy on the regression task drops by ~0.2% compared to FP32 (95.16% vs 95.38% at batch 1). This is the accuracy cost of quantization — small but measurable. With a higher `alpha` weight the score would still favour accuracy and FP32 would win. With a lower `alpha` and higher `beta`, INT8 with large batches could win on throughput alone.

---

### Compare — two optimize runs side by side

Command run:

```
python main.py compare results/optimize_20260503_223722.json results/optimize_20260503_223958.json
```

Run A was searched with `--batch-sizes 1,4,8`, Run B with the same settings but a different random order producing slightly different timing variance.

```
+-----------------------------------------------------------------------+
|                  |         Run A         |         Run B         |  Delta  |
| Metric           |  (optimize_...3722)   |  (optimize_...3958)   |  (B-A)  |
|------------------+-----------------------+-----------------------+---------|
| Quantization     |          FP32         |          FP32         |         |
| Batch Size       |             4         |             1         |         |
| Threads          |             1         |             1         |         |
| Accuracy         |          1.0000       |          1.0000       | +0.0000 |
| Avg Latency (ms) |          0.01         |          0.01         |  +0.00  |
| p95 Latency (ms) |          0.02         |          0.02         |  +0.00  |
| Throughput (r/s) |       280,964.7       |        69,428.4       |-211,536 |
| Score            |          0.5257       |          0.5030       | -0.0227 |
+-----------------------------------------------------------------------+
```

**Key insight:** Run A picks batch=4 as its best config (higher throughput, marginally better score). Run B picks batch=1 (lower throughput but also lower latency, which nudges the score up). Both are valid — the right choice depends on whether your production service receives single requests or batched requests.

---

### Quantization accuracy trade-off summary

Across both models, the accuracy cost of INT8 quantization was:

| Model | Metric | FP32 | INT8 | Loss |
|-------|--------|------|------|------|
| Sentiment (classification) | Accuracy | 100.00% | 100.00% | 0.00% |
| Stock (regression NRMSE) | Accuracy | 95.38% | 95.16% | 0.22% |

For these small feed-forward models the accuracy loss from INT8 is negligible. On larger transformer models the loss is typically 0.5–2%.

---

## Design principles

- **No training in the core system.** Model weights are fixed inputs, not outputs.
- **No hardcoded configs.** Every parameter (quant levels, batch sizes, weights) is a CLI argument.
- **No single-run benchmarking.** Every measurement uses warmup runs + 50-100 timed iterations.
- **CPU-compatible.** Everything runs without a GPU.
- **Reproducible.** Every run is saved as a timestamped JSON file.
