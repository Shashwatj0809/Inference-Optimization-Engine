# AutoInfer — Step-by-Step Run Guide

---

## Prerequisites

- Python 3.9 or higher
- pip
- A terminal with UTF-8 support (required on Windows)

---

## Step 1 — Clone / open the project

Open a terminal and navigate to the project folder:

```
cd path/to/Inference_optimization
```

---

## Step 2 — Install dependencies

```
pip install -r requirements.txt
pip install onnxscript
```

> `onnxscript` is needed by PyTorch 2.x for ONNX export.
> If you want FP16 quantization, also run:
> `pip install onnxconverter-common`

On Windows, set UTF-8 encoding for every terminal session before running any command:

```
set PYTHONIOENCODING=utf-8
```

On macOS / Linux this is not needed.

---

## Step 3 — Train the test models (one-time setup)

These scripts create two ONNX models and their matching test datasets inside `tests_env/`.

**Sentiment classifier** (binary, 50-dim input):

```
python tests_env/training/sentiment_model.py
```

Expected output:

```
Dataset saved -> tests_env/datasets/sentiment_train.csv
Epoch  20/20  loss=0.0002
Train accuracy: 100.0%
ONNX model saved -> tests_env/trained_models/sentiment.onnx
Test data saved  -> tests_env/inference_data/sentiment_test.json  (200 samples)
```

**Stock predictor** (regression, 10-dim input):

```
python tests_env/training/stock_model.py
```

Expected output:

```
Dataset saved -> tests_env/datasets/stock_train.csv
Epoch  30/30  MSE=0.0119
Train RMSE: 0.1078
ONNX model saved -> tests_env/trained_models/stock.onnx
Test data saved  -> tests_env/inference_data/stock_test.json  (300 samples)
```

After this step you will have:

```
tests_env/
  trained_models/
    sentiment.onnx
    stock.onnx
  inference_data/
    sentiment_test.json
    stock_test.json
```

---

## Step 4 — Benchmark a model

Measures latency, throughput, and memory across batch sizes.
No test data needed — uses dummy inputs.

```
python main.py benchmark tests_env/trained_models/sentiment.onnx \
  --batch-sizes 1,4,8,16,32 \
  --iterations 50 \
  --warmup 10
```

On Windows (one line):

```
python main.py benchmark tests_env/trained_models/sentiment.onnx --batch-sizes 1,4,8,16,32 --iterations 50 --warmup 10
```

What the output shows:

| Column | Meaning |
|--------|---------|
| Avg Latency | Mean wall-clock time per batch call |
| p50 Latency | Median latency |
| p95 Latency | 95th-percentile latency (tail performance) |
| Throughput | Items processed per second |
| Mem dMB | Memory delta during the run |

Results are saved automatically to `results/benchmark_<timestamp>.json`.
Add `--no-save` to skip saving.

---

## Step 5 — Run the full optimization search

Tries every combination of quantization level, batch size, and thread count.
Ranks them by a composite score: `score = alpha * accuracy - beta * latency`.

**With test data (measures accuracy + latency):**

```
python main.py optimize tests_env/trained_models/sentiment.onnx \
  --data tests_env/inference_data/sentiment_test.json \
  --quant-levels FP32,INT8 \
  --batch-sizes 1,4,8,16 \
  --threads 1,2 \
  --alpha 0.7 \
  --beta 0.3 \
  --iterations 50
```

**Without test data (latency/throughput only, no accuracy):**

```
python main.py optimize tests_env/trained_models/sentiment.onnx \
  --quant-levels FP32,INT8 \
  --batch-sizes 1,4,8,16
```

**Stock regression model:**

```
python main.py optimize tests_env/trained_models/stock.onnx \
  --data tests_env/inference_data/stock_test.json \
  --task-type regression \
  --quant-levels FP32,INT8 \
  --batch-sizes 1,8,32
```

Key options:

| Option | Default | Description |
|--------|---------|-------------|
| `--quant-levels` | FP32,FP16,INT8 | Quantization levels to test |
| `--batch-sizes` | 1,2,4,8,16,32 | Batch sizes to test |
| `--threads` | 1 | Thread counts for ONNX Runtime |
| `--alpha` | 0.7 | Weight for accuracy in composite score |
| `--beta` | 0.3 | Weight for latency in composite score |
| `--task-type` | auto | auto, classification, or regression |
| `--top` | 10 | How many configs to show in the table |
| `--no-save` | off | Skip writing results to disk |

The command prints a ranked table and a Best Configuration panel at the end.

---

## Step 6 — Compare two runs

```
python main.py compare results/optimize_A.json results/optimize_B.json
```

Replace the filenames with the actual files in your `results/` folder.
The output is a side-by-side table with a delta column showing which run improved each metric.

---

## Step 7 — Bring your own model

AutoInfer works on any ONNX model, not just the test models.

1. Export your PyTorch / TensorFlow model to ONNX.
2. Create a test JSON file (list of `{"input": [...], "expected_output": ...}`).
3. Run optimize:

```
python main.py optimize my_model.onnx \
  --data my_test_data.json \
  --quant-levels FP32,INT8 \
  --batch-sizes 1,4,8,16
```

If you do not have a test file, omit `--data` and AutoInfer will still benchmark latency and throughput with dummy inputs.

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `UnicodeEncodeError` on Windows | Run `set PYTHONIOENCODING=utf-8` before any command |
| `ModuleNotFoundError: onnxscript` | Run `pip install onnxscript` |
| `ModuleNotFoundError: onnxconverter_common` | Run `pip install onnxconverter-common` (needed for FP16 only) |
| FP16 silently falls back to FP32 | Your model has ops that don't support FP16; the result is still valid |
| `DeprecationWarning` from torch.onnx.export | Safe to ignore; training scripts use the legacy (stable) exporter |
| `WARNING: Please consider pre-processing` | Safe to ignore; emitted by onnxruntime quantization for simple models |

---

## Quick Reference

```
# First-time setup
pip install -r requirements.txt && pip install onnxscript

# Train test models
python tests_env/training/sentiment_model.py
python tests_env/training/stock_model.py

# Benchmark
python main.py benchmark tests_env/trained_models/sentiment.onnx --batch-sizes 1,4,8,16

# Optimize
python main.py optimize tests_env/trained_models/sentiment.onnx --data tests_env/inference_data/sentiment_test.json

# Compare
python main.py compare results/run_a.json results/run_b.json
```
