import json
import os
import sys
from datetime import datetime
from typing import List, Optional

import click
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table
from rich import box

console = Console(legacy_windows=False)


# ════════════════════════════════════════════════════════════════════════════ #
#  CLI group                                                                  #
# ════════════════════════════════════════════════════════════════════════════ #

@click.group()
@click.version_option("1.0.0", prog_name="autoinfer")
def cli():
    """AutoInfer - Inference Optimization Engine.

    Automatically benchmarks, quantizes, and ranks inference configurations
    so you can deploy the most efficient version of any trained model.
    """


# ════════════════════════════════════════════════════════════════════════════ #
#  optimize                                                                   #
# ════════════════════════════════════════════════════════════════════════════ #

@cli.command()
@click.argument("model_path", type=click.Path(exists=True))
@click.option("--data", "-d", type=click.Path(exists=True), default=None,
              help="Path to test data JSON for accuracy measurement.")
@click.option("--alpha", default=0.7, show_default=True, type=float,
              help="Accuracy weight in composite score.")
@click.option("--beta", default=0.3, show_default=True, type=float,
              help="Latency weight in composite score.")
@click.option("--iterations", "-n", default=50, show_default=True, type=int,
              help="Number of benchmark iterations per config.")
@click.option("--warmup", default=10, show_default=True, type=int,
              help="Warm-up iterations before measurement.")
@click.option("--quant-levels", default="FP32,FP16,INT8", show_default=True,
              help="Comma-separated quantization levels to test.")
@click.option("--batch-sizes", default="1,2,4,8,16,32", show_default=True,
              help="Comma-separated batch sizes to test.")
@click.option("--threads", default="1", show_default=True,
              help="Comma-separated thread counts to test.")
@click.option("--task-type", default="auto", show_default=True,
              type=click.Choice(["auto", "classification", "regression"]),
              help="Task type for accuracy calculation.")
@click.option("--output-dir", default="results", show_default=True,
              help="Directory to save result JSON files.")
@click.option("--no-save", is_flag=True, default=False,
              help="Do not save results to disk.")
@click.option("--top", default=10, show_default=True, type=int,
              help="Number of top configs to show in the table.")
def optimize(model_path, data, alpha, beta, iterations, warmup,
             quant_levels, batch_sizes, threads, task_type,
             output_dir, no_save, top):
    """Run the full optimization search over all config combinations.

    Example:\n
        autoinfer optimize model.onnx --data test.json --alpha 0.7 --beta 0.3
    """
    from autoinfer.core.search.config_search import ConfigSearch
    from autoinfer.core.utils.io_utils import save_results, load_test_data

    quant_list = [q.strip().upper() for q in quant_levels.split(",")]
    batch_list = [int(b.strip()) for b in batch_sizes.split(",")]
    thread_list = [int(t.strip()) for t in threads.split(",")]

    console.rule("[bold cyan]AutoInfer - Optimize")
    console.print(f"  Model     : [bold]{model_path}[/bold]")
    console.print(f"  Data      : {data or '[dim]None (dummy inputs)[/dim]'}")
    console.print(f"  Score     : {alpha}*accuracy - {beta}*latency")
    console.print(f"  Quant     : {quant_list}")
    console.print(f"  Batches   : {batch_list}")
    console.print(f"  Threads   : {thread_list}")
    console.print()

    test_data = None
    if data:
        test_data = load_test_data(data)
        console.print(f"  Loaded [bold]{len(test_data)}[/bold] test samples.\n")

    searcher = ConfigSearch(
        quant_levels=quant_list,
        batch_sizes=batch_list,
        thread_counts=thread_list,
        n_iterations=iterations,
        warmup_runs=warmup,
        alpha=alpha,
        beta=beta,
    )

    total_configs = len(quant_list) * len(batch_list) * len(thread_list)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        console=console,
        transient=True,
    ) as progress:
        task = progress.add_task("Searching configs...", total=total_configs)
        status_task = progress.add_task("", total=None)

        def on_progress(done, total, msg):
            progress.update(task, completed=done)
            progress.update(status_task, description=f"[dim]{msg}[/dim]")

        ranked, best = searcher.search(
            model_path=model_path,
            data=test_data,
            task_type=task_type,
            progress_cb=on_progress,
        )

    searcher.cleanup()

    if not ranked:
        console.print("[red]No configurations completed successfully.[/red]")
        sys.exit(1)

    # ── Results table ───────────────────────────────────────────────────── #
    _print_results_table(ranked[:top], title="Optimization Results")

    # ── Best configuration panel ─────────────────────────────────────────── #
    if best:
        _print_best_panel(best)

    # ── Save ─────────────────────────────────────────────────────────────── #
    if not no_save:
        payload = {
            "command": "optimize",
            "timestamp": datetime.now().isoformat(),
            "model_path": os.path.abspath(model_path),
            "data_path": os.path.abspath(data) if data else None,
            "alpha": alpha,
            "beta": beta,
            "task_type": task_type,
            "best": best.to_dict() if best else None,
            "all_results": [r.to_dict() for r in ranked],
        }
        path = save_results(payload, output_dir, prefix="optimize")
        console.print(f"\n[dim]Results saved -> {path}[/dim]")


# ════════════════════════════════════════════════════════════════════════════ #
#  benchmark                                                                  #
# ════════════════════════════════════════════════════════════════════════════ #

@cli.command()
@click.argument("model_path", type=click.Path(exists=True))
@click.option("--batch-sizes", default="1,2,4,8,16,32", show_default=True,
              help="Comma-separated batch sizes to benchmark.")
@click.option("--iterations", "-n", default=50, show_default=True, type=int,
              help="Number of benchmark iterations.")
@click.option("--warmup", default=10, show_default=True, type=int,
              help="Warm-up iterations before measurement.")
@click.option("--threads", default=1, show_default=True, type=int,
              help="Number of inference threads.")
@click.option("--parallel", is_flag=True, default=False,
              help="Use parallel (multi-threaded) inference mode.")
@click.option("--output-dir", default="results", show_default=True,
              help="Directory to save result JSON.")
@click.option("--no-save", is_flag=True, default=False)
def benchmark(model_path, batch_sizes, iterations, warmup, threads, parallel,
              output_dir, no_save):
    """Benchmark a model across batch sizes (no accuracy measurement).

    Example:\n
        autoinfer benchmark model.onnx --batch-sizes 1,4,8,16
    """
    from autoinfer.core.loader.model_loader import load_model
    from autoinfer.core.benchmark.engine import BenchmarkEngine
    from autoinfer.core.utils.io_utils import save_results

    batch_list = [int(b.strip()) for b in batch_sizes.split(",")]

    console.rule("[bold cyan]AutoInfer - Benchmark")
    console.print(f"  Model  : [bold]{model_path}[/bold]")
    console.print(f"  Batches: {batch_list}")
    console.print(f"  Threads: {threads} | Parallel: {parallel}\n")

    model = load_model(model_path, num_threads=threads)
    engine = BenchmarkEngine(n_iterations=iterations, warmup_runs=warmup)

    table = Table(title="Benchmark Results", box=box.ROUNDED, show_lines=True)
    table.add_column("Batch", justify="right", style="cyan")
    table.add_column("Avg Latency", justify="right")
    table.add_column("p50 Latency", justify="right")
    table.add_column("p95 Latency", justify="right")
    table.add_column("Throughput", justify="right", style="green")
    table.add_column("Mem dMB", justify="right")

    all_results = []
    with Progress(SpinnerColumn(), TextColumn("{task.description}"),
                  BarColumn(), console=console, transient=True) as prog:
        task = prog.add_task("Benchmarking...", total=len(batch_list))

        for bs in batch_list:
            prog.update(task, description=f"Batch size {bs}...")
            dummy = model.make_dummy_inputs(bs)

            if parallel:
                result = engine.run_parallel(model, dummy, n_workers=threads)
            else:
                result = engine.run(model, dummy)

            table.add_row(
                str(bs),
                f"{result.avg_latency_ms:.2f} ms",
                f"{result.p50_latency_ms:.2f} ms",
                f"{result.p95_latency_ms:.2f} ms",
                f"{result.throughput_rps:.1f} req/s",
                f"{result.memory_delta_mb:.1f}",
            )
            all_results.append(result.to_dict())
            prog.advance(task)

    console.print(table)

    if not no_save:
        payload = {
            "command": "benchmark",
            "timestamp": datetime.now().isoformat(),
            "model_path": os.path.abspath(model_path),
            "threads": threads,
            "parallel": parallel,
            "results": all_results,
        }
        path = save_results(payload, output_dir, prefix="benchmark")
        console.print(f"\n[dim]Results saved -> {path}[/dim]")


# ════════════════════════════════════════════════════════════════════════════ #
#  compare                                                                    #
# ════════════════════════════════════════════════════════════════════════════ #

@cli.command()
@click.argument("run1", type=click.Path(exists=True))
@click.argument("run2", type=click.Path(exists=True))
def compare(run1, run2):
    """Compare two saved result JSON files side-by-side.

    Example:\n
        autoinfer compare results/optimize_20240101_120000.json results/optimize_20240101_130000.json
    """
    from autoinfer.core.utils.io_utils import load_results

    r1 = load_results(run1)
    r2 = load_results(run2)

    console.rule("[bold cyan]AutoInfer - Compare Runs")
    console.print(f"  Run A: [bold]{run1}[/bold]  ({r1.get('timestamp', 'N/A')})")
    console.print(f"  Run B: [bold]{run2}[/bold]  ({r2.get('timestamp', 'N/A')})\n")

    def _best(r):
        return r.get("best") or (r.get("results", [None])[0])

    b1, b2 = _best(r1), _best(r2)

    if b1 is None or b2 is None:
        console.print("[red]Could not extract best result from one or both files.[/red]")
        sys.exit(1)

    # Side-by-side summary
    summary = Table(title="Best Config Comparison", box=box.ROUNDED, show_lines=True)
    summary.add_column("Metric", style="bold")
    summary.add_column(f"Run A ({os.path.basename(run1)})", justify="right")
    summary.add_column(f"Run B ({os.path.basename(run2)})", justify="right")
    summary.add_column("Delta (B-A)", justify="right")

    def _row(label, key, fmt=".3f", higher_better=True):
        v1 = _dig(b1, key)
        v2 = _dig(b2, key)
        if v1 is None or v2 is None:
            summary.add_row(label, str(v1), str(v2), "N/A")
            return
        delta = v2 - v1
        color = "green" if (delta > 0) == higher_better else "red"
        summary.add_row(
            label,
            format(v1, fmt),
            format(v2, fmt),
            f"[{color}]{delta:+{fmt}}[/{color}]",
        )

    def _str_row(label, key):
        summary.add_row(label,
                        str(_dig(b1, key) or "-"),
                        str(_dig(b2, key) or "-"),
                        "")

    _str_row("Quantization", ["config", "quantization"])
    _str_row("Batch Size", ["config", "batch_size"])
    _str_row("Threads", ["config", "num_threads"])
    _row("Accuracy", "accuracy", ".4f", higher_better=True)
    _row("Avg Latency (ms)", "avg_latency_ms", ".2f", higher_better=False)
    _row("p95 Latency (ms)", "p95_latency_ms", ".2f", higher_better=False)
    _row("Throughput (r/s)", "throughput_rps", ".1f", higher_better=True)
    _row("Score", "score", ".4f", higher_better=True)

    console.print(summary)

    # Full ranked table for each run
    for label, run_data, fname in [("Run A", r1, run1), ("Run B", r2, run2)]:
        all_r = run_data.get("all_results") or run_data.get("results") or []
        if all_r:
            _print_all_table(all_r[:5], title=f"{label} - Top 5 Configs")


# ════════════════════════════════════════════════════════════════════════════ #
#  Helpers                                                                    #
# ════════════════════════════════════════════════════════════════════════════ #

def _print_results_table(results, title="Results"):
    table = Table(title=title, box=box.ROUNDED, show_lines=True, expand=False)
    table.add_column("#", justify="right", style="cyan", no_wrap=True)
    table.add_column("Quant", no_wrap=True)
    table.add_column("Batch", justify="right", no_wrap=True)
    table.add_column("Thr", justify="right", no_wrap=True)
    table.add_column("Acc %", justify="right", no_wrap=True)
    table.add_column("AvgLat", justify="right", no_wrap=True)
    table.add_column("p95Lat", justify="right", no_wrap=True)
    table.add_column("RPS", justify="right", style="green", no_wrap=True)
    table.add_column("Score", justify="right", style="bold yellow", no_wrap=True)

    for rank, r in enumerate(results, 1):
        cfg = r.config
        acc_str = f"{r.accuracy*100:.2f}%" if r.accuracy is not None else "-"
        table.add_row(
            str(rank),
            cfg.get("quantization", "-"),
            str(cfg.get("batch_size", "-")),
            str(cfg.get("num_threads", "-")),
            acc_str,
            f"{r.avg_latency_ms:.2f}ms",
            f"{r.p95_latency_ms:.2f}ms",
            f"{r.throughput_rps:.1f} r/s",
            f"{r.score:.4f}",
        )

    console.print(table)


def _print_all_table(raw_results: list, title="Results"):
    """Print a table from serialized result dicts (loaded from JSON)."""
    table = Table(title=title, box=box.SIMPLE, show_lines=False)
    table.add_column("#", style="cyan")
    table.add_column("Quant")
    table.add_column("Batch", justify="right")
    table.add_column("Accuracy", justify="right")
    table.add_column("Avg Lat", justify="right")
    table.add_column("Throughput", justify="right")
    table.add_column("Score", justify="right", style="bold yellow")

    for i, r in enumerate(raw_results, 1):
        cfg = r.get("config", {})
        acc = r.get("accuracy")
        acc_str = f"{acc*100:.2f}%" if acc is not None else "-"
        table.add_row(
            str(i),
            cfg.get("quantization", "-"),
            str(cfg.get("batch_size", "-")),
            acc_str,
            f"{r.get('avg_latency_ms', 0):.2f}ms",
            f"{r.get('throughput_rps', 0):.1f} r/s",
            f"{r.get('score', 0):.4f}",
        )
    console.print(table)


def _print_best_panel(best):
    cfg = best.config
    acc_str = f"{best.accuracy*100:.2f}%" if best.accuracy is not None else "-"
    lines = [
        f"[bold]Quantization :[/bold] {cfg.get('quantization', '-')}",
        f"[bold]Batch Size   :[/bold] {cfg.get('batch_size', '-')}",
        f"[bold]Threads      :[/bold] {cfg.get('num_threads', '-')}",
        f"[bold]Accuracy     :[/bold] {acc_str}",
        f"[bold]Avg Latency  :[/bold] {best.avg_latency_ms:.2f} ms",
        f"[bold]p95 Latency  :[/bold] {best.p95_latency_ms:.2f} ms",
        f"[bold]Throughput   :[/bold] {best.throughput_rps:.1f} req/s",
        f"[bold yellow]Score        : {best.score:.4f}[/bold yellow]",
    ]
    if best.quant_failed:
        lines.append("[dim]⚠ FP16 fell back to FP32 (unsupported ops)[/dim]")
    console.print(Panel("\n".join(lines), title="Best Configuration",
                        border_style="green"))


def _dig(d, keys):
    """Safely navigate a dict with a key path (list or str)."""
    if isinstance(keys, str):
        return d.get(keys)
    val = d
    for k in keys:
        if not isinstance(val, dict):
            return None
        val = val.get(k)
    return val
