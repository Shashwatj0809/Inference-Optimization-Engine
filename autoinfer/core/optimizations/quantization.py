import os
import shutil
import tempfile
from pathlib import Path
from typing import Optional

SUPPORTED_LEVELS = ["FP32", "FP16", "INT8"]


def quantize_model(model_path: str, level: str,
                   output_dir: Optional[str] = None) -> str:
    """
    Quantize an ONNX model to the given precision level.
    Returns the path to the (possibly new) model file.
    FP32 is a no-op — the original path is returned unchanged.
    """
    if level not in SUPPORTED_LEVELS:
        raise ValueError(f"Unknown level '{level}'. Choose from {SUPPORTED_LEVELS}")

    if level == "FP32":
        return model_path

    if not model_path.endswith(".onnx"):
        raise ValueError(f"Quantization requires an ONNX model. Got: {model_path}")

    if output_dir is None:
        output_dir = tempfile.mkdtemp(prefix="autoinfer_quant_")

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    stem = Path(model_path).stem

    if level == "INT8":
        return _to_int8(model_path, output_dir, stem)
    if level == "FP16":
        return _to_fp16(model_path, output_dir, stem)

    return model_path  # unreachable, keeps type checker happy


# ------------------------------------------------------------------ #

def _to_int8(model_path: str, output_dir: str, stem: str) -> str:
    from onnxruntime.quantization import quantize_dynamic, QuantType

    out = os.path.join(output_dir, f"{stem}_int8.onnx")
    quantize_dynamic(
        model_input=model_path,
        model_output=out,
        weight_type=QuantType.QInt8,
    )
    return out


def _to_fp16(model_path: str, output_dir: str, stem: str) -> str:
    import onnx

    out = os.path.join(output_dir, f"{stem}_fp16.onnx")

    try:
        from onnxconverter_common import float16
        model = onnx.load(model_path)
        model_fp16 = float16.convert_float_to_float16(model, keep_io_types=True)
        onnx.save(model_fp16, out)
        # Validate the converted model runs at least one forward pass
        _validate_fp16(out)
        return out
    except ImportError:
        raise ImportError(
            "FP16 conversion requires 'onnxconverter-common'. "
            "Install with: pip install onnxconverter-common"
        )
    except Exception as e:
        # Some ops don't support FP16 — fall back to FP32 with a warning
        import warnings
        warnings.warn(
            f"FP16 conversion failed ({e}). Falling back to FP32 for this config.",
            RuntimeWarning,
        )
        return model_path


def _validate_fp16(model_path: str) -> None:
    """Quick sanity check: load the converted model and run one dummy forward pass."""
    import onnxruntime as ort
    import numpy as np

    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    inputs = {}
    for inp in sess.get_inputs():
        shape = [d if isinstance(d, int) and d > 0 else 1 for d in inp.shape]
        dtype = np.float32 if "float" in inp.type else np.int64
        inputs[inp.name] = np.random.randn(*shape).astype(dtype)
    sess.run(None, inputs)
