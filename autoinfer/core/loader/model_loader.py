import os
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Any

import numpy as np
import onnxruntime as ort


class ONNXSession:
    """Unified ONNX Runtime inference session with metadata helpers."""

    def __init__(self, model_path: str, num_threads: int = 1,
                 providers: Optional[List[str]] = None):
        self.model_path = model_path
        self.num_threads = num_threads

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.inter_op_num_threads = num_threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        if providers is None:
            providers = ["CPUExecutionProvider"]

        self.session = ort.InferenceSession(model_path, sess_options=opts,
                                            providers=providers)
        self._input_meta = self.session.get_inputs()
        self._output_meta = self.session.get_outputs()

    # ------------------------------------------------------------------ #
    def run(self, inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        output_names = [o.name for o in self._output_meta]
        outputs = self.session.run(output_names, inputs)
        return {name: arr for name, arr in zip(output_names, outputs)}

    def get_input_meta(self) -> list:
        return self._input_meta

    def get_output_meta(self) -> list:
        return self._output_meta

    def make_dummy_inputs(self, batch_size: int = 1) -> Dict[str, np.ndarray]:
        dummy: Dict[str, np.ndarray] = {}
        dtype_map = {
            "tensor(float)": np.float32,
            "tensor(double)": np.float64,
            "tensor(int32)": np.int32,
            "tensor(int64)": np.int64,
            "tensor(bool)": np.bool_,
        }
        for inp in self._input_meta:
            shape = []
            for i, dim in enumerate(inp.shape):
                if isinstance(dim, int) and dim > 0:
                    shape.append(dim)
                else:
                    # Dynamic dim: first axis → batch_size, others → 1
                    shape.append(batch_size if i == 0 else 1)
            dtype = dtype_map.get(inp.type, np.float32)
            dummy[inp.name] = np.random.randn(*shape).astype(dtype)
        return dummy


class PyTorchSession:
    """PyTorch model wrapper that exports to a temp ONNX then delegates to ONNXSession."""

    def __init__(self, model_path: str, num_threads: int = 1):
        import torch

        self.model_path = model_path
        self.num_threads = num_threads

        model = torch.load(model_path, map_location="cpu", weights_only=False)
        model.eval()

        # Export to a temporary ONNX file so all downstream code is unified
        tmp = tempfile.NamedTemporaryFile(suffix=".onnx", delete=False)
        tmp.close()
        self._tmp_onnx = tmp.name

        try:
            dummy = torch.randn(1, *self._guess_input_shape(model))
            torch.onnx.export(
                model,
                dummy,
                self._tmp_onnx,
                opset_version=14,
                input_names=["input"],
                output_names=["output"],
                dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
            )
        except Exception:
            # Fallback: export with a single generic dummy
            dummy = torch.randn(1, 64)
            torch.onnx.export(model, dummy, self._tmp_onnx, opset_version=14,
                              input_names=["input"], output_names=["output"],
                              dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}})

        self._onnx = ONNXSession(self._tmp_onnx, num_threads=num_threads)

    @staticmethod
    def _guess_input_shape(model) -> tuple:
        # Try to read from model metadata if present
        if hasattr(model, "input_shape"):
            return model.input_shape
        return (64,)

    def run(self, inputs):
        return self._onnx.run(inputs)

    def get_input_meta(self):
        return self._onnx.get_input_meta()

    def get_output_meta(self):
        return self._onnx.get_output_meta()

    def make_dummy_inputs(self, batch_size: int = 1):
        return self._onnx.make_dummy_inputs(batch_size)

    def __del__(self):
        try:
            os.unlink(self._tmp_onnx)
        except Exception:
            pass


def load_model(model_path: str, num_threads: int = 1) -> Any:
    """Load an ONNX or PyTorch model and return a unified session object."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    ext = path.suffix.lower()
    if ext == ".onnx":
        return ONNXSession(model_path, num_threads=num_threads)
    elif ext in {".pt", ".pth"}:
        return PyTorchSession(model_path, num_threads=num_threads)
    else:
        raise ValueError(f"Unsupported model format '{ext}'. Use .onnx, .pt, or .pth")
