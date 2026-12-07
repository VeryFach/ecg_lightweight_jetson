"""Small TensorRT/PyCUDA runner shared by benchmark and cohort evaluation."""

from __future__ import annotations

from pathlib import Path

import numpy as np


class TensorRTEngineRunner:
    """Single-record runner with lazy JetPack imports and fixed [1,12,64,64] I/O."""

    def __init__(self, engine_path: Path):
        import tensorrt as trt
        import pycuda.autoinit  # noqa: F401
        import pycuda.driver as cuda

        self.cuda = cuda
        self.stream = cuda.Stream()
        runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
        if engine is None:
            raise RuntimeError(f"Cannot deserialize TensorRT engine: {engine_path}")
        self.engine = engine
        self.context = engine.create_execution_context()
        self.input_shape = (1, 12, 64, 64)
        if hasattr(engine, "num_bindings"):
            self.api = "bindings_v2"
            if engine.num_bindings != 2:
                raise RuntimeError("Expected exactly two TensorRT bindings")
            self.input_index = engine.get_binding_index("input")
            self.output_index = engine.get_binding_index("logits")
            if self.input_index < 0 or self.output_index < 0:
                raise RuntimeError("Expected TensorRT input/logits binding names")
            if any(dim < 0 for dim in engine.get_binding_shape(self.input_index)):
                if not self.context.set_binding_shape(self.input_index, self.input_shape):
                    raise RuntimeError("TensorRT rejected the fixed input binding shape")
            output_shape = tuple(self.context.get_binding_shape(self.output_index))
            input_dtype = trt.nptype(engine.get_binding_dtype(self.input_index))
            output_dtype = trt.nptype(engine.get_binding_dtype(self.output_index))
            input_shape = tuple(self.context.get_binding_shape(self.input_index))
        else:
            self.api = "named_v3"
            if engine.num_io_tensors != 2:
                raise RuntimeError("Expected exactly two TensorRT I/O tensors")
            if any(dim < 0 for dim in engine.get_tensor_shape("input")):
                self.context.set_input_shape("input", self.input_shape)
            output_shape = tuple(self.context.get_tensor_shape("logits"))
            input_dtype = trt.nptype(engine.get_tensor_dtype("input"))
            output_dtype = trt.nptype(engine.get_tensor_dtype("logits"))
            input_shape = tuple(self.context.get_tensor_shape("input"))
        if (input_shape != self.input_shape or output_shape != (1, 6)
                or np.dtype(input_dtype) != np.dtype("float32")
                or np.dtype(output_dtype) != np.dtype("float32")):
            raise RuntimeError(f"Unexpected TensorRT I/O contract: {input_shape}/{input_dtype} -> {output_shape}/{output_dtype}")
        self.output = np.empty(output_shape, dtype=output_dtype)
        self.device_input = cuda.mem_alloc(int(np.prod(self.input_shape) * np.dtype(input_dtype).itemsize))
        self.device_output = cuda.mem_alloc(self.output.nbytes)
        if self.api == "bindings_v2":
            self.bindings = [0, 0]
            self.bindings[self.input_index] = int(self.device_input)
            self.bindings[self.output_index] = int(self.device_output)
        else:
            if not self.context.set_tensor_address("input", int(self.device_input)):
                raise RuntimeError("TensorRT rejected input tensor address")
            if not self.context.set_tensor_address("logits", int(self.device_output)):
                raise RuntimeError("TensorRT rejected logits tensor address")

    def run_with_timings(self, sample: np.ndarray) -> tuple[np.ndarray, float, float]:
        import time

        wall_started = time.perf_counter()
        value = np.asarray(sample)
        if value.dtype != np.float32 or value.shape not in ((12, 64, 64), (1, 12, 64, 64)):
            raise ValueError("TensorRT input must be float32 [12,64,64] or [1,12,64,64]")
        if not np.isfinite(value).all():
            raise ValueError("TensorRT input contains NaN or Inf")
        value = np.ascontiguousarray(value.reshape(self.input_shape), dtype=np.float32)
        self.cuda.memcpy_htod(self.device_input, value)
        start, end = self.cuda.Event(), self.cuda.Event()
        start.record(self.stream)
        if self.api == "bindings_v2":
            okay = self.context.execute_async_v2(self.bindings, self.stream.handle)
        else:
            okay = self.context.execute_async_v3(self.stream.handle)
        if not okay:
            raise RuntimeError("TensorRT execution returned failure")
        end.record(self.stream)
        end.synchronize()
        self.cuda.memcpy_dtoh(self.output, self.device_output)
        logits = self.output.reshape(6).astype(np.float32, copy=True)
        if not np.isfinite(logits).all():
            raise RuntimeError("TensorRT returned non-finite logits")
        wall_ms = (time.perf_counter() - wall_started) * 1000.0
        return logits, float(start.time_till(end)), wall_ms

    def run(self, sample: np.ndarray) -> tuple[np.ndarray, float]:
        logits, gpu_ms, _ = self.run_with_timings(sample)
        return logits, gpu_ms
