"""
TensorRT helpers: build an engine from ONNX, load it, run it on torch CUDA tensors.

- FP32 ONNX  -> normal network (TF32 disabled for exact FP32 maths).
- FP16 ONNX  -> strongly typed network: TensorRT follows the ONNX types exactly,
                so FP32 parts (the FFT) stay FP32 and the rest runs in FP16.
- Each engine has one optimization profile: batch 1 .. max_batch (optimised for max_batch).
"""

from pathlib import Path

import tensorrt as trt
import torch

LOGGER = trt.Logger(trt.Logger.WARNING)


def build_engine(onnx_path, engine_path, max_batch, strongly_typed, image_size=224, workspace_mb=1024):
    builder = trt.Builder(LOGGER)
    flags = 0
    if strongly_typed:
        flags |= 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, LOGGER)
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
            raise RuntimeError("ONNX parse failed:\n" + "\n".join(errors))

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb << 20)
    if hasattr(trt.BuilderFlag, "TF32"):
        config.clear_flag(trt.BuilderFlag.TF32)       # keep FP32 parts truly FP32

    inp = network.get_input(0)
    shape = (3, image_size, image_size)
    profile = builder.create_optimization_profile()
    profile.set_shape(inp.name, (1, *shape), (max_batch, *shape), (max_batch, *shape))
    config.add_optimization_profile(profile)

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"Engine build failed for {onnx_path}")
    engine_path = Path(engine_path)
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    with open(engine_path, "wb") as f:
        f.write(serialized)
    return engine_path


def _torch_dtype(trt_dtype):
    return torch.float16 if trt_dtype == trt.DataType.HALF else torch.float32


class TRTRunner:
    """Runs a single-input, single-output engine. Input/output are torch CUDA tensors."""

    def __init__(self, engine_path):
        runtime = trt.Runtime(LOGGER)
        with open(engine_path, "rb") as f:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"Could not load engine {engine_path}")
        self.context = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.in_name = next(n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
        self.out_name = next(n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT)
        self.in_dtype = _torch_dtype(self.engine.get_tensor_dtype(self.in_name))
        self.out_dtype = _torch_dtype(self.engine.get_tensor_dtype(self.out_name))
        try:
            self.max_batch = int(self.engine.get_tensor_profile_shape(self.in_name, 0)[2][0])
        except Exception:
            self.max_batch = None
        self.stream = torch.cuda.Stream()

    def enqueue(self, x):
        """Queue inference on self.stream without waiting. Returns the output tensor (float32 view later)."""
        if self.max_batch is not None and x.shape[0] > self.max_batch:
            raise ValueError(f"batch {x.shape[0]} > engine max_batch {self.max_batch}")
        x = x.to(dtype=self.in_dtype).contiguous()
        self.context.set_input_shape(self.in_name, tuple(x.shape))
        out = torch.empty(tuple(self.context.get_tensor_shape(self.out_name)),
                          dtype=self.out_dtype, device="cuda")
        self.context.set_tensor_address(self.in_name, x.data_ptr())
        self.context.set_tensor_address(self.out_name, out.data_ptr())
        self.stream.wait_stream(torch.cuda.current_stream())   # input is ready before TRT reads it
        if not self.context.execute_async_v3(self.stream.cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        self._keep = (x, out)                                    # keep buffers alive until sync
        return out

    def __call__(self, x):
        out = self.enqueue(x)
        self.stream.synchronize()
        return out.float()