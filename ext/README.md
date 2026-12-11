# ext/

Milestone 6. One extension that bundles the kernels the GPT-2 loop needs
(LayerNorm, GELU + bias, matmul, GEMV, decode attention, softmax), so
`gpt2/` can `import` a single module.

Plan: a `build.py` that calls `torch.utils.cpp_extension.load` with every
`.cu` file it needs as `sources`, and one `bindings.cpp` with a single
PYBIND11_MODULE that exposes them. (Each file in `kernels/` has its own
PYBIND11_MODULE for standalone benchmarking; move those bindings here, or
guard them with an `#ifndef` so they are skipped in the combined build.)
