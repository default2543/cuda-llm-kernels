"""Peak numbers for the GPUs you are likely to use.

Every benchmark is reported as a % of these peaks, so check them against
NVIDIA's spec sheet for your exact card and add yours if it is missing.

  fp32_tflops  peak FP32 (non-tensor-core) throughput
  mem_gbps     peak memory bandwidth
"""

GPU_SPECS = {
    # name substring   (fp32_tflops, mem_gbps)
    "T4":   (8.1, 320.0),    # Colab free tier
    "L4":   (30.3, 300.0),
    "A10":  (31.2, 600.0),
    # "Your GPU": (tflops, gbps),
}


def peak_for(device_name: str):
    """Return (fp32_tflops, mem_gbps) for a device name, or (None, None)."""
    for key, specs in GPU_SPECS.items():
        if key in device_name:
            return specs
    print(f"note: no peak specs for '{device_name}'; add them to bench/gpu_specs.py "
          "to see % of peak")
    return (None, None)


# Peak dense (no structural sparsity) FP16/BF16 Tensor Core TFLOPS, for MFU in
# gpt2/train.py. T4 has no bf16 tensor cores, so it trains in fp16; the others
# train in bf16 at the same peak rate. Double-check these against NVIDIA's
# current spec sheet for your card before trusting an MFU number from this:
#   T4:  NVIDIA's T4 datasheet lists 65 TFLOPS FP16 Tensor Core directly.
#   L4:  NVIDIA lists 242 TFLOPS FP16 Tensor Core *with* structural sparsity;
#        121 here is that number halved, not a separately published dense figure.
#   A10:  ~125 TFLOPS FP16/BF16 dense, from third-party spec comparisons, not
#         read directly off an NVIDIA datasheet in this repo.
#   A100: NVIDIA's A100 datasheet lists 312 TFLOPS FP16/BF16 Tensor Core dense
#         (624 TFLOPS is the sparse-only figure) -- a Colab Pro/Pro+ GPU.
GPU_FP16_SPECS = {
    "T4":   65.0,
    "L4":   121.0,
    "A10":  125.0,
    "A100": 312.0,
}


def peak_fp16_for(device_name: str):
    """Return peak FP16/BF16 Tensor Core TFLOPS for a device name, or None."""
    for key, tflops in GPU_FP16_SPECS.items():
        if key in device_name:
            return tflops
    return None
