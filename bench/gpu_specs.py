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
