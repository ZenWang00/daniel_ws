"""GPU smoke check: real CUDA kernels, no devices or model downloads."""
import json
import torch

if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available inside the selected vision container")
a = torch.arange(4096, device="cuda", dtype=torch.float32).reshape(64, 64) / 4096
b = a @ a.T
torch.cuda.synchronize()
assert torch.isfinite(b).all().item()
assert torch.allclose(b.cpu(), a.cpu() @ a.cpu().T, rtol=1e-4, atol=1e-4)
print(json.dumps({"gpu": torch.cuda.get_device_name(0),
                  "capability": torch.cuda.get_device_capability(0),
                  "torch": torch.__version__, "cuda": torch.version.cuda,
                  "cuda_kernel_check": "passed"}, indent=2))
