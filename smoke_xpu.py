import json
from pathlib import Path
import tempfile
import torch
from safetensors.torch import save_file
import generate_trellis2_xpu_v3 as engine

class Tiny(torch.nn.Module):
    def __init__(self, dtype="bfloat16"):
        super().__init__()
        self.fc = torch.nn.Linear(512, 512)

device = torch.device("xpu")
print(torch.xpu.get_device_name(0))
with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
    config, weights = Path(tmp)/"test.json", Path(tmp)/"test.safetensors"
    config.write_text(json.dumps({"name":"Tiny","args":{}}))
    torch.manual_seed(42)
    save_file(Tiny().bfloat16().state_dict(), str(weights))
    x = torch.randn(4,512,dtype=torch.bfloat16,device=device)
    outputs = []
    for precision in ("bf16","int8"):
        model,_ = engine.load_model(config,weights,None,device,torch.bfloat16,precision,Tiny)
        assert isinstance(model.fc,engine.WeightOnlyInt8Linear) == (precision=="int8")
        outputs.append(model.fc(x).float().cpu())
        assert torch.isfinite(outputs[-1]).all()
        print(precision, type(model.fc).__name__)
    torch.testing.assert_close(*outputs,atol=0.04,rtol=0.04)
