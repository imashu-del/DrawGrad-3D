import argparse
import contextlib
import ctypes
import faulthandler
import gc
import inspect
import json
import os
import subprocess
import sys
import time
import types
from pathlib import Path

try:
    faulthandler.enable()
except Exception:
    pass

os.environ["ATTN_BACKEND"] = "sdpa"
os.environ["SPARSE_ATTN_BACKEND"] = "sdpa"
os.environ.setdefault("PYTHONUNBUFFERED", "1")

for _mod in ["flex_gemm", "o_voxel", "cumesh", "nvdiffrast"]:
    if _mod not in sys.modules:
        sys.modules[_mod] = types.ModuleType(_mod)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import DINOv3ViTModel

SIGMA_MIN = 1e-5
TRELLIS_REVISION = "af44b45f2e35a493886929c6d786e563ec68364d"
DINO_REVISION = "ea8dc2863c51be0a264bab82070e3e8836b02d51"
SPARSE_DECODER_REVISION = "25e0d31ffbebe4b5a97464dd851910efc3002d96"


def save_checkpoint(data, path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(data, tmp)
    os.replace(tmp, path)


def log(msg: str = ""):
    print(msg, flush=True)


def _active_compute_dtype(t: torch.Tensor) -> torch.dtype:
    dev_type = t.device.type
    try:
        if torch.is_autocast_enabled(dev_type):
            return torch.get_autocast_dtype(dev_type)
    except TypeError:
        if dev_type == "cuda" and torch.is_autocast_enabled():
            return torch.get_autocast_gpu_dtype()
        if dev_type == "cpu" and torch.is_autocast_cpu_enabled():
            return torch.get_autocast_cpu_dtype()
    return t.dtype


def free_ram_gb() -> float:
    """Return available physical system RAM in GB on Windows (or -1 if unavailable)."""
    if os.name == "nt":
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return stat.ullAvailPhys / (1024 ** 3)
        except Exception:
            pass
    return -1.0


def fmt_mem(device: torch.device) -> str:
    parts = []
    if device.type == "xpu":
        parts.append(
            f"VRAM={torch.xpu.memory_allocated(device)/1e9:.2f}GB"
            f"(pk {torch.xpu.max_memory_allocated(device)/1e9:.2f}GB)"
        )
    elif device.type == "cuda":
        parts.append(
            f"VRAM={torch.cuda.memory_allocated(device)/1e9:.2f}GB"
            f"(pk {torch.cuda.max_memory_allocated(device)/1e9:.2f}GB)"
        )
    ram = free_ram_gb()
    if ram >= 0:
        parts.append(f"FreeRAM={ram:.2f}GB")
    return " | ".join(parts)


# ---------------------------------------------------------------------------
# 1. Fast BF16 Construction, Row-Chunked INT8 Quantization & Safe Casting
# ---------------------------------------------------------------------------
@contextlib.contextmanager
def fast_bf16_linear_init(min_numel: int = 65536):
    """Allocate large nn.Linear layers directly in BF16 and skip slow FP32 Kaiming init.
    Leaves LayerNorm/GroupNorm, RoPE buffers, and small layers in standard FP32."""
    orig_init = nn.Linear.__init__
    orig_reset = nn.Linear.reset_parameters

    def _fast_init(self, in_features, out_features, bias=True, device=None, dtype=None):
        if dtype is None and (in_features * out_features) >= min_numel:
            dtype = torch.bfloat16
        return orig_init(self, in_features, out_features, bias=bias, device=device, dtype=dtype)

    def _fast_reset(self):
        if (self.in_features * self.out_features) >= min_numel:
            return
        return orig_reset(self)

    nn.Linear.__init__ = _fast_init
    nn.Linear.reset_parameters = _fast_reset
    try:
        yield
    finally:
        nn.Linear.__init__ = orig_init
        nn.Linear.reset_parameters = orig_reset


class WeightOnlyInt8Linear(nn.Module):
    def __init__(self, linear: nn.Linear, row_chunk: int = 1024):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        w_src = linear.weight.detach()
        out_f, in_f = w_src.shape
        q = torch.empty((out_f, in_f), dtype=torch.int8)
        scale = torch.empty((out_f, 1), dtype=torch.bfloat16)

        for s in range(0, out_f, row_chunk):
            e = min(s + row_chunk, out_f)
            wf = w_src[s:e].float()
            sc = wf.abs().amax(dim=1, keepdim=True).clamp(min=1e-6) / 127.0
            q[s:e] = torch.round(wf / sc).clamp(-127, 127).to(torch.int8)
            scale[s:e] = sc.to(torch.bfloat16)

        self.register_buffer("qweight", q)
        self.register_buffer("scale", scale)
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().to(torch.bfloat16).clone())
        else:
            self.bias = None

    def forward(self, x):
        if hasattr(x, "feats"):
            t = x.feats
            dt = _active_compute_dtype(t)
            w = self.qweight.to(dt) * self.scale.to(dt)
            b = self.bias.to(dt) if self.bias is not None else None
            return x.replace(F.linear(t.to(dt), w, b))
        dt = _active_compute_dtype(x)
        w = self.qweight.to(dt) * self.scale.to(dt)
        b = self.bias.to(dt) if self.bias is not None else None
        return F.linear(x.to(dt), w, b)


def quantize_linear_int8(module: nn.Module, min_numel: int = 65536):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and child.weight.numel() >= min_numel:
            setattr(module, name, WeightOnlyInt8Linear(child))
            del child
        else:
            quantize_linear_int8(child, min_numel=min_numel)


def cast_safely(net: nn.Module, target_dtype: torch.dtype) -> nn.Module:
    """Cast weights to BF16 while keeping LayerNorm/GroupNorm and RoPE buffers in FP32."""
    for sub in net.modules():
        if isinstance(sub, (nn.LayerNorm, nn.GroupNorm)):
            sub.float()
        else:
            for p in sub.parameters(recurse=False):
                if p.is_floating_point() and p.dtype != target_dtype:
                    p.data = p.data.to(target_dtype)
            for b_name, buf in list(sub.named_buffers(recurse=False)):
                if buf is None or not buf.is_floating_point():
                    continue
                if any(k in b_name.lower() for k in ("rope", "phase", "freq", "pos")):
                    if buf.dtype != torch.float32:
                        setattr(sub, b_name, buf.float())
                elif buf.dtype != target_dtype:
                    setattr(sub, b_name, buf.to(target_dtype))
        if hasattr(sub, "dtype") and isinstance(sub.dtype, torch.dtype):
            sub.dtype = target_dtype
    return net


# ---------------------------------------------------------------------------
# 2. Pure-PyTorch SDPA Sparse Attention Shim
# ---------------------------------------------------------------------------
def sdpa_sparse_attn(*args, **kwargs):
    if len(args) == 1:
        qkv = args[0]
        q_f, k_f, v_f = qkv.feats.unbind(dim=1)
        outs = []
        for sl in qkv.layout:
            ob = F.scaled_dot_product_attention(
                q_f[sl].transpose(0, 1).unsqueeze(0),
                k_f[sl].transpose(0, 1).unsqueeze(0),
                v_f[sl].transpose(0, 1).unsqueeze(0),
            )
            outs.append(ob.squeeze(0).transpose(0, 1))
        return qkv.replace(torch.cat(outs, dim=0).contiguous())

    if len(args) == 2:
        q, kv = args
        outs = []
        for b, sl in enumerate(q.layout):
            kv_b = kv.feats[kv.layout[b]] if hasattr(kv, "feats") else kv[b]
            kb, vb = kv_b.unbind(dim=1)
            ob = F.scaled_dot_product_attention(
                q.feats[sl].transpose(0, 1).unsqueeze(0),
                kb.transpose(0, 1).unsqueeze(0),
                vb.transpose(0, 1).unsqueeze(0),
            )
            outs.append(ob.squeeze(0).transpose(0, 1))
        return q.replace(torch.cat(outs, dim=0).contiguous())

    if len(args) == 3:
        q, k, v = args
        is_sp = hasattr(q, "feats")
        outs = []
        layout = q.layout if is_sp else range(q.shape[0])
        for b, sl in enumerate(layout):
            qb = q.feats[sl] if is_sp else q[b]
            kb = k.feats[k.layout[b]] if hasattr(k, "feats") else k[b]
            vb = v.feats[v.layout[b]] if hasattr(v, "feats") else v[b]
            ob = F.scaled_dot_product_attention(
                qb.transpose(0, 1).unsqueeze(0),
                kb.transpose(0, 1).unsqueeze(0),
                vb.transpose(0, 1).unsqueeze(0),
            )
            outs.append(ob.squeeze(0).transpose(0, 1))
        return (
            q.replace(torch.cat(outs, dim=0).contiguous())
            if is_sp
            else torch.stack(outs, dim=0).contiguous()
        )

    raise ValueError(f"Unsupported arg count: {len(args)}")


# ---------------------------------------------------------------------------
# 3. Official TRELLIS.2 Image Preprocessing & DINOv3 Pre-Norm Extraction
# ---------------------------------------------------------------------------
def preprocess_image_official(im: Image.Image) -> Image.Image:
    """Matches trellis2_image_to_3d.py preprocess_image (alpha bbox crop + premultiply on black)."""
    has_alpha = False
    if im.mode == "RGBA":
        alpha = np.array(im)[:, :, 3]
        if not np.all(alpha == 255):
            has_alpha = True

    max_size = max(im.size)
    scale = min(1.0, 1024.0 / max_size)
    if scale < 1.0:
        im = im.resize((int(im.width * scale), int(im.height * scale)), Image.Resampling.LANCZOS)

    if has_alpha:
        arr = np.array(im)
        alpha = arr[:, :, 3]
        pts = np.argwhere(alpha > 0.8 * 255)
        if len(pts) > 0:
            x0, y0 = int(pts[:, 1].min()), int(pts[:, 0].min())
            x1, y1 = int(pts[:, 1].max()), int(pts[:, 0].max())
            cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
            size = max(x1 - x0, y1 - y0)
            im = im.crop((cx - size // 2, cy - size // 2, cx + size // 2, cy + size // 2))
        out = np.array(im).astype(np.float32) / 255.0
        out = out[:, :, :3] * out[:, :, 3:4]
        return Image.fromarray((out * 255.0).clip(0, 255).astype(np.uint8))

    return im.convert("RGB")


def extract_dinov3_official(im: Image.Image, device: torch.device, dtype: torch.dtype, hf_token=None, image_size: int = 512):
    """Matches trellis2/modules/image_feature_extractor.py DinoV3FeatureExtractor bit-for-bit."""
    im = preprocess_image_official(im).resize((image_size, image_size), Image.Resampling.LANCZOS)
    arr = np.array(im.convert("RGB")).astype(np.float32) / 255.0
    img_t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32)

    mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    img_t = (img_t - mean) / std

    dino_id = "facebook/dinov3-vitl16-pretrain-lvd1689m"
    dino = DINOv3ViTModel.from_pretrained(dino_id, revision=DINO_REVISION, token=hf_token, dtype=dtype).to(device).eval()

    with torch.inference_mode(), torch.amp.autocast(device_type=device.type, dtype=dtype):
        img_in = img_t.to(dino.embeddings.patch_embeddings.weight.dtype)
        hidden = dino.embeddings(img_in, bool_masked_pos=None)
        pos_emb = dino.rope_embeddings(img_in)
        for layer_module in dino.layer:
            hidden = layer_module(hidden, position_embeddings=pos_emb)
        cond = F.layer_norm(hidden.float(), hidden.shape[-1:]).to(dtype)

    sync_device(device)
    cond_cpu = cond.cpu()
    del dino, cond, hidden, pos_emb, img_in, img_t
    flush_mem(device)
    return cond_cpu, torch.zeros_like(cond_cpu)


# ---------------------------------------------------------------------------
# 4. Exact TRELLIS.2 FlowEulerGuidanceIntervalSampler Math (x_0-space CFG)
# ---------------------------------------------------------------------------
def make_rescaled_timesteps(steps: int, rescale_t: float) -> list[float]:
    t = np.linspace(1.0, 0.0, steps + 1, dtype=np.float64)
    t = (rescale_t * t) / (1.0 + (rescale_t - 1.0) * t)
    return t.tolist()


def apply_cfg_rescale_x0(
    x_t: torch.Tensor,
    t: float,
    v_pos: torch.Tensor,
    v_neg: torch.Tensor,
    guidance_strength: float,
    guidance_rescale: float,
) -> torch.Tensor:
    xf = x_t.float()
    vp = v_pos.float()
    vn = v_neg.float()
    pred = guidance_strength * vp + (1.0 - guidance_strength) * vn
    if guidance_rescale > 0.0:
        scale_t = SIGMA_MIN + (1.0 - SIGMA_MIN) * t
        x0_pos = (1.0 - SIGMA_MIN) * xf - scale_t * vp
        x0_cfg = (1.0 - SIGMA_MIN) * xf - scale_t * pred
        std_pos = x0_pos.std()
        std_cfg = x0_cfg.std().clamp(min=1e-6)
        x0_rescaled = x0_cfg * (std_pos / std_cfg)
        x0 = guidance_rescale * x0_rescaled + (1.0 - guidance_rescale) * x0_cfg
        pred = ((1.0 - SIGMA_MIN) * xf - x0) / scale_t
    return pred


def measure_neighbor_cosine(coords_32: torch.Tensor, feats: torch.Tensor) -> float:
    c = coords_32[:, 1:].detach().cpu().long()
    f = feats.detach().cpu().float()
    keys = (c[:, 0] << 20) | (c[:, 1] << 10) | c[:, 2]
    sk, sp = torch.sort(keys)
    q = ((c[:, 0] + 1) << 20) | (c[:, 1] << 10) | c[:, 2]
    pos = torch.searchsorted(sk, q).clamp(max=max(len(sk) - 1, 0))
    hit = (sk[pos] == q) if len(sk) > 0 else torch.zeros_like(q, dtype=torch.bool)
    if not hit.any():
        return 0.0
    return F.cosine_similarity(f[hit], f[sp[pos[hit]]], dim=-1).mean().item()


def get_feats(x):
    if isinstance(x, (tuple, list)) and len(x) > 0:
        x = x[0]
    if hasattr(x, "feats") and torch.is_tensor(x.feats):
        return x.feats
    return x


def sync_device(device: torch.device):
    if device.type == "xpu":
        torch.xpu.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def flush_mem(device: torch.device):
    gc.collect()
    if device.type == "xpu":
        torch.xpu.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def peak_gb(device: torch.device) -> float:
    if device.type == "xpu":
        return torch.xpu.max_memory_allocated(device) / 1e9
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / 1e9
    return 0.0


def reset_peak(device: torch.device):
    if device.type == "xpu":
        torch.xpu.reset_peak_memory_stats(device)
    elif device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def pick_device() -> torch.device:
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def setup_trellis(repo_dir: Path):
    sys.path.insert(0, str(repo_dir))
    import trellis2.models as t2_models
    import trellis2.modules.sparse as sp
    import trellis2.modules.sparse.attention.full_attn as full_attn
    import trellis2.modules.sparse.attention.modules as sp_attn_modules
    from trellis2.models.sparse_structure_flow import SparseStructureFlowModel
    from trellis2.models.sparse_structure_vae import SparseStructureDecoder

    full_attn.sparse_scaled_dot_product_attention = sdpa_sparse_attn
    sp_attn_modules.sparse_scaled_dot_product_attention = sdpa_sparse_attn
    return t2_models, sp, SparseStructureFlowModel, SparseStructureDecoder


def resolve_hf(pipe_cfg: dict, model_key: str, hf_token=None):
    rel = pipe_cfg["args"]["models"][model_key]
    if rel.startswith("ckpts/"):
        repo, path = "microsoft/TRELLIS.2-4B", rel
    else:
        parts = rel.split("/")
        repo, path = "/".join(parts[:2]), "/".join(parts[2:])
    revision = TRELLIS_REVISION if repo == "microsoft/TRELLIS.2-4B" else SPARSE_DECODER_REVISION
    return (
        hf_hub_download(repo, f"{path}.json", revision=revision, token=hf_token),
        hf_hub_download(repo, f"{path}.safetensors", revision=revision, token=hf_token),
    )


def load_model(cfg_path, w_path, t2_models, device: torch.device, dtype: torch.dtype, quant: str, cls_override=None):
    t0 = time.time()
    with open(cfg_path, "r") as f:
        cfg = json.load(f)
    m_args = dict(cfg["args"])
    m_args["dtype"] = "bfloat16"
    cls = cls_override or getattr(t2_models, cfg["name"])

    log(f"      Loading {cfg['name']} (blocks={m_args.get('num_blocks')}, ch={m_args.get('model_channels')})...")
    with fast_bf16_linear_init():
        net = cls(**m_args)
    param_names = {k for k, _ in net.named_parameters()}

    sd = load_file(str(w_path))
    has_assign = "assign" in inspect.signature(nn.Module.load_state_dict).parameters
    if has_assign:
        res = net.load_state_dict(sd, strict=False, assign=True)
    else:
        res = net.load_state_dict(sd, strict=False)
    del sd

    missing_params = [k for k in res.missing_keys if k in param_names]
    if missing_params:
        log(f"      [WARN] Missing parameter keys ({len(missing_params)}): {missing_params[:5]}")
        for name in missing_params:
            parts = name.split(".")
            mod = net
            for part in parts[:-1]:
                mod = getattr(mod, part)
            if isinstance(mod, nn.Linear) and parts[-1] == "weight":
                nn.init.kaiming_uniform_(mod.weight, a=5 ** 0.5)
            elif isinstance(mod, nn.Linear) and parts[-1] == "bias" and mod.bias is not None:
                nn.init.zeros_(mod.bias)
    if res.unexpected_keys:
        log(f"      [WARN] Unexpected keys ({len(res.unexpected_keys)}): {res.unexpected_keys[:5]}")

    cast_safely(net, dtype)
    if quant == "int8":
        quantize_linear_int8(net)
    gc.collect()
    net = net.to(device).eval()
    sync_device(device)
    log(f"      Model ready in {time.time()-t0:.1f}s | {fmt_mem(device)}")
    return net, m_args


# ---------------------------------------------------------------------------
# 5. Individual Stage Runners (Shared by Inline & Isolated Subprocess Modes)
# ---------------------------------------------------------------------------
def run_stage_0(args, device: torch.device, dtype: torch.dtype, cond_path: Path):
    log(f"\n[0/3] Extracting official DINOv3 features for {args.image}...")
    t0 = time.time()
    im = Image.open(args.image)
    cond_cpu, neg_cond_cpu = extract_dinov3_official(im, device, dtype, hf_token=args.hf_token)
    save_checkpoint({"cond": cond_cpu, "neg_cond": neg_cond_cpu}, cond_path)
    log(f"      DINOv3 done in {time.time()-t0:.1f}s | cond={tuple(cond_cpu.shape)} | {fmt_mem(device)}")


def run_stage_1(
    args,
    device: torch.device,
    dtype: torch.dtype,
    pipe_cfg: dict,
    t2_models,
    SparseStructureFlowModel,
    SparseStructureDecoder,
    cond_path: Path,
    s1_path: Path,
):
    reset_peak(device)
    t0 = time.time()
    ckpt_dir = Path(args.ckpt_dir)

    cond_bundle = torch.load(cond_path, map_location="cpu", weights_only=True)
    cond = cond_bundle["cond"].to(device=device, dtype=dtype)
    neg_cond = cond_bundle["neg_cond"].to(device=device, dtype=dtype)
    del cond_bundle

    if args.official_s1 or args.official_all:
        s1_cfg_p, s1_w_p = resolve_hf(pipe_cfg, "sparse_structure_flow_model", args.hf_token)
        s1_label = "30-blk official"
    else:
        s1_cfg_p = ckpt_dir / "ss_flow_20blk_healed.json"
        s1_w_p = ckpt_dir / "ss_flow_20blk_polished.safetensors"
        s1_label = "20-blk healed"

    log(f"\n[1/3] Stage 1 ({s1_label}, {args.steps} steps)...")
    s1_net, s1_a = load_model(s1_cfg_p, s1_w_p, t2_models, device, dtype, args.quant, SparseStructureFlowModel)
    ts1 = make_rescaled_timesteps(args.steps, rescale_t=5.0)

    torch.manual_seed(args.seed)
    x1 = torch.randn(
        1, s1_a["in_channels"], s1_a["resolution"], s1_a["resolution"], s1_a["resolution"],
        device=device, dtype=torch.float32,
    )
    with torch.inference_mode(), torch.amp.autocast(device_type=device.type, dtype=dtype):
        for i in range(args.steps):
            st_t = time.time()
            t_cur, t_nxt = ts1[i], ts1[i + 1]
            t_in = torch.tensor([1000.0 * t_cur], device=device, dtype=torch.float32)
            x1_in = x1.to(dtype)
            v_c = s1_net(x1_in, t_in, cond)
            if 0.6 <= t_cur <= 1.0:
                v_u = s1_net(x1_in, t_in, neg_cond)
                v = apply_cfg_rescale_x0(x1, t_cur, v_c, v_u, guidance_strength=7.5, guidance_rescale=0.7)
            else:
                v = v_c.float()
            x1 = x1 - (t_cur - t_nxt) * v
            sync_device(device)
            if i == 0 or (i + 1) % 5 == 0 or (i + 1) == args.steps:
                log(f"      step {i+1:2d}/{args.steps} | t={t_cur:.3f}->{t_nxt:.3f} | {time.time()-st_t:.1f}s | {fmt_mem(device)}")

    log(f"[1/3] Stage 1 flow done ({s1_label}) | {time.time()-t0:5.1f}s | Peak VRAM: {peak_gb(device):.2f} GB")
    del s1_net, cond, neg_cond
    flush_mem(device)

    dec_cfg_p, dec_w_p = resolve_hf(pipe_cfg, "sparse_structure_decoder", args.hf_token)
    with open(dec_cfg_p, "r") as f:
        dec_cfg = json.load(f)
    dec_args = dict(dec_cfg["args"])
    if "dtype" in dec_args:
        dec_args["dtype"] = "bfloat16"

    decoder = SparseStructureDecoder(**dec_args)
    dec_sd = load_file(dec_w_p)
    decoder.load_state_dict(dec_sd, strict=False)
    del dec_sd
    cast_safely(decoder, dtype)
    decoder.to(device).eval()

    with torch.inference_mode(), torch.amp.autocast(device_type=device.type, dtype=dtype):
        occ_64_b = decoder(x1.to(dtype)) > 0
        occ_32_b = F.max_pool3d(occ_64_b.float(), 2, 2, 0) > 0.5
    sync_device(device)

    occ_64 = occ_64_b[0, 0].cpu()
    coords_32 = torch.argwhere(occ_32_b)[:, [0, 2, 3, 4]].to(torch.int32).cpu()
    del decoder, x1, occ_64_b, occ_32_b
    flush_mem(device)

    log(f"      Active 64^3 voxels: {occ_64.sum().item():,} ({100*occ_64.float().mean():.1f}%) | 32^3 tokens: {len(coords_32):,}")
    proj = occ_64.any(dim=2)[::2, ::2]
    log("      --- Stage 1 Silhouette (Z-projection) ---")
    for row in proj:
        log("      " + "".join("#" if v else "." for v in row))

    save_checkpoint({"occ_64": occ_64, "coords_32": coords_32}, s1_path)


def run_stage_2(
    args,
    device: torch.device,
    dtype: torch.dtype,
    pipe_cfg: dict,
    t2_models,
    sp,
    cond_path: Path,
    s1_path: Path,
    s2_path: Path,
):
    reset_peak(device)
    t0 = time.time()
    ckpt_dir = Path(args.ckpt_dir)

    cond_bundle = torch.load(cond_path, map_location="cpu", weights_only=True)
    cond = cond_bundle["cond"].to(device=device, dtype=dtype)
    neg_cond = cond_bundle["neg_cond"].to(device=device, dtype=dtype)
    del cond_bundle

    s1_bundle = torch.load(s1_path, map_location="cpu", weights_only=True)
    coords_32 = s1_bundle["coords_32"].to(device=device, dtype=torch.int32)
    del s1_bundle

    if args.official_s2 or args.official_all:
        s2_cfg_p, s2_w_p = resolve_hf(pipe_cfg, "shape_slat_flow_model_512", args.hf_token)
        s2_label = "30-blk official"
    else:
        s2_cfg_p = ckpt_dir / "shape_slat_512_18blk_healed.json"
        s2_w_p = ckpt_dir / "shape_slat_512_18blk_healed.safetensors"
        s2_label = "18-blk healed"

    log(f"\n[2/3] Stage 2 ({s2_label}, {args.steps} steps, {len(coords_32):,} tokens)...")
    s2_net, s2_a = load_model(s2_cfg_p, s2_w_p, t2_models, device, dtype, args.quant)
    ts2 = make_rescaled_timesteps(args.steps, rescale_t=3.0)

    torch.manual_seed(args.seed)
    shape_lat = torch.randn(len(coords_32), s2_a["in_channels"], device=device, dtype=torch.float32)
    with torch.inference_mode(), torch.amp.autocast(device_type=device.type, dtype=dtype):
        for i in range(args.steps):
            st_t = time.time()
            t_cur, t_nxt = ts2[i], ts2[i + 1]
            t_in = torch.tensor([1000.0 * t_cur], device=device, dtype=torch.float32)
            x_sp = sp.SparseTensor(feats=shape_lat.to(dtype), coords=coords_32)
            v_c = get_feats(s2_net(x_sp, t_in, cond))
            if 0.6 <= t_cur <= 1.0:
                v_u = get_feats(s2_net(x_sp, t_in, neg_cond))
                v = apply_cfg_rescale_x0(shape_lat, t_cur, v_c, v_u, guidance_strength=7.5, guidance_rescale=0.5)
            else:
                v = v_c.float()
            shape_lat = shape_lat - (t_cur - t_nxt) * v
            sync_device(device)
            if i == 0 or (i + 1) % 5 == 0 or (i + 1) == args.steps:
                log(f"      step {i+1:2d}/{args.steps} | t={t_cur:.3f}->{t_nxt:.3f} | {time.time()-st_t:.1f}s | {fmt_mem(device)}")

    cos_sim = measure_neighbor_cosine(coords_32, shape_lat)
    log(
        f"[2/3] Stage 2 ({s2_label}) | {time.time()-t0:5.1f}s | Peak VRAM: {peak_gb(device):.2f} GB "
        f"| Neighbor cosine (+X): {cos_sim:.4f}"
    )
    save_checkpoint({"shape_slat": shape_lat.cpu()}, s2_path)
    del s2_net, shape_lat, coords_32, cond, neg_cond
    flush_mem(device)


def run_stage_3(
    args,
    device: torch.device,
    dtype: torch.dtype,
    pipe_cfg: dict,
    t2_models,
    sp,
    cond_path: Path,
    s1_path: Path,
    s2_path: Path,
    out_path: Path,
):
    reset_peak(device)
    t0 = time.time()
    ckpt_dir = Path(args.ckpt_dir)

    cond_bundle = torch.load(cond_path, map_location="cpu", weights_only=True)
    cond = cond_bundle["cond"].to(device=device, dtype=dtype)
    del cond_bundle

    s1_bundle = torch.load(s1_path, map_location="cpu", weights_only=True)
    occ_64 = s1_bundle["occ_64"]
    coords_32 = s1_bundle["coords_32"].to(device=device, dtype=torch.int32)
    del s1_bundle

    s2_bundle = torch.load(s2_path, map_location="cpu", weights_only=True)
    shape_lat_cpu = s2_bundle["shape_slat"]
    shape_lat_bf16 = shape_lat_cpu.to(device=device, dtype=dtype)
    del s2_bundle

    if args.official_all:
        s3_cfg_p, s3_w_p = resolve_hf(pipe_cfg, "tex_slat_flow_model_512", args.hf_token)
        s3_label = "30-blk official"
    else:
        s3_cfg_p = ckpt_dir / "tex_slat_512_20blk_healed.json"
        s3_w_p = ckpt_dir / "tex_slat_512_20blk_healed.safetensors"
        s3_label = "20-blk healed"

    log(f"\n[3/3] Stage 3 ({s3_label}, {args.steps} steps, {len(coords_32):,} tokens)...")
    s3_net, s3_a = load_model(s3_cfg_p, s3_w_p, t2_models, device, dtype, args.quant)
    ts3 = make_rescaled_timesteps(args.steps, rescale_t=3.0)

    torch.manual_seed(args.seed)
    tex_lat = torch.randn(len(coords_32), s3_a["out_channels"], device=device, dtype=torch.float32)
    with torch.inference_mode(), torch.amp.autocast(device_type=device.type, dtype=dtype):
        for i in range(args.steps):
            st_t = time.time()
            t_cur, t_nxt = ts3[i], ts3[i + 1]
            t_in = torch.tensor([1000.0 * t_cur], device=device, dtype=torch.float32)
            full_feats = torch.cat([tex_lat.to(dtype), shape_lat_bf16], dim=-1)
            x_sp = sp.SparseTensor(feats=full_feats, coords=coords_32)
            v = get_feats(s3_net(x_sp, t_in, cond)).float()
            tex_lat = tex_lat - (t_cur - t_nxt) * v
            sync_device(device)
            if i == 0 or (i + 1) % 5 == 0 or (i + 1) == args.steps:
                log(f"      step {i+1:2d}/{args.steps} | t={t_cur:.3f}->{t_nxt:.3f} | {time.time()-st_t:.1f}s | {fmt_mem(device)}")

    log(f"[3/3] Stage 3 ({s3_label}) | {time.time()-t0:5.1f}s | Peak VRAM: {peak_gb(device):.2f} GB")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(
        {
            "occ_64": occ_64.cpu(),
            "coords_32": coords_32.cpu(),
            "shape_slat": shape_lat_cpu.cpu(),
            "tex_slat": tex_lat.cpu(),
        },
        out_path,
    )
    del s3_net, tex_lat, shape_lat_bf16, coords_32, cond
    flush_mem(device)
    log(f"\nSaved full 3-stage latent bundle -> {out_path}")


def main():
    parser = argparse.ArgumentParser(description="TRELLIS.2 Sequential XPU Generator (Isolated + Fast INT8 Load)")
    parser.add_argument("--image", required=True, help="Path to input PNG/JPG image")
    parser.add_argument("--ckpt_dir", default=".", help="Directory containing optional local checkpoints")
    parser.add_argument("--repo_dir", default=str(Path(__file__).resolve().parent / "TRELLIS.2"), help="Path to cloned TRELLIS.2 repo")
    parser.add_argument("--out", required=True, help="Output .pt file")
    parser.add_argument("--quant", choices=["int8", "bf16"], default="int8", help="int8 (~1.1-1.7GB, safest on 4GB) or bf16")
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--official_s1", action="store_true", help="Use full 30-block HF Stage 1")
    parser.add_argument("--official_s2", action="store_true", help="Use full 30-block HF Stage 2 (~1.7GB VRAM in INT8)")
    parser.add_argument("--official_all", action="store_true", help="Use full 30-block HF models for all 3 stages")
    parser.add_argument("--no_isolate", action="store_true", help="Run all stages in one process instead of clean per-stage subprocesses")
    parser.add_argument("--resume", action="store_true", help="Reuse completed stage cache files in .trellis2_tmp")
    parser.add_argument("--keep_tmp", action="store_true", help="Keep intermediate .trellis2_tmp stage files after completion")
    parser.add_argument("--hf_token", default=os.environ.get("HF_TOKEN", None))
    parser.add_argument("--_worker_stage", type=int, default=-1, help=argparse.SUPPRESS)
    args = parser.parse_args()

    out_path = Path(args.out)
    tmp_dir = out_path.parent / ".trellis2_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    cond_path = tmp_dir / "cond.pt"
    s1_path = tmp_dir / "s1.pt"
    s2_path = tmp_dir / "s2.pt"

    # ---- Parent coordinator mode (isolated subprocess per stage by default) ----
    if args._worker_stage == -1 and not args.no_isolate:
        dev = pick_device()
        if dev.type == "xpu":
            log(f"Device: {torch.xpu.get_device_name(0)} (BF16 XMX + {args.quant.upper()} | Isolated Stage Mode)")
        elif dev.type == "cuda":
            log(f"Device: {torch.cuda.get_device_name(0)} (Isolated Stage Mode)")
        else:
            log("Warning: XPU/CUDA not found, falling back to CPU.")

        stage_outputs = {0: cond_path, 1: s1_path, 2: s2_path, 3: out_path}
        base_argv = []
        skip_next = False
        for tok in sys.argv[1:]:
            if skip_next:
                skip_next = False
                continue
            if tok == "--_worker_stage":
                skip_next = True
                continue
            if tok.startswith("--_worker_stage="):
                continue
            base_argv.append(tok)

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["ATTN_BACKEND"] = "sdpa"
        env["SPARSE_ATTN_BACKEND"] = "sdpa"

        script_path = str(Path(__file__).resolve())
        for st in (0, 1, 2, 3):
            if args.resume and st < 3 and stage_outputs[st].exists():
                log(f"\n[{st}/3] Skipping Stage {st} (resuming from {stage_outputs[st]})")
                continue
            cmd = [sys.executable, script_path, *base_argv, "--_worker_stage", str(st)]
            proc = subprocess.run(cmd, env=env)
            if proc.returncode != 0:
                rc = proc.returncode
                log(f"\n[ERROR] Stage {st} exited with code {rc} (0x{rc & 0xFFFFFFFF:08X}).")
                log(f"        Completed stage caches remain in {tmp_dir}; re-run with --resume after fixing.")
                sys.exit(rc if rc != 0 else 1)

        if not args.keep_tmp:
            for p in (cond_path, s1_path, s2_path):
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass
            try:
                tmp_dir.rmdir()
            except OSError:
                pass
        return

    # ---- Worker / inline execution mode ----
    repo_dir = Path(args.repo_dir)
    device = pick_device()
    dtype = torch.bfloat16

    if args._worker_stage == -1:
        if device.type == "xpu":
            log(f"Device: {torch.xpu.get_device_name(0)} (BF16 XMX + {args.quant.upper()} | Inline Mode)")
        elif device.type == "cuda":
            log(f"Device: {torch.cuda.get_device_name(0)}")
        else:
            log("Warning: XPU/CUDA not found, falling back to CPU.")

    if args._worker_stage in (-1, 0):
        if not (args.resume and cond_path.exists()):
            run_stage_0(args, device, dtype, cond_path)
        if args._worker_stage == 0:
            return

    t2_models, sp, SparseStructureFlowModel, SparseStructureDecoder = setup_trellis(repo_dir)
    pipe_json = hf_hub_download("microsoft/TRELLIS.2-4B", "pipeline.json", revision=TRELLIS_REVISION, token=args.hf_token)
    with open(pipe_json, "r") as f:
        pipe_cfg = json.load(f)

    if args._worker_stage in (-1, 1):
        if not (args.resume and s1_path.exists()):
            run_stage_1(
                args, device, dtype, pipe_cfg, t2_models,
                SparseStructureFlowModel, SparseStructureDecoder,
                cond_path, s1_path,
            )
        if args._worker_stage == 1:
            return

    if args._worker_stage in (-1, 2):
        if not (args.resume and s2_path.exists()):
            run_stage_2(args, device, dtype, pipe_cfg, t2_models, sp, cond_path, s1_path, s2_path)
        if args._worker_stage == 2:
            return

    if args._worker_stage in (-1, 3):
        run_stage_3(args, device, dtype, pipe_cfg, t2_models, sp, cond_path, s1_path, s2_path, out_path)
        if args._worker_stage == -1 and not args.keep_tmp:
            for p in (cond_path, s1_path, s2_path):
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass
            try:
                tmp_dir.rmdir()
            except OSError:
                pass


if __name__ == "__main__":
    main()
