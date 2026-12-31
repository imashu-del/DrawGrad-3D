import argparse
import ctypes
import faulthandler
import gc
import importlib.util
import inspect
import json
import os
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

try:
    faulthandler.enable()
except Exception:
    pass

os.environ["ATTN_BACKEND"] = "sdpa"
os.environ["SPARSE_ATTN_BACKEND"] = "sdpa"
os.environ["SPARSE_CONV_BACKEND"] = "flex_gemm"
os.environ.setdefault("PYTHONUNBUFFERED", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


def log(msg: str = ""):
    print(msg, flush=True)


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


def fmt_mem(device: torch.device | None = None) -> str:
    parts = []
    if device is not None:
        if device.type == "xpu":
            parts.append(f"PeakVRAM={torch.xpu.max_memory_allocated(device)/1e9:.2f}GB")
        elif device.type == "cuda":
            parts.append(f"PeakVRAM={torch.cuda.max_memory_allocated(device)/1e9:.2f}GB")
    ram = free_ram_gb()
    if ram >= 0:
        parts.append(f"FreeRAM={ram:.2f}GB")
    return " | ".join(parts)


# ---------------------------------------------------------------------------
# 1. Pure-PyTorch XPU Submanifold Sparse Conv3d (Streaming Neighbor Lookup)
# ---------------------------------------------------------------------------
def _pack_coords_4d(coords: torch.Tensor) -> torch.Tensor:
    c = coords.to(torch.int64)
    if c.shape[-1] == 3:
        return (
            ((c[:, 0] + 16384) << 30)
            | ((c[:, 1] + 16384) << 15)
            | (c[:, 2] + 16384)
        )
    return (
        (c[:, 0] << 45)
        | ((c[:, 1] + 16384) << 30)
        | ((c[:, 2] + 16384) << 15)
        | (c[:, 3] + 16384)
    )


def _pack_xyz_np(xyz: np.ndarray) -> np.ndarray:
    c = xyz.astype(np.int64, copy=False)
    return ((c[:, 0] + 16384) << 30) | ((c[:, 1] + 16384) << 15) | (c[:, 2] + 16384)


def _active_autocast_dtype(dev_type: str, fallback: torch.dtype) -> torch.dtype:
    try:
        if torch.is_autocast_enabled(dev_type):
            return torch.get_autocast_dtype(dev_type)
    except TypeError:
        if dev_type == "cuda" and torch.is_autocast_enabled():
            return torch.get_autocast_gpu_dtype()
        if dev_type == "cpu" and torch.is_autocast_cpu_enabled():
            return torch.get_autocast_cpu_dtype()
    return fallback


def _build_spatial_index(coords: torch.Tensor):
    """Stores compact (coords_i32, sorted_keys_i64, sort_perm_i32) on CPU (~27x less RAM)."""
    c_i32 = coords.detach().cpu().to(torch.int32).contiguous()
    keys = _pack_coords_4d(c_i32)
    sorted_keys, sort_perm = torch.sort(keys)
    return (c_i32, sorted_keys, sort_perm.to(torch.int32))


def pure_sparse_submanifold_conv3d(
    feats, coords, shape, weight, bias=None, neighbor_cache=None, dilation=(1, 1, 1)
):
    co, kd, kh, kw, ci = weight.shape
    n = feats.shape[0]
    dev = feats.device
    dev_type = dev.type
    out_dtype = _active_autocast_dtype(dev_type, feats.dtype)

    if n == 0:
        return torch.empty((0, co), device=dev, dtype=out_dtype), neighbor_cache

    if kd == 1 and kh == 1 and kw == 1:
        w = weight.reshape(co, ci).to(device=dev, dtype=out_dtype)
        b = bias.to(device=dev, dtype=out_dtype) if bias is not None else None
        return F.linear(feats.to(out_dtype), w, b).to(out_dtype), neighbor_cache

    if neighbor_cache is None:
        neighbor_cache = _build_spatial_index(coords)

    c_i32, sorted_keys, sort_perm = neighbor_cache
    dd, dh, dw = dilation

    feats_c = feats.to(out_dtype)
    if dev_type == "xpu":
        torch.xpu.empty_cache()
    out = torch.zeros((n, co), device=dev, dtype=out_dtype)
    if bias is not None:
        out.add_(bias.to(device=dev, dtype=out_dtype))

    q_chunk = 65536
    g_chunk = 16384

    for iz in range(kd):
        dz = (iz - kd // 2) * dd
        for iy in range(kh):
            dy = (iy - kh // 2) * dh
            for ix in range(kw):
                dx = (ix - kw // 2) * dw
                w_k = weight[:, iz, iy, ix, :].to(device=dev, dtype=out_dtype)

                if dz == 0 and dy == 0 and dx == 0:
                    for s in range(0, n, g_chunk):
                        e = min(s + g_chunk, n)
                        out[s:e].add_(F.linear(feats_c[s:e], w_k).to(out_dtype))
                else:
                    for s in range(0, n, q_chunk):
                        e = min(s + q_chunk, n)
                        c_sub = c_i32[s:e].to(torch.int64)
                        q_keys = (
                            (c_sub[:, 0] << 45)
                            | ((c_sub[:, 1] + dz + 16384) << 30)
                            | ((c_sub[:, 2] + dy + 16384) << 15)
                            | (c_sub[:, 3] + dx + 16384)
                        )
                        pos = torch.searchsorted(sorted_keys, q_keys).clamp(max=n - 1)
                        hit = sorted_keys[pos] == q_keys
                        if not hit.any():
                            continue
                        local_dst = torch.nonzero(hit, as_tuple=False).squeeze(1)
                        dst_idx = local_dst + s
                        src_idx = sort_perm[pos[local_dst]].to(torch.long)

                        m = dst_idx.numel()
                        for gs in range(0, m, g_chunk):
                            ge = min(gs + g_chunk, m)
                            d_c = dst_idx[gs:ge].to(device=dev, dtype=torch.long)
                            s_c = src_idx[gs:ge].to(device=dev, dtype=torch.long)
                            out.index_add_(0, d_c, F.linear(feats_c[s_c], w_k).to(out_dtype))
                if dev_type == "xpu":
                    torch.xpu.synchronize()

    return out, neighbor_cache


# ---------------------------------------------------------------------------
# 2. Module Shims (flex_gemm, cumesh, nvdiffrast, pure-PyTorch o_voxel._C)
# ---------------------------------------------------------------------------
def install_shims(repo_dir: Path):
    fg = types.ModuleType("flex_gemm")
    fg_ops = types.ModuleType("flex_gemm.ops")
    fg_spconv = types.ModuleType("flex_gemm.ops.spconv")
    fg_gs = types.ModuleType("flex_gemm.ops.grid_sample")

    fg_spconv.sparse_submanifold_conv3d = pure_sparse_submanifold_conv3d
    fg_spconv.set_algorithm = lambda *a, **kw: None
    fg_spconv.set_hashmap_ratio = lambda *a, **kw: None
    fg_gs.grid_sample_3d = lambda *a, **kw: None

    fg_ops.spconv = fg_spconv
    fg_ops.grid_sample = fg_gs
    fg.ops = fg_ops

    sys.modules["flex_gemm"] = fg
    sys.modules["flex_gemm.ops"] = fg_ops
    sys.modules["flex_gemm.ops.spconv"] = fg_spconv
    sys.modules["flex_gemm.ops.grid_sample"] = fg_gs

    for mod in ["cumesh", "nvdiffrast"]:
        sys.modules[mod] = types.ModuleType(mod)

    ov = types.ModuleType("o_voxel")
    ov_c = types.ModuleType("o_voxel._C")
    ov_conv = types.ModuleType("o_voxel.convert")

    _hashmap_store = {}

    def hashmap_insert_3d_idx_as_val_cuda(h_keys, h_vals, coords_4d, *grid_dims):
        packed = _pack_coords_4d(coords_4d.reshape(-1, coords_4d.shape[-1]))
        sorted_keys, sort_perm = torch.sort(packed)
        _hashmap_store[h_keys.data_ptr()] = (sorted_keys, sort_perm)

    def hashmap_insert_3d_cuda(h_keys, h_vals, coords_4d, vals, *grid_dims):
        packed = _pack_coords_4d(coords_4d.reshape(-1, coords_4d.shape[-1]))
        sorted_keys, sort_perm = torch.sort(packed)
        _hashmap_store[h_keys.data_ptr()] = (sorted_keys, vals.reshape(-1)[sort_perm])

    def hashmap_lookup_3d_cuda(h_keys, h_vals, query_4d, *grid_dims):
        sorted_keys, sort_vals = _hashmap_store[h_keys.data_ptr()]
        orig_shape = query_4d.shape[:-1]
        q_flat = query_4d.reshape(-1, query_4d.shape[-1])
        q_packed = _pack_coords_4d(q_flat)
        n = sorted_keys.numel()
        pos = torch.searchsorted(sorted_keys, q_packed).clamp(max=max(n - 1, 0))
        hit = (sorted_keys[pos] == q_packed) if n > 0 else torch.zeros_like(q_packed, dtype=torch.bool)

        out_i32 = torch.full((q_flat.shape[0],), -1, device=query_4d.device, dtype=torch.int32)
        if hit.any():
            out_i32[hit] = sort_vals[pos[hit]].to(torch.int32)

        if h_vals.dtype == torch.uint32:
            out = out_i32.view(torch.uint32)
        elif h_vals.dtype == torch.int32:
            out = out_i32
        else:
            out = out_i32.to(h_vals.dtype)
        return out.reshape(orig_shape)

    ov_c.hashmap_insert_3d_idx_as_val_cuda = hashmap_insert_3d_idx_as_val_cuda
    ov_c.hashmap_insert_3d_cuda = hashmap_insert_3d_cuda
    ov_c.hashmap_lookup_3d_cuda = hashmap_lookup_3d_cuda

    ov._C = ov_c
    ov.convert = ov_conv
    sys.modules["o_voxel"] = ov
    sys.modules["o_voxel._C"] = ov_c
    sys.modules["o_voxel.convert"] = ov_conv

    fdg_path = repo_dir / "o-voxel" / "o_voxel" / "convert" / "flexible_dual_grid.py"
    if not fdg_path.exists():
        raise FileNotFoundError(
            f"Could not find {fdg_path}. Verify --repo_dir points to your cloned TRELLIS.2 repo."
        )
    spec = importlib.util.spec_from_file_location("o_voxel.convert.flexible_dual_grid", str(fdg_path))
    fdg_mod = importlib.util.module_from_spec(spec)
    sys.modules["o_voxel.convert.flexible_dual_grid"] = fdg_mod
    spec.loader.exec_module(fdg_mod)
    ov_conv.flexible_dual_grid_to_mesh = fdg_mod.flexible_dual_grid_to_mesh


# ---------------------------------------------------------------------------
# 3. Chunking & Streaming Offload Helpers
# ---------------------------------------------------------------------------
def cast_safely(net: nn.Module, target_dtype: torch.dtype) -> nn.Module:
    for sub in net.modules():
        if isinstance(sub, (nn.LayerNorm, nn.GroupNorm)):
            sub.float()
        else:
            for p in sub.parameters(recurse=False):
                if p.is_floating_point():
                    p.data = p.data.to(target_dtype)
            for b_name, buf in list(sub.named_buffers(recurse=False)):
                if buf is not None and buf.is_floating_point():
                    setattr(sub, b_name, buf.to(target_dtype))
        if hasattr(sub, "dtype") and isinstance(sub.dtype, torch.dtype):
            sub.dtype = target_dtype
        if hasattr(sub, "use_fp16"):
            sub.use_fp16 = False
    return net


class ChunkedLayerNorm(nn.Module):
    def __init__(self, inner: nn.Module, chunk_size: int = 16384):
        super().__init__()
        self.inner = inner
        self.chunk_size = chunk_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[0]
        if n <= self.chunk_size:
            return self.inner(x)
        out = torch.empty_like(x)
        for s in range(0, n, self.chunk_size):
            e = min(s + self.chunk_size, n)
            out[s:e] = self.inner(x[s:e])
            if x.device.type == "xpu":
                torch.xpu.synchronize()
        return out


class ChunkedMLP(nn.Module):
    def __init__(self, inner: nn.Module, chunk_size: int = 16384):
        super().__init__()
        self.inner = inner
        self.chunk_size = chunk_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[0]
        if n <= self.chunk_size:
            return self.inner(x)
        outs = []
        for s in range(0, n, self.chunk_size):
            outs.append(self.inner(x[s : s + self.chunk_size]))
            if x.device.type == "xpu":
                torch.xpu.synchronize()
        return torch.cat(outs, dim=0)


def chunk_decoder_ops(net: nn.Module, chunk_size: int = 16384):
    for parent in list(net.modules()):
        if isinstance(parent, (ChunkedMLP, ChunkedLayerNorm)):
            continue
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.LayerNorm):
                setattr(parent, name, ChunkedLayerNorm(child, chunk_size=chunk_size))
            elif name == "mlp" and isinstance(child, nn.Sequential):
                setattr(parent, name, ChunkedMLP(child, chunk_size=chunk_size))


def enable_block_offload(net: nn.Module, device: torch.device):
    if device.type == "cpu":
        return
    net.cpu()

    def _pre(mod, _inp):
        mod.to(device)

    def _post(mod, _inp, _out):
        mod.cpu()
        if device.type == "xpu":
            torch.xpu.empty_cache()
        elif device.type == "cuda":
            torch.cuda.empty_cache()

    def _register(mod):
        if isinstance(mod, nn.ModuleList):
            for sub in mod:
                _register(sub)
        else:
            mod.register_forward_pre_hook(_pre)
            mod.register_forward_hook(_post)

    for child in net.children():
        _register(child)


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


# ---------------------------------------------------------------------------
# 4. Geometry Cleanup, Multi-Pass Decimation, Hole Filling & Taubin Smoothing
# ---------------------------------------------------------------------------
def remove_invalid_and_floaters(
    verts: np.ndarray,
    faces: np.ndarray,
    weld_eps: float = 1e-6,
    min_component_ratio: float = 0.001,
    min_faces: int = 50,
    drop_floaters: bool = True,
):
    """Weld near-duplicates, remove degenerate/duplicate triangles, and prune floating shards."""
    verts = np.asarray(verts, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int32)
    if len(verts) == 0 or len(faces) == 0:
        return verts, faces, 0

    finite_v = np.isfinite(verts).all(axis=1)
    valid = (
        finite_v[faces].all(axis=1)
        & (faces[:, 0] != faces[:, 1])
        & (faces[:, 1] != faces[:, 2])
        & (faces[:, 0] != faces[:, 2])
    )
    faces = faces[valid]
    if len(faces) == 0:
        return verts[:0], faces, 0

    if weld_eps > 0.0:
        q = np.round(verts / weld_eps).astype(np.int64)
        _, u_idx, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
        verts = verts[u_idx]
        faces = inv[faces].astype(np.int32)
        nondeg = (
            (faces[:, 0] != faces[:, 1])
            & (faces[:, 1] != faces[:, 2])
            & (faces[:, 0] != faces[:, 2])
        )
        faces = faces[nondeg]

    if len(faces) == 0:
        return verts[:0], faces, 0

    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    areas2 = np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    faces = faces[areas2 > 1e-12]
    if len(faces) == 0:
        return verts[:0], faces, 0

    sorted_f = np.sort(faces, axis=1)
    _, uf_idx = np.unique(sorted_f, axis=0, return_index=True)
    faces = faces[np.sort(uf_idx)]

    used = np.unique(faces)
    remap = np.full(len(verts), -1, dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    verts = verts[used]
    faces = remap[faces]

    removed_comps = 0
    if drop_floaters and len(faces) > min_faces:
        from scipy import sparse
        from scipy.sparse.csgraph import connected_components

        n_v = len(verts)
        rows = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
        cols = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
        adj = sparse.coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_v, n_v))
        n_comp, labels = connected_components(adj, directed=False)
        if n_comp > 1:
            face_comp = labels[faces[:, 0]]
            comp_counts = np.bincount(face_comp, minlength=n_comp)
            thresh = max(min_faces, int(min_component_ratio * comp_counts.max()))
            keep_comp = comp_counts >= thresh
            if not keep_comp.any():
                keep_comp[int(np.argmax(comp_counts))] = True
            removed_comps = int((~keep_comp).sum())
            faces = faces[keep_comp[face_comp]]
            used = np.unique(faces)
            remap = np.full(n_v, -1, dtype=np.int32)
            remap[used] = np.arange(len(used), dtype=np.int32)
            verts = verts[used]
            faces = remap[faces]

    return np.ascontiguousarray(verts, dtype=np.float32), np.ascontiguousarray(faces, dtype=np.int32), removed_comps


def fill_small_holes(verts: np.ndarray, faces: np.ndarray, max_hole_edges: int = 16):
    """Find closed boundary loops up to max_hole_edges and cap them with centroid fans."""
    if max_hole_edges < 3 or len(faces) == 0:
        return verts, faces, 0

    n_v = len(verts)
    he = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]).astype(np.int64)
    enc = he[:, 0] * n_v + he[:, 1]
    rev = he[:, 1] * n_v + he[:, 0]
    enc_sorted = np.sort(enc)
    pos = np.clip(np.searchsorted(enc_sorted, rev), 0, len(enc_sorted) - 1)
    b_edges = he[enc_sorted[pos] != rev]
    if len(b_edges) == 0:
        return verts, faces, 0

    adj = {}
    for u, v in b_edges:
        adj.setdefault(int(u), []).append(int(v))

    visited = set()
    new_verts = []
    new_faces = []
    filled = 0
    next_vid = n_v

    for u0, v0 in b_edges:
        e0 = (int(u0), int(v0))
        if e0 in visited:
            continue
        loop = [e0[0]]
        cur_v = e0[1]
        visited.add(e0)
        closed = False
        while len(loop) <= max_hole_edges:
            loop.append(cur_v)
            if cur_v == loop[0]:
                loop.pop()
                closed = True
                break
            nxt = None
            for cand in adj.get(cur_v, ()):
                if (cur_v, cand) not in visited:
                    nxt = cand
                    break
            if nxt is None:
                break
            visited.add((cur_v, nxt))
            cur_v = nxt

        if closed and 3 <= len(loop) <= max_hole_edges and len(set(loop)) == len(loop):
            if len(loop) == 3:
                a, b, c = loop
                new_faces.append([c, b, a])
            else:
                pts = verts[loop]
                center = pts.mean(axis=0).astype(verts.dtype)
                if not np.isfinite(center).all():
                    continue
                new_verts.append(center)
                c_id = next_vid
                next_vid += 1
                m = len(loop)
                for k in range(m):
                    a = loop[k]
                    b = loop[(k + 1) % m]
                    new_faces.append([b, a, c_id])
            filled += 1

    if new_faces:
        if new_verts:
            verts = np.vstack([verts, np.asarray(new_verts, dtype=verts.dtype)])
        faces = np.vstack([faces, np.asarray(new_faces, dtype=faces.dtype)])
    return np.ascontiguousarray(verts, dtype=np.float32), np.ascontiguousarray(faces, dtype=np.int32), filled


def taubin_smooth(
    verts: np.ndarray,
    faces: np.ndarray,
    iters: int = 3,
    lamb: float = 0.5,
    mu: float = -0.53,
    pin_boundaries: bool = True,
) -> np.ndarray:
    """Volume-preserving Taubin smoothing to remove voxel stair-step aliasing."""
    if iters <= 0 or len(faces) == 0 or len(verts) == 0:
        return verts

    from scipy import sparse

    n_v = len(verts)
    he = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    interior = np.ones(n_v, dtype=bool)

    if pin_boundaries:
        he64 = he.astype(np.int64)
        enc = he64[:, 0] * n_v + he64[:, 1]
        rev = he64[:, 1] * n_v + he64[:, 0]
        enc_sorted = np.sort(enc)
        pos = np.clip(np.searchsorted(enc_sorted, rev), 0, len(enc_sorted) - 1)
        b_edges = he64[enc_sorted[pos] != rev]
        if len(b_edges) > 0:
            interior[b_edges[:, 0]] = False
            interior[b_edges[:, 1]] = False

    rows = np.concatenate([he[:, 0], he[:, 1]])
    cols = np.concatenate([he[:, 1], he[:, 0]])
    adj = sparse.coo_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n_v, n_v)).tocsr()
    adj.sum_duplicates()
    adj.data[:] = 1.0
    deg = np.asarray(adj.sum(axis=1)).ravel()
    inv_deg = np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0).astype(np.float32)

    v = verts.astype(np.float32, copy=True)
    for _ in range(iters):
        for factor in (lamb, mu):
            avg = (adj @ v) * inv_deg[:, None]
            v[interior] = v[interior] + factor * (avg[interior] - v[interior])
    return v


def orient_manifold_faces(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Orient each two-face-manifold-connected patch without changing its shape."""
    from scipy.sparse import coo_matrix, bmat, csr_matrix
    from scipy.sparse.csgraph import connected_components, breadth_first_order

    n_faces, n_verts = len(faces), len(verts)
    if not n_faces:
        return faces, np.zeros(0, dtype=bool)
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    increasing = edges[:, 0] < edges[:, 1]
    keys = np.minimum(edges[:, 0], edges[:, 1]).astype(np.int64) * n_verts + np.maximum(edges[:, 0], edges[:, 1])
    del edges
    order = np.argsort(keys)
    keys = keys[order]
    start = np.concatenate(([0], np.flatnonzero(keys[1:] != keys[:-1]) + 1, [len(keys)]))
    shared = start[:-1][np.diff(start) == 2]
    a, b = order[shared] % n_faces, order[shared + 1] % n_faces
    parity = (increasing[order[shared]] == increasing[order[shared + 1]]).astype(np.int8)
    del keys, increasing, order, start, shared
    # Edge weights store one plus the required relative flip (0 or 1), so
    # sparse graph algorithms retain both kinds of orientation constraints.
    graph = coo_matrix((np.concatenate([parity + 1, parity + 1]),
                        (np.concatenate([a, b]), np.concatenate([b, a]))),
                       shape=(n_faces, n_faces)).tocsr()
    _, labels = connected_components(graph, directed=False)
    seeds = np.unique(labels, return_index=True)[1]
    root_links = csr_matrix((np.ones(len(seeds), dtype=np.int8), (seeds, np.zeros(len(seeds), dtype=np.int32))), shape=(n_faces, 1))
    tree_graph = bmat([[graph, root_links], [root_links.T, csr_matrix((1, 1), dtype=np.int8)]], format='csr')
    _, parent = breadth_first_order(tree_graph, n_faces, directed=False, return_predecessors=True)
    parent[n_faces] = n_faces
    flip = np.zeros(n_faces + 1, dtype=bool)
    flip[:n_faces] = np.asarray(tree_graph[np.arange(n_faces), parent[:n_faces]]).ravel() == 2
    del tree_graph, graph, root_links
    # Prefix XOR along the spanning tree using pointer jumping.
    while np.any(parent != parent[parent]):
        flip ^= flip[parent]
        parent = parent[parent]
    flip ^= flip[parent]
    flip = flip[:n_faces]
    oriented = faces.copy()
    oriented[flip] = oriented[flip][:, [0, 2, 1]]
    # Choose the outward winding of each connected patch by signed volume.
    reference = verts.mean(axis=0)
    volume = np.empty(n_faces, dtype=np.float32)
    for start in range(0, n_faces, 250000):
        tri = verts[oriented[start:start + 250000]]
        volume[start:start + len(tri)] = np.einsum('ij,ij->i', tri[:, 0] - reference, np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]))
    sign = np.bincount(labels, weights=volume)
    reverse = sign[labels] < 0
    oriented[reverse] = oriented[reverse][:, [0, 2, 1]]
    flip ^= reverse
    conflicts_before = int(parity.sum())
    conflicts_after = int(np.count_nonzero((flip[a] ^ flip[b]) != parity))
    log(f'      Manifold-edge winding conflicts: {conflicts_before:,} -> {conflicts_after:,}; nonmanifold junctions preserved')
    return oriented, flip


def compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted smooth vertex normals."""
    vn = np.zeros_like(verts, dtype=np.float32)
    for start in range(0, len(faces), 250000):
        part = faces[start:start + 250000]
        triangles = verts[part]
        fn = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        for column in range(3):
            np.add.at(vn, part[:, column], fn)
    norms = np.linalg.norm(vn, axis=1, keepdims=True)
    vn = np.where(norms > 1e-12, vn / np.maximum(norms, 1e-12), np.array([0.0, 1.0, 0.0], dtype=np.float32))
    return vn.astype(np.float32)


def _fast_simplify_once(verts: np.ndarray, faces: np.ndarray, target_count: int, agg: int = 5):
    import fast_simplification

    # The installed wrapper exposes (*args, **kwargs), so signature inspection
    # silently discarded the requested aggressiveness in the previous exporter.
    kwargs = dict(target_count=int(target_count), agg=float(agg), verbose=False)
    try:
        v_out, f_out = fast_simplification.simplify(
            np.ascontiguousarray(verts, dtype=np.float64),
            np.ascontiguousarray(faces, dtype=np.int32),
            preserve_border=True, **kwargs,
        )
    except TypeError as exc:
        if 'preserve_border' not in str(exc):
            raise
        raise RuntimeError('Upgrade fast-simplification for border-preserving decimation.') from exc
    return np.ascontiguousarray(v_out, dtype=np.float32), np.ascontiguousarray(f_out, dtype=np.int32)


def decimate_mesh_multipass(verts: np.ndarray, faces: np.ndarray, target_faces: int):
    """Multi-pass progressive quadric decimation so massive 3.5M+ meshes cleanly hit target_faces."""
    if target_faces <= 0 or len(faces) <= target_faces:
        return verts, faces

    cur_v, cur_f = verts, faces
    try:
        import fast_simplification  # noqa: F401
        has_fs = True
    except ImportError:
        has_fs = False

    if has_fs:
        t0 = time.time()
        # A single QEM pass preserves the original quadrics. Retain the achieved
        # count if open boundaries prevent meeting the target.
        next_v, next_f = _fast_simplify_once(cur_v, cur_f, target_faces, agg=5)
        if not len(next_f):
            raise RuntimeError('Decimation produced an empty mesh.')
        log(f'      Border-preserving QEM: {len(cur_f):,} -> {len(next_f):,} faces in {time.time()-t0:.1f}s')
        return next_v, next_f

    # Fallback: trimesh quadric decimation
    try:
        import trimesh

        tm = trimesh.Trimesh(vertices=cur_v, faces=cur_f, process=False)
        dec = tm.simplify_quadric_decimation(face_count=target_faces)
        return np.ascontiguousarray(dec.vertices, dtype=np.float32), np.ascontiguousarray(dec.faces, dtype=np.int32)
    except Exception as e:
        log(f"      [WARN] Decimation skipped ({e}); keeping {len(cur_f):,} faces.")
        return cur_v, cur_f


# ---------------------------------------------------------------------------
# 5. Failure-Proof UV Unwrapping: Fast 6-Axis Chart Atlas + Guarded xatlas
# ---------------------------------------------------------------------------
def unwrap_uvs_fast(
    verts: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray,
    tex_size: int = 2048,
    padding_px: int = 4,
):
    """Pure-NumPy/SciPy 6-axis smooth-normal chart UV unwrapper + shelf packing (<1s, zero hangs)."""
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components

    t0 = time.time()
    n_f = len(faces)
    n_v = len(verts)
    if n_f == 0:
        return (
            np.zeros(0, dtype=np.int64),
            np.zeros((0, 3), dtype=np.int32),
            np.zeros((0, 2), dtype=np.float32),
        )

    # Smooth face normals prevent single-triangle jitter fragmentation
    fn = normals[faces[:, 0]] + normals[faces[:, 1]] + normals[faces[:, 2]]
    fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
    fn_unit = np.where(fn_len > 1e-12, fn / np.maximum(fn_len, 1e-12), np.array([0.0, 0.0, 1.0], dtype=np.float32))

    # Dominant cardinal direction 0..5: +X, -X, +Y, -Y, +Z, -Z
    abs_fn = np.abs(fn_unit)
    dom_axis = np.argmax(abs_fn, axis=1)
    dom_sign = np.take_along_axis(fn_unit, dom_axis[:, None], axis=1)[:, 0] < 0
    bucket = (dom_axis * 2 + dom_sign.astype(np.int32)).astype(np.int32)

    # Face-to-face adjacency across strictly 2-face manifold edges
    e01 = np.sort(faces[:, [0, 1]], axis=1)
    e12 = np.sort(faces[:, [1, 2]], axis=1)
    e20 = np.sort(faces[:, [2, 0]], axis=1)
    edges = np.vstack([e01, e12, e20]).astype(np.int64)
    edge_face = np.concatenate([np.arange(n_f), np.arange(n_f), np.arange(n_f)]).astype(np.int32)

    edge_key = edges[:, 0] * n_v + edges[:, 1]
    order = np.argsort(edge_key)
    ek_s = edge_key[order]
    ef_s = edge_face[order]

    same_prev = np.concatenate([[False], ek_s[1:] == ek_s[:-1]])
    same_next = np.concatenate([ek_s[:-1] == ek_s[1:], [False]])
    is_manifold_pair = (~same_prev[:-1]) & (ek_s[:-1] == ek_s[1:]) & (~same_next[1:])

    f_a = ef_s[:-1][is_manifold_pair]
    f_b = ef_s[1:][is_manifold_pair]

    same_b = bucket[f_a] == bucket[f_b]
    cos_ab = np.einsum("ij,ij->i", fn_unit[f_a], fn_unit[f_b])
    keep = same_b & (cos_ab >= 0.5)
    f_a = f_a[keep]
    f_b = f_b[keep]

    adj = sparse.coo_matrix(
        (np.ones(len(f_a) * 2, dtype=np.int8), (np.concatenate([f_a, f_b]), np.concatenate([f_b, f_a]))),
        shape=(n_f, n_f),
    )
    n_charts, chart_ids = connected_components(adj, directed=False)

    u_cols = np.array([1, 1, 0, 0, 0, 0], dtype=np.int32)
    v_cols = np.array([2, 2, 2, 2, 1, 1], dtype=np.int32)

    c_order = np.argsort(chart_ids, kind="mergesort")
    c_sorted = chart_ids[c_order]
    c_starts = np.searchsorted(c_sorted, np.arange(n_charts))

    fu_idx = u_cols[bucket]
    fv_idx = v_cols[bucket]
    f_verts = verts[faces]
    f_idx_arr = np.arange(n_f)[:, None]
    proj_u = f_verts[f_idx_arr, np.arange(3)[None, :], fu_idx[:, None]]
    proj_v = f_verts[f_idx_arr, np.arange(3)[None, :], fv_idx[:, None]]
    neg_mask = (bucket % 2) == 1
    proj_u[neg_mask] = -proj_u[neg_mask]

    pu_s = proj_u[c_order]
    pv_s = proj_v[c_order]
    c_umin = np.minimum.reduceat(pu_s.min(axis=1), c_starts)
    c_umax = np.maximum.reduceat(pu_s.max(axis=1), c_starts)
    c_vmin = np.minimum.reduceat(pv_s.min(axis=1), c_starts)
    c_vmax = np.maximum.reduceat(pv_s.max(axis=1), c_starts)

    cw = np.maximum(c_umax - c_umin, 1e-6)
    ch = np.maximum(c_vmax - c_vmin, 1e-6)
    rot90 = ch > cw
    bw = np.where(rot90, ch, cw)
    bh = np.where(rot90, cw, ch)

    pack_order = np.argsort(-bh)
    bw_p = bw[pack_order]
    bh_p = bh[pack_order]

    pad_uv = float(padding_px) / float(tex_size)
    min_box_uv = 2.0 / float(tex_size)
    if n_charts * (min_box_uv + pad_uv) ** 2 > 0.45:
        pad_uv = max(1.0 / float(tex_size), pad_uv * 0.5)
        min_box_uv = 1.0 / float(tex_size)

    def try_pack(scale: float):
        w_s = np.maximum(bw_p * scale, min_box_uv) + pad_uv
        h_s = np.maximum(bh_p * scale, min_box_uv) + pad_uv
        limit = 1.0 - pad_uv
        if w_s.max() > limit - pad_uv or h_s.max() > limit - pad_uv:
            return False, None, None
        x_pos = np.empty(n_charts, dtype=np.float32)
        y_pos = np.empty(n_charts, dtype=np.float32)
        cx = pad_uv
        cy = pad_uv
        shelf_h = 0.0
        for k in range(n_charts):
            wk = float(w_s[k])
            hk = float(h_s[k])
            if cx + wk > limit:
                cy += shelf_h
                cx = pad_uv
                shelf_h = 0.0
                if cy + hk > limit:
                    return False, None, None
            x_pos[k] = cx
            y_pos[k] = cy
            cx += wk
            if hk > shelf_h:
                shelf_h = hk
        return (cy + shelf_h <= limit), x_pos, y_pos

    total_area = float(np.sum(bw * bh))
    hi = min(0.95 / max(float(bw.max()), float(bh.max())), np.sqrt(0.98 / max(total_area, 1e-9)))
    lo = 0.0
    best_pack = None
    ok_hi, xp, yp = try_pack(hi)
    if ok_hi:
        best_pack = (hi, xp, yp)
    else:
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            ok, xp, yp = try_pack(mid)
            if ok:
                best_pack = (mid, xp, yp)
                lo = mid
            else:
                hi = mid

    if best_pack is None:
        grid_n = int(np.ceil(np.sqrt(n_charts)))
        cell = 1.0 / grid_n
        margin = cell * 0.05
        gx = (np.arange(n_charts) % grid_n) * cell + margin
        gy = (np.arange(n_charts) // grid_n) * cell + margin
        eff = cell - 2.0 * margin
        chart_x = gx.astype(np.float32)
        chart_y = gy.astype(np.float32)
        c_scale = np.minimum(eff / bw, eff / bh).astype(np.float32)
    else:
        scale, x_pos_p, y_pos_p = best_pack
        chart_x = np.empty(n_charts, dtype=np.float32)
        chart_y = np.empty(n_charts, dtype=np.float32)
        chart_x[pack_order] = x_pos_p
        chart_y[pack_order] = y_pos_p
        c_scale = np.minimum(
            np.maximum(bw * scale, min_box_uv) / bw,
            np.maximum(bh * scale, min_box_uv) / bh,
        ).astype(np.float32)

    lu = proj_u - c_umin[chart_ids][:, None]
    lv = proj_v - c_vmin[chart_ids][:, None]
    r_f = rot90[chart_ids]
    fu_local = np.where(r_f[:, None], lv, lu)
    fv_local = np.where(r_f[:, None], lu, lv)

    final_u = chart_x[chart_ids][:, None] + fu_local * c_scale[chart_ids][:, None]
    final_v = chart_y[chart_ids][:, None] + fv_local * c_scale[chart_ids][:, None]

    corner_vid = faces.ravel().astype(np.int64)
    corner_cid = np.repeat(chart_ids.astype(np.int64), 3)
    pair_key = corner_cid * n_v + corner_vid
    _, unique_first, inv = np.unique(pair_key, return_index=True, return_inverse=True)

    vmapping = corner_vid[unique_first]
    uvs = np.clip(
        np.stack([final_u.ravel()[unique_first], final_v.ravel()[unique_first]], axis=1).astype(np.float32),
        0.0,
        1.0,
    )
    indices = inv.reshape(n_f, 3).astype(np.int32)
    used_area = float(np.sum((bw * c_scale) * (bh * c_scale)))
    log(
        f"      Fast 6-axis UV done in {time.time()-t0:.2f}s | Charts: {n_charts:,} "
        f"| UV verts: {len(vmapping):,} | BBox fill: {100.0*used_area:.1f}%"
    )
    return vmapping, indices, uvs


def _run_xatlas_worker(in_npz: str, out_npz: str, pack_res: int, padding: int):
    """Child-process entry point for xatlas so hangs/segfaults can never freeze the main pipeline."""
    import xatlas

    with np.load(in_npz) as data:
        verts = np.ascontiguousarray(data["verts"], dtype=np.float32)
        faces = np.ascontiguousarray(data["faces"], dtype=np.int32)
        normals = np.ascontiguousarray(data["normals"], dtype=np.float32)

    atlas = xatlas.Atlas()
    # Spatially partition complex meshes before charting. Every triangle still
    # points to the same 3D vertices. xatlas packs the resulting charts together.
    centroids = verts[faces].mean(axis=1)
    pending = [np.arange(len(faces), dtype=np.int64)]
    parts = []
    while pending:
        ids = pending.pop()
        if len(ids) <= 18000:
            parts.append(ids)
            continue
        c = centroids[ids]
        axis = int(np.argmax(np.ptp(c, axis=0)))
        order = np.argpartition(c[:, axis], len(ids) // 2)
        middle = len(ids) // 2
        pending.extend([ids[order[:middle]], ids[order[middle:]]])

    source_vertices = []
    for ids in parts:
        used, local_indices = np.unique(faces[ids], return_inverse=True)
        source_vertices.append(used)
        atlas.add_mesh(
            np.ascontiguousarray(verts[used], dtype=np.float32),
            np.ascontiguousarray(local_indices.reshape(-1, 3), dtype=np.uint32),
            np.ascontiguousarray(normals[used], dtype=np.float32),
        )
    log(f'      xatlas charting {len(parts)} spatial partitions')
    chart_opts = xatlas.ChartOptions()
    chart_opts.max_iterations = 1
    pack_opts = xatlas.PackOptions()
    pack_opts.resolution = int(pack_res)
    pack_opts.padding = int(padding)
    pack_opts.bilinear = True
    if hasattr(pack_opts, 'bruteForce'):
        pack_opts.bruteForce = False
    atlas.generate(chart_options=chart_opts, pack_options=pack_opts)
    if atlas.atlas_count != 1:
        raise RuntimeError(f'Expected one texture atlas, got {atlas.atlas_count}.')
    log(f'      xatlas packed {atlas.chart_count:,} charts at {atlas.width} x {atlas.height}')
    vmapping_parts = []
    uvs_parts = []
    indices = np.empty_like(faces)
    offset = 0
    for i, (ids, used) in enumerate(zip(parts, source_vertices)):
        mapping, local_faces, local_uvs = atlas[i]
        vmapping_parts.append(used[mapping])
        indices[ids] = local_faces + offset
        uvs_parts.append(local_uvs)
        offset += len(mapping)
    vmapping = np.concatenate(vmapping_parts)
    uvs = np.concatenate(uvs_parts)
    if not np.array_equal(vmapping[indices], faces):
        raise RuntimeError('UV unwrap unexpectedly changed the source triangle geometry.')

    np.savez(
        out_npz,
        vmapping=np.asarray(vmapping, dtype=np.int64),
        indices=np.asarray(indices, dtype=np.int32),
        uvs=np.clip(np.asarray(uvs, dtype=np.float32), 0.0, 1.0),
    )


def unwrap_uvs_guarded(
    verts: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray,
    tex_size: int,
    padding: int = 4,
    uv_method: str = "auto",
    uv_timeout: int = 120,
):
    """Run UV unwrapping with live heartbeat, timeout watchdog, and automatic fast fallback."""
    if uv_method == "fast":
        return unwrap_uvs_fast(verts, faces, normals, tex_size=tex_size, padding_px=padding)

    # Check xatlas availability
    try:
        import xatlas  # noqa: F401
    except ImportError:
        if uv_method == "xatlas":
            raise RuntimeError("xatlas is not installed. Install with `pip install xatlas` or use --uv_method fast.")
        log("      [WARN] xatlas not installed; using fast 6-axis UV unwrapper.")
        return unwrap_uvs_fast(verts, faces, normals, tex_size=tex_size, padding_px=padding)

    # Pack at <=1024 inside xatlas (4x-8x faster; UVs are normalized [0,1] and bake still runs at full tex_size)
    pack_res = min(int(tex_size), 2048)
    scale_div = max(1, int(tex_size) // pack_res)
    pack_pad = max(2, int(round(padding / scale_div)))

    t0 = time.time()
    log(
        f"      Starting xatlas (CPU) on {len(faces):,} faces (pack_res={pack_res}, pad={pack_pad}, "
        f"timeout={'none' if uv_timeout <= 0 else f'{uv_timeout}s'})..."
    )

    with tempfile.TemporaryDirectory(prefix="trellis2_uv_") as tmp_dir:
        in_npz = str(Path(tmp_dir) / "mesh_in.npz")
        out_npz = str(Path(tmp_dir) / "uv_out.npz")
        np.savez(in_npz, verts=verts, faces=faces, normals=normals)

        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--_uv_worker",
            in_npz,
            out_npz,
            str(pack_res),
            str(pack_pad),
        ]
        proc = subprocess.Popen(cmd)
        last_beat = t0
        timed_out = False

        while True:
            rc = proc.poll()
            now = time.time()
            elapsed = now - t0
            if rc is not None:
                break
            if uv_timeout > 0 and elapsed >= uv_timeout:
                timed_out = True
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                break
            if now - last_beat >= 10.0:
                budget = f"/{uv_timeout}s" if uv_timeout > 0 else ""
                log(f"      ... xatlas still working on CPU ({elapsed:.0f}s{budget} elapsed)")
                last_beat = now
            time.sleep(1.0)

        if not timed_out and rc == 0 and Path(out_npz).exists():
            with np.load(out_npz) as res:
                vmapping = np.asarray(res["vmapping"], dtype=np.int64)
                indices = np.asarray(res["indices"], dtype=np.int32)
                uvs = np.clip(np.asarray(res["uvs"], dtype=np.float32), 0.0, 1.0)
            log(
                f"      xatlas done in {time.time()-t0:.1f}s | UV verts: {len(vmapping):,} | Faces: {len(indices):,}"
            )
            return vmapping, indices, uvs

        reason = f"timed out after {uv_timeout}s" if timed_out else f"exited with code {rc}"
        if uv_method == "xatlas":
            raise RuntimeError(
                f"xatlas {reason} on {len(faces):,} faces. Try --target_faces 60000, --uv_timeout 300, or --uv_method fast."
            )
        log(f"      [WARN] xatlas {reason}; automatically falling back to fast 6-axis UV unwrapper...")
        return unwrap_uvs_fast(verts, faces, normals, tex_size=tex_size, padding_px=padding)


# ---------------------------------------------------------------------------
# 6. Rasterizer (OpenCV C++ + Pure-NumPy Fallback) & Trilinear PBR Baker
# ---------------------------------------------------------------------------
def rasterize_world_positions(verts: np.ndarray, faces: np.ndarray, uvs: np.ndarray, tex_size: int):
    """Rasterize triangle IDs in UV space, then compute barycentric 3D world positions."""
    px_x = uvs[:, 0] * tex_size - 0.5
    px_y = (1.0 - uvs[:, 1]) * tex_size - 0.5
    pts_all = np.stack([px_x, px_y], axis=1).astype(np.float32)

    tri_id_buf = np.zeros((tex_size, tex_size), dtype=np.int32)

    # Enumerate only texel centers inside each triangle's bounding box. Work
    # in bounded batches instead of rounding triangles to whole pixel outlines
    # (cv2.fillConvexPoly can overwrite a neighboring chart's valid texels).
    corners = pts_all[faces]
    low = np.maximum(np.ceil(corners.min(axis=1)).astype(np.int32), 0)
    high = np.minimum(np.floor(corners.max(axis=1)).astype(np.int32), tex_size - 1)
    span = np.maximum(high - low + 1, 0)
    counts = span[:, 0].astype(np.int64) * span[:, 1]
    ends = np.cumsum(counts)
    starts = ends - counts
    flat_ids = tri_id_buf.ravel()
    batch = 500000
    for begin in range(0, int(ends[-1]), batch):
        ids = np.arange(begin, min(begin + batch, int(ends[-1])), dtype=np.int64)
        tids = np.searchsorted(ends, ids, side='right')
        local = ids - starts[tids]
        width = span[tids, 0]
        px = low[tids, 0] + local % width
        py = low[tids, 1] + local // width
        p0, p1, p2 = corners[tids].transpose(1, 0, 2)
        e0 = p1 - p0
        e1 = p2 - p0
        dx = px - p0[:, 0]
        dy = py - p0[:, 1]
        det = e0[:, 0] * e1[:, 1] - e0[:, 1] * e1[:, 0]
        good = np.abs(det) > 1e-10
        safe = np.where(good, det, 1.0)
        w1 = (dx * e1[:, 1] - dy * e1[:, 0]) / safe
        w2 = (e0[:, 0] * dy - e0[:, 1] * dx) / safe
        w0 = 1.0 - w1 - w2
        inside = good & (np.minimum(np.minimum(w0, w1), w2) >= -1e-6)
        pixel = py[inside] * tex_size + px[inside]
        np.maximum.at(flat_ids, pixel, (tids[inside] + 1).astype(np.int32))
    del corners, low, high, span, counts, ends, starts

    ys, xs = np.nonzero(tri_id_buf)
    tids = tri_id_buf[ys, xs] - 1
    valid_mask = tri_id_buf > 0

    n_pix = len(tids)
    world_pos = np.empty((n_pix, 3), dtype=np.float32)

    chunk = 250000
    for s in range(0, n_pix, chunk):
        e = min(s + chunk, n_pix)
        ti = tids[s:e]
        px = xs[s:e].astype(np.float32)
        py = ys[s:e].astype(np.float32)

        fi = faces[ti]
        p0 = pts_all[fi[:, 0]]
        p1 = pts_all[fi[:, 1]]
        p2 = pts_all[fi[:, 2]]

        denom = (p1[:, 1] - p2[:, 1]) * (p0[:, 0] - p2[:, 0]) + (p2[:, 0] - p1[:, 0]) * (p0[:, 1] - p2[:, 1])
        safe = np.abs(denom) > 1e-10
        denom_safe = np.where(safe, denom, 1.0)

        w0 = ((p1[:, 1] - p2[:, 1]) * (px - p2[:, 0]) + (p2[:, 0] - p1[:, 0]) * (py - p2[:, 1])) / denom_safe
        w1 = ((p2[:, 1] - p0[:, 1]) * (px - p2[:, 0]) + (p0[:, 0] - p2[:, 0]) * (py - p2[:, 1])) / denom_safe
        w2 = 1.0 - w0 - w1

        w0 = np.where(safe, np.clip(w0, 0.0, 1.0), 1.0 / 3.0)
        w1 = np.where(safe, np.clip(w1, 0.0, 1.0), 1.0 / 3.0)
        w2 = np.where(safe, np.clip(w2, 0.0, 1.0), 1.0 / 3.0)
        w_sum = np.maximum(w0 + w1 + w2, 1e-8)
        w0 /= w_sum
        w1 /= w_sum
        w2 /= w_sum

        world_pos[s:e] = (
            w0[:, None] * verts[fi[:, 0]]
            + w1[:, None] * verts[fi[:, 1]]
            + w2[:, None] * verts[fi[:, 2]]
        )

    return ys, xs, world_pos, valid_mask


def sample_pbr_volume(
    world_pos: np.ndarray,
    tex_coords_cpu: np.ndarray,
    tex_attrs_cpu: np.ndarray,
    res: int,
) -> np.ndarray:
    """Trilinear interpolation over active PBR voxels, with cKDTree IDW fallback for shifted surfaces."""
    from scipy.spatial import cKDTree

    c_dim = tex_attrs_cpu.shape[1]
    n_p = len(world_pos)
    if n_p == 0 or len(tex_coords_cpu) == 0:
        return np.zeros((n_p, c_dim), dtype=np.float32)

    xyz = tex_coords_cpu[:, 1:] if tex_coords_cpu.shape[1] == 4 else tex_coords_cpu
    xyz_i64 = xyz.astype(np.int64, copy=False)
    keys = _pack_xyz_np(xyz_i64)
    perm = np.argsort(keys)
    sorted_keys = keys[perm]
    sorted_attrs = np.asarray(tex_attrs_cpu, dtype=np.float32)[perm]
    n_s = len(sorted_keys)

    out = np.zeros((n_p, c_dim), dtype=np.float32)
    missed_indices = []

    chunk = 250000
    for s in range(0, n_p, chunk):
        e = min(s + chunk, n_p)
        g = (world_pos[s:e] + 0.5) * res - 0.5
        g0 = np.floor(g).astype(np.int64)
        frac = (g - g0).astype(np.float32)

        num = np.zeros((e - s, c_dim), dtype=np.float32)
        den = np.zeros((e - s, 1), dtype=np.float32)

        for dx in (0, 1):
            wx = (1.0 - frac[:, 0]) if dx == 0 else frac[:, 0]
            qx = (g0[:, 0] + dx + 16384) << 30
            for dy in (0, 1):
                wy = (1.0 - frac[:, 1]) if dy == 0 else frac[:, 1]
                qxy = qx | ((g0[:, 1] + dy + 16384) << 15)
                wxy = wx * wy
                for dz in (0, 1):
                    wz = (1.0 - frac[:, 2]) if dz == 0 else frac[:, 2]
                    w = (wxy * wz)[:, None]
                    qk = qxy | (g0[:, 2] + dz + 16384)
                    pos = np.clip(np.searchsorted(sorted_keys, qk), 0, n_s - 1)
                    hit = sorted_keys[pos] == qk
                    if hit.any():
                        num[hit] += w[hit] * sorted_attrs[pos[hit]]
                        den[hit] += w[hit]

        found = den[:, 0] > 1e-6
        if found.any():
            out[s:e][found] = num[found] / den[found]
        miss_local = np.nonzero(~found)[0]
        if len(miss_local) > 0:
            missed_indices.append(miss_local + s)

    if missed_indices:
        miss_idx = np.concatenate(missed_indices)
        log(f"      Trilinear hit: {100.0 * (n_p - len(miss_idx)) / n_p:.1f}% | cKDTree fallback: {len(miss_idx):,} texels")
        tree = cKDTree(xyz.astype(np.float32))
        q_g = ((world_pos[miss_idx] + 0.5) * res - 0.5).astype(np.float32)
        k_nn = min(4, len(xyz))
        try:
            dists, nn_idx = tree.query(q_g, k=k_nn, workers=-1)
        except TypeError:
            dists, nn_idx = tree.query(q_g, k=k_nn)
        if k_nn == 1:
            out[miss_idx] = tex_attrs_cpu[nn_idx]
        else:
            inv_d = 1.0 / np.maximum(dists.astype(np.float32), 1e-4)
            inv_d /= np.maximum(inv_d.sum(axis=1, keepdims=True), 1e-8)
            out[miss_idx] = np.einsum("nk,nkc->nc", inv_d, np.asarray(tex_attrs_cpu, dtype=np.float32)[nn_idx])
    else:
        log("      Trilinear hit: 100.0%")

    return np.clip(out, 0.0, 1.0)


def pad_uv_gutters(tex: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Nearest-edge UV seam dilation using Euclidean Distance Transform (no black mipmap seams)."""
    from scipy.ndimage import distance_transform_edt

    empty_mask = ~valid_mask
    if not empty_mask.any():
        return tex
    _, indices = distance_transform_edt(empty_mask, return_distances=True, return_indices=True)
    return tex[indices[0], indices[1]]


def build_pbr_material(albedo_img: Image.Image, mr_img: Image.Image, has_transparency: bool):
    import trimesh

    mat_cls = trimesh.visual.material.PBRMaterial
    sig = inspect.signature(mat_cls.__init__)
    params = set(sig.parameters.keys())

    kwargs = {
        "baseColorTexture": albedo_img,
        "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
        "metallicRoughnessTexture": mr_img,
        "metallicFactor": 1.0,
        "roughnessFactor": 1.0,
    }
    if "doubleSided" in params:
        kwargs["doubleSided"] = True
    if has_transparency:
        if "alphaMode" in params:
            kwargs["alphaMode"] = "MASK"
        if "alphaCutoff" in params:
            kwargs["alphaCutoff"] = 0.5
    elif "alphaMode" in params:
        kwargs["alphaMode"] = "OPAQUE"
    return mat_cls(**kwargs)


def sample_vertex_rgb(
    verts_cpu: np.ndarray,
    tex_coords_cpu: np.ndarray,
    tex_rgb_cpu: np.ndarray,
    res: int,
) -> np.ndarray:
    attrs = sample_pbr_volume(verts_cpu, tex_coords_cpu, tex_rgb_cpu, res)
    return (np.clip(attrs[:, :3], 0.0, 1.0) * 255.0).astype(np.uint8)


def export_obj_with_textures(
    obj_path: Path,
    verts: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray,
    uvs: np.ndarray,
    albedo_img: Image.Image,
    mr_img: Image.Image,
):
    """Fallback OBJ+MTL exporter if trimesh GLB export is unavailable."""
    mtl_path = obj_path.with_suffix(".mtl")
    albedo_name = f"{obj_path.stem}_albedo.png"
    mr_name = f"{obj_path.stem}_mr.png"
    albedo_img.save(obj_path.parent / albedo_name)
    mr_img.save(obj_path.parent / mr_name)

    with open(mtl_path, "w", encoding="utf-8") as fm:
        fm.write("newmtl trellis2_pbr\n")
        fm.write("Ka 1.0 1.0 1.0\nKd 1.0 1.0 1.0\nKs 0.0 0.0 0.0\n")
        fm.write(f"map_Kd {albedo_name}\n")

    with open(obj_path, "w", encoding="utf-8") as fo:
        fo.write(f"mtllib {mtl_path.name}\nusemtl trellis2_pbr\n")
        for x, y, z in verts:
            fo.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        for u, v in uvs:
            fo.write(f"vt {u:.6f} {v:.6f}\n")
        for nx, ny, nz in normals:
            fo.write(f"vn {nx:.5f} {ny:.5f} {nz:.5f}\n")
        for a, b, c in faces + 1:
            fo.write(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}\n")


# ---------------------------------------------------------------------------
# 7. Main Master Decoder + Failure-Proof Cleanup / UV / PBR Baking Pipeline
# ---------------------------------------------------------------------------
def main():
    # Fast path for guarded xatlas subprocess worker
    if len(sys.argv) >= 6 and sys.argv[1] == "--_uv_worker":
        _run_xatlas_worker(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
        return

    parser = argparse.ArgumentParser(
        description="TRELLIS.2 Master XPU Decoder + Failure-Proof Cleanup, UV Unwrap & PBR Baker -> GLB"
    )
    parser.add_argument("--latents", required=True, help="Path to output_latents.pt")
    parser.add_argument("--repo_dir", default=str(Path(__file__).resolve().parent / "TRELLIS.2"), help="Path to cloned TRELLIS.2 repo")
    parser.add_argument("--out", required=True, help="Output .glb path")
    parser.add_argument(
        "--resolution",
        type=int,
        default=512,
        choices=[256, 512],
        help="Native resolution of the 4-stage C2S FlexiDualGridVaeDecoder is 512",
    )
    parser.add_argument("--device", choices=["auto", "xpu", "cpu"], default="auto")
    parser.add_argument("--offline", action="store_true", help="Force HF_HUB_OFFLINE=1 (skip remote version checks)")
    parser.add_argument("--hf_token", default=os.environ.get("HF_TOKEN", None))

    # Post-processing & PBR bake options
    parser.add_argument("--no_pbr", action="store_true", help="Skip PBR processing and export raw vertex colors")
    parser.add_argument("--material_mode", choices=["auto", "vertex", "atlas"], default="auto", help="auto uses dense vertex PBR when target_faces=0 and a conventional UV atlas when a face budget is requested")
    parser.add_argument(
        "--target_faces",
        type=int,
        default=0,
        help="Target triangle budget (0 = preserve all triangles after initial cleanup)",
    )
    parser.add_argument("--tex_size", type=int, default=4096, choices=[512, 1024, 2048, 4096], help="Baked PBR texture size")
    parser.add_argument(
        "--uv_method",
        choices=["auto", "fast", "xatlas"],
        default="xatlas",
        help="auto = guarded xatlas with timeout + automatic fast fallback; fast = instant 6-axis chart atlas (<1s); xatlas = force xatlas",
    )
    parser.add_argument(
        "--uv_timeout",
        type=int,
        default=600,
        help="Max seconds to wait for xatlas before falling back to fast UV in auto mode (0 = unlimited)",
    )
    parser.add_argument("--uv_padding", type=int, default=8, help="Chart padding in baked texels")
    parser.add_argument("--pre_smooth", type=int, default=0, help="Optional Taubin smooth iters before decimation")
    parser.add_argument("--smooth_iters", type=int, default=0, help="Optional Taubin smooth iters after decimation")
    parser.add_argument("--max_hole_edges", type=int, default=0, help="Fill closed pinhole loops before decimation (0 = off)")
    parser.add_argument("--min_component_ratio", type=float, default=0.001, help="Drop floating shards smaller than this ratio of largest shell")
    parser.add_argument("--min_faces", type=int, default=50, help="Minimum face count for disconnected sub-parts")
    parser.add_argument("--keep_floaters", action="store_true", help="Keep small disconnected components (default)")
    parser.add_argument("--drop_floaters", action="store_true", help="Explicitly remove components below the face count threshold")
    parser.add_argument("--alpha_mode", choices=["opaque", "mask"], default="opaque", help="Opaque by default, matching the original TRELLIS.2 export")
    parser.add_argument("--skip_winding_repair", action="store_true", help="Keep the decoded face winding unchanged")
    parser.add_argument(
        "--cache_raw",
        default="",
        help="Path to save/reuse raw decoded mesh + PBR voxels (pass empty string '' to disable)",
    )
    parser.add_argument("--force_decode", action="store_true", help="Ignore existing --cache_raw and re-decode from latents")
    parser.add_argument("--force_cache", action="store_true", help="Always reuse --cache_raw even if --latents is newer")
    parser.add_argument("--save_textures", action="store_true", help="Also write albedo and metallic-roughness PNG files beside the GLB")
    args = parser.parse_args()

    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"

    # Upfront dependency check
    if not args.no_pbr:
        missing = []
        for mod, pip_name in [("scipy", "scipy")]:
            try:
                __import__(mod)
            except ImportError:
                missing.append(pip_name)
        if missing:
            log(f"[ERROR] Missing required packages: {', '.join(missing)}")
            log(f"        Install with: pip install {' '.join(missing)}")
            sys.exit(1)

    latents_path = Path(args.latents)
    cache_path = Path(args.cache_raw) if args.cache_raw else None

    # Decide whether to reuse cache_raw safely (guard against stale cache when latents were regenerated)
    use_cache = False
    if cache_path and cache_path.exists() and not args.force_decode:
        if args.force_cache or not latents_path.exists():
            use_cache = True
        else:
            if cache_path.stat().st_mtime + 1.0 >= latents_path.stat().st_mtime:
                use_cache = True
            else:
                log(
                    f"[Note] {latents_path.name} is newer than {cache_path.name}; "
                    f"re-decoding fresh latents (pass --force_cache to override)."
                )

    t_total = time.time()

    if use_cache:
        log(f"[1-2/4] Reusing cached raw decode -> {cache_path} ({fmt_mem()})")
        raw = torch.load(cache_path, map_location="cpu", weights_only=True)
        verts_raw = raw["verts"].float().numpy()
        faces_raw = raw["faces"].int().numpy()
        tex_coords_raw = raw["tex_coords"].numpy()
        tex_attrs_raw = raw["tex_attrs"].float().numpy()
        decode_res = int(raw["res"])
        del raw
        gc.collect()
        log(
            f"        Cached: Verts={len(verts_raw):,} | Faces={len(faces_raw):,} "
            f"| PBR voxels={len(tex_coords_raw):,} | Channels={tex_attrs_raw.shape[1]} | Grid res={decode_res}"
        )
    else:
        if not latents_path.exists():
            nearby = sorted(p.name for p in Path(".").glob("*.pt"))
            log(f"[ERROR] Latents file not found: {latents_path}")
            if nearby:
                log(f"        .pt files in current directory: {', '.join(nearby)}")
            sys.exit(1)

        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        repo_dir = Path(args.repo_dir)
        install_shims(repo_dir)
        sys.path.insert(0, str(repo_dir))

        import trellis2.models as t2_models
        import trellis2.modules.sparse as sp

        if args.device == "cpu":
            device = torch.device("cpu")
            log("Device: CPU")
        elif hasattr(torch, "xpu") and torch.xpu.is_available():
            device = torch.device("xpu")
            log(f"Device: {torch.xpu.get_device_name(0)} (BF16 XMX + Streaming Conv + Block Offload)")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
            log(f"Device: {torch.cuda.get_device_name(0)}")
        else:
            device = torch.device("cpu")
            log("Warning: XPU/CUDA not found, falling back to CPU.")

        dtype = torch.bfloat16

        pipe_json = hf_hub_download("microsoft/TRELLIS.2-4B", "pipeline.json", token=args.hf_token)
        with open(pipe_json, "r") as f:
            pipe_cfg = json.load(f)
        pipe_args = pipe_cfg["args"]

        def resolve_hf(model_key: str):
            rel = pipe_args["models"][model_key]
            if rel.startswith("ckpts/"):
                repo, path = "microsoft/TRELLIS.2-4B", rel
            else:
                parts = rel.split("/")
                repo, path = "/".join(parts[:2]), "/".join(parts[2:])
            return (
                hf_hub_download(repo, f"{path}.json", token=args.hf_token),
                hf_hub_download(repo, f"{path}.safetensors", token=args.hf_token),
            )

        s_mean = torch.tensor(pipe_args["shape_slat_normalization"]["mean"], dtype=torch.float32)
        s_std = torch.tensor(pipe_args["shape_slat_normalization"]["std"], dtype=torch.float32)
        t_mean = torch.tensor(pipe_args["tex_slat_normalization"]["mean"], dtype=torch.float32)
        t_std = torch.tensor(pipe_args["tex_slat_normalization"]["std"], dtype=torch.float32)

        bundle = torch.load(latents_path, map_location="cpu", weights_only=True)
        coords_32_cpu = bundle["coords_32"].to(dtype=torch.int32)
        shape_feats_cpu = (bundle["shape_slat"].float() * s_std + s_mean).to(dtype=dtype)
        tex_feats_cpu = (bundle["tex_slat"].float() * t_std + t_mean).to(dtype=dtype)
        log(f"Loaded latents: {len(coords_32_cpu):,} sparse 32^3 tokens | {fmt_mem()}")

        # Stage A: Shape SLAT Decoder
        def run_shape_stage(run_dev: torch.device):
            reset_peak(run_dev)
            t0 = time.time()
            s_cfg_p, s_w_p = resolve_hf("shape_slat_decoder")
            with open(s_cfg_p, "r") as f:
                s_cfg = json.load(f)

            native_res = 32 * (2 ** len(s_cfg["args"].get("up_block_type", [])))
            decode_res_local = args.resolution
            if decode_res_local != native_res:
                log(
                    f"      [Note] shape_slat_decoder has {len(s_cfg['args'].get('up_block_type', []))} "
                    f"C2S upsampling stages (native grid={native_res}); overriding --resolution={decode_res_local} -> {native_res}."
                )
                decode_res_local = native_res

            shape_dec = getattr(t2_models, s_cfg["name"])(**s_cfg["args"])
            s_sd = load_file(s_w_p)
            shape_dec.load_state_dict(s_sd, strict=False)
            del s_sd
            cast_safely(shape_dec, dtype)
            chunk_decoder_ops(shape_dec, chunk_size=16384)
            shape_dec.set_resolution(decode_res_local)
            shape_dec.low_vram = False
            shape_dec.eval()
            gc.collect()
            enable_block_offload(shape_dec, run_dev)

            log(f"\n[1/4] Decoding Shape SLAT on {run_dev.type.upper()} at resolution={decode_res_local}...")
            with torch.inference_mode(), torch.amp.autocast(device_type=run_dev.type, dtype=dtype):
                shape_sp = sp.SparseTensor(
                    feats=shape_feats_cpu.to(run_dev),
                    coords=coords_32_cpu.to(run_dev),
                )
                meshes, subs = shape_dec(shape_sp, return_subs=True)

            mesh0 = meshes[0]
            v_cpu = mesh0.vertices.detach().float().cpu()
            f_cpu = mesh0.faces.detach().long().cpu()
            s_cpu = [s.cpu() if hasattr(s, "cpu") else s for s in subs]
            log(
                f"      Shape decoded in {time.time()-t0:.1f}s | {fmt_mem(run_dev)} "
                f"| Verts: {len(v_cpu):,} | Faces: {len(f_cpu):,} | Grid res: {decode_res_local}"
            )
            del shape_dec, shape_sp, meshes, subs
            flush_mem(run_dev)
            return v_cpu, f_cpu, s_cpu, decode_res_local

        try:
            verts_cpu_t, faces_cpu_t, subs_cpu, decode_res = run_shape_stage(device)
        except RuntimeError as e:
            if device.type != "cpu" and ("OUT_OF_DEVICE_MEMORY" in str(e) or "out of memory" in str(e).lower()):
                log("      XPU OOM during Shape decode. Retrying cleanly on CPU...")
                flush_mem(device)
                verts_cpu_t, faces_cpu_t, subs_cpu, decode_res = run_shape_stage(torch.device("cpu"))
            else:
                raise

        # Stage B: Texture SLAT Decoder
        def run_tex_stage(run_dev: torch.device):
            reset_peak(run_dev)
            t0 = time.time()
            t_cfg_p, t_w_p = resolve_hf("tex_slat_decoder")
            with open(t_cfg_p, "r") as f:
                t_cfg = json.load(f)

            tex_dec = getattr(t2_models, t_cfg["name"])(**t_cfg["args"])
            t_sd = load_file(t_w_p)
            tex_dec.load_state_dict(t_sd, strict=False)
            del t_sd
            cast_safely(tex_dec, dtype)
            chunk_decoder_ops(tex_dec, chunk_size=16384)
            tex_dec.eval()
            gc.collect()
            enable_block_offload(tex_dec, run_dev)

            subs_dev = [s.to(run_dev) if hasattr(s, "to") else s for s in subs_cpu]
            log(f"\n[2/4] Decoding Texture SLAT on {run_dev.type.upper()}...")
            with torch.inference_mode(), torch.amp.autocast(device_type=run_dev.type, dtype=dtype):
                tex_sp = sp.SparseTensor(
                    feats=tex_feats_cpu.to(run_dev),
                    coords=coords_32_cpu.to(run_dev),
                )
                tex_voxels = tex_dec(tex_sp, guide_subs=subs_dev) * 0.5 + 0.5

            tc_cpu = tex_voxels.coords.detach().cpu()
            ta_cpu = tex_voxels.feats.detach().float().cpu()
            log(
                f"      Texture decoded in {time.time()-t0:.1f}s | {fmt_mem(run_dev)} "
                f"| PBR voxels: {len(tc_cpu):,} | Channels: {ta_cpu.shape[1]}"
            )
            del tex_dec, tex_sp, tex_voxels, subs_dev
            flush_mem(run_dev)
            return tc_cpu, ta_cpu

        try:
            tex_coords_cpu_t, tex_attrs_cpu_t = run_tex_stage(device)
        except RuntimeError as e:
            if device.type != "cpu" and ("OUT_OF_DEVICE_MEMORY" in str(e) or "out of memory" in str(e).lower()):
                log("      XPU OOM during Texture decode. Retrying cleanly on CPU...")
                flush_mem(device)
                tex_coords_cpu_t, tex_attrs_cpu_t = run_tex_stage(torch.device("cpu"))
            else:
                raise

        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "verts": verts_cpu_t.float(),
                    "faces": faces_cpu_t.int(),
                    "tex_coords": tex_coords_cpu_t.to(torch.int16),
                    "tex_attrs": tex_attrs_cpu_t.to(torch.float16),
                    "res": decode_res,
                },
                cache_path,
            )
            log(f"      Saved raw decode cache -> {cache_path}")

        verts_raw = verts_cpu_t.numpy()
        faces_raw = faces_cpu_t.numpy().astype(np.int32)
        tex_coords_raw = tex_coords_cpu_t.numpy()
        tex_attrs_raw = tex_attrs_cpu_t.numpy()
        del verts_cpu_t, faces_cpu_t, subs_cpu, tex_coords_cpu_t, tex_attrs_cpu_t
        gc.collect()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # Optional Legacy Vertex-Color Export
    # -----------------------------------------------------------------------
    if args.no_pbr:
        v_colors = sample_vertex_rgb(verts_raw, tex_coords_raw, tex_attrs_raw[:, :3], decode_res)
        try:
            import trimesh

            tm = trimesh.Trimesh(vertices=verts_raw, faces=faces_raw, vertex_colors=v_colors, process=False)
            tm.export(str(out_path))
            log(f"\nExported raw vertex-colored mesh -> {out_path}")
        except ImportError:
            obj_path = out_path.with_suffix(".obj")
            with open(obj_path, "w") as f:
                for (x, y, z), (r, g, b) in zip(verts_raw, v_colors / 255.0):
                    f.write(f"v {x:.6f} {y:.6f} {z:.6f} {r:.4f} {g:.4f} {b:.4f}\n")
                for a, b, c in faces_raw + 1:
                    f.write(f"f {a} {b} {c}\n")
            log(f"\ntrimesh not installed; exported colored OBJ -> {obj_path}")
        return

    # -----------------------------------------------------------------------
    # Stage [3/4]: Clean, Smooth, Multi-Pass Decimate & Fill Pinholes
    # -----------------------------------------------------------------------
    t_pp = time.time()
    log(f"\n[3/4] Cleaning, smoothing & decimating mesh (target={args.target_faces:,} faces)...")
    verts_c, faces_c, n_rm = remove_invalid_and_floaters(
        verts_raw,
        faces_raw,
        weld_eps=1e-6,
        min_component_ratio=args.min_component_ratio,
        min_faces=args.min_faces,
        drop_floaters=args.drop_floaters and not args.keep_floaters,
    )
    del verts_raw, faces_raw
    gc.collect()
    log(f"      Cleaned: {len(verts_c):,} verts | {len(faces_c):,} faces (dropped {n_rm} floating shards)")

    if args.pre_smooth > 0:
        verts_c = taubin_smooth(verts_c, faces_c, iters=args.pre_smooth, lamb=0.5, mu=-0.53)
        log(f"      Pre-decimation Taubin smoothing: {args.pre_smooth} iters")

    if args.max_hole_edges >= 3:
        verts_c, faces_c, n_filled = fill_small_holes(verts_c, faces_c, max_hole_edges=args.max_hole_edges)
        verts_c, faces_c, _ = remove_invalid_and_floaters(verts_c, faces_c, weld_eps=0.0, drop_floaters=False)
        log(f"      Filled small pinholes (<= {args.max_hole_edges} edges): {n_filled} loops patched -> {len(faces_c):,} faces")


    if args.target_faces > 0 and len(faces_c) > args.target_faces:
        before_f = len(faces_c)
        verts_c, faces_c = decimate_mesh_multipass(verts_c, faces_c, args.target_faces)
        verts_c, faces_c, n_rm2 = remove_invalid_and_floaters(
            verts_c,
            faces_c,
            weld_eps=0.0,
            min_component_ratio=args.min_component_ratio,
            min_faces=min(args.min_faces, 20),
            drop_floaters=args.drop_floaters and not args.keep_floaters,
        )
        log(f"      Final decimated: {before_f:,} -> {len(faces_c):,} faces (dropped {n_rm2} residual shards)")


    if args.smooth_iters > 0:
        verts_c = taubin_smooth(verts_c, faces_c, iters=args.smooth_iters, lamb=0.5, mu=-0.53)
        log(f"      Post-decimation Taubin smoothing: {args.smooth_iters} iters")

    if not args.skip_winding_repair:
        faces_c, _ = orient_manifold_faces(verts_c, faces_c)
    normals_c = compute_vertex_normals(verts_c, faces_c)
    log(f"      Geometry prep done in {time.time()-t_pp:.1f}s | {fmt_mem()}")

    # -----------------------------------------------------------------------
    # Stage [4/4]: Dense PBR master or conventional UV texture export.
    # -----------------------------------------------------------------------
    if args.material_mode == "vertex" or (args.material_mode == "auto" and args.target_faces == 0):
        from dense_pbr_glb import export_dense_pbr

        log("\n[4/4] Sampling six-channel PBR at the full-density mesh vertices...")
        material_attrs = sample_pbr_volume(verts_c, tex_coords_raw, tex_attrs_raw, decode_res)
        export_dense_pbr(out_path, verts_c, faces_c, normals_c, material_attrs, alpha_mode=args.alpha_mode)
        log(f"\nExported dense PBR GLB -> {out_path} | Faces: {len(faces_c):,} | Total time: {time.time()-t_total:.1f}s")
        return

    log(f"\n[4/4] UV unwrapping ({args.uv_method}) & baking {args.tex_size}x{args.tex_size} PBR textures (CPU stage)...")
    vmapping, faces_uv, uvs = unwrap_uvs_guarded(
        verts_c,
        faces_c,
        normals_c,
        tex_size=args.tex_size,
        padding=args.uv_padding,
        uv_method=args.uv_method,
        uv_timeout=args.uv_timeout,
    )
    verts_uv = verts_c[vmapping]
    normals_uv = normals_c[vmapping]
    del verts_c, faces_c, normals_c
    gc.collect()

    t_bk = time.time()
    ys, xs, world_pos, valid_mask = rasterize_world_positions(verts_uv, faces_uv, uvs, args.tex_size)
    coverage = 100.0 * valid_mask.mean()
    log(f"      Rasterized {len(world_pos):,} texels ({coverage:.1f}% atlas coverage) in {time.time()-t_bk:.1f}s")

    t_smp = time.time()
    attrs = sample_pbr_volume(world_pos, tex_coords_raw, tex_attrs_raw, decode_res)
    log(f"      Sampled PBR volume in {time.time()-t_smp:.1f}s")
    c_dim = attrs.shape[1]

    t_pad = time.time()
    from scipy.ndimage import distance_transform_edt

    if not valid_mask.any():
        raise RuntimeError('UV bake produced no covered texels.')
    gutter = distance_transform_edt(~valid_mask, return_distances=False, return_indices=True)
    pixels = np.zeros((args.tex_size, args.tex_size, 6), dtype=np.uint8)
    pixels[..., 3] = 0
    pixels[..., 4] = 178
    pixels[..., 5] = 255
    pixels[ys, xs, :min(c_dim, 6)] = np.rint(np.clip(attrs[:, :6], 0.0, 1.0) * 255).astype(np.uint8)
    filled = pixels[gutter[0], gutter[1]]
    del gutter, pixels, attrs, ys, xs, world_pos, valid_mask
    has_transparency = args.alpha_mode == "mask" and c_dim >= 6
    albedo_img = Image.fromarray(filled[..., [0, 1, 2, 5]] if has_transparency else filled[..., :3])
    mr_u8 = np.full((*filled.shape[:2], 3), 255, dtype=np.uint8)
    mr_u8[..., 1] = filled[..., 4]
    mr_u8[..., 2] = filled[..., 3]
    mr_img = Image.fromarray(mr_u8)
    del filled, mr_u8
    log(f"      Padded UV gutters & packed PBR maps in {time.time()-t_pad:.1f}s")

    if args.save_textures:
        albedo_p = out_path.with_name(f"{out_path.stem}_albedo.png")
        mr_p = out_path.with_name(f"{out_path.stem}_mr.png")
        albedo_img.save(albedo_p)
        mr_img.save(mr_p)
        log(f"      Saved textures -> {albedo_p}, {mr_p}")

    try:
        import trimesh

        material = build_pbr_material(albedo_img, mr_img, has_transparency)
        visuals = trimesh.visual.TextureVisuals(uv=uvs, material=material)
        tm = trimesh.Trimesh(
            vertices=verts_uv,
            faces=faces_uv,
            vertex_normals=normals_uv,
            visual=visuals,
            process=False,
        )
        tm.export(str(out_path))
        log(
            f"\nExported game-ready PBR GLB -> {out_path} "
            f"| Faces: {len(faces_uv):,} | Tex: {args.tex_size}px | Total time: {time.time()-t_total:.1f}s"
        )
        if has_transparency:
            log("      Alpha mask mode enabled (transparent texels detected).")
    except Exception as e:
        obj_path = out_path.with_suffix(".obj")
        log(f"\n[WARN] GLB export failed ({e}); writing fallback OBJ+MTL+PNG -> {obj_path}")
        export_obj_with_textures(obj_path, verts_uv, faces_uv, normals_uv, uvs, albedo_img, mr_img)
        log(f"Exported fallback textured OBJ -> {obj_path} | Total time: {time.time()-t_total:.1f}s")


if __name__ == "__main__":
    main()
