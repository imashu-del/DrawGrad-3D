"""Intel XPU sparse VAE decoding with exact local convolution halos.

CPU keeps each complete sparse feature field. Each GPU block receives a spatial
core plus the input neighborhood it actually reads, and only core outputs are
retained. This bounds GPU activation size without downsampling native geometry.
Shape subdivision masks are saved and reused for the corresponding texture blocks.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parent.parent
HERE = ROOT / 'highres'
sys.path.insert(0, str(ROOT))
os.environ.setdefault('HF_HUB_OFFLINE', '1')
import decode_trellis2_master as master
from refine_1024_xpu import atomic_save, load_cpu, sha256

REPO = 'microsoft/TRELLIS.2-4B'
REVISION = 'af44b45f2e35a493886929c6d786e563ec68364d'


def resolve(filename):
    return Path(hf_hub_download(REPO, filename, revision=REVISION, local_files_only=True))


def load_decoder(stage):
    import trellis2.models as models
    stem = 'ckpts/shape_dec_next_dc_f16c32_fp16' if stage == 'shape' else 'ckpts/tex_dec_next_dc_f16c32_fp16'
    cfg = json.loads(resolve(stem+'.json').read_text())
    net = getattr(models, cfg['name'])(**cfg['args'])
    params = {name for name, _ in net.named_parameters()}
    state = load_file(str(resolve(stem+'.safetensors')))
    missing = net.load_state_dict(state, strict=False, assign=True)
    if (set(missing.missing_keys)&params) or missing.unexpected_keys:
        raise RuntimeError(f'Decoder state mismatch: {missing}')
    del state
    master.cast_safely(net, torch.bfloat16)
    master.chunk_decoder_ops(net, chunk_size=8192)
    net.eval()
    gc.collect()
    return net


def keys(coords):
    c = np.asarray(coords[:, -3:], dtype=np.int64)
    return (c[:, 0] << 22) | (c[:, 1] << 11) | c[:, 2]


def partition_boxes(coords, budget):
    """Axis aligned, non-overlapping core boxes, split until each fits budget."""
    xyz = coords[:, 1:].numpy()
    low = xyz.min(axis=0)
    high = xyz.max(axis=0) + 1
    pending = [(low, high)]
    boxes = []
    while pending:
        lo, hi = pending.pop()
        mask = ((xyz >= lo) & (xyz < hi)).all(axis=1)
        n = int(mask.sum())
        if n == 0:
            continue
        if n <= budget:
            boxes.append((lo, hi, n))
            continue
        axis = int(np.argmax(hi-lo))
        if hi[axis]-lo[axis] < 2:
            raise RuntimeError('Too many tokens inside a single sparse cell')
        mid = int((lo[axis]+hi[axis])//2)
        left_hi = hi.copy(); left_hi[axis] = mid
        right_lo = lo.copy(); right_lo[axis] = mid
        pending.append((right_lo, hi))
        pending.append((lo, left_hi))
    return boxes


def storage(shape, dtype, scratch):
    elements = int(np.prod(shape, dtype=np.int64))
    element_size = torch.empty((), dtype=dtype).element_size()
    if scratch is None or elements * element_size < 128 * 1024 * 1024:
        return torch.empty(shape, dtype=dtype)
    scratch.mkdir(parents=True, exist_ok=True)
    path = scratch / f'field_{uuid.uuid4().hex}.bin'
    return torch.from_file(str(path), shared=True, size=elements, dtype=dtype).reshape(shape)


def run_local_block(block, coords, feats, device, sp, upsample, guide, budget, scratch=None):
    xyz = coords[:, 1:].numpy()
    boxes = partition_boxes(coords, budget)
    halo = 2 if upsample else 1
    subdivision = torch.empty((len(coords), 8), dtype=torch.bool) if upsample and guide is None else None
    result_same = storage(feats.shape, feats.dtype, scratch) if not upsample else None
    # Preallocate an upper bound directly in a disk-backed buffer. This avoids
    # retaining a list of large tensors followed by a second concatenation copy.
    if upsample:
        capacity = len(coords)*8 if guide is None else int(guide.sum())
        new_coords = storage((capacity,4), coords.dtype, scratch)
        new_feats = storage((capacity,block.out_channels), feats.dtype, scratch)
        cursor = 0
    block.to(device)
    for lo, hi, _ in boxes:
        margin = ((xyz >= lo-halo) & (xyz < hi+halo)).all(axis=1)
        indices = np.flatnonzero(margin)
        local_core = ((xyz[indices] >= lo) & (xyz[indices] < hi)).all(axis=1)
        input_coords = coords[indices].to(device)
        tensor = sp.SparseTensor(feats=feats[indices].to(device), coords=input_coords)
        if upsample:
            if guide is None:
                output, sub = block(tensor)
                subdivision[indices[local_core]] = (sub.feats[torch.from_numpy(local_core).to(device)] > 0).cpu()
            else:
                local_guide = sp.SparseTensor(feats=guide[indices].to(device), coords=input_coords)
                output = block(tensor, subdiv=local_guide)
                del local_guide
            output_coords = output.coords.cpu()
            output_parent = output_coords[:, 1:].numpy() // 2
            keep = ((output_parent >= lo) & (output_parent < hi)).all(axis=1)
            n = int(keep.sum())
            new_coords[cursor:cursor+n] = output_coords[keep]
            new_feats[cursor:cursor+n] = output.feats[torch.from_numpy(keep).to(device)].cpu()
            cursor += n
        else:
            output = block(tensor)
            if not torch.equal(output.coords, input_coords):
                raise RuntimeError('Submanifold convolution changed the coordinates')
            result_same[indices[local_core]] = output.feats[torch.from_numpy(local_core).to(device)].cpu()
        del tensor, output, input_coords
        if upsample and guide is None:
            del sub
        master.flush_mem(device)
    block.cpu()
    if not upsample:
        return coords, result_same, None, len(boxes)
    if not cursor:
        raise RuntimeError('Upsampling produced an empty sparse field')
    new_coords = new_coords[:cursor]
    new_feats = new_feats[:cursor]
    order = np.argsort(keys(new_coords.numpy()))
    sorted_coords = storage((cursor,4), new_coords.dtype, scratch)
    sorted_feats = storage((cursor,new_feats.shape[1]), new_feats.dtype, scratch)
    for start in range(0,cursor,100000):
        inds = order[start:start+100000]
        sorted_coords[start:start+len(inds)] = new_coords[inds]
        sorted_feats[start:start+len(inds)] = new_feats[inds]
    check=keys(sorted_coords.numpy())
    if np.any(check[1:] <= check[:-1]):
        raise RuntimeError('Tiled upsampling produced duplicate cells')
    return sorted_coords, sorted_feats, subdivision, len(boxes)


def pointwise(layer, feats, coords, device, sp, normalize=False, chunk=250000):
    layer.to(device)
    # All spatial cells can be processed independently for a sparse linear layer.
    out = []
    for s in range(0, len(feats), chunk):
        values = feats[s:s+chunk].to(device)
        if normalize:
            values = F.layer_norm(values, values.shape[-1:])
        # SparseLinear is a Linear subclass: directly use its trained tensors.
        out.append(F.linear(values, layer.weight, layer.bias).cpu())
    layer.cpu()
    return torch.cat(out, dim=0)


def decode(args):
    directory = args.run_dir.resolve()
    bundle_file = directory/f'shape_{args.resolution}.pt' if args.stage == 'shape' else directory/f'latents_{args.resolution}.pt'
    bundle = load_cpu(bundle_file)
    resolution = int(bundle['resolution'])
    if resolution not in (512, 1024, 1536):
        raise ValueError(f'Unsupported bundle resolution: {resolution}')
    config = json.loads(resolve('pipeline.json').read_text())['args']
    stage = args.stage
    norm = config['shape_slat_normalization' if stage == 'shape' else 'tex_slat_normalization']
    latent = bundle['shape_slat' if stage == 'shape' else 'tex_slat'].float()
    coords = bundle.get('coords', bundle.get('coords_32')).to(torch.int32).contiguous()
    assert coords.shape[1] == 4 and len(coords) == len(latent)
    assert coords[:, 0].max() == 0 and coords[:, 1:].min() >= 0 and coords[:, 1:].max() < resolution//16
    feats = (latent * torch.tensor(norm['std']) + torch.tensor(norm['mean'])).to(torch.bfloat16)
    del bundle, latent
    device = torch.device('xpu')
    if not torch.xpu.is_available():
        raise RuntimeError('Intel XPU is required')
    upstream = Path(os.environ.get('DRAWGRAD_UPSTREAM_DIR', ROOT/'TRELLIS.2'))
    master.install_shims(upstream)
    sys.path.insert(0, str(upstream))
    import trellis2.modules.sparse as sp
    torch.set_num_threads(4)
    torch.xpu.reset_peak_memory_stats()
    t0 = time.time()
    net = load_decoder(stage)
    master.log(f'VAE {stage} decode: {resolution}³ from {len(coords):,} latent tokens')
    checkpoint = directory/f'{stage}_vae_progress.pt'
    identity = sha256(bundle_file)
    stage_from = block_from = 0
    with torch.inference_mode(), torch.amp.autocast(device_type='xpu', dtype=torch.bfloat16):
        if checkpoint.exists():
            saved = load_cpu(checkpoint)
            if saved['source_sha256'] != identity:
                raise RuntimeError('VAE progress belongs to another input bundle')
            coords, feats = saved['coords'], saved['feats']
            stage_from, block_from = saved['next_level'],saved['next_block']
            del saved
            master.log(f'Resuming {stage} at level {stage_from}, block {block_from}')
        else:
            feats = pointwise(net.from_latent, feats, coords, device, sp).to(torch.bfloat16)
        for level, blocks in enumerate(net.blocks):
            if level < stage_from:
                continue
            for b, block in enumerate(blocks):
                if level == stage_from and b < block_from:
                    continue
                upsample = level < len(net.blocks)-1 and b == len(blocks)-1
                guide = None
                if upsample and stage == 'texture':
                    sub_data = load_cpu(directory/f'shape_subdivision_level{level}.pt')
                    if not torch.equal(sub_data['coords'], coords):
                        raise RuntimeError(f'Shape and texture topology diverged at level {level}')
                    guide = sub_data['mask']
                    del sub_data
                start = time.time()
                # Use the same complete convolution neighborhoods in every tile.
                # The last channel-to-spatial blocks are activation-heavy.
                budget = min(args.tile_tokens, 100000 if upsample else args.tile_tokens)
                new_coords, new_feats, subdivision, tiles = run_local_block(block, coords, feats, device, sp, upsample, guide, budget, directory/"vae_scratch")
                if subdivision is not None:
                    atomic_save({'coords': coords, 'mask': subdivision}, directory/f'shape_subdivision_level{level}.pt')
                coords, feats = new_coords, new_feats
                del new_coords, new_feats, subdivision, guide
                next_level, next_block = (level+1,0) if b==len(blocks)-1 else (level,b+1)
                # Checkpoint every completed resolution level and each final-level upsample.
                if next_block==0:
                    atomic_save({'coords': coords,'feats':feats,'next_level':next_level,'next_block':next_block,'source_sha256':identity}, checkpoint)
                master.log(f'  {stage} level {level} block {b+1}/{len(blocks)} | {len(coords):,} cells | {tiles} tiles | {time.time()-start:.1f}s | {master.fmt_mem(device)}')
        output = pointwise(net.output_layer, feats, coords, device, sp, normalize=True)
    del net, feats
    master.flush_mem(device)
    if stage == 'shape':
        offsets = (1+2*0.5)*torch.sigmoid(output[:, :3])-0.5
        flags = output[:, 3:6]>0
        weights = F.softplus(output[:, 6:7])
        payload = {'coords':coords.to(torch.int16), 'dual_offsets':offsets.float(), 'edge_flags':flags,
                   'split_weights':weights.float(), 'resolution':resolution, 'input_sha256':identity}
    else:
        payload = {'coords':coords.to(torch.int16), 'attrs':output.mul(0.5).add(0.5).to(torch.float16), 'resolution':resolution, 'input_sha256':identity}
    atomic_save(payload, directory/f'{stage}_voxels.pt')
    stats={'seconds_this_run':time.time()-t0,'cells':len(coords),'allocated_peak_bytes':int(torch.xpu.max_memory_allocated()),'reserved_peak_bytes':int(torch.xpu.max_memory_reserved())}
    (directory/f'{stage}_vae_stats.json').write_text(json.dumps(stats,indent=2))
    master.log(f'{stage} VAE finished: {stats}')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage', choices=['shape','texture'], required=True)
    p.add_argument('--run_dir',type=Path,default=HERE/'T_native_1024')
    p.add_argument('--resolution',type=int,default=1024,choices=[512,1024,1536])
    p.add_argument('--tile_tokens',type=int,default=200000)
    args=p.parse_args()
    decode(args)

if __name__=='__main__':
    main()
