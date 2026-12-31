"""Native 1024 refinement of the saved 512 TRELLIS.2 support, for Intel XPU.

The high-resolution shape and texture DiTs use the official 30-block weights.
Query slicing and MLP token chunks bound intermediate memory without discarding
any context or altering the model's spatial support.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HERE = ROOT / 'highres'
sys.path.insert(0, str(ROOT))
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
import generate_trellis2_xpu_v3 as base
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file

STEMS = {'shape': 'slat_flow_img2shape_dit_1_3B_1024_bf16',
         'texture': 'slat_flow_imgshape2tex_dit_1_3B_1024_bf16'}


def sha256(path: Path) -> str:
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def atomic_save(obj, path: Path):
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_cpu(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def chunked_attention(tile):
    def attend(q, k, v):
        # [tokens, heads, head_dim] to SDPA's [batch, heads, tokens, head_dim].
        q = q.transpose(0, 1).unsqueeze(0).contiguous()
        k = k.transpose(0, 1).unsqueeze(0).contiguous()
        v = v.transpose(0, 1).unsqueeze(0).contiguous()
        out = torch.empty_like(q)
        for start in range(0, q.shape[2], tile):
            out[:, :, start:start + tile] = F.scaled_dot_product_attention(
                q[:, :, start:start + tile], k, v, dropout_p=0.0)
        return out.squeeze(0).transpose(0, 1).contiguous()

    def sdpa(*args):
        if len(args) == 1:
            qkv = args[0]
            q, k, v = qkv.feats.unbind(dim=1)
            return qkv.replace(torch.cat([attend(q[s], k[s], v[s]) for s in qkv.layout]))
        if len(args) == 2:
            q, kv = args
            out = []
            for b, sl in enumerate(q.layout):
                packed = kv.feats[kv.layout[b]] if hasattr(kv, 'feats') else kv[b]
                k, v = packed.unbind(dim=1)
                out.append(attend(q.feats[sl], k, v))
            return q.replace(torch.cat(out))
        if len(args) == 3:
            q, k, v = args
            if not hasattr(q, 'feats'):
                raise ValueError('Expected sparse query for native shape/texture attention')
            out = []
            for b, sl in enumerate(q.layout):
                kb = k.feats[k.layout[b]] if hasattr(k, 'feats') else k[b]
                vb = v.feats[v.layout[b]] if hasattr(v, 'feats') else v[b]
                out.append(attend(q.feats[sl], kb, vb))
            return q.replace(torch.cat(out))
        raise ValueError(f'Unexpected SDPA signature: {len(args)}')
    return sdpa


def patch_model_runtime(query_tile, mlp_chunk):
    import trellis2.modules.sparse.attention.full_attn as full_attn
    import trellis2.modules.sparse.attention.modules as attn_modules
    from trellis2.modules.sparse.transformer.blocks import SparseFeedForwardNet

    attention = chunked_attention(query_tile)
    full_attn.sparse_scaled_dot_product_attention = attention
    attn_modules.sparse_scaled_dot_product_attention = attention

    def dense_parameters(layer, dtype):
        if isinstance(layer, base.WeightOnlyInt8Linear):
            w = layer.qweight.to(dtype) * layer.scale.to(dtype)
            b = layer.bias.to(dtype) if layer.bias is not None else None
        else:
            w = layer.weight.to(dtype)
            b = layer.bias.to(dtype) if layer.bias is not None else None
        return w, b

    def chunked_mlp(self, x):
        feats = x.feats
        dtype = base._active_compute_dtype(feats)
        w1, b1 = dense_parameters(self.mlp[0], dtype)
        w2, b2 = dense_parameters(self.mlp[2], dtype)
        out = torch.empty((len(feats), w2.shape[0]), device=feats.device, dtype=dtype)
        for i in range(0, len(feats), mlp_chunk):
            h = F.linear(feats[i:i + mlp_chunk].to(dtype), w1, b1)
            h = F.gelu(h, approximate='tanh')
            out[i:i + mlp_chunk] = F.linear(h, w2, b2)
        return x.replace(out)

    SparseFeedForwardNet.forward = chunked_mlp

    # Limit attention working memory at 49k tokens. The Intel XPU runtime
    # has crashed in full-field rotary operations; run those small per-token
    # operations on CPU, while retaining the full global attention on XPU.
    from trellis2.modules.sparse.attention.modules import SparseMultiHeadAttention
    original_attention = SparseMultiHeadAttention.forward

    def bounded_self_attention(self, x, context=None):
        if self._type != 'self' or len(x.feats) < 30000 or self.attn_mode != 'full':
            return original_attention(self, x, context)
        if len(x.layout) != 1:
            raise RuntimeError('High-resolution attention currently requires one batch')
        feats=x.feats; device=feats.device; dtype=base._active_compute_dtype(feats)
        count=len(feats); heads=self.num_heads; dim=self.head_dim
        weight,bias=dense_parameters(self.to_qkv,dtype)
        q=torch.empty((1,heads,count,dim),device=device,dtype=dtype)
        k=torch.empty_like(q);v=torch.empty_like(q)
        phases=None
        if self.use_rope:
            cache_name=f'cpu_rope_{dim}_{self.rope.rope_freq}'
            phases=x.get_spatial_cache(cache_name)
            if phases is None:
                coords=x.coords[:,1:].detach().cpu().float()
                freqs=self.rope.freqs.detach().cpu().float()
                theta=(coords[:,:,None]*freqs[None,None,:]).reshape(count,-1)
                theta=F.pad(theta,(0,dim//2-theta.shape[-1]))
                phases=(theta.cos(),theta.sin())
                x.register_spatial_cache(cache_name,phases)
        def normalize(t,gamma):
            return (F.normalize(t.float(),dim=-1)*gamma.float()*dim**.5).to(dtype)
        def rotate(t,cos,sin):
            pair=t.float().reshape(*t.shape[:-1],-1,2)
            a,b=pair.unbind(-1)
            return torch.stack((a*cos-b*sin,a*sin+b*cos),dim=-1).reshape_as(t).to(dtype)
        if self.qk_rms_norm:
            q_gamma=self.q_rms_norm.gamma.detach().cpu(); k_gamma=self.k_rms_norm.gamma.detach().cpu()
        for i in range(0,count,1024):
            e=min(i+1024,count)
            packed=F.linear(feats[i:e].to(dtype),weight,bias).reshape(e-i,3,heads,dim).cpu()
            qt,kt,vt=packed.unbind(1)
            if self.qk_rms_norm:
                qt=normalize(qt,q_gamma);kt=normalize(kt,k_gamma)
            if phases is not None:
                cos,sin=phases[0][i:e,None,:],phases[1][i:e,None,:]
                qt=rotate(qt,cos,sin);kt=rotate(kt,cos,sin)
            q[0,:,i:e]=qt.transpose(0,1).contiguous().to(device)
            k[0,:,i:e]=kt.transpose(0,1).contiguous().to(device)
            v[0,:,i:e]=vt.transpose(0,1).contiguous().to(device)
        del weight,bias,packed,qt,kt,vt
        base.sync_device(device)
        out=torch.empty((count,heads*dim),device=device,dtype=dtype)
        # Attention slices queries only, each sees every key and value.
        for i in range(0,count,query_tile):
            e=min(i+query_tile,count)
            attended=F.scaled_dot_product_attention(q[:,:,i:e],k,v,dropout_p=0.0)
            out[i:e]=attended[0].transpose(0,1).reshape(e-i,heads*dim)
        del q,k,v
        weight,bias=dense_parameters(self.to_out,dtype)
        projected=torch.empty_like(feats)
        for i in range(0,count,mlp_chunk):
            projected[i:i+mlp_chunk]=F.linear(out[i:i+mlp_chunk],weight,bias)
        return x.replace(projected)
    SparseMultiHeadAttention.forward=bounded_self_attention


def load_official_model(stage, device, dtype, t2_models, offload=False, quant="int8"):
    weights_dir = Path(os.environ.get('DRAWGRAD_WEIGHTS_DIR', HERE / 'weights'))
    prefix = weights_dir / 'ckpts' / STEMS[stage]
    cfg_path = prefix.with_suffix('.json')
    weights = prefix.with_suffix('.safetensors')
    if not cfg_path.exists() or not weights.exists():
        raise FileNotFoundError(f'Checkpoint incomplete: {prefix}')
    cfg = json.loads(cfg_path.read_text(encoding='utf-8'))
    model_args = dict(cfg['args'])
    if model_args['resolution'] != 64 or model_args['num_blocks'] != 30:
        raise ValueError('Expected the native 1024 30-block model')
    model_args['dtype'] = 'bfloat16'
    cls = getattr(t2_models, cfg['name'])
    base.log(f'Loading {stage} model: 30 blocks, native latent grid 64³')
    # Construct without allocating randomized checkpoint-sized tensors, then
    # stream each trained tensor directly from the verified safetensors file.
    import struct
    import numpy as np
    with torch.device('meta'), base.fast_bf16_linear_init():
        model = cls(**model_args)
    expected = set(model.state_dict())
    np_dtypes={'BF16':np.uint16,'F16':np.float16,'F32':np.float32,'I64':np.int64,'I32':np.int32,'BOOL':np.bool_}
    cache=weights_dir/f'streamed_{quant}_v1'/stage
    from trellis2.modules.sparse.attention.rope import SparseRotaryPositionEmbedder
    for module in model.modules():
        if isinstance(module,SparseRotaryPositionEmbedder):
            module.freqs=module.rope_freq[0]/(module.rope_freq[1]**(torch.arange(module.freq_dim,dtype=torch.float32)/module.freq_dim))
    with weights.open('rb') as file:
        length, = struct.unpack('<Q',file.read(8))
        header = json.loads(file.read(length))
        keys = set(header)-{'__metadata__'}
        if expected != keys:
            raise RuntimeError(f'Checkpoint mismatch: missing {expected-keys}, unexpected {keys-expected}')
        def read_parameters(selected):
            for key in sorted(selected,key=lambda key:header[key]['data_offsets'][0]):
                info=header[key];lo,hi=info['data_offsets'];file.seek(8+length+lo)
                raw=file.read(hi-lo)
                if len(raw)!=hi-lo:raise IOError(f'Incomplete tensor {key}')
                tensor=torch.from_numpy(np.frombuffer(raw,dtype=np_dtypes[info['dtype']]).copy())
                if info['dtype']=='BF16':tensor=tensor.view(torch.bfloat16)
                tensor=tensor.reshape(info['shape'])
                parent,name=key.rsplit('.',1) if '.' in key else ('',key)
                module=model.get_submodule(parent) if parent else model
                if name in module._parameters:
                    module._parameters[name]=torch.nn.Parameter(tensor,requires_grad=False)
                else:
                    module._buffers[name]=tensor
        if offload:
            cache.mkdir(parents=True,exist_ok=True)
            read_parameters({key for key in keys if not key.startswith('blocks.')})
            for index,block in enumerate(model.blocks):
                block_path=cache/f'block_{index:02d}.pt'
                if block_path.exists():
                    with torch.device('meta'):
                        base.cast_safely(block,dtype)
                        if quant == 'int8': base.quantize_linear_int8(block)
                else:
                    read_parameters({key for key in keys if key.startswith(f'blocks.{index}.')})
                    base.cast_safely(block,dtype)
                    if quant == 'int8': base.quantize_linear_int8(block)
                    atomic_save(block.state_dict(),block_path)
                    block.to('meta')
                    if (index+1)%5==0:base.log(f'Cached {quant.upper()} block {index+1}/30 | {base.fmt_mem(device)}')
                def enter(module, inputs, path=block_path):
                    state=load_cpu(path)
                    module.load_state_dict(state,strict=True,assign=True)
                    module.to(device)
                def release(module, inputs, output):
                    base.sync_device(device)
                    module.to('meta')
                    torch.xpu.empty_cache()
                block.register_forward_pre_hook(enter)
                block.register_forward_hook(release)
            # The non-transformer modules are tiny and can stay resident.
            for name,child in list(model.named_children()):
                if name!='blocks':base.cast_safely(child,dtype)
            # Preserve the trained INT8 threshold for any top-level linear.
            if quant == 'int8': base.quantize_linear_int8(model)
            for name,child in model.named_children():
                if name!='blocks':child.to(device)
            base.log(f'Transformer blocks are streamed from the disk-backed {quant.upper()} cache')
        else:
            read_parameters(keys)
            if any(x.is_meta for x in model.parameters()):raise RuntimeError('Incomplete streamed parameter assignment')
            base.cast_safely(model,dtype)
            if quant == 'int8': base.quantize_linear_int8(model)
            model.to(device)
    base.flush_mem(device)
    model.eval()
    base.sync_device(device)
    base.log(f'Loaded all trained parameters; {quant.upper()} linear weights / BF16 computation | ' + base.fmt_mem(device))
    return model, model_args


def memory_record(device):
    base.sync_device(device)
    return {'allocated_peak_bytes': int(torch.xpu.max_memory_allocated(device)),
            'reserved_peak_bytes': int(torch.xpu.max_memory_reserved(device)),
            'free_ram_gib': base.free_ram_gb()}


def sample_stage(args, stage, device, dtype, directory):
    support_file = directory / f'T_{args.resolution}_support.pt'
    support = load_cpu(support_file)
    if int(support['resolution']) != args.resolution:
        raise ValueError('Support resolution mismatch')
    coords_cpu = support['coords'].to(torch.int32)
    if coords_cpu.shape[1] != 4 or coords_cpu[:, 0].any() or coords_cpu[:, 1:].min() < 0 or coords_cpu[:, 1:].max() >= args.resolution//16:
        raise ValueError('Support coordinates must be in the native sparse latent grid')
    cond_file = directory / 'cond_1024.pt'
    cond_data = load_cpu(cond_file)
    if cond_data['image_sha256'] != sha256(args.image) or cond_data['resolution'] != 1024:
        raise ValueError('Conditioning cache belongs to a different source image')
    cond = cond_data['cond'].to(device=device, dtype=dtype)
    neg_cond = torch.zeros_like(cond)
    if cond.shape != (1, 4101, 1024):
        raise ValueError(f'Unexpected DINO features: {tuple(cond.shape)}')
    coords = coords_cpu.to(device)

    t2_models, sp, _, _ = base.setup_trellis(Path(os.environ.get('DRAWGRAD_UPSTREAM_DIR', ROOT / 'TRELLIS.2')))
    patch_model_runtime(args.query_tile, args.mlp_chunk)
    base.reset_peak(device)
    model, config = load_official_model(stage, device, dtype, t2_models, args.offload, args.quant)
    steps = args.steps
    times = base.make_rescaled_timesteps(steps, 3.0)
    torch.manual_seed(args.seed)
    z = torch.randn(len(coords), config['out_channels'], device=device, dtype=torch.float32)
    shape_cpu = None
    if stage == 'texture':
        shape_data = load_cpu(directory / f'shape_{args.resolution}.pt')
        if not torch.equal(shape_data['coords'], coords_cpu):
            raise ValueError('Texture support differs from shape support')
        shape_cpu = shape_data['shape_slat'].float()
        shape = shape_cpu.to(device=device, dtype=dtype)
    provenance = {'stage': stage, 'resolution': args.resolution, 'steps': steps, 'seed': args.seed,
                  'support_sha256': sha256(support_file), 'image_sha256': cond_data['image_sha256'],
                  'cond_sha256': sha256(cond_file), 'model': STEMS[stage], 'model_revision': 'af44b45f2e35a493886929c6d786e563ec68364d',
                  'quant': args.quant, 'compute_dtype': 'bf16', 'query_tile': args.query_tile, 'mlp_chunk': args.mlp_chunk, 'offload': args.offload, 'runtime_version': 'disk-streamed-attention-v3'}
    if stage == 'texture':
        provenance['shape_sha256'] = sha256(directory / f'shape_{args.resolution}.pt')
    progress = directory / f'{stage}_progress.pt'
    start_step = 0
    if progress.exists():
        cached = load_cpu(progress)
        if cached['provenance'] != provenance:
            previous=dict(cached['provenance']); current=dict(provenance)
            old_runtime=previous.pop('runtime_version',None);new_runtime=current.pop('runtime_version',None)
            if previous!=current or (old_runtime,new_runtime)!=('bounded-attention-v2','disk-streamed-attention-v3'):
                raise RuntimeError('Progress cache is from a different run; select another run directory.')
            base.log('Resuming the same model, latents, support and schedule with disk-streamed weights and smaller rotary batches.')
        start_step = cached['next_step']
        z = cached['z'].to(device)
        base.log(f'Resuming {stage} at step {start_step + 1}')
    base.log(f'[{stage}] {len(coords):,} latent tokens | {steps} Euler steps | source: 512³ support')
    t0 = time.time()
    with torch.inference_mode(), torch.amp.autocast(device_type='xpu', dtype=dtype):
        for i in range(start_step, steps):
            tick = time.time()
            t, t_next = times[i], times[i+1]
            t_in = torch.tensor([1000.0 * t], device=device, dtype=torch.float32)
            feats = z.to(dtype)
            if stage == 'texture':
                feats = torch.cat([feats, shape], dim=1)
            x = sp.SparseTensor(feats=feats, coords=coords)
            pos = base.get_feats(model(x, t_in, cond))
            if stage == 'shape' and 0.6 <= t <= 1.0:
                neg = base.get_feats(model(x, t_in, neg_cond))
                velocity = base.apply_cfg_rescale_x0(z, t, pos, neg, 7.5, 0.5)
                del neg
            else:
                velocity = pos.float()
            z = z - (t - t_next) * velocity
            del x, feats, pos, velocity
            if not torch.isfinite(z).all():
                raise RuntimeError(f'Nonfinite latent at step {i+1}')
            base.sync_device(device)
            atomic_save({'z': z.cpu(), 'next_step': i+1, 'provenance': provenance}, progress)
            base.log(f'  {stage} {i+1:02d}/{steps} | {time.time()-tick:.1f}s | {base.fmt_mem(device)}')
    stats = memory_record(device)
    stats['seconds_this_run'] = time.time() - t0
    base.log(f'{stage} completed | {stats}')
    if stage == 'shape':
        atomic_save({'coords': coords_cpu, 'shape_slat': z.cpu(), 'resolution': args.resolution, 'provenance': provenance, 'stats': stats}, directory/f'shape_{args.resolution}.pt')
    else:
        atomic_save({'coords': coords_cpu, 'coords_32': coords_cpu, 'shape_slat': shape_cpu, 'tex_slat': z.cpu(),
                     'resolution': args.resolution, 'latent_grid': args.resolution//16,
                     'provenance': provenance, 'stats': stats}, directory/f'latents_{args.resolution}.pt')
    (directory/f'{stage}_stats.json').write_text(json.dumps(stats, indent=2))
    base.log(f'Saved {stage} outputs to {directory}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--stage', choices=['cond', 'shape', 'texture'], required=True)
    p.add_argument('--image', type=Path, default=ROOT/'TRELLIS.2'/'assets'/'example_image'/'T.png')
    p.add_argument('--run_dir', type=Path, default=HERE/'T_native_1024')
    p.add_argument('--resolution',type=int,choices=[1024,1536],default=1024)
    p.add_argument('--quant', choices=['int8','bf16'], default='int8')
    p.add_argument('--offload',action='store_true')
    p.add_argument('--steps', type=int, default=20)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--query_tile', type=int, default=256)
    p.add_argument('--mlp_chunk', type=int, default=2048)
    args = p.parse_args()
    args.image = args.image.resolve()
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if not torch.xpu.is_available():
        raise RuntimeError('Intel XPU is required for this run')
    device, dtype = torch.device('xpu'), torch.bfloat16
    base.log(f'Device: {torch.xpu.get_device_name(0)} | Native {args.resolution}³')
    torch.set_num_threads(4)
    if args.stage == 'cond':
        base.reset_peak(device)
        t0 = time.time()
        cond, _ = base.extract_dinov3_official(Image.open(args.image), device, dtype, image_size=1024)
        if cond.shape != (1,4101,1024) or not torch.isfinite(cond).all():
            raise RuntimeError(f'Invalid 1024 conditioning shape: {tuple(cond.shape)}')
        stats = memory_record(device)
        stats['seconds'] = time.time()-t0
        atomic_save({'cond': cond, 'resolution': 1024, 'image_sha256': sha256(args.image), 'stats': stats}, directory/'cond_1024.pt')
        base.log(f'DINO 1024 features: {cond.shape} | {stats}')
    else:
        sample_stage(args, args.stage, device, dtype, directory)


if __name__ == '__main__':
    main()
