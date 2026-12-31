"""Assemble the native dual-grid mesh on CPU and export full-resolution PBR.

No decimation or automatic smoothing is applied. Streaming face construction
uses the official TRELLIS.2 corner ordering and learned quad split weights.
"""
from __future__ import annotations
import argparse
import gc
import json
from pathlib import Path
import struct
import subprocess
import sys
import time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent.parent
HERE=ROOT/'highres'
sys.path.insert(0,str(ROOT))
from dense_pbr_glb import export_dense_pbr
from decode_trellis2_master import sample_pbr_volume

NEIGHBORS=np.array([[[0,0,0],[0,0,1],[0,1,1],[0,1,0]],
                    [[0,0,0],[1,0,0],[1,0,1],[0,0,1]],
                    [[0,0,0],[0,1,0],[1,1,0],[1,0,0]]],np.int64)
OFFSETS=(NEIGHBORS[:,:,0]<<22)|(NEIGHBORS[:,:,1]<<11)|NEIGHBORS[:,:,2]
SPLIT_A=[0,1,2,0,2,3]
SPLIT_B=[0,1,3,3,1,2]


def load(path):
    return torch.load(path,map_location='cpu',weights_only=True)


def keys(coords):
    q=np.asarray(coords[:,-3:],dtype=np.int64)
    return (q[:,0]<<22)|(q[:,1]<<11)|q[:,2]


def make_triangles(coords, weights, flags, vertices, target):
    all_keys=keys(coords)
    perm=np.argsort(all_keys)
    sorted_keys=all_keys[perm]
    if np.any(sorted_keys[1:]==sorted_keys[:-1]):
        raise ValueError('Duplicate O-Voxel coordinates in shape output')
    capacity=int(flags.sum())*2
    faces=np.memmap(target,mode='w+',dtype='<i4',shape=(capacity,3))
    count=0; degenerate=0; missing=0
    t0=time.time()
    for start in range(0,len(coords),200000):
        end=min(start+200000,len(coords))
        voxel,axis=np.nonzero(flags[start:end])
        if not len(voxel): continue
        qkeys=all_keys[voxel+start,None]+OFFSETS[axis]
        at=np.searchsorted(sorted_keys,qkeys).clip(max=len(sorted_keys)-1)
        valid=np.all(sorted_keys[at]==qkeys,axis=1)
        missing+=int((~valid).sum())
        quad=perm[at[valid]]
        if not len(quad): continue
        w=torch.from_numpy(weights[quad]).to(torch.bfloat16)
        split=(w[:,0]*w[:,2]>w[:,1]*w[:,3]).numpy()
        tri=np.where(split[:,None],quad[:,SPLIT_A],quad[:,SPLIT_B]).reshape(-1,3).astype(np.int32)
        p=vertices[tri]
        norm=np.linalg.norm(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),axis=1)
        valid=norm>1e-12
        degenerate+=int((~valid).sum())
        tri=tri[valid]
        faces[count:count+len(tri)]=tri;count+=len(tri)
    faces.flush()
    del faces
    print(f'Native faces: {count:,}; missing quads {missing:,}; degenerate triangles removed {degenerate:,}; {time.time()-t0:.1f}s',flush=True)
    return count


def build_mesh(directory):
    shape=load(directory/'shape_voxels.pt')
    res=int(shape['resolution'])
    coords=shape['coords'].numpy()
    offsets=shape['dual_offsets'].numpy()
    weights=shape['split_weights'].numpy().reshape(-1)
    flags=shape['edge_flags'].numpy()
    vertices=(coords[:,-3:].astype(np.float32)+offsets)/res-0.5
    assert len(vertices)==len(weights)==len(flags)
    vfile=directory/'native_vertices.npy'
    np.save(vfile,vertices)
    face_file=directory/'native_faces.bin'
    n_faces=make_triangles(coords,weights,flags,vertices,face_file)
    del shape,coords,offsets,weights,flags
    gc.collect()
    faces=np.memmap(face_file,mode='r',dtype='<i4',shape=(n_faces,3))
    input_file=directory/'orientation_input.bin'
    with input_file.open('wb') as file:
        file.write(struct.pack('<II',len(vertices),n_faces));vertices.astype('<f4',copy=False).tofile(file);faces.view('<u4').tofile(file)
    del faces
    oriented_file=directory/'oriented_mesh.bin'
    proc=subprocess.run([str(HERE/'orient_mesh.exe'),str(input_file),str(oriented_file)],check=True,capture_output=True,text=True)
    print(proc.stdout,flush=True)
    metadata={'resolution':res,'vertices':len(vertices),'faces':n_faces,'winding':proc.stdout.strip()}
    (directory/'mesh_stats.json').write_text(json.dumps(metadata,indent=2))
    return metadata


def sample_aligned_native_volume(vertices, coords, attrs, res, path):
    """Bounded-memory trilinear sampling for the VAE's sorted shared support."""
    if len(vertices)!=len(coords) or attrs.shape!=(len(vertices),6):
        raise ValueError('Expected matching native geometry and material coordinates')
    n=len(coords); sorted_keys=np.empty(n,np.int64)
    for start in range(0,n,250000):
        end=min(start+250000,n); sorted_keys[start:end]=keys(coords[start:end])
    if np.any(sorted_keys[1:]<=sorted_keys[:-1]):
        raise ValueError('Expected sorted unique native texture coordinates')
    result=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(n,6))
    misses=0
    for start in range(0,n,150000):
        end=min(start+150000,n);world=(vertices[start:end]+.5)*res
        offsets=world-coords[start:end,-3:]
        if np.max(np.abs(offsets-.5))>1.01:
            raise ValueError('Shape and texture support are misaligned')
        g=world-.5;lo=np.floor(g).astype(np.int64);frac=(g-lo).astype(np.float32)
        value=np.zeros((len(g),6),np.float32);den=np.zeros((len(g),1),np.float32)
        for dx in (0,1):
            for dy in (0,1):
                for dz in (0,1):
                    q=lo+np.array([dx,dy,dz]);valid=((q>=0)&(q<res)).all(axis=1)
                    lookup=(q[:,0]<<22)|(q[:,1]<<11)|q[:,2]
                    at=np.searchsorted(sorted_keys,lookup).clip(0,n-1)
                    hit=valid&(sorted_keys[at]==lookup)
                    w=((frac[:,0] if dx else 1-frac[:,0])*(frac[:,1] if dy else 1-frac[:,1])*(frac[:,2] if dz else 1-frac[:,2]))[:,None]
                    value[hit]+=w[hit]*attrs[at[hit]].astype(np.float32);den[hit]+=w[hit]
        hit=den[:,0]>1e-6;misses+=int((~hit).sum())
        value[hit]/=den[hit];value[~hit]=attrs[start:end][~hit]
        result[start:end]=np.clip(value,0,1)
        if start and (start//150000)%20==0:
            print(f'Native material samples {end:,}/{n:,}',flush=True)
    result.flush()
    print(f'Trilinear hit: {100*(n-misses)/n:.6f}% | aligned-voxel fallback: {misses:,}',flush=True)
    return result


def export(directory, preview=False):
    mesh_path=directory/'mesh_stats.json'
    meta=json.loads(mesh_path.read_text()) if mesh_path.exists() else build_mesh(directory)
    vertices=np.load(directory/'native_vertices.npy',mmap_mode='r')
    n_faces=meta['faces']; oriented=directory/'oriented_mesh.bin'
    faces=np.memmap(oriented,mode='r',dtype='<u4',shape=(n_faces,3))
    normals=np.memmap(oriented,mode='r',dtype='<f4',offset=n_faces*3*4,shape=vertices.shape)
    if preview:
        attrs=np.empty((len(vertices),6),dtype=np.float32)
        attrs[:,:3]=0.60;attrs[:,3]=0.0;attrs[:,4]=0.8;attrs[:,5]=1.0
    else:
        tex=load(directory/'texture_voxels.pt')
        if tex['resolution']!=meta['resolution']:
            raise ValueError('Shape and material grid resolutions differ')
        if meta['resolution']>=1536:
            attrs=sample_aligned_native_volume(vertices,tex['coords'].numpy(),tex['attrs'].numpy(),meta['resolution'],directory/'material_attrs.npy')
        else:
            attrs=sample_pbr_volume(vertices,tex['coords'].numpy(),tex['attrs'].float().numpy(),meta['resolution'])
        del tex
        gc.collect()
    out=directory/('T_native_shape_preview.glb' if preview else f'T_native_{meta["resolution"]}_pbr.glb')
    export_dense_pbr(out,vertices,faces,normals,attrs)
    print(f'Exported {out}: {len(vertices):,} vertices / {n_faces:,} triangles',flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run_dir',type=Path,default=HERE/'T_native_1024')
    parser.add_argument('--shape_only',action='store_true')
    args=parser.parse_args()
    export(args.run_dir.resolve(),args.shape_only)

if __name__=='__main__':main()
