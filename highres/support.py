"""Convert generated base shape or explicitly supplied sparse coordinates."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import numpy as np
import torch


def save_atomic(data, path):
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(data, temp)
    os.replace(temp, path)


def load_tensor_file(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def pack_base(directory, resolution):
    temp = directory / ".trellis2_tmp"
    coords = load_tensor_file(temp / "s1.pt")["coords_32"]
    shape = load_tensor_file(temp / "s2.pt")["shape_slat"]
    bundle = {"coords": coords, "shape_slat": shape, "resolution": 512}
    if resolution == 512:
        latent = load_tensor_file(directory / "latents_512.pt")
        latent_coords = latent.get("coords_32", latent.get("coords"))
        if latent_coords is None or not torch.equal(coords, latent_coords):
            raise ValueError("Base shape / texture coordinates differ")
        bundle["tex_slat"] = latent["tex_slat"]
        # The original generation file is already complete, but add resolution.
        save_atomic(bundle, directory / "latents_512.pt")
        del bundle["tex_slat"]
    save_atomic(bundle, directory / "shape_512.pt")


def validate_coords(coords, resolution):
    if coords.ndim != 2 or coords.shape[1] != 4 or len(coords) == 0:
        raise ValueError("Expected nonempty [N,4] latent support")
    if not np.issubdtype(coords.dtype, np.integer):
        raise ValueError("Support coordinates must be integers")
    if np.any(coords[:, 0] != 0) or coords[:, 1:].min() < 0 or coords[:, 1:].max() >= resolution // 16:
        raise ValueError("Support coordinate outside target latent grid")
    return np.unique(coords.astype(np.int32), axis=0)


def highres(source, directory, resolution):
    if source.suffix.lower() == ".npz":
        with np.load(source, allow_pickle=False) as archive:
            if int(archive["resolution"]) != resolution:
                raise ValueError("Support file target resolution differs")
            coords = archive["coords"]
    else:
        data = load_tensor_file(source)
        if data["resolution"] != 512:
            raise ValueError("Expected 512³ source geometry")
        xyz = data["coords"].numpy().astype(np.int32)[:, -3:]
        xyz = ((xyz.astype(np.float32) + 0.5) / 512 * (resolution // 16)).astype(np.int32)
        coords = np.column_stack((np.zeros(len(xyz), np.int32), xyz))
    coords = validate_coords(coords, resolution)
    print(f"{len(coords):,} active tokens at latent grid {resolution // 16}³", flush=True)
    save_atomic({"coords": torch.from_numpy(coords), "resolution": resolution, "source_resolution": 512},
                directory / f"T_{resolution}_support.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="mode", required=True)
    base = sub.add_parser("base")
    base.add_argument("directory", type=Path)
    base.add_argument("resolution", type=int)
    target = sub.add_parser("highres")
    target.add_argument("source", type=Path)
    target.add_argument("directory", type=Path)
    target.add_argument("resolution", type=int, choices=(1024, 1536))
    args = p.parse_args()
    if args.mode == "base":
        pack_base(args.directory, args.resolution)
    else:
        highres(args.source, args.directory, args.resolution)
