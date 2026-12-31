"""Write a dense glTF PBR master with per-vertex base color and material lookup UVs."""
from __future__ import annotations

import io
import json
import os
import struct
from pathlib import Path

import numpy as np
from PIL import Image


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    rgb = np.clip(rgb, 0.0, 1.0)
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def export_dense_pbr(path: Path, vertices: np.ndarray, faces: np.ndarray,
                     normals: np.ndarray, attributes: np.ndarray, alpha_mode: str = 'opaque') -> None:
    """Preserve every supplied vertex and triangle and interpolate decoded PBR at vertices.

    glTF vertex colors carry linear base color. A tiny standard glTF metallic-roughness
    image encodes a linear two-dimensional lookup, with roughness in U and metallic
    in V. Bilinear filtering reproduces both values without a spatial UV unwrap.
    """
    path = Path(path)
    if path.suffix.lower() != '.glb':
        raise ValueError('Dense PBR export requires a .glb path.')
    if attributes.shape != (len(vertices), 6):
        raise ValueError('Dense PBR export requires six material channels per vertex.')
    if not (np.isfinite(vertices).all() and np.isfinite(normals).all() and np.isfinite(attributes).all()):
        raise ValueError('Mesh or material contains non-finite values.')

    color = np.empty((len(vertices), 4), dtype='<u2')
    for start in range(0,len(vertices),250000):
        end=min(start+250000,len(vertices))
        rgb=srgb_to_linear(attributes[start:end,:3])
        color[start:end,:3]=np.rint(rgb*65535.0).astype('<u2')
    color[:, 3] = (np.rint(np.clip(attributes[:, 5], 0, 1) * 65535.0).astype('<u2')
                   if alpha_mode == 'mask' else 65535)
    size = 256
    uv = np.empty((len(vertices), 2), dtype='<f4')
    uv[:, 0] = (0.5 + (size - 1) * np.clip(attributes[:, 4], 0, 1)) / size
    uv[:, 1] = (0.5 + (size - 1) * np.clip(attributes[:, 3], 0, 1)) / size
    lookup = np.empty((size, size, 3), dtype=np.uint8)
    values = np.arange(size, dtype=np.uint8)
    lookup[..., 0] = 255
    lookup[..., 1] = values[None, :]
    lookup[..., 2] = values[:, None]
    image = io.BytesIO()
    Image.fromarray(lookup, 'RGB').save(image, format='PNG')

    arrays = [
        (np.ascontiguousarray(faces, dtype='<u4').reshape(-1), 5125, 'SCALAR', 34963, False),
        (np.ascontiguousarray(vertices, dtype='<f4'), 5126, 'VEC3', 34962, False),
        (np.ascontiguousarray(normals, dtype='<f4'), 5126, 'VEC3', 34962, False),
        (color, 5123, 'VEC4', 34962, True),
        (uv, 5126, 'VEC2', 34962, False),
    ]
    views, accessors, payload = [], [], []
    offset = 0
    for array, datatype, kind, target, normalized in arrays:
        views.append({'buffer': 0, 'byteOffset': offset, 'byteLength': array.nbytes, 'target': target})
        accessor = {'bufferView': len(views) - 1, 'componentType': datatype,
                    'count': len(array), 'type': kind}
        if normalized:
            accessor['normalized'] = True
        if kind == 'SCALAR' or len(accessors) == 1:
            accessor['min'] = np.atleast_1d(array.min(axis=0)).tolist()
            accessor['max'] = np.atleast_1d(array.max(axis=0)).tolist()
        accessors.append(accessor)
        payload.append(array)
        offset += array.nbytes
    png = image.getvalue()
    views.append({'buffer': 0, 'byteOffset': offset, 'byteLength': len(png)})
    padded_bin_size = (offset + len(png) + 3) & ~3
    material = {
        'name': 'Decoded vertex PBR', 'doubleSided': True,
        'alphaMode': 'MASK' if alpha_mode == 'mask' else 'OPAQUE',
        'pbrMetallicRoughness': {
            'baseColorFactor': [1.0, 1.0, 1.0, 1.0],
            'metallicFactor': 1.0, 'roughnessFactor': 1.0,
            'metallicRoughnessTexture': {'index': 0, 'texCoord': 0},
        },
    }
    if alpha_mode == 'mask':
        material['alphaCutoff'] = 0.5
    document = {
        'asset': {'version': '2.0', 'generator': 'DrawGrad 3D (DINOv3 + TRELLIS.2)'},
        'scene': 0, 'scenes': [{'nodes': [0]}],
        'nodes': [{'mesh': 0, 'name': path.stem}],
        'meshes': [{'primitives': [{'attributes': {'POSITION': 1, 'NORMAL': 2, 'COLOR_0': 3, 'TEXCOORD_0': 4},
                                    'indices': 0, 'material': 0, 'mode': 4}]}],
        'materials': [material],
        'samplers': [{'magFilter': 9729, 'minFilter': 9729, 'wrapS': 33071, 'wrapT': 33071}],
        'textures': [{'source': 0, 'sampler': 0}],
        'images': [{'bufferView': len(views) - 1, 'mimeType': 'image/png', 'name': 'Material property lookup'}],
        'bufferViews': views, 'accessors': accessors,
        'buffers': [{'byteLength': padded_bin_size}],
        'extras': {'materialLayout': 'Linear vertex base color; U=roughness, V=metallic lookup. UV0 is not a spatial texture atlas.'},
    }
    json_bytes = json.dumps(document, separators=(',', ':')).encode('utf-8')
    json_bytes += b' ' * ((-len(json_bytes)) % 4)
    file_size = 12 + 8 + len(json_bytes) + 8 + padded_bin_size
    temp = path.with_suffix('.glb.tmp')
    with temp.open('wb') as file:
        file.write(struct.pack('<III', 0x46546C67, 2, file_size))
        file.write(struct.pack('<I4s', len(json_bytes), b'JSON'))
        file.write(json_bytes)
        file.write(struct.pack('<I4s', padded_bin_size, b'BIN\x00'))
        for array in payload:
            array.tofile(file)
        file.write(png)
        file.write(b'\x00' * (padded_bin_size - offset - len(png)))
    os.replace(temp, path)
