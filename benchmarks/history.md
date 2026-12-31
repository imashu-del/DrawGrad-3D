# Experimental benchmark

Recorded on 21 December 2026, Windows, Intel Arc A530M with 4 GB dedicated VRAM.

The mechanical object came from Microsoft's example image in the pinned TRELLIS.2 repository, `assets/example_image/T.png`. Input SHA-256: `db468bad8a04f1474a8d68140c07501b013b3ec6124b911fb7852675d64c05ee`.

The original 1536³ run used 49,101 latent tokens at a 96³ sparse latent grid, seed 42, 12 Euler steps for each transformer, INT8 linear weights and BF16 compute. Shape and material decoding used the same shape-derived subdivision masks. Geometry and PBR data were generated at 1536³ from the published 1024-resolution flow checkpoints using the larger sparse support. Lower-resolution source shape and a 1024-pixel image supplied the conditioning.

| Stage | Recorded elapsed seconds | Peak allocated bytes | Peak reserved bytes |
|---|---:|---:|---:|
| Shape sampling | 1,505.82 | 2,532,382,720 | 2,839,543,808 |
| Shape VAE | 561.36 | 1,093,461,504 | 1,298,137,088 |
| Texture sampling (resumed steps) | 1,275.24 | 2,083,305,472 | 2,638,217,216 |
| Texture VAE | 952.14 | 1,093,051,904 | 1,298,137,088 |

Time excludes failed attempts, earlier texture step, source preparation, downloads and final export. Memory values are PyTorch XPU metrics, not system-wide or device-wide telemetry. The original successful run used intermediate runtime revisions during recovery. This package contains the final disk-streamed path. Numerical identity with the historical run is not guaranteed.
