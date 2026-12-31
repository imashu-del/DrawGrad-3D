# Third-party notices

Original DrawGrad code is MIT licensed. Upstream components retain their own terms.

DrawGrad acknowledges the pretrained models and algorithms on which the engine depends.

| Component | Upstream terms and source |
|---|---|
| Microsoft TRELLIS.2 code, checkpoint family and O-Voxel | [TRELLIS.2 repository](https://github.com/microsoft/TRELLIS.2) and [MIT license](https://github.com/microsoft/TRELLIS.2/blob/75fbf0183001ed9876c8dbb35de6b68552ee08bd/LICENSE). The upstream checkout and weights are fetched separately. |
| Microsoft TRELLIS sparse-structure decoder | [TRELLIS-image-large model](https://huggingface.co/microsoft/TRELLIS-image-large). |
| Meta DINOv3 | [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) and [gated ViT-L/16 weights](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m). Research publications using these materials must acknowledge DINOv3. Accept the license terms before downloading. The weights are not bundled. |
| PyTorch and its Intel XPU runtime | [PyTorch upstream license](https://github.com/pytorch/pytorch/blob/main/LICENSE) and the applicable accelerator runtime terms. |
| Other dependencies | Their own licenses apply. The package installs them separately through the configured package repositories. |

See third_party/TRELLIS.2-MIT.txt for the Microsoft notice.
