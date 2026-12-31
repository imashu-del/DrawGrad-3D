# DrawGrad 3D

Turn a local object image into a textured PBR GLB with an AI assistant or the command line. DrawGrad runs TRELLIS.2 and DINOv3 on Windows with Intel Arc. It uses sliced attention, tiled decoding and streamed high-resolution transformer blocks.

> “Use DrawGrad to generate a 512³ mesh from camera.png in BF16. Tell me where the GLB is and how many triangles it has.”

## 4 GB Intel Arc alpha

Start with **512³** and one job at a time. The development machine is a 4 GB Intel Arc A530M. The developer reports successful BF16 testing and a previous packaged build completed a six-step 512³ image-to-GLB run. Both weight paths passed a small synthetic loader test on this GPU. Full image-to-GLB validation of this alpha is pending gated model access. Other GPUs remain unverified.

| Flow weights | CLI | Behavior |
|---|---|---|
| INT8 (default) | --precision int8 | Quantize large linear weights and compute in BF16 |
| BF16 | --precision bf16 | Skip INT8 conversion and use BF16 flow weights |

Precision controls the generative transformers. Other operations use their own dtypes. CPU RAM, paging and disk space matter. 4 GB refers to dedicated graphics memory. No automatic precision fallback occurs.

1024³ and 1536³ are experimental. The 1536³ path uses the 1024 checkpoints on expanded sparse support. The [historical run](benchmarks/history.md) used INT8 weights and BF16 compute. Meshes may have inconsistent winding or non-manifold edges. Check results visually before use.

## Install the engine

Use Windows, Python 3.12, Git, an Intel XPU driver and MinGW-w64 g++ on PATH. Keep the project on a drive with room for weights, caches and jobs. Allow 50–100 GB for high-resolution experiments. Review [third-party terms](NOTICE.md) and obtain [DINOv3 access](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m).

In PowerShell run the following from the repository root. The installer creates a Python environment. Preparation fetches pinned upstream code and weights and builds the C++ assembler. Weights default to .model-cache inside this project. If overriding HF_HUB_CACHE, use the same setting in your host.

~~~powershell
.\install.ps1
.\.venv\Scripts\hf.exe auth login
.\drawgrad.cmd prepare --resolution 512
.\install-agent.ps1
~~~

For a higher resolution, run prepare with the intended resolution first. Use prepare --offline to check an existing installation.

## Connect your AI assistant

1. Merge the generated agent-config.json entry into your host's MCP server settings. For hosts with separate fields use the absolute .mcp\Scripts\python.exe path as the command and the absolute agent.py path as its sole argument. Restart the host.
2. Put a cutout image in inputs/. Use a simple filename such as camera.png. Supported extensions include PNG, JPG, JPEG and WebP.
3. Ask your assistant to generate a mesh. Save the job ID for recovery. Keep the host running during generation.

| Local stdio tool | Purpose |
|---|---|
| generate_mesh | Start a job with image, precision, resolution, steps and seed |
| mesh_status | Read the phase, settings and completed GLB path with mesh counts |
| resume_mesh | Restart a stopped job with the saved request |

Jobs live in runs/agent. After a host restart an unknown state means the server lost process tracking. Check the job log and workers before resuming. Use trusted local folders and model files. The server does not provide a network endpoint. Your host supplies the language model and controls its own data sharing. A [project skill](.agents/skills/drawgrad-3d/SKILL.md) is included for compatible hosts.

## Direct CLI

~~~powershell
.\drawgrad.cmd generate --image ".\inputs\camera.png" --precision bf16 --resolution 512 --seed 42 --steps 12 --run-dir ".\runs\camera-bf16"
.\drawgrad.cmd inspect ".\runs\camera-bf16\base_512\T_native_512_pbr.glb"
~~~

Repeat the command to resume. Use a new run directory for a different image, seed, precision, resolution or step count. To compare modes change both bf16 occurrences in the generate command to int8.

## Checks

~~~powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.mcp\Scripts\python.exe smoke_agent.py
.\.venv\Scripts\python.exe smoke_xpu.py
~~~

The agent smoke test uses real MCP stdio and mocked GPU dispatch. The XPU test uses a small synthetic checkpoint. Neither downloads models.

## License

MIT for original code. [Third-party licenses](NOTICE.md) apply separately. Weights are excluded.
