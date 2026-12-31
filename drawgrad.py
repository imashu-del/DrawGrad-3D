"""DrawGrad 3D local generation entry point."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("HF_HUB_CACHE", str(ROOT / ".model-cache"))
HIGHRES = ROOT / "highres"
UPSTREAM_COMMIT = "75fbf0183001ed9876c8dbb35de6b68552ee08bd"
MODEL_REVISION = "af44b45f2e35a493886929c6d786e563ec68364d"
DINO_REVISION = "ea8dc2863c51be0a264bab82070e3e8836b02d51"
SPARSE_REVISION = "25e0d31ffbebe4b5a97464dd851910efc3002d96"
VERSION = "0.2.0a2"
GENERATION_VERSION = "0.1.0a1"

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_json(path: Path, obj: dict) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def checked(command, **kwargs):
    subprocess.run([str(item) for item in command], cwd=ROOT, check=True, **kwargs)


def upstream_path(args):
    return Path(args.upstream).resolve()


def prepare_upstream(args):
    upstream = upstream_path(args)
    if not upstream.exists():
        if args.offline:
            raise RuntimeError(f"Missing upstream checkout: {upstream}")
        checked(["git", "clone", "--no-checkout", "https://github.com/microsoft/TRELLIS.2.git", upstream])
        checked(["git", "-C", upstream, "checkout", "--detach", UPSTREAM_COMMIT])
    actual = subprocess.check_output(
        ["git", "-C", str(upstream), "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    if actual != UPSTREAM_COMMIT:
        raise RuntimeError(f"Checkout {UPSTREAM_COMMIT} in {upstream} before proceeding (found {actual}).")
    if not (upstream / "trellis2" / "models").is_dir():
        raise RuntimeError(f"Incomplete upstream checkout: {upstream}")
    return upstream


def prepare_weights(args):
    from huggingface_hub import hf_hub_download, snapshot_download

    repo = "microsoft/TRELLIS.2-4B"
    weights = Path(args.weights_dir).resolve()

    def fetch(model, filename, revision, **extra):
        return Path(hf_hub_download(
            model, filename, revision=revision, local_files_only=args.offline, **extra
        ))

    fetch(repo, "pipeline.json", MODEL_REVISION)
    stems = ["shape_dec_next_dc_f16c32_fp16", "tex_dec_next_dc_f16c32_fp16"]
    if not args.support_only:
        stems += ["ss_flow_img_dit_1_3B_64_bf16", "slat_flow_img2shape_dit_1_3B_512_bf16"]
        if args.resolution == 512:
            stems.append("slat_flow_imgshape2tex_dit_1_3B_512_bf16")
        for ext in (".json", ".safetensors"):
            fetch("microsoft/TRELLIS-image-large", "ckpts/ss_dec_conv3d_16l8_fp16" + ext, SPARSE_REVISION)
    for stem in stems:
        for ext in (".json", ".safetensors"):
            fetch(repo, "ckpts/" + stem + ext, MODEL_REVISION)
    if args.resolution == 512 and args.support_only:
        raise ValueError("Support-only preparation is available for 1024 and 1536.")
    if args.resolution > 512:
        sys.path.insert(0, str(HIGHRES))
        from download_ranges import FILES
        (weights / "ckpts").mkdir(parents=True, exist_ok=True)
        for stem, size, expected in FILES.values():
            for ext in (".json", ".safetensors"):
                dst = weights / "ckpts" / (stem + ext)
                if not dst.exists():
                    src = fetch(repo, "ckpts/" + stem + ext, MODEL_REVISION)
                    tmp = dst.with_suffix(dst.suffix + ".part")
                    shutil.copyfile(src, tmp)
                    os.replace(tmp, dst)
            path = weights / "ckpts" / (stem + ".safetensors")
            if path.stat().st_size != size or digest(path) != expected:
                raise RuntimeError(f"Official checkpoint verification failed: {path}")
    dino = Path(snapshot_download(
        "facebook/dinov3-vitl16-pretrain-lvd1689m",
        revision=DINO_REVISION, local_files_only=args.offline,
        allow_patterns=["*.json", "*.safetensors", "*.txt"],
    ))
    if not any(f.is_file() and f.stat().st_size for f in dino.glob("*.safetensors")):
        raise RuntimeError("DINOv3 weights missing. Check access and rerun prepare online.")


def verify_highres_weights(weights):
    sys.path.insert(0, str(HIGHRES))
    from download_ranges import FILES
    for stem, size, expected in FILES.values():
        config = weights / "ckpts" / (stem + ".json")
        path = weights / "ckpts" / (stem + ".safetensors")
        if not config.is_file() or not path.is_file():
            raise RuntimeError(f"Missing checkpoint {stem}; run prepare --resolution 1024 or 1536 first.")
        if path.stat().st_size != size or digest(path) != expected:
            raise RuntimeError(f"Official checkpoint verification failed: {path}")


def compile_orientation():
    source = HIGHRES / "orient_mesh.cpp"
    target = HIGHRES / "orient_mesh.exe"
    if target.is_file() and target.stat().st_mtime >= source.stat().st_mtime:
        return
    compiler = shutil.which("g++")
    if not compiler:
        raise RuntimeError("Install MinGW-w64 g++ and add it to PATH to build the CPU mesh assembler.")
    checked([compiler, "-std=c++17", "-O3", "-static", source, "-o", target])


def check_gpu():
    checked([sys.executable, "-c",
             "import torch; assert torch.xpu.is_available(), 'Intel XPU is unavailable'; "
             "print(torch.__version__, torch.xpu.get_device_name(0))"])


def prepare(args):
    prepare_upstream(args)
    check_gpu()
    compile_orientation()
    prepare_weights(args)
    print("Preparation complete.")


@contextmanager
def job_lock(directory):
    import msvcrt
    with (directory / ".job.lock").open("a+b") as file:
        file.seek(0, 2)
        if file.tell() == 0:
            file.write(b"\0")
            file.flush()
        file.seek(0)
        try:
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError(f"Another process is using {directory}") from exc
        try:
            yield
        finally:
            file.seek(0)
            msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)


class Job:
    def __init__(self, args):
        self.args = args
        self.directory = Path(args.run_dir).resolve()
        self.image = Path(args.image).resolve()
        self.env = {
            **os.environ,
            "DRAWGRAD_UPSTREAM_DIR": str(upstream_path(args)),
            "DRAWGRAD_WEIGHTS_DIR": str(Path(args.weights_dir).resolve()),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "PYTHONIOENCODING": "utf-8",
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "TQDM_DISABLE": "1",
        }
        self.support = Path(args.support_npz).resolve() if args.support_npz else None

    def status(self, phase, detail=""):
        write_json(self.directory / "status.json", {
            "phase": phase, "detail": str(detail),
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        })

    def manifest(self):
        path = self.directory / "job.json"
        identity = {
            "version": GENERATION_VERSION, "precision": self.args.precision, "image_sha256": digest(self.image),
            "resolution": self.args.resolution, "steps": self.args.steps,
            "seed": self.args.seed, "tile_tokens": self.args.tile_tokens,
            "support_sha256": digest(self.support) if self.support else None,
            "upstream_commit": UPSTREAM_COMMIT, "model_revision": MODEL_REVISION,
            "dino_revision": DINO_REVISION, "sparse_decoder_revision": SPARSE_REVISION,
        }
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")) != identity:
                raise RuntimeError("Job inputs changed. Choose a fresh run directory.")
        else:
            if any(item.name != ".job.lock" for item in self.directory.iterdir()):
                raise RuntimeError("Use an empty run directory for a new job.")
            write_json(path, identity)

    def step(self, phase, script, arguments, expected):
        if expected.exists():
            print(f"{phase}: saved artifact found, resuming.")
            return
        self.status(phase)
        print(f"\n=== {phase} ===", flush=True)
        command = [sys.executable, "-u", str(ROOT / script), *map(str, arguments)]
        with (self.directory / f"{phase}.log").open("a", encoding="utf-8") as log:
            proc = subprocess.Popen(command, cwd=ROOT, env=self.env, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                    errors="replace", bufsize=1)
            try:
                for line in proc.stdout:
                    log.write(line)
                    log.flush()
                    print(line, end="", flush=True)
                code = proc.wait()
            except BaseException:
                proc.terminate()
                proc.wait()
                raise
        if code or not expected.is_file():
            raise RuntimeError(f"{phase} failed (exit {code}). Re-run the same job to resume.")

    def generation(self):
        args = self.args
        run = self.directory
        resolution = args.resolution
        base = run / "base_512"
        if self.support is None:
            base.mkdir(exist_ok=True)
            lowres = base / "latents_512.pt"
            common = ["--image", self.image, "--out", lowres, "--repo_dir", upstream_path(args),
                      "--official_all", "--quant", args.precision, "--steps", args.steps, "--seed", args.seed]
            stages = [("conditioning_512", base / ".trellis2_tmp" / "cond.pt"),
                      ("structure_512", base / ".trellis2_tmp" / "s1.pt"),
                      ("shape_latent_512", base / ".trellis2_tmp" / "s2.pt")]
            if resolution == 512:
                stages.append(("texture_latent_512", lowres))
            for number, (phase, expected) in enumerate(stages):
                self.step(phase, "generate_trellis2_xpu_v3.py",
                          [*common, "--_worker_stage", number], expected)
            self.step("pack_base", "highres/support.py", ["base", base, resolution],
                      base / "shape_512.pt")
            self.step("decode_base_shape", "highres/decode_native_xpu.py",
                      ["--stage", "shape", "--run_dir", base, "--resolution", 512,
                       "--tile_tokens", args.tile_tokens], base / "shape_voxels.pt")
        if resolution == 512:
            self.step("decode_texture_512", "highres/decode_native_xpu.py",
                      ["--stage", "texture", "--run_dir", base, "--resolution", 512,
                       "--tile_tokens", args.tile_tokens], base / "texture_voxels.pt")
            final_dir = base
        else:
            source = self.support if self.support else base / "shape_voxels.pt"
            self.step("support", "highres/support.py", ["highres", source, run, resolution],
                      run / f"T_{resolution}_support.pt")
            refinement = ["--image", self.image, "--run_dir", run, "--resolution", resolution,
                          "--steps", args.steps, "--seed", args.seed, "--quant", args.precision, "--offload"]
            self.step("conditioning_1024", "highres/refine_1024_xpu.py",
                      ["--stage", "cond", *refinement], run / "cond_1024.pt")
            for kind, latent in (("shape", f"shape_{resolution}.pt"),
                                 ("texture", f"latents_{resolution}.pt")):
                self.step(f"{kind}_refinement", "highres/refine_1024_xpu.py",
                          ["--stage", kind, *refinement], run / latent)
                self.step(f"{kind}_vae", "highres/decode_native_xpu.py",
                          ["--stage", kind, "--run_dir", run, "--resolution", resolution,
                           "--tile_tokens", args.tile_tokens], run / f"{kind}_voxels.pt")
            final_dir = run
        output = final_dir / f"T_native_{resolution}_pbr.glb"
        self.step("export", "highres/assemble_native_mesh.py", ["--run_dir", final_dir], output)
        validate_glb(output)
        self.status("complete", output)
        print(f"\nComplete: {output}")


def validate_glb(path: Path):
    import struct
    with path.open("rb") as file:
        header = file.read(12)
        if len(header) != 12:
            raise ValueError(f"Truncated GLB header: {path}")
        magic, version, size = struct.unpack("<4sII", header)
        if magic != b"glTF" or version != 2 or size != path.stat().st_size:
            raise ValueError(f"Invalid GLB header: {path}")
        length, chunk = struct.unpack("<I4s", file.read(8))
        if chunk != b"JSON":
            raise ValueError("GLB missing JSON chunk")
        doc = json.loads(file.read(length))
        length, chunk = struct.unpack("<I4s", file.read(8))
        start = file.tell()
        if chunk != b"BIN\0" or start + length != size:
            raise ValueError("Invalid GLB binary chunk")
        primitive = doc["meshes"][0]["primitives"][0]
        positions = doc["accessors"][primitive["attributes"]["POSITION"]]
        indices = doc["accessors"][primitive["indices"]]
        if not positions["count"] or not indices["count"] or indices["count"] % 3:
            raise ValueError("Mesh is empty or invalid")
    return {"vertices": positions["count"], "triangles": indices["count"] // 3,
            "bytes": size}


def generate(args):
    if args.steps < 1 or args.tile_tokens < 512:
        raise ValueError("Steps must be positive and tile budget at least 512.")
    if args.resolution == 512 and args.support_npz:
        raise ValueError("External high-resolution support is only used at 1024/1536.")
    job = Job(args)
    if not job.image.is_file():
        raise FileNotFoundError(job.image)
    job.directory.mkdir(parents=True, exist_ok=True)
    with job_lock(ROOT), job_lock(job.directory):
        job.manifest()
        try:
            prepare_upstream(args)
            check_gpu()
            compile_orientation()
            if args.resolution > 512:
                verify_highres_weights(Path(args.weights_dir).resolve())
            job.generation()
        except BaseException as exc:
            job.status("failed", str(exc))
            raise


def main():
    parser = argparse.ArgumentParser(description="DrawGrad 3D - low-memory image-to-PBR-mesh pipeline")
    parser.add_argument("--version", action="version", version=VERSION)
    commands = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--resolution", type=int, choices=(512, 1024, 1536), default=512)
    common.add_argument("--upstream", default=str(ROOT / "TRELLIS.2"))
    common.add_argument("--weights-dir", default=str(HIGHRES / "weights"))
    prep = commands.add_parser("prepare", parents=[common], help="Fetch pinned models and build CPU assembler.")
    prep.add_argument("--offline", action="store_true", help="Verify using existing model cache.")
    prep.add_argument("--support-only", action="store_true", help="Skip base generator weights for supplied support.")
    prep.set_defaults(action=prepare)
    gen = commands.add_parser("generate", parents=[common], help="Generate or resume an isolated job.")
    gen.add_argument("--precision", "--quant", choices=("int8", "bf16"), default="int8",
                     help="Flow weights. Both modes use BF16 compute on XPU.")
    gen.add_argument("--image", required=True)
    gen.add_argument("--run-dir", required=True)
    gen.add_argument("--steps", type=int, default=12)
    gen.add_argument("--seed", type=int, default=42)
    gen.add_argument("--tile-tokens", type=int, default=180000)
    gen.add_argument("--support-npz", help="Optional trusted benchmark or custom latent support.")
    gen.set_defaults(action=generate, offline=True)
    inspect = commands.add_parser("inspect", help="Check GLB structure and report mesh counts.")
    inspect.add_argument("file", type=Path)
    inspect.set_defaults(action=lambda args: print(json.dumps(validate_glb(args.file), indent=2)))
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        print(f"DrawGrad 3D: {error}", file=sys.stderr)
        raise SystemExit(1)




