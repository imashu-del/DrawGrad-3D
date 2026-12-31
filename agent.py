"""Local stdio tools for the DrawGrad 3D agent."""
import json
import os
from pathlib import Path
import re
import subprocess
import threading
from typing import Literal
import uuid

from mcp.server.fastmcp import FastMCP
from drawgrad import ROOT, validate_glb, write_json

mcp = FastMCP("DrawGrad 3D")
INBOX = ROOT / "inputs"
RUNS = ROOT / "runs" / "agent"
ENGINE = ROOT / ".venv" / "Scripts" / "python.exe"
lock = threading.Lock()
active = None


def directory(job_id):
    if not re.fullmatch("[a-f0-9]{32}", job_id):
        raise ValueError("Expected a DrawGrad job ID")
    path = RUNS / job_id
    if path.resolve().parent != RUNS.resolve() or not (path / "request.json").is_file():
        raise ValueError("Unknown job")
    return path


def image_path(image):
    if not re.fullmatch(r"[A-Za-z0-9_ -][A-Za-z0-9_. -]*\.(png|jpg|jpeg|webp)", image, re.I):
        raise ValueError("Use a simple image filename from inputs/")
    path = (INBOX / image).resolve()
    if path.parent != INBOX.resolve() or not path.is_file():
        raise ValueError("Image unavailable in inputs/")
    return path


def launch(request, job_id):
    global active
    with lock:
        if active and active[1].poll() is None:
            raise RuntimeError("GPU busy with job " + active[0])
        if not ENGINE.is_file():
            raise RuntimeError("Run install.ps1 and prepare first")
        image = image_path(request["image"])
        folder = RUNS / job_id
        folder.mkdir(parents=True, exist_ok=True)
        if not (folder / "request.json").exists():
            write_json(folder / "request.json", request)
        cmd = [str(ENGINE), "-u", str(ROOT / "drawgrad.py"), "generate",
               "--image", str(image), "--run-dir", str(folder / "work")]
        for key in ("precision", "resolution", "steps", "seed"):
            cmd.extend(["--" + key, str(request[key])])
        env = dict(os.environ)
        env.setdefault("HF_HUB_CACHE", str(ROOT / ".model-cache"))
        with (folder / "agent.log").open("ab") as log:
            proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=subprocess.STDOUT)
        active = job_id, proc
        return {"job_id": job_id, "state": "started", **request}


@mcp.tool()
def generate_mesh(image: str, precision: Literal["int8", "bf16"] = "int8",
                  resolution: Literal[512, 1024, 1536] = 512, steps: int = 12, seed: int = 42) -> dict:
    """Start one local GPU job from a filename in inputs/. Poll mesh_status. High resolutions are experimental."""
    if not 1 <= steps <= 50 or not 0 <= seed < 2**31:
        raise ValueError("Use 1–50 steps and a nonnegative 31-bit seed")
    return launch(dict(image=image, precision=precision, resolution=resolution,
                       steps=steps, seed=seed), uuid.uuid4().hex)


@mcp.tool()
def mesh_status(job_id: str) -> dict:
    """Check progress. Returns structural mesh counts and local path on success."""
    folder = directory(job_id)
    work = folder / "work"
    request = json.loads((folder / "request.json").read_text(encoding="utf8"))
    path = work / "status.json"
    status = json.loads(path.read_text(encoding="utf8")) if path.exists() else {}
    phase = status.get("phase", "starting")
    result = {"job_id": job_id, "phase": phase, **request}
    if active and active[0] == job_id and active[1].poll() is None:
        return dict(result, state="running")
    if phase == "complete":
        output = Path(status["detail"]).resolve()
        if not output.is_relative_to(work.resolve()) or output.suffix != ".glb":
            raise ValueError("Invalid job artifact")
        return dict(result, state="complete", output=str(output), mesh=validate_glb(output))
    state = "failed" if phase == "failed" or (active and active[0] == job_id) else "unknown"
    return dict(result, state=state, log=str(folder / "agent.log"))


@mcp.tool()
def resume_mesh(job_id: str) -> dict:
    """Resume a stopped job using the saved settings. Check for active workers after a host restart."""
    folder = directory(job_id)
    if mesh_status(job_id)["state"] in ("complete", "running"):
        raise ValueError("Job already running or completed")
    return launch(json.loads((folder / "request.json").read_text(encoding="utf8")), job_id)


if __name__ == "__main__":
    INBOX.mkdir(exist_ok=True)
    mcp.run(transport="stdio")
