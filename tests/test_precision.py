import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import drawgrad as dg


class PrecisionTests(unittest.TestCase):
    def test_routes(self):
        for resolution in (512,1024,1536):
            for precision in ("bf16","int8"):
                with self.subTest(resolution=resolution, precision=precision), tempfile.TemporaryDirectory() as tmp:
                    cli = ["drawgrad.py","generate","--precision",precision,"--resolution",str(resolution),
                           "--image",__file__,"--run-dir",tmp]
                    with patch.object(sys,"argv",cli), patch.object(dg,"generate") as entry:
                        dg.main()
                    args = entry.call_args.args[0]
                    job = dg.Job(args)
                    job.manifest()
                    with patch.object(job,"step") as step, patch.object(dg,"validate_glb"):
                        job.generation()
                    flows = [call.args[2] for call in step.call_args_list
                             if call.args[1] in ("generate_trellis2_xpu_v3.py","highres/refine_1024_xpu.py")]
                    self.assertEqual(len(flows),4 if resolution==512 else 6)
                    for flags in flows:
                        self.assertEqual(flags[flags.index("--quant")+1],precision)
                    args.precision = "bf16" if precision=="int8" else "int8"
                    with self.assertRaises(RuntimeError):
                        dg.Job(args).manifest()
