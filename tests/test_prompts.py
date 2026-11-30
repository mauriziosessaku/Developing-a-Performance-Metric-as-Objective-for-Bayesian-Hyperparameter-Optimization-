import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_prompts_are_verbatim_copies_of_the_notebook():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "extract_prompts.py"), "--check"])
    assert r.returncode == 0, "src/naranjo_bo/prompts.py differs from the notebook; run scripts/extract_prompts.py"
