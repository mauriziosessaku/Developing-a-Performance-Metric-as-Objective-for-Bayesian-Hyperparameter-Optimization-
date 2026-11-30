"""Regenerate the baseline run (GPT-5.2, T = 0) with the OpenAI Batch API.

Mirrors notebooks/naranjo_bo_pipeline.ipynb, cell 5, using the verbatim prompts in src/naranjo_bo/prompts.py.
Requires OPENAI_API_KEY. Model outputs are not deterministic and the 'gpt-5.2' alias may resolve to a newer
snapshot than the one used in the study (gpt-5.2-2025-12-11), so a rerun will differ from
data/model_outputs/baseline_T0_723.csv. The judge rating step of the notebook is not repeated (see data/README.md).

    python scripts/generate_baseline.py build  --out work/            # write the JSONL request file
    python scripts/generate_baseline.py submit --out work/            # upload and start the batch
    python scripts/generate_baseline.py fetch  --out work/            # wait, download and parse -> work/baseline_rerun.csv
"""
import argparse
import json
import os
import re
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from naranjo_bo.data import load  # noqa: E402
from naranjo_bo.prompts import BASELINE_PROMPTS, BASELINE_SYSTEM, BASELINE_USER  # noqa: E402

MODEL = os.environ.get("NARANJO_MODEL", "gpt-5.2")


def build(out):
    cases = load("cases", corrected=False)
    path = os.path.join(out, "batch_input.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for _, row in cases.iterrows():
            for q, prompt in BASELINE_PROMPTS.items():
                f.write(json.dumps({
                    "custom_id": f"{row['CASE_ID']}__q{q}",
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": {"model": MODEL, "temperature": 0, "messages": [
                        {"role": "system", "content": BASELINE_SYSTEM.format(drug=row["Drug_Name"], event=row["PT"])},
                        {"role": "user", "content": BASELINE_USER.format(case_text=row["narrative_clean"],
                                                                         prompt_text=prompt)}]},
                }) + "\n")
    print(f"wrote {path} ({len(cases) * len(BASELINE_PROMPTS)} requests)")


def submit(out):
    from openai import OpenAI
    client = OpenAI()
    with open(os.path.join(out, "batch_input.jsonl"), "rb") as f:
        file_obj = client.files.create(file=f, purpose="batch")
    batch = client.batches.create(input_file_id=file_obj.id, endpoint="/v1/chat/completions", completion_window="24h")
    open(os.path.join(out, "batch_id.txt"), "w").write(batch.id)
    print(f"submitted {batch.id}")


def parse(content, q):
    """Same parsing as the study: missing score -> 0, missing 'Reasoning:' -> whole reply."""
    s = re.search(r"Score:\s*(-?\d+)", content)
    r = re.search(r"Reasoning:\s*(.*)", content, re.DOTALL)
    return {f"q{q}_score": int(s.group(1)) if s else 0, f"q{q}_reasoning": r.group(1).strip() if r else content}


def fetch(out, interval=60):
    from openai import OpenAI
    client = OpenAI()
    batch_id = open(os.path.join(out, "batch_id.txt")).read().strip()
    while True:
        batch = client.batches.retrieve(batch_id)
        print(f"status={batch.status} completed={batch.request_counts.completed}/{batch.request_counts.total}")
        if batch.status in ("completed", "failed", "expired", "cancelled"):
            break
        time.sleep(interval)
    if batch.status != "completed":
        raise SystemExit(f"batch ended with status {batch.status}")
    text = client.files.content(batch.output_file_id).text
    open(os.path.join(out, "batch_output.jsonl"), "w", encoding="utf-8").write(text)
    rows, snapshots = {}, set()
    for line in text.splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        cid, qtag = rec["custom_id"].rsplit("__", 1)
        q = int(qtag[1:])
        d = rows.setdefault(int(cid), {"CASE_ID": int(cid)})
        if rec.get("error"):
            d.update({f"q{q}_score": 0, f"q{q}_reasoning": f"API error: {rec['error']}"})
        else:
            body = rec["response"]["body"]
            snapshots.add(body.get("model"))
            d.update(parse(body["choices"][0]["message"]["content"], q))
    res = load("cases", corrected=False).merge(pd.DataFrame(rows.values()), on="CASE_ID", how="left")
    path = os.path.join(out, "baseline_rerun.csv")
    res.to_csv(path, index=False)
    print(f"wrote {path}; model snapshot(s): {sorted(s for s in snapshots if s)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["build", "submit", "fetch"])
    ap.add_argument("--out", default="work")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    {"build": build, "submit": submit, "fetch": fetch}[a.step](a.out)
