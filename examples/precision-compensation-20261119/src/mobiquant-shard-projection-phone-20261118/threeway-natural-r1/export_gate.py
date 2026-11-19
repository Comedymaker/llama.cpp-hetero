"""Export scored full128 routers after proving compatibility with the phone pack."""
import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import torch

NAMES = ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")
PROJS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
RUNS = {"autoround-v2-projection-router3-avg3-s3-full128-20261119": 3,
        "autoround-v2-projection-router2-avg3-s5-full128-20261119": 2}
ORIGINAL = "autoround-v2-projection-router3-avg3-s2-20261118"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, help="full128 training run directory")
    p.add_argument("out", type=Path, help="new output directory")
    a = p.parse_args()
    run = a.run.resolve(strict=True)
    check(run.name in RUNS, "unexpected full128 run")
    stages = RUNS[run.name]
    checkpoint = run / "full-run-r1"
    original = run.parent / ORIGINAL / "full-run-r1" / "frozen-source"
    source = checkpoint / "frozen-source"
    scored = json.loads((run / "ppl-r1" / "complete.json").read_text())
    router_path = checkpoint / "router_parameters.pth"
    router_hash = sha(router_path)
    check(scored["target_bits"] == 3.0 and scored["router_sha256"] == router_hash,
          "router does not match scored 3-bit checkpoint")

    # Check every projection before creating any output. The phone base and
    # residual files were generated from the original run's frozen sources.
    for layer in range(8, 32):
        current = json.loads((source / f"layer{layer}-before.json").read_text())["projections"]
        baseline = json.loads((original / f"layer{layer}-before.json").read_text())["projections"]
        keys = {("self_attn" if i < 4 else "mlp") + "." + proj for i, proj in enumerate(PROJS)}
        check(set(current) == set(baseline) == keys, f"projection coverage L{layer}")
        for key in sorted(keys):
            x, y = current[key], baseline[key]
            for field in ("weight_key", "saved_q2_sha256", "saved_scale_sha256"):
                check(x[field] == y[field], f"{field} mismatch L{layer} {key}")
            for stage in range(1, stages + 1):
                field = f"frozen_inc{stage}"
                check(x["frozen_endpoints"][field] == y["frozen_endpoints"][field],
                      f"{field} mismatch L{layer} {key}")
    print("VERIFIED_PHONE_PACK_PROOFS", 24 * len(PROJS), flush=True)

    torch.set_num_threads(2)
    router = torch.load(router_path, map_location="cpu", weights_only=True, mmap=True)
    check(set(router) == set(range(8, 32)), "incomplete tail router")
    a.out.mkdir(parents=True, exist_ok=False)
    records = []
    for layer in range(8, 32):
        for i, (tag, proj) in enumerate(zip(NAMES, PROJS)):
            key = ("self_attn" if i < 4 else "mlp") + "." + proj
            first = router[layer][key + ".Mask_Router.router.0.weight"].float()
            second = router[layer][key + ".Mask_Router.router.1.weight"].float()
            check(first.shape == (2048, 4096) and second.shape == (32 * stages, 2048),
                  f"router shape L{layer} {key}")
            folded = (second @ first).reshape(32, stages, 4096)
            padded = torch.zeros((32, 3, 4096), dtype=torch.float32)
            padded[:, :stages, :] = folded
            path = a.out / f"layer{layer}.{tag}.gatefp32"
            with path.open("xb") as f:
                f.write(struct.pack("<8sIIIIff", b"ZXGATE3\0", 1, layer, 4096, 96, 0., 0.))
                np.asarray(padded.numpy(), dtype="<f4").tofile(f)
            check(path.stat().st_size == 32 + 96 * 4096 * 4, f"gate size {path}")
            records.append(dict(file=path.name, sha256=sha(path), layer=layer, projection=proj))
            print("EXPORTED", layer, tag, flush=True)
    manifest = dict(training_run=str(run), target_bits=3.0, stages=stages,
                    router_sha256=router_hash, phone_pack_run=ORIGINAL,
                    verified_projections=24 * len(PROJS), files=records)
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (a.out / "SHA256SUMS").write_text(
        "".join(f'{r["sha256"]}  {r["file"]}\n' for r in records)
        +f'{sha(a.out/"manifest.json")}  manifest.json\n', encoding="ascii")
    print("COMPLETE_GATE_EXPORT", len(records), flush=True)


if __name__ == "__main__":
    main()
