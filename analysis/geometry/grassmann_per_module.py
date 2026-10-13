"""Per-module Grassmann geodesic distance / subspace overlap between SVD frames and random orthogonal frames.

Reproduces the one-off script behind paper Table 5.4, but saves per-module values.
Also draws the dense-M samples (unused) to keep the RNG stream identical to the original.
"""
import torch, math, json, os, statistics as st
from transformers import AutoModelForCausalLM

TARGETS = ["q_proj","k_proj","v_proj","o_proj","up_proj","down_proj","gate_proj"]
DMAX = (math.pi/2)*math.sqrt(2)          # r=2 Grassmann geodesic max
OUT = os.path.join(os.path.dirname(__file__), "grassmann_per_module.json")

def angles(A,B):
    s = torch.linalg.svdvals(A.T@B).clamp(0,1)
    th = torch.arccos(s)
    return float(th.square().sum().sqrt()), float(s.square().mean())

def mtype_of(name):
    for t in TARGETS:
        if t in name: return t
    return "?"

def main():
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-0.5B-Instruct", torch_dtype=torch.float32)
    g = torch.Generator(device="cpu").manual_seed(42)
    recs = []
    with torch.no_grad():
        for n,p in model.named_parameters():
            if p.ndim==2 and "weight" in n and any(t in n for t in TARGETS):
                W = p.data; m,k = W.shape
                U,_,_ = torch.linalg.svd(W, full_matrices=False)
                U2 = U[:,:2]
                Q,_ = torch.linalg.qr(torch.randn(m,2,generator=g))
                d,ov = angles(U2,Q)
                _ = torch.randn(W.shape, generator=g)   # keeps the original RNG stream
                recs.append({"name":n,"mtype":mtype_of(n),"m":m,"k":k,
                             "d_ratio":d/DMAX,"overlap":ov,"chance":2.0/m})
    json.dump(recs, open(OUT,"w"), indent=1)
    dr=[r["d_ratio"] for r in recs]; ov=[r["overlap"] for r in recs]
    ch=[r["chance"] for r in recs]
    print(f"modules {len(recs)}")
    print(f"D_geo/D_max mean {st.mean(dr):.4f} (min {min(dr):.4f})   [original 0.9681 / 0.8667]")
    print(f"overlap cos^2 mean {st.mean(ov):.5f}  chance mean(r/m) {st.mean(ch):.5f}"
          f"   [original 0.00571 / 0.00554]")
    print("m per module type:", sorted({(r['mtype'],r['m']) for r in recs}))

if __name__ == "__main__":
    main()
