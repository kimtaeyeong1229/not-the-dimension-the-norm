
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

@dataclass(frozen=True)
class Treatment:
    id: int
    name: str
    uv_treatment: str
    s_treatment: str
    p_treatment: str

TREATMENTS = [
    Treatment(1, "O1_baseline",                       uv_treatment="svd_prior",   s_treatment="svd_prior",          p_treatment="random_gauss"),
    Treatment(2, "O2_s_diag_random_gauss",            uv_treatment="svd_prior",   s_treatment="diag_random_gauss",  p_treatment="random_gauss"),
    Treatment(3, "O3_s_diag_uniform_mean",            uv_treatment="svd_prior",   s_treatment="diag_uniform_mean",  p_treatment="random_gauss"),
    Treatment(4, "O4_uv_orth",                        uv_treatment="orth_random", s_treatment="svd_prior",          p_treatment="random_gauss"),
    Treatment(5, "O5_uv_orth_s_diag_random_gauss",    uv_treatment="orth_random", s_treatment="diag_random_gauss",  p_treatment="random_gauss"),
    Treatment(6, "O6_uv_orth_s_diag_uniform_mean",    uv_treatment="orth_random", s_treatment="diag_uniform_mean",  p_treatment="random_gauss"),
    Treatment(7, "P2_p_orth",                         uv_treatment="svd_prior",   s_treatment="svd_prior",          p_treatment="orth_random"),
    Treatment(8, "P3_p_diag_random_gauss",            uv_treatment="svd_prior",   s_treatment="svd_prior",          p_treatment="diag_random_gauss"),
]

TREATMENTS_BY_ID = {t.id: t for t in TREATMENTS}
TREATMENTS_BY_NAME = {t.name: t for t in TREATMENTS}

def get_treatment(spec) -> Treatment:
    if isinstance(spec, int):
        return TREATMENTS_BY_ID[spec]
    if isinstance(spec, str) and spec.isdigit():
        return TREATMENTS_BY_ID[int(spec)]
    return TREATMENTS_BY_NAME[spec]

def _stiefel_uniform(rows: int, cols: int, gen: torch.Generator) -> torch.Tensor:
    A = torch.randn(rows, cols, generator=gen)
    Q, R = torch.linalg.qr(A)
    d = torch.sign(torch.diag(R))
    d[d == 0] = 1
    return Q * d.unsqueeze(0)

def make_uv(
    W: torch.Tensor,
    rank: int,
    treatment: str,
    gen: Optional[torch.Generator] = None,
):
    d_out, d_in = W.shape

    if treatment == "svd_prior":
        Wf = W.detach().to(torch.float32).cpu()
        U_full, _S_full, Vt_full = torch.linalg.svd(Wf, full_matrices=False)
        U = U_full[:, :rank].contiguous()
        Vt = Vt_full[:rank, :].contiguous()
        return U, Vt

    if treatment == "orth_random":
        if gen is None:
            gen = torch.Generator().manual_seed(0)
        U = _stiefel_uniform(d_out, rank, gen)
        V = _stiefel_uniform(d_in, rank, gen)
        Vt = V.transpose(0, 1).contiguous()
        return U, Vt

    raise ValueError(f"Unknown uv_treatment: {treatment!r}")

def make_s(
    s_full: torch.Tensor,
    rank: int,
    treatment: str,
    gen: Optional[torch.Generator] = None,
) -> torch.Tensor:
    s = s_full[:rank].to(torch.float32).cpu()

    if treatment == "svd_prior":
        return torch.diag(s)

    if treatment == "diag_random_gauss":
        if gen is None:
            gen = torch.Generator().manual_seed(0)
        diag = torch.randn(rank, generator=gen)
        return torch.diag(diag)

    if treatment == "diag_uniform_mean":
        c = float(s.mean().item())
        diag = torch.full((rank,), c, dtype=torch.float32)
        return torch.diag(diag)

    raise ValueError(f"Unknown s_treatment: {treatment!r}")

def make_p(
    treatment: str,
    u: int,
    rank: int,
    gen: torch.Generator,
) -> torch.Tensor:
    if treatment == "random_gauss":
        return torch.randn(u, rank, rank, generator=gen)

    if treatment == "orth_random":
        out = torch.empty(u, rank, rank, dtype=torch.float32)
        for a in range(u):
            out[a] = _stiefel_uniform(rank, rank, gen)
        return out

    if treatment == "diag_random_gauss":
        out = torch.zeros(u, rank, rank, dtype=torch.float32)
        for a in range(u):
            diag = torch.randn(rank, generator=gen)
            out[a].diagonal().copy_(diag)
        return out

    raise ValueError(f"Unknown p_treatment: {treatment!r}")
