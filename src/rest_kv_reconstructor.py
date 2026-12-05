"""
ReST-KV + Landmark Pinning for VAULT-v3-PRIMAL (arXiv:2605.08840 inspired).

Combines VAULT's 2-tier FNV-1a strict-ID / Hop-2 shingle pinning (`LandmarkPinManager`)
with log-mass-weighted virtual KV reconstruction (`ReSTKVReconstructor`) over evicted
segments, preserving both softmax key norm and evicted chunk probability mass.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

try:
    from src.vault_v3_model import _extract_norm_shingles, _norm_shingle_bytes_from_raw
except ImportError:
    import re

    def _norm_shingle_bytes_from_raw(raw: bytes, cap: int = 4096) -> bytes:
        s = raw[:cap].decode("utf-8", errors="ignore").lower()
        return re.sub(r"[^a-z0-9_\-]+", " ", s).strip().encode("ascii", errors="ignore")

    def _extract_norm_shingles(norm: bytes, max_out: int = 2048) -> List[int]:
        out: List[int] = []
        for tok in norm.split(b" "):
            if not tok:
                continue
            has_a = any(97 <= b <= 122 for b in tok)
            has_d = any(48 <= b <= 57 or b == 95 for b in tok)
            if has_a and has_d and len(tok) >= 3:
                out.append(3)
        return out


class LandmarkPinManager:
    """Protects system sinks, Tier-A strict-ID shingle tokens, and Hop-2 pivot spans from eviction."""

    def __init__(self, n_sink: int = 8, max_pins: int = 256) -> None:
        self.n_sink = int(n_sink)
        self.max_pins = int(max_pins)

    @staticmethod
    def _has_tier_a_shingle(text: str) -> bool:
        norm = _norm_shingle_bytes_from_raw(text.encode("utf-8", errors="ignore"), cap=512)
        if not norm:
            return False
        shingles = _extract_norm_shingles(norm, max_out=32)
        return any((h & 3) in (1, 3) for h in shingles)

    def build_pin_mask(
        self,
        seq_len: int,
        token_texts: Optional[Sequence[str]] = None,
        hop2_spans: Optional[Sequence[Tuple[int, int]]] = None,
        device: str | torch.device = "cpu",
    ) -> torch.Tensor:
        mask = torch.zeros(seq_len, dtype=torch.bool, device=device)
        pinned = 0

        # 1. System-prefix attention sinks
        sink_end = min(self.n_sink, seq_len, self.max_pins)
        if sink_end > 0:
            mask[:sink_end] = True
            pinned += sink_end

        # 2. Explicit Hop-2 bridge spans
        if hop2_spans:
            for start, end in hop2_spans:
                for pos in range(max(0, start), min(seq_len, end)):
                    if pinned >= self.max_pins:
                        break
                    if not mask[pos]:
                        mask[pos] = True
                        pinned += 1

        # 3. Tier-A strict-ID shingle scan over tokens & contiguous word runs
        if token_texts is not None and pinned < self.max_pins:
            n_tok = min(seq_len, len(token_texts))
            i = 0
            while i < n_tok and pinned < self.max_pins:
                tok = token_texts[i]
                # Group adjacent non-whitespace tokens forming compound IDs like "PROJ-9921-KRONOS"
                if tok and not tok[0].isspace():
                    j = i + 1
                    buf = [tok]
                    while j < n_tok and j - i < 8 and token_texts[j] and not token_texts[j][0].isspace():
                        tj = token_texts[j]
                        if (
                            self._has_tier_a_shingle(tok)
                            or "-" in tok
                            or "_" in tok
                            or "-" in tj
                            or "_" in tj
                            or any(c.isdigit() for c in tj)
                        ):
                            buf.append(tj)
                            j += 1
                        else:
                            break
                    span_text = "".join(buf)
                    if self._has_tier_a_shingle(span_text):
                        for pos in range(i, j):
                            if pinned >= self.max_pins:
                                break
                            if not mask[pos]:
                                mask[pos] = True
                                pinned += 1
                        i = j
                        continue
                elif self._has_tier_a_shingle(tok):
                    if not mask[i]:
                        mask[i] = True
                        pinned += 1
                i += 1
        return mask


@dataclass
class ReSTKVOutput:
    k: torch.Tensor
    v: torch.Tensor
    kv_bias: Optional[torch.Tensor]  # [B, G, 1, N_total] additive logit offset or None
    keep_indices: torch.Tensor
    stats: Dict[str, float]


class ReSTKVReconstructor:
    """Compresses evicted KV spans into norm-preserving, log-mass-calibrated virtual KV slots."""

    def __init__(self, n_virtual: int = 64, recent_window: int = 128, jensen_alpha: float = 0.85) -> None:
        self.n_virtual = int(n_virtual)
        self.recent_window = int(recent_window)
        self.jensen_alpha = float(jensen_alpha)

    @torch.no_grad()
    def reconstruct(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        importance: torch.Tensor,
        pin_mask: Optional[torch.Tensor] = None,
        keep_ratio: float = 0.25,
        n_virtual: Optional[int] = None,
        hard_evict_only: bool = False,
    ) -> ReSTKVOutput:
        """
        Inputs:
          k, v       : [B, G, L, D]
          importance : [B, G, L] or [L]
          pin_mask   : optional bool [L]
        """
        bsz, n_kv, seq_len, head_dim = k.shape
        dev = k.device
        dt = k.dtype
        nv = self.n_virtual if n_virtual is None else int(n_virtual)

        if importance.dim() == 1:
            imp_g = importance.view(1, 1, seq_len).expand(bsz, n_kv, seq_len).float()
        elif importance.dim() == 2:
            imp_g = importance.unsqueeze(1).expand(bsz, n_kv, seq_len).float()
        else:
            imp_g = importance.float()

        imp_tok = imp_g.mean(dim=(0, 1))
        if pin_mask is None:
            pin_mask = torch.zeros(seq_len, dtype=torch.bool, device=dev)
        else:
            pin_mask = pin_mask.to(device=dev, dtype=torch.bool)

        keep_mask = pin_mask.clone()
        rec_start = max(0, seq_len - self.recent_window)
        keep_mask[rec_start:] = True

        target_keep = max(int(keep_mask.sum().item()), min(seq_len, int(round(seq_len * keep_ratio))))
        rem_slots = target_keep - int(keep_mask.sum().item())
        if rem_slots > 0:
            cand_scores = imp_tok.masked_fill(keep_mask, float("-inf"))
            top_extra = torch.topk(cand_scores, k=rem_slots, largest=True).indices
            keep_mask[top_extra] = True

        keep_idx = keep_mask.nonzero(as_tuple=False).squeeze(1)
        k_kept = k.index_select(2, keep_idx)
        v_kept = v.index_select(2, keep_idx)
        evict_idx = (~keep_mask).nonzero(as_tuple=False).squeeze(1)
        n_evict = int(evict_idx.numel())

        if hard_evict_only or nv <= 0 or n_evict == 0:
            stats = {
                "seq_len": float(seq_len),
                "kept_tokens": float(keep_idx.numel()),
                "virtual_tokens": 0.0,
                "evicted_tokens": float(n_evict),
                "compression_ratio": float(seq_len) / max(1.0, float(keep_idx.numel())),
            }
            return ReSTKVOutput(k=k_kept, v=v_kept, kv_bias=None, keep_indices=keep_idx, stats=stats)

        n_c = min(nv, n_evict)
        k_ev = k.index_select(2, evict_idx).float()
        v_ev = v.index_select(2, evict_idx).float()
        imp_ev = imp_g.index_select(2, evict_idx).clamp(-20.0, 20.0)

        # Assign evicted tokens to n_c contiguous temporal summary buckets (vectorized on GPU)
        pos_arange = torch.arange(n_evict, device=dev, dtype=torch.long)
        bucket = torch.clamp((pos_arange * n_c) // n_evict, max=n_c - 1)  # [n_evict]
        counts = torch.bincount(bucket, minlength=n_c).float().clamp(min=1.0)  # [n_c]

        # Normalized importance weights within each bucket: exp(imp) / sum_in_bucket exp(imp)
        w_unnorm = torch.exp(imp_ev - imp_ev.amax(dim=-1, keepdim=True))  # [B, G, n_evict]
        b_idx_scalar = bucket.view(1, 1, n_evict).expand(bsz, n_kv, n_evict)
        w_sum = torch.zeros(bsz, n_kv, n_c, device=dev, dtype=torch.float32)
        w_sum.scatter_add_(2, b_idx_scalar, w_unnorm)
        w_norm = w_unnorm / w_sum.gather(2, b_idx_scalar).clamp(min=1e-9)  # [B, G, n_evict]

        b_idx_d = bucket.view(1, 1, n_evict, 1).expand(bsz, n_kv, n_evict, head_dim)
        k_virt = torch.zeros(bsz, n_kv, n_c, head_dim, device=dev, dtype=torch.float32)
        v_virt = torch.zeros(bsz, n_kv, n_c, head_dim, device=dev, dtype=torch.float32)
        k_virt.scatter_add_(2, b_idx_d, k_ev * w_norm.unsqueeze(-1))
        v_virt.scatter_add_(2, b_idx_d, v_ev * w_norm.unsqueeze(-1))

        # Preserve expected key L2 norm per virtual slot so key-query dot magnitudes stay calibrated
        k_ev_norm = k_ev.norm(dim=-1) * w_norm  # [B, G, n_evict]
        mean_r = torch.zeros(bsz, n_kv, n_c, device=dev, dtype=torch.float32)
        mean_r.scatter_add_(2, b_idx_scalar, k_ev_norm)
        kv_r = k_virt.norm(dim=-1).clamp(min=1e-6)
        k_virt = k_virt * (mean_r / kv_r).unsqueeze(-1)

        k_out = torch.cat([k_kept, k_virt.to(dt)], dim=2)
        v_out = torch.cat([v_kept, v_virt.to(dt)], dim=2)

        bias_kept = torch.zeros(bsz, n_kv, 1, int(keep_idx.numel()), device=dev, dtype=torch.float32)
        log_mult = (self.jensen_alpha * torch.log(counts)).view(1, 1, 1, n_c).expand(bsz, n_kv, 1, n_c)
        kv_bias = torch.cat([bias_kept, log_mult], dim=-1)

        total_tokens = int(keep_idx.numel()) + n_c
        stats = {
            "seq_len": float(seq_len),
            "kept_tokens": float(keep_idx.numel()),
            "virtual_tokens": float(n_c),
            "evicted_tokens": float(n_evict),
            "compression_ratio": float(seq_len) / max(1.0, float(total_tokens)),
        }
        return ReSTKVOutput(k=k_out, v=v_out, kv_bias=kv_bias, keep_indices=keep_idx, stats=stats)


def sdpa_with_kv_bias(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    GQA-aware SDPA wrapper honoring optional additive `kv_bias` `[B, G, 1, N_kv]`.
    q: [B, n_q_heads, T_q, D], k/v: [B, n_kv_heads, N_kv, D].
    """
    n_q = q.shape[1]
    n_kv = k.shape[1]
    assert n_q % n_kv == 0
    rep = n_q // n_kv
    k_e = k if rep == 1 else k.repeat_interleave(rep, dim=1)
    v_e = v if rep == 1 else v.repeat_interleave(rep, dim=1)
    attn_mask = None
    if kv_bias is not None:
        b_e = kv_bias if rep == 1 else kv_bias.repeat_interleave(rep, dim=1)
        attn_mask = b_e.to(dtype=q.dtype)
    return F.scaled_dot_product_attention(q, k_e, v_e, attn_mask=attn_mask)
