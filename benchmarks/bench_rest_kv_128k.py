import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rest_kv_reconstructor import LandmarkPinManager, ReSTKVReconstructor, sdpa_with_kv_bias


def main():
    assert torch.cuda.is_available(), "RX 9060 XT ROCm GPU required"
    dev = "cuda"
    bsz, n_kv, n_q, head_dim = 1, 4, 16, 64
    dtype = torch.bfloat16

    print("=== VAULT-v3-PRIMAL ReST-KV + Landmark Pinning RX 9060 XT Benchmark ===")
    pin_mgr = LandmarkPinManager(n_sink=8, max_pins=128)
    rec = ReSTKVReconstructor(n_virtual=64, recent_window=128, jensen_alpha=0.85)

    for seq_len in (32768, 65536, 131072):
        torch.manual_seed(seq_len)
        k = (torch.randn(bsz, n_kv, seq_len, head_dim, device=dev, dtype=torch.float32) * 0.35).to(dtype)
        v = (torch.randn(bsz, n_kv, seq_len, head_dim, device=dev, dtype=torch.float32) * 0.35).to(dtype)

        # Coherent segment blocks across long context + planted deep landmark needle at L // 3
        seg_size = 512
        seg_id = torch.arange(seq_len, device=dev) // seg_size
        k_bias_s = torch.sin(seg_id.float() * 0.7).view(1, 1, seq_len, 1) * 0.45
        v_bias_s = torch.cos(seg_id.float() * 0.7).view(1, 1, seq_len, 1) * 0.45
        k[:, :, :, :8] += k_bias_s.to(dtype)
        v[:, :, :, :16] += v_bias_s.to(dtype)

        needle_pos = seq_len // 3
        needle_key = F.normalize(torch.randn(1, n_kv, 1, head_dim, device=dev, dtype=torch.float32), dim=-1) * 2.5
        needle_val = torch.randn(1, n_kv, 1, head_dim, device=dev, dtype=torch.float32) * 3.0
        k[:, :, needle_pos : needle_pos + 1, :] = needle_key.to(dtype)
        v[:, :, needle_pos : needle_pos + 1, :] = needle_val.to(dtype)

        # Query batch: 15 topical queries + 1 needle query aligned to needle_key
        q = (torch.randn(bsz, n_q, 16, head_dim, device=dev, dtype=torch.float32) * 0.4).to(dtype)
        q[:, :, -1:, :] = needle_key.repeat_interleave(n_q // n_kv, dim=1).to(dtype)

        # Build pin mask with sparse text anchors (system sink + needle token ID)
        pin_mask = pin_mgr.build_pin_mask(seq_len, hop2_spans=[(needle_pos, needle_pos + 2)], device=dev)
        # Importance proxy has moderate SNR (noisy online proxy, needle slightly buried without pinning!)
        k_exp = k.repeat_interleave(n_q // n_kv, dim=1)
        scores = torch.matmul(q[:, :, :-1, :].float(), k_exp.float().transpose(-1, -2)) / (head_dim ** 0.5)
        imp = scores.mean(dim=2).view(bsz, n_kv, n_q // n_kv, seq_len).mean(dim=2)
        imp[:, :, needle_pos : needle_pos + 2] = -6.0  # test that LandmarkPinManager saves it

        o_oracle = sdpa_with_kv_bias(q, k, v, None)
        full_mb = (k.numel() * k.element_size() + v.numel() * v.element_size()) / (1024.0 * 1024.0)

        for evict_pct in (50, 75, 85):
            keep_ratio = 1.0 - (evict_pct / 100.0)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            hard = rec.reconstruct(k, v, imp, pin_mask=torch.zeros_like(pin_mask), keep_ratio=keep_ratio, hard_evict_only=True)
            torch.cuda.synchronize()

            t1 = time.perf_counter()
            rest = rec.reconstruct(k, v, imp, pin_mask=pin_mask, keep_ratio=keep_ratio, hard_evict_only=False)
            torch.cuda.synchronize()
            rest_ms = (time.perf_counter() - t1) * 1000.0

            o_hard = sdpa_with_kv_bias(q, hard.k, hard.v, hard.kv_bias)
            o_rest = sdpa_with_kv_bias(q, rest.k, rest.v, rest.kv_bias)

            cos_hard = F.cosine_similarity(o_oracle[:, :, :-1, :].float().flatten(), o_hard[:, :, :-1, :].float().flatten(), dim=0).item()
            cos_rest = F.cosine_similarity(o_oracle[:, :, :-1, :].float().flatten(), o_rest[:, :, :-1, :].float().flatten(), dim=0).item()
            l2_hard = ((o_oracle - o_hard).float().norm() / o_oracle.float().norm()).item()
            l2_rest = ((o_oracle - o_rest).float().norm() / o_oracle.float().norm()).item()
            needle_hard = F.cosine_similarity(o_oracle[:, :, -1, :].float().flatten(), o_hard[:, :, -1, :].float().flatten(), dim=0).item()
            needle_rest = F.cosine_similarity(o_oracle[:, :, -1, :].float().flatten(), o_rest[:, :, -1, :].float().flatten(), dim=0).item()
            comp_mb = (rest.k.numel() * rest.k.element_size() + rest.v.numel() * rest.v.element_size()) / (1024.0 * 1024.0)

            print(
                f"L={seq_len:6d} | evict={evict_pct:2d}% | "
                f"VRAM {full_mb:5.1f}->{comp_mb:5.2f} MB ({full_mb/comp_mb:4.2f}x) | "
                f"cos: Hard={cos_hard:.4f} vs ReST={cos_rest:.4f} | "
                f"relL2: Hard={l2_hard:.4f} vs ReST={l2_rest:.4f} | "
                f"needle_cos: Hard={needle_hard:.4f} vs ReST+Pin={needle_rest:.4f} | rec={rest_ms:5.2f} ms"
            )


if __name__ == "__main__":
    main()
