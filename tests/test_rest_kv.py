import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rest_kv_reconstructor import LandmarkPinManager, ReSTKVReconstructor, sdpa_with_kv_bias


def test_landmark_pinning_survives_85pct_eviction():
    seq_len = 512
    tokens = [" filler"] * seq_len
    tokens[0] = "<|im_start|>"
    tokens[1] = "system"
    # Needle split across compound tokens at position 180
    needle_pos = 180
    tokens[needle_pos] = "PROJ"
    tokens[needle_pos + 1] = "-9921"
    tokens[needle_pos + 2] = "-KRONOS"

    pin_mgr = LandmarkPinManager(n_sink=8, max_pins=64)
    pin_mask = pin_mgr.build_pin_mask(seq_len, token_texts=tokens, hop2_spans=[(310, 314)])
    assert pin_mask[:8].all()
    assert pin_mask[needle_pos : needle_pos + 3].all()
    assert pin_mask[310:314].all()

    torch.manual_seed(0)
    k = torch.randn(1, 4, seq_len, 64)
    v = torch.randn(1, 4, seq_len, 64)
    # Give needle tiny importance so unpinned eviction would definitely drop it
    imp = torch.randn(1, 4, seq_len)
    imp[:, :, needle_pos : needle_pos + 3] = -10.0

    rec = ReSTKVReconstructor(n_virtual=32, recent_window=32)
    out = rec.reconstruct(k, v, imp, pin_mask=pin_mask, keep_ratio=0.15)
    kept_set = set(out.keep_indices.tolist())
    for p in range(needle_pos, needle_pos + 3):
        assert p in kept_set


def test_rest_kv_beats_hard_eviction_on_attention_fidelity():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    bsz, n_kv, n_q, seq_len, d_head = 1, 4, 16, 4096, 64
    k = torch.randn(bsz, n_kv, seq_len, d_head, device=dev, dtype=torch.float32) * 0.4
    v = torch.randn(bsz, n_kv, seq_len, d_head, device=dev, dtype=torch.float32) * 0.4
    # Give background spans coherent directional signal that hard eviction loses
    for s in range(0, seq_len, 64):
        k[:, :, s : s + 64, :8] += 0.35 * torch.sin(torch.tensor(float(s)))
        v[:, :, s : s + 64, :16] += 0.40 * torch.cos(torch.tensor(float(s)))
    q = torch.randn(bsz, n_q, 8, d_head, device=dev, dtype=torch.float32) * 0.4

    k_exp = k.repeat_interleave(n_q // n_kv, dim=1)
    scores = torch.matmul(q, k_exp.transpose(-1, -2)) / (d_head ** 0.5)
    imp = scores.mean(dim=2).view(bsz, n_kv, n_q // n_kv, seq_len).mean(dim=2)
    pin_mask = torch.zeros(seq_len, dtype=torch.bool, device=dev)
    pin_mask[:8] = True

    o_oracle = sdpa_with_kv_bias(q, k, v, None)
    rec = ReSTKVReconstructor(n_virtual=64, recent_window=64)

    for keep_ratio in (0.25, 0.15):
        hard = rec.reconstruct(k, v, imp, pin_mask=pin_mask, keep_ratio=keep_ratio, hard_evict_only=True)
        rest = rec.reconstruct(k, v, imp, pin_mask=pin_mask, keep_ratio=keep_ratio, hard_evict_only=False)
        o_hard = sdpa_with_kv_bias(q, hard.k, hard.v, hard.kv_bias)
        o_rest = sdpa_with_kv_bias(q, rest.k, rest.v, rest.kv_bias)

        cos_hard = F.cosine_similarity(o_oracle.flatten(), o_hard.flatten(), dim=0).item()
        cos_rest = F.cosine_similarity(o_oracle.flatten(), o_rest.flatten(), dim=0).item()
        err_hard = ((o_oracle - o_hard).norm() / o_oracle.norm()).item()
        err_rest = ((o_oracle - o_rest).norm() / o_oracle.norm()).item()
        assert cos_rest > cos_hard, f"keep_ratio={keep_ratio}: rest={cos_rest:.4f} <= hard={cos_hard:.4f}"
        assert err_rest < err_hard


def test_memory_bytes_match_compression_budget():
    torch.manual_seed(0)
    seq_len = 2048
    k = torch.randn(1, 4, seq_len, 64, dtype=torch.bfloat16)
    v = torch.randn(1, 4, seq_len, 64, dtype=torch.bfloat16)
    imp = torch.randn(1, 4, seq_len)
    pin_mask = torch.zeros(seq_len, dtype=torch.bool)
    pin_mask[:8] = True
    rec = ReSTKVReconstructor(n_virtual=64, recent_window=64)
    out = rec.reconstruct(k, v, imp, pin_mask=pin_mask, keep_ratio=0.25)
    expected_len = int(out.keep_indices.numel()) + 64
    assert out.k.shape[2] == expected_len
    assert out.v.shape[2] == expected_len
    full_bytes = k.numel() * k.element_size() + v.numel() * v.element_size()
    comp_bytes = out.k.numel() * out.k.element_size() + out.v.numel() * out.v.element_size()
    assert abs((comp_bytes / full_bytes) - (expected_len / seq_len)) < 1e-6
