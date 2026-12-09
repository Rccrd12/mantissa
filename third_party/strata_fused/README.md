# Strata's fused int8 prompt-expert kernels

Copied unchanged from Strata (https://github.com/Niko1221/Strata, engine/ at commit
3c18849d1ec6a9d737c05a691b0f339f502da6e5, MIT, Copyright (c) 2026 Niko1221 and the Strata contributors; see LICENSE):
`src/prefill/moe_fused.cu`, `moe_fused_iq.cu`, `moe_fused_iq_q36.cu` (the copy for n_embd 2048 / n_ff 512) and the
headers they include.  Mantissa calls them through `include/strata/prefill/fused_experts.hpp`
(`src/prefill/fused_experts.cu`); CMakeLists.txt compiles them as `strata=strata_v`, so their names never meet
Mantissa's own.  Do not edit these files: take a newer Strata copy instead.
