# Qwen4-35B-A3B: unsloth's Q3 and Q4 GGUFs, tensor by tensor

Read on 2026-12-05 from the headers of the GGUFs in `unsloth/Qwen4-35B-A3B-GGUF` at revision
`85a51187d937d87d799be9a10fa30732ee31432c` (the one `tools/qwen/download_qwen4_35b*.json` pin), with HTTP range
requests. Shard 1 of each quant; shard 2, the n-gram table, is one file in all eight.

## Files

| Quant | Shard 1 (bytes) | sha256 | Experts (GiB) |
| --- | ---: | --- | ---: |
| UD-IQ3_XXS | 17,214,963,808 | `5dd9d1b30830d9573649aa1d2d2e5a6533e2f6c8eba27bd6e042c6a2adb50ecb` | 13.2 |
| UD-IQ3_S | 18,288,935,008 | `63ad2e3c3a7c34cc35d68f94e57a9de3b809831f869510fc2a31663874f21f74` | 14.5 |
| UD-Q3_K_XL | 19,360,743,520 | `3ecae346a732f093669d01389afa4f2c3a2cf5cc0642a4fc58e4cc2733050967` | 15.0 |
| UD-IQ4_XS | 20,516,282,464 | `513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c` | 16.2 |
| UD-IQ4_NL | 21,581,766,752 | `0a424f33976fab7bd827b2234482eb53e1b330bda3fc8a9c2d0fdb0c8c67c71b` | 17.0 |
| UD-Q4_K_S | 22,655,508,576 | `2c7ff82385a3c49321cc38c45f9f69b637d896237ee9d8111c3dbe7b6c5e79df` | 18.0 |
| UD-Q4_K_M | 23,664,328,800 | `e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76` | 18.8 |
| UD-Q4_K_XL | 24,719,106,144 | `c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8` | 19.9 |

Shard 2 (every quant): 11,520,258,240 bytes, `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`.
The experts column is computed from the types below (layers 0-39, 256 experts of 2048 x 512 each for gate, up and
down); it gives the 18.0 GiB measured for UD-Q4_K_S.

## Routed experts by layer (gate and up always share a type)

| Quant | gate / up | down |
| --- | --- | --- |
| UD-IQ3_XXS | IQ3_XXS 0-23, IQ4_XS 24-31, IQ3_S 32-39 | IQ3_S 0-23, Q4_K 24-31, IQ4_XS 32-39 |
| UD-IQ3_S | IQ3_XXS 0-7, IQ3_S 8-15 and 32-39, IQ4_XS 16-31 | IQ3_S 0-7, IQ4_XS 8-15 and 32-39, Q4_K 16-31 |
| UD-Q3_K_XL | IQ3_S 0-23, IQ4_XS 24-39 | Q4_K |
| UD-IQ4_XS | IQ4_XS | Q4_K |
| UD-IQ4_NL | IQ4_XS 0-23, Q4_K 24-39 | Q4_K 0-23, Q5_K 24-39 |
| UD-Q4_K_S | IQ4_XS 0-7, Q4_K 8-39 | Q5_K |
| UD-Q4_K_M | IQ4_XS 0-7, Q4_K 8-31, Q5_K 32-39 | Q5_K 0-31, Q6_K 32-39 |
| UD-Q4_K_XL | Q4_K 0-23, Q5_K 24-39 | Q5_K 0-15, Q6_K 16-39 |

The MTP block (blk.40) is Q4_K in the three Q3 quants and Q5_K in the others (experts, shared expert, attention,
`nextn.*`).

## The other tensors, where they differ from UD-Q4_K_S

| Tensor | UD-Q4_K_S | Elsewhere |
| --- | --- | --- |
| `token_embd` | IQ4_NL | **Q5_K** in UD-IQ3_S, UD-IQ4_XS and UD-Q4_K_M (read by `NativeEmbed`: `embed_supported()`) |
| `output` | Q6_K | Q8_0 in UD-Q4_K_M |
| `attn_q/k/v/output` (the 10 sparse-attention layers) | Q8_0 | Q6_K in UD-IQ3_S |
| `attn_qkv_gate` (the 30 GatedDeltaNet layers) | Q8_0 | Q6_K in UD-IQ3_XXS; Q5_K in UD-IQ3_S and UD-IQ4_XS |
| `ssm_out` | Q8_0 | Q5_K in UD-IQ3_S |
| shared expert (`ffn_*_shexp`) | Q8_0 | Q6_K in UD-IQ3_S |
| `hc_attn_up`, `hc_ffn_up` | Q8_0 | Q6_K in UD-IQ3_S and UD-IQ4_XS (dequantized to BF16 by `iq_pack.py --compat-bf16`) |

The same in all eight: `hc_*_down_inject` and `ssm_beta_alpha` Q8_0; the QSA indexer and `ple_key` / `ple_value`
BF16; `ple_conv1d` F16; routers and norms F32; `output_hc_*` Q8_0.

## Verified (2026-12-05)

**NVIDIA L4 (24 GB), commit 6e2886a.** For each quant the PR's real `./mantissa.sh --setup` ran: download with
sha256, the n-gram table hard-linked from the quant before, the pack, the MTP drafter, the config. llama.cpp
`4066b9d`'s greedy output was 128 tokens × 2 prompts with the same file and the same token ids, and the engine read it
teacher-forced. Decode was 256 tokens with 7 GiB of VRAM left free by a ballast. `embed_kquant_parity` PASSED, with
error 0 on Q8_0, Q4_K, Q5_K and Q6_K.

| Quant | Setup | n-gram linked | Engine's top-1 = llama.cpp's | top-5 | Decode, 7 GiB free (tok/s) |
| --- | --- | --- | ---: | ---: | ---: |
| UD-IQ3_XXS | ok, 4.8 min | yes | 96.9% | 100% | 33.9 |
| UD-IQ3_S | ok, 5.4 min | yes | 94.5% | 100% | 37.2 |
| UD-Q3_K_XL | ok, 5.8 min | yes | 97.7% | 100% | 33.1 |
| UD-IQ4_XS | ok, 5.8 min | yes | 97.3% | 100% | 39.9 |
| UD-IQ4_NL | ok, 5.7 min | yes | 95.7% | 100% | 35.7 |
| UD-Q4_K_S | ok, 11.2 min (the first: it built the engine) | - | 98.0% | 100% | 33.9 |
| UD-Q4_K_M | ok, 6.4 min | yes | 95.7% | 100% | 33.4 |
| UD-Q4_K_XL | ok, 7.0 min | yes | 95.7% | 100% | 34.2 |

**RTX 5070 Laptop (8 GB), 32 GB RAM, Windows, commit e5df413**, the same check with llama.cpp b13002:

| Quant | Engine's top-1 = llama.cpp's | top-5 | Decode (tok/s) |
| --- | ---: | ---: | ---: |
| UD-IQ4_XS | 96.1% | 100% | 38.4 |
| UD-Q4_K_S | 94.1% | 100% | 37.6 |

The remaining top-1 differences are near-ties. The top-5 is 100% everywhere, and Q4_K_S, the quant that was
supported already, scores in the same range. With 5 GiB free on the L4, every quant except UD-IQ3_S stopped at the
first prompt with "prefill: device buffers for a chunk of 2048 tokens do not fit". Q4_K_S does the same, so it does
not come from these quants. The config was written for a 24 GB GPU, and the 4-6 GB tiers are handled in their own PR.
