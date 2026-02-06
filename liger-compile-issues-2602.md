I searched upstream and cross-checked against your local runs. This is not a global `torch.compile` failure.

Local isolation:
- `torch.compile` works on a minimal NeoBERT forward/backward (`/tmp/neobert_compile_repro.py` run).
- `torch_compile=true` + `AdamW` ran (no segfault): `local-scratch/ab-results/logs/h384_compile_adamw.log:90`.
- `torch_compile=true` + MuonClip with clipping enabled segfaults before/at step 0, including SDPA-only config:
`/tmp/h384_base_short.log:78`, `/tmp/h384_base_short.log:79`, `/tmp/h384_base_short_sdpa.log:118`.
- Successful compile runs are also hitting Dynamo recompile limits on Python-list guards:
`local-scratch/ab-results/logs/h384_no_clip.log:26`, `local-scratch/ab-results/logs/h384_no_clip.log:28`, `local-scratch/ab-results/logs/h384_compile_adamw.log:27`, `local-scratch/ab-results/logs/h384_compile_adamw.log:29`.

Online findings:
- Liger does support/benchmark with compile in README, but also notes kernel/hardware compatibility depends on Triton/CUDA stack.
- Liger has open compile-related failures (Triton/PTX codegen errors) in real workloads.
- Triton has an RTX 5090 + flash-attn related segfault issue in compile worker with very similar failure mode to your traceback (`torch._inductor.compile_worker.subproc_pool`).
- PyTorch has SM120/Blackwell-related compile support issues and known hook-related `torch.compile` edge cases.

Most likely diagnosis:
- Your crash path is `torch.compile (inductor/triton)` + MuonClip clipping hook/capture path (not “Liger globally broken”).
- Separately, `packed_seqlens` as Python list is causing recompilation churn, which explains poor compile speedups.

Sources:
- https://github.com/linkedin/Liger-Kernel
- https://github.com/linkedin/Liger-Kernel/issues/96
- https://github.com/triton-lang/triton/issues/8693
- https://github.com/pytorch/pytorch/issues/148551
- https://github.com/pytorch/pytorch/issues/117758
- https://pytorch.org/docs/stable/torch.compiler_troubleshooting.html