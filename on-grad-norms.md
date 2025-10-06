# strange grad norm behavior

And what to do about it.

![neobert-grad-neg](https://github.com/user-attachments/assets/5a3bd14f-432f-4b8e-9fcd-b22e762f20b2)

> See full wandb report (has date filter to stay constant with the relevant runs) [here](https://api.wandb.ai/links/pszemraj/c3gpyjue)
 
to revisit later

## gpt-5

Short answer: what you’re seeing on the lower-vocab encoders is “normal” once you factor in how your training loop scales sequence length and masked-token count over time. It looks odd, but it’s largely a measurement artifact: you’re plotting a **batch-level total grad-norm** that naturally grows with the number of masked tokens per update and with how often clipping is applied (only on steps where gradients are synchronized). The MPNet objective shows the same pattern for the same reasons.

Here’s the mechanics:

1. #masked tokens drives total grad-norm
   For MLM the loss/grad is a sum over masked positions. If the expected number of masked tokens in a batch is (M), the total norm scales like (\propto \sqrt{M}) (sum of many i.i.d. contributions). As your SkyLadder schedule expands context length, (M \approx 0.15 \times \text{seq_len} \times \text{batch_seqs}) **increases over training**, so the *total* grad-norm dips early (optimization stabilizes) then climbs as windows grow. This alone produces the “U-shape → slow drift upward.”

2. Gradient clipping is logged at optimizer steps only
   In the HF/Accelerate path, clipping is called only when `accelerator.sync_gradients` is true (i.e., at the optimizer step after accumulation). Change your accumulation schedule as seq-len grows, and you change **when** clipping is applied and **what** you log as “grad_norm”. Accelerate’s `clip_grad_norm_` returns the **total pre-clipping norm** tensor (what you generally want to log) and is the recommended call inside the `if accelerator.sync_gradients:` block. ([[Hugging Face](https://huggingface.co/docs/accelerate/main/en/package_reference/accelerator?utm_source=chatgpt.com)][1])

3. Defaults matter (and differ across code paths)
   HF `TrainingArguments` default `max_grad_norm=1.0`. If you’re using `Trainer`, the value is there unless you override it; other paths (custom scripts, different optimizers) might disable or change it. So across runs you may be mixing (a) no clipping, (b) clipping at 1.0, or (c) optimizer-internal clipping. That changes the shape of the curve you see. 

4. Tokenizer differences explain *magnitude*, not just shape
   Lower-vocab tokenizers produce **more tokens per character** for the same text. With a fixed `block_size` in tokens, that means each training sequence covers a *shorter* chunk of text but still contains the same number of tokens—so per-sequence masked-token count is similar. The big effect you feel is from **window expansion** and **accumulation schedule**, not from 24k vs 32k vocab alone. (The big, flat 1.0 lines you saw were a separate issue we already covered: constant clipping being recorded, not an inherent property of the objective itself.)

Why MPNet shows it too
MPNet’s permutation objective still aggregates token-level losses; the same ( \sqrt{M} ) scaling and accumulation/clipping timing apply, so you see the same “valley then rise.”

### How to confirm it quickly (and make the plot interpretable)

1. Log the *ingredients* of the norm
   Add these scalars per optimizer step:

* `seq_len_effective` (actual tokens after packing/truncation)
* `grad_accum_steps_current`
* `masked_tokens_in_batch`
* `unclipped_grad_norm` (computed with `torch.nn.utils.get_total_norm`)

PyTorch/Accelerate behavior you’re sitting on:

* `torch.nn.utils.clip_grad_norm_` returns the **total pre-clip norm**; HF/Accelerate’s wrapper mirrors this. ([[PyTorch](https://pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html?utm_source=chatgpt.com)][2])

2. Normalize for apples-to-apples
   Also log `per_token_grad_norm = unclipped_grad_norm / sqrt(masked_tokens_in_batch)`. This stays much flatter across the schedule and is the better diagnostic for “is the model becoming unstable?”.

3. Keep the clipping telemetry separate
   Log both `unclipped_grad_norm` and `applied_clipping = float(unclipped_grad_norm > max_grad_norm)`. If you use HF `Trainer`, remember the default `max_grad_norm=1.0`. 

4. Check accumulation schedule effects
   When you change GA to keep tokens/GPU roughly fixed at longer windows, the recorded grad-norm will jump because you’re now summing fewer micro-batches before the step (and clipping only at the step). This is expected and explains late-training upticks.

### Minimal code drop-in (works with HF/Accelerate)

```python
# after loss.backward() / accelerator.backward(loss)
from torch.nn.utils import clip_grad_norm_
import torch

def total_unclipped_grad_norm(model, norm_type=2.0):
    params = [p for p in model.parameters() if p.grad is not None]
    if len(params) == 0:
        return torch.tensor(0.0, device=next(model.parameters()).device)
    # PyTorch internal: same computation as get_total_norm
    device = params[0].grad.device
    if norm_type == float('inf'):
        norms = torch.stack([p.grad.detach().abs().max() for p in params])
        return norms.max()
    total = torch.zeros([], device=device)
    for p in params:
        param_norm = p.grad.detach().pow(2).sum()
        total.add_(param_norm)
    return total.sqrt()

# inside the optimizer-step branch:
if accelerator.sync_gradients:
    unclipped = total_unclipped_grad_norm(model, 2.0)
    grad_norm = accelerator.clip_grad_norm_(model.parameters(), max_grad_norm)  # pre-clip norm tensor
    masked = int(masked_tokens_in_batch)  # compute from your collator
    per_token = (unclipped / max(masked, 1))**0.5  # ≈ normalize by sqrt(M)

    accelerator.log({
        "train/grad_norm_unclipped": unclipped.item(),
        "train/grad_norm_reported": grad_norm.item(),  # what HF usually logs
        "train/per_token_grad_norm": per_token.item(),
        "train/masked_tokens": masked,
        "train/seq_len_effective": seq_len_effective,
        "train/ga_steps": grad_accum_steps_current,
        "train/clipped": float(unclipped.item() > max_grad_norm),
        "train/max_grad_norm": float(max_grad_norm),
    }, step=global_step)
```

### What I’d do next (practical)

* For diagnosis: **temporarily disable clipping** (set `max_grad_norm=None` or a large value) for a short run to see the true scaling with window length; then restore clipping. (HF default is 1.0 if you don’t override. ) 
* Make W&B panels for `per_token_grad_norm` and `unclipped_grad_norm` vs `seq_len_effective` and `masked_tokens_in_batch`. You should see a near (\sqrt{M}) relationship and the “strange” drift will vanish when normalized.
* If you want a stable, comparable scalar across all schedules/runs, **track `per_token_grad_norm`**, not the raw batch norm.

Bottom line: the lower-vocab curves look “strange” only because raw grad-norm is a moving target under your length/accumulation schedule. Normalize by masked tokens and separate pre-clip vs post-clip logging and you’ll get a clean, stable diagnostic.

[1]: https://huggingface.co/docs/accelerate/main/en/package_reference/accelerator?utm_source=chatgpt.com "Accelerator"
[2]: https://pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html?utm_source=chatgpt.com "torch.nn.utils.clip_grad_norm_ — PyTorch 2.7 documentation"