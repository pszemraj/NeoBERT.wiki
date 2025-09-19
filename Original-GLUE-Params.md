<html><head></head><body><p>Here’s the <strong>GLUE hyperparameter matrix actually used by the NeoBERT codebase</strong> (uniform defaults across tasks unless you override at launch). I’ve also included the <strong>selection metric</strong> used to pick the “best” checkpoint and the <strong>transfer-init source</strong> the code will use <em>if</em> you enable <code inline="">model.transfer_from_task=true</code>.</p>
<h3>Repo defaults per task (from configs / trainer)</h3>

Task | LR | Epochs | Train BS | Eval BS | Grad Accum | Max Len | Mixed Prec | TF32 | Warmup % | Decay % | Schedule | Weight Decay | Betas | Eps | Eval Steps (cap) | Early Stop | Selection metric | Transfer init from*
-- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | --
COLA | 1e-4 | 10 | 8 | 8 | 1 | 1024 | fp16 | True | 6 | 90 | linear (final LR = 0.1×) | 0.01 | 0.9/0.95 | 1e-8 | min(1000, steps/epoch) | −1 (off) | Matthews corr. | —
SST-2 | 1e-4 | 10 | 8 | 8 | 1 | 1024 | fp16 | True | 6 | 90 | linear (final LR = 0.1×) | 0.01 | 0.9/0.95 | 1e-8 | min(1000, steps/epoch) | −1 | Accuracy | —
MNLI | 1e-4 | 10 | 8 | 8 | 1 | 1024 | fp16 | True | 6 | 90 | linear (final LR = 0.1×) | 0.01 | 0.9/0.95 | 1e-8 | min(1000, steps/epoch) | −1 | Accuracy (matched)† | SNLI
QNLI | 1e-4 | 10 | 8 | 8 | 1 | 1024 | fp16 | True | 6 | 90 | linear (final LR = 0.1×) | 0.01 | 0.9/0.95 | 1e-8 | min(1000, steps/epoch) | −1 | Accuracy | MNLI
RTE | 1e-4 | 10 | 8 | 8 | 1 | 1024 | fp16 | True | 6 | 90 | linear (final LR = 0.1×) | 0.01 | 0.9/0.95 | 1e-8 | min(1000, steps/epoch) | −1 | Accuracy | MNLI
MRPC | 1e-4 | 10 | 8 | 8 | 1 | 1024 | fp16 | True | 6 | 90 | linear (final LR = 0.1×) | 0.01 | 0.9/0.95 | 1e-8 | min(1000, steps/epoch) | −1 | Accuracy (not F1) | MNLI
QQP | 1e-4 | 10 | 8 | 8 | 1 | 1024 | fp16 | True | 6 | 90 | linear (final LR = 0.1×) | 0.01 | 0.9/0.95 | 1e-8 | min(1000, steps/epoch) | −1 | F1 | —
STS-B | 1e-4 | 10 | 8 | 8 | 1 | 1024 | fp16 | True | 6 | 90 | linear (final LR = 0.1×) | 0.01 | 0.9/0.95 | 1e-8 | min(1000, steps/epoch) | −1 | Pearson (regression) | MNLI
WNLI | 1e-4 | 10 | 8 | 8 | 1 | 1024 | fp16 | True | 6 | 90 | linear (final LR = 0.1×) | 0.01 | 0.9/0.95 | 1e-8 | min(1000, steps/epoch) | −1 | Accuracy | AllNLI


<p>* <strong>Transfer init</strong> is only used if you set <code inline="">model.transfer_from_task=true</code>.<br>
† MNLI also evaluates mismatched (mm); matched accuracy is used for selection.</p>
<hr>
<p><strong>Where this comes from (repo paths):</strong></p>
<ul>
<li>
<p>Trainer defaults (epochs, batch sizes, precision, early stopping, eval cadence): <code inline="">conf/trainer/glue.yaml</code></p>
</li>
<li>
<p>Optimizer (AdamW: LR, betas, eps, weight decay): <code inline="">conf/optimizer/adamw.yaml</code></p>
</li>
<li>
<p>Scheduler (warmup/decay percents; linear/cosine; final ratio 0.1 and constant tail): <code inline="">conf/scheduler/glue.yaml</code> + logic in <code inline="">src/neobert/scheduler/scheduler.py</code></p>
</li>
<li>
<p>Tokenizer &amp; max length: <code inline="">conf/tokenizer/google.yaml</code></p>
</li>
<li>
<p>Selection metric per task: <code inline="">TASK_TO_METRIC</code> in <code inline="">src/neobert/glue/train.py</code></p>
</li>
<li>
<p>Transfer-init mapping: <code inline="">TASK_TO_TRANSFER_FROM</code> in <code inline="">src/neobert/glue/train.py</code></p>
</li>
<li>
<p>Eval cadence cap: <code inline="">cfg.trainer.eval_steps = min(cfg.trainer.eval_steps, steps/epoch)</code> in <code inline="">src/neobert/glue/train.py</code></p>
</li>
</ul>
<p><strong>Blunt notes (you probably care):</strong></p>
<ul>
<li>
<p><code inline="">LR=1e-4</code> and <code inline="">max_length=1024</code> are <strong>aggressive for GLUE</strong>. If you want leaderboard-style fine-tuning, use <strong>LR in [2e-5, 5e-5]</strong>, <strong>epochs≈3</strong>, and <strong>max_length 128–256</strong> (128 for SST-2/CoLA).</p>
</li>
<li>
<p>They select <strong>MRPC by accuracy</strong>, not F1. If comparability matters, switch MRPC selection to <strong>F1</strong> (or the mean with accuracy).</p>
</li>
</ul></body></html>