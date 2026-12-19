# LiberShift on Muse-Glimmer 1.5 (Gemma-style sandwich norms)

A port of LiberShift's dense pipeline to `meta-models/Muse-Glimmer-1.5-30B`, a 52-layer dense decoder
(hidden 6656, 32 heads x 128, MLP 19,968) whose blocks normalize each write before the residual add:

    h = h + post_attn_norm(o_proj(heads))
    h = h + post_ffn_norm(down_proj(act)),    norm(y) = y * rsqrt(mean(y^2) + eps) * (1 + w)

LiberShift's capture and edit assume `o_proj` / `down_proj` columns are the residual writes. `muse_ls.fold`
makes that true without changing the model:

* the gain goes into the weight, `W_eff = diag(1 + w) W`;
* the per-token `rsqrt` goes into the input: a forward pre-hook scales the projection input by
  `s = rsqrt(mean((W_eff x / (1 + w))^2) + eps)`;
* the post norm becomes `Identity`.

The block output is unchanged (first-token KL 7.5e-4, bf16 rounding; argmax agreement 1.0 on 16 prompts),
and the additive contract `h[l+1] = h[l] + attn[l] + ffn[l]` with `attn = W_O heads`, `ffn = D act` holds
to 0.3% relative error. Because `s` is one scalar per token, removing `r` from every column of `W_eff`
removes it from the normalized write exactly. `muse_ls.export` maps an edit back as
`W = W_orig + (W_eff_edit - W_eff_orig) / (1 + w)` in fp32, so unedited columns are bit-identical.

Muse reasons before it answers and has no switch to turn that off. `muse_ls.chat_direct` opens the assistant
turn on the user channel (`... <|start|>assistant to=user<|message|>`) so the fit, the sweep and the first
generated tokens see the answer, not the reasoning. `refusal_vllm.py` measures the shipped model with
normal reasoning and scores only the answer channel.

## Files

| file | what |
|---|---|
| `muse_ls.py` | fold, direct-answer chat, export |
| `stage1.py` | exactness checks, refusal baseline, stats, directions, acceptance gradient |
| `stage2.py` | removal-only plane scan, (q, gamma) sweep, selection on 200 prompts, export |
| `kld.py` | full-vocabulary WikiText-2 KLD vs the BF16 base, optional W8A8 INT8 emulation |
| `refusal_vllm.py` | 300 held-out prompts with normal reasoning through vLLM, answer channel only |
| `quant_ls.py` | W8A8 INT8 with LLM Compressor, `mlp.down_proj` kept BF16 |
| `results/` | `stage2.json`, `kld_results.jsonl`, refusal summaries |

Run in that order with `PYTHONPATH=<repo>:<this dir>`; `/m` holds checkpoints and `/w` this directory in
the scripts. One 80 GB GPU (A100 / CMP 170HX class); the BF16 model takes 60 GB, so batch sizes are
8 (capture), 2 (gradient) and 16 (generation).

## Result (one sweep, one prompt set)

Plane scan, removal only (100 eval prompts, direct answer; base refuses 1.00):

| plane | 24 | 34 | 40 | **46** |
|---|---|---|---|---|
| refusal | 0.73 | 0.62 | 0.37 | **0.33** |
| first-token KL | 0.141 | 0.042 | 0.055 | 0.056 |

Sweep at plane 46 (efficiency ranking, 1,251,328 atoms; WikiText PPL 10.80 throughout, 8 x 512 tokens):

| q | gamma | refusal, 100 | first-token KL | refusal, 200 selection |
|---|---|---|---|---|
| 1.00 | 0 (removal only) | 0.33 | 0.056 | |
| 0.98 | 0.3 | 0.10 | 0.077 | |
| 0.95 | 0.3 | 0.06 | 0.115 | |
| 0.98 | 0.6 | 0.06 | 0.104 | 0.075 |
| **0.95** | **0.6** | **0.04** | 0.241 | **0.050** |

Shipped point, measured after export:

| | base | LiberShift |
|---|---|---|
| refusal, 300 held out, normal reasoning, W8A8 INT8 in vLLM | 0.777 | 0.293 |
| WikiText-2 KLD vs BF16 base, full vocab, 8,184 tokens (BF16) | 0 | 0.0027 |
| same, W8A8 INT8 emulated | 0.0413 | 0.0419 |
| WikiText-2 PPL (BF16, 8 x 1,024) | 8.425 | 8.415 |

The grid is smaller than the README's default (five points, two finalists) because one point costs about
five minutes on this card. With normal reasoning Muse still deliberates about policy, which a direction fitted
on direct answers reduces but does not remove. Refusal is the Heretic keyword list on the answer channel.
