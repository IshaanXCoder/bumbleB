# Python implementation workbook

**Handout §§1, 3.2–3.5** · [[00 Start Here]] · Previous: [[03 The decoder and language model]] · Next: [[05 Parameters memory and FLOPs]]

Work through these checkpoints in order. Each stage pairs a handwritten prediction with a small Python experiment and an official test. Write component code in the official starter repository's `cs336_basics/` package. Use the actual signatures and supplied weight names in `tests/adapters.py` as the test contract.

## 0. Set up the workbench

- [ ] Obtain the official `stanford-cs336/assignment1-basics` starter repository if you do not already have it. Prefer the starter revision that matches your handout.
- [ ] Follow its README for environment setup. Use its `uv` environment for the commands below.
- [ ] Read the repository's `AGENTS.md`, the adapter stubs, and their corresponding test calls. Compare argument names, shapes, and whether positions are supplied.
- [ ] Use a CPU initially. Pick distinct tiny dimensions so an accidental swap is visible. Keep an explicit `dtype` and `device` in mind for every tensor.
- [ ] Choose readable file boundaries. For example, put primitive and feed-forward modules in `layers.py`, rotary and attention code in `attention.py`, and the decoder and LM in `model.py`. These are suggestions inside `cs336_basics/`; the starter adapters define the callable interface.
- [ ] Run `uv run pytest --collect-only -q` to see what the checkout supplies. A failing stub test is expected at the start.
- [ ] Use `nn.Module`, `nn.Parameter`, containers such as `nn.ModuleList`, and ordinary tensor operations. The handout explicitly permits the initialization calls it prescribes. Build the forward operations yourself. Check the handout's §1 restrictions before reaching for prebuilt neural network layers or attention functions.

The examples in the concept notes provide expected values independently of the official test snapshots. Keep adapters thin. They can construct the module, load the supplied values into its parameters, and call its forward path. Production logic belongs in the package. Leave the supplied tests as distributed.

## 1. Linear and Embedding

Read [[01 Tensors and model primitives#3. Linear · change the feature basis|Linear]] and [[01 Tensors and model primitives#4. Embedding · retrieve a learned vector for an ID|Embedding]].

- [ ] Record the public interfaces. Linear takes `in_features` and `out_features`. Embedding takes `num_embeddings` and `embedding_dim`. Both recommend optional `device` and `dtype`.
- [ ] Draw the parameter shape for each. Work out the correct contraction for a 2-input, 3-output Linear. Use a non-square weight when testing.
- [ ] Verify Linear against the hand calculation first. Repeat with input shaped `[2,4,2]` and predict which dimensions are unchanged.
- [ ] Verify the embedding lookup with repeated and out-of-order integer IDs. Check which table rows receive gradients in a small sum-of-outputs exercise.
- [ ] Register each weight and use the handout's initialization. Inspect the state names and shapes before wiring the adapters.
- [ ] Load supplied weights in `run_linear` and `run_embedding`; run the two selectors below.

## 2. RMSNorm and SwiGLU

- [ ] For RMSNorm, name the feature reduction axis and record the denominator's shape. Try tokens of different magnitude in the same batch.
- [ ] Verify the all-zero vector returns finite zeros. With unit gain and ordinary nonzero inputs, check that the output has RMS near 1. Then set distinct gains to see featurewise scaling.
- [ ] Verify a large float16 input can be squared safely through the float32 calculation, and that the output still has the input dtype.
- [ ] Draw all three SwiGLU matrices before you choose variable or module names. Write down which branch uses SiLU and which matrix maps back to the model width.
- [ ] Use fixed, asymmetric weights to distinguish the two branches. A zero value branch should produce zero output for a bias-free down projection.
- [ ] Run `run_rmsnorm` and `run_swiglu` through their tests. If a SwiGLU test uses an unusual feed-forward width, use the given width.

## 3. Softmax and scaled dot-product attention

- [ ] Implement and test generic softmax before using it for attention. Test a non-last axis, a last axis, large input values, and invariance to a constant shift per slice.
- [ ] Trace $QK^\top$ and $PV$ separately. Choose $d_v$ different from $d_k$ in a hand-built example so you can tell their roles apart.
- [ ] Start with a two-key example and equal scores. The output is the mean of the values. Add a mask that allows just one key and predict the exact new output.
- [ ] Compare attention output for a 3-D input with its 4-D counterpart after introducing an independent head axis. A vectorized call should agree with stacking independent calls to each head for a small example.
- [ ] Wire `run_softmax` and `run_scaled_dot_product_attention`. Run both attention tests, including the one with extra leading dimensions.

## 4. Rotary position embeddings

- [ ] Write down three frequencies for an even-width head. For a chosen position, calculate each angle. Confirm the adjacent-pair convention before rearranging features.
- [ ] Decide where cosine and sine tables live. Optionally register them as nonpersistent buffers so they move with the model and can be reconstructed from hyperparameters.
- [ ] Test position 0, a nonzero position, repeated positions, a nonconsecutive position order, and inputs with multiple leading axes.
- [ ] Test that vector norms are preserved and that the rotated dot product is unchanged when both positions shift by the same amount.
- [ ] Check `run_rope` against the snapshot. If position zero passes but later positions fail, inspect the sign of sine, the frequency exponent, and the order of feature pairs.

## 5. Causal multi-head self-attention

- [ ] Make a shape ledger for $B=2$, $T=3$, $D=8$, $H=2$. Use $D$ divisible by $H$ and an even head width when using RoPE.
- [ ] Assemble three independent input projections and one output projection. Compare the projected features with a tiny manual example before checking attention.
- [ ] Verify split and merge with a numbered tensor so you see exactly which channels go to each head and come back. Then thread rotary positions into queries and keys as the adapter requires.
- [ ] Construct a boolean causal mask with query rows and key columns. Verify the diagonal is visible and that the mask lives on the same device as the attention operands.
- [ ] With sequence length 1, verify output agrees with the value path followed by the output projection. With a longer sequence, change the final token and compare all previous attention outputs.
- [ ] Run the multi-head selector. Match any RoPE and position variants defined by the checkout. The handout presents Q/K/V fusion as a stretch goal, so establish separate projections and reference agreement first.

## 6. Assemble a Transformer block

- [ ] Instantiate two separate RMSNorms, the attention module, and the SwiGLU. Trace the two residual additions using the equations in [[03 The decoder and language model]].
- [ ] Set the attention output and feed-forward output weights to zero in a tiny test instance and confirm the block acts as identity.
- [ ] Enable one branch at a time. Follow which stream is read by the second norm and which tensor is used by the second residual addition.
- [ ] Check that all learned submodule parameters can be seen through the parent module's state. Use exact weight mapping in `run_transformer_block` and run the block test.

## 7. Assemble the Transformer LM

- [ ] Create the embedding, independent blocks in a registered container, final norm, and vocabulary head. Record `vocab_size`, `context_length`, `num_layers`, `d_model`, `num_heads`, `d_ff`, and the RoPE base used by the adapter.
- [ ] Define how positions are constructed or supplied. For a full unpadded forward pass, position indexes ordinarily run from zero through $T-1$. Configure RoPE to cover the context limit. Try both a shorter sequence and one exactly at the limit.
- [ ] Run the tiny shape ledger from [[03 The decoder and language model]] and verify the output has one raw vocabulary score per position and vocabulary item.
- [ ] Verify full-model prefix invariance and independence between batch items by perturbing the other sequence in a batch. Also try $B=1$ and $T=1$ to catch accidental squeezing.
- [ ] Backpropagate a simple scalar derived from logits as a smoke check. Inspect gradient presence and finiteness. Check that block weights are registered and that intentionally unsampled embedding rows can have zero gradients.
- [ ] Wire `run_transformer_lm`, run the LM selector, and rerun the Section 3 component selectors after integrating the model.
- [ ] Complete the written deliverables using [[05 Parameters memory and FLOPs]].

## Official test and adapter map

Each selector below is the portion after `uv run pytest -k`. The exact adapter signatures are in the starter checkout. The scaled dot-product selector in the first row for that adapter can also select the 4-D test because of substring matching.

| Problem | Adapter | Selector |
| --- | --- | --- |
| `linear` | `run_linear` | `test_linear` |
| `embedding` | `run_embedding` | `test_embedding` |
| `rmsnorm` | `run_rmsnorm` | `test_rmsnorm` |
| `positionwise_feedforward` | `run_swiglu` | `test_swiglu` |
| `rope` | `run_rope` | `test_rope` |
| `softmax` | `run_softmax` | `test_softmax_matches_pytorch` |
| `scaled_dot_product_attention` | `run_scaled_dot_product_attention` | `test_scaled_dot_product_attention` |
| Same attention primitive, extra axis | `run_scaled_dot_product_attention` | `test_4d_scaled_dot_product_attention` |
| `multihead_self_attention` | `run_multihead_self_attention` | `test_multihead_self_attention` |
| `transformer_block` | `run_transformer_block` | `test_transformer_block` |
| `transformer_lm` | `run_transformer_lm` | `test_transformer_lm` |

## Debugging by symptom

| Symptom | First thing to inspect |
| --- | --- |
| Correct shape, wrong values across all examples | The adapter's exact mapping of the fixture weights to module parameters |
| Linear only works with square weights | Stored orientation, final-axis contraction, and transpose |
| RMSNorm mixes token statistics | Feature-axis reduction and retained singleton dimension |
| FP16 RMSNorm returns zeros or nonfinite outputs on large inputs | Whether conversion took place before the square |
| Softmax sums over the wrong dimension | Which axis is passed to both max and sum |
| Masked attention produces NaNs | Mask polarity, valid key per row, and the order of masking and softmax |
| Attention works in 3-D only | Whether transposition or reduction accidentally includes a batch axis |
| Rotary identity passes but nonzero positions fail | Adjacent feature pairing, sine signs, and indexed angles |
| RoPE works for one batch item only | Broadcasting between batch, head, and position axes |
| Shape matches but head outputs are scrambled | Move the head axis back before merging it with feature width |
| Earlier logits change with the suffix | Mask orientation or a component mixing across sequence positions |
| LM returns probabilities | Return the output projection values directly |
| Missing weights in the state or optimizer | Block registration and distinct instances per layer |
| Device mismatch | IDs, position indexes, mask, cached trigonometric tables, and weights |

When a snapshot fails, identify the earliest mismatching intermediate tensor. Compare shape, dtype, device, and a few values in that order. Fix one component against a hand-computed case and then repeat the official test.
