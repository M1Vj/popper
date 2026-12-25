# POPPER: Does Learning to Refute Programs Improve Code Synthesis?

**Vj Formaran Mabansag** · [ORCID](https://orcid.org/0009-0003-3716-3129)<br>
**Exploratory analysis of archived checkpoints** · [Full study protocol and bibliography](protocol.md)

## Abstract

A model that can find a bug may still struggle to write a correct program. We tested whether splitting a fixed training budget between writing programs and finding counterexamples helps a code model solve unfamiliar tasks. At step 50 of seed 43, the only checkpoint shared by all five training arms, the mixed policy solved 17 of 60 held-out specifications within 32 attempts. Forward-only training solved 18. The mixed policy also produced fewer correct programs on a single attempt, although it found counterexamples more often. By step 75 the gap in coverage had grown to 20 specifications, 12 of them from one family. These observations do not establish a synthesis advantage from counterexample training. The planned multi-seed test remains unresolved.

## 1. Question and scope

For a synthesis task the model writes a program that satisfies a specification. For a refutation task the model receives a specification and a faulty program, then supplies an input on which the two disagree. The latter task rewards finding a boundary case without requiring the model to implement the whole function. Our question is whether this practice transfers back to synthesis.

Consider a specification that clips an integer to the interval from 0 to 10. A faulty program returns the input unchanged above 10. To refute it, the model can supply 11. To solve the synthesis task, the model must implement both limits correctly and leave every interior value unchanged. This illustrative example shows why finding an error and writing a correct implementation can reward different behavior.

The [original protocol](protocol.md) asks a stronger question about the best tradeoff between single-attempt accuracy and coverage across training checkpoints. Comparing each method at its last saved step would give different methods different budgets. Instead we report the intersection of the available checkpoints. We selected this analysis after inspecting which runs survived. It is descriptive and does not replace the registered tests.

## 2. Design and estimands

We used the [Qwen2.5-Coder-1.5B experiment](../configs/qwen15b_core_matrix.yaml). Seed 43 is the only seed with a verified record for all five primary methods. Step 50 is their only common nonzero evaluation step. Each update uses 16 prompts with eight completions per prompt. Thus each arm has generated 6,400 training completions at step 50. The [training loop](../src/popper/rl/colab_runner.py) draws forward-only prompts from the entire training set. The dual policy allocates half its prompts to synthesis and half to refutation on separate specification pools. Task mix and synthesis exposure both change.

The controls use only refutation, negative-only policy optimization on synthesis (NOPO), or synthesis paired with predicting program outputs (Syn+Exec). The last control exposes the model to program behavior without asking it to find a failing input. All five runs used the 512-token limit selected by the [pilot](../results/manifests/phase0_calibration.json).

For each of the in-distribution (ID) and out-of-distribution (OOD) splits, we used the same 60 indices across methods, 12 from each family in the [specification bank](../src/popper/data/z3spec_1000.json). ID and OOD contain different problems. OOD here means the synthetic depth-shift split. We make no inference about external coding benchmarks.

Following [Chen et al. (2021)](https://arxiv.org/abs/2107.03374), we measure the chance of solving each problem within a fixed number of samples. For synthesis, pass@1 averages the fraction correct among 32 samples per specification. Pass@32 counts a specification as solved if any sample passes. Refutation uses eight samples per ID item. The narrow band consists of faulty programs that give the wrong answer on 0.5% to 2% of the inputs in their finite domain. As in the evaluation problem studied by [Liu et al. (2023)](https://arxiv.org/abs/2305.01210), the strength of the test suite matters. When symbolic verification is unavailable, our verifier samples inputs. A program can pass those checks and still fail on another input.

## 3. Results

The first table reports percentages **at step 50**. The last-step column records when training stopped for each arm. The second table reports paired differences in percentage points. We resampled problems within each family 10,000 times with replacement, using the same draws for both methods and seed 20261204. Brackets give the 2.5th and 97.5th percentiles. These intervals condition on one training seed and the generated samples. They are unadjusted for multiple comparisons. The third table counts problems solved within 32 attempts.

<!-- observed:start -->
Of 41 planned records, 25 meet the minimum completion rule, 2 are incomplete and 14 are missing. The verifier flags protocol deviations in 22 records. These categories overlap.

| Training arm | ID synthesis @1 | OOD synthesis @1 | OOD synthesis @32 | ID refutation @1 | Last step | Source |
|---|---:|---:|---:|---:|---:|---|
| [`forward_only`](../results/manifests/b1_qwen15b_forward_only_s43.json) | 41.51% | 19.11% | 30.00% | 6.46% | 80 | `dab8b51` |
| [`falsify_only`](../results/manifests/b1_qwen15b_falsify_only_s43.json) | 2.60% | 3.07% | 20.00% | 10.62% | 100 | `2676063` |
| [`popperian_dual`](../results/manifests/b1_qwen15b_popperian_dual_s43.json) | 23.44% | 15.62% | 28.33% | 8.12% | 100 | `33b8bfb` |
| [`nopo`](../results/manifests/b1_qwen15b_nopo_s43.json) | 0.26% | 0.10% | 3.33% | 5.42% | 95 | `2676063` |
| [`syn_exec`](../results/manifests/b1_qwen15b_syn_exec_s43.json) | 37.71% | 17.71% | 25.00% | 5.62% | 84 | `2676063` |

| Dual minus forward | OOD synthesis @1 | OOD synthesis @32 | ID refutation @1 |
|---|---:|---:|---:|
| Steps 20 vs 20 | -4.84 [-6.77, -2.86] | -1.67 [-8.33, +5.00] | +3.12 [+0.21, +6.25] |
| Steps 40 vs 40 | -3.75 [-6.09, -1.87] | +0.00 [-5.00, +5.00] | +2.50 [+0.00, +5.00] |
| Steps 50 vs 50 | -3.49 [-5.78, -1.72] | -1.67 [-8.33, +3.33] | +1.67 [-1.04, +4.58] |
| Steps 75 vs 75 | -3.70 [-6.20, -1.56] | -33.33 [-41.67, -25.00] | +3.96 [+0.83, +7.08] |
| Steps 100 vs 50 | -1.67 [-3.33, -0.26] | -6.67 [-13.33, +1.67] | +4.38 [+0.83, +8.12] |

| OOD family | Forward 50 | Dual 50 | Forward 75 | Dual 75 |
|---|---:|---:|---:|---:|
| `bitvector_8` | 0/12 | 0/12 | 0/12 | 0/12 |
| `bounded_loop` | 5/12 | 5/12 | 5/12 | 2/12 |
| `interval_clamp` | 0/12 | 0/12 | 12/12 | 0/12 |
| `modular_arith` | 1/12 | 0/12 | 5/12 | 0/12 |
| `piecewise_lia` | 12/12 | 12/12 | 12/12 | 12/12 |
<!-- observed:end -->

### Where the gap came from

At step 50, the dual policy produced 300 correct OOD samples out of 1,920, compared with 367 for forward-only. Its pass@1 deficit was 3.49 percentage points. At 32 attempts the two policies solved 16 of the same problems. Forward-only solved two more that dual missed, while dual solved one that forward-only missed. The paired interval for the resulting one-problem gap included zero. Refutation-only training had the highest ID refutation rate at this checkpoint and a low OOD synthesis rate.

At step 75, forward-only solved 34 problems and dual solved 14. Interval clamping accounted for 12 of the 20 extra solves, modular arithmetic for five and bounded loops for three. Both models solved all 12 piecewise linear problems and none of the eight-bit problems. This concentration makes the change sensitive to which problem families the benchmark includes. The design cannot tell whether the model learned a general algorithm or a pattern specific to the generator.

### Holding synthesis exposure fixed

At step 100, the dual policy had generated as many forward completions as forward-only at step 50. It had also generated 6,400 refutation completions. Even with that additional training, its single-attempt synthesis rate was 1.67 points lower and its ID refutation rate was 4.38 points higher. The comparison holds forward sample count fixed while doubling total updates. It does not isolate a causal effect of task orientation.

## 4. Limits and conclusion

The planned budget was 246 compute units with a 330-unit ceiling. The 27 archived records sum to 259.97 reported units. That sum is not an invoice or a reliable measure of remaining capacity. Some leases overlapped, one record lacks finalized accounting, and unsuccessful attempts may have consumed additional units.

All five source runs met the campaign's minimum acceptance rule. Forward-only stopped at 80 steps, NOPO at 95, and Syn+Exec at 84. The dual run used different hardware from the other four and the code revisions differ. The specification bank was identical across these revisions. The intermediate evaluations used a restricted slice, and an item bootstrap cannot substitute for the missing training seeds. Short or missing runs may also be systematically different from the runs that finished.

We therefore withhold the four campaign-level hypothesis decisions. In this comparison, allocating some training prompts to counterexamples improved the observed refutation rate relative to forward-only at every shared checkpoint, while reducing single-attempt OOD synthesis accuracy. A test of the proposed frontier requires the missing seeds, matched evaluation sets, complete training trajectories and the registered control comparisons.

## Reproduction and disclosure

Run `python scripts/observed_results.py --check` to verify the tables against the five linked manifests. Run `python scripts/verify_campaign.py --json` separately to inspect missing runs and protocol deviations. Its unsuccessful completion status is expected for this evidence snapshot. The [paired bootstrap implementation](../src/popper/eval/stats.py) and [study protocol](protocol.md) specify the statistical procedures and provide the methodological references.

AI agents contributed substantially to research design, coding, remote experiment orchestration, analysis, verification and writing under human direction. This analysis uses archived model outputs and involved no new training.
