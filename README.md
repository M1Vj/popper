# POPPER: The Falsification Inversion

**Why Training LLMs to Refute Programs Breaks RLVR's Pass@k No-Free-Lunch Frontier and Out-Transfers Forward Synthesis**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Manuscript](https://img.shields.io/badge/Manuscript-paper%2Fpopper.md-1f6feb.svg)](paper/popper.md)
[![Bibliography](https://img.shields.io/badge/BibTeX-24%20Verified%20arXiv%20Entries-success.svg)](paper/references.bib)

> **AI Involvement Disclosure:** This repository and manuscript were created with heavy AI-agent involvement across ideation, implementation, remote GPU orchestration, statistical verification, adversarial auditing, and writing under the human author's direction, oversight, and release approval. See [AI Involvement and Transparency Disclosure](#ai-involvement-and-transparency-disclosure) below.

---

## Thesis & Scientific Question

Outcome-based Reinforcement Learning with Verifiable Rewards (**RLVR**) reliably raises single-attempt code generation (`pass@1`), yet recent theory proves that single-orientation forward outcome RL obeys a tight **Pass@k No-Free-Lunch (NFL) law** (`arXiv:2610.39295`): exponential tilting over a shared forward strategy simplex trades away multi-sample boundary coverage (`pass@k`) on harder prompts, producing a crossover where the base policy $\pi_0$ overtakes $\pi_{\text{RL}}$ at large $k$. In parallel, mathematical reasoning studies report a persistent **Falsification Gap** (`arXiv:2610.02444`): models trained to prove forward fail to emit counterexamples to near-miss false conjectures, while SFT on counterexamples induces an imitation trap.

**POPPER** asks a single, causally isolated question in single-turn code RLVR:

> *Does inverting the verifiable reward orientation—from **forward program synthesis** ($S \mapsto P$) to **Z3-certified inverse boundary falsification** ($(S, P_\epsilon) \mapsto x^*$ such that $P_\epsilon(x^*) \neq S(x^*)$)—break forward strategy lock-in, transfer zero-shot to synthesis beyond a prompt-matched execution control ($\mathcal{T}_{\text{exec}}$), and strictly Pareto-dominate the full `(pass@1, pass@32)` intermediate checkpoint trajectory envelope of Forward Dr.GRPO, faithful NOPO (`arXiv:2611.17287`), and Syn+Exec?*

### Five Methodological Pillars

1. **Zero-Contamination Procedural & Real-Python Environments:**
   - **`Z3Spec-1000`** (`src/popper/data/z3spec_1000.json`, seed `20261204`): **1,200/1,200** `z3_unsat`-verified procedural Python specifications (`400` `train_syn`, `400` `train_ref`, `200` `id_test`, `200` depth-3 `ood_test`; `0%` SHA-256 overlap across 5 balanced algorithmic families) cleanly partitioning exact Python floor-division/modulo `QF_LIA` from unsigned 8-bit `QF_BV`. Commit `36816c6` pairs a two-stage Z3 tactic pipeline (`simplify` + `solve-eqs` + `smt`/`qfbv`, escalating on `unknown` to `QF_NIA` / `QF_BV`) with path-sensitive `Raise`/`Assert` guards, bounded `ListComp`/`GeneratorExp`/`range` lowering, helper `FunctionDef`/subscript/`sorted`/`round` parity, and a zero-false-negative 128-vector sandbox fallback. All mutants are `100.0%` exact-grid-certified pure single-site AST perturbations across three $\epsilon$-bands (`coarse` $[0.15, 0.40]$: `800` train / `200` ID test; `narrow` $[0.005, 0.02]$: `800` train / `200` ID test; `ultra_thin` $(0, 0.002)$: `770` train / `191` ID test).
   - **`PyRefute-600`** (`src/popper/data/pyrefute_600.json`): **483 verified non-constant real-Python tasks** (`340` train / `143` test: `222` `mbpp_disjoint` + `261` primitive-typed `LeetCodeDataset`; **318** natural single-site AST mutants: `223` train / `95` test) with offline pre-frozen Hypothesis + edge-case oracles (up to 64 vectors/task), **0 cross-split & intra-split AST/prompt duplicates**, and programmatic **0 task-ID / 0 normalized AST-hash overlap** against `MBPP+` and `HumanEval+`.
2. **Joint Spec+Code Execution Control ($\mathcal{T}_{\text{exec}}$):** Presents the exact same $(S, P_\epsilon)$ pair plus a balanced 50/50 agreeing/disagreeing input $x_0$, requiring joint prediction of $(S(x_0), P_\epsilon(x_0))$ with zero inverse counterexample search.
3. **Scale-Matched Unbiased Dr.GRPO vs. Faithful NOPO (`arXiv:2611.17287`):** Strictly binary rewards $r \in \{0, 1\}$, length-unbiased Dr.GRPO ($\beta_{\text{KL}} = 0$, DAPO clip `[0.20, 0.28]`), and analytically gradient-scale-matched reference-relative sequence-level `NOPO`.
4. **`P0-G5` Full Trajectory-Envelope & KL-Matched Evaluation:** Evaluates primary arms across intermediate checkpoints `steps {0, 20, 40, 50, 75, 100}` (explicitly including equal-6,400-forward-rollout `Forward-Only @ step 50`) and true on-policy reverse KL $D_{\text{KL}}(\pi_t \Vert \pi_0)$ via the Schulman $k_3$ estimator.
5. **Cross-Family Replication & Deterministic VRAM Discipline:** `Qwen2.5-Coder-1.5B-Instruct` (Full-Parameter `bf16` + 8-bit AdamW), `HuggingFaceTB/SmolLM3-3B` (LoRA `r=32`, `/no_think` + static `/system_override` anti-drift lock), and `Qwen/Qwen3-4B` (LoRA `r=32`, `/no_think`), plus zero-shot transfer to `HumanEval+`, `MBPP+`, and `CRUXEval-I/O`. Commit `2d61c29` keeps non-reentrant gradient checkpointing enabled below `70 GB` VRAM with VRAM-tiered micro-batches and automatic training micro-batch OOM backoff so exact length-unbiased updates never drop rollouts.

### End-to-End Pipeline Architecture

```mermaid
flowchart TB
    subgraph ENV["1. Zero-Contamination Precomputed Environments"]
        Z3["Z3Spec-1000 (1,200 specs; 5 families; exact-grid pure-AST mutants)"]
        PR["PyRefute-600 (483 tasks; 318 mutants; 0% EvalPlus overlap)"]
    end

    subgraph VER["2. Deterministic Binary Verifiers (r in {0, 1})"]
        VS["T_syn: Z3 simplify+solve-eqs / QF_NIA / QF_BV + 128-Vec Fallback"]
        VR["T_ref(eps): Pure-AST Witness Check (< 1 ms, zero exec/eval)"]
        VE["T_exec: Joint (S(x_0), P_eps(x_0)) Execution Control"]
        SB["Root-Safe Linux Subprocess Sandbox (AST gate, PGID RSS/CPU, FD channel)"]
        VS --> SB
    end

    subgraph RL["3. Compute-Matched RLVR & Causal Controls (Remote GPU Leases)"]
        DR["Dr.GRPO (DAPO clip [0.20, 0.28], beta_KL=0) & Scale-Matched NOPO"]
        VM["VRAM Discipline (< 70 GB grad_ckpt + micro-batch OOM auto-backoff)"]
        DR --- VM
    end

    subgraph AUD["4. SHA-256 Provenance, Analysis & Zero-Defect Verification"]
        MF["SHA-256 Run Manifests (results/manifests/*.json)"]
        AN["analyze_results.py (10k Bootstrap CIs, P0-G5 Envelopes, H1-H4/KC1-KC6)"]
        FG["generate_paper_figures.py (300-DPI PNG + SVG)"]
        VF["verify_paper_numbers.py (--sync / --check --check-gfm)"]
        MF --> AN --> FG --> VF
    end

    Z3 --> VER
    PR --> VER
    VER --> RL --> MF
```

### Verified On-Disk Environment Inventory

| Dataset | Artifact Path | Total Items | Split Partition | Mutants (Pure-AST) | Overlap / Soundness Audit |
|---|---|---:|---|---:|---|
| `Z3Spec-1000` | `src/popper/data/z3spec_1000.json` | `1,200` specs | `400` `train_syn` / `400` `train_ref` / `200` `id_test` / `200` `ood_test` | `800/200` (`coarse`), `800/200` (`narrow`), `770/191` (`ultra_thin`) | `0` cross-split SHA-256 overlaps; `100.0%` `exact_enum` & pure-AST |
| `PyRefute-600` | `src/popper/data/pyrefute_600.json` | `483` tasks | `340` `train` / `143` `test` (`222` `mbpp_disjoint` + `261` `leetcode`) | `318` (`223` train / `95` test) | `0` task-ID, `0` EvalPlus AST-hash & `0` cross/intra-split AST/prompt duplicates |

---

## Headline Results

> **Manifest Provenance Notice:** <!-- POPPER_VAL:results_provenance_notice -->All experimental tables and figures in this section are programmatically generated from committed SHA-256 run manifests (`results/manifests/*.json`) via `scripts/analyze_results.py`, `scripts/generate_paper_figures.py`, and `scripts/verify_paper_numbers.py --sync`. Until the Colab GPU campaign completes and manifests are verified on disk, every unrun GPU metric is explicitly marked `[PENDING_MANIFEST]`. Zero empirical numbers are fabricated or estimated.<!-- /POPPER_VAL:results_provenance_notice -->

### Primary, Cross-Family & Scale Matrix (`Z3Spec-1000`)

<!-- POPPER_BLOCK:readme_headline_results -->
| Backbone | Arm | ID Syn `pass@1` (%) | OOD Syn `pass@1` (%) | OOD Syn `pass@32` (%) | Narrow Ref `pass@1` (%) | Final $D_{\text{KL}}$ |
|---|---|---:|---:|---:|---:|---:|
| Qwen2.5-Coder-1.5B (Full-FT) | Base $\pi_0$ | `[PENDING_MANIFEST:r_q15_base_id1]` | `[PENDING_MANIFEST:r_q15_base_ood1]` | `[PENDING_MANIFEST:r_q15_base_ood32]` | `[PENDING_MANIFEST:r_q15_base_ref1]` | `0.0000` |
| Qwen2.5-Coder-1.5B (Full-FT) | `Forward-Only` (Dr.GRPO) | `[PENDING_MANIFEST:r_q15_fwd_id1]` | `[PENDING_MANIFEST:r_q15_fwd_ood1]` | `[PENDING_MANIFEST:r_q15_fwd_ood32]` | `[PENDING_MANIFEST:r_q15_fwd_ref1]` | `[PENDING_MANIFEST:r_q15_fwd_kl]` |
| Qwen2.5-Coder-1.5B (Full-FT) | `Falsify-Only` (Dr.GRPO) | `[PENDING_MANIFEST:r_q15_fals_id1]` | `[PENDING_MANIFEST:r_q15_fals_ood1]` | `[PENDING_MANIFEST:r_q15_fals_ood32]` | `[PENDING_MANIFEST:r_q15_fals_ref1]` | `[PENDING_MANIFEST:r_q15_fals_kl]` |
| Qwen2.5-Coder-1.5B (Full-FT) | `Exec-Only` (Joint Control) | `[PENDING_MANIFEST:r_q15_exec_id1]` | `[PENDING_MANIFEST:r_q15_exec_ood1]` | `[PENDING_MANIFEST:r_q15_exec_ood32]` | `[PENDING_MANIFEST:r_q15_exec_ref1]` | `[PENDING_MANIFEST:r_q15_exec_kl]` |
| Qwen2.5-Coder-1.5B (Full-FT) | `Popperian-Dual` (Syn+Ref) | `[PENDING_MANIFEST:r_q15_dual_id1]` | `[PENDING_MANIFEST:r_q15_dual_ood1]` | `[PENDING_MANIFEST:r_q15_dual_ood32]` | `[PENDING_MANIFEST:r_q15_dual_ref1]` | `[PENDING_MANIFEST:r_q15_dual_kl]` |
| Qwen2.5-Coder-1.5B (Full-FT) | `Syn+Exec` (Joint Control) | `[PENDING_MANIFEST:r_q15_synexec_id1]` | `[PENDING_MANIFEST:r_q15_synexec_ood1]` | `[PENDING_MANIFEST:r_q15_synexec_ood32]` | `[PENDING_MANIFEST:r_q15_synexec_ref1]` | `[PENDING_MANIFEST:r_q15_synexec_kl]` |
| Qwen2.5-Coder-1.5B (Full-FT) | `NOPO` (`2611.17287`) | `[PENDING_MANIFEST:r_q15_nopo_id1]` | `[PENDING_MANIFEST:r_q15_nopo_ood1]` | `[PENDING_MANIFEST:r_q15_nopo_ood32]` | `[PENDING_MANIFEST:r_q15_nopo_ref1]` | `[PENDING_MANIFEST:r_q15_nopo_kl]` |
| Qwen2.5-Coder-1.5B (Full-FT) | `Falsify-SFT` (Imitation Trap) | `[PENDING_MANIFEST:r_q15_sft_id1]` | `[PENDING_MANIFEST:r_q15_sft_ood1]` | `[PENDING_MANIFEST:r_q15_sft_ood32]` | `[PENDING_MANIFEST:r_q15_sft_ref1]` | `[PENDING_MANIFEST:r_q15_sft_kl]` |
| SmolLM3-3B (`/no_think`, LoRA) | `Forward-Only` | `[PENDING_MANIFEST:r_smol_fwd_id1]` | `[PENDING_MANIFEST:r_smol_fwd_ood1]` | `[PENDING_MANIFEST:r_smol_fwd_ood32]` | `[PENDING_MANIFEST:r_smol_fwd_ref1]` | `[PENDING_MANIFEST:r_smol_fwd_kl]` |
| SmolLM3-3B (`/no_think`, LoRA) | `Falsify-Only` | `[PENDING_MANIFEST:r_smol_fals_id1]` | `[PENDING_MANIFEST:r_smol_fals_ood1]` | `[PENDING_MANIFEST:r_smol_fals_ood32]` | `[PENDING_MANIFEST:r_smol_fals_ref1]` | `[PENDING_MANIFEST:r_smol_fals_kl]` |
| SmolLM3-3B (`/no_think`, LoRA) | `Popperian-Dual` | `[PENDING_MANIFEST:r_smol_dual_id1]` | `[PENDING_MANIFEST:r_smol_dual_ood1]` | `[PENDING_MANIFEST:r_smol_dual_ood32]` | `[PENDING_MANIFEST:r_smol_dual_ref1]` | `[PENDING_MANIFEST:r_smol_dual_kl]` |
| Qwen3-4B (`/no_think`, LoRA) | `Forward-Only` | `[PENDING_MANIFEST:r_q34_fwd_id1]` | `[PENDING_MANIFEST:r_q34_fwd_ood1]` | `[PENDING_MANIFEST:r_q34_fwd_ood32]` | `[PENDING_MANIFEST:r_q34_fwd_ref1]` | `[PENDING_MANIFEST:r_q34_fwd_kl]` |
| Qwen3-4B (`/no_think`, LoRA) | `Popperian-Dual` | `[PENDING_MANIFEST:r_q34_dual_id1]` | `[PENDING_MANIFEST:r_q34_dual_ood1]` | `[PENDING_MANIFEST:r_q34_dual_ood32]` | `[PENDING_MANIFEST:r_q34_dual_ref1]` | `[PENDING_MANIFEST:r_q34_dual_kl]` |
<!-- /POPPER_BLOCK:readme_headline_results -->

### Pre-Registered Hypotheses (`H1–H4`) & Kill Criteria (`KC1–KC6`)

<!-- POPPER_BLOCK:readme_verdicts -->
| ID | Pre-Registered Hypothesis / Kill Criterion | Verdict | Summary |
|---|---|---|---|
| **H1** | Asymmetric Competence Inversion (`Builder's Blindness` vs. `Popperian Transfer`) | `[PENDING_MANIFEST:readme_v_H1]` | `[PENDING_MANIFEST:readme_vs_H1]` |
| **KC1** | Kill Gate for H1 (`>= +2.0 pp` vs. base, `>= +1.5 pp` vs. `Exec-Only`) | `[PENDING_MANIFEST:readme_v_KC1]` | `[PENDING_MANIFEST:readme_vs_KC1]` |
| **H2** | `P0-G5` Pass@k NFL Trajectory Envelope Escape (`>= +4.0 pp` OOD `pass@32`) | `[PENDING_MANIFEST:readme_v_H2]` | `[PENDING_MANIFEST:readme_vs_H2]` |
| **KC2** | Kill Gate for H2 (Dominates `Forward-Only` envelope + `NOPO` + `Syn+Exec`) | `[PENDING_MANIFEST:readme_v_KC2]` | `[PENDING_MANIFEST:readme_vs_KC2]` |
| **H3** | Non-Monotonic Boundary-Measure $\epsilon$ Phase Transition | `[PENDING_MANIFEST:readme_v_H3]` | `[PENDING_MANIFEST:readme_vs_H3]` |
| **KC3** | Kill Gate for H3 (`narrow` beats `coarse` by `>= +2.0 pp`) | `[PENDING_MANIFEST:readme_v_KC3]` | `[PENDING_MANIFEST:readme_vs_KC3]` |
| **H4** | Code Falsification SFT Imitation Trap (`<= -10 pp`) & Real-Python OOD Transfer | `[PENDING_MANIFEST:readme_v_H4]` | `[PENDING_MANIFEST:readme_vs_H4]` |
| **KC4** | Phase-0 Blind-Spec Leakage Gate (`< 15.0%`) | `[PENDING_MANIFEST:readme_v_KC4]` | `[PENDING_MANIFEST:readme_vs_KC4]` |
| **KC5** | Spurious-Reward Memorization Gate (`<= +2.5 pp`, `arXiv:2506.10947`) | `[PENDING_MANIFEST:readme_v_KC5]` | `[PENDING_MANIFEST:readme_vs_KC5]` |
| **KC6** | Cross-Family Generality Gate (`SmolLM3-3B` directional replication) | `[PENDING_MANIFEST:readme_v_KC6]` | `[PENDING_MANIFEST:readme_vs_KC6]` |
<!-- /POPPER_BLOCK:readme_verdicts -->

---

## Publication Figures

All four figures regenerate deterministically (`300 DPI` PNG + SVG) from `results/manifests/aggregated_summary.json` via `python scripts/generate_paper_figures.py`:

| Figure | Preview | Description |
|---|---|---|
| **Fig. 1** | ![Figure 1: Pass@k Frontier & NFL Trade-Off](paper/figures/fig1_nfl_frontier.png) | Unbiased `pass@k` ($k \in \{1,4,16,32\}$) curves on `Z3Spec-1000` ID & depth-3 OOD + `arXiv:2610.39295` NFL trade-off panel |
| **Fig. 2** | ![Figure 2: P0-G5 KL Trajectory Envelopes](paper/figures/fig2_kl_trajectory_envelope.png) | `P0-G5` empirical on-policy reverse KL $D_{\text{KL}}(\pi_t \Vert \pi_0)$ vs. `pass@32` & `pass@1` envelopes (`steps {0..100}`) |
| **Fig. 3** | ![Figure 3: Mechanistic Ablations](paper/figures/fig3_mechanistic_ablations.png) | Certified $\epsilon$-band phase transition (`coarse`/`narrow`/`ultra_thin`), Joint $\mathcal{T}_{\text{exec}}$ control, `Falsify-SFT` trap, & `Spurious-Reward` probe |
| **Fig. 4** | ![Figure 4: Cross-Family & Real-Python OOD Transfer](paper/figures/fig4_cross_family_and_ood_transfer.png) | Cross-family (`SmolLM3-3B`) & scale (`Qwen3-4B`) replication + real-Python `PyRefute-600`, `HumanEval+`, `MBPP+`, & `CRUXEval-I/O` transfer |

---

## Repository Architecture

```text
popper/
├── configs/                               # Pre-registered campaign YAML configs (Phase-0 + Blocks 1–4)
│   ├── phase0_pilot.yaml
│   ├── qwen15b_core_matrix.yaml           # Block 1: 1.5B Full-FT core 5-arm matrix (3 seeds)
│   ├── qwen15b_mechanistic.yaml           # Block 2: Exec-Only, epsilon sweep, PyRefute, SFT, Spurious
│   ├── cross_family_smollm3.yaml          # Block 3: SmolLM3-3B (/no_think + /system_override)
│   └── scale_qwen3_4b.yaml                # Block 4: Qwen3-4B scale check
├── paper/
│   ├── popper.md                          # Full pre-registered manuscript with syncable POPPER markers
│   ├── references.bib                     # 24 live-verified arXiv BibTeX entries
│   └── figures/                           # Generated PNG/SVG figures (fig1_nfl_frontier .. fig4_cross_family_and_ood_transfer)
├── results/
│   └── manifests/                         # SHA-256 verified JSON run manifests & aggregated_summary.json
├── scripts/
│   ├── build_precomputed_datasets.py      # Deterministic Z3Spec-1000 & PyRefute-600 dataset builder
│   ├── colab_phase0_pilot.py              # Remote Phase-0 GPU gate calibration pilot
│   ├── launch_campaign.py                 # Full campaign catalog & atomic Colab runner
│   ├── mega_burst.py                      # GPU-aware <=38-min atomic mega-burst campaign orchestrator
│   ├── analyze_results.py                 # SHA-256 manifest aggregator, bootstrap CIs, P0-G5 envelopes & H1–H4/KC1–KC6 verdicts
│   ├── generate_paper_figures.py          # Deterministic 300-DPI PNG + SVG publication figure generator
│   └── verify_paper_numbers.py            # Zero-dep strict syncer & verifier (SHA-256, exact numbers, BibTeX, PII, GFM/LaTeX)
├── src/popper/
│   ├── envs/
│   │   ├── z3spec.py                      # Z3Spec-1000 procedural generator, exact QF_LIA/QF_BV lowerer & 128-vector fallback
│   │   ├── mutants.py                     # Exact-grid / Clopper-Pearson epsilon-band certification & pure-AST mutator
│   │   ├── pyrefute.py                    # Zero-overlap PyRefute-600 loader, EvalPlus audit & 64-vector oracle grading
│   │   └── sandbox.py                     # Root-safe Linux subprocess sandbox (AST gate, process-group RSS/CPU, dedicated FD)
│   ├── rl/
│   │   ├── dr_grpo.py                     # Unbiased Dr.GRPO (DAPO clip) & analytically scale-matched sequence-level NOPO
│   │   ├── prompts.py                     # Tri-task prompts (T_syn, T_ref, Joint T_exec) & SmolLM3-3B anti-drift lock
│   │   ├── checkpoints.py                 # Atomic checkpoint save/resume & wall-clock lease guard
│   │   └── colab_runner.py                # Unified GPU training & multi-suite evaluation engine
│   ├── eval/
│   │   ├── nfl_diagnostic.py              # Unbiased pass@k, arXiv:2610.39295 diagnostics & P0-G5 envelope dominance check
│   │   ├── stats.py                       # 10,000-resample paired stratified bootstrap, permutation & exact McNemar tests
│   │   └── runner.py                      # Local/remote evaluation harness (Z3Spec, PyRefute, HumanEval+, MBPP+, CRUXEval)
│   ├── analysis/
│   │   └── manifest.py                    # Canonical SHA-256 manifest writer, schema validator & zero-PII privacy gate
│   └── data/
│       ├── z3spec_1000.json               # Precomputed 1,200/1,200 z3_unsat specs + 100% pure-AST certified mutants
│       └── pyrefute_600.json              # Precomputed 483 verified real-Python tasks (318 mutants, 0% EvalPlus overlap)
├── tests/                                 # 6 deterministic offline unit-test suites (Z3, sandbox, leakage, RL, NFL, packaging)
└── .github/workflows/ci.yml               # Continuous integration (unit tests, packaging & verifier dry-check)
```

---

## Quickstart

### 1. Local Setup, Unit Tests & Pre-GPU Verification (CPU-Only, Zero Downloads)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Run all 6 offline verification suites (Z3 soundness & tactics, sandbox escape resistance,
# EvalPlus zero-overlap, SmolLM3 anti-drift & Dr.GRPO/NOPO scale invariance, NFL/stats, manifests)
pytest -q

# Run the 200+ check strict verifier in pre-GPU mode (validates marker balance, BibTeX schema,
# on-disk dataset stats, manifest SHA-256s, repo-wide zero-PII/paths, GFM/LaTeX & live gh /markdown)
python scripts/verify_paper_numbers.py --check --allow-pending --check-gfm
```

### 2. Reproducing the Remote Colab GPU Campaign (`scripts/mega_burst.py`)

Training runs execute strictly on remote leased GPUs (`L4` / `A100` / `H100`, with `T4` reserved for Phase-0 calibration) inside atomic `<= 38-min` burst leases that write SHA-256 verified JSON manifests into `results/manifests/`. Provide your lease-broker binary via `--lease-broker` or `POPPER_COLAB_LEASE_BROKER` (never commit personal accounts, emails, or tokens):

```bash
export POPPER_COLAB_LEASE_BROKER="/path/to/your/lease-broker"

# Step 1: Phase-0 calibration pilot (verifies KC4 blind-spec < 15%, P0-G6 z3_fallback < 2%,
# truncation < 5%, SmolLM3-3B /no_think lock, and 1.5B Full-FT throughput/VRAM)
python scripts/mega_burst.py \
  --worker-name p0-cal \
  --gpu T4 \
  --queue phase0_calibration

# Step 2: Launch disjoint campaign worker queues (example: Block 1 seed-42 core arms on L4/A100)
python scripts/mega_burst.py \
  --worker-name b1-s42 \
  --gpu L4 \
  --queue \
    base_qwen15b \
    b1_qwen15b_forward_only_s42 \
    b1_qwen15b_falsify_only_s42 \
    b1_qwen15b_popperian_dual_s42 \
    b1_qwen15b_nopo_s42 \
    b1_qwen15b_syn_exec_s42
```

### 3. Reproducible Analysis, Figures & Strict Paper Verification

Once GPU run manifests land in `results/manifests/`, regenerate every summary table, figure, and synced manuscript/README value deterministically:

```bash
# 1. Verify every manifest SHA-256, compute 10,000-resample paired CIs, P0-G5 envelopes & H1-H4/KC1-KC6 verdicts
python scripts/analyze_results.py

# 2. Generate all 4 publication figures (300-DPI PNG + SVG) in paper/figures/
python scripts/generate_paper_figures.py

# 3. Sync every empirical table, inline Abstract number, verdict, and SHA-256 ledger into paper/popper.md & README.md
python scripts/verify_paper_numbers.py --sync

# 4. Run strict zero-tolerance verification (0 pending markers, 100% SHA-256 match, exact numeric parity,
#    BibTeX parity & balanced braces, zero-PII/secrets, strict GFM/LaTeX hygiene, and live GitHub GFM render)
python scripts/verify_paper_numbers.py --check --check-gfm
```

Prior to GPU campaign completion, verify repository hygiene without failing on unrun GPU placeholders:

```bash
python scripts/verify_paper_numbers.py --check --allow-pending --check-gfm
```

---

## Reproducibility & Manifest SHA-256 Provenance

Every manifest in `results/manifests/*.json` embeds a canonical `content_sha256` digest computed by `src/popper/analysis/manifest.py` (canonical sorted JSON with `content_sha256` omitted) and is checked by both `scripts/analyze_results.py` and `scripts/verify_paper_numbers.py --check`.

<!-- POPPER_BLOCK:readme_manifest_sha256 -->
| Run ID | File | Model | Arm | Seed | GPU | CU | Canonical `content_sha256` |
|---|---|---|---|---:|---|---:|---|
| `[PENDING_MANIFEST:manifest_ledger]` | `results/manifests/*.json` | — | — | — | — | — | `[PENDING_MANIFEST:manifest_sha256]` |
<!-- /POPPER_BLOCK:readme_manifest_sha256 -->

---

## AI Involvement and Transparency Disclosure

AI coding and research agents were heavily involved across the creation, execution, analysis, auditing, and writing of POPPER under the human author's direction, oversight, and release approval:

- **Ideation & Literature Review:** Literature search, prior-art comparison, and live arXiv metadata verification.
- **Experimental Design & Software Implementation:** Environment construction (`Z3Spec-1000`, `PyRefute-600`), AST-to-Z3 verification, root-safe sandbox hardening, Dr.GRPO/NOPO training code, and offline unit tests.
- **Remote GPU Experiment Orchestration:** Automated remote GPU burst execution, memory/throughput tuning, and SHA-256 manifest synchronization.
- **Statistical Verification, Figures & Adversarial Auditing:** Bootstrap/permutation pipelines, colorblind-safe Okabe-Ito figures, independent adversarial security/soundness/math reviews, and automated number/GFM parity checks.
- **Manuscript & Documentation Writing:** Drafting and editing `paper/popper.md`, `README.md`, and reproducibility tooling.

All reported numbers, tables, verdicts, and figures are strictly bound to SHA-256-verified manifests (`results/manifests/*.json`) and validated deterministically by `scripts/verify_paper_numbers.py` and offline `pytest` suites so no empirical result is fabricated or manually transcribed. The human author directed the research program and holds final responsibility for oversight and release approval.

---

## License & Citation

POPPER is released under the [MIT License](LICENSE). All models (`Qwen/Qwen2.5-Coder-1.5B-Instruct`, `HuggingFaceTB/SmolLM3-3B`, `Qwen/Qwen3-4B`) and benchmarks (`mbpp`, `LeetCodeDataset`, `HumanEval+`, `MBPP+`, `CRUXEval`) are public, ungated open-research artifacts. Full bibliographic metadata is also provided in [CITATION.cff](CITATION.cff).

```bibtex
@misc{mabansag2026popper,
  title  = {{POPPER}: The Falsification Inversion --- Why Training {LLMs} to Refute Programs Breaks {RLVR}'s Pass@k No-Free-Lunch Frontier and Out-Transfers Forward Synthesis},
  author = {Vj Mabansag},
  year   = {2026},
  month  = dec,
  url    = {https://github.com/M1Vj/popper}
}
```
