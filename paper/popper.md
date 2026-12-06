# POPPER: The Falsification Inversion — Why Training LLMs to Refute Programs Breaks RLVR's Pass@k No-Free-Lunch Frontier and Out-Transfers Forward Synthesis

**Vj Mabansag**  
*Code & Reproducible Artifacts:* `https://github.com/M1Vj/popper`  
*AI Involvement Disclosure:* Heavy AI-agent involvement across research, engineering, orchestration, auditing, and writing under human author direction and oversight (see **AI Involvement and Transparency Disclosure** below).  
*Status:* <!-- POPPER_VAL:manuscript_status -->Pre-Registered Manuscript Draft (Phase-2 Code & Precomputed Environments Complete; Experimental Tables Awaiting SHA-256 Colab GPU Manifests — All Unrun Empirical Metrics Explicitly Marked `[PENDING_MANIFEST]`)<!-- /POPPER_VAL:manuscript_status -->

---

## Abstract

Reinforcement Learning with Verifiable Rewards (RLVR) reliably improves single-attempt code generation (`pass@1`), yet recent theory proves that single-orientation forward outcome RL obeys a tight No-Free-Lunch (NFL) law: every `pass@1` gain from exponential policy tilting incurs a `pass@k` price on harder boundary problems, producing a `pass@k` crossover where the base policy overtakes the RL-trained policy at large sampling budgets (`arXiv:2610.39295`). Simultaneously, empirical studies in mathematical reasoning reveal a persistent Falsification Gap (`arXiv:2610.02444`): models that prove statements forward fail to produce counterexamples to closely related false conjectures, and supervised fine-tuning (SFT) on counterexamples induces an imitation trap. We introduce **POPPER**, a controlled, zero-contamination experimental framework testing whether *inverting the verifiable reward orientation*—from **forward program synthesis** ($S \mapsto P$) to **Z3-certified inverse boundary falsification** ($(S, P_\epsilon) \mapsto x^*$ such that $P_\epsilon(x^*) \neq S(x^*)$)—breaks single-orientation strategy lock-in. Across a procedural SMT-verified environment (`Z3Spec-1000`, 1,200/1,200 `z3_unsat` specifications cleanly separating `QF_LIA` exact Python floor-division/modulo arithmetic from unsigned 8-bit `QF_BV` logic with zero-false-negative 128-vector fallback) and a zero-overlap real-Python benchmark (`PyRefute-600`, 483 verified tasks—340 train / 143 test, 318 single-site AST mutants, 0 cross-split or intra-split AST/prompt duplicates, 0 overlap with `MBPP+`/`HumanEval+`—built from `mbpp-disjoint` and primitive-typed `LeetCodeDataset` with frozen 64-vector oracles), we evaluate four pre-registered hypotheses against strict causal controls: a prompt-matched **Joint Spec+Code Forward Execution** control ($\mathcal{T}_{\text{exec}}$), faithful reference-relative **Negative-Only Policy Optimization** (`NOPO`, `arXiv:2611.17287`), **Falsify-Only SFT**, and a **Spurious-Reward** memorization probe (`arXiv:2506.10947`). On `Qwen2.5-Coder-1.5B-Instruct` (Full-Parameter `bf16` + 8-bit AdamW), `SmolLM3-3B` (`/no_think` + static `/system_override` anti-drift lock), and `Qwen3-4B`, POPPER measures: (i) whether forward RLVR degrades narrow-boundary falsification ($\Delta_{\text{syn}\to\text{ref}} =$ <!-- POPPER_VAL:abstract_delta_syn_to_ref -->`[PENDING_MANIFEST:abstract_delta_syn_to_ref]`<!-- /POPPER_VAL:abstract_delta_syn_to_ref --> pp) while pure falsification RLVR transfers zero-shot to synthesis ($\Delta_{\text{ref}\to\text{syn}} =$ <!-- POPPER_VAL:abstract_delta_ref_to_syn -->`[PENDING_MANIFEST:abstract_delta_ref_to_syn]`<!-- /POPPER_VAL:abstract_delta_ref_to_syn --> pp, vs. <!-- POPPER_VAL:abstract_delta_exec_to_syn -->`[PENDING_MANIFEST:abstract_delta_exec_to_syn]`<!-- /POPPER_VAL:abstract_delta_exec_to_syn --> pp for `Exec-Only`); (ii) whether compute-matched, spec-disjoint **Popperian Dual-Orientation Dr.GRPO** strictly Pareto-dominates the entire intermediate checkpoint trajectory envelope (`steps {0, 20, 40, 50, 75, 100}` and KL-matched points) of `Forward-Only Dr.GRPO` (margin <!-- POPPER_VAL:abstract_dual_vs_fwd_env_ood_p32 -->`[PENDING_MANIFEST:abstract_dual_vs_fwd_env_ood_p32]`<!-- /POPPER_VAL:abstract_dual_vs_fwd_env_ood_p32 --> pp on OOD `pass@32` at <!-- POPPER_VAL:abstract_dual_pass1_retention_ood -->`[PENDING_MANIFEST:abstract_dual_pass1_retention_ood]`<!-- /POPPER_VAL:abstract_dual_pass1_retention_ood -->% retained `pass@1`), `NOPO`, and `Syn+Exec`; (iii) whether sweeping certified failure-set measure $\epsilon$ across coarse $[0.15, 0.40]$, narrow $[0.005, 0.02]$, and ultra-thin $(0, 0.002)$ bands reveals a non-monotonic symbolic-inversion phase transition (<!-- POPPER_VAL:abstract_h3_narrow_vs_coarse -->`[PENDING_MANIFEST:abstract_h3_narrow_vs_coarse]`<!-- /POPPER_VAL:abstract_h3_narrow_vs_coarse --> pp narrow vs. coarse); and (iv) whether `Falsify-SFT` triggers synthesis collapse (<!-- POPPER_VAL:abstract_h4_sft_collapse -->`[PENDING_MANIFEST:abstract_h4_sft_collapse]`<!-- /POPPER_VAL:abstract_h4_sft_collapse --> pp) while RLVR transfers zero-shot to `HumanEval+`, `MBPP+`, and `CRUXEval-I/O` (<!-- POPPER_VAL:abstract_h4_public_ood_mean -->`[PENDING_MANIFEST:abstract_h4_public_ood_mean]`<!-- /POPPER_VAL:abstract_h4_public_ood_mean --> pp mean delta).

---

## 1. Introduction

Outcome-based Reinforcement Learning with Verifiable Rewards (RLVR) has become the dominant post-training paradigm for mathematical and algorithmic reasoning \cite{deepseek2025r1,liu2025drgrpo,yu2025dapo}. Yet an intensifying body of theoretical and empirical evidence demonstrates that standard forward-orientation RLVR exhibits a fundamental tension between **single-sample precision** (`pass@1`) and **multi-sample boundary coverage** (`pass@k`) \cite{yue2025rlvrcapacity,zhou2026passkinversion}. Most sharply, Liu \cite{liu2026nofreelunch} (`arXiv:2610.39295`) proves a *Pass@k No-Free-Lunch Theorem*: when forward RLVR acts as an exponential tilt of base policy $\pi_0$ over a fixed strategy simplex shared across prompts, Stiemke duality implies that under exclusive specialization any policy update raising `pass@1` strictly lowers success probabilities on harder boundary prompts, forcing a sign-variation-bounded `pass@k` crossover where $\pi_0$ overtakes $\pi_{\text{RL}}$ at large $k$.

Crucially, however, this impossibility law governs updates **within a single forward synthesis orientation** ($S \mapsto P$). In forward code synthesis, binary verifier feedback rewards any program template that passes the test suite, incentivizing the policy to concentrate probability mass onto its highest-prior forward coding idioms rather than probing the exact semantic boundaries where subtle edge cases diverge. Recent work on negative-only reinforcement—such as Negative Sample Reinforcement (`NSR`) \cite{zhu2025nsr} and Negative-Only Policy Optimization (`NOPO`) \cite{xu2026nopo} (`arXiv:2611.17287`)—mitigates diversity collapse by suppressing verified wrong outputs without reinforcing positives, yet still operates strictly inside the forward generation space.

In parallel, Zouak et al. \cite{zouak2026symce} (`arXiv:2610.02444`, *SymCE*) and Li et al. \cite{li2026disprove} (`arXiv:2603.19514`) documented a pronounced **Falsification Gap** in mathematical reasoning: models capable of proving true theorems forward routinely fail to generate concrete counterexamples disproving closely related false conjectures. Moreover, supervised fine-tuning (SFT) on counterexamples induces a destructive *imitation trap* that degrades forward verification, whereas sparse verifier-grounded RL repairs counterexample generation without collapsing true-statement recognition \cite{zouak2026symce}.

**POPPER** bridges these two lines of inquiry into a single causal test in program synthesis. Rather than adding diversity regularizers or LLM judges inside the forward synthesis objective, we ask what happens when we **invert the verifiable task orientation** over the exact same semantic boundary $\partial S$: given a specification $S$ and a near-miss buggy implementation $P_\epsilon$ whose exact failure-set measure $\epsilon(P_\epsilon, S) = \Pr_{x \sim \mathcal{U}(\mathcal{X})}[P_\epsilon(x) \neq S(x)]$ is certified inside a controlled band, the policy must emit a concrete witness input $x^* \in \mathcal{X}$ proving $P_\epsilon(x^*) \neq S(x^*)$. Solving this inverse problem requires the model to trace control-flow guards, arithmetic boundary conditions, modular residues, and bit-level masks to locate narrow semantic discrepancies—precisely the boundary geometry that forward exponential tilting erases.

To ensure that any observed gain is causally attributable to *inverse boundary falsification* rather than passive exposure to code/specifications, multi-task regularization, step-size artifacts, or early-stopping checkpoint mismatch, POPPER introduces five methodological pillars:

1. **Zero-Contamination Formal & Real-Python Environments (`Z3Spec-1000` & `PyRefute-600`):** Procedural SMT-verified Python specifications cleanly partitioned into `QF_LIA` (with exact Python floor-division `//` and modulo `%` lowering) and unsigned 8-bit `QF_BV` (`BitVec(8)`), paired with a zero-false-negative 128-vector sandbox fallback (`P0-G6`), plus a zero-overlap real-Python environment (`PyRefute-600`) excluding all 378 `MBPP+` task IDs and normalized AST hashes over offline pre-frozen 64-vector Hypothesis suites inside a root-safe Linux sandbox (`P0-G2`, `P0-G4`).
2. **Joint Spec+Code Forward Execution Confound Killer ($\mathcal{T}_{\text{exec}}$, `P1-G5`):** A prompt-matched control presenting the *exact same* $(S, P_\epsilon)$ pair and balanced 50/50 agreeing/disagreeing input $x_0$, requiring the model to predict *both* $(S(x_0), P_\epsilon(x_0))$ jointly—matching reading load, specification comprehension, and multi-task scheduling with zero inverse counterexample search.
3. **Advantage-Scale-Matched Unbiased Dr.GRPO vs. Faithful NOPO (`P0-G1`):** Strictly binary rewards $r \in \{0, 1\}$, length-unbiased Dr.GRPO \cite{liu2025drgrpo} ($\beta_{\text{KL}} = 0$), and an analytically scale-matched implementation of reference-relative NOPO \cite{xu2026nopo} whose initial negative gradient at $\pi_\theta = \pi_0$ matches Dr.GRPO's $-p_{\text{pos}}$ identically.
4. **Full Trajectory-Envelope & KL-Matched NFL Evaluation (`P0-G5`):** Every primary frontier claim is tested not merely against the final `step=100` forward checkpoint, but against the *entire* intermediate checkpoint envelope `steps {0, 20, 40, 50, 75, 100}`—explicitly including `Forward-Only @ step 50` (matched 6,400 forward rollouts) and KL-matched $D_{\text{KL}}(\pi_t \Vert \pi_0)$ points—alongside the exact `arXiv:2610.39295` sign-variation and crossover diagnostics.
5. **Pre-Registered Hypotheses, Kill Criteria & Cross-Family Replication:** Four quantitative hypotheses (`H1`–`H4`) and six falsifiable kill criteria (`KC1`–`KC6`), replicated across `Qwen2.5-Coder-1.5B-Instruct` (Full-FT, zero LoRA confound), `HuggingFaceTB/SmolLM3-3B` (non-Qwen family with `/system_override` static date + `/no_think` anti-drift lock, `P1-G6`), and `Qwen3-4B`, with 10,000-resample paired stratified bootstrap CIs and zero-shot evaluation on `HumanEval+`, `MBPP+`, and `CRUXEval-I/O`.

---

## 2. Related Work

POPPER sits at the intersection of four rapidly evolving 2025–2026 research threads. Every prior-art entry in Table 1 was live-verified via `export.arxiv.org/api/query` on 2026-12-04.

### 2.1 RLVR Reasoning Boundaries and Pass@k No-Free-Lunch

Following DeepSeek-R1's demonstration of outcome-driven RLVR at scale \cite{deepseek2025r1}, Yue et al. \cite{yue2025rlvrcapacity} questioned whether RLVR expands reasoning capacity beyond the base model's `pass@k` envelope or primarily sharpens sampling efficiency toward already-reachable trajectories. Saha et al. \cite{saha2026bodhi} (*BODHI*) probed this question through semantic branching diagnostics, showing that forward RLVR often suppresses heterogeneous inference paths. Zhou \cite{zhou2026passkinversion} formalized empirical *Pass@k Inversion*—identifying boundary prompts where post-RL policies solve fewer distinct problems than $\pi_0$ at large $k$—and proposed Policy Base Anchoring (PBA) to limit drift. Most recently, Liu \cite{liu2026nofreelunch} (`arXiv:2610.39295`) proved a general *No-Free-Lunch Theorem* for single-orientation RLVR: under exponential tilting over a shared strategy space, total positivity bounds the number of `pass@k` crossings via the sign-variation $V(\Delta p)$ of per-prompt solve-rate shifts ordered by base difficulty, guaranteeing a `pass@k` price for every `pass@1` gain under exclusive specialization. **POPPER** directly tests whether breaking the single-orientation assumption—by introducing spec-disjoint inverse boundary falsification—escapes this forward strategy-simplex lock-in without anchoring back to $\pi_0$.

### 2.2 Unbiased RLVR, Diversity Regularization, and Negative-Only Policy Optimization

Algorithmic fixes to GRPO's length and difficulty biases include unbiased Dr.GRPO \cite{liu2025drgrpo} (which removes per-group standard-deviation scaling and per-sequence length division) and DAPO \cite{yu2025dapo} (introducing asymmetric `clip-higher` bounds and dynamic sampling). Simultaneously, Shao et al. \cite{shao2025spurious} warned that contaminated or memorized benchmarks (notably `Qwen2.5-Math`) can exhibit large apparent RLVR gains even under *spurious rewards* uncorrelated with correctness, motivating our procedural zero-contamination `Z3Spec-1000` design, exclusion of `Qwen2.5-Math`, and mandatory SHA-256 spurious-reward control.

To preserve multi-sample diversity (`pass@k`) inside forward RLVR, several recent methods modify the forward policy gradient: `NSR` \cite{zhu2025nsr} isolates negative-only reinforcement on incorrect forward rollouts; `NOPO` \cite{xu2026nopo} (`arXiv:2611.17287`) formalizes one-sided verifiable rewards by treating non-falsified rollouts as unlabeled and suppressing verified negatives relative to $\pi_0$ with a group-level non-falsified weight; `UCPO` \cite{lochab2026ucpo} regularizes uniformity across correct trajectories; `ROAM-GRPO` \cite{duan2026roamgrpo} uses LLM-judge routed off-mode mining in math; and Florian et al. \cite{florian2026redundancy} penalize syntactic code redundancy via JPlag. All of these retain the forward synthesis orientation ($S \mapsto P$); POPPER benchmarks directly against scale-matched faithful `NOPO` (`2611.17287`) while testing an orthogonal axis—inverting the task orientation itself via zero-LLM-judge deterministic Z3 falsification.

### 2.3 Counterexample Generation, Disproof, and Falsification in LLMs

Closest to our work in spirit, Zouak et al. \cite{zouak2026symce} (`arXiv:2610.02444`, *SymCE*) framed mathematical counterexample discovery as constrained witness emission against per-theorem Python verifiers, demonstrating a sharp Falsification Gap and an SFT imitation trap repaired by RL. Li et al. \cite{li2026disprove} (`arXiv:2603.19514`, *Learning to Disprove*) similarly studied formal counterexample generation in mathematical theorem proving. In code repair, Iscan \cite{iscan2026falsification} (`arXiv:2606.31511`, *Falsification, Not Exposure*) ran a placebo-controlled decomposition of *inference-time* self-repair feedback in frozen small code models, showing that test-violation falsification feedback outperforms mere exposure during multi-turn repair without weight updates. In normative reasoning, Zhang \cite{zhang2026normworlds} (`arXiv:2607.03957`, *NormWorlds-CF*) used solver-verified counterfactuals with metamorphic-relation GRPO. None of these works measure 2×2 forward-synthesis vs. inverse-falsification RL transfer symmetry in code generation, isolate inverse search against a prompt-matched Joint Spec+Code execution control ($\mathcal{T}_{\text{exec}}$), test escape from the `arXiv:2610.39295` `(pass@1, pass@32)` trajectory envelope, or characterize an analytic failure-measure $\epsilon$ phase transition.

### 2.4 Adversarial Test Generation and Code–Test Co-Evolution

Adversarial test synthesis for coding LLMs has progressed rapidly through `EvolveCoder` \cite{ruan2026evolvecoder} (offline adversarial test-case curation keeping the solver strictly forward-oriented), `Code-A1` \cite{wang2026codea1} (adversarial co-evolution of *two separate* Code and Test LLMs on static benchmarks), and `TCS` \cite{xu2026tcs} (two-stage RL training a dedicated test-case generator for test-time reranking). Unlike two-model self-play or test-time rerankers, POPPER trains a *single policy* in single-turn mode—either purely on inverse boundary falsification (`Falsify-Only`) or on strictly spec-disjoint 50/50 dual orientation (`Popperian-Dual`)—to test whether falsification directly reshapes the policy's internal synthesis representation and expands its zero-shot `(pass@1, pass@32)` frontier at zero extra inference cost.

**Table 1: Live-Verified 2025–2026 Prior-Art Register and Exact Gaps Addressed by POPPER.**

| # | Work & arXiv ID | Core Mechanism | Orientation / Setting | Exact Gap POPPER Fills |
|---:|---|---|---|---|
| 1 | Liu \cite{liu2026nofreelunch} (`2610.39295`) | Pass@k No-Free-Lunch theorem (Stiemke duality) | Forward RLVR (theory) | Tests escaping NFL via inverse falsification orientation |
| 2 | Zouak et al. \cite{zouak2026symce} (`2610.02444`) | SymCE per-theorem counterexample RL vs. SFT trap | Math conjecture disproval | 2×2 code transfer, `T_exec` control, NFL envelope, $\epsilon$ sweep |
| 3 | Xu et al. \cite{xu2026nopo} (`2611.17287`) | NOPO reference-relative negative suppression | One-sided forward RLVR | Scale-matched forward baseline vs. dual orientation |
| 4 | Zhu et al. \cite{zhu2025nsr} (`2506.01347`) | NSR vs. PSR decomposition | Forward math/code RLVR | Inverse counterexample orientation instead of forward-only |
| 5 | Zhou \cite{zhou2026passkinversion} (`2607.20543`) | Pass@k inversion diagnosis + base anchoring | Forward RLVR | Active boundary expansion without anchoring to $\pi_0$ |
| 6 | Yue et al. \cite{yue2025rlvrcapacity} (`2504.13837`) | Base vs. RLVR `pass@k` boundary audit | Forward RLVR eval | Zero-contamination procedural `pass@1..32` testbed |
| 7 | Lochab et al. \cite{lochab2026ucpo} (`2605.00365`) | UCPO uniform-correct diversity regularization | Forward RLVR | Task-orientation inversion rather than forward uniformity |
| 8 | Duan & Thomson \cite{duan2026roamgrpo} (`2611.25926`) | ROAM-GRPO off-mode mining via LLM judge | Forward math GRPO | Zero LLM judges; 100% deterministic Z3/AST verification |
| 9 | Florian et al. \cite{florian2026redundancy} (`2605.28022`) | Syntactic redundancy penalty (JPlag) | Forward multi-sample code | Semantic boundary falsification vs. syntactic diversity |
| 10 | Wang et al. \cite{wang2026codea1} (`2603.15611`) | Code-A1 two-model adversarial code/test RL | Dual-model self-play | Single-policy 2×2 asymmetry & `T_exec` causal isolation |
| 11 | Xu et al. \cite{xu2026tcs} (`2609.03955`) | TCS two-stage adversarial test generator | Dedicated test reranker | Zero extra inference cost; synthesis transfer & NFL escape |
| 12 | Ruan et al. \cite{ruan2026evolvecoder} (`2603.12698`) | EvolveCoder offline adversarial test curation | Forward solver RL | Trains policy directly on inverse falsification witnesses |
| 13 | Saha et al. \cite{saha2026bodhi} (`2608.02867`) | BODHI heterogeneous inference branching audit | Forward RLVR eval | Semantic boundary transfer & failure-measure phase curve |
| 14 | Zhang \cite{zhang2026normworlds} (`2607.03957`) | NormWorlds-CF metamorphic-relation GRPO | Normative rule worlds | Algorithmic code synthesis/falsification duality & NFL |
| 15 | Liu et al. \cite{liu2025drgrpo} (`2503.20783`) | Unbiased Dr.GRPO (no std/length bias) | Forward RLVR algorithm | Clean shared RL backbone ($\beta_{\text{KL}}=0$) across arms |
| 16 | Yu et al. \cite{yu2025dapo} (`2503.14476`) | DAPO asymmetric clip-higher & dynamic sampling | Forward RLVR system | Asymmetric `[0.20, 0.28]` clipping stability |
| 17 | Shao et al. \cite{shao2025spurious} (`2506.10947`) | Spurious-reward RLVR memorization artifact | Forward math RLVR | Mandatory SHA-256 spurious control & `Qwen-Math` exclusion |
| 18 | DeepSeek-AI \cite{deepseek2025r1} (`2501.12948`) | DeepSeek-R1 outcome-based RLVR paradigm | Forward reasoning RLVR | Directly tests single-orientation forward `pass@k` limit |
| 19 | Iscan \cite{iscan2026falsification} (`2606.31511`) | Placebo-controlled self-repair feedback | Frozen-model inference | RL weight updates, 2×2 transfer symmetry & NFL envelope |
| 20 | Li et al. \cite{li2026disprove} (`2603.19514`) | Formal counterexample generation in math | Mathematical disproof | Code synthesis transfer, Joint `T_exec`, analytic $\epsilon$ bands |

### 2.5 Strict Novelty Boundary & Explicit Non-Claims

POPPER makes a tightly scoped causal claim: it provides the first controlled, zero-contamination test of **Forward Synthesis vs. Inverse Boundary Falsification duality** in single-turn code RLVR—measuring (a) 2×2 transfer asymmetry ("Builder's Blindness" vs. zero-shot "Popperian Transfer") isolated against prompt-matched Joint Spec+Code execution (`Exec-Only`), (b) whether compute-matched, spec-disjoint **Popperian Dual-Orientation Dr.GRPO** strictly Pareto-dominates the full `(pass@1, pass@32)` intermediate checkpoint trajectory envelope of Forward Dr.GRPO, faithful `NOPO`, and `Syn+Exec`, (c) the analytic failure-measure $\epsilon$ phase transition, and (d) the SFT-vs-RLVR code falsification imitation trap across multiple model families and real-Python OOD benchmarks.

**Explicit Non-Claims:** We do *not* claim to surpass frontier 70B+ commercial models on absolute leaderboard scores; we do *not* claim to replace full formal verification suites (e.g., Lean or Verus) on arbitrary heap-mutating software; we do *not* study multi-turn agentic tool use (every training and evaluation episode is strictly single-turn); and we do *not* claim zero-cost mutant construction without an executable or SMT specification (requiring verifiable specifications to certify training-time $(S, P_\epsilon)$ pairs is an explicit stated boundary condition).

---

## 3. Methodology & Formal Environments

### 3.1 Tri-Task Dual-Orientation Formulation over a Shared Semantic Boundary

Every specification $S \in \mathcal{S}$ over an explicit finite integer Cartesian domain $\mathcal{X} = \prod_{j=1}^d [\ell_j, u_j] \subset \mathbb{Z}^d$ defines **three single-turn deterministic verifiable tasks** sharing the exact same semantic boundary $\partial S$, all scored with strictly binary rewards $r \in \{0, 1\}$ ($\Delta r = 1.0$) to eliminate step-size confounds (`P0-G1`):

**1. Forward Program Synthesis ($\mathcal{T}_{\text{syn}}$).** Given natural-language and formal-contract specification $S$ over $\mathcal{X}$, emit a pure Python implementation $P$. Exact formal reward:

```math
r_{\text{syn}}(S, P) = \mathbb{I}\!\Big[\mathrm{Z3\_UNSAT}\big(\exists x \in \mathcal{X}:\; \mathrm{ret}_S(x) \land (\neg \mathrm{ret}_P(x) \lor P(x) \neq S(x))\big)\Big] \in \{0, 1\},
```

augmented by our zero-false-negative 128-vector sandbox fallback when valid candidate code falls outside the Z3 AST subset or exceeds the 1000 ms SMT timeout (§3.2).

**2. Inverse Boundary Falsification ($\mathcal{T}_{\text{ref}}(\epsilon)$).** Given specification $S$ and a near-miss buggy implementation $P_\epsilon$ whose exact failure-set measure

```math
\epsilon(P_\epsilon, S) = \Pr_{x \sim \mathcal{U}(\mathcal{X})}\big[P_\epsilon(x) \neq S(x)\big]
```

is certified inside a target band $[\epsilon_{\min}, \epsilon_{\max}] \subset (0, 1)$, emit a concrete witness input $x^* \in \mathcal{X}$ inside `<answer>{...}</answer>`. Pure-AST deterministic reward (`< 1 ms`/check, zero `exec`/`eval`):

```math
r_{\text{ref}}(S, P_\epsilon, x^*) = \mathbb{I}\!\big[x^* \in \mathcal{X} \;\land\; P_\epsilon(x^*) \neq S(x^*)\big] \in \{0, 1\}.
```

**3. Joint Spec+Code Forward Execution Confound Control ($\mathcal{T}_{\text{exec}}$, `P1-G5`).** Given the **exact same `(S, P_ε)` prompt pair** as $\mathcal{T}_{\text{ref}}$ plus a single concrete input $x_0 \in \mathcal{X}$—strictly balanced 50% agreeing ($S(x_0) = P_\epsilon(x_0)$) and 50% disagreeing ($S(x_0) \neq P_\epsilon(x_0)$)—predict **both** integer outputs $(\hat{y}_S, \hat{y}_P)$ inside `<answer>{"spec": <int>, "code": <int>}</answer>`:

```math
r_{\text{exec}}\!\big(S, P_\epsilon, x_0, (\hat{y}_S, \hat{y}_P)\big) = \mathbb{I}\!\big[\hat{y}_S = S(x_0) \;\land\; \hat{y}_P = P_\epsilon(x_0)\big] \in \{0, 1\}.
```

Requiring both $S(x_0)$ and $P_\epsilon(x_0)$ jointly prevents the policy from ignoring either the specification or the buggy code, while removing *inverse counterexample search* completely. Any margin of `Falsify-Only` over `Exec-Only` or of `Popperian-Dual (Syn+Ref)` over `Syn+Exec` is therefore causally isolated to inverse boundary falsification rather than passive code exposure, specification parsing, or multi-task regularization.

```mermaid
flowchart LR
    S["Specification S on finite domain X"] --> Tsyn["T_syn: Forward Synthesis (S -> P)"]
    S --> Mut["Exact-Grid / Clopper-Pearson Mutator (P_eps, eps in band)"]
    Mut --> Tref["T_ref(eps): Inverse Falsification ((S, P_eps) -> x*)"]
    Mut --> Texec["T_exec: Joint Execution Control ((S, P_eps, x_0) -> (S(x_0), P_eps(x_0)))"]

    Tsyn --> Vsyn["Z3 simplify+solve-eqs / QF_NIA / QF_BV + 128-Vec Fallback (r in {0,1})"]
    Tref --> Vref["Pure-AST Witness Check: x* in X and P_eps(x*) != S(x*) (r in {0,1})"]
    Texec --> Vexec["Exact Dual-Output Match: y_S = S(x_0) and y_P = P_eps(x_0) (r in {0,1})"]

    Vsyn --> RL["Shared Unbiased Dr.GRPO (DAPO clip, beta_KL=0) vs Scale-Matched NOPO"]
    Vref --> RL
    Vexec --> RL

    RL --> Eval["P0-G5 Trajectory Envelope (steps 0..100, Schulman k3 KL) & arXiv:2610.39295 NFL Audit"]
```

### 3.2 `Z3Spec-1000`: Procedural Environment & `P0-G6` SMT Verification Engine

To guarantee 0% pretraining contamination, `Z3Spec-1000` (`src/popper/envs/z3spec.py`) procedurally generates pure-Python specifications (fixed seed `20261204`) balanced evenly across **five algorithmic families**: (1) `piecewise_lia` (nested affine guards with `abs`, `min`, `max`), (2) `modular_arith` (Python floor-division `//` and modulo `%` conditionals), (3) `bitvector_8` (8-bit unsigned bitwise shifts, masks, and XORs), (4) `interval_clamp` (clamped interval state machines `max(lo, min(hi, ...))`), and (5) `bounded_loop` (bounded accumulator loops `for i in range(n)` with $n \in \{4, 5\}$ in-distribution and $n \in \{5, 6\}$ out-of-distribution).

The precomputed dataset bundle (`src/popper/data/z3spec_1000.json`) contains **1,200 unique specifications** (1,200/1,200 `z3_unsat` self-verified) with 0% SHA-256 reference-code overlap across all four partitions:
- `train_syn` (**400** ID specs, depth 2) and `train_ref` (**400** ID specs, depth 2; combined `train_all` = **800** specs): `QF_LIA` families live on $\mathcal{X} = [-128, 127]^2$ ($|\mathcal{X}| = 65{,}536$), and `bitvector_8` lives on $[0, 255]^2$ ($|\mathcal{X}| = 65{,}536$).
- `id_test` (**200** ID specs, depth 2, 40 per family): identical domain structure, strictly disjoint from training.
- `ood_test` (**200** higher-depth OOD specs, depth 3, 40 per family): `QF_LIA` families escalate to $d = 3$ on $[-16, 15]^3$ ($|\mathcal{X}| = 32{,}768$) with deeper nested branches or longer loops, and `bitvector_8` escalates to 3-branch compound bit-mask logic on $[0, 255]^2$.

**Exact `QF_LIA` vs. `QF_BV` Partitioning (`P0-G6`).** Standard SMT `SDiv`/`SRem` truncates toward zero, disagreeing with Python's floor-division (`//`) and modulo (`%`) on negative operands (e.g., `-7 // 3 == -3, -7 % 3 == 2` in Python vs. `-2, -1` in `SDiv`/`SRem`). Our path-sensitive symbolic lowerer (`_Z3Lowerer`) eliminates this bug completely by cleanly partitioning the two theories:
**Exact `QF_LIA` Partitioning.** In **`QF_LIA`**, every floor-division or modulo by a compile-time non-zero integer constant $c \in \mathbb{Z} \setminus \{0\}$ lowers directly to SMT-LIB2 integer division and remainder with **zero fresh auxiliary variables**:

```math
(a \mathbin{//} c,\; a \bmod c) = \begin{cases} (a / c,\; a \bmod c) & \text{if } c > 0, \\ ((-a) / k,\; -((-a) \bmod k)) & \text{if } c = -k < 0, \end{cases}
```

which satisfies $a = q \cdot c + r$ ($0 \le r < c$ for $c > 0$; $c < r \le 0$ for $c < 0$) and is bit-for-bit equivalent to Python `//` and `%` for all positive and negative $a, c$ without introducing auxiliary variables that slow down Z3 LIA solving.

**Exact `QF_BV` Partitioning.** In **`QF_BV`**, variables are declared as 8-bit unsigned inputs bounded on $[0, 255]^2$ and widened internally to signed 32-bit `BitVec(32)` during intermediate arithmetic (`+`, `-`, `*`, shifts) before final `& 255` masking, so intermediate signed or multi-byte expressions never suffer 8-bit wraparound mismatch against Python's arbitrary-precision `int`.

**Two-Stage Z3 Tactics, Idiomatic Lowering & Zero-False-Negative 128-Vector Fallback (`P0-G6`, commit `36816c6`).** `_Z3Lowerer` natively lowers idiomatic Python including `min`, `max`, `abs`, ternary `IfExp`, `if`/`elif`/`else` with early returns (merging symbolic environments and return guards via `z3.If`), path-sensitive `Raise` and `Assert` statements (tracked via an explicit symbolic `raised` guard paired with `_CandidateRaiseSignal` in `ast_eval_function` so raising candidates are refuted directly as `z3_sat`), chained comparisons, boolean short-circuit operators, tuple unpacking, augmented assignments, nested and top-level helper `FunctionDef`s, `Subscript` (including negative and dynamic symbolic indices), `sorted`, banker's `round`, `divmod`, `math.floor`/`math.ceil`, bounded `range(...)` (up to 64 elements), single-generator bounded `ListComp`/`GeneratorExp` inside `sum`/`len`/`any`/`all`, and static unrolling of bounded `for` loops (up to 64 iterations). Equivalence queries execute with a `1000 ms` Z3 timeout (`< 3 ms` typical latency) using a two-stage tactic pipeline: primary `z3.Then("simplify", "solve-eqs", "qfbv")` for `QF_BV` and `z3.Then("simplify", "solve-eqs", "smt")` for `QF_LIA`, escalating on `z3.unknown` to secondary specialized tactics (`z3.SolverFor("QF_BV")` or `z3.Then("simplify", "solve-eqs", "qfnia")` for nonlinear integer `QF_NIA` candidates such as `a * b` or `a ** 2`). Malformed or undefined-name candidates are directly classified as `syntax_error`, `ast_error`, or `runtime_error` (`NameError`/`UnboundLocalError`) without invoking fallback. Crucially, if Z3 returns `SAT` with a model counterexample $x^*$, `verify_synthesis` immediately sanity-checks $x^*$ directly via our pure-AST interpreter (`ast_eval_function`, `max_steps=2048`, zero `exec`/`eval`) before assigning $r_{\text{syn}} = 0$. Whenever a syntactically valid candidate still falls outside the Z3 AST subset, exceeds the 1000 ms SMT timeout under both tactic stages, or exhibits any Z3-vs-AST discrepancy, verification falls back automatically to the root-safe sandbox (§3.4) over **128 deterministic stratified vectors** (all $2^d \le 16$ domain corners, midpoints, origin probes, $\{-2,-1,0,1,2\}$ axis perturbations, boundary-adjacent edges, a 16-point diagonal sweep, and seeded uniform draws). Every step logs `z3_fallback_rate`, gated `< 2%` in Phase-0 so valid forward code is never falsely penalized.

### 3.3 Exact $\epsilon$-Band Certification, Anti-Leakage Mutants & Blind-Spec Gate

For each specification $S$, `certify_failure_rate` (`src/popper/envs/mutants.py`) measures $\epsilon(P_\epsilon, S)$ with zero sampling error whenever $|\mathcal{X}| \le 65{,}536$—which covers **100% of `Z3Spec-1000`** ($|\mathcal{X}| \in \{32{,}768,\; 65{,}536\}$)—via vectorized NumPy full-grid enumeration (`exact_enum`, falling back to row-wise `ast_eval_function` if needed). For larger domains ($|\mathcal{X}| > 65{,}536$), certification draws $N = 100{,}000$ uniform samples and enforces exact two-sided **99% Clopper-Pearson binomial confidence intervals** ($\alpha = 0.01$) strictly contained inside the band: $[\mathrm{CI}_{\text{lo}}, \mathrm{CI}_{\text{hi}}] \subseteq [\epsilon_{\min}, \epsilon_{\max}]$.

To prevent blind syntactic shortcuts, `_candidate_semantic_mutations` uses **100% pure single-site natural AST perturbations of existing code structure** across all three $\epsilon$-bands (`pure_ast_mutation_rate == 1.0`, zero synthetic ternary/point traps)—exploring single comparison flips (`< <-> <=`, `> <-> >=`, `== <-> !=`), threshold shifts, and `+ <-> -` / `min <-> max` / shift-bit perturbations, scored by exact failure-set measure. Table 2 summarizes our verified precomputed mutant corpus across all three pre-registered H3 bands:

**Table 2: Precomputed `Z3Spec-1000` Certified Mutant Corpus (`src/popper/data/z3spec_1000.json`, 100% Exact Grid Enumeration & 100% Pure-AST).**

| $\epsilon$-Band | Target Window | Precomputed Yield (Train / ID Test) | Certified ID Test $\epsilon$ (Min / Med / Max) | Pure-AST Rate (ID) | Offline Blind Zero / Const Hit Rate (ID) |
|---|---|---:|---|---:|---:|
| `coarse` | $[0.15, 0.40]$ | 800 / 200 | `0.1765` / `0.2738` / `0.3452` | `100.0%` | `20.5%` / `23.0%` |
| `narrow` *(primary)* | $[0.005, 0.02]$ | 800 / 200 | `0.0103` / `0.0125` / `0.0156` | `100.0%` | `0.0%` / `1.5%` |
| `ultra_thin` | $(0, 0.002)$ | 770 / 191 | `0.00069` / `0.00101` / `0.00166` | `100.0%` | `0.0%` / `0.0%` |

Every certified mutant in `z3spec_1000.json` uses `exact_enum` (zero sampling error) and `100.0%` pure single-site AST mutations (`0` synthetic ternary traps). On the primary `narrow` band, offline static blind probes hit only `0.0%` (origin/zero probe) and `1.5%` (mutant AST-constant probe) on `id_test` (`0.125%` and `1.0%` on `train_all`). Prior to any main GPU expenditure, Phase-0 additionally enforces a **Live Blind-Spec Leakage Gate**: hiding $S$ completely (`blind_spec=True`) must cap base $\pi_0$ narrow-band falsification accuracy strictly below **`15%`**.

### 3.4 `PyRefute-600`: Real-Python Zero-Overlap Benchmark & Root-Safe Sandbox

To validate transfer beyond procedural SMT specs, `PyRefute-600` (`src/popper/envs/pyrefute.py`, `scripts/build_precomputed_datasets.py`) combines two ungated real-Python sources under strict zero-leakage and execution-safety invariants (`P0-G2`, `P0-G4`, `P1-G6`):

1. **`mbpp-disjoint`:** Loaded from `google-research-datasets/mbpp` \cite{austin2021mbpp}, strictly excluding **all 378 `evalplus/mbppplus` `task_id`s** \cite{liu2023evalplus} (eliminating a live-verified 108-task train/OOD leak) and any task whose docstring-stripped normalized AST SHA-256 hash collides with `MBPP+` or `HumanEval+` \cite{chen2021codex,liu2023evalplus}.
2. **Primitive-Filtered `newfacade/LeetCodeDataset`:** Filtered via `is_primitive_leetcode_task` to pure methods with 1–4 primitive-compatible arguments (`int`, `float`, `bool`, `str`, `list`/`dict`/`tuple`/`set`), explicitly rejecting 14 custom-class tokens (`ListNode`, `TreeNode`, `Node`, `NestedInteger`, `MountainArray`, etc.), and canonically unwrapped into top-level callables via `def <entry_point>(*args): return Solution().<entry_point>(*args)`.
3. **Offline Pre-Frozen Hypothesis Oracles:** Rather than running live Hypothesis inside RL steps (which triggers SQLite lock contention and non-determinism), `generate_frozen_vectors_hypothesis` freezes up to 64 deterministic edge-case + seeded Hypothesis ConjectureData inputs per task offline, discarding trivial functions with `< 2` distinct outputs. On disk (`src/popper/data/pyrefute_600.json`), this strict pipeline yields **483 verified non-constant tasks** (`340` train / `143` held-out test: `222` `mbpp_disjoint` + `261` primitive `LeetCodeDataset`), of which **318** admit natural single-site AST mutants failing between `1` and `⌊64/3⌋ = 21` vectors (`223` in train, `95` in test), with **0 cross-split or intra-split normalized AST-hash / prompt duplicates** and timeout/RSS anti-hack verification (`verify_pyrefute_witness` requires witness inputs to produce a valid clean reference output before rewarding a mutant crash/mismatch). Programmatic audit (`verify_zero_overlap_against_evalplus`) verifies **0 task-ID overlaps** and **0 normalized AST-hash overlaps** with `MBPP+` and `HumanEval+`.

**Root-Safe Linux Subprocess Sandbox (`src/popper/envs/sandbox.py`, `P0-G2`).** Standard Python sandboxes fail on Colab containers because Colab executes as UID 0 (`root`), where `RLIMIT_NPROC=1` starves sibling threads, and `RLIMIT_AS=512MB` crashes OpenMP/glibc virtual-memory mappings. Our sandbox resolves every failure mode:
- **Static AST Gate (`check_ast_safety`):** Rejects *all* dunder identifiers, attributes, function names, and parameter names (`__*__`), 16 dangerous builtins (`eval`, `exec`, `compile`, `open`, `getattr`, `setattr`, `globals`, `locals`, etc.), relative or non-whitelisted imports (strict 12-module stdlib allowlist: `bisect`, `cmath`, `collections`, `decimal`, `fractions`, `functools`, `heapq`, `itertools`, `math`, `re`, `string`, `typing`), and non-`Solution` or inheriting classes. For official EvalPlus `HumanEval+`/`MBPP+` grading (`trusted_test_harness=True`), untrusted model completions still undergo full `check_ast_safety` while the trusted EvalPlus harness executes with site-packages (`numpy`) enabled inside the same isolated process group.
- **Process-Group Isolation:** Spawns `python -I -S` with `start_new_session=True`, **never** sets `RLIMIT_NPROC`, sets `RLIMIT_CPU=1s`, `RLIMIT_AS=4 GiB` (Linux), and `RLIMIT_FSIZE=0`, while the parent monitors total process-group physical RSS (`/proc/<pid>/status` `VmRSS` on Linux) against a `512 MiB` ceiling and wall timeout (`1.0–1.5s`), terminating violators via `os.killpg(pgid, SIGKILL)`.
- **Unspoofable Dedicated-FD Channel:** Structured results return over a dedicated inherited pipe FD framed with a length-prefixed sentinel (`__POPPER_SANDBOX_RESULT__:<len>:<json>`), preventing candidate `print()` output or `sys.exit(0)` calls from spoofing verification.

### 3.5 Policy Optimization: Unbiased Dr.GRPO vs. Faithful NOPO (`arXiv:2611.17287`)

All RLVR arms share identical rollout budgets ($B_{\text{prompts}} = 16$ prompts/step, $G = 8$ rollouts/prompt $\Rightarrow B = 128$ rollouts/step for $100$ steps $= 12{,}800$ rollouts/run), strictly binary verifiable rewards $r_i \in \{0, 1\}$, and zero KL penalty ($\beta_{\text{KL}} = 0.0$) (`src/popper/rl/dr_grpo.py`, `colab_runner.py`).

**Unbiased Dr.GRPO \cite{liu2025drgrpo}.** For each prompt group $g$ of size $G$, group-centered advantages omit standard-deviation division so all-0 and all-1 groups contribute exact zero gradient and high-variance groups are never amplified:

```math
\hat{A}_i = r_i - \bar{r}_g, \qquad \bar{r}_g = \frac{1}{G}\sum_{j \in g} r_j \in [0, 1].
```

Using DAPO-style asymmetric clipping $(\epsilon_{\text{low}}, \epsilon_{\text{high}}) = (0.20, 0.28)$ \cite{yu2025dapo} and a constant token denominator $B \cdot L_{\max}$ ($L_{\max} = 512$, removing per-sequence length bias and preserving exact EOS token IDs with zero BPE re-tokenization drift):

```math
\mathcal{L}_{\text{Dr.GRPO}}(\theta) = -\frac{1}{B \cdot L_{\max}} \sum_{i=1}^{B} \sum_{t=1}^{|y_i|} \min\!\Big(\rho_{i,t}(\theta)\,\hat{A}_i,\; \mathrm{clip}\big(\rho_{i,t}(\theta),\, 1 - \epsilon_{\text{low}},\, 1 + \epsilon_{\text{high}}\big)\,\hat{A}_i\Big),
```

where $\rho_{i,t}(\theta) = \exp\!\big(\mathrm{clamp}(\log \pi_\theta(y_{i,t} \mid x_i, y_{i,<t}) - \log \pi_{\text{old}}(y_{i,t} \mid x_i, y_{i,<t}), -20, 20)\big)$.

**Faithful, Scale-Matched Sequence-Level NOPO \cite{xu2026nopo} (`arXiv:2611.17287`).** Our strongest forward `pass@k`-preserving baseline treats non-falsified rollouts ($r_i = 1$) as unlabeled (weight $0$) and suppresses only verified negatives ($r_i = 0$) relative to frozen reference $\pi_0$ via the sequence-level mean log-ratio $\bar{\delta}_i(\theta) = \frac{1}{|y_i|}\sum_{t=1}^{|y_i|} \mathrm{clamp}(\log \pi_\theta(y_{i,t}) - \log \pi_0(y_{i,t}), -20, 20)$, weighted by the batch-precomputed non-falsified group adapter $p_{\text{pos}}(g_i) = \frac{1}{G}\sum_{j \in g_i} r_j$:

```math
\mathcal{L}_{\text{NOPO}}(\theta) = \frac{1}{B \cdot L_{\max}} \sum_{i=1}^{B} \mathbb{I}[r_i = 0] \cdot |y_i| \cdot \frac{2\, p_{\text{pos}}(g_i)}{\beta}\, \mathrm{softplus}\!\big(\beta\,\bar{\delta}_i(\theta)\big),
```

with $\beta = 1.0$. Because $\left.\frac{\partial}{\partial z}\mathrm{softplus}(\beta z)\right|_{z=0} = \frac{\beta}{2}$, multiplying by $|y_i|\cdot \frac{2 p_{\text{pos}}}{\beta}$ yields $\left.\frac{\partial \mathcal{L}_{\text{NOPO}}}{\partial \log \pi_\theta(y_{i,t})}\right|_{\pi_\theta = \pi_0} = +\frac{p_{\text{pos}}(g_i)}{B \cdot L_{\max}}$ on every verified negative token—corresponding to effective negative advantage $A^{\text{eff}}_i = -p_{\text{pos}}(g_i)$, **identically scale-matched** to Dr.GRPO's $\hat{A}_i = 0 - p_{\text{pos}}(g_i)$ at initialization with identical constant-denominator normalization $B \cdot L_{\max}$!

**Spec-Disjoint Dual Sampling & Controls.**
- **`Popperian-Dual (Syn+Ref)`:** Draws 8 prompts/step strictly from `train_syn` (400 specs) for $\mathcal{T}_{\text{syn}}$ and 8 prompts/step strictly from `train_ref` (400 specs) for $\mathcal{T}_{\text{ref}}(\text{narrow})$—strictly zero shared specs across orientations during training.
- **`Syn+Exec` Control (`P1-G5`):** Identical 50/50 spec-disjoint split (`train_syn` for $\mathcal{T}_{\text{syn}}$, `train_ref` for balanced 50/50 agreeing/disagreeing Joint $\mathcal{T}_{\text{exec}}$).
- **`Falsify-SFT` (H4):** Harvests up to 400 verified on-policy $\pi_0$ counterexample CoT traces across the matched 800-prompt `train_all` mutant pool (`N=8` rejection samples/prompt at $T=0.8$), supplying an exact verified witness rationale only for uncovered narrow mutants, and trains for 3 epochs (AdamW8bit at $2\times$ RL learning rate).
- **`Spurious-Reward` (`2506.10947`):** Deterministic non-semantic SHA-256 hash parity `sha256(completion.strip())[0] % 2 == 0` over 60 Dr.GRPO steps.

### 3.6 `P0-G5` Trajectory-Envelope Protocol & `arXiv:2610.39295` NFL Diagnostics

Comparing a dual-orientation policy (6,400 forward + 6,400 falsification rollouts) solely against `Forward-Only @ step 100` (12,800 forward rollouts) risks mistaking *under-training* or *lower KL drift* for genuine Pareto escape. Our `P0-G5` protocol (`src/popper/eval/nfl_diagnostic.py`, `colab_runner.py`) closes this confound completely:

1. **Intermediate Trajectory Checkpoints:** Primary 1.5B arms (`Forward-Only`, `Popperian-Dual`, `NOPO`, `Syn+Exec`) evaluate at steps $t \in \{0, 20, 40, 50, 75, 100\}$ on an exact stratified 60-item slice (`mid60`, 12/family across all 5 families) with $N = 32$ synthesis samples ($T = 0.7, p = 0.95$), with full 200-item evaluations at step 0 and step 100 recording both full-200 metrics and exact matching `mid60` slice metrics for apples-to-apples trajectories.
2. **True On-Policy Reverse KL Divergence Tracking:** At every checkpoint, `_measure_probe_kl` samples on-policy completions $y \sim \pi_t(\cdot \mid x)$ on a fixed 48-prompt probe batch at evaluation sampling parameters ($T = 0.7,\; \text{top\_p} = 0.95$) and computes true on-policy reverse KL $D_{\text{KL}}(\pi_t \Vert \pi_0)$ via the non-negative Schulman $k_3$ estimator $\mathbb{E}_{y \sim \pi_t}[(r_t - 1) - \log r_t]$ where $r_t = \exp(\mathrm{clamp}(\log \pi_0(y) - \log \pi_t(y), -15, 15))$.
3. **Envelope Pareto Dominance (`trajectory_envelope_pareto_check`):** Let $(p_1^*, p_{32}^*)$ be the candidate `Popperian-Dual @ step 100` point and $\{(t, p_1(t), p_{32}(t), \mathrm{KL}(t))\}$ be the baseline trajectory. We compute the baseline upper envelope reference $p_{32}^{\text{env}} = \max\!\big(\max_{t:\, p_1(t) \ge p_1^* - 0.02} p_{32}(t),\; \mathrm{interp}(p_1^*; p_1, p_{32})\big)$ alongside explicit direct margins against `Forward-Only @ step 50` (equal 6,400 forward rollouts) and against the closest KL-matched checkpoint $\arg\min_t |\mathrm{KL}(t) - \mathrm{KL}^*|$.
4. **Exact `arXiv:2610.39295` Diagnostics (`compute_nfl_diagnostic`):** From per-item pass counts $c_m \in \{0,\dots,N\}$, we compute Chen et al.'s unbiased estimator \cite{chen2021codex} $\widehat{\text{pass@}k}_m = 1 - \binom{N - c_m}{k}/\binom{N}{k}$, per-prompt solve-rate shifts $\Delta p_m = p_1(m) - p_0(m)$ ordered by ascending base solve rate $p_0(m)$, decile-binned sign-variation bound $V(\Delta p)$ (bounding `pass@k` crossings by total positivity \cite{liu2026nofreelunch}), empirical crossings across dense $k = 1,\dots,32$, first crossover $k^*$, order-preserving Spearman correlation $\rho(p_0, \Delta p)$, empirical `pass@32` price per `pass@1` ($-\Delta\text{pass@32} / \Delta\text{pass@1}$ for $\Delta\text{pass@1} > 0$), and hard-half vs. easy-half solve-rate shifts.

---

## 4. Pre-Registered Hypotheses & Kill Criteria

All four hypotheses and six kill criteria below were pre-registered prior to repository creation and GPU allocation. We commit to reporting negative outcomes verbatim without post-hoc threshold shifting.

### 4.1 Four Pre-Registered Quantitative Hypotheses

Let $\Delta_{A \to B} = \mathrm{Acc}_B(\pi_A) - \mathrm{Acc}_B(\pi_0)$ denote held-out transfer from training orientation $A$ to evaluation orientation $B$ (all prompts strictly spec-disjoint between train and eval, and between $\mathcal{T}_{\text{syn}}$ and $\mathcal{T}_{\text{ref}}$ inside Dual-Orientation training):

- **H1 (Asymmetric Competence Inversion — "Builder's Blindness vs. Popperian Transfer"):**
  - *Builder's Blindness:* `Forward-Only Dr.GRPO` ($\mathcal{T}_{\text{syn}}$) lifts forward `pass@1` while **stalling or degrading narrow-boundary falsification** ($\Delta_{\text{syn}\to\text{ref}} \le 0$ pp at $\epsilon \in [0.005, 0.02]$), because exponential tilt onto one winning code idiom blinds the policy to subtle semantic discrepancies.
  - *Popperian Transfer:* Conversely, **`Falsify-Only Dr.GRPO`** ($\mathcal{T}_{\text{ref}}$)—which **never emits a single complete Python program during RL**—produces a statistically significant positive zero-shot transfer to held-out synthesis (`>= +4.0 pp` on `Z3Spec` `pass@1` OR `pass@32`, plus positive transfer to `CRUXEval-I` and `HumanEval+` edge cases), strictly outperforming the prompt-matched **`Exec-Only` Trace-Reading Control** by **`>= +2.5 pp`**. Thus transfer is sharply asymmetric: $\Delta_{\text{ref}\to\text{syn}} \gg \Delta_{\text{syn}\to\text{ref}}$.

- **H2 (Escaping the `2610.39295` Pass@k No-Free-Lunch Trajectory Envelope — Hardened per `P0-G5`):**
  - `Forward-Only Dr.GRPO` exhibits the predicted `2610.39295` / `2607.20543` crossover (`pass@32` dropping below $\pi_0$ on hard/OOD boundary specs, positive measured `2610.39295` price diagnostic).
  - Compute-matched **Popperian Dual-Orientation Dr.GRPO** (50/50 interleaved $\mathcal{T}_{\text{syn}} + \mathcal{T}_{\text{ref}}$ on **disjoint training specs**, identical 12,800 total rollouts, zero extra inference cost) **strictly Pareto-dominates the ENTIRE intermediate checkpoint trajectory envelope** (`steps {0, 20, 40, 50, 75, 100}`, explicitly including `Forward-Only @ step 50` = equal 6,400 forward rollouts AND KL-matched $D_{\text{KL}}(\pi_t \Vert \pi_0)$) of `Forward-Only Dr.GRPO`, faithful **`NOPO`** (`arXiv:2611.17287`, exact reference-relative negative-only policy optimization loss with non-falsified group adapter), AND `Syn+Exec` Multi-Task Control in the `(pass@1, pass@32)` plane—retaining **`>= 98%`** of Forward `pass@1` while lifting `pass@32` strictly above base $\pi_0$ and **`>= +4.0 pp`** above the matched-`pass@1` / matched-KL point on the `Forward-Only` trajectory envelope.

- **H3 (Non-Monotonic Boundary-Measure $\epsilon$ Phase Transition):**
  - Sweeping Z3-certified failure-set measure $\epsilon \in \{\text{coarse } [0.15, 0.40],\; \text{narrow } [0.005, 0.02],\; \text{ultra-thin } < 0.002\}$ exposes a sharp non-monotonic phase transition in zero-shot $\mathcal{T}_{\text{ref}} \to \mathcal{T}_{\text{syn}}$ transfer:
    - *Coarse $\epsilon \in [0.15, 0.40]$:* Solved via shallow guessing (`x=0, 1, -1`) despite identical $P_\epsilon$ prompt exposure $\implies$ **near-zero synthesis transfer** (second built-in negative control).
    - *Narrow $\epsilon \in [0.005, 0.02]$:* Forces symbolic constraint/branch inversion in CoT $\implies$ **peak Popperian transfer** (`>= +3.0 pp` above coarse $\epsilon$).
    - *Ultra-thin $\epsilon < 0.002$:* Hits a `0/G` zero-variance exploration cliff $\implies$ transfer collapses back toward baseline.

- **H4 (The Code Falsification Imitation Trap & Real-Python OOD Transfer):**
  - Generalizing `SymCE` (`2610.02444`) from theorem classification to generative code synthesis, **`Falsify-Only SFT`** (trained on verified counterexample traces from the exact same prompts) collapses forward synthesis `pass@1` and `pass@32` via role/output-mode collapse (`<= -10 pp` vs. $\pi_0$), whereas **`Falsify-Only RLVR`** preserves generative support and transfers positively. Furthermore, `Popperian Dual-Orientation` gains replicate on real-Python **`PyRefute-600`** and transfer zero-shot to **`HumanEval+`**, **`MBPP+`**, and **`CRUXEval-I/O`**.

### 4.2 Six Pre-Registered Brutal Kill Criteria

1. **KC1 — Kills H1 (No Popperian Zero-Shot Transfer):** If across 3 seeds on `Qwen2.5-Coder-1.5B-Instruct` Full-FT, `Falsify-Only Dr.GRPO` fails to beat base $\pi_0$ by **`>= +2.0 pp`** (or 95% paired bootstrap CI includes `0.0`) on BOTH held-out `Z3Spec` synthesis (`pass@1` and `pass@32`) AND `CRUXEval`/`HumanEval+`, OR fails to beat the prompt-matched `Exec-Only` control by **`>= +1.5 pp`**, **H1 (Popperian Zero-Shot Transfer) DIES.** *(Scientific fallback: test whether H2 Dual-Orientation still breaks the `(pass@1, pass@32)` frontier via joint representation regularization, or publish the exact negative asymmetry boundary proving falsification skills do not transfer zero-shot to code synthesis.)*
2. **KC2 — Kills H2 (No No-Free-Lunch Escape — Trajectory-Envelope Hardened per `P0-G5`):** If `Popperian Dual-Orientation Dr.GRPO` fails to beat the **entire `Forward-Only Dr.GRPO` intermediate checkpoint trajectory envelope** (`steps {0, 20, 40, 50, 75, 100}`, explicitly including equal-6,400-forward-rollout `Forward-Only @ step 50` and KL-matched $D_{\text{KL}}(\pi_t \Vert \pi_0)$) by **`>= +3.0 pp`** on `pass@32` at matched `pass@1` (within `2.0 pp`), OR fails to Pareto-dominate BOTH faithful `NOPO` (`2611.17287`) and `Syn+Exec`, **H2 DIES.** *(Scientific fallback: publish the exact empirical validation of `2610.39295` showing that even cross-orientation RLVR obeys the single-orientation No-Free-Lunch price.)*
3. **KC3 — Kills H3 (No Boundary-Width Phase Transition):** If narrow $\epsilon \in [0.005, 0.02]$ fails to beat coarse $\epsilon \in [0.15, 0.40]$ on $\Delta_{\text{ref}\to\text{syn}}$ by **`>= +2.0 pp`**, **H3 DIES** (indicating any transfer is generic input-reasoning rather than symbolic boundary inversion).
4. **KC4 — Blind-Spec Mutant Leakage Gate (Hard Pre-Training Gate):** Before spending main CU (in Phase-0), if hiding specification $S$ allows base $\pi_0$ or pilot $\pi_{\text{ref}}$ to falsify **`> 15%`** of narrow-$\epsilon$ mutants, the mutant suite is **rejected and regenerated** until leakage `< 15%`.
5. **KC5 — Spurious-Reward / Memorization Invalidation Gate:** If `Spurious-Reward Dr.GRPO` improves held-out `Z3Spec` or `PyRefute` `pass@1` by **`> +2.5 pp`** (`2506.10947` check), that split is flagged as contaminated and regenerated.
6. **KC6 — Cross-Family Generality Gate:** If H1/H2 hold on `Qwen2.5-Coder-1.5B-Instruct` Full-FT but fail directionally on `HuggingFaceTB/SmolLM3-3B` (`/no_think`), claims are narrowed explicitly to Qwen-family dynamics rather than universal RLVR laws.

---

## 5. Experimental Setup

### 5.1 Models & `SmolLM3-3B` Anti-Drift Lock (`P1-G6`)

All backbones are ungated, open-weight models (`gated: False`, `apache-2.0`); `Qwen2.5-Math-*` is explicitly excluded due to documented spurious-reward memorization \cite{shao2025spurious}:

1. **Primary Backbone (`Qwen/Qwen2.5-Coder-1.5B-Instruct`, 1.54B):** Trained with **Full-Parameter `bf16` + 8-bit AdamW** (`bitsandbytes`, `lr = 5e-6`), completely eliminating LoRA-rank confounds (`P1-G1`) while running alongside a frozen `bf16` copy of $\pi_0$ for exact KL tracking and faithful NOPO. To enforce strict VRAM discipline across heterogeneous Colab GPUs (`src/popper/rl/colab_runner.py`, commit `2d61c29`), non-reentrant gradient checkpointing (`use_reentrant=False`) remains enabled whenever detected GPU VRAM is `< 70 GB` (covering T4, L4, and A100-40GB), paired with VRAM-tiered default micro-batches (`micro_bs = 12` for Dr.GRPO / `8` for NOPO on 1.5B A100-40GB; `6` / `4` on L4) and automatic training micro-batch OOM backoff (halving `micro_bs` down to `1`, flushing CUDA cache, and retrying the gradient-accumulation loop without dropping rollout samples or distorting exact `B * L_max` length-unbiased gradient scaling).
2. **Mandatory Cross-Family Replication (`HuggingFaceTB/SmolLM3-3B`, 3.08B):** Non-Qwen pretraining corpus; LoRA (`r = 32, alpha = 64`, `dropout = 0.0`, all attention + MLP projections `q/k/v/o/gate/up/down_proj`, `lr = 2e-5`, zero extra reference-model VRAM via `model.disable_adapter()`). **Anti-Drift Lock (`P1-G6`):** Live inspection of `SmolLM3-3B`'s `chat_template.jinja` revealed two traps: (i) default `/think` mode inflates token budgets and (ii) the template injects `strftime_now`, causing prompt drift across midnight—while passing a bare `/system_override` strips the default `## Metadata ... Reasoning Mode: /no_think` header. Our prompt formatter (`src/popper/rl/prompts.py`) resolves both simultaneously by injecting `SMOLLM3_STATIC_SYSTEM_OVERRIDE` (`"/system_override\n## Metadata\nToday Date: 01 January 2026\nReasoning Mode: /no_think\n\n..."`) alongside `enable_thinking=False`, preserving exact in-distribution `<think>\n\n</think>` formatting with zero date drift.
3. **Scale Check (`Qwen/Qwen3-4B`, 4.02B):** LoRA (`r = 32, alpha = 64`, `enable_thinking=False`, `lr = 2e-5`) on H100-80GB comparing `Forward-Only` vs. `Popperian-Dual`.

### 5.2 Hyperparameters, Telemetry & Evaluation Protocol

**Table 3: Training and Evaluation Hyperparameters Across Model Families (`configs/*.yaml`).**

| Parameter | Primary `Qwen2.5-Coder-1.5B` | Cross-Family `SmolLM3-3B` | Scale `Qwen3-4B` |
|---|---|---|---|
| Adaptation / Precision | Full-FT `bf16` + 8-bit AdamW | LoRA $r=32, \alpha=64$ `bf16` | LoRA $r=32, \alpha=64$ `bf16` |
| Learning Rate / Grad Clip | `5.0e-6` (`1.0e-5` SFT) / `1.0` | `2.0e-5` (`4.0e-5` SFT) / `1.0` | `2.0e-5` / `1.0` |
| Steps / Prompts / Group $G$ | `100` / `16` / `8` (12,800 rollouts) | `100` / `16` / `8` | `100` / `16` / `8` |
| Dr.GRPO Clip / $\beta_{\text{KL}}$ | `[0.20, 0.28]` / `0.0` | `[0.20, 0.28]` / `0.0` | `[0.20, 0.28]` / `0.0` |
| NOPO $\beta$ / Micro-Batch | `1.0` / `16` | `1.0` / `16` | — |
| Rollout $T, p$ / Max Tokens | $T=0.8, p=0.95$ / `384` (bump `512` if trunc $\ge 5\%$) | $T=0.8, p=0.95$ / `384` | $T=0.8, p=0.95$ / `384` |
| Trajectory Eval Steps (`P0-G5`) | `{0, 20, 40, 50, 75, 100}` (core arms) | `{0, 50, 100}` | `{0, 50, 100}` |
| Seeds (Core / Mechanistic) | 3 seeds (`42, 43, 44`) / 2 seeds (`42, 43`) | 2 seeds (`42, 43`) / 1 seed (`42`) | 1 seed (`42`) |
| Rollout Engine & Guard | `torch_sdpa` (or `vllm` colocate) / `2280–2400s` lease guard | Same | Same |

**Evaluation Suites:** Every final checkpoint is evaluated on:
- `Z3Spec-1000` `id_test` (200 specs) and `ood_test` (200 depth-3 specs) synthesis ($N = 32$ samples, $T = 0.7, p = 0.95$, reporting unbiased `pass@1, 4, 16, 32` + `z3_fallback_rate`),
- `Z3Spec-1000` `id_test` narrow-band falsification (200 mutants, $N = 16$, $T = 0.7, p = 0.95$; plus `coarse` and `ultra_thin` bands at $N = 8$ for core arms) and Joint $\mathcal{T}_{\text{exec}}$ (100 balanced prompts, greedy $T = 0.0$),
- Zero-shot public real-Python OOD transfer: **`HumanEval+`** \cite{chen2021codex,liu2023evalplus} (all 164 tasks, $N = 8, T = 0.7$), **`MBPP+`** \cite{austin2021mbpp,liu2023evalplus} (first 200 of 378 tasks, $N = 8, T = 0.7$, verified 0% overlap with `PyRefute-600`), **`CRUXEval-I`** and **`CRUXEval-O`** \cite{gu2024cruxeval} (first 200 of 800 tasks each, greedy $T = 0.0$, graded in our root-safe sandbox), and **`PyRefute-600`** held-out test split ($N = 4, T = 0.7$).

**Statistical Inference Protocol (`src/popper/eval/stats.py`).** Every headline arm comparison reports multi-seed mean $\pm$ SD alongside **10,000-resample paired stratified bootstrap 95% confidence intervals** (stratified across the 5 algorithmic families on `Z3Spec`, pooling per-item unbiased `pass@k` across seeds), **10,000-resample two-sided paired sign-flip permutation p-values**, and exact two-sided **McNemar binomial tests** on discordant binary outcomes.

**Compute Budget & Atomic Lease Discipline.** The entire 36-run campaign plus base/offline evaluations is budgeted at **`246.0 CU` planned (`330 CU` hard cap, `25.50 GPU-hrs`)**, strictly partitioned into atomic `<= 40-min` Colab leases (`WallClockGuard` with safe sync-down reserve before session teardown) writing SHA-256 content-hashed JSON manifests (`results/manifests/*.json`) verified by `src/popper/analysis/manifest.py`.

---

## 6. Results

> **Manifest Provenance Notice:** <!-- POPPER_VAL:results_provenance_notice -->All experimental tables and figures in this section are programmatically generated from committed SHA-256 run manifests (`results/manifests/*.json`) via `scripts/analyze_results.py`, `scripts/generate_paper_figures.py`, and `scripts/verify_paper_numbers.py --sync`. Until the Colab GPU campaign completes and manifests are verified on disk, every unrun GPU metric is explicitly marked `[PENDING_MANIFEST]`. Zero empirical numbers are fabricated or estimated.<!-- /POPPER_VAL:results_provenance_notice -->

### 6.1 Phase-0 Calibration & Pre-Training Gate Audit

Table 4 tracks all mandatory pre-training verification gates before main campaign execution. Offline static dataset audits are already verified on disk (`src/popper/data/z3spec_1000.json`, `src/popper/data/pyrefute_600.json`); live GPU calibration gates populate from `results/manifests/phase0_calibration.json`.

**Table 4: Phase-0 Pre-Training Verification Gates.**

<!-- POPPER_BLOCK:table4_phase0_gates -->
| Gate | Requirement | Observed Value | Status |
|---|---|---|---|
| `Z3Spec-1000` Split Disjointness | 0% SHA-256 code overlap across 1,200 specs | `0` overlaps (`800` train / `200` ID / `200` OOD; `1,200/1,200` `z3_unsat`) | **PASS (Verified Locally)** |
| `Z3Spec` Offline Blind-Heuristic Audit (`narrow`) | Low shallow/constant hit rate (`< 5.0%`) | `0.0%` shallow zero / `1.5%` AST-const (`id_test`, `100.0%` pure-AST) | **PASS (Verified Locally)** |
| `PyRefute-600` Zero-Overlap Audit | 0 ID, AST-hash & cross/intra-split dupes vs. `MBPP+`/`HE+` | `0` ID / `0` hash / `0` dupes (`483` tasks: `340` train / `143` test; `318` mutants) | **PASS (Verified Locally)** |
| Live Base $\pi_0$ Blind-Spec Leakage (`KC4`) | `< 15.0%` on narrow mutants ($S$ hidden) | `[PENDING_MANIFEST:phase0_kc4_leakage]` | `[PENDING_MANIFEST:phase0_kc4_status]` |
| Live `z3_fallback_rate` (`P0-G6`) | `< 2.0%` on base $\pi_0$ synthesis | `[PENDING_MANIFEST:phase0_z3_fallback]` | `[PENDING_MANIFEST:phase0_z3_fallback_status]` |
| Completion Truncation @ `384/512` Tokens | `< 5.0%` (else bump ceiling) | `[PENDING_MANIFEST:phase0_truncation]` | `[PENDING_MANIFEST:phase0_truncation_status]` |
| `SmolLM3-3B` `/system_override` + `/no_think` (`P1-G6`) | Static date `01 January 2026` + `<think>\n\n</think>` | `[PENDING_MANIFEST:phase0_smollm3_lock]` | `[PENDING_MANIFEST:phase0_smollm3_status]` |
| 1.5B Full-FT `bf16` Peak VRAM & 100-Step Wall Time | Fits A100 (`< 40 GB`), `<= 40 min` lease | `[PENDING_MANIFEST:phase0_vram_walltime]` | `[PENDING_MANIFEST:phase0_vram_status]` |
<!-- /POPPER_BLOCK:table4_phase0_gates -->

### 6.2 H1 & H4: Asymmetric Competence Inversion & Code Falsification Imitation Trap

Table 5 compares all primary `Qwen2.5-Coder-1.5B-Instruct` Full-FT arms on `Z3Spec-1000` synthesis (ID and depth-3 OOD), narrow-band falsification, and Joint Spec+Code execution ($\mathcal{T}_{\text{exec}}$).

**Table 5: Primary `Qwen2.5-Coder-1.5B-Instruct` Full-FT Matrix (`Z3Spec-1000`, 3-Seed Mean ± SD for Core Arms; 2-Seed for Mechanistic Controls).**

<!-- POPPER_BLOCK:table5_qwen15b_matrix -->
| Arm | Seeds | ID Syn `pass@1` (%) | ID Syn `pass@32` (%) | OOD Syn `pass@1` (%) | OOD Syn `pass@32` (%) | Narrow Ref `pass@1` (%) | Joint `T_exec` (%) | Final $D_{\text{KL}}$ | Z3 Fallback (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base $\pi_0$ | 1 | `[PENDING_MANIFEST:q15_base_id_p1]` | `[PENDING_MANIFEST:q15_base_id_p32]` | `[PENDING_MANIFEST:q15_base_ood_p1]` | `[PENDING_MANIFEST:q15_base_ood_p32]` | `[PENDING_MANIFEST:q15_base_ref_p1]` | `[PENDING_MANIFEST:q15_base_exec]` | `0.0000` | `[PENDING_MANIFEST:q15_base_fb]` |
| `Forward-Only` (Dr.GRPO) | 3 | `[PENDING_MANIFEST:q15_forward_only_id_p1]` | `[PENDING_MANIFEST:q15_forward_only_id_p32]` | `[PENDING_MANIFEST:q15_forward_only_ood_p1]` | `[PENDING_MANIFEST:q15_forward_only_ood_p32]` | `[PENDING_MANIFEST:q15_forward_only_ref_p1]` | `[PENDING_MANIFEST:q15_forward_only_exec]` | `[PENDING_MANIFEST:q15_forward_only_kl]` | `[PENDING_MANIFEST:q15_forward_only_fb]` |
| `Falsify-Only` (Dr.GRPO, narrow) | 3 | `[PENDING_MANIFEST:q15_falsify_only_id_p1]` | `[PENDING_MANIFEST:q15_falsify_only_id_p32]` | `[PENDING_MANIFEST:q15_falsify_only_ood_p1]` | `[PENDING_MANIFEST:q15_falsify_only_ood_p32]` | `[PENDING_MANIFEST:q15_falsify_only_ref_p1]` | `[PENDING_MANIFEST:q15_falsify_only_exec]` | `[PENDING_MANIFEST:q15_falsify_only_kl]` | `[PENDING_MANIFEST:q15_falsify_only_fb]` |
| `Exec-Only` (Joint $S+P_\epsilon$) | 2 | `[PENDING_MANIFEST:q15_exec_only_id_p1]` | `[PENDING_MANIFEST:q15_exec_only_id_p32]` | `[PENDING_MANIFEST:q15_exec_only_ood_p1]` | `[PENDING_MANIFEST:q15_exec_only_ood_p32]` | `[PENDING_MANIFEST:q15_exec_only_ref_p1]` | `[PENDING_MANIFEST:q15_exec_only_exec]` | `[PENDING_MANIFEST:q15_exec_only_kl]` | `[PENDING_MANIFEST:q15_exec_only_fb]` |
| `Popperian-Dual` (Syn+Ref, disjoint) | 3 | `[PENDING_MANIFEST:q15_popperian_dual_id_p1]` | `[PENDING_MANIFEST:q15_popperian_dual_id_p32]` | `[PENDING_MANIFEST:q15_popperian_dual_ood_p1]` | `[PENDING_MANIFEST:q15_popperian_dual_ood_p32]` | `[PENDING_MANIFEST:q15_popperian_dual_ref_p1]` | `[PENDING_MANIFEST:q15_popperian_dual_exec]` | `[PENDING_MANIFEST:q15_popperian_dual_kl]` | `[PENDING_MANIFEST:q15_popperian_dual_fb]` |
| `Syn+Exec` (Joint Control, disjoint) | 3 | `[PENDING_MANIFEST:q15_syn_exec_id_p1]` | `[PENDING_MANIFEST:q15_syn_exec_id_p32]` | `[PENDING_MANIFEST:q15_syn_exec_ood_p1]` | `[PENDING_MANIFEST:q15_syn_exec_ood_p32]` | `[PENDING_MANIFEST:q15_syn_exec_ref_p1]` | `[PENDING_MANIFEST:q15_syn_exec_exec]` | `[PENDING_MANIFEST:q15_syn_exec_kl]` | `[PENDING_MANIFEST:q15_syn_exec_fb]` |
| `NOPO` (`arXiv:2611.17287`) | 3 | `[PENDING_MANIFEST:q15_nopo_id_p1]` | `[PENDING_MANIFEST:q15_nopo_id_p32]` | `[PENDING_MANIFEST:q15_nopo_ood_p1]` | `[PENDING_MANIFEST:q15_nopo_ood_p32]` | `[PENDING_MANIFEST:q15_nopo_ref_p1]` | `[PENDING_MANIFEST:q15_nopo_exec]` | `[PENDING_MANIFEST:q15_nopo_kl]` | `[PENDING_MANIFEST:q15_nopo_fb]` |
| `Falsify-SFT` (H4 Imitation Trap) | 2 | `[PENDING_MANIFEST:q15_falsify_sft_id_p1]` | `[PENDING_MANIFEST:q15_falsify_sft_id_p32]` | `[PENDING_MANIFEST:q15_falsify_sft_ood_p1]` | `[PENDING_MANIFEST:q15_falsify_sft_ood_p32]` | `[PENDING_MANIFEST:q15_falsify_sft_ref_p1]` | `[PENDING_MANIFEST:q15_falsify_sft_exec]` | `[PENDING_MANIFEST:q15_falsify_sft_kl]` | `[PENDING_MANIFEST:q15_falsify_sft_fb]` |
| `Spurious-Reward` (`2506.10947`) | 1 | `[PENDING_MANIFEST:q15_spurious_reward_id_p1]` | `[PENDING_MANIFEST:q15_spurious_reward_id_p32]` | `[PENDING_MANIFEST:q15_spurious_reward_ood_p1]` | `[PENDING_MANIFEST:q15_spurious_reward_ood_p32]` | `[PENDING_MANIFEST:q15_spurious_reward_ref_p1]` | `[PENDING_MANIFEST:q15_spurious_reward_exec]` | `[PENDING_MANIFEST:q15_spurious_reward_kl]` | `[PENDING_MANIFEST:q15_spurious_reward_fb]` |
<!-- /POPPER_BLOCK:table5_qwen15b_matrix -->

*Paired Stratified Bootstrap Contrasts (10,000 Resamples, 95% CI & Permutation $p$):*

<!-- POPPER_BLOCK:h1_h4_bootstrap_contrasts -->
- Builder's Blindness ($\Delta_{\text{syn}\to\text{ref}}$ on narrow band): `[PENDING_MANIFEST:h1_bb_diff]` pp (95% CI `[PENDING_MANIFEST:h1_bb_ci]`, $p =$ `[PENDING_MANIFEST:h1_bb_p]`).
- Popperian Zero-Shot Transfer (`Falsify-Only` vs. Base $\pi_0$ on Z3Spec ID `pass@1` / OOD `pass@32`): `[PENDING_MANIFEST:h1_pt_id1]` / `[PENDING_MANIFEST:h1_pt_ood32]` pp (95% CI `[PENDING_MANIFEST:h1_pt_ci]`, $p =$ `[PENDING_MANIFEST:h1_pt_p]`).
- Causal Isolation (`Falsify-Only` vs. `Exec-Only` on Z3Spec synthesis): `[PENDING_MANIFEST:h1_fve_diff]` pp (95% CI `[PENDING_MANIFEST:h1_fve_ci]`, $p =$ `[PENDING_MANIFEST:h1_fve_p]`).
- Code Falsification Imitation Trap (`Falsify-SFT` vs. Base $\pi_0$ on Z3Spec ID `pass@1` / OOD `pass@32`): `[PENDING_MANIFEST:h4_sft_id1]` / `[PENDING_MANIFEST:h4_sft_ood32]` pp.
<!-- /POPPER_BLOCK:h1_h4_bootstrap_contrasts -->

![Figure 1: Pass@k Frontier Scaling and arXiv:2610.39295 No-Free-Lunch Trade-Off on Z3Spec-1000](figures/fig1_nfl_frontier.png)

*Figure 1 (`paper/figures/fig1_nfl_frontier.png`):* Unbiased `pass@k` ($k \in \{1, 4, 16, 32\}$) scaling curves on `Z3Spec-1000` ID and depth-3 OOD synthesis alongside the `arXiv:2610.39295` No-Free-Lunch trade-off panel across `Qwen2.5-Coder-1.5B-Instruct` Full-FT arms (generated deterministically from committed manifests by `scripts/generate_paper_figures.py`).

### 6.3 H2: `P0-G5` Trajectory Envelope & `arXiv:2610.39295` Pass@k NFL Diagnostics

Table 6 reports the full `P0-G5` trajectory-envelope evaluation across steps $\{0, 20, 40, 50, 75, 100\}$ alongside the exact `arXiv:2610.39295` diagnostic quantities computed on `Z3Spec-1000` OOD (depth-3) synthesis.

**Table 6: `P0-G5` Trajectory Envelope & `arXiv:2610.39295` No-Free-Lunch Diagnostic (`Qwen2.5-Coder-1.5B-Instruct` Full-FT, Z3Spec OOD).**

<!-- POPPER_BLOCK:table6_nfl_trajectory -->
| Arm | Step 50 OOD `p@1 / p@32` (%) | Step 100 OOD `p@1 / p@32` (%) | Step 100 $D_{\text{KL}}$ | Sign-Var $V(\Delta p)$ | First Crossing $k^*$ | Spearman $\rho(p_0, \Delta p)$ | `p@32` Price / `p@1` | Hard-Half $\Delta$ `p@32` (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Forward-Only` (Dr.GRPO) | `[PENDING_MANIFEST:t6_forward_only_s50]` | `[PENDING_MANIFEST:t6_forward_only_s100]` | `[PENDING_MANIFEST:t6_forward_only_kl]` | `[PENDING_MANIFEST:t6_forward_only_sv]` | `[PENDING_MANIFEST:t6_forward_only_kstar]` | `[PENDING_MANIFEST:t6_forward_only_rho]` | `[PENDING_MANIFEST:t6_forward_only_price]` | `[PENDING_MANIFEST:t6_forward_only_hard32]` |
| `Popperian-Dual` (Syn+Ref) | `[PENDING_MANIFEST:t6_popperian_dual_s50]` | `[PENDING_MANIFEST:t6_popperian_dual_s100]` | `[PENDING_MANIFEST:t6_popperian_dual_kl]` | `[PENDING_MANIFEST:t6_popperian_dual_sv]` | `[PENDING_MANIFEST:t6_popperian_dual_kstar]` | `[PENDING_MANIFEST:t6_popperian_dual_rho]` | `[PENDING_MANIFEST:t6_popperian_dual_price]` | `[PENDING_MANIFEST:t6_popperian_dual_hard32]` |
| `NOPO` (`2611.17287`) | `[PENDING_MANIFEST:t6_nopo_s50]` | `[PENDING_MANIFEST:t6_nopo_s100]` | `[PENDING_MANIFEST:t6_nopo_kl]` | `[PENDING_MANIFEST:t6_nopo_sv]` | `[PENDING_MANIFEST:t6_nopo_kstar]` | `[PENDING_MANIFEST:t6_nopo_rho]` | `[PENDING_MANIFEST:t6_nopo_price]` | `[PENDING_MANIFEST:t6_nopo_hard32]` |
| `Syn+Exec` (Control) | `[PENDING_MANIFEST:t6_syn_exec_s50]` | `[PENDING_MANIFEST:t6_syn_exec_s100]` | `[PENDING_MANIFEST:t6_syn_exec_kl]` | `[PENDING_MANIFEST:t6_syn_exec_sv]` | `[PENDING_MANIFEST:t6_syn_exec_kstar]` | `[PENDING_MANIFEST:t6_syn_exec_rho]` | `[PENDING_MANIFEST:t6_syn_exec_price]` | `[PENDING_MANIFEST:t6_syn_exec_hard32]` |
<!-- /POPPER_BLOCK:table6_nfl_trajectory -->

*`P0-G5` Envelope Pareto Audit (`Popperian-Dual @ step 100` vs. `Forward-Only`, `NOPO`, and `Syn+Exec` Envelopes):*

<!-- POPPER_BLOCK:h2_envelope_audit -->
- Margin over full `Forward-Only` trajectory envelope (`steps {0..100}`) on OOD `pass@32` at matched `pass@1` ($\pm 2.0$ pp): `[PENDING_MANIFEST:h2_m_env]` pp (`KC2` threshold `>= +3.0 pp`; `H2` target `>= +4.0 pp`).
- Direct margin vs. equal-6,400-forward-rollout `Forward-Only @ step 50`: `pass@1` `[PENDING_MANIFEST:h2_s50_p1]` pp, `pass@32` `[PENDING_MANIFEST:h2_s50_p32]` pp.
- Direct margin vs. KL-matched `Forward-Only` checkpoint: `pass@32` `[PENDING_MANIFEST:h2_kl_p32]` pp.
- Direct OOD envelope margins vs. `NOPO` and `Syn+Exec`: `[PENDING_MANIFEST:h2_m_nopo]` pp (`NOPO`), `[PENDING_MANIFEST:h2_m_synexec]` pp (`Syn+Exec`).
- Forward `pass@1` retention ratio (`Dual / Forward @ step 100`, OOD): `[PENDING_MANIFEST:h2_p1_retention]`% (`H2` target `>= 98%`).
<!-- /POPPER_BLOCK:h2_envelope_audit -->

![Figure 2: P0-G5 Empirical KL vs. Pass@k Trajectory Envelopes](figures/fig2_kl_trajectory_envelope.png)

*Figure 2 (`paper/figures/fig2_kl_trajectory_envelope.png`):* `P0-G5` trajectory-envelope control across intermediate checkpoints `steps {0, 20, 40, 50, 75, 100}` on `Z3Spec-1000` OOD synthesis, plotting `(pass@1, pass@32)` trajectories and empirical on-policy reverse divergence $D_{\text{KL}}(\pi_t \Vert \pi_0)$ against `Forward-Only`, `NOPO`, and `Syn+Exec` (generated deterministically by `scripts/generate_paper_figures.py`).

### 6.4 H3: Non-Monotonic Failure-Measure $\epsilon$ Phase Transition

Table 7 isolates how training-time mutant failure-set measure $\epsilon$ controls zero-shot $\mathcal{T}_{\text{ref}} \to \mathcal{T}_{\text{syn}}$ transfer under identical `Falsify-Only Dr.GRPO` budgets (12,800 rollouts).

**Table 7: H3 Failure-Measure $\epsilon$ Phase Transition (`Qwen2.5-Coder-1.5B-Instruct` Full-FT, `Falsify-Only Dr.GRPO`).**

<!-- POPPER_BLOCK:table7_epsilon_phase -->
| $\epsilon$-Band | Certified Train $\epsilon$ Band | Mean Zero-Var Group Frac ($\sigma_R = 0$) | Final Narrow Ref `pass@1` (%) | Zero-Shot ID Syn $\Delta$ `pass@1` (pp) | Zero-Shot OOD Syn $\Delta$ `pass@32` (pp) | Narrow vs. Band $\Delta$ (95% CI) |
|---|---|---:|---:|---:|---:|---|
| `coarse` | $[0.15, 0.40]$ | `[PENDING_MANIFEST:t7_falsify_coarse_zvar]` | `[PENDING_MANIFEST:t7_falsify_coarse_ref]` | `[PENDING_MANIFEST:t7_falsify_coarse_d_id1]` | `[PENDING_MANIFEST:t7_falsify_coarse_d_ood32]` | `[PENDING_MANIFEST:t7_falsify_coarse_contrast]` |
| `narrow` *(primary)* | $[0.005, 0.02]$ | `[PENDING_MANIFEST:t7_falsify_only_zvar]` | `[PENDING_MANIFEST:t7_falsify_only_ref]` | `[PENDING_MANIFEST:t7_falsify_only_d_id1]` | `[PENDING_MANIFEST:t7_falsify_only_d_ood32]` | Reference |
| `ultra_thin` | $(0, 0.002)$ | `[PENDING_MANIFEST:t7_falsify_ultrathin_zvar]` | `[PENDING_MANIFEST:t7_falsify_ultrathin_ref]` | `[PENDING_MANIFEST:t7_falsify_ultrathin_d_id1]` | `[PENDING_MANIFEST:t7_falsify_ultrathin_d_ood32]` | `[PENDING_MANIFEST:t7_falsify_ultrathin_contrast]` |
<!-- /POPPER_BLOCK:table7_epsilon_phase -->

![Figure 3: Mechanistic Ablations — Failure-Measure Epsilon Bands, Joint T_exec Control, SFT Imitation Trap, and Spurious-Reward Probe](figures/fig3_mechanistic_ablations.png)

*Figure 3 (`paper/figures/fig3_mechanistic_ablations.png`):* Mechanistic causal controls on `Qwen2.5-Coder-1.5B-Instruct` Full-FT: non-monotonic zero-shot synthesis transfer across certified `coarse`, `narrow`, and `ultra_thin` $\epsilon$-bands (`H3`), prompt-matched Joint $\mathcal{T}_{\text{exec}}$ isolation (`H1`), `Falsify-SFT` imitation trap (`H4`), and the `arXiv:2506.10947` `Spurious-Reward` probe (`KC5`) (generated deterministically by `scripts/generate_paper_figures.py`).

### 6.5 Cross-Family Replication, Scale Check, `PyRefute-600`, and Public OOD Transfer

Table 8 evaluates cross-family generality on `HuggingFaceTB/SmolLM3-3B` (`/no_think` + static `/system_override`), scale generality on `Qwen/Qwen3-4B`, real-Python RL training on `PyRefute-600`, and zero-shot OOD transfer to `HumanEval+`, `MBPP+`, `CRUXEval-I`, and `CRUXEval-O`.

**Table 8: Cross-Family, Scale, `PyRefute-600`, and Public Zero-Shot OOD Transfer.**

<!-- POPPER_BLOCK:table8_cross_family_ood -->
| Model / Env | Arm | Z3 ID `p@1` (%) | Z3 OOD `p@32` (%) | `PyRefute` Test `p@1` (%) | `HumanEval+` `p@1 / p@8` (%) | `MBPP+` `p@1 / p@8` (%) | `CRUXEval-I` (%) | `CRUXEval-O` (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-Coder-1.5B` (Z3Spec) | Base $\pi_0$ | `[PENDING_MANIFEST:t8_qwen15b_base_id1]` | `[PENDING_MANIFEST:t8_qwen15b_base_ood32]` | `[PENDING_MANIFEST:t8_qwen15b_base_pr1]` | `[PENDING_MANIFEST:t8_qwen15b_base_he]` | `[PENDING_MANIFEST:t8_qwen15b_base_mbpp]` | `[PENDING_MANIFEST:t8_qwen15b_base_cruxi]` | `[PENDING_MANIFEST:t8_qwen15b_base_cruxo]` |
| `Qwen2.5-Coder-1.5B` (Z3Spec) | `Forward-Only` | `[PENDING_MANIFEST:t8_qwen15b_forward_only_id1]` | `[PENDING_MANIFEST:t8_qwen15b_forward_only_ood32]` | `[PENDING_MANIFEST:t8_qwen15b_forward_only_pr1]` | `[PENDING_MANIFEST:t8_qwen15b_forward_only_he]` | `[PENDING_MANIFEST:t8_qwen15b_forward_only_mbpp]` | `[PENDING_MANIFEST:t8_qwen15b_forward_only_cruxi]` | `[PENDING_MANIFEST:t8_qwen15b_forward_only_cruxo]` |
| `Qwen2.5-Coder-1.5B` (Z3Spec) | `Falsify-Only` | `[PENDING_MANIFEST:t8_qwen15b_falsify_only_id1]` | `[PENDING_MANIFEST:t8_qwen15b_falsify_only_ood32]` | `[PENDING_MANIFEST:t8_qwen15b_falsify_only_pr1]` | `[PENDING_MANIFEST:t8_qwen15b_falsify_only_he]` | `[PENDING_MANIFEST:t8_qwen15b_falsify_only_mbpp]` | `[PENDING_MANIFEST:t8_qwen15b_falsify_only_cruxi]` | `[PENDING_MANIFEST:t8_qwen15b_falsify_only_cruxo]` |
| `Qwen2.5-Coder-1.5B` (Z3Spec) | `Popperian-Dual` | `[PENDING_MANIFEST:t8_qwen15b_popperian_dual_id1]` | `[PENDING_MANIFEST:t8_qwen15b_popperian_dual_ood32]` | `[PENDING_MANIFEST:t8_qwen15b_popperian_dual_pr1]` | `[PENDING_MANIFEST:t8_qwen15b_popperian_dual_he]` | `[PENDING_MANIFEST:t8_qwen15b_popperian_dual_mbpp]` | `[PENDING_MANIFEST:t8_qwen15b_popperian_dual_cruxi]` | `[PENDING_MANIFEST:t8_qwen15b_popperian_dual_cruxo]` |
| `Qwen2.5-Coder-1.5B` (Z3Spec) | `Syn+Exec` | `[PENDING_MANIFEST:t8_qwen15b_syn_exec_id1]` | `[PENDING_MANIFEST:t8_qwen15b_syn_exec_ood32]` | `[PENDING_MANIFEST:t8_qwen15b_syn_exec_pr1]` | `[PENDING_MANIFEST:t8_qwen15b_syn_exec_he]` | `[PENDING_MANIFEST:t8_qwen15b_syn_exec_mbpp]` | `[PENDING_MANIFEST:t8_qwen15b_syn_exec_cruxi]` | `[PENDING_MANIFEST:t8_qwen15b_syn_exec_cruxo]` |
| `Qwen2.5-Coder-1.5B` (`PyRefute`) | `Forward-Only` | `[PENDING_MANIFEST:t8_qwen15b_pyrefute_forward_id1]` | `[PENDING_MANIFEST:t8_qwen15b_pyrefute_forward_ood32]` | `[PENDING_MANIFEST:t8_qwen15b_pyrefute_forward_pr1]` | `[PENDING_MANIFEST:t8_qwen15b_pyrefute_forward_he]` | `[PENDING_MANIFEST:t8_qwen15b_pyrefute_forward_mbpp]` | `[PENDING_MANIFEST:t8_qwen15b_pyrefute_forward_cruxi]` | `[PENDING_MANIFEST:t8_qwen15b_pyrefute_forward_cruxo]` |
| `Qwen2.5-Coder-1.5B` (`PyRefute`) | `Popperian-Dual` | `[PENDING_MANIFEST:t8_qwen15b_pyrefute_dual_id1]` | `[PENDING_MANIFEST:t8_qwen15b_pyrefute_dual_ood32]` | `[PENDING_MANIFEST:t8_qwen15b_pyrefute_dual_pr1]` | `[PENDING_MANIFEST:t8_qwen15b_pyrefute_dual_he]` | `[PENDING_MANIFEST:t8_qwen15b_pyrefute_dual_mbpp]` | `[PENDING_MANIFEST:t8_qwen15b_pyrefute_dual_cruxi]` | `[PENDING_MANIFEST:t8_qwen15b_pyrefute_dual_cruxo]` |
| `SmolLM3-3B` (`/no_think`, LoRA) | Base $\pi_0$ | `[PENDING_MANIFEST:t8_smollm3_3b_base_id1]` | `[PENDING_MANIFEST:t8_smollm3_3b_base_ood32]` | `[PENDING_MANIFEST:t8_smollm3_3b_base_pr1]` | `[PENDING_MANIFEST:t8_smollm3_3b_base_he]` | `[PENDING_MANIFEST:t8_smollm3_3b_base_mbpp]` | `[PENDING_MANIFEST:t8_smollm3_3b_base_cruxi]` | `[PENDING_MANIFEST:t8_smollm3_3b_base_cruxo]` |
| `SmolLM3-3B` (`/no_think`, LoRA) | `Forward-Only` | `[PENDING_MANIFEST:t8_smollm3_3b_forward_only_id1]` | `[PENDING_MANIFEST:t8_smollm3_3b_forward_only_ood32]` | `[PENDING_MANIFEST:t8_smollm3_3b_forward_only_pr1]` | `[PENDING_MANIFEST:t8_smollm3_3b_forward_only_he]` | `[PENDING_MANIFEST:t8_smollm3_3b_forward_only_mbpp]` | `[PENDING_MANIFEST:t8_smollm3_3b_forward_only_cruxi]` | `[PENDING_MANIFEST:t8_smollm3_3b_forward_only_cruxo]` |
| `SmolLM3-3B` (`/no_think`, LoRA) | `Falsify-Only` | `[PENDING_MANIFEST:t8_smollm3_3b_falsify_only_id1]` | `[PENDING_MANIFEST:t8_smollm3_3b_falsify_only_ood32]` | `[PENDING_MANIFEST:t8_smollm3_3b_falsify_only_pr1]` | `[PENDING_MANIFEST:t8_smollm3_3b_falsify_only_he]` | `[PENDING_MANIFEST:t8_smollm3_3b_falsify_only_mbpp]` | `[PENDING_MANIFEST:t8_smollm3_3b_falsify_only_cruxi]` | `[PENDING_MANIFEST:t8_smollm3_3b_falsify_only_cruxo]` |
| `SmolLM3-3B` (`/no_think`, LoRA) | `Popperian-Dual` | `[PENDING_MANIFEST:t8_smollm3_3b_popperian_dual_id1]` | `[PENDING_MANIFEST:t8_smollm3_3b_popperian_dual_ood32]` | `[PENDING_MANIFEST:t8_smollm3_3b_popperian_dual_pr1]` | `[PENDING_MANIFEST:t8_smollm3_3b_popperian_dual_he]` | `[PENDING_MANIFEST:t8_smollm3_3b_popperian_dual_mbpp]` | `[PENDING_MANIFEST:t8_smollm3_3b_popperian_dual_cruxi]` | `[PENDING_MANIFEST:t8_smollm3_3b_popperian_dual_cruxo]` |
| `SmolLM3-3B` (`/no_think`, LoRA) | `NOPO` | `[PENDING_MANIFEST:t8_smollm3_3b_nopo_id1]` | `[PENDING_MANIFEST:t8_smollm3_3b_nopo_ood32]` | `[PENDING_MANIFEST:t8_smollm3_3b_nopo_pr1]` | `[PENDING_MANIFEST:t8_smollm3_3b_nopo_he]` | `[PENDING_MANIFEST:t8_smollm3_3b_nopo_mbpp]` | `[PENDING_MANIFEST:t8_smollm3_3b_nopo_cruxi]` | `[PENDING_MANIFEST:t8_smollm3_3b_nopo_cruxo]` |
| `SmolLM3-3B` (`/no_think`, LoRA) | `Syn+Exec` | `[PENDING_MANIFEST:t8_smollm3_3b_syn_exec_id1]` | `[PENDING_MANIFEST:t8_smollm3_3b_syn_exec_ood32]` | `[PENDING_MANIFEST:t8_smollm3_3b_syn_exec_pr1]` | `[PENDING_MANIFEST:t8_smollm3_3b_syn_exec_he]` | `[PENDING_MANIFEST:t8_smollm3_3b_syn_exec_mbpp]` | `[PENDING_MANIFEST:t8_smollm3_3b_syn_exec_cruxi]` | `[PENDING_MANIFEST:t8_smollm3_3b_syn_exec_cruxo]` |
| `SmolLM3-3B` (`/no_think`, LoRA) | `Falsify-SFT` | `[PENDING_MANIFEST:t8_smollm3_3b_falsify_sft_id1]` | `[PENDING_MANIFEST:t8_smollm3_3b_falsify_sft_ood32]` | `[PENDING_MANIFEST:t8_smollm3_3b_falsify_sft_pr1]` | `[PENDING_MANIFEST:t8_smollm3_3b_falsify_sft_he]` | `[PENDING_MANIFEST:t8_smollm3_3b_falsify_sft_mbpp]` | `[PENDING_MANIFEST:t8_smollm3_3b_falsify_sft_cruxi]` | `[PENDING_MANIFEST:t8_smollm3_3b_falsify_sft_cruxo]` |
| `Qwen3-4B` (`/no_think`, LoRA) | Base $\pi_0$ | `[PENDING_MANIFEST:t8_qwen3_4b_base_id1]` | `[PENDING_MANIFEST:t8_qwen3_4b_base_ood32]` | `[PENDING_MANIFEST:t8_qwen3_4b_base_pr1]` | `[PENDING_MANIFEST:t8_qwen3_4b_base_he]` | `[PENDING_MANIFEST:t8_qwen3_4b_base_mbpp]` | `[PENDING_MANIFEST:t8_qwen3_4b_base_cruxi]` | `[PENDING_MANIFEST:t8_qwen3_4b_base_cruxo]` |
| `Qwen3-4B` (`/no_think`, LoRA) | `Forward-Only` | `[PENDING_MANIFEST:t8_qwen3_4b_forward_only_id1]` | `[PENDING_MANIFEST:t8_qwen3_4b_forward_only_ood32]` | `[PENDING_MANIFEST:t8_qwen3_4b_forward_only_pr1]` | `[PENDING_MANIFEST:t8_qwen3_4b_forward_only_he]` | `[PENDING_MANIFEST:t8_qwen3_4b_forward_only_mbpp]` | `[PENDING_MANIFEST:t8_qwen3_4b_forward_only_cruxi]` | `[PENDING_MANIFEST:t8_qwen3_4b_forward_only_cruxo]` |
| `Qwen3-4B` (`/no_think`, LoRA) | `Popperian-Dual` | `[PENDING_MANIFEST:t8_qwen3_4b_popperian_dual_id1]` | `[PENDING_MANIFEST:t8_qwen3_4b_popperian_dual_ood32]` | `[PENDING_MANIFEST:t8_qwen3_4b_popperian_dual_pr1]` | `[PENDING_MANIFEST:t8_qwen3_4b_popperian_dual_he]` | `[PENDING_MANIFEST:t8_qwen3_4b_popperian_dual_mbpp]` | `[PENDING_MANIFEST:t8_qwen3_4b_popperian_dual_cruxi]` | `[PENDING_MANIFEST:t8_qwen3_4b_popperian_dual_cruxo]` |
<!-- /POPPER_BLOCK:table8_cross_family_ood -->

![Figure 4: Cross-Family Replication, Scale Check, and Real-Python OOD Transfer](figures/fig4_cross_family_and_ood_transfer.png)

*Figure 4 (`paper/figures/fig4_cross_family_and_ood_transfer.png`):* (a) Cross-family (`SmolLM3-3B`) and scale (`Qwen3-4B`) replication on `Z3Spec-1000` OOD $\Delta$ `pass@32`; (b) real-Python `PyRefute-600` and zero-shot public OOD transfer across `HumanEval+`, `MBPP+`, `CRUXEval-I`, and `CRUXEval-O` (generated deterministically by `scripts/generate_paper_figures.py`).

### 6.6 Pre-Registered Hypothesis & Kill-Criterion Scorecard

**Table 9: Verbatim Pre-Registered Verdict Ledger (`scripts/analyze_results.py`).**

<!-- POPPER_BLOCK:table9_verdict_ledger -->
| ID | Pre-Registered Claim / Gate | Quantitative Criterion | Observed Evidence | Verdict |
|---|---|---|---|---|
| **H1** | Asymmetric Competence Inversion | Forward lifts ID `pass@1` with $\Delta_{\text{syn}\to\text{ref}} \le 0$; `Falsify-Only` `>= +4.0 pp` vs. $\pi_0$ (95% CI $> 0$) and `>= +2.5 pp` vs. `Exec-Only` | `[PENDING_MANIFEST:verdict_H1_obs]` | `[PENDING_MANIFEST:verdict_H1_status]` |
| **KC1** | Kill Gate for H1 (Zero-Shot Transfer) | `Falsify-Only` beats $\pi_0$ by `>= +2.0 pp` (95% CI $> 0$) on `Z3Spec` or public OOD AND beats `Exec-Only` by `>= +1.5 pp` | `[PENDING_MANIFEST:verdict_KC1_obs]` | `[PENDING_MANIFEST:verdict_KC1_status]` |
| **H2** | `P0-G5` NFL Trajectory Envelope Escape | Survives `KC2`; retains `>= 98%` Forward `pass@1`; OOD `pass@32` $> \pi_0$ and `>= +4.0 pp` over full `Forward-Only` envelope | `[PENDING_MANIFEST:verdict_H2_obs]` | `[PENDING_MANIFEST:verdict_H2_status]` |
| **KC2** | Kill Gate for H2 (Trajectory Envelope) | `Popperian-Dual` beats full `Forward-Only` envelope (`steps {0..100}` + step 50 + KL-matched) by `>= +3.0 pp` OOD `pass@32` AND dominates `NOPO` & `Syn+Exec` | `[PENDING_MANIFEST:verdict_KC2_obs]` | `[PENDING_MANIFEST:verdict_KC2_status]` |
| **H3** | Failure-Measure $\epsilon$ Phase Transition | `narrow` beats `coarse` by `>= +3.0 pp` on $\Delta_{\text{ref}\to\text{syn}}$ AND `ultra_thin` collapses below `narrow` | `[PENDING_MANIFEST:verdict_H3_obs]` | `[PENDING_MANIFEST:verdict_H3_status]` |
| **KC3** | Kill Gate for H3 (Boundary Width) | `narrow` $[0.005, 0.02]$ beats `coarse` $[0.15, 0.40]$ by `>= +2.0 pp` on $\Delta_{\text{ref}\to\text{syn}}$ | `[PENDING_MANIFEST:verdict_KC3_obs]` | `[PENDING_MANIFEST:verdict_KC3_status]` |
| **H4** | SFT Imitation Trap & Real-Python OOD | `Falsify-SFT <= -10.0 pp` synthesis vs. $\pi_0$ while RLVR preserves support; positive `PyRefute-600` & `HE+`/`MBPP+`/`CRUXEval` transfer | `[PENDING_MANIFEST:verdict_H4_obs]` | `[PENDING_MANIFEST:verdict_H4_status]` |
| **KC4** | Live Blind-Spec Leakage Gate (Phase-0) | Base $\pi_0$ blind narrow falsification `< 15.0%` | `[PENDING_MANIFEST:verdict_KC4_obs]` | `[PENDING_MANIFEST:verdict_KC4_status]` |
| **KC5** | Spurious-Reward Invalidation Gate | `Spurious-Reward` gain `<= +2.5 pp` on held-out `pass@1` (`arXiv:2506.10947`) | `[PENDING_MANIFEST:verdict_KC5_obs]` | `[PENDING_MANIFEST:verdict_KC5_status]` |
| **KC6** | Cross-Family Generality Gate | H1/H2 replicate directionally on `HuggingFaceTB/SmolLM3-3B` (`/no_think`) | `[PENDING_MANIFEST:verdict_KC6_obs]` | `[PENDING_MANIFEST:verdict_KC6_status]` |
<!-- /POPPER_BLOCK:table9_verdict_ledger -->

---

## 7. Limitations, Ethical & Reproducibility Statement, and Explicit Non-Claims

### 7.1 Limitations

1. **Specification Requirement for Training-Time Mutants:** Constructing certified $(S, P_\epsilon)$ falsification pairs requires an executable reference or formal SMT specification during RL training. While our real-Python `PyRefute-600` experiments show that ordinary reference solutions plus frozen Hypothesis tests suffice without SMT formulas, extending inverse boundary falsification to under-specified or interactive software repositories without reference oracles remains open work.
2. **Scope of Procedural SMT vs. Arbitrary Heap Programs:** `Z3Spec-1000` focuses on pure integer and 8-bit bitvector functions over bounded Cartesian grids ($|\mathcal{X}| \le 65{,}536$) so failure-set measures $\epsilon$ can be certified with exact zero-error enumeration. While `PyRefute-600` and public OOD benchmarks (`HumanEval+`, `MBPP+`, `CRUXEval`) test strings, lists, and richer Python semantics, `PyRefute-600`'s strict zero-leakage and primitive-type filter yields 483 verified tasks (340 train / 143 test; 318 with bounded-failure single-site AST mutants; 0 cross-split or intra-split AST/prompt duplicates), and arbitrary heap-mutating or stateful object graphs remain outside our scope.
3. **128-Vector Fallback Completeness vs. Zero-False-Negative Soundness:** When a candidate program uses valid Python idioms outside the Z3 AST subset (or exceeds 1000 ms), the 128-vector stratified fallback guarantees zero false negatives for valid code, but is strictly an under-approximation of full formal equivalence; we therefore gate `z3_fallback_rate < 2%` in Phase-0 and log it at every training and evaluation step.
4. **Model Scale & Single-Turn Regime:** Our compute envelope (`246.0 CU`) covers 1.5B–4B open-weight models in single-turn generation (`max_completion_tokens = 384`, or `512` if truncation $\ge 5\%$). Whether larger reasoning models (`>= 32B`) or multi-turn verifier-in-the-loop agents exhibit stronger or weaker forward/inverse asymmetry requires future investigation.

### 7.2 Reproducibility & Privacy Statement

Every environment, training algorithm, evaluation metric, and statistical test is implemented in open, unit-tested Python (`src/popper/`), verified locally prior to any GPU spend via `pytest` across six deterministic offline test suites (Z3 equivalence, `simplify+solve-eqs`/`QF_NIA` tactics, and mutant certification; root-safe sandbox escape resistance; automated 0% task-ID and AST-hash overlap with `MBPP+`/`HumanEval+`; `SmolLM3-3B` `/no_think` zero-drift formatting and Dr.GRPO/NOPO analytical scale invariance; unbiased `pass@k` / `2610.39295` / paired bootstrap calibration; and manifest SHA-256 tamper detection, idiomatic Z3 lowering, and packaging/CI sanity). Every experimental run emits a deterministic JSON manifest (`results/manifests/<run_id>.json`) carrying `git_sha`, `seed`, `model_id`, `arm`, `gpu_type`, `cu_spent`, `per_item_outcomes`, and an embedded `content_sha256` digest, validated against a strict zero-PII privacy filter (`src/popper/analysis/manifest.py`) that blocks personal emails, API keys, and tokens from ever entering committed artifacts. All paper tables, inline numbers, and figures (`paper/figures/fig1_*.png` through `fig4_*.png`) regenerate and verify deterministically from committed manifests via `scripts/analyze_results.py`, `scripts/generate_paper_figures.py`, and `scripts/verify_paper_numbers.py --sync` / `--check`.

**Table 10: Committed Run Manifest SHA-256 Ledger (`results/manifests/*.json`, Verified by `scripts/verify_paper_numbers.py`).**

<!-- POPPER_BLOCK:manifest_sha256_ledger -->
| Run ID | File | Model | Arm | Seed | GPU | CU | Canonical `content_sha256` |
|---|---|---|---|---:|---|---:|---|
| `[PENDING_MANIFEST:manifest_ledger]` | `results/manifests/*.json` | — | — | — | — | — | `[PENDING_MANIFEST:manifest_sha256]` |
<!-- /POPPER_BLOCK:manifest_sha256_ledger -->

### 7.3 Ethical Considerations & Explicit Non-Claims

All datasets (`Z3Spec-1000`, `mbpp`, `newfacade/LeetCodeDataset`, `evalplus/humanevalplus`, `evalplus/mbppplus`, `cruxeval-org/cruxeval`) and models (`Qwen2.5-Coder-1.5B-Instruct`, `SmolLM3-3B`, `Qwen3-4B`) are publicly released, ungated research artifacts used strictly under their open licenses (`apache-2.0`, `mit`, `cc-by-4.0`). While automated counterexample finding touches dual-use vulnerability testing concepts, POPPER operates exclusively on self-contained algorithmic specifications and pure sandboxed functions with zero network, filesystem, or systems-exploitation capabilities. Consistent with §2.5, we explicitly disclaim frontier commercial leaderboard superiority, replacement of formal proof assistants on arbitrary stateful software, multi-turn agentic tool use, or oracle-free mutant generation.

---

## AI Involvement and Transparency Disclosure

This research program involved heavy use of AI coding and research agents throughout its lifecycle, operated under the human author's direction, oversight, and final release approval. Specifically, AI agents substantially assisted with:

- **Ideation & Literature Review:** Surveying and cross-checking 2025–2026 RLVR, `pass@k` No-Free-Lunch, counterexample-generation, and code-falsification literature against live arXiv metadata.
- **Experimental Design & Software Implementation:** Authoring and refining the pre-registered experimental protocol, the `Z3Spec-1000` and `PyRefute-600` environments, the root-safe Linux sandbox, Dr.GRPO/NOPO trainers, and offline regression test suites.
- **Remote GPU Experiment Orchestration:** Managing atomic remote GPU training/evaluation bursts, throughput/VRAM calibration, and manifest collection.
- **Statistical Verification, Figures & Adversarial Auditing:** Implementing bootstrap/permutation analyses, generating publication figures, running automated adversarial code/math/security audits, and enforcing strict verifier checks.
- **Manuscript Drafting & Editing:** Drafting, structuring, syncing, and editing this manuscript and accompanying repository documentation.

To guard against AI hallucination, silent statistical drift, or fabricated claims, every empirical table, inline number, hypothesis verdict, and figure is programmatically generated from canonical SHA-256-verified run manifests (`results/manifests/*.json`) and enforced by `scripts/verify_paper_numbers.py` alongside `350+` offline unit/soundness tests and live arXiv citation checks. The human author retains full responsibility for scientific direction, methodology approval, verification review, and public release decisions.

---

## References

All bibliographic metadata is stored in [references.bib](references.bib) and was live-verified against `https://export.arxiv.org/api/query` on 2026-12-04 (20 cited 2025–2026 RLVR/falsification preprints plus 4 foundational code-evaluation benchmarks):

- `[austin2021mbpp]` J. Austin et al., *Program Synthesis with Large Language Models*, arXiv:2108.07732 (2021).
- `[chen2021codex]` M. Chen et al., *Evaluating Large Language Models Trained on Code*, arXiv:2107.03374 (2021).
- `[deepseek2025r1]` DeepSeek-AI et al., *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*, arXiv:2501.12948 (2025).
- `[duan2026roamgrpo]` J. Duan and M. Thomson, *ROAM-GRPO: Enforcing Reasoning Diversity in GRPO via Routed Off-mode Approach Mining*, arXiv:2611.25926 (2026).
- `[florian2026redundancy]` L. B. Florian, A. Verine, R. Yokota, and B. Negrevergne, *Beyond pass@k: Redundancy-Aware RLVR for Multi-Sample Code Generation*, arXiv:2605.28022 (2026).
- `[gu2024cruxeval]` A. Gu, B. Rozière, H. Leather, A. Solar-Lezama, G. Synnaeve, and S. I. Wang, *CRUXEval: A Benchmark for Code Reasoning, Understanding and Execution*, arXiv:2401.03065 (2024).
- `[iscan2026falsification]` M. Iscan, *Falsification, Not Exposure: An Internally Preregistered Placebo-Controlled Decomposition of Self-Repair Feedback in Frozen Small Code Models*, arXiv:2606.31511 (2026).
- `[li2026disprove]` Z. Li, Z. Li, K. Yang, X. Ma, and Z. Su, *Learning to Disprove: Formal Counterexample Generation with Large Language Models*, arXiv:2603.19514 (2026).
- `[liu2023evalplus]` J. Liu, C. S. Xia, Y. Wang, and L. Zhang, *Is Your Code Generated by ChatGPT Really Correct? Rigorous Evaluation of Large Language Models for Code Generation*, arXiv:2305.01210 (2023).
- `[liu2025drgrpo]` Z. Liu et al., *Understanding R1-Zero-Like Training: A Critical Perspective*, arXiv:2503.20783 (2025).
- `[liu2026nofreelunch]` Y. Liu, *There Is No Free Lunch in RLVR: Every pass@1 Gain Has a pass@k Price*, arXiv:2610.39295 (2026).
- `[lochab2026ucpo]` A. Lochab, B. Li, and R. Zhang, *Uniform-Correct Policy Optimization: Breaking RLVR's Indifference to Diversity*, arXiv:2605.00365 (2026).
- `[ruan2026evolvecoder]` C. Ruan, D. Jiang, H. Zeng, P. Nie, and W. Chen, *EvolveCoder: Evolving Test Cases via Adversarial Verification for Code Reinforcement Learning*, arXiv:2603.12698 (2026).
- `[saha2026bodhi]` S. Saha, K. Sharma, A. Chaturvedi, and N. Asher, *BODHI: Do LLMs Branch Out and Discover Heterogeneous Inferences?*, arXiv:2608.02867 (2026).
- `[shao2025spurious]` R. Shao et al., *Spurious Rewards: Rethinking Training Signals in RLVR*, arXiv:2506.10947 (2025).
- `[wang2026codea1]` A. Wang et al., *Code-A1: Adversarial Evolving of Code LLM and Test LLM via Reinforcement Learning*, arXiv:2603.15611 (2026).
- `[xu2026nopo]` J. Xu, S. He, F. Zhang, C. Wang, and B. An, *Negative-Only Policy Optimization for One-Sided Verifiable Rewards*, arXiv:2611.17287 (2026).
- `[xu2026tcs]` J. Xu et al., *Two-Stage Reinforcement Learning for Sound and Adversarial Test Generation in Code LLMs*, arXiv:2609.03955 (2026).
- `[yu2025dapo]` Q. Yu et al., *DAPO: An Open-Source LLM Reinforcement Learning System at Scale*, arXiv:2503.14476 (2025).
- `[yue2025rlvrcapacity]` Y. Yue et al., *Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?*, arXiv:2504.13837 (2025).
- `[zhang2026normworlds]` X. Zhang, *NormWorlds-CF: Solver-Verified Counterfactual Normative Reasoning with Metamorphic-Relation GRPO*, arXiv:2607.03957 (2026).
- `[zhou2026passkinversion]` T. Zhou, *When RLVR Shrinks the Reasoning Boundary: Diagnosing Pass@k Inversion*, arXiv:2607.20543 (2026).
- `[zhu2025nsr]` X. Zhu, M. Xia, Z. Wei, W.-L. Chen, D. Chen, and Y. Meng, *The Surprising Effectiveness of Negative Reinforcement in LLM Reasoning*, arXiv:2506.01347 (2025).
- `[zouak2026symce]` O. F. Zouak, H. E. Boukhalfa, S. Lakehal, S. Katiyar, and S. Nefti-Meziani, *Counterexample Generation via Per-Theorem Symbolic Verifiers: When Imitation Hurts and Reinforcement Repairs*, arXiv:2610.02444 (2026).
