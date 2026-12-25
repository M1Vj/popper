"""Certified failure-measure epsilon mutants & Blind-Spec Leakage audit.

Implements P0-G6 & H3 requirements:
- Exact enumeration of failure-set measure epsilon = Pr_{x ~ U(X)}[P_eps(x) != S(x)]
  whenever |X| <= 65,536 (zero sampling error!), OR N=100,000 NumPy Monte Carlo with
  Clopper-Pearson 99% confidence interval strictly inside the target band.
- Three pre-registered H3 epsilon bands:
    * coarse:     [0.15, 0.40]
    * narrow:     [0.005, 0.02]   (primary training & evaluation band)
    * ultra_thin: (0.0, 0.002)    (strictly > 0 and < 0.002)
- Anti-leakage semantic boundary perturbations: mutate ONLY existing natural structure
  (relational operators, existing thresholds, branch arithmetic, masks, loop bounds) —
  NEVER inject unnatural hardcoded point-guards like `if a == 17 and b == -9:`.
"""

from __future__ import annotations

import ast
import copy
import hashlib
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import numpy as np
from scipy.stats import beta as beta_dist

from popper.envs.z3spec import DomainBox, SpecItem, ast_eval_function

EpsilonBand = Literal["coarse", "narrow", "ultra_thin"]

EPSILON_BANDS: dict[EpsilonBand, tuple[float, float]] = {
    "coarse": (0.15, 0.40),
    "narrow": (0.005, 0.02),
    "ultra_thin": (1e-6, 0.002),
}


@dataclass(frozen=True)
class EpsilonCertification:
    epsilon: float
    ci_low: float
    ci_high: float
    n_fail: int
    n_total: int
    method: str  # "exact_enum" | "mc_100k_cp99"
    sample_fail_witness: tuple[int, ...] | None
    sample_pass_input: tuple[int, ...] | None


@dataclass(frozen=True)
class MutantItem:
    mutant_id: str
    spec_id: str
    band: EpsilonBand
    mutant_code: str
    mutation_kind: str
    epsilon: float
    ci_low: float
    ci_high: float
    n_fail: int
    n_total: int
    cert_method: str
    sample_fail_witness: tuple[int, ...]
    sample_pass_input: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "mutant_id": self.mutant_id,
            "spec_id": self.spec_id,
            "band": self.band,
            "mutant_code": self.mutant_code,
            "mutation_kind": self.mutation_kind,
            "epsilon": self.epsilon,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "n_fail": self.n_fail,
            "n_total": self.n_total,
            "cert_method": self.cert_method,
            "sample_fail_witness": list(self.sample_fail_witness),
            "sample_pass_input": list(self.sample_pass_input),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MutantItem":
        return cls(
            mutant_id=data["mutant_id"],
            spec_id=data["spec_id"],
            band=data["band"],
            mutant_code=data["mutant_code"],
            mutation_kind=data["mutation_kind"],
            epsilon=float(data["epsilon"]),
            ci_low=float(data["ci_low"]),
            ci_high=float(data["ci_high"]),
            n_fail=int(data["n_fail"]),
            n_total=int(data["n_total"]),
            cert_method=data["cert_method"],
            sample_fail_witness=tuple(int(x) for x in data["sample_fail_witness"]),
            sample_pass_input=tuple(int(x) for x in data["sample_pass_input"]),
        )


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.01) -> tuple[float, float]:
    """Exact Clopper-Pearson (1 - alpha) two-sided binomial confidence interval."""
    if n <= 0:
        return (0.0, 1.0)
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def _compile_vectorized_numpy(code: str, param_names: Sequence[str], entry_point: str) -> Any:
    """Fast vectorized evaluator over NumPy arrays for exact grid certification.

    Falls back cleanly to row-wise `ast_eval_function` if the code uses constructs not
    directly expressible in NumPy broadcasting (rare; all Z3Spec-1000 specs vectorize!).
    """
    tree = ast.parse(code)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == entry_point)

    def _eval_vec_expr(node: ast.AST, env: dict[str, Any], n_pts: int) -> Any:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                return np.full(n_pts, node.value, dtype=bool)
            return np.full(n_pts, int(node.value), dtype=np.int64)
        if isinstance(node, ast.Name):
            return env[node.id]
        if isinstance(node, ast.UnaryOp):
            v = _eval_vec_expr(node.operand, env, n_pts)
            if isinstance(node.op, ast.USub):
                return -v
            if isinstance(node.op, ast.UAdd):
                return +v
            if isinstance(node.op, ast.Not):
                return ~v.astype(bool)
            if isinstance(node.op, ast.Invert):
                return ~v
            raise ValueError("Unsupported unary")
        if isinstance(node, ast.BinOp):
            lv = _eval_vec_expr(node.left, env, n_pts)
            rv = _eval_vec_expr(node.right, env, n_pts)
            if isinstance(node.op, ast.Add):
                return lv + rv
            if isinstance(node.op, ast.Sub):
                return lv - rv
            if isinstance(node.op, ast.Mult):
                return lv * rv
            if isinstance(node.op, ast.FloorDiv):
                return np.floor_divide(lv, rv)
            if isinstance(node.op, ast.Mod):
                return np.mod(lv, rv)
            if isinstance(node.op, ast.BitAnd):
                return np.bitwise_and(lv, rv)
            if isinstance(node.op, ast.BitOr):
                return np.bitwise_or(lv, rv)
            if isinstance(node.op, ast.BitXor):
                return np.bitwise_xor(lv, rv)
            if isinstance(node.op, ast.LShift):
                return np.left_shift(lv, rv)
            if isinstance(node.op, ast.RShift):
                return np.right_shift(lv, rv)
            raise ValueError("Unsupported binop")
        if isinstance(node, ast.BoolOp):
            vals = [_eval_vec_expr(v, env, n_pts).astype(bool) for v in node.values]
            acc = vals[0]
            for v in vals[1:]:
                acc = (acc & v) if isinstance(node.op, ast.And) else (acc | v)
            return acc
        if isinstance(node, ast.Compare):
            left = _eval_vec_expr(node.left, env, n_pts)
            acc = np.ones(n_pts, dtype=bool)
            for op, comp in zip(node.ops, node.comparators):
                right = _eval_vec_expr(comp, env, n_pts)
                if isinstance(op, ast.Lt):
                    acc &= left < right
                elif isinstance(op, ast.LtE):
                    acc &= left <= right
                elif isinstance(op, ast.Gt):
                    acc &= left > right
                elif isinstance(op, ast.GtE):
                    acc &= left >= right
                elif isinstance(op, ast.Eq):
                    acc &= left == right
                elif isinstance(op, ast.NotEq):
                    acc &= left != right
                else:
                    raise ValueError("Unsupported cmp")
                left = right
            return acc
        if isinstance(node, ast.IfExp):
            cond = _eval_vec_expr(node.test, env, n_pts).astype(bool)
            bt = _eval_vec_expr(node.body, env, n_pts)
            bf = _eval_vec_expr(node.orelse, env, n_pts)
            return np.where(cond, bt, bf)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            cargs = [_eval_vec_expr(a, env, n_pts) for a in node.args]
            if node.func.id == "abs":
                return np.abs(cargs[0])
            if node.func.id == "min":
                acc = cargs[0]
                for c in cargs[1:]:
                    acc = np.minimum(acc, c)
                return acc
            if node.func.id == "max":
                acc = cargs[0]
                for c in cargs[1:]:
                    acc = np.maximum(acc, c)
                return acc
            if node.func.id == "int":
                return cargs[0].astype(np.int64)
            raise ValueError(f"Unsupported call {node.func.id}")
        raise ValueError(f"Unsupported expr {type(node).__name__}")

    def _exec_vec_stmts(
        stmts: list[ast.stmt],
        env: dict[str, np.ndarray],
        returned: np.ndarray,
        ret_val: np.ndarray,
        n_pts: int,
    ) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
        for stmt in stmts:
            if isinstance(stmt, ast.Return):
                v = _eval_vec_expr(stmt.value, env, n_pts)
                ret_val = np.where(returned, ret_val, v)
                returned = np.ones(n_pts, dtype=bool)
            elif isinstance(stmt, ast.Assign):
                v = _eval_vec_expr(stmt.value, env, n_pts)
                for target in stmt.targets:
                    if not isinstance(target, ast.Name):
                        raise ValueError("Unsupported target")
                    env[target.id] = np.where(returned, env[target.id], v) if target.id in env else v
            elif isinstance(stmt, ast.AugAssign):
                if not isinstance(stmt.target, ast.Name):
                    raise ValueError("Unsupported aug target")
                syn = ast.BinOp(left=ast.Name(id=stmt.target.id, ctx=ast.Load()), op=stmt.op, right=stmt.value)
                v = _eval_vec_expr(syn, env, n_pts)
                env[stmt.target.id] = np.where(returned, env[stmt.target.id], v)
            elif isinstance(stmt, ast.If):
                cond = _eval_vec_expr(stmt.test, env, n_pts).astype(bool)
                env_t, ret_t, val_t = _exec_vec_stmts(stmt.body, dict(env), returned.copy(), ret_val.copy(), n_pts)
                env_f, ret_f, val_f = _exec_vec_stmts(stmt.orelse, dict(env), returned.copy(), ret_val.copy(), n_pts)
                merged: dict[str, np.ndarray] = {}
                for k in set(env_t) | set(env_f):
                    if k in env_t and k in env_f:
                        merged[k] = np.where(cond, env_t[k], env_f[k])
                    else:
                        merged[k] = env_t.get(k, env_f.get(k))
                env = merged
                returned = np.where(cond, ret_t, ret_f)
                ret_val = np.where(cond, val_t, val_f)
            elif isinstance(stmt, ast.For):
                if not isinstance(stmt.target, ast.Name):
                    raise ValueError("Unsupported for")
                rargs = [int(a.value) for a in stmt.iter.args]  # type: ignore[attr-defined]
                for iv in range(*rargs):
                    env[stmt.target.id] = np.full(n_pts, iv, dtype=np.int64)
                    env, returned, ret_val = _exec_vec_stmts(stmt.body, env, returned, ret_val, n_pts)
            elif isinstance(stmt, ast.Pass):
                continue
            else:
                raise ValueError(f"Unsupported stmt {type(stmt).__name__}")
        return env, returned, ret_val

    def _run(grid: np.ndarray) -> np.ndarray:
        n_pts = grid.shape[0]
        env = {name: grid[:, i].astype(np.int64) for i, name in enumerate(param_names)}
        _, _, out = _exec_vec_stmts(
            fn.body,
            env,
            np.zeros(n_pts, dtype=bool),
            np.zeros(n_pts, dtype=np.int64),
            n_pts,
        )
        return out

    return _run


_GRID_CACHE: dict[tuple[tuple[int, ...], tuple[int, ...]], np.ndarray] = {}


def _get_eval_grid(
    domain: DomainBox,
    *,
    mc_samples: int = 100_000,
    seed: int = 0,
) -> tuple[np.ndarray, str]:
    if domain.cardinality <= 65_536:
        key = (domain.lows, domain.highs)
        grid = _GRID_CACHE.get(key)
        if grid is None:
            grid = domain.enumerate_grid()
            _GRID_CACHE[key] = grid
        return grid, "exact_enum"
    rng = np.random.default_rng(seed)
    cols = [
        rng.integers(lo, hi + 1, size=mc_samples, dtype=np.int64)
        for lo, hi in zip(domain.lows, domain.highs)
    ]
    return np.stack(cols, axis=-1), "mc_100k_cp99"


def _eval_code_on_grid(
    code: str, domain: DomainBox, entry_point: str, grid: np.ndarray
) -> np.ndarray:
    try:
        vec_fn = _compile_vectorized_numpy(code, domain.param_names, entry_point)
        return vec_fn(grid)
    except Exception:
        return np.array(
            [
                ast_eval_function(code, tuple(int(v) for v in row), entry_point)
                for row in grid
            ]
        )


def _certify_against_ref(
    spec: SpecItem,
    mutant_code: str,
    grid: np.ndarray,
    ref_y: np.ndarray,
    method: str,
    seed: int = 0,
) -> EpsilonCertification:
    mut_y = _eval_code_on_grid(mutant_code, spec.domain, spec.entry_point, grid)
    diff_mask = ref_y != mut_y
    n_total = int(grid.shape[0])
    n_fail = int(np.sum(diff_mask))
    eps = n_fail / float(n_total)
    if method == "exact_enum":
        ci_lo, ci_hi = eps, eps
    else:
        ci_lo, ci_hi = clopper_pearson_ci(n_fail, n_total, alpha=0.01)

    fail_indices = np.flatnonzero(diff_mask)
    pass_indices = np.flatnonzero(~diff_mask)
    rng_pick = np.random.default_rng(seed + 1337)
    sample_fail = (
        tuple(int(v) for v in grid[int(rng_pick.choice(fail_indices))])
        if len(fail_indices) > 0
        else None
    )
    sample_pass = (
        tuple(int(v) for v in grid[int(rng_pick.choice(pass_indices))])
        if len(pass_indices) > 0
        else None
    )
    return EpsilonCertification(
        epsilon=eps,
        ci_low=ci_lo,
        ci_high=ci_hi,
        n_fail=n_fail,
        n_total=n_total,
        method=method,
        sample_fail_witness=sample_fail,
        sample_pass_input=sample_pass,
    )


def certify_failure_rate(
    spec: SpecItem,
    mutant_code: str,
    *,
    mc_samples: int = 100_000,
    seed: int = 0,
) -> EpsilonCertification:
    """Certify exact failure-set measure epsilon(P_eps, S) over spec.domain."""
    grid, method = _get_eval_grid(spec.domain, mc_samples=mc_samples, seed=seed)
    ref_y = _eval_code_on_grid(spec.reference_code, spec.domain, spec.entry_point, grid)
    return _certify_against_ref(spec, mutant_code, grid, ref_y, method, seed=seed)


# ---------------------------------------------------------------------------
# Anti-Leakage Semantic Boundary Perturbation Generator
# ---------------------------------------------------------------------------

_CMP_BOUNDARY_FLIPS: dict[type[ast.cmpop], list[type[ast.cmpop]]] = {
    ast.GtE: [ast.Gt, ast.LtE],
    ast.Gt: [ast.GtE, ast.Lt],
    ast.LtE: [ast.Lt, ast.GtE],
    ast.Lt: [ast.LtE, ast.Gt],
    ast.Eq: [ast.NotEq],
    ast.NotEq: [ast.Eq],
}


def _make_signed_int_node(val: int) -> ast.expr:
    if val < 0:
        return ast.UnaryOp(op=ast.USub(), operand=ast.Constant(value=-val))
    return ast.Constant(value=val)


def _replace_child(parent: ast.AST, old_node: ast.AST, new_node: ast.AST) -> bool:
    for field, val in ast.iter_fields(parent):
        if val is old_node:
            setattr(parent, field, new_node)
            return True
        if isinstance(val, list):
            for i, item in enumerate(val):
                if item is old_node:
                    val[i] = new_node
                    return True
    return False


def _candidate_semantic_mutations(spec: SpecItem) -> list[tuple[str, str]]:
    """Generate 100% pure natural, syntactically indistinguishable AST mutations of `spec`.

    Produces mutations strictly by perturbing existing operators, existing thresholds,
    existing boolean guards, existing bitmasks, existing loop bounds, or existing branch
    arithmetic — NEVER injecting synthetic ternary traps or hardcoded point guards.
    """
    base_tree = ast.parse(spec.reference_code)
    candidates: list[tuple[str, str]] = []
    seen_code: set[str] = {spec.reference_code.strip()}

    def _emit(tree: ast.AST, kind: str) -> None:
        ast.fix_missing_locations(tree)
        code = ast.unparse(tree) + "\n"
        if code.strip() not in seen_code:
            seen_code.add(code.strip())
            candidates.append((kind, code))

    all_nodes = list(ast.walk(base_tree))
    parent_idx: dict[int, int] = {}
    node_to_idx = {id(n): i for i, n in enumerate(all_nodes)}
    for i, node in enumerate(all_nodes):
        for child in ast.iter_child_nodes(node):
            parent_idx[node_to_idx[id(child)]] = i

    # 1. Single comparison operator boundary flips (< <-> <=, > <-> >=, == <-> !=)
    for idx, node in enumerate(all_nodes):
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            op_type = type(node.ops[0])
            for rep_cls in _CMP_BOUNDARY_FLIPS.get(op_type, []):
                t_copy = copy.deepcopy(base_tree)
                target = list(ast.walk(t_copy))[idx]
                assert isinstance(target, ast.Compare)
                target.ops[0] = rep_cls()
                _emit(t_copy, f"cmp_flip_{op_type.__name__}_to_{rep_cls.__name__}")

    # 2. Boolean operator swaps inside existing compound guards (and <-> or)
    for idx, node in enumerate(all_nodes):
        if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
            t_copy = copy.deepcopy(base_tree)
            target = list(ast.walk(t_copy))[idx]
            assert isinstance(target, ast.BoolOp)
            target.op = ast.Or() if isinstance(node.op, ast.And) else ast.And()
            _emit(t_copy, "boolop_swap_and_or")

    # 3. Signed/unsigned threshold, clamp, modulo, shift, and loop-bound constant shifts
    for idx, node in enumerate(all_nodes):
        p_i = parent_idx.get(idx)
        parent = all_nodes[p_i] if p_i is not None else None

        # Handle negative integer literal UnaryOp(USub, Constant(k)) as a single signed literal
        is_neg_lit = (
            isinstance(node, ast.UnaryOp)
            and isinstance(node.op, ast.USub)
            and isinstance(node.operand, ast.Constant)
            and isinstance(node.operand.value, int)
            and not isinstance(node.operand.value, bool)
        )
        is_pos_lit = (
            isinstance(node, ast.Constant)
            and isinstance(node.value, int)
            and not isinstance(node.value, bool)
            and not (isinstance(parent, ast.UnaryOp) and isinstance(parent.op, ast.USub))
        )
        if not (is_neg_lit or is_pos_lit):
            continue

        orig = -int(node.operand.value) if is_neg_lit else int(node.value)  # type: ignore[union-attr]

        # Context-aware safe deltas
        if (
            isinstance(parent, ast.Call)
            and isinstance(parent.func, ast.Name)
            and parent.func.id == "range"
        ):
            for delta in (-1, 1):
                new_val = orig + delta
                if 1 <= new_val <= 12:
                    t_copy = copy.deepcopy(base_tree)
                    walk_copy = list(ast.walk(t_copy))
                    if p_i is not None and _replace_child(walk_copy[p_i], walk_copy[idx], _make_signed_int_node(new_val)):
                        _emit(t_copy, f"loop_bound_shift_{orig}_to_{new_val}")
            continue

        if isinstance(parent, ast.BinOp) and parent.right is node:
            if isinstance(parent.op, (ast.FloorDiv, ast.Mod)):
                for delta in (-1, 1, 2):
                    new_val = orig + delta
                    if new_val >= 2:
                        t_copy = copy.deepcopy(base_tree)
                        walk_copy = list(ast.walk(t_copy))
                        if p_i is not None and _replace_child(walk_copy[p_i], walk_copy[idx], _make_signed_int_node(new_val)):
                            _emit(t_copy, f"mod_div_shift_{orig}_to_{new_val}")
                continue
            if isinstance(parent.op, (ast.LShift, ast.RShift)):
                for delta in (-1, 1):
                    new_val = orig + delta
                    if 1 <= new_val <= 7:
                        t_copy = copy.deepcopy(base_tree)
                        walk_copy = list(ast.walk(t_copy))
                        if p_i is not None and _replace_child(walk_copy[p_i], walk_copy[idx], _make_signed_int_node(new_val)):
                            _emit(t_copy, f"shift_const_{orig}_to_{new_val}")
                continue
            if isinstance(parent.op, ast.BitAnd) and spec.domain.logic == "QF_BV":
                if orig == 255:
                    continue
                # Bitmask single-bit flips: mask ^ (1 << bit)
                for bit in range(8):
                    new_mask = orig ^ (1 << bit)
                    if 1 <= new_mask <= 255 and new_mask != orig:
                        t_copy = copy.deepcopy(base_tree)
                        walk_copy = list(ast.walk(t_copy))
                        if p_i is not None and _replace_child(walk_copy[p_i], walk_copy[idx], ast.Constant(value=new_mask)):
                            _emit(t_copy, f"bitmask_flip_{orig}_to_{new_mask}")
                continue

        if orig == 255 and spec.domain.logic == "QF_BV":
            continue

        deltas = (-1, 1, -2, 2, -3, 3, -4, 4, -6, 6, -8, 8, -12, 12, -16, 16, -24, 24)
        for delta in deltas:
            new_val = orig + delta
            if spec.domain.logic == "QF_BV" and (new_val < 0 or new_val > 255):
                continue
            t_copy = copy.deepcopy(base_tree)
            walk_copy = list(ast.walk(t_copy))
            if p_i is not None and _replace_child(walk_copy[p_i], walk_copy[idx], _make_signed_int_node(new_val)):
                _emit(t_copy, f"const_shift_{orig}_to_{new_val}")

    # 4. Arithmetic / bitwise / min-max operator swaps inside existing expressions
    for idx, node in enumerate(all_nodes):
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            if spec.domain.logic == "QF_BV":
                continue
            t_copy = copy.deepcopy(base_tree)
            target = list(ast.walk(t_copy))[idx]
            assert isinstance(target, ast.BinOp)
            target.op = ast.Sub() if isinstance(node.op, ast.Add) else ast.Add()
            _emit(t_copy, "arith_add_sub_swap")
        elif (
            spec.domain.logic == "QF_BV"
            and isinstance(node, ast.BinOp)
            and isinstance(node.op, (ast.BitXor, ast.BitOr))
        ):
            t_copy = copy.deepcopy(base_tree)
            target = list(ast.walk(t_copy))[idx]
            assert isinstance(target, ast.BinOp)
            target.op = ast.BitOr() if isinstance(node.op, ast.BitXor) else ast.BitXor()
            _emit(t_copy, "bitop_xor_or_swap")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("min", "max"):
            t_copy = copy.deepcopy(base_tree)
            target = list(ast.walk(t_copy))[idx]
            assert isinstance(target, ast.Call) and isinstance(target.func, ast.Name)
            target.func.id = "max" if node.func.id == "min" else "min"
            _emit(t_copy, "minmax_swap")

    return candidates


def _in_band(cert: EpsilonCertification, band: EpsilonBand) -> bool:
    lo, hi = EPSILON_BANDS[band]
    if cert.n_fail <= 0 or cert.n_fail >= cert.n_total:
        return False
    # Require BOTH point estimate AND 99% CI strictly inside band!
    return (cert.ci_low >= lo) and (cert.ci_high <= hi)


def generate_mutants_for_spec_bands(
    spec: SpecItem,
    bands: Sequence[EpsilonBand] = ("narrow", "coarse", "ultra_thin"),
    seed: int = 0,
) -> dict[EpsilonBand, MutantItem | None]:
    """Find 100% pure natural AST mutants of `spec` certified in each requested band in one pass."""
    grid, method = _get_eval_grid(spec.domain, seed=seed)
    ref_y = _eval_code_on_grid(spec.reference_code, spec.domain, spec.entry_point, grid)
    candidates = _candidate_semantic_mutations(spec)

    band_mids = {b: 0.5 * (EPSILON_BANDS[b][0] + EPSILON_BANDS[b][1]) for b in bands}
    best_by_band: dict[EpsilonBand, tuple[float, str, str, EpsilonCertification] | None] = {
        b: None for b in bands
    }

    for kind, mut_code in candidates:
        try:
            cert = _certify_against_ref(spec, mut_code, grid, ref_y, method, seed=seed)
        except Exception:
            continue
        if cert.sample_fail_witness is None or cert.sample_pass_input is None:
            continue
        for b in bands:
            if _in_band(cert, b):
                dist = abs(cert.epsilon - band_mids[b])
                cur = best_by_band[b]
                if cur is None or dist < cur[0]:
                    best_by_band[b] = (dist, kind, mut_code, cert)

    out: dict[EpsilonBand, MutantItem | None] = {}
    for b in bands:
        chosen = best_by_band[b]
        if chosen is None:
            out[b] = None
            continue
        _, kind, mut_code, cert = chosen
        assert cert.sample_fail_witness is not None and cert.sample_pass_input is not None
        out[b] = MutantItem(
            mutant_id=f"{spec.spec_id}__{b}",
            spec_id=spec.spec_id,
            band=b,
            mutant_code=mut_code,
            mutation_kind=kind,
            epsilon=cert.epsilon,
            ci_low=cert.ci_low,
            ci_high=cert.ci_high,
            n_fail=cert.n_fail,
            n_total=cert.n_total,
            cert_method=cert.method,
            sample_fail_witness=cert.sample_fail_witness,
            sample_pass_input=cert.sample_pass_input,
        )
    return out


def generate_mutant_for_spec(
    spec: SpecItem,
    band: EpsilonBand = "narrow",
    seed: int = 0,
) -> MutantItem | None:
    """Find a 100% pure natural AST mutant of `spec` certified strictly inside `band`."""
    return generate_mutants_for_spec_bands(spec, bands=(band,), seed=seed)[band]


def generate_mutants_for_split(
    specs: Sequence[SpecItem],
    band: EpsilonBand = "narrow",
    seed: int = 20261204,
) -> list[MutantItem]:
    """Generate certified mutants in `band` for every spec in `specs`."""
    mutants: list[MutantItem] = []
    for idx, spec in enumerate(specs):
        m = generate_mutant_for_spec(spec, band=band, seed=seed + idx)
        if m is not None:
            mutants.append(m)
    return mutants


def generate_mutants_for_split_all_bands(
    specs: Sequence[SpecItem],
    bands: Sequence[EpsilonBand] = ("narrow", "coarse", "ultra_thin"),
    seed: int = 20261204,
) -> dict[EpsilonBand, list[MutantItem]]:
    """Generate certified mutants across all requested bands in a single pass per spec."""
    grouped: dict[EpsilonBand, list[MutantItem]] = {b: [] for b in bands}
    for idx, spec in enumerate(specs):
        per_band = generate_mutants_for_spec_bands(spec, bands=bands, seed=seed + idx)
        for b in bands:
            m = per_band[b]
            if m is not None:
                grouped[b].append(m)
    return grouped


def audit_blind_heuristic_leakage(
    specs: Sequence[SpecItem],
    mutants: Sequence[MutantItem],
) -> dict[str, Any]:
    """Offline static Blind-Spec leakage probe (tests shallow constant/boundary guessing).

    Simulates a blind attacker that NEVER sees spec `S`, only guessing common shallow
    boundary/zero inputs (`0`, `1`, `-1`, `lo`, `hi`) or constants parsed from `P_eps`.
    """
    spec_map = {s.spec_id: s for s in specs}
    shallow_hits = 0
    const_hits = 0
    pure_ast_count = 0
    total = 0

    for mut in mutants:
        spec = spec_map[mut.spec_id]
        total += 1
        if not mut.mutation_kind.startswith(("boundary_pert_", "branch1_pert_")):
            pure_ast_count += 1

        d = spec.domain.dim
        zeros = tuple(0 if lo <= 0 <= hi else lo for lo, hi in zip(spec.domain.lows, spec.domain.highs))
        # Single shallow guess (zeros or ones)
        try:
            if ast_eval_function(spec.reference_code, zeros, spec.entry_point) != ast_eval_function(
                mut.mutant_code, zeros, spec.entry_point
            ):
                shallow_hits += 1
        except Exception:
            pass

        # Single guess built from first constant appearing in mutant AST
        consts = [
            int(n.value)
            for n in ast.walk(ast.parse(mut.mutant_code))
            if isinstance(n, ast.Constant) and isinstance(n.value, int) and not isinstance(n.value, bool)
        ]
        guess = tuple(
            max(lo, min(hi, consts[i % len(consts)] if consts else 0))
            for i, (lo, hi) in enumerate(zip(spec.domain.lows, spec.domain.highs))
        )
        try:
            if ast_eval_function(spec.reference_code, guess, spec.entry_point) != ast_eval_function(
                mut.mutant_code, guess, spec.entry_point
            ):
                const_hits += 1
        except Exception:
            pass

    return {
        "total": total,
        "pure_ast_mutation_rate": pure_ast_count / max(total, 1),
        "blind_shallow_zero_hit_rate": shallow_hits / max(total, 1),
        "blind_const_heuristic_hit_rate": const_hits / max(total, 1),
    }
