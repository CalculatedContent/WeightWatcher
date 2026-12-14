"""Mean-centered trap spectra and original-weight singular-basis diagnostics."""
import numpy as np


def validate_center_traps(center_traps):
    if not isinstance(center_traps, (bool, np.bool_)):
        raise ValueError("center_traps must be a boolean")
    return bool(center_traps)


def center_randomized_matrix(matrix, center_traps=True):
    """Center a floating-point copy, never the model or caller's matrix."""
    if not center_traps:
        return matrix
    x = np.asarray(matrix, dtype=np.float64)
    return x - x.mean()


def original_basis(u, s, vh, degeneracy_rtol=1e-6):
    """Cache nonzero paired modes and groups of nearly equal singular values.

    Indices are zero-based in descending singular-value order. Nullspace
    vectors are arbitrary and must not create individual trap identities.
    """
    s = np.asarray(s, dtype=float)
    n = int(np.count_nonzero(s > max(u.shape[0], vh.shape[1]) *
                             np.finfo(float).eps * s[0])) if len(s) and s[0] > 0 else 0
    groups = []
    start = 0
    for k in range(1, n):
        if abs(s[k-1] - s[k]) > degeneracy_rtol * max(s[k-1], s[k]):
            groups.append((start, k))
            start = k
    if n:
        groups.append((start, n))
    return u[:, :n], s[:n], vh[:n], groups


def basis_signature(trap, left, right, basis):
    """Project one unpermuted trap onto the ORIGINAL weight SVD.

    An isolated mode scores |u_i.T @ T @ v_i|^2 / ||T||_F^2.
    For a degenerate block use invariant projected block energy; report
    ambiguity rather than claiming an individual vector match.
    """
    u, s, vh, groups = basis
    result = dict(original_mode=None, original_mode_block=None,
                  projection_mass=0.0, projection_margin=0.0,
                  diagonal_mass=0.0, left_top_mode=None, left_top_mass=np.nan,
                  right_top_mode=None, right_top_mass=np.nan,
                  paired_factor_mode=None, paired_factor_mass=np.nan,
                  rank1_energy=np.nan, singular_gap=np.nan, basis_status="no_mode")
    norm = np.linalg.norm(trap)
    if not len(s) or not np.isfinite(norm) or norm <= 0:
        return result
    left_mass = np.abs(u.T @ left)**2
    right_mass = np.abs(vh @ right)**2
    factors = left_mass * right_mass
    li, ri, fi = map(int, (np.argmax(left_mass), np.argmax(right_mass), np.argmax(factors)))
    scores = np.empty(len(s), dtype=float)
    for lo in range(0, len(s), 64):
        hi = min(lo + 64, len(s))
        projected = trap @ vh[lo:hi].T
        diag = np.einsum("ij,ij->j", u[:, lo:hi], projected) / norm
        scores[lo:hi] = np.abs(diag)**2
    group_scores = []
    for lo, hi in groups:
        if hi == lo + 1:
            group_scores.append(float(scores[lo]))
        else:
            mass = 0.0
            for j in range(lo, hi, 64):
                block = (u[:, lo:hi].T @ (trap @ vh[j:min(j+64, hi)].T)) / norm
                mass += float(np.sum(np.abs(block)**2))
            group_scores.append(mass)
    k = int(np.argmax(group_scores))
    lo, hi = groups[k]
    best = group_scores[k]
    runner_up = max((x for i, x in enumerate(group_scores) if i != k), default=0.0)
    status = "candidate"
    if best <= 0:
        status = "no_mode"
    elif np.isclose(best, runner_up, rtol=1e-10, atol=1e-15):
        status = "tied"
    elif hi - lo > 1:
        status = "degenerate"
    gaps = [abs(s[lo] - s[i]) / s[lo] for i in (lo - 1, lo + 1) if 0 <= i < len(s)]
    result.update(original_mode=lo if status == "candidate" else None,
                  original_mode_block=(lo, hi - 1), projection_mass=best,
                  projection_margin=best-runner_up, diagonal_mass=float(scores.sum()),
                  left_top_mode=li, left_top_mass=float(left_mass[li]),
                  right_top_mode=ri, right_top_mass=float(right_mass[ri]),
                  paired_factor_mode=fi, paired_factor_mass=float(factors[fi]),
                  rank1_energy=float(abs(left @ trap @ right)**2 / norm**2),
                  singular_gap=float(min(gaps)) if gaps else np.nan,
                  basis_status=status)
    return result


def match_basis(a, b, min_projection_mass=0.0):
    """Match unique, nondegenerate paired mode IDs, never force collisions.

    The optional mass floor is a user choice, not a calibrated p-value.
    An equal dominant ID is a recurrence, not proof of harmful dependence.
    """
    def collect(records):
        groups = {}
        status = []
        for i, row in enumerate(records):
            why = row["basis_status"]
            mode = row["original_mode"]
            if why == "candidate":
                groups.setdefault(mode, []).append(i)
                why = "unmatched" if row["projection_mass"] >= min_projection_mass else "weak_projection"
            status.append(why)
        return groups, status
    A, sa = collect(a)
    B, sb = collect(b)
    pairs = []
    for mode in sorted(set(A) | set(B)):
        ia, ib = A.get(mode, []), B.get(mode, [])
        if len(ia) > 1 or len(ib) > 1:
            for i in ia: sa[i] = "collision"
            for j in ib: sb[j] = "collision"
        elif ia and ib and sa[ia[0]] == sb[ib[0]] == "unmatched":
            pairs.append((ia[0], ib[0]))
            sa[ia[0]] = sb[ib[0]] = "matched"
    pairs.sort()
    return (np.array([i for i, j in pairs], dtype=int),
            np.array([j for i, j in pairs], dtype=int), sa, sb)
