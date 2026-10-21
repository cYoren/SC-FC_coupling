"""scfc.nulls — null models for SC matrices (rewiring), FC matrices (edge shuffle) and brain maps (spatial nulls).

Every stochastic function takes an explicit ``np.random.Generator``; no global seeds are set anywhere (the numba
swap kernel consumes random numbers pre-drawn from that Generator).

Degree- and edge-length-preserving rewiring
-------------------------------------------
Double-edge swaps (i,j),(k,l) -> (i,l),(k,j) accepted only if neither new pair exists and each new pair falls in the
same *length class* as the edge it replaces.  Length class = quantile bin of the observed edge lengths
(``n_bins``, default 32), optionally crossed with a stratum matrix (e.g. hemisphere pair).  With
``clip_range=True`` (default) pairs shorter than the shortest or longer than the longest observed edge are
forbidden, so the end bins are closed (the pilot's 8-bin version left them open-ended).
Exactly preserved: every node's degree; the multiset of weights; the number of edges per length class.
Approximately preserved: the edge-length distribution (reported as a KS distance) and, depending on
``weight_mode``, the weight–length relation:
  * ``'travel'``: each weight stays with its edge slot and moves to a pair of similar (same-bin) length (pilot).
  * ``'length_rank'`` (default): after rewiring, weights are re-assigned so that the k-th shortest new edge
    receives the weight of the k-th shortest original edge (Betzel & Bassett 2018 PNAS style).  The joint
    distribution of (weight, length) is preserved up to the length jitter; node strengths are not preserved.
    Chosen as default because 'travel' decouples log-weight from length inside bins, which biases the null of
    whole-matrix statistics (scripts/validate_rewiring.py; methods_layer_report.md §4).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numba
import numpy as np
from scipy import stats
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

__all__ = ["RewireResult", "length_classes", "rewire_degree_length", "validate_rewire", "rewire_netneurotools",
           "edge_shuffle_fc", "perm_pvalue", "random_rotations", "spin_permutations", "spin_test",
           "sphere_centroids_from_vertex_labels", "brainsmash_surrogates", "moran_basis", "moran_surrogates",
           "map_null_test"]


# ============================================================================ rewiring
@dataclass
class RewireResult:
    sc: np.ndarray
    n_attempts: int
    n_accepted: int
    accept_rate: float
    frac_moved: float           # fraction of original edges absent from the rewired edge set
    ks_length: float            # KS distance between original and rewired edge-length distributions
    wl_corr_orig: float         # Pearson(log w, length) over edges, original
    wl_corr_new: float          # same, rewired
    bin_edges: np.ndarray = field(repr=False)
    params: dict = field(default_factory=dict)


@numba.njit(cache=True)
def _swap_kernel(ei, ej, adj, cls, ra, rb, rflip):
    acc = 0
    for t in range(ra.shape[0]):
        a = ra[t]
        b = rb[t]
        if a == b:
            continue
        i, j = ei[a], ej[a]
        k, l = ei[b], ej[b]
        if rflip[t]:
            k, l = l, k
        if i == l or k == j or i == k or j == l:
            continue
        if adj[i, l] or adj[k, j]:
            continue
        cil = cls[i, l]
        ckj = cls[k, j]
        if cil < 0 or ckj < 0:
            continue
        if cil != cls[i, j] or ckj != cls[k, l]:
            continue
        adj[i, j] = False
        adj[j, i] = False
        adj[k, l] = False
        adj[l, k] = False
        adj[i, l] = True
        adj[l, i] = True
        adj[k, j] = True
        adj[j, k] = True
        ei[a] = i
        ej[a] = l
        ei[b] = k
        ej[b] = j
        acc += 1
    return acc


@numba.njit(cache=True)
def _targeted_kernel(ei, ej, adj, cls, order, start, cnt, nbr, deg, slot, u):
    """Targeted double-edge swaps with a Metropolis–Hastings correction.

    Proposal: pick edge slot a uniformly and an orientation (i, j); pick l uniformly among nodes in the same
    length class from i as j (class c = cls[i, j]); pick an edge (l, k) uniformly among l's edges; propose
    (i,j),(k,l) -> (i,l),(k,j).  Valid iff the pairs are new, endpoints distinct, and cls[k, j] == cls[k, l].
    The same swap {(i,j),(k,l)} -> {(i,l),(k,j)} can be generated from up to four anchors.  With c = cls[i,j],
    c' = cls[k,l]: anchors i and k are valid under pairing P1 (always true here), anchors j and l under pairing
    P2 (cls[j,k] == c and cls[i,l] == c'):
        q_fwd ∝ 1/(cnt[i,c] deg l) + 1/(cnt[k,c'] deg j) + P2·[1/(cnt[j,c] deg k) + 1/(cnt[l,c'] deg i)]
        q_rev ∝ 1/(cnt[i,c] deg j) + 1/(cnt[k,c'] deg l) + P2·[1/(cnt[l,c'] deg k) + 1/(cnt[j,c] deg i)]
    (candidate sets depend only on D; degrees are invariant).  Acceptance = min(1, q_rev / q_fwd), so the
    stationary distribution is uniform over the graphs reachable by these moves (verified against exact
    enumeration in tests/test_nulls.py).
    ``u`` (n_att, 5) uniforms pre-drawn from the caller's Generator."""
    M = ei.shape[0]
    acc = 0
    valid = 0
    for t in range(u.shape[0]):
        a = int(u[t, 0] * M)
        if a >= M:
            a = M - 1
        if u[t, 1] < 0.5:
            i, j = ei[a], ej[a]
        else:
            i, j = ej[a], ei[a]
        c = cls[i, j]
        n_c = cnt[i, c]
        if n_c <= 1:
            continue
        r = int(u[t, 2] * n_c)
        if r >= n_c:
            r = n_c - 1
        l = order[i, start[i, c] + r]
        if l == j or l == i or adj[i, l]:
            continue
        dl = deg[l]
        if dl == 0:
            continue
        r2 = int(u[t, 3] * dl)
        if r2 >= dl:
            r2 = dl - 1
        k = nbr[l, r2]
        if k == i or k == j or adj[k, j]:
            continue
        c2 = cls[k, l]
        if cls[k, j] != c2:
            continue
        valid += 1
        # P1 pairing ((i,l) replaces (i,j), (k,j) replaces (k,l)) holds by construction; P2 pairing
        # ((k,j) replaces (i,j), (i,l) replaces (k,l)) adds the anchor-j and anchor-l paths.
        p2 = (cls[j, k] == c) and (cls[i, l] == c2)
        qf = 1.0 / cnt[i, c] / deg[l] + 1.0 / cnt[k, c2] / deg[j]
        qr = 1.0 / cnt[i, c] / deg[j] + 1.0 / cnt[k, c2] / deg[l]
        if p2:
            qf += 1.0 / cnt[j, c] / deg[k] + 1.0 / cnt[l, c2] / deg[i]
            qr += 1.0 / cnt[l, c2] / deg[k] + 1.0 / cnt[j, c] / deg[i]
        if u[t, 4] >= qr / qf:
            continue
        b = slot[k, l]
        slot[i, j] = -1
        slot[j, i] = -1
        slot[k, l] = -1
        slot[l, k] = -1
        slot[i, l] = a
        slot[l, i] = a
        slot[k, j] = b
        slot[j, k] = b
        adj[i, j] = False
        adj[j, i] = False
        adj[k, l] = False
        adj[l, k] = False
        adj[i, l] = True
        adj[l, i] = True
        adj[k, j] = True
        adj[j, k] = True
        ei[a] = i
        ej[a] = l
        ei[b] = k
        ej[b] = j
        # neighbour lists: i: j->l ; j: i->k ; k: l->j ; l: k->i
        for (x, old, new) in ((i, j, l), (j, i, k), (k, l, j), (l, k, i)):
            for s in range(deg[x]):
                if nbr[x, s] == old:
                    nbr[x, s] = new
                    break
        acc += 1
    return acc, valid


def _class_tables(cls):
    N = cls.shape[0]
    C = int(cls.max()) + 1
    order = np.argsort(cls, axis=1, kind="stable").astype(np.int64)
    cnt = np.zeros((N, C), np.int64)
    start = np.zeros((N, C), np.int64)
    for i in range(N):
        row = cls[i]
        cnt[i] = np.bincount(row[row >= 0], minlength=C)
        nneg = int(np.sum(row < 0))
        start[i] = nneg + np.concatenate([[0], np.cumsum(cnt[i])[:-1]])
    return order, start, cnt


def length_classes(D, edge_lengths, n_bins=32, method="quantile", clip_range=True, strata=None):
    """Integer class matrix (N×N; -1 = forbidden) and the bin edges."""
    el = np.asarray(edge_lengths, float)
    if method == "quantile":
        edges = np.quantile(el, np.linspace(0, 1, n_bins + 1))
    elif method == "equal":
        edges = np.linspace(el.min(), el.max(), n_bins + 1)
    else:
        raise ValueError(method)
    cls = np.digitize(D, edges[1:-1]).astype(np.int64)
    if clip_range:
        cls[(D < edges[0]) | (D > edges[-1])] = -1
    if strata is not None:
        s = np.asarray(strata, np.int64)
        ns = int(s.max()) + 1
        cls = np.where(cls >= 0, cls * ns + s, -1)
    np.fill_diagonal(cls, -1)
    return cls, edges


def rewire_degree_length(sc, D, rng, n_bins=32, attempts_per_edge=100, method="quantile", clip_range=True,
                         weight_mode="length_rank", strata=None, proposal="targeted"):
    """Degree- and edge-length-preserving rewiring (see module docstring). Returns ``RewireResult``.

    proposal='random'   : pilot scheme — two uniformly random edges, accept iff constraints hold (symmetric
                          proposal, uniform stationary distribution, but acceptance collapses with fine bins).
    proposal='targeted' : length-class-targeted proposal with Metropolis–Hastings correction (``_targeted_kernel``);
                          same stationary distribution, far higher acceptance with fine bins.
    """
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy Generator")
    sc = np.asarray(sc, float)
    N = sc.shape[0]
    iu = np.triu_indices(N, 1)
    m = sc[iu] > 0
    ei = iu[0][m].astype(np.int64)
    ej = iu[1][m].astype(np.int64)
    w = sc[iu][m]
    M = ei.size
    L0 = D[ei, ej]
    cls, edges = length_classes(D, L0, n_bins, method, clip_range, strata)
    n_att = int(attempts_per_edge * M)
    ei1, ej1 = ei.copy(), ej.copy()
    n_valid = -1
    if proposal == "random":
        ra = rng.integers(0, M, n_att)
        rb = rng.integers(0, M, n_att)
        rflip = rng.random(n_att) < 0.5
        acc = _swap_kernel(ei1, ej1, sc > 0, cls, ra, rb, rflip)
    elif proposal == "targeted":
        order, start, cnt = _class_tables(cls)
        deg = (sc > 0).sum(1).astype(np.int64)
        nbr = np.zeros((N, max(int(deg.max()), 1)), np.int64)
        for v in range(N):
            nb = np.flatnonzero(sc[v] > 0)
            nbr[v, :nb.size] = nb
        slot = -np.ones((N, N), np.int64)
        slot[ei, ej] = np.arange(M)
        slot[ej, ei] = np.arange(M)
        acc, n_valid = _targeted_kernel(ei1, ej1, sc > 0, cls, order, start, cnt, nbr, deg, slot,
                                        rng.random((n_att, 5)))
    else:
        raise ValueError(proposal)
    lo, hi = np.minimum(ei1, ej1), np.maximum(ei1, ej1)
    L1 = D[lo, hi]
    if weight_mode == "travel":
        w1 = w
    elif weight_mode == "length_rank":
        w1 = np.empty_like(w)
        w1[np.argsort(L1, kind="stable")] = w[np.argsort(L0, kind="stable")]
    else:
        raise ValueError(weight_mode)
    R = np.zeros_like(sc)
    R[lo, hi] = w1
    R = R + R.T
    key0 = set((ei * N + ej).tolist())
    moved = 1.0 - len(key0.intersection((lo * N + hi).tolist())) / M
    lw = np.log(w)
    return RewireResult(
        sc=R, n_attempts=n_att, n_accepted=int(acc), accept_rate=acc / max(n_att, 1), frac_moved=float(moved),
        ks_length=float(stats.ks_2samp(L0, L1).statistic),
        wl_corr_orig=float(np.corrcoef(lw, L0)[0, 1]), wl_corr_new=float(np.corrcoef(np.log(w1), L1)[0, 1]),
        bin_edges=edges,
        params=dict(n_bins=n_bins, attempts_per_edge=attempts_per_edge, method=method, clip_range=clip_range,
                    weight_mode=weight_mode, stratified=strata is not None, proposal=proposal,
                    n_valid_proposals=int(n_valid)))


def validate_rewire(sc0, sc1, D):
    """Exact-preservation checks and approximate diagnostics for a rewired matrix."""
    sc0, sc1 = np.asarray(sc0, float), np.asarray(sc1, float)
    iu = np.triu_indices(sc0.shape[0], 1)
    m0, m1 = sc0[iu] > 0, sc1[iu] > 0
    return dict(
        degree_equal=bool(np.array_equal((sc0 > 0).sum(1), (sc1 > 0).sum(1))),
        weight_multiset_equal=bool(np.array_equal(np.sort(sc0[iu][m0]), np.sort(sc1[iu][m1]))),
        symmetric=bool(np.array_equal(sc1, sc1.T)),
        zero_diag=bool(np.all(np.diag(sc1) == 0)),
        ks_length=float(stats.ks_2samp(D[iu][m0], D[iu][m1]).statistic),
        frac_moved=float(1 - np.sum(m0 & m1) / m0.sum()),
        strength_corr=float(np.corrcoef(sc0.sum(1), sc1.sum(1))[0, 1]),
    )


def rewire_netneurotools(sc, D, rng, n_bins=10, nswap=None):
    """Reference implementation: netneurotools.networks.match_length_degree_distribution (Betzel & Bassett 2018).
    Used only as an external cross-check of ``rewire_degree_length``."""
    from netneurotools.networks import match_length_degree_distribution
    nswap = 20 * sc.shape[0] if nswap is None else nswap
    _, W, nr = match_length_degree_distribution(sc, D, nbins=n_bins, nswap=nswap, weighted=True,
                                                seed=int(rng.integers(2 ** 31 - 1)))
    W = np.asarray(W, float)
    return np.maximum(W, W.T), int(nr)


# ============================================================================ FC edge shuffle (repository null)
def edge_shuffle_fc(fc, sc, rng):
    """Symmetric permutation of upper-triangle FC values, separately among SC > 0 edges and SC == 0 pairs.
    For the SC > 0 class this is the repository's ``permutation_test_global`` null; it destroys the FC–distance
    relation and is therefore expected to be anti-conservative whenever SC depends on distance."""
    N = fc.shape[0]
    iu = np.triu_indices(N, 1)
    v = fc[iu].copy()
    m = sc[iu] > 0
    for cl in (m, ~m):
        ix = np.flatnonzero(cl)
        v[ix] = v[rng.permutation(ix)]
    F = np.eye(N)
    F[iu] = v
    return F + np.triu(F, 1).T


def perm_pvalue(obs, null, sided="two"):
    """Permutation p-value; null has shape (P, ...).

    'two'     equal-tail: p = min(1, 2·min(p_upper, p_lower)), p_upper = (1 + #{null >= obs}) / (P + 1),
              p_lower = (1 + #{null <= obs}) / (P + 1).  Valid when the null is not centred at 0 (e.g. rewiring
              nulls of raw or partial correlations, centred at a geometric value).  Minimum attainable p = 2/(P+1).
    'two_abs' (1 + #{|null| >= |obs|}) / (P + 1): assumes a null symmetric about 0 (pilot convention; with a
              null centred away from 0 it can never reject — see methods_layer_report.md, pilot global-partial).
    'greater' (1 + #{null >= obs}) / (P + 1).
    """
    obs = np.asarray(obs, float)
    null = np.asarray(null, float)
    P = null.shape[0]
    if sided == "two":
        pu = (1 + (null >= obs[None]).sum(0)) / (P + 1)
        pl = (1 + (null <= obs[None]).sum(0)) / (P + 1)
        p = np.minimum(1.0, 2 * np.minimum(pu, pl))
    elif sided == "two_abs":
        p = (1 + (np.abs(null) >= np.abs(obs)[None]).sum(0)) / (P + 1)
    elif sided == "greater":
        p = (1 + (null >= obs[None]).sum(0)) / (P + 1)
    else:
        raise ValueError(sided)
    return np.where(np.isfinite(obs), p, np.nan)


# ============================================================================ spin test
def random_rotations(n, rng):
    """n Haar-uniform 3-D rotations (QR of a Gaussian matrix with sign correction; det = +1)."""
    Z = rng.standard_normal((n, 3, 3))
    Q, R = np.linalg.qr(Z)
    Q = Q * np.sign(np.diagonal(R, axis1=1, axis2=2))[:, None, :]
    neg = np.linalg.det(Q) < 0
    Q[neg, :, 0] *= -1
    return Q


def _vasa_assign(C):
    """Váša et al. 2018 greedy re-assignment: repeatedly take the original parcel whose nearest remaining rotated
    parcel is farthest, assign it that rotated parcel, remove both.  C[i, j] = dist(original i, rotated j)."""
    n = C.shape[0]
    perm = np.empty(n, dtype=np.int64)
    rem_i = np.ones(n, bool)
    rem_j = np.ones(n, bool)
    Cw = C.copy()
    for _ in range(n):
        Cm = np.where(rem_j[None, :], Cw, np.inf)
        nn = Cm.min(1)
        nn[~rem_i] = -np.inf
        i = int(np.argmax(nn))
        j = int(np.argmin(Cm[i]))
        perm[i] = j
        rem_i[i] = False
        rem_j[j] = False
    return perm


def spin_permutations(sphere, hemi, n, rng, method="vasa"):
    """Parcel-level spin permutations (Alexander-Bloch 2018 rotations; right hemisphere uses the left rotation
    reflected across x).  ``sphere``: N×3 parcel coordinates on each hemisphere's sphere (centred at the origin),
    ``hemi``: array of 'L'/'R' (or 0/1).  Returns int array (n, N): spun map = x[perm].

    method: 'vasa' (greedy, Váša 2018), 'hungarian' (optimal assignment), 'original' (nearest, not a permutation).
    """
    sphere = np.asarray(sphere, float)
    h = np.asarray(hemi)
    left = (h == "L") | (h == 0) if h.dtype.kind in "iub" else (h == "L")
    groups = [np.flatnonzero(left), np.flatnonzero(~left)]
    Rs = random_rotations(n, rng)
    Fx = np.diag([-1.0, 1.0, 1.0])
    out = np.empty((n, sphere.shape[0]), dtype=np.int64)
    for t in range(n):
        for g, ix in enumerate(groups):
            if ix.size == 0:
                continue
            R = Rs[t] if g == 0 else Fx @ Rs[t] @ Fx
            rot = sphere[ix] @ R.T
            C = cdist(sphere[ix], rot)
            if method == "vasa":
                p = _vasa_assign(C)
            elif method == "hungarian":
                p = linear_sum_assignment(C)[1]
            elif method == "original":
                p = C.argmin(1)
            else:
                raise ValueError(method)
            out[t, ix] = ix[p]
    return out


def sphere_centroids_from_vertex_labels(sphere_coords, vertex_labels, label_ids, radius=None):
    """Parcel centroids on a spherical surface: mean of the parcel's vertex coordinates, projected back onto the
    sphere (netneurotools 'average' convention).  Missing labels -> NaN rows."""
    X = np.asarray(sphere_coords, float)
    c0 = X.mean(0)
    r = np.linalg.norm(X - c0, axis=1).mean() if radius is None else radius
    out = np.full((len(label_ids), 3), np.nan)
    for a, lab in enumerate(label_ids):
        v = X[np.asarray(vertex_labels) == lab]
        if v.size:
            m = v.mean(0) - c0
            out[a] = m / np.linalg.norm(m) * r
    return out


# ============================================================================ variogram / Moran surrogates
def brainsmash_surrogates(x, D, n, rng, **kw):
    """BrainSMASH variogram-matched surrogates (Burt et al. 2020); seeded from ``rng`` (local RandomState)."""
    from brainsmash.mapgen.base import Base
    gen = Base(np.asarray(x, float), np.asarray(D, float), seed=int(rng.integers(2 ** 31 - 1)), **kw)
    return np.atleast_2d(gen(n=n))


def moran_basis(D):
    """Moran eigenvectors of the doubly centred inverse-distance weight matrix (non-null eigenvalues)."""
    W = np.where(D > 0, 1.0 / np.where(D > 0, D, 1.0), 0.0)
    n = len(D)
    H = np.eye(n) - 1.0 / n
    ev, V = np.linalg.eigh(H @ W @ H)
    keep = np.abs(ev) > 1e-8 * np.abs(ev).max()
    return V[:, keep]


def moran_surrogates(x, V, n, rng):
    """Moran spectral randomisation (sign-flip of eigenvector coefficients)."""
    m = x.mean()
    c = V.T @ (x - m)
    S = rng.choice([-1.0, 1.0], size=(n, c.size))
    return m + (S * c) @ V.T


def _spearman_rows(m, surr):
    rm = stats.rankdata(m)
    rs = stats.rankdata(surr, axis=1)
    rm = (rm - rm.mean()) / rm.std()
    rs = (rs - rs.mean(1, keepdims=True)) / rs.std(1, keepdims=True)
    return (rs * rm).mean(1)


def map_null_test(m, target, target_surrogates):
    """Two-sided Spearman test of map ``m`` vs ``target`` using surrogates of the target (rows).
    NaN entries of m are dropped (from target and surrogates alike).  Returns (rho, p)."""
    m = np.asarray(m, float)
    v = np.isfinite(m)
    rho = float(stats.spearmanr(m[v], np.asarray(target)[v])[0])
    null = _spearman_rows(m[v], np.asarray(target_surrogates)[:, v])
    p = (1 + np.sum(np.abs(null) >= abs(rho))) / (null.size + 1)
    return rho, float(p)


def spin_test(m, target, perms):
    """Spin test: surrogates of ``target`` = target[perm]."""
    return map_null_test(m, target, np.asarray(target)[perms])
