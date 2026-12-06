"""The keys of paths over edges: each path over one edge or several in turn, with the
planes it reflects off before, between and after them, named once.

A path over edges (a chain) goes from the source over the edges e1, ..., en in turn to
the listener and reflects off the planes s0 before e1, s1 between e1 and e2, and so on
to sn after en, each run in the order the path meets its planes: (s0, e1, s1, ..., en,
sn). Its source side is the source's image in s0, its listener side the listener's
image in sn. Its key is the chain written one way for all the ways of writing it:

- The planes by their geometric planes (TraceModel.geometric_plane): the planes in one
  place give a point one image there.
- Reflections off perpendicular planes commute, and give one image in either order:
  each run is taken in the order the early stage takes a path's reflections in
  (:func:`~acoustic_spaces.engine.early._canonical`).
- An edge reflects off the plane of one of its faces at its own point. Where such a
  plane comes next to the edge in the run before or after it (or can be brought there
  by swapping reflections off perpendicular planes), the path is the chain without that
  plane, at the column of that edge that reflects off the face (in place of the incident
  wave). The key leaves the plane out, whichever side of the edge it was written on,
  before anything is decided about the chain's legs (which leg a point in a plane
  belongs to, ``_on_leg`` in the edge fade), so that the chain taken the other way
  round, from the listener to the source, has the reversed key. An edge with two or more
  such planes next to it would reflect twice at its own point, which no column does:
  that chain has no key. An edge that lies in a plane where it has no face (a screen's
  top level with a roof) keeps the plane.

The type of a chain is tau = (n; |s0|, ..., |sn|): its number of edges and the number of
planes of each run. Swapping the source and the listener reverses the key of every
chain, and with it the type.
"""

from __future__ import annotations

import itertools

import numpy as np

from acoustic_spaces.engine.early import _canonical, _perpendicular

#: Chains keyed at once (:func:`chain_keys`; each chain's key is its own).
_KEY_ROWS = 1 << 16
#: Rows checked against the first row of their hash at once (:func:`_distinct`).
_ROWS_CHECKED = 1 << 16


def chain_keys(model, edges, chain_edges, chain_planes) -> dict:
    """The keys of the chains over the edges ``chain_edges`` (N, n) of ``edges``
    (:class:`~acoustic_spaces.engine.diffraction.Edges`) in turn, reflecting off the
    planes ``chain_planes`` (N, n + 1, m) of ``model``: each run from the source on, in
    the order the path meets them, padded with -1 (as
    :meth:`~acoustic_spaces.engine.diffraction.EdgeDiffraction._chain_clear` takes
    them). Returns ``edges`` (N, n); ``planes`` (N, n + 1, m), each run's geometric
    planes without those of the edges' faces next to them, in canonical order, -1 after
    them; ``face_plane`` (N, n), the geometric plane left out next to each edge (the
    chain's column at that edge is the reflection off its face there), or -1 (also
    where two or more were); ``tau`` (N, n + 2); and ``ok`` (N,), whether the chain has
    a key (see the module notes: False where an edge has two or more planes of its faces
    next to it, all of them left out). At most :data:`_KEY_ROWS` chains are keyed at
    once."""
    chain_edges = np.asarray(chain_edges, dtype=np.int64)
    planes = np.asarray(chain_planes, dtype=np.int64)
    count, n = chain_edges.shape
    if count > _KEY_ROWS:
        parts = [
            chain_keys(model, edges, chain_edges[a : a + _KEY_ROWS], planes[a : a + _KEY_ROWS])
            for a in range(0, count, _KEY_ROWS)
        ]
        return {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}
    geometric = model.geometric_plane
    runs = _packed(np.where(planes >= 0, geometric[np.maximum(planes, 0)], -1))
    # (N, n, 2) the geometric planes of each edge's face 0 and face n.
    own = geometric[edges.plane[chain_edges]]
    face_plane = np.full((count, n), -1, dtype=np.int64)
    dropped = np.zeros((count, n), dtype=np.int64)
    while True:
        # The planes of each edge's faces next to it: at the end of the run before it and
        # at the start of the run after it. One in the run between two edges may be next
        # to both.
        drop = np.zeros(runs.shape, dtype=bool)
        for i in range(n):
            for run, last in ((i, True), (i + 1, False)):
                there = runs[:, run]
                face = (there >= 0) & ((there == own[:, i, :1]) | (there == own[:, i, 1:]))
                rows = np.flatnonzero(face.any(axis=1))  # the others have none to leave out
                if len(rows):
                    face[rows] &= _next_to(model, there[rows], last)
                drop[:, run] |= face
                dropped[:, i] += face.sum(axis=1)
                face_plane[:, i] = np.maximum(
                    face_plane[:, i], np.where(face, there, -1).max(axis=1, initial=-1)
                )
        if not drop.any():
            break
        # Leaving a plane out may bring another next to the edge.
        runs = _packed(np.where(drop, -1, runs))
    ok = np.all(dropped <= 1, axis=1)
    face_plane = np.where(dropped == 1, face_plane, -1)
    # A run of one plane or none is in canonical order as it is.
    for j in range(n + 1):
        rows = np.flatnonzero(np.sum(runs[:, j] >= 0, axis=1) > 1)
        runs[rows, j] = _canonical(model, runs[rows, j])
    return {
        "edges": chain_edges,
        "planes": runs,
        "face_plane": face_plane,
        "tau": np.column_stack([np.full(count, n), np.sum(runs >= 0, axis=2)]),
        "ok": ok,
    }


def other_orders(model, chain_planes) -> tuple[np.ndarray, np.ndarray]:
    """The chains off ``chain_planes`` (N, n + 1, m; see :func:`chain_keys`) in each other
    order of their reflections that gives them the same images: within each run, any
    two reflections off perpendicular planes may change places (as
    :func:`~acoustic_spaces.engine.early._canonical` takes them), in every run at once.
    All the orders of one chain have one key, but its path, the unfolded line that meets
    the planes one after the other, takes one of them: the others reflect off the
    planes where that line does not meet them. Returns ``index`` (V,), the chain each
    comes from, rising (a chain's orders in a fixed order), and ``planes`` (V, n + 1,
    m), each run's planes first, -1 after them; the chains' own orders are not among
    them."""
    planes = _packed(np.asarray(chain_planes, dtype=np.int64))
    count, runs, m = planes.shape
    index, out = np.arange(count), planes
    for j in range(runs):
        size = np.sum(out[:, j] >= 0, axis=1)
        indices, parts = [index], [out]
        for r in range(2, m + 1):
            rows = np.flatnonzero(size == r)
            if not len(rows):
                continue
            run = out[rows, j, :r]
            commute = {
                (a, b): _perpendicular(model, run[:, a], run[:, b])
                for a in range(r)
                for b in range(a + 1, r)
            }
            for order in itertools.permutations(range(r)):
                where = np.argsort(order)
                ok = np.ones(len(rows), dtype=bool)
                for (a, b), both in commute.items():
                    if where[a] > where[b]:
                        ok &= both
                if order == tuple(range(r)) or not ok.any():
                    continue
                other = out[rows[ok]].copy()
                other[:, j, :r] = run[ok][:, list(order)]
                indices.append(index[rows[ok]])
                parts.append(other)
        index, out = np.concatenate(indices), np.concatenate(parts)
    # The first `count` are the chains in their own orders.
    order = np.argsort(index[count:], kind="stable")
    return index[count:][order], out[count:][order]


def reversed_chains(chain_edges, chain_planes) -> tuple[np.ndarray, np.ndarray]:
    """The chains over ``chain_edges`` (N, n) off ``chain_planes`` (N, n + 1, m; see
    :func:`chain_keys`) taken the other way round, from the listener to the source: the
    edges in reverse order, the runs in reverse order, and each run's planes in reverse
    order, -1 after them."""
    chain_edges = np.asarray(chain_edges, dtype=np.int64)
    runs = np.asarray(chain_planes, dtype=np.int64)[:, ::-1]
    return chain_edges[:, ::-1].copy(), _backwards(runs)


def reversed_keys(model, keys: dict) -> dict:
    """The keys ``keys`` (from :func:`chain_keys`) of the chains taken the other way
    round: each key's chain reversed (:func:`reversed_chains`), its runs in canonical
    order again (a canonical run read backwards need not be canonical), with the planes
    left out at its edges, its type and whether it has a key reversed alike."""
    edges, runs = reversed_chains(keys["edges"], keys["planes"])
    runs = np.stack([_canonical(model, runs[:, j]) for j in range(runs.shape[1])], axis=1)
    tau = keys["tau"]
    return {
        "edges": edges,
        "planes": runs,
        "face_plane": keys["face_plane"][:, ::-1].copy(),
        "tau": np.column_stack([tau[:, 0], tau[:, :0:-1]]),
        "ok": keys["ok"].copy(),
    }


def once(keys: dict) -> tuple[np.ndarray, np.ndarray]:
    """The chains of ``keys`` (from :func:`chain_keys`) with a key, each key once: the
    index of the first chain with each key, in the order of those chains, and for each
    chain the number of its key there (-1 for a chain without one). The keys are
    compared as integers (indices of edges and planes, :func:`_distinct`)."""
    edges, planes = keys["edges"], keys["planes"]
    rows = np.empty((len(edges), edges.shape[1] + planes.shape[1] * planes.shape[2]), np.int32)
    rows[:, : edges.shape[1]] = edges
    rows[:, edges.shape[1] :] = planes.reshape(len(planes), -1)
    valid = np.flatnonzero(keys["ok"])
    number = np.full(len(rows), -1, dtype=np.int64)
    if not len(valid):
        return valid, number
    first, inverse = _distinct(rows[valid])
    order = np.argsort(first)
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(len(order))
    number[valid] = rank[inverse]
    return valid[first[order]], number


def find(keys: dict, among: dict) -> np.ndarray:
    """For each chain of ``keys`` (from :func:`chain_keys`), the first chain of ``among``
    (keys over as many edges) with its key, or -1, also for a chain without a key or
    where only chains of ``among`` without a key have it."""
    width = max(keys["planes"].shape[2], among["planes"].shape[2])

    def rows(found: dict) -> np.ndarray:
        planes = found["planes"]
        planes = np.pad(planes, ((0, 0), (0, 0), (0, width - planes.shape[2])), constant_values=-1)
        return np.column_stack([found["edges"], planes.reshape(len(planes), -1)])

    out = np.full(len(keys["edges"]), -1, dtype=np.int64)
    valid, asked = np.flatnonzero(among["ok"]), np.flatnonzero(keys["ok"])
    if not (len(valid) and len(asked)):
        return out
    both = np.concatenate([rows(among)[valid], rows(keys)[asked]])
    first, inverse = _distinct(both)
    at = first[inverse[len(valid) :]]
    out[asked] = np.where(at < len(valid), valid[np.minimum(at, len(valid) - 1)], -1)
    return out


def key_tuples(keys: dict) -> list:
    """Each key of ``keys`` (from :func:`chain_keys`) as a tuple, (the edges, the runs),
    each run a tuple of its planes; None for a chain without a key."""
    out = []
    for edges, runs, ok in zip(
        keys["edges"].tolist(), keys["planes"].tolist(), keys["ok"].tolist(), strict=True
    ):
        runs = tuple(tuple(p for p in run if p >= 0) for run in runs)
        out.append((tuple(edges), runs) if ok else None)
    return out


def _distinct(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For the rows ``rows`` (N, w) of integers, the index of the first of each distinct
    row (D,) and the number of each row's among them (N,): those np.unique(rows, axis=0,
    return_index=True, return_inverse=True) gives, the distinct rows in another order.
    Each row is hashed to one 64-bit integer, a sum of its values times odd numbers
    (:func:`_row_hash`), column by column, and the hashes are sorted; each row is then
    checked against the first of its hash, :data:`_ROWS_CHECKED` rows at a time, and
    where two distinct rows have one hash np.unique sorts the rows themselves."""
    if not len(rows):
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    hashed = np.zeros(len(rows), dtype=np.uint64)
    for column, factor in zip(rows.T, _row_hash(rows.shape[1]), strict=True):
        hashed += column.astype(np.uint64) * factor
    _, first, inverse = np.unique(hashed, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    for begin in range(0, len(rows), _ROWS_CHECKED):
        part = slice(begin, begin + _ROWS_CHECKED)
        if not np.array_equal(rows[first[inverse[part]]], rows[part]):
            _, first, inverse = np.unique(rows, axis=0, return_index=True, return_inverse=True)
            return first, inverse.reshape(-1)
    return first, inverse


def _row_hash(width: int) -> np.ndarray:
    """(width,) the odd 64-bit numbers :func:`_distinct` multiplies a row's values
    by, one for each column (its sums and products are modulo 2^64): drawn at random,
    always with seed 0. Only how often two distinct rows have one hash depends on them."""
    drawn = np.random.default_rng(0).integers(0, 1 << 63, width, dtype=np.uint64)
    return drawn * np.uint64(2) + np.uint64(1)


def _packed(runs: np.ndarray) -> np.ndarray:
    """``runs`` (..., m) with the planes of each run first, in their order, and -1
    after them."""
    return np.take_along_axis(runs, np.argsort(runs < 0, axis=-1, kind="stable"), -1)


def _backwards(runs: np.ndarray) -> np.ndarray:
    """``runs`` (..., m; -1 for no plane there) with the planes of each run from the last
    to the first, -1 after them: as a path's planes after its last edge mirror the
    listener in turn, and as the path taken the other way round meets them."""
    runs = _packed(np.asarray(runs, dtype=np.int64))
    at = np.sum(runs >= 0, axis=-1)[..., None] - 1 - np.arange(runs.shape[-1])
    return np.where(at >= 0, np.take_along_axis(runs, np.maximum(at, 0), axis=-1), -1)


def _next_to(model, run: np.ndarray, last: bool) -> np.ndarray:
    """(N, m) whether each plane of each run ``run`` (N, m; -1 for none) comes next to
    the edge after the run (``last``) or before it in one of the orders that swap
    reflections off perpendicular planes: it is perpendicular to every plane between it
    and that end of the run."""
    out = run >= 0
    m = run.shape[1]
    for a in range(m):
        for b in range(a + 1, m) if last else range(a):
            # Each pair of places for the runs with a plane at both, the others as they are.
            both = np.flatnonzero(out[:, a] & (run[:, b] >= 0))
            if len(both):
                out[both, a] = _perpendicular(model, run[both, a], run[both, b])
    return out
