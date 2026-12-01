"""The keys of paths over edges (chains): one key for all the ways of writing a chain,
and the reversed key for the chain taken the other way round."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from acoustic_spaces.engine import edge_paths
from acoustic_spaces.engine.diffraction import EdgeDiffraction, find_edges
from acoustic_spaces.engine.model import TraceModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "validation"))

import edge_diffraction  # noqa: E402

#: The source and the listener of the w scene, 1 m above the roof's plane.
SOURCE, LISTENER = (-10.0, 0.0, 1.0), (15.0, 0.0, 1.0)


def _w_scene(tmp_path: Path, top: float, wall: bool = False):
    """The w scene (a roof 9 m long at z = 0 with its edges along y at x = 0 and x = 9,
    a thin screen at x = 10 with its top at ``top``), with a screen 5 m high at x = -11,
    behind the source, for ``wall``: its room and its model."""
    quads = edge_diffraction.barrier_quads(9.0) + edge_diffraction.screen_quads(10.0, top)
    if wall:
        quads += edge_diffraction.screen_quads(-11.0, 5.0)
    name = f"w_{top}_{'wall' if wall else 'open'}"
    room = edge_diffraction._room(tmp_path, name, quads, SOURCE, LISTENER)
    return room, TraceModel.from_room(room)


def _edge(edges, x: float, z: float) -> int:
    """The edge along y at ``x`` and height ``z``."""
    along = np.abs(edges.direction[:, 1]) > 0.999
    (index,) = np.flatnonzero(
        along & np.isclose(edges.start[:, 0], x) & np.isclose(edges.start[:, 2], z)
    )
    return int(index)


def _plane(model: TraceModel, axis: int, at: float) -> int:
    """The geometric plane where coordinate ``axis`` (0 for x, 1 for y, 2 for z) is
    ``at``."""
    normal = model.plane_normal[:, axis]
    there = (np.abs(normal) > 0.999) & np.isclose(model.plane_offset * normal, at)
    return int(model.geometric_plane[np.flatnonzero(there)[0]])


def _keys(model: TraceModel, edges, *chains) -> dict:
    """edge_paths.chain_keys of ``chains`` (each written s0, e1, s1, ..., en, sn, with
    each run a list of planes), all over the same number of edges."""
    n = (len(chains[0]) - 1) // 2
    m = max(1, *(len(run) for chain in chains for run in chain[::2]))
    planes = np.full((len(chains), n + 1, m), -1, dtype=np.int64)
    for i, chain in enumerate(chains):
        for j, run in enumerate(chain[::2]):
            planes[i, j, : len(run)] = run
    over = np.array([chain[1::2] for chain in chains], dtype=np.int64)
    return edge_paths.chain_keys(model, edges, over, planes)


def test_a_chain_taken_the_other_way_round_has_the_reversed_key(tmp_path: Path) -> None:
    """The key of each chain taken from the listener to the source is its key reversed
    (with its runs in canonical order again), with the planes left out at its edges, its
    type and whether it has a key reversed alike: for chains over one, two and three of
    the edges of the w scene with the wall behind the source (the roof's plane at right
    angles to the walls and to the sides, so that reflections off them commute), with up
    to three planes in each run, drawn at random among the scene's planes, those of the
    edges' faces included. Among them are runs that the canonical order turns round,
    planes of edges' faces left out on either side, chains with two such planes at one
    edge (no key) and keys found more than once."""
    _, model = _w_scene(tmp_path, 0.62, wall=True)
    edges = find_edges(model)
    rng = np.random.default_rng(3)
    seen = dict(turned=0, left_out=0, no_key=0, again=0)
    for n in (1, 2, 3):
        for m in (0, 1, 2, 3):
            over = rng.integers(0, len(edges), (1000, n))
            planes = rng.integers(-1, model.plane_count, (1000, n + 1, m))
            keys = edge_paths.chain_keys(model, edges, over, planes)
            back = edge_paths.chain_keys(model, edges, *edge_paths.reversed_chains(over, planes))
            reversed_keys = edge_paths.reversed_keys(model, keys)
            for name in ("edges", "planes", "face_plane", "tau", "ok"):
                np.testing.assert_array_equal(back[name], reversed_keys[name], err_msg=name)
            # Taken the other way round twice, a chain is itself.
            again = edge_paths.reversed_chains(*edge_paths.reversed_chains(over, planes))
            np.testing.assert_array_equal(again[0], over)
            np.testing.assert_array_equal(again[1], edge_paths._packed(planes))
            written = np.where(planes >= 0, model.geometric_plane[np.maximum(planes, 0)], -1)
            plain = (keys["face_plane"] < 0).all(axis=1)
            turned = (keys["planes"] != edge_paths._packed(written)).any(axis=(1, 2))
            seen["turned"] += int(np.sum(plain & turned))
            seen["left_out"] += int(np.sum(keys["ok"] & ~plain))
            seen["no_key"] += int(np.sum(~keys["ok"]))
            first, number = edge_paths.once(keys)
            seen["again"] += int(np.sum(keys["ok"])) - len(first)
            # Each chain with a key has the key of the first chain with it.
            tuples = edge_paths.key_tuples(keys)
            assert all(tuples[i] == tuples[first[j]] for i, j in enumerate(number) if j >= 0)
            assert np.all(number[keys["ok"]] >= 0) and np.all(number[~keys["ok"]] == -1)
    assert min(seen.values()) > 100, seen


def _found(room, model: TraceModel, source, listener) -> tuple[dict, dict]:
    """The keys of the chains the edge diffraction finds from ``source`` to
    ``listener``, whatever they carry: its paths over one edge (with a reflection before
    the edge, after it, both, or none) and over two edges."""
    diffraction = EdgeDiffraction(
        model,
        np.array(source),
        speed_of_sound=room.speed_of_sound(),
        air=np.zeros(8),
        mode="second_order",
        both_sides=True,
    )
    listener = np.array(listener)
    over_one = diffraction._combos(listener, 1.0)
    kind = over_one["kind"]
    # Kind 1 reflects before the edge, 2 after it, 3 both (plane, then plane2).
    planes = np.full((len(kind), 2, 1), -1, dtype=np.int64)
    planes[:, 0, 0] = np.where((kind == 1) | (kind == 3), over_one["plane"], -1)
    planes[:, 1, 0] = np.where(kind == 2, over_one["plane"], -1)
    planes[kind == 3, 1, 0] = over_one["plane2"][kind == 3]
    singles = edge_paths.chain_keys(model, diffraction.edges, over_one["edge"][:, None], planes)
    pairs = diffraction._edge_pairs()
    geometry = diffraction._pair_geometry(
        pairs[:, 0], pairs[:, 1], diffraction.source, listener, 1.0
    )
    pairs = pairs[geometry["ok"]]
    doubles = edge_paths.chain_keys(
        model, diffraction.edges, pairs, np.full((len(pairs), 3, 0), -1, dtype=np.int64)
    )
    return singles, doubles


@pytest.mark.parametrize("wall", [False, True], ids=["w", "wall"])
@pytest.mark.parametrize("top", [0.62, 0.7])
def test_the_source_and_the_listener_swapped_give_the_reversed_keys(
    tmp_path: Path, wall: bool, top: float
) -> None:
    """With the source and the listener swapped, the chains the edge diffraction finds
    (over one edge with a reflection before it, after it, both or none, and over two
    edges) have the reversed keys of those it finds the right way round, with their
    types reversed: in the w scene (a roof 9 m long, a thin screen 1 m past it with its
    top at 0.62 m or 0.7 m, the source and the listener 1 m above the roof's plane) and
    with a wall 5 m high behind the source."""
    room, model = _w_scene(tmp_path, top, wall)
    singles, doubles = _found(room, model, SOURCE, LISTENER)
    swapped = _found(room, model, LISTENER, SOURCE)
    keys = set(edge_paths.key_tuples(singles) + edge_paths.key_tuples(doubles))
    back = [edge_paths.reversed_keys(model, found) for found in swapped]
    assert keys == set(edge_paths.key_tuples(back[0]) + edge_paths.key_tuples(back[1]))
    for found, other in zip((singles, doubles), back, strict=True):
        assert sorted(map(tuple, found["tau"])) == sorted(map(tuple, other["tau"]))
    # Swapped, the chains are others: the same keys only reversed.
    swapped_keys = set(edge_paths.key_tuples(swapped[0]) + edge_paths.key_tuples(swapped[1]))
    assert keys != swapped_keys
    types = {tuple(tau) for found in (singles, doubles) for tau in found["tau"].tolist()}
    # Over one edge without a reflection and with one, and over two edges.
    assert {(1, 0, 0), (2, 0, 0, 0)} <= types and {(1, 1, 0), (1, 0, 1)} & types, types
    if wall:
        # Off the wall before the edge, after it, and both.
        assert {(1, 1, 0), (1, 0, 1), (1, 1, 1)} <= types, types


def test_an_edge_in_a_plane_next_to_it_has_one_key_whichever_side_the_plane_is_on(
    tmp_path: Path,
) -> None:
    """A chain with an edge next to the plane of one of its faces has the key of the
    chain without that plane, whichever side of the edge the plane was written on, also
    where it is brought next to the edge by swapping reflections off perpendicular
    planes; the face is that edge's column. In the w scene: the roof's edge at x = 0 with
    the roof's plane or the plane of its upright face, the screen's top with the
    screen's plane, the roof's two edges with the roof's plane between them. A chain with
    two such planes next to one edge has no key. The screen's top level with the roof
    lies in the roof's plane, where it has no face: it keeps the plane, on its side. Where
    the roof's front falls at 45 degrees, its two planes at the edge are not at right
    angles: written one after the other next to the edge, both are left out in turn (no
    key)."""
    _, model = _w_scene(tmp_path, 0.62)
    edges = find_edges(model)
    e0, f, e = _edge(edges, 0.0, 0.0), _edge(edges, 9.0, 0.0), _edge(edges, 10.0, 0.62)
    roof, front, screen = _plane(model, 2, 0.0), _plane(model, 0, 0.0), _plane(model, 0, 10.0)
    side = _plane(model, 1, -edge_diffraction.EXTENT)  # at right angles to the roof
    # Chains with one key each, that key, and the plane left out at the edges of each.
    cases = [
        ([[roof], e0, []], [[], e0, [roof]], [[], e0, []]),
        ([[front], e0, []], [[], e0, [front]]),
        ([[roof, side], e0, []], [[side, roof], e0, []], [[side], e0, [roof]]),
        ([[], e0, [roof, side]], [[], e0, [side, roof]], [[roof], e0, [side]]),
        ([[screen, front], e0, []], [[screen], e0, []]),
        ([[screen], e, []], [[], e, [screen]]),
        ([[], e0, [roof], f, []], [[], e0, [], f, []]),
    ]
    expected = [
        (((e0,), ((), ())), [roof, roof, -1]),
        (((e0,), ((), ())), [front, front]),
        (((e0,), ((side,), ())), [roof, roof, roof]),
        (((e0,), ((), (side,))), [roof, roof, roof]),
        (((e0,), ((screen,), ())), [front, -1]),
        (((e,), ((), ())), [screen, screen]),
        (((e0, f), ((), (), ())), [[roof, roof], [-1, -1]]),
    ]
    for chains, (key, left_out) in zip(cases, expected, strict=True):
        keys = _keys(model, edges, *chains)
        assert edge_paths.key_tuples(keys) == [key] * len(chains), chains
        np.testing.assert_array_equal(
            keys["face_plane"], np.reshape(left_out, (len(chains), -1)), err_msg=str(chains)
        )
        first, number = edge_paths.once(keys)
        np.testing.assert_array_equal(first, [0])
        np.testing.assert_array_equal(number, np.zeros(len(chains)))
    # A plane not at right angles to the upright face stands between it and the edge.
    keys = _keys(model, edges, [[front, screen], e0, []])
    assert edge_paths.key_tuples(keys) == [((e0,), ((front, screen), ()))]
    # Two reflections at the edge's own point: no key.
    keys = _keys(
        model,
        edges,
        [[roof], e0, [front]],
        [[roof], e0, [roof]],
        [[roof, front], e0, []],
        [[], e0, [front, roof]],
    )
    assert edge_paths.key_tuples(keys) == [None] * 4
    assert len(edge_paths.once(keys)[0]) == 0
    # The faces of the roof's edge at x = 0 at 135 degrees (the front falling at 45
    # degrees): the plane of one stands between the other and the edge until it is left
    # out, and then both are.
    quads = edge_diffraction.barrier_quads(9.0, edge_diffraction.EXTENT)
    model = TraceModel.from_room(edge_diffraction._room(tmp_path, "slope", quads, SOURCE, LISTENER))
    edges = find_edges(model)
    e0, roof = _edge(edges, 0.0, 0.0), _plane(model, 2, 0.0)
    (slope,) = set(model.geometric_plane[edges.plane[e0]].tolist()) - {roof}
    keys = _keys(model, edges, [[slope], e0, []], [[], e0, [slope]])
    assert edge_paths.key_tuples(keys) == [((e0,), ((), ()))] * 2
    keys = _keys(
        model, edges, [[slope, roof], e0, []], [[roof, slope], e0, []], [[], e0, [slope, roof]]
    )
    assert edge_paths.key_tuples(keys) == [None] * 3
    # The screen's top level with the roof.
    _, model = _w_scene(tmp_path, 0.0)
    edges = find_edges(model)
    e, roof = _edge(edges, 10.0, 0.0), _plane(model, 2, 0.0)
    keys = _keys(model, edges, [[roof], e, []], [[], e, [roof]])
    assert edge_paths.key_tuples(keys) == [((e,), ((roof,), ())), ((e,), ((), (roof,)))]
    np.testing.assert_array_equal(keys["face_plane"], [[-1], [-1]])
