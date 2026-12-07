"""The keys of paths over edges (chains): one key for all the ways of writing a chain,
and the reversed key for the chain taken the other way round. The edge fade's paths over
one edge, each in its own geometry: those the edge diffraction has too, as it has them,
and the jump of each wave across the boundary of its specular path. Its paths over two
edges, with planes before, between and after them: those the edge diffraction has, as it
has them, and those with planes as the edge diffraction's from an image, or in a scene
unfolded in the planes between. Its paths over two edges on the way of each path over
one, there or not, and over three on the way of each path over two; the bound of the
pressure a path over edges can carry, which every path the fade evaluates here is
checked against; and the pieces of the paths over edges in the bands that add in
energy: the fade's for a path are the edge diffraction's, and the edge diffraction keeps
the waves they go to with each path it evaluates (EdgeDiffraction.chains). The switch for
the paths over edges that count by their own boundaries (EarlyStage._edge_paths): it
reaches both modules from the settings, with the early stage's max_order; with it the
paths over two edges fade out past the ends of their edges and count alike in both
modules, the waves of the paths over edges count where their paths without the edge
are ones the early stage would follow (by its orders, outdoors with the ground's
bounces free, and in wind as in still air), on both sides of their boundaries, the
level past the end of a screen in a row steps little, a way over edges in a row with a
reflection between them is one as the others, a path over an edge past an end it
stands on is one wave with the path over the edge off that plane after it, and a path
over an edge past its end is not there where its reflection next to the edge, seen from
its point, leaves the face across an edge, but stays where the face ends at a room's
corner. With it the fade gives the paths over edges the edge diffraction leaves to it as
paths of their own: in the w scene each path is there once and is BTM's, whichever
module evaluates it, and the level steps little where a leg meets the screen's top, and
where a path off a wall and over a top that crosses the wall's end leaves the wall
there; the paths over two edges by a wall in line count alike in both modules; and the
fade nets nothing with the edge diffraction's paths. A path over edges has the same
waves and spectrum whichever module evaluates it, however many paths are taken with it,
and the fade's paths over two edges are the same whether the paths over one edge reflect
on one side of their edge or on both. The paths over three edges that carry the cuts of
the paths over two (their closure) are those whose third edge lies across the way near
the boundary where it cuts it, alike both ways round, changing only where one of their
own edges moves; their closure is the same in blocks as in one. In wind the paths over
edges that the floor fades out keep their legs and ask the parabolic equation for
nothing; those the solver for whole rows takes under the floor take the runs."""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from acoustic_spaces import Room, Scene
from acoustic_spaces.engine import diffraction, edge_fade, edge_paths
from acoustic_spaces.engine import early as early_stage
from acoustic_spaces.engine.clusters import Clusters
from acoustic_spaces.engine.coherent import reflection_phases, total_energy
from acoustic_spaces.engine.diffraction import (
    _EVALUATED,
    _IN_LINE,
    _LEFT_OUT,
    _NOT_THERE,
    CLOSURE_FLOOR_FADE,
    FLOOR_FADE,
    EdgeDiffraction,
    _clear,
    _face_in_place,
    _in_places,
    _mirrored,
    _screen_frames,
    _subset,
    band_frequencies,
    energy_floor,
    find_edges,
    floor_weights,
)
from acoustic_spaces.engine.edge_fade import EdgeFade
from acoustic_spaces.engine.model import TraceModel, source_weights
from acoustic_spaces.engine.simulate import early_paths, simulate

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "validation"))

import edge_diffraction  # noqa: E402

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"

#: The source and the listener of the w scene, 1 m above the roof's plane.
SOURCE, LISTENER = (-10.0, 0.0, 1.0), (15.0, 0.0, 1.0)
#: The wall 5 m high behind the source in the w scene.
_WALL_BEHIND = edge_diffraction.screen_quads(-11.0, 5.0)


@pytest.fixture(autouse=True)
def _check_bound(monkeypatch) -> None:
    """Every path over edges the fade evaluates is checked against its bound
    (EdgeFade._within_bound), and with edge_paths every one its terms' bound leaves out
    is evaluated as well and checked (EdgeFade._check_bound)."""
    monkeypatch.setattr(edge_fade, "_CHECK_BOUND", True)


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


#: An absorbing, scattering roof and wall; the other faces rigid.
ROOF = {"absorption": [0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.7, 0.8], "scattering": 0.15}
WALL = {"absorption": [0.3, 0.25, 0.2, 0.15, 0.1, 0.1, 0.1, 0.1], "scattering": 0.05}
#: A directive source, turned so that it sends differently along each way.
DIRECTIVITY = {"pattern": [0.9, 0.8, 0.7, 0.5, 0.37, 0.25, 0.25, 0.25]}
ORIENTATION = {"yaw": 25.0, "pitch": 35.0, "roll": 0.0}


def _grouped_room(folder: Path, name: str, groups: list, mode: str, source: dict, listener):
    """A room of the quads of ``groups`` (material, quads: "hard", "roof" or "wall") with
    the source ``source`` (its scene entry, but the name) and one listener at
    ``listener``; the early stage's image sources with the edge diffraction in ``mode``,
    in pressure up to 500 Hz."""
    lines, faces = [], []
    for material, quads in groups:
        faces.append(f"g {material}")
        for quad in quads:
            base = len(lines)
            lines += [f"v {x} {y} {z}" for x, y, z in quad]
            faces.append("f " + " ".join(str(base + i + 1) for i in range(4)))
    obj = folder / f"{name}.obj"
    obj.write_text("\n".join(lines + faces) + "\n")
    used = {material for material, _ in groups}
    scene = {
        "geometry": {"file": str(obj)},
        "materials": {
            "hard": {"absorption": [0.0] * 8, "scattering": 0.0},
            "roof": ROOF,
            "wall": WALL,
        },
        "default_material": "hard",
        "assignments": {group: group for group in ("roof", "wall") if group in used},
        "sources": [{"name": "s", **source}],
        "listeners": [{"name": "l", "position": list(map(float, listener))}],
        "simulation": {
            "early": {
                "diffraction": mode,
                "coherent_max_band_hz": 500,
                "method": "image_sources",
            },
            "late": {"rays": 1000, "batches": 1},
            "seed": 1,
        },
    }
    return Room.from_scene(Scene.model_validate(scene))


def _absorbing_room(
    folder: Path, mode: str, top: float | None, wall: bool, listener=LISTENER
) -> Room:
    """The w scene with an absorbing roof: the roof 9 m long, a thin screen at x = 10
    with its top at ``top`` (none for None) and, for ``wall``, an absorbing wall 5 m high
    at x = -11, behind the source; the directive source; the early stage's image sources
    with the edge diffraction in ``mode``, in pressure up to 500 Hz."""
    roof = edge_diffraction.barrier_quads(9.0)
    groups = [("roof", roof[:1]), ("hard", roof[1:])]
    if top is not None:
        groups.append(("hard", edge_diffraction.screen_quads(10.0, top)))
    if wall:
        groups.append(("wall", edge_diffraction.screen_quads(-11.0, 5.0)))
    source = {"position": list(SOURCE), "directivity": DIRECTIVITY, "orientation": ORIENTATION}
    name = f"absorbing_{mode}_{top}_{wall}_{listener[2]}"
    return _grouped_room(folder, name, groups, mode, source, listener)


def _captured(room: Room) -> dict:
    """What the simulation of ``room`` (one source, one listener) has as the edge fade's
    terms are asked for: the fade (``fade``), the specular paths (``paths``), the fade's
    paths over one edge (``singles``, EdgeFade._singles with all, the edge diffraction's
    too) at the listener (``listener``), the rows of the edge diffraction's paths over
    one edge that EdgeDiffraction._combos keeps (``combos``) and what
    EdgeDiffraction._single gives for them (``single``)."""
    got: dict = {}
    in_front, single, terms = EdgeDiffraction._in_front, EdgeDiffraction._single, EdgeFade.terms

    def keep_combos(self, listener, paths, c, tried=None):
        got["combos"] = c
        return in_front(self, listener, paths, c, tried)

    def keep_single(self, *args, **kwargs):
        got["single"] = single(self, *args, **kwargs)
        return got["single"]

    def keep_singles(self, listener, paths, max_delay_s, bent=None):
        got.update(fade=self, paths=paths, listener=np.asarray(listener, dtype=float))
        got["singles"] = self._singles(got["listener"], paths, max_delay_s, all=True)
        return terms(self, listener, paths, max_delay_s, bent)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(EdgeDiffraction, "_in_front", keep_combos)
        patch.setattr(EdgeDiffraction, "_single", keep_single)
        patch.setattr(EdgeFade, "terms", keep_singles)
        simulate(room, threads=1)
    return got


def _combo_keys(model: TraceModel, edges, c: dict) -> list:
    """The keys of the edge diffraction's paths over one edge ``c`` (rows of
    EdgeDiffraction._combos)."""
    kind = c["kind"]
    # Kind 1 reflects before the edge, 2 after it, 3 both (plane, then plane2).
    planes = np.full((len(kind), 2, 1), -1, dtype=np.int64)
    planes[:, 0, 0] = np.where((kind == 1) | (kind == 3), c["plane"], -1)
    planes[:, 1, 0] = np.where(kind == 2, c["plane"], -1)
    planes[kind == 3, 1, 0] = c["plane2"][kind == 3]
    return edge_paths.key_tuples(edge_paths.chain_keys(model, edges, c["edge"][:, None], planes))


def _chain_keys(chains: dict) -> list:
    """The keys of the fade's paths over one edge ``chains`` (EdgeFade._singles)."""
    count = len(chains["edge"])
    return edge_paths.key_tuples(dict(chains["key"], ok=np.ones(count, dtype=bool)))


@pytest.mark.parametrize("mode", ["direct", "first_order", "second_order"])
def test_the_fade_s_paths_over_one_edge_are_the_edge_diffraction_s(
    tmp_path: Path, mode: str
) -> None:
    """Of the paths over one edge the fade finds at the events of every candidate
    specular path, those of the kinds the edge diffraction has in the mode are there
    (EdgeDiffraction._chain_clear) where the edge diffraction keeps them (_combos), and
    have its waves bit for bit (_term_core on their own ways, with the early stage's
    amplitude): in the w scene with the screen's top at 0.62 m, an absorbing roof, an
    absorbing wall behind the source and a directive source turned askew. The edge
    diffraction's paths are all among the fade's here; with reflections in the mode,
    some reflect before the edge and some after it."""
    got = _captured(_absorbing_room(tmp_path, mode, 0.62, wall=True))
    fade, chains = got["fade"], got["singles"]["chains"]
    keys = _chain_keys(chains)
    tau = chains["key"]["tau"]
    theirs = set(_combo_keys(fade.model, fade.edges, got["combos"]))
    own = [fade.covered(int(before), int(after)) for before, after in tau[:, 1:]]
    there = {key for key, ok, mine in zip(keys, chains["exists"], own, strict=True) if ok and mine}
    assert theirs <= set(keys)
    # None the edge diffraction leaves out is there, and all it keeps are.
    assert there == theirs
    single = got["single"]
    terms = chains["terms"]
    at = {int(i): j for j, i in enumerate(terms["chain"])}
    index = {key: i for i, key in enumerate(keys)}
    in_line = set(single["in_line"].tolist())
    seen = set()
    for r, key in enumerate(_combo_keys(fade.model, fade.edges, single["c"])):
        if r in in_line:
            continue
        j = at[index[key]]
        np.testing.assert_array_equal(terms["waves"][j], single["waves"][r], err_msg=str(key))
        assert terms["distance"][j] == single["distance"][r]
        seen.add(tuple(tau[index[key]].tolist()))
    assert (1, 0, 0) in seen
    if mode != "direct":
        assert {(1, 1, 0), (1, 0, 1)} <= seen, seen


def test_a_path_over_a_low_screen_off_the_floor_after_it_counts_as_the_edge_diffraction_s(
    tmp_path: Path,
) -> None:
    """A floor with a screen 0.3 m high on it 20 m from the source, the source and the
    listener 2 m above the floor and 30 m apart (first_order): the path over the
    screen's top that reflects off the floor after it is on the dark side of its
    incident wave's boundary, and that wave's specular path, off the floor, is found;
    but it reflects before the screen, and is the incident wave of the path that
    reflects off the floor before the top (EdgeDiffraction._own_paths). The fade's path
    with that key drops it too, as the edge diffraction's does, so its terms count as
    the edge diffraction's: so do those of all the edge diffraction's paths over one
    edge there, with its waves, bit for bit."""
    floor = [[(-60.0, -300.0, 0.0), (60.0, -300.0, 0.0), (60.0, 300.0, 0.0), (-60.0, 300.0, 0.0)]]
    screen = [[(20.0, -300.0, 0.0), (20.0, 300.0, 0.0), (20.0, 300.0, 0.3), (20.0, -300.0, 0.3)]]
    room = _grouped_room(
        tmp_path,
        "floor",
        [("hard", floor + screen)],
        "first_order",
        {"position": [0.0, 0.0, 2.0]},
        (30.0, 0.0, 2.0),
    )
    got = _captured(room)
    fade, chains = got["fade"], got["singles"]["chains"]
    terms, single = chains["terms"], got["single"]
    keys = _chain_keys(chains)
    index = {key: i for i, key in enumerate(keys)}
    at = {int(i): j for j, i in enumerate(terms["chain"])}
    in_line = set(single["in_line"].tolist())
    theirs = _combo_keys(fade.model, fade.edges, single["c"])
    for r, key in enumerate(theirs):
        if r in in_line:
            continue
        j = at[index[key]]
        np.testing.assert_array_equal(terms["waves"][j], single["waves"][r], err_msg=str(key))
        np.testing.assert_array_equal(terms["counted"][j], single["counted"][r], err_msg=str(key))
    key = ((_edge(fade.edges, 20.0, 0.3),), ((), (_plane(fade.model, 2, 0.0),)))
    i = index[key]
    assert single["counted"][theirs.index(key)].all()
    assert terms["found"][at[i], 0] < 0
    arrays = {name: value for name, value in chains.items() if isinstance(value, np.ndarray)}
    lower = fade._lower_paths(got["listener"], got["paths"], _subset(arrays, np.array([i])))
    assert lower[0, 0] >= 0


def _jump(rooms: list, keys: list, planes, column: int) -> np.ndarray:
    """(B, M) the jump of the wave ``column`` of the fade's path over one edge with the
    key ``keys[i](model, edges)`` in ``rooms[i]`` across the boundary of its specular
    path P (off the geometric planes ``planes(model)``), relative to P, less 1: the
    wave's term on the dark side (in ``rooms[1]``) less its term on the lit side (in
    ``rooms[0]``), over P's pressure on the lit side (the square root of its energy,
    times its spectrum in the coherent bands, times exp(-j k d))."""
    waves, p = [], None
    for room, key in zip(rooms, keys, strict=True):
        got = _captured(room)
        fade, paths, chains = got["fade"], got["paths"], got["singles"]["chains"]
        model = fade.model
        (i,) = [i for i, k in enumerate(_chain_keys(chains)) if k == key(model, fade.edges)]
        (j,) = np.flatnonzero(chains["terms"]["chain"] == i)
        waves.append(chains["terms"]["waves"][j, column])
        # Lit where P is found, on the lit side only.
        assert chains["terms"]["lit"][j, column] == (p is None)
        asked = sorted(planes(model))
        rows = [
            r
            for r in range(len(paths))
            if paths.edge[r] < 0
            and paths.order[r] == len(asked)
            and sorted(model.geometric_plane[model.face_plane[paths.faces[r]]]) == asked
        ]
        if p is not None:
            assert rows == []
            break
        (r,) = rows
        wavenumber = fade.d.wavenumber
        phase = np.ones(wavenumber.shape, dtype=complex)
        phase[: fade.d.coherent] = paths.spectrum[r]
        delay = np.exp(-1j * wavenumber * paths.distance_m[r])
        p = np.sqrt(paths.energy[r])[:, None] * phase * delay
    return (waves[1] - waves[0]) / p - 1.0


@pytest.mark.parametrize(
    "case, mode", [("leg", "first_order"), ("face", "second_order"), ("wall", "direct")]
)
def test_a_wave_jumps_by_its_specular_path_across_its_boundary(
    tmp_path: Path, case: str, mode: str
) -> None:
    """Across the boundary of its specular path P, a wave of the fade's path over one
    edge jumps by P to 1e-3 (with what the faces keep of a reflection, the source's
    directivity along the way and the sizes' shares): its amplitude, the early stage's
    on its own points, is P's on P's points. With an absorbing roof and a directive
    source turned askew, 1e-6 m either side of the boundary: P off the roof, its leg
    after the roof across the screen's top at 0.6 m, and the path over the top from the
    source's image in the roof, its incident wave (leg); P off the roof, its reflection
    point across the roof's far edge as the listener 6 m past that edge comes down
    through 6/19 m, and the path over the edge, its wave off the roof (face); P off the
    absorbing wall behind the source and then the roof, its last leg across the screen's
    top at 17/27 m, and the path over the top from the source's image in both, its
    incident wave (wall), where in direct mode the early stage weakens P's second
    reflection for the roof's size. The reflection points of a path over an edge are
    where its rays from just off the edge meet the faces, a little off P's: the jumps
    are P to about 1e-4."""
    delta = 1e-6

    def roof(model):
        return [_plane(model, 2, 0.0)]

    def both(model):
        return [_plane(model, 0, -11.0), _plane(model, 2, 0.0)]

    def over_top(t, planes):
        def key(model, edges):
            # The planes before the edge in the key's order (edge_paths.chain_keys).
            runs = np.full((1, 2, 2), -1, dtype=np.int64)
            runs[0, 0, : len(planes(model))] = planes(model)
            over = np.array([[_edge(edges, 10.0, t)]])
            return edge_paths.key_tuples(edge_paths.chain_keys(model, edges, over, runs))[0]

        return key

    if case == "face":
        z = 6.0 / 19.0
        rooms = [
            _absorbing_room(tmp_path, mode, None, False, (15.0, 0.0, z + delta)),
            _absorbing_room(tmp_path, mode, None, False, (15.0, 0.0, z - delta)),
        ]
        keys = [lambda model, edges: ((_edge(edges, 9.0, 0.0),), ((), ()))] * 2
        jump = _jump(rooms, keys, roof, 1)
    else:
        wall = case == "wall"
        planes = both if wall else roof
        top = 17.0 / 27.0 if wall else 0.6
        tops = (top - delta, top + delta)
        rooms = [_absorbing_room(tmp_path, mode, t, wall) for t in tops]
        jump = _jump(rooms, [over_top(t, planes) for t in tops], planes, 0)
    assert np.abs(jump).max() < 1e-3


def _pairs_captured(room: Room) -> dict:
    """What the simulation of ``room`` (one source, one listener) has as the edge fade's
    terms are asked for: the fade (``fade``), the specular paths (``paths``), the
    candidate specular paths (``candidates``, EdgeFade._paths), the fade's paths over one
    edge (``singles``, EdgeFade._singles) and over two (``doubles``, EdgeFade._doubles),
    each with all (the edge diffraction's too), the listener and the longest delay they
    are found for (``listener``, ``max_delay_s``), and what EdgeDiffraction._pair_waves
    gives for the edge diffraction's own paths over two edges (``ed``, in
    EdgeDiffraction._double)."""
    got: dict = {"ed": []}
    pair_waves, double = EdgeDiffraction._pair_waves, EdgeDiffraction._double
    terms = EdgeFade.terms
    inside = []

    def keep_pair_waves(self, *args, **kwargs):
        out = pair_waves(self, *args, **kwargs)
        if inside and out is not None:
            got["ed"].append(out)
        return out

    def keep_double(self, *args, **kwargs):
        inside.append(True)
        try:
            return double(self, *args, **kwargs)
        finally:
            inside.pop()

    def keep_chains(self, listener, paths, max_delay_s, bent=None):
        at = np.asarray(listener, dtype=float)
        got.update(fade=self, paths=paths, candidates=self._paths(at, paths, max_delay_s))
        got.update(listener=at, max_delay_s=max_delay_s)
        got["singles"] = self._singles(at, paths, max_delay_s, all=True)
        got["doubles"] = self._doubles(at, paths, max_delay_s, got["singles"], all=True)
        return terms(self, listener, paths, max_delay_s, bent)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(EdgeDiffraction, "_pair_waves", keep_pair_waves)
        patch.setattr(EdgeDiffraction, "_double", keep_double)
        patch.setattr(EdgeFade, "terms", keep_chains)
        simulate(room, threads=1)
    return got


def _fade_pair(got: dict, key) -> tuple[int, np.ndarray]:
    """The chain among the fade's paths over two edges (``got``, from
    :func:`_pairs_captured`) with ``key`` (edge_paths.key_tuples), and its ways among
    their terms."""
    chains = got["doubles"]["chains"]
    count = len(chains["edges"])
    keys = edge_paths.key_tuples(dict(chains["key"], ok=np.ones(count, dtype=bool)))
    chain = keys.index(key)
    return chain, np.flatnonzero(chains["terms"]["chain"] == chain)


def _ed_pair(got: dict, e1: int, e2: int) -> tuple[dict, int]:
    """What EdgeDiffraction._pair_waves gives for the edge diffraction's path over the
    edges ``e1`` and ``e2`` (``got``, from :func:`_pairs_captured`), and its one way
    there."""
    (found,) = [
        (out, int(w)) for out in got["ed"] for w in np.flatnonzero(out["e1"] == e1)
        if out["e2"][w] == e2
    ]  # fmt: skip
    return found


def _same_pair(terms: dict, way: int, ed: dict, w: int) -> None:
    """The fade's path over two edges (way ``way`` of ``terms``) has the edge
    diffraction's waves (way ``w`` of ``ed``) bit for bit: each edge's waves, their angles
    from their boundaries and distance parameters, the length, and what all the terms
    share."""
    for name in ("first", "second", "common", "angle1", "angle2", "kl1", "kl2", "distance"):
        np.testing.assert_array_equal(terms[name][way], ed[name][w], err_msg=name)


def _each_ed_pair_is_the_fade_s(got: dict) -> set:
    """Each of the edge diffraction's paths over two edges (``got``, from
    :func:`_pairs_captured`) is among the fade's, with no planes, and has its waves
    (:func:`_same_pair`), way by way; the pairs of edges."""
    terms, pairs = got["doubles"]["chains"]["terms"], set()
    for out in got["ed"]:
        for w in range(len(out["e1"])):
            pair = (int(out["e1"][w]), int(out["e2"][w]))
            _, ways = _fade_pair(got, (pair, ((), (), ())))
            # A path's two ways along a screen, in their order.
            mine = np.flatnonzero(out["rows"] == out["rows"][w]).tolist().index(w)
            _same_pair(terms, ways[mine], out, w)
            pairs.add(pair)
    return pairs


def _events(got: dict, chain: int) -> set:
    """The pairs of events of candidate paths that give the fade's path over two edges
    ``chain`` (``got``, from :func:`_pairs_captured`)."""
    doubles = got["doubles"]
    return {tuple(at) for at in doubles["at"][doubles["number"] == chain].tolist()}


def _rigid_room(folder: Path, name: str, quads: list, source, listener) -> Room:
    """A room of rigid ``quads``; the early stage's image sources with the edge
    diffraction in second_order, in pressure up to 500 Hz."""
    return _grouped_room(
        folder, name, [("hard", quads)], "second_order", {"position": list(source)}, listener
    )


def test_the_fade_s_paths_over_two_edges_without_planes_are_the_edge_diffraction_s(
    tmp_path: Path,
) -> None:
    """In the w scene with the screen's top at 0.62 m (second_order), each of the edge
    diffraction's paths over two edges is among the fade's, which goes over two edges
    at two events of a candidate specular path, and has its waves bit for bit: over the
    roof's edge at x = 0 and the screen's top, D(E0, E), and over the roof's far edge
    and the top, D(F, E), among them. The fade has D(E0, E) from the direct sound's one
    leg and from the path off the roof (at its reflection, the roof's face in its place,
    and its leg after it). D(E0, E)'s terms off the roof at E0 (with the incident wave,
    the wave off face 0 and that off face n at the top) are +0.2265-0.0394j,
    -0.0135+0.0164j and -0.0155+0.0188j of the direct sound at 63 Hz (DESIGN.md section
    7, from the edge diffraction's probe)."""
    quads = edge_diffraction.barrier_quads(9.0) + edge_diffraction.screen_quads(10.0, 0.62)
    got = _pairs_captured(_rigid_room(tmp_path, "w", quads, SOURCE, LISTENER))
    fade = got["fade"]
    e0, f, e = (_edge(fade.edges, x, z) for x, z in ((0.0, 0.0), (9.0, 0.0), (10.0, 0.62)))
    assert {(e0, e), (f, e)} <= _each_ed_pair_is_the_fade_s(got)
    chain, (way,) = _fade_pair(got, ((e0, e), ((), (), ())))
    assert {(0, 0), (1, 2)} <= _events(got, chain)
    k = fade.d.wavenumber[0]
    distance = np.sqrt(np.sum(np.subtract(LISTENER, SOURCE) ** 2))
    direct = np.exp(-1j * k * distance) / (np.sqrt(4.0 * np.pi) * distance)
    waves = got["doubles"]["chains"]["terms"]["waves"]
    row = np.mean(waves[way, 1, :, 0] / direct, axis=1)
    expected = [0.2265 - 0.0394j, -0.0135 + 0.0164j, -0.0155 + 0.0188j]
    np.testing.assert_allclose(row, expected, rtol=0.0, atol=6e-5)


def _garden_scene(mode: str, x: float = -41.61) -> Scene:
    """The street example's car at x = ``x`` m (-41.61 m unless given) and the listener in
    the garden, the paths over edges in ``mode``."""
    scene = Scene.from_yaml(EXAMPLES / "street" / "scene.yaml")
    simulation = scene.simulation
    early = simulation.early.model_copy(update={"diffraction": mode})
    car = next(s for s in scene.sources if s.name == "car")
    car = car.model_copy(update={"position": (x, -2.0, 0.05), "trajectory": None})
    garden = [item for item in scene.listeners if item.name == "garden"]
    return scene.model_copy(
        update={
            "simulation": simulation.model_copy(update={"early": early}),
            "sources": [car.model_copy(update={"enabled": True})],
            "listeners": garden,
        }
    )


def test_the_path_over_the_facade_s_end_and_the_garden_wall_is_the_edge_diffraction_s() -> None:
    """The street example's car at x = -41.61 m, heard in the garden (second_order): at
    the path off the offices' façade, its reflection near the façade's end (edge 10, its
    face in the façade's place taking the reflection's) and its leg after it past the
    garden wall (edge 16) give the fade's path over the two edges, whose terms off that
    face at edge 10 are the edge diffraction's D(10, 16)'s row of that face, bit for bit;
    so are all the edge diffraction's paths over two edges there."""
    got = _pairs_captured(Room.from_scene(_garden_scene("second_order")))
    assert (10, 16) in _each_ed_pair_is_the_fade_s(got)
    chain, (way,) = _fade_pair(got, ((10, 16), ((), (), ())))
    assert (1, 2) in _events(got, chain)
    fade, doubles = got["fade"], got["doubles"]
    model = fade.model
    # The candidate path's planes (numbered as EdgeFade._table numbers the paths).
    planes = np.concatenate([go["planes"][:, :1] for k, go in got["candidates"] if k])
    first = sum(len(go["planes"]) for k, go in got["candidates"] if not k)
    (path,) = set(doubles["path"][(doubles["number"] == chain) & (doubles["at"][:, 0] == 1)])
    facade = model.geometric_plane[planes[path - first, 0]]
    (side,) = np.flatnonzero(model.geometric_plane[fade.edges.plane[10]] == facade)
    out, w = _ed_pair(got, 10, 16)
    ed = out["first"][w, 1 + side, None] * out["second"][w] * out["common"][w, None]
    np.testing.assert_array_equal(doubles["chains"]["terms"]["waves"][way, 1 + side], ed)


@pytest.mark.parametrize("end", [0.25, -0.25], ids=["over_it", "short_of_it"])
def test_a_path_over_two_tops_off_a_ceiling_is_the_path_over_them_unfolded(
    tmp_path: Path, end: float
) -> None:
    """A ceiling 1 m over two thin screens 2 m apart (tops at z = 0, x = -1 and 1), the
    source and the listener 3 m below the tops, 2 m before the first and past the
    second: the specular path off the ceiling is stopped by both screens, and at its two
    legs the fade goes over the two tops with the ceiling between them. That path (S,
    E6, [ceiling], E10, L) is the edge diffraction's path over the first top and the
    second mirrored in the ceiling's plane, in the scene with the second screen and the
    listener mirrored there and no ceiling, bit for bit (each edge's waves in its own
    frame), where it reflects at the ceiling's middle (x = 0), on the ceiling, which
    runs on to x = 0.25. Where the ceiling ends at x = -0.25, that path is not there."""
    height, z = 1.0, -3.0
    extent = edge_diffraction.EXTENT
    ceiling = [[(-extent, -extent, height), (-extent, extent, height), (end, extent, height),
                (end, -extent, height)]]  # fmt: skip
    screens = edge_diffraction.screen_quads(-1.0) + edge_diffraction.screen_quads(1.0)
    room = _rigid_room(tmp_path, "ceiling", ceiling + screens, (-3.0, 0.0, z), (3.0, 0.0, z))
    got = _pairs_captured(room)
    model, doubles = got["fade"].model, got["doubles"]
    e6, e10 = _edge(got["fade"].edges, -1.0, 0.0), _edge(got["fade"].edges, 1.0, 0.0)
    assert (e6, e10) == (6, 10)
    over = _plane(model, 2, height)
    off_ceiling = [model.geometric_plane[model.face_plane[f]].tolist() for f in got["paths"].faces]
    assert [over] not in off_ceiling
    chain, ways = _fade_pair(got, ((e6, e10), ((), (over,), ())))
    assert (0, 2) in _events(got, chain)
    if end < 0:
        assert not doubles["chains"]["exists"][chain] and len(ways) == 0
        return
    np.testing.assert_array_equal(
        doubles["chains"]["geometry"]["reflected"][chain, 1, 0], [0.0, 0.0, height]
    )
    mirrored = [[(1.0, -extent, 2 * height + extent), (1.0, extent, 2 * height + extent),
                 (1.0, extent, 2 * height), (1.0, -extent, 2 * height)]]  # fmt: skip
    quads = edge_diffraction.screen_quads(-1.0) + mirrored
    unfolded = _pairs_captured(
        _rigid_room(tmp_path, "unfolded", quads, (-3.0, 0.0, z), (3.0, 0.0, 2 * height - z))
    )
    edges = unfolded["fade"].edges
    out, w = _ed_pair(unfolded, _edge(edges, -1.0, 0.0), _edge(edges, 1.0, 2 * height))
    (way,) = ways
    _same_pair(doubles["chains"]["terms"], way, out, w)


@pytest.mark.parametrize("absorbing", [False, True], ids=["rigid", "absorbing"])
def test_a_path_over_two_edges_off_a_wall_before_them_is_the_path_from_the_source_s_image(
    tmp_path: Path, absorbing: bool
) -> None:
    """The w scene with the screen's top at 0.66 m and a wall 5 m high behind the source
    (x = -11, second_order): at the leg after the wall of the specular path off the wall
    the fade goes over the roof's edge at x = 0 and the screen's top, and that path (S,
    [wall], E0, E, L) is the edge diffraction's path over the two edges from the source
    mirrored in the wall, in the w scene without the wall, bit for bit, though the
    straight way from E0 to the source's image is through the wall. With an absorbing
    wall, what all its terms share also takes the wall's reflection: what the wall
    keeps, sqrt((1 - absorption) (1 - scattering)), and in the bands that add in
    pressure the phase of its reflection at the angle the path meets it at."""
    top = 0.66
    quads = edge_diffraction.barrier_quads(9.0) + edge_diffraction.screen_quads(10.0, top)
    groups = [("hard", quads), ("wall" if absorbing else "hard", _WALL_BEHIND)]
    source = {"position": list(SOURCE)}
    got = _pairs_captured(_grouped_room(tmp_path, "wall", groups, "second_order", source,
                                        LISTENER))  # fmt: skip
    fade, doubles = got["fade"], got["doubles"]
    model = fade.model
    e0, e = _edge(fade.edges, 0.0, 0.0), _edge(fade.edges, 10.0, top)
    chain, (way,) = _fade_pair(got, ((e0, e), ((_plane(model, 0, -11.0),), (), ())))
    assert (2, 2) in _events(got, chain)
    image = (-12.0, 0.0, 1.0)
    mirrored = _pairs_captured(_rigid_room(tmp_path, "image", quads, image, LISTENER))
    edges = mirrored["fade"].edges
    out, w = _ed_pair(mirrored, _edge(edges, 0.0, 0.0), _edge(edges, 10.0, top))
    terms = doubles["chains"]["terms"]
    if not absorbing:
        _same_pair(terms, way, out, w)
        return
    for name in ("first", "second", "angle1", "angle2", "kl1", "kl2", "distance"):
        np.testing.assert_array_equal(terms[name][way], out[name][w], err_msg=name)
    geometry = doubles["chains"]["geometry"]
    face, at = geometry["faces"][chain, 0, 0], geometry["reflected"][chain, 0, 0]
    leg = at - np.array(SOURCE)
    cosine = abs(leg[0]) / np.sqrt(np.sum(leg**2))
    kept = np.sqrt((1.0 - np.array(WALL["absorption"])) * (1.0 - WALL["scattering"]))
    phase = np.ones(out["common"][w].shape, dtype=complex)
    coherent = fade.d.coherent
    phase[:coherent] = reflection_phases(model, np.array([face]), np.array([cosine]), coherent)[0]
    expected = out["common"][w] * kept[:, None] * phase
    np.testing.assert_allclose(terms["common"][way], expected, rtol=1e-12, atol=0.0)


def _keys_of(chains: dict) -> list:
    """The keys (edge_paths.key_tuples) of the fade's chains ``chains`` (of
    EdgeFade._singles, _doubles or _triples), all with one."""
    count = len(chains["key"]["edges"])
    return edge_paths.key_tuples(dict(chains["key"], ok=np.ones(count, dtype=bool)))


@pytest.mark.parametrize(
    "top, wall, there",
    [(0.66, True, True), (0.668, True, False), (0.052, False, False), (0.0535, False, True)],
    ids=["wall_before_the_cut", "wall_past_the_cut", "roof_off_its_face", "roof_on_its_face"],
)
def test_the_paths_over_two_edges_on_the_way_of_a_path_over_one_are_there_on_both_sides(
    tmp_path: Path, top: float, wall: bool, there: bool
) -> None:
    """The fade goes over a second edge on each leg and at each reflection of each of its
    paths over one edge, whether that is there or not (EdgeFade._on_own_way). In the w
    scene with a wall 5 m high behind the source, the path over the roof's edge at x = 0
    off the wall, (S, [wall], E0, L), is cut by the screen's top at 2/3 m (there with
    the top at 0.66 m, not at 0.668 m); on its leg after E0 the fade goes over the top
    too, (S, [wall], E0, E, L), there on both sides of the cut. In the w scene the path
    over the screen's top off the roof, (S, [roof], E, L), reflects off the roof past its
    far edge F with the top below 0.0526 m (not there at 0.052 m, there at 0.0535 m); at
    that reflection the fade goes over F, the roof's face in the reflection's place,
    (S, F, E, L), there on both sides."""
    quads = edge_diffraction.barrier_quads(9.0) + edge_diffraction.screen_quads(10.0, top)
    if wall:
        quads += _WALL_BEHIND
    got = _pairs_captured(_rigid_room(tmp_path, "w", quads, SOURCE, LISTENER))
    fade, singles, doubles = got["fade"], got["singles"]["chains"], got["doubles"]
    e0, f, e = (_edge(fade.edges, x, z) for x, z in ((0.0, 0.0), (9.0, 0.0), (10.0, top)))
    if wall:
        plane = _plane(fade.model, 0, -11.0)
        single = _keys_of(singles).index(((e0,), ((plane,), ())))
        double = _keys_of(doubles["chains"]).index(((e0, e), ((plane,), (), ())))
    else:
        plane = _plane(fade.model, 2, 0.0)
        single = _keys_of(singles).index(((e,), ((plane,), ())))
        double = _keys_of(doubles["chains"]).index(((f, e), ((), (), ())))
    assert singles["exists"][single] == there
    assert double in doubles["number"][doubles["single"] == single]
    assert doubles["chains"]["exists"][double]


def test_the_paths_over_three_edges_are_found_on_the_way_of_each_path_over_two(
    tmp_path: Path,
) -> None:
    """In the w scene with the screen's top at 1/6 m, with the switch on
    (EarlyStage._edge_paths, under which alone the fade looks for paths over three
    edges), where the leg from the roof's far edge F to the listener is cut by the top,
    the fade's path over the roof's two edges and the top, (S, E0, F, E, L), is found on
    the way of each of the paths over two of them (EdgeFade._triples): D(E0, F) with E on
    its last leg, D(F, E) with E0 on its first and D(E0, E) with F on its middle leg.
    Every key is found once, and none has a plane of an edge's faces next to that
    edge."""
    top = 1.0 / 6.0
    quads = edge_diffraction.barrier_quads(9.0) + edge_diffraction.screen_quads(10.0, top)
    room = _rigid_room(tmp_path, "w", quads, SOURCE, LISTENER)
    room.scene.simulation.early._edge_paths = True
    got = _pairs_captured(room)
    fade, doubles = got["fade"], got["doubles"]
    triples = fade._triples(got["listener"], doubles, got["max_delay_s"])
    e0, f, e = (_edge(fade.edges, x, z) for x, z in ((0.0, 0.0), (9.0, 0.0), (10.0, top)))
    keys = _keys_of(triples["chains"])
    assert len(set(keys)) == len(keys)
    chain = keys.index(((e0, f, e), ((), (), (), ())))
    over_two = _keys_of(doubles["chains"])
    parents = {over_two[i] for i in triples["double"][triples["number"] == chain]}
    none = ((), (), ())
    assert parents == {((e0, f), none), ((f, e), none), ((e0, e), none)}
    check = edge_paths.chain_keys(
        fade.model, fade.edges, triples["chains"]["edges"], triples["chains"]["planes"]
    )
    assert (check["face_plane"] < 0).all() and check["ok"].all()


def _closure_asked(folder: Path, top: float, swapped: bool) -> tuple:
    """The fade and what EdgeFade._closure is asked at the listener (the listener, the
    fade's paths over one edge and over two, the longest delay) in the w scene with the
    screen's top at ``top`` (second_order, image sources, pressure up to 500 Hz), with
    the switch on (EarlyStage._edge_paths) and the source and the listener swapped for
    ``swapped``. The fade seeks every path over two edges (:func:`_cone_leaves_none_out`),
    so the closure is asked about the paths over three edges on each of them: the tests
    that take this are about what the closure does with what it is asked."""
    quads = edge_diffraction.barrier_quads(9.0) + edge_diffraction.screen_quads(10.0, top)
    ends = (LISTENER, SOURCE) if swapped else (SOURCE, LISTENER)
    early = {"diffraction": "second_order", "method": "image_sources", "coherent_max_band_hz": 500}
    name = f"w_{top}_{'swapped' if swapped else 'forward'}"
    room = edge_diffraction._room(folder, name, quads, *ends, {"early": early})
    room.scene.simulation.early._edge_paths = True
    asked = []
    closure = EdgeFade._closure

    def keep(self, *args):
        asked.append((self, args))
        return closure(self, *args)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(edge_fade, "_CHECK_BOUND", True)
        patch.setattr(EdgeFade, "_closure", keep)
        _cone_leaves_none_out(patch)
        early_paths(room, threads=1)
    return asked[-1]


@pytest.fixture(scope="module")
def closure_asked(tmp_path_factory) -> dict:
    """What :func:`_closure_asked` gives with the screen's top at 1/6 m and 0.62 m the
    right way round, and at 1/6 m with the source and the listener swapped, by (top,
    swapped)."""
    folder = tmp_path_factory.mktemp("closure")
    cases = ((1.0 / 6.0, False), (1.0 / 6.0, True), (0.62, False))
    return {case: _closure_asked(folder, *case) for case in cases}


def _carries(fade: EdgeFade, listener, x: int, way: tuple, a, b, found=True, plane=None):
    """Whether the way over the further edge ``x`` on the middle leg of a path over the two
    edges ``way`` (before x, after x) carries a cut (EdgeFade._carries), with the path's
    points ``a`` before x and ``b`` after it, ``found`` or not; at its reflection off
    ``plane``, x taking that reflection's place, where given."""
    over_two = {
        "geometry": {
            "found": np.array([found]),
            "p1": np.array([a], dtype=float),
            "p2": np.array([b], dtype=float),
        }
    }
    pairs = {
        "chain": np.array([0]),
        "edges": np.array([[way[0], x, way[1]]]),
        "run": np.array([1]),
        "own": np.array([[-1 if plane is None else plane]], dtype=np.int64),
        "low": np.array([0]),
        "cut": np.array([0 if plane is None else 1]),
    }
    return bool(fade._carries(listener, over_two, pairs)[0])


@pytest.mark.parametrize(
    "x, a, b, found, there",
    [
        ("top", (0.0, 0.0, 0.0), (20.0, 0.0, 1.2), True, True),
        ("top", (0.0, 0.0, 0.0), (20.0, 0.0, 1.2), False, False),
        ("top", (0.0, 0.0, 0.0), (5.0, 0.0, 1.0), True, False),
        ("top", (-1000.0, 0.0, 0.62), (1000.0, 0.0, 0.0), True, True),
        ("top", (-1000.0, 0.0, 0.62), (1000.0, 0.0, 500.0), True, False),
        ("top", (0.0, 305.0, 0.0), (20.0, 305.0, 1.2), True, True),
        ("top", (0.0, 320.0, 0.0), (20.0, 320.0, 1.2), True, False),
        ("roof", (-5.0, 0.0, 0.01), (5.0, 0.0, 0.01), True, True),
        ("roof", (-5.0, 0.0, 0.0), (5.0, 0.0, 0.0), True, False),
        ("roof", (1.0, 0.0, -1.0), (5.0, 0.0, 0.5), True, False),
        ("top", (10.0, 0.0, 0.62), (20.0, 0.0, 1.2), True, False),
        ("top", (10.0, 0.0, 0.6), (20.0, 0.0, 1.2), True, True),
    ],
    ids=[
        "near_its_boundary",
        "lower_path_not_found",
        "behind_the_edge",
        "far_but_near_its_boundary",
        "far_from_its_boundary",
        "past_its_end_within_the_fade_s_reach",
        "past_its_end_beyond_the_fade_s_reach",
        "just_over_the_roof",
        "in_line_with_the_roof",
        "inside_the_roof",
        "on_its_line",
        "2_cm_off_its_line",
    ],
)
def test_a_way_over_a_third_edge_carries_a_cut_near_the_boundary_where_that_edge_cuts_it(
    closure_asked: dict, x: str, a, b, found: bool, there: bool
) -> None:
    """In the w scene with the screen's top at 0.62 m, a way over a third edge x on the
    middle leg of a path over two edges D (x the top and D over the roof's near edge E0 and
    far edge F, or x E0 and D over F and the top) carries D's cut (EdgeFade._carries) only
    where D is found, and x lies across D's way near the boundary where it cuts it: D's
    points before and after x in x's open side, off x's line (farther from it than the
    tolerance), not both in the plane of one of x's faces;
    the point where the shortest way between them touches x's line on x or past its end
    within its fade's reach; the point after x across x from the one before; and the wave
    within its transition zone at the lowest wave number (|F(X)| under
    edge_fade._CARRIER_NEAR). A way 2 cm under the top carries it, and so does one that runs
    from the top's height 1 km away to the ground 1 km on; one that passes 500 m over the
    top 1 km on is out of the transition zone, and one 5 m past the top's end is within the
    reach of its fade, 20 m past it not. A way from a point on the top's line carries none,
    and from 2 cm under it to the same point after it does. Taken the other way round (the
    source and the listener swapped), each way carries the cut alike."""
    fade, (listener, *_) = closure_asked[(0.62, False)]
    edges = fade.edges
    e0, f, e = (_edge(edges, *at) for at in ((0.0, 0.0), (9.0, 0.0), (10.0, 0.62)))
    further, way = {"top": (e, (e0, f)), "roof": (e0, (f, e))}[x]
    assert _carries(fade, listener, further, way, a, b, found) == there
    assert _carries(fade, listener, further, way[::-1], b, a, found) == there


def test_a_way_carries_a_cut_out_of_the_transition_zone_only_with_a_wider_zone(
    closure_asked: dict, monkeypatch
) -> None:
    """In the w scene with the screen's top at 0.62 m, a way over the top on the middle
    leg of the path over the roof's two edges that passes 500 m over the top 1 km on is
    out of the top's transition zone at the lowest wave number, and carries no cut
    (EdgeFade._carries); with edge_fade._CARRIER_NEAR past 1 (any |F(X)|) it carries
    one. A way that ends behind the top (more than 90 degrees from its boundary) or 20 m
    past the top's end carries none either way; with edge_fade._CARRIER_NEAR 0 none
    carries one."""
    fade, (listener, *_) = closure_asked[(0.62, False)]
    edges = fade.edges
    e0, f, e = (_edge(edges, *at) for at in ((0.0, 0.0), (9.0, 0.0), (10.0, 0.62)))
    ways = {
        "far": ((-1000.0, 0.0, 0.62), (1000.0, 0.0, 500.0)),
        "behind": ((0.0, 0.0, 0.0), (5.0, 0.0, 1.0)),
        "past": ((0.0, 320.0, 0.0), (20.0, 320.0, 1.2)),
        "near": ((0.0, 0.0, 0.0), (20.0, 0.0, 1.2)),
    }

    def carried() -> dict:
        return {name: _carries(fade, listener, e, (e0, f), *ends) for name, ends in ways.items()}

    assert carried() == {"far": False, "behind": False, "past": False, "near": True}
    monkeypatch.setattr(edge_fade, "_CARRIER_NEAR", 1.01)
    assert carried() == {"far": True, "behind": False, "past": False, "near": True}
    monkeypatch.setattr(edge_fade, "_CARRIER_NEAR", 0.0)
    assert not any(carried().values())


@pytest.mark.parametrize("a_x", [5.0, 15.0], ids=["face_0_side", "face_n_side"])
def test_a_reflection_off_a_thin_screen_carries_a_cut_on_either_side(
    closure_asked: dict, a_x: float
) -> None:
    """In the w scene with the screen's top at 0.62 m, a path over two edges that reflects
    off the thin screen from 1 m to 0.24 m, 5 m from it on either side, meets the screen
    at its top's height, on the boundary of that reflection: the top, a third edge at
    the reflection's place, carries the cut (EdgeFade._carries) on either side. Both of
    the top's faces lie in the screen's plane, and the reflection off the face on the
    side the path comes from is the wave whose boundary it is."""
    fade, (listener, *_) = closure_asked[(0.62, False)]
    edges = fade.edges
    e0, f, e = (_edge(edges, *at) for at in ((0.0, 0.0), (9.0, 0.0), (10.0, 0.62)))
    plane = int(edges.plane[e, 0])
    assert fade._geometric(edges.plane[e][None, :])[0].tolist() == [plane, plane]
    a, b = (a_x, 0.0, 1.0), (a_x, 0.0, 0.24)
    assert _carries(fade, listener, e, (e0, f), a, b, plane=plane)
    assert _carries(fade, listener, e, (f, e0), b, a, plane=plane)


@pytest.mark.parametrize(
    "b, face", [((5.0, 0.0, 5.05), "top"), ((-5.0, 0.0, -5.05), "front")], ids=["top", "front"]
)
def test_a_reflection_at_a_block_s_edge_carries_a_cut_of_the_face_in_its_plane(
    closure_asked: dict, b, face: str
) -> None:
    """In the w scene with the screen's top at 0.62 m, the roof's near edge E0 (its top
    face at z = 0 and its front face at x = 0) taking the place of a reflection of a path
    over two edges, from (-1, 0, 1) to a point near the boundary of the reflection off
    one of E0's faces (the top's at (5, 0, 5.05), the front's at (-5, 0, -5.05)): the way
    carries the cut (EdgeFade._carries) where the reflection it takes the place of is off
    that face's plane, and not where it is off the other face's, either way round. The
    wave whose boundary E0 carries is the reflection off its face in the reflection's
    plane."""
    fade, (listener, *_) = closure_asked[(0.62, False)]
    edges = fade.edges
    e0, f, e = (_edge(edges, *at) for at in ((0.0, 0.0), (9.0, 0.0), (10.0, 0.62)))
    planes = edges.plane[e0].tolist()
    normals = np.abs(fade.model.plane_normal[planes])
    by_face = {"top": planes[int(np.argmax(normals[:, 2]))]}
    by_face["front"] = planes[int(np.argmax(normals[:, 0]))]
    a = (-1.0, 0.0, 1.0)
    for name, plane in by_face.items():
        assert _carries(fade, listener, e0, (f, e), a, b, plane=plane) == (name == face)
        assert _carries(fade, listener, e0, (e, f), b, a, plane=plane) == (name == face)


def test_an_edge_in_line_with_a_way_has_both_its_ends_in_the_plane_of_one_of_its_faces(
    closure_asked: dict,
) -> None:
    """In the w scene, the roof's near edge E0 (the roof's top face at z = 0 and its front
    face at x = 0) is in line with a way (edge_fade._in_line_with) whose ends both lie in
    the plane of the top, on the face or past the edge, or both in the plane of the
    front, within the tolerance; not with one end in each, nor with one end a millimetre
    out of the plane."""
    fade, _ = closure_asked[(0.62, False)]
    e0 = _edge(fade.edges, 0.0, 0.0)
    tolerance = fade.tolerance
    ways = [
        (((-5.0, 0.0, 0.0), (5.0, 3.0, 0.0)), True),
        (((-5.0, 0.0, 0.5 * tolerance), (-1.0, 2.0, 0.0)), True),
        (((0.0, 0.0, 5.0), (0.0, -3.0, 1.0)), True),
        (((-5.0, 0.0, 0.0), (0.0, 0.0, 5.0)), False),
        (((-5.0, 0.0, 1e-3), (5.0, 0.0, 0.0)), False),
    ]
    a = np.array([way[0] for way, _ in ways])
    b = np.array([way[1] for way, _ in ways])
    x = np.full(len(ways), e0)
    there = [inline for _, inline in ways]
    got = edge_fade._in_line_with(fade.model, fade.edges, x, a, b, tolerance)
    assert got.tolist() == there
    assert edge_fade._in_line_with(fade.model, fade.edges, x, b, a, tolerance).tolist() == there


def _carrying_ways(fade: EdgeFade, asked: tuple, swapped: bool) -> tuple[set, set]:
    """The ways over a third edge of the paths over two edges the closure is asked about
    (``asked``, from :func:`_closure_asked`; EdgeFade._on_own_way), each as the key of
    its path over two edges (reversed for ``swapped``) and its third edge: all of them,
    and those that carry a cut (EdgeFade._carries)."""
    listener, _, doubles, max_delay_s = asked
    over_two = doubles["chains"]
    chain, planes = edge_fade._own_ways(over_two)
    parts = fade._on_own_way(over_two["edges"][chain], planes, listener, max_delay_s, places=True)
    ways = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
    ways["chain"] = chain[ways["chain"]]
    carries = fade._carries(listener, over_two, ways)
    keys = {name: over_two["key"][name][ways["chain"]] for name in ("edges", "planes", "tau")}
    keys.update(ok=np.ones(len(ways["chain"]), dtype=bool))
    keys["face_plane"] = np.full(keys["edges"].shape, -1)
    if swapped:
        keys = edge_paths.reversed_keys(fade.model, keys)
    x = ways["edges"][np.arange(len(ways["chain"])), ways["run"]].tolist()
    every = list(zip(edge_paths.key_tuples(keys), x, strict=True))
    return set(every), {way for way, there in zip(every, carries, strict=True) if there}


def test_the_ways_over_a_further_edge_are_theirs_whatever_ways_are_tested_with_them(
    closure_asked: dict, monkeypatch
) -> None:
    """EdgeFade._on_own_way tests each pair of a way and a further edge on its own (the
    cheaper tests first, each next one only for the pairs the ones before keep): in the
    w scene with the screen's top at 1/6 m and at 0.62 m, its ways with 7 paths a block
    (edge_fade._BLOCK) are those with all of them in one, in the same order."""
    for case in ((1.0 / 6.0, False), (0.62, False)):
        fade, (listener, _, doubles, max_delay_s) = closure_asked[case]
        over_two = doubles["chains"]
        chain, planes = edge_fade._own_ways(over_two)
        asked = (over_two["edges"][chain], planes, listener, max_delay_s)
        whole = fade._on_own_way(*asked, places=True)
        with monkeypatch.context() as patch:
            patch.setattr(edge_fade, "_BLOCK", 7 * len(fade.edges))
            blocks = fade._on_own_way(*asked, places=True)
        assert len(blocks) > len(whole)
        for key in whole[0]:
            np.testing.assert_array_equal(
                np.concatenate([part[key] for part in blocks]),
                np.concatenate([part[key] for part in whole]),
                err_msg=key,
            )


def test_with_edge_paths_a_way_carries_a_cut_alike_with_the_source_and_the_listener_swapped(
    closure_asked: dict,
) -> None:
    """In the w scene with the screen's top at 1/6 m, with the switch on
    (EarlyStage._edge_paths), each way over a third edge of a path over two edges that
    both the closure the right way round and the one with the source and the listener
    swapped go over (EdgeFade._on_own_way) carries a cut (EdgeFade._carries) either both
    ways round or neither: the paths over two edges by their keys, reversed, and the
    third edge."""
    forward = _carrying_ways(*closure_asked[(1.0 / 6.0, False)], False)
    swapped = _carrying_ways(*closure_asked[(1.0 / 6.0, True)], True)
    both = forward[0] & swapped[0]
    assert len(both) > 1000
    assert forward[1] & both == swapped[1] & both
    assert len(forward[1] & both) > 100


def test_with_edge_paths_the_paths_over_three_edges_found_one_way_round_only_give_nothing(
    closure_asked: dict, monkeypatch
) -> None:
    """In the w scene with the screen's top at 1/6 m, with the switch on
    (EarlyStage._edge_paths), the paths over three edges that carry a cut
    (EdgeFade._triples) are not all found both ways round (the source and the listener
    swapped, by their keys, reversed: 6631 the right way round, 6613 the other, 6611 of
    them both): each is a way of a path over two edges found, and those differ. The
    ones found one way round only give the closure (EdgeFade._closure) nothing: kept to
    those found both ways round, it has the same rows, in the same order, with the same
    edges and orders; their lengths, energies and spectra agree to round-off."""
    keys = []
    for swapped in (False, True):
        fade, (listener, _, doubles, max_delay_s) = closure_asked[(1.0 / 6.0, swapped)]
        chains = fade._triples(listener, doubles, max_delay_s)["chains"]
        key = dict(chains["key"], ok=np.ones(len(chains["edges"]), dtype=bool))
        key["face_plane"] = np.full(key["edges"].shape, -1)
        if swapped:
            key = edge_paths.reversed_keys(fade.model, key)
        keys.append(set(edge_paths.key_tuples(key)))
    both = keys[0] & keys[1]
    assert len(both) > 6000 and keys[0] - both and keys[1] - both
    fade, asked = closure_asked[(1.0 / 6.0, False)]
    every = fade._closure(*asked)
    found = EdgeFade._triples

    def found_both_ways(self, *args):
        triples = found(self, *args)
        chains = triples["chains"]
        key = dict(chains["key"], ok=np.ones(len(chains["edges"]), dtype=bool))
        keep = np.array([key in both for key in edge_paths.key_tuples(key)])
        assert 0 < keep.sum() < len(keep)
        triples["chains"] = {
            name: {k: v[keep] for k, v in value.items()} if isinstance(value, dict) else value[keep]
            for name, value in chains.items()
        }
        return triples

    monkeypatch.setattr(EdgeFade, "_triples", found_both_ways)
    kept = fade._closure(*asked)
    for key in ("edge", "order"):
        np.testing.assert_array_equal(kept[key], every[key], err_msg=key)
    for key in ("distance", "energy", "spectrum"):
        scale = np.max(np.abs(every[key]))
        np.testing.assert_allclose(
            kept[key], every[key], rtol=1e-6, atol=1e-12 * scale, err_msg=key
        )


def test_with_edge_paths_the_paths_over_three_edges_change_only_with_a_moving_edge(
    closure_asked: dict,
) -> None:
    """In the w scene, with the switch on (EarlyStage._edge_paths), the paths over three
    edges that carry a cut (EdgeFade._triples) with the screen's top at 1/6 m and at
    0.62 m differ only in keys that have one of the screen's edges, which move with its
    top (no plane moves): whether a way carries a cut depends on its own geometry
    alone."""
    keys, moving = [], []
    for top in (1.0 / 6.0, 0.62):
        fade, (listener, _, doubles, max_delay_s) = closure_asked[(top, False)]
        triples = fade._triples(listener, doubles, max_delay_s)
        keys.append(set(_keys_of(triples["chains"])))
        moving.append(np.concatenate([fade.edges.start, fade.edges.end], axis=1))
    moved = set(np.flatnonzero(np.any(moving[0] != moving[1], axis=1)).tolist())
    assert len(moved) == 3
    changed = keys[0] ^ keys[1]
    assert len(changed) > 100
    assert all(set(edges) & moved for edges, _ in changed)


def test_with_edge_paths_the_closure_in_blocks_is_the_closure_in_one(
    closure_asked: dict, monkeypatch
) -> None:
    """In the w scene with the screen's top at 1/6 m, with the switch on
    (EarlyStage._edge_paths), the closure of the paths over two edges (EdgeFade._closure)
    over its 6000 or so paths over three edges in blocks of 2048 (edge_fade._CLOSURE_BLOCK)
    has the rows it has in one block, in the same order, with the same edges, orders and
    faces; their lengths, points, energies and spectra agree to round-off (the shortest
    ways of the paths of a block are sought together), and its pieces, more of them, take
    the same rows."""
    fade, asked = closure_asked[(1.0 / 6.0, False)]
    one = fade._closure(*asked)
    monkeypatch.setattr(edge_fade, "_CLOSURE_BLOCK", 2048)
    blocks = fade._closure(*asked)
    for key in ("edge", "order"):
        np.testing.assert_array_equal(blocks[key], one[key], err_msg=key)
    for key in ("distance", "energy", "spectrum"):
        scale = np.max(np.abs(one[key]))
        np.testing.assert_allclose(
            blocks[key], one[key], rtol=1e-6, atol=1e-12 * scale, err_msg=key
        )
    for key in ("points", "faces", "cosines"):
        assert len(blocks[key]) == len(one[key]), key
        for ours, theirs in zip(blocks[key], one[key], strict=True):
            np.testing.assert_allclose(ours, theirs, rtol=0.0, atol=1e-9, err_msg=key)
    rows = [np.concatenate([piece["rows"] for piece in out["pieces"]]) for out in (one, blocks)]
    np.testing.assert_array_equal(np.sort(rows[1]), np.sort(rows[0]))
    assert len(blocks["pieces"]) > len(one["pieces"])


def test_with_edge_paths_the_closure_takes_each_lower_path_s_terms_once(
    closure_asked: dict, monkeypatch
) -> None:
    """In the w scene with the screen's top at 1/6 m, with the switch on
    (EarlyStage._edge_paths), the closure (EdgeFade._closure) takes the terms of each
    distinct lower path of a block once for all the edges and waves that ask for it
    (EdgeFade._closure_terms; 165 for the 553 asked for here), and its rows are those it
    has with each edge's wave taking its own lower paths' terms: the same rows in the
    same order, with the same edges, orders and faces; their lengths, points, energies
    and spectra agree to round-off (a lower path asked twice takes the geometry of the
    first that asks)."""
    fade, asked = closure_asked[(1.0 / 6.0, False)]
    double_terms, closure_terms = EdgeFade._double_terms, EdgeFade._closure_terms
    taken = []

    def counted(self, listener, chains, singles):
        taken.append(len(chains["edges"]))
        return double_terms(self, listener, chains, singles)

    asking: list = []

    def each_alone(self, listener, singles, columns):
        for column in columns:
            if column is not None and "asked" in column:
                asking.append(len(column["asked"]["pick"]))
            closure_terms(self, listener, singles, [column])

    monkeypatch.setattr(EdgeFade, "_double_terms", counted)
    once = fade._closure(*asked)
    shared = sum(taken)
    monkeypatch.setattr(EdgeFade, "_closure_terms", each_alone)
    alone = fade._closure(*asked)
    assert 0 < 3 * shared <= sum(asking)
    for key in ("edge", "order"):
        np.testing.assert_array_equal(once[key], alone[key], err_msg=key)
    for key in ("distance", "energy", "spectrum"):
        scale = np.max(np.abs(alone[key]))
        np.testing.assert_allclose(
            once[key], alone[key], rtol=1e-6, atol=1e-12 * scale, err_msg=key
        )
    for key in ("points", "faces", "cosines"):
        assert len(once[key]) == len(alone[key]), key
        for ours, theirs in zip(once[key], alone[key], strict=True):
            np.testing.assert_allclose(ours, theirs, rtol=0.0, atol=1e-9, err_msg=key)


def test_with_edge_paths_the_closure_weighs_only_the_paths_it_gives_rows_of(
    closure_asked: dict, monkeypatch
) -> None:
    """In the w scene with the screen's top at 1/6 m, with the switch on
    (EarlyStage._edge_paths), the closure (EdgeFade._closure_block) weighs only the
    paths over three edges that a way of some wave's lower paths counts for, a few
    hundred of 6000 or so (EdgeFade._closure_weights), and their weights are bit for bit
    those they have among all the paths of the block: each path's |F(X)| and weights are
    its own (the Fresnel integrals' power series, as many terms as the batch's largest
    argument needs, adds nothing to the others past those they need)."""
    fade, asked = closure_asked[(1.0 / 6.0, False)]
    weights = EdgeFade._closure_weights
    sizes = []

    def checked(self, columns, some):
        out = weights(self, columns, some)
        every = np.arange(len(columns[0][0]["valid"]))
        sizes.append((len(some), len(every)))
        np.testing.assert_array_equal(out, weights(self, columns, every)[some])
        return out

    monkeypatch.setattr(EdgeFade, "_closure_weights", checked)
    fade._closure(*asked)
    some, every = np.sum(sizes, axis=0)
    assert 0 < 10 * some < every


def test_with_edge_paths_the_faces_past_an_edge_are_found_for_many_points_at_once(
    closure_asked: dict, monkeypatch
) -> None:
    """In the w scene with the screen's top at 1/6 m, with the switch on
    (EarlyStage._edge_paths), the faces the closure's reflections off an edge's face
    reflect off past that face (EdgeFade._beyond_face), found for all the points of a
    plane at once (edge_fade._faces_in_place), are those diffraction._face_in_place
    finds for each point on its own, on a face for some points and on none for
    others."""
    fade, asked = closure_asked[(1.0 / 6.0, False)]
    faces_in_place = edge_fade._faces_in_place
    found = []

    def checked(model, planes, points, sides, tolerance):
        out = faces_in_place(model, planes, points, sides, tolerance)
        each = [
            _face_in_place(model, int(plane), point, side, tolerance)
            for plane, point, side in zip(planes, points, sides, strict=True)
        ]
        np.testing.assert_array_equal(out, each)
        found.append(out)
        return out

    monkeypatch.setattr(edge_fade, "_faces_in_place", checked)
    fade._closure(*asked)
    found = np.concatenate(found)
    assert (found >= 0).any() and (found < 0).any()


def test_the_keys_of_chains_are_theirs_in_chunks_and_once_each(tmp_path: Path, monkeypatch) -> None:
    """edge_paths.chain_keys keys each chain on its own: 2000 chains over two edges of the
    w scene with a wall, off random runs of its planes (some of them the edges' faces'),
    keyed 7 at a time (edge_paths._KEY_ROWS) or each distinct chain once
    (edge_paths._distinct, the chains given three times over), have the keys they
    have keyed all at once."""
    _, model = _w_scene(tmp_path, 0.62, wall=True)
    edges = find_edges(model)
    rng = np.random.default_rng(5)
    count, m = 2000, 3
    over = rng.integers(0, len(edges.start), (count, 2))
    planes = rng.integers(-1, len(model.plane_offset), (count, 3, m))
    planes[rng.random((count, 3, m)) < 0.4] = -1
    planes[:, 0, 0] = np.where(rng.random(count) < 0.3, edges.plane[over[:, 0], 0], planes[:, 0, 0])
    whole = edge_paths.chain_keys(model, edges, over, planes)
    assert whole["ok"].any() and not whole["ok"].all()
    thrice = np.tile(np.arange(count), 3)
    rows = np.hstack([over[thrice], planes[thrice].reshape(3 * count, -1)])
    first, which = edge_paths._distinct(rows)
    once = edge_paths.chain_keys(model, edges, over[thrice][first], planes[thrice][first])
    distinct = {name: value[which] for name, value in once.items()}
    monkeypatch.setattr(edge_paths, "_KEY_ROWS", 7)
    chunks = edge_paths.chain_keys(model, edges, over, planes)
    for name, value in whole.items():
        np.testing.assert_array_equal(chunks[name], value, err_msg=name)
        np.testing.assert_array_equal(distinct[name], value[thrice], err_msg=name)


def test_a_plane_comes_next_to_an_edge_where_it_is_perpendicular_to_those_between(
    tmp_path: Path,
) -> None:
    """edge_paths._next_to, which tries each pair of places only for the runs with a plane
    at both, gives what each run gives on its own, plane by plane: a plane comes next to
    the edge after the run (or before it) where it is perpendicular to every plane
    between it and that end."""
    _, model = _w_scene(tmp_path, 0.62, wall=True)
    rng = np.random.default_rng(8)
    runs = rng.integers(0, len(model.plane_offset), (400, 5))
    runs[rng.random(runs.shape) < 0.35] = -1
    runs = edge_paths._packed(runs)
    for last in (True, False):
        found = edge_paths._next_to(model, runs, last)
        for run, row in zip(runs.tolist(), found.tolist(), strict=True):
            for a, plane in enumerate(run):
                between = run[a + 1 :] if last else run[:a]
                alone = plane >= 0 and all(
                    early_stage._perpendicular(model, np.array([plane]), np.array([other]))[0]
                    for other in between
                    if other >= 0
                )
                assert row[a] == alone
    assert edge_paths._next_to(model, runs, True).any()


def test_distinct_rows_are_those_numpy_finds_whether_or_not_their_hashes_meet(
    monkeypatch,
) -> None:
    """edge_paths._distinct gives the first of each distinct row and each row's
    number among them as np.unique does (the distinct rows in another order): with its
    hashes, checked 7 rows at a time or all at once, as 32-bit or 64-bit integers, and
    where every row has one hash (np.unique sorts the rows themselves)."""
    rng = np.random.default_rng(3)
    rows = rng.integers(-1, 4, (3000, 9))
    rows[rng.random(3000) < 0.5] = rows[0]
    _, first, inverse = np.unique(rows, axis=0, return_index=True, return_inverse=True)

    def zero(width: int) -> np.ndarray:
        return np.zeros(width, dtype=np.uint64)

    for hashes, checked in ((edge_paths._row_hash, 7), (edge_paths._row_hash, 1 << 16), (zero, 7)):
        monkeypatch.setattr(edge_paths, "_row_hash", hashes)
        monkeypatch.setattr(edge_paths, "_ROWS_CHECKED", checked)
        for given in (rows, rows.astype(np.int32)):
            ours, which = edge_paths._distinct(given)
            assert np.array_equal(rows[ours][which], rows)
            assert sorted(ours) == sorted(first) and len(np.unique(which)) == len(first)
    assert all(len(part) == 0 for part in edge_paths._distinct(np.zeros((0, 4), int)))


def _same_bits(ours, theirs, name: str = "") -> None:
    """Asserts that ``ours`` and ``theirs`` (dicts, lists and arrays of them) are the same,
    bit for bit."""
    if isinstance(theirs, dict):
        assert ours.keys() == theirs.keys(), name
        for key, value in theirs.items():
            _same_bits(ours[key], value, f"{name}/{key}")
    elif isinstance(theirs, list | tuple):
        assert len(ours) == len(theirs), name
        for i, (one, other) in enumerate(zip(ours, theirs, strict=True)):
            _same_bits(one, other, f"{name}/{i}")
    elif theirs is None or callable(theirs):
        assert ours is theirs or callable(ours), name
    else:
        np.testing.assert_array_equal(ours, theirs, strict=True, err_msg=name)


def test_with_edge_paths_the_closure_culls_lower_paths_none_of_which_is_found(
    closure_asked: dict, monkeypatch
) -> None:
    """In the w scene with the screen's top at 1/6 m and at 0.62 m, with the switch on
    (EarlyStage._edge_paths), the closure (EdgeFade._closure) does not seek the lower
    paths EdgeDiffraction._pair_reachable rules out (1,152 of the 32,473 distinct lower
    paths of the blocks, each sought once in its block, EdgeFade._closure_ways; 2,320 of
    94,805 before each was taken once): with diffraction._CHECK_CULLS each is sought as
    well and none is found, and the others come out as they do sought with them, bit for
    bit. Its rows and pieces are those it gives seeking every lower path, bit for bit."""
    reachable = EdgeDiffraction._pair_reachable
    culled, rows = [], []

    def counted(self, *args):
        out = reachable(self, *args)
        culled.append(int(np.sum(~out)))
        rows.append(len(out))
        return out

    for case in ((1.0 / 6.0, False), (0.62, False)):
        fade, asked = closure_asked[case]
        with monkeypatch.context() as patch:
            patch.setattr(diffraction, "_CHECK_CULLS", True)
            patch.setattr(EdgeDiffraction, "_pair_reachable", counted)
            culls = fade._closure(*asked)
        with monkeypatch.context() as patch:
            patch.setattr(
                EdgeDiffraction,
                "_pair_reachable",
                lambda self, e1, *args: np.ones(len(e1), dtype=bool),
            )
            every = fade._closure(*asked)
        _same_bits(culls, every)
    print(f"culled {sum(culled)} of {sum(rows)}")
    assert 1000 < sum(culled) < 0.2 * sum(rows)


def test_with_edge_paths_a_way_with_the_first_way_s_images_is_sought_only_where_that_is_found(
    tmp_path: Path, monkeypatch
) -> None:
    """In the w scene with the screen's top at 1/6 m, with the switch on
    (EarlyStage._edge_paths), of the other ways of writing a path over two edges not
    there in the first pair's way (EdgeFade._doubles), those with the same images as
    the first, bit for bit (edge_fade._same_images), are not sought where the first is
    not found (EdgeFade._ways_sought): 629 of 2,288 are sought. With
    diffraction._CHECK_CULLS each is sought as well and none is found; the paths over
    two edges come out as they do seeking every way, bit for bit."""
    quads = edge_diffraction.barrier_quads(9.0) + edge_diffraction.screen_quads(10.0, 1.0 / 6.0)
    early = {"diffraction": "second_order", "method": "image_sources", "coherent_max_band_hz": 500}
    room = edge_diffraction._room(tmp_path, "w", quads, SOURCE, LISTENER, {"early": early})
    room.scene.simulation.early._edge_paths = True
    got = _pairs_captured(room)
    fade, listener, delay = got["fade"], got["listener"], got["max_delay_s"]
    sought = EdgeFade._ways_sought
    counts = []

    def counted(self, chains, geometry, key, *args):
        out = sought(self, chains, geometry, key, *args)
        counts.append((len(key), len(out)))
        return out

    with monkeypatch.context() as patch:
        patch.setattr(diffraction, "_CHECK_CULLS", True)
        patch.setattr(EdgeFade, "_ways_sought", counted)
        culls = fade._doubles(listener, got["paths"], delay, got["singles"], all=True)
    with monkeypatch.context() as patch:
        patch.setattr(
            edge_fade,
            "_same_images",
            lambda model, planes, other: np.zeros(len(planes), dtype=bool),
        )
        every = fade._doubles(listener, got["paths"], delay, got["singles"], all=True)
    _same_bits(culls, every)
    ways, kept = np.sum(counts, axis=0)
    print(f"ways {ways}, sought {kept}")
    assert 0 < kept < ways


def test_two_runs_of_planes_give_the_same_images_where_they_swap_planes_on_other_axes() -> None:
    """edge_fade._same_images: runs of planes give the same images, bit for bit, where
    they are the same, or the same planes, none twice, swapped only where their normals
    have no nonzero component in common; mirrored in those (_mirrored), points come out
    the same, bit for bit."""
    normal = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.6, 0.8, 0.0], [0.0, 1.0, 0.0]])
    model = SimpleNamespace(plane_normal=normal, plane_offset=np.array([0.3, -1.7, 2.9, 0.1]))
    model.mirror = lambda points, planes: TraceModel.mirror(model, points, planes)
    runs = {
        ((0, 1, -1), (0, 1, -1)): True,
        ((0, 1, -1), (1, 0, -1)): True,
        ((2, 1, 3), (1, 2, 3)): True,
        ((0, 1, 3), (3, 1, 0)): True,
        ((0, 2, -1), (2, 0, -1)): False,
        ((2, 3, -1), (3, 2, -1)): False,
        ((0, 1, 0), (1, 0, 0)): False,
        ((0, 1, -1), (0, 3, -1)): False,
    }
    first = np.full((len(runs), 3, 3), -1)
    second = first.copy()
    for row, (a, b) in enumerate(runs):
        first[row, 1], second[row, 1] = a, b
        first[row, 2], second[row, 2] = b, a
    same = edge_fade._same_images(model, first, second)
    np.testing.assert_array_equal(same, list(runs.values()))
    points = np.random.default_rng(3).normal(scale=7.0, size=(len(runs), 3))
    for run in (1, 2):
        for back in (False, True):
            ours = _mirrored(model, points, first[:, run], back=back)
            theirs = _mirrored(model, points, second[:, run], back=back)
            assert np.all(np.all(ours == theirs, axis=1)[same])
            assert not np.all(np.all(ours == theirs, axis=1)[~same])


def _archway_room(swapped: bool) -> Room:
    """The archway example in first_order (its late part cut short) with the singer and
    the listener 'behind the wall' at (7.6, 6.135, 1.2), or the two swapped."""
    scene = Scene.from_yaml(EXAMPLES / "archway" / "scene.yaml")
    simulation = scene.simulation
    simulation = simulation.model_copy(
        update={
            "early": simulation.early.model_copy(update={"diffraction": "first_order"}),
            "late": simulation.late.model_copy(update={"rays": 1000, "batches": 1}),
            "seed": 1,
        }
    )
    singer = next(item for item in scene.sources if item.name == "singer")
    behind = next(item for item in scene.listeners if item.name == "behind the wall")
    behind = behind.model_copy(update={"position": (7.6, 6.135, 1.2)})
    if swapped:
        singer, behind = (
            singer.model_copy(update={"position": tuple(behind.position)}),
            behind.model_copy(update={"position": tuple(singer.position)}),
        )
    scene = scene.model_copy(
        update={"simulation": simulation, "sources": [singer], "listeners": [behind]}
    )
    return Room.from_scene(scene)


@pytest.fixture(scope="module")
def archway() -> dict:
    """What :func:`_pairs_captured` has in the archway example (:func:`_archway_room`)
    the right way round ("forward") and with the singer and the listener swapped
    ("swapped"), every path the fade evaluates checked against its bound."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(edge_fade, "_CHECK_BOUND", True)
        return {
            "forward": _pairs_captured(_archway_room(False)),
            "swapped": _pairs_captured(_archway_room(True)),
        }


def _run_planes(fade: EdgeFade, planes: np.ndarray, run: int) -> tuple:
    """The geometric planes of run ``run`` of a chain off ``planes`` (n + 1, m), in the
    order it reflects off them."""
    return tuple(p for p in fade._geometric(planes[run]).tolist() if p >= 0)


def test_a_path_over_an_edge_is_there_in_the_order_of_reflections_its_own_path_takes(
    archway: dict,
) -> None:
    """Reflections off two perpendicular planes give one image in either order, and a
    path over an edge that reflects off both after it has one key for both orders; but
    its own path, the line unfolded from the edge, meets the planes in one order only.
    In the archway example the singer's path off the wall (y = 8) and then the ground
    (z = 0) gives, at its leg before them, the fade's path over the arch's edge, then
    off the wall and the ground. That path is not there in that order; it is in the
    other (EdgeFade._other_ways), off the ground first and then the wall, with its
    reflection points on faces of the two planes. So are paths over two edges with the
    two planes after them, in the order their own paths take."""
    got = archway["forward"]
    fade, singles = got["fade"], got["singles"]
    chains, d = singles["chains"], got["fade"].d
    ground, wall = _plane(fade.model, 2, 0.0), _plane(fade.model, 1, 8.0)
    both = tuple(sorted((ground, wall)))
    # The candidate paths, numbered as EdgeFade._table numbers them.
    planes = [go["planes"] for _, go in got["candidates"]]
    width = max(p.shape[1] for p in planes)
    planes = np.concatenate(
        [np.pad(p, ((0, 0), (0, width - p.shape[1])), constant_values=-1) for p in planes]
    )
    found = 0
    for i, key in enumerate(_keys_of(chains)):
        if key[1] != ((), both) or not chains["exists"][i]:
            continue
        found += 1
        # Off the ground first, at z = 0, then off the wall at y = 8, on their faces.
        assert _run_planes(fade, chains["planes"][i], 1) == (ground, wall)
        reflected, faces = chains["reflected"][i, 1], chains["faces"][i, 1]
        assert abs(reflected[0, 2]) < 1e-9 and abs(reflected[1, 1] - 8.0) < 1e-9
        on = fade.model.geometric_plane[fade.model.face_plane[faces[:2]]]
        assert on.tolist() == [ground, wall]
        # The other order is not there, and a candidate path gives it.
        other = chains["planes"][i : i + 1].copy()
        other[0, 1, :2] = other[0, 1, 1::-1]
        point = chains["point"][i : i + 1]
        ends = np.stack([d.source[None], point, got["listener"][None]], axis=1)
        clear, _, _ = d._chain_clear(
            ends, other, chains["edge"][[i], None], chains["t_k"][[i], None]
        )
        assert not clear[0]
        paths = planes[singles["path"][singles["number"] == i]]
        given = [[p for p in fade._geometric(row).tolist() if p in both] for row in paths]
        assert [wall, ground] in given
    assert found >= 2
    doubles = got["doubles"]["chains"]
    own = 0
    for i, key in enumerate(_keys_of(doubles)):
        runs = [run for run, planes in enumerate(key[1]) if planes == both]
        if not runs or not doubles["exists"][i]:
            continue
        (run,) = runs
        order = _run_planes(fade, doubles["planes"][i], run)
        faces = doubles["geometry"]["faces"][i, run, :2]
        on = fade.model.geometric_plane[fade.model.face_plane[faces]]
        assert on.tolist() == list(order)
        own += order != both
    assert own >= 2


@pytest.mark.parametrize("scene", ["w", "archway"])
def test_the_fade_s_paths_over_edges_there_have_the_reversed_keys_swapped(
    tmp_path: Path, archway: dict, scene: str
) -> None:
    """With the source and the listener swapped, the fade's paths over one edge and over
    two that are there (EdgeFade._singles, _doubles), among those it finds both ways
    round, have the reversed keys of those there the right way round: in the w scene
    with the screen's top at 0.62 m, where all those there are found both ways round,
    and in the archway example, whose candidate specular paths from the singer and from
    the listener differ, and where some reflect off two perpendicular planes in a row."""
    if scene == "w":
        quads = edge_diffraction.barrier_quads(9.0) + edge_diffraction.screen_quads(10.0, 0.62)
        runs = [
            _pairs_captured(_rigid_room(tmp_path, name, quads, *ends))
            for name, ends in (("w", (SOURCE, LISTENER)), ("w_swapped", (LISTENER, SOURCE)))
        ]
    else:
        runs = [archway["forward"], archway["swapped"]]
    model = runs[0]["fade"].model
    perpendicular = 0
    for name in ("singles", "doubles"):
        found = []
        for back, got in enumerate(runs):
            chains = got[name]["chains"]
            keys = dict(chains["key"], ok=np.ones(len(chains["planes"]), dtype=bool))
            keys["face_plane"] = np.full(keys["edges"].shape, -1)
            if back:
                keys = edge_paths.reversed_keys(model, keys)
            every = edge_paths.key_tuples(keys)
            there = {k for k, ok in zip(every, chains["exists"], strict=True) if ok}
            found.append((set(every), there))
        (forward, there), (swapped, there_swapped) = found
        both = forward & swapped
        assert there & both == there_swapped & both
        if scene == "w":
            assert there == there_swapped
        perpendicular += sum(any(len(run) > 1 for run in key[1]) for key in there & both)
    assert perpendicular > 0


def test_the_paths_over_two_edges_on_the_way_of_each_path_over_one_are_found(
    archway: dict,
) -> None:
    """Every path over two edges on the way of each path over one edge the edge
    diffraction tries (EdgeDiffraction.chains' "tried", there or not; its own
    enumeration) is among the fade's paths over two edges, as is every one on the way
    of each of the fade's paths over one edge, in each order of its reflections that
    the fade tries (EdgeFade._on_tried_ways, _on_own_way). In the archway example some
    of those the edge diffraction tries are not among the fade's, and some paths over
    two edges only their ways give are there."""
    got = archway["forward"]
    fade, singles, doubles = got["fade"], got["singles"]["chains"], got["doubles"]
    have = set(_keys_of(doubles["chains"]))
    tried = fade.d.chains["tried"]
    count = len(singles["planes"])
    ways = [
        (tried["edge"][:, None], tried["planes"]),
        (
            singles["edge"][np.concatenate([np.arange(count), singles["orders"]["chain"]]), None],
            np.concatenate([singles["planes"], singles["orders"]["planes"]]),
        ),
    ]
    for edges, planes in ways:
        for part in fade._on_own_way(edges, planes, got["listener"], got["max_delay_s"]):
            keys = edge_paths.chain_keys(fade.model, fade.edges, part["edges"], part["planes"])
            keys["ok"] &= np.all(keys["face_plane"] < 0, axis=1)
            assert set(edge_paths.key_tuples(keys)) - {None} <= have
    theirs = edge_paths.chain_keys(fade.model, fade.edges, tried["edge"][:, None], tried["planes"])
    among = dict(singles["key"], ok=np.ones(count, dtype=bool))
    assert (edge_paths.find(theirs, among) < 0).any()
    chains = doubles["chains"]
    assert ((chains["tried"] >= 0) & chains["exists"]).any()


def _free_field(fade: EdgeFade, length: np.ndarray) -> np.ndarray:
    """(C, B) the free-field pressure over ``length`` (C,) of the fade's source in its
    loudest direction, with the air: the first-order pattern's on its axis, or 1."""
    d = fade.d
    weights = np.ones(len(d.air))
    if d.directivity is not None:
        a = np.asarray(d.directivity.a)
        weights = 1.0 / (a**2 + (1.0 - a) ** 2 / 3.0)
    return np.sqrt(weights * np.exp(-np.outer(length, d.air)) / (4.0 * np.pi)) / length[:, None]


def _carried(terms: dict, axes: tuple) -> np.ndarray:
    """(C, B) the most each path over edges of ``terms`` carries in a band, the
    magnitudes of all its waves (over ``axes``) and ways added."""
    own, way = np.unique(terms["chain"], return_inverse=True)
    each = np.abs(terms["waves"]).sum(axis=axes).max(axis=-1)
    carried = np.zeros((len(own), each.shape[1]))
    np.add.at(carried, way, each)
    return carried


def test_a_path_over_an_edge_in_the_plane_of_its_face_carries_more_than_the_free_field(
    tmp_path: Path, monkeypatch
) -> None:
    """Two flat tops of one height in a row (2 and 3 m wide, 6 m apart) with the source
    and the listener exactly in their plane: over the tops' edges the incident wave and
    the reflection off the top are both on their boundaries, and the fade's paths over
    one edge carry up to 1.08 times the free-field wave over their own length together,
    under twice it. Each edge's factor in the bound (edge_fade._EDGE_BOUND) is 2, from
    the four terms of the UTD coefficient that carry at most half the wave each; with 1,
    the check of those paths against their bound fails."""
    second = [[(x + 8.0, y, z) for x, y, z in quad] for quad in edge_diffraction.barrier_quads(3.0)]
    quads = edge_diffraction.barrier_quads(2.0) + second
    room = _rigid_room(tmp_path, "tops", quads, (-10.0, 0.0, 0.0), (15.0, 0.0, 0.0))
    got = _pairs_captured(room)
    fade, singles = got["fade"], got["singles"]
    terms = singles["chains"]["terms"]
    length = terms["distance"][np.unique(terms["chain"], return_index=True)[1]]
    ratio = _carried(terms, (1,)) / _free_field(fade, length)
    assert 1.05 < ratio.max() < 2.0, ratio.max()
    terms = got["doubles"]["chains"]["terms"]
    own, first = np.unique(terms["chain"], return_index=True)
    ratio = _carried(terms, (1, 2)) / _free_field(fade, terms["distance"][first])
    assert ratio.max() < 4.0, ratio.max()
    monkeypatch.setattr(edge_fade, "_EDGE_BOUND", 1.0)
    with pytest.raises(AssertionError, match="over 1 edges"):
        fade._singles(got["listener"], got["paths"], got["max_delay_s"], all=True)


def test_a_path_over_edges_is_evaluated_where_its_bound_reaches_the_floor(
    tmp_path: Path, monkeypatch
) -> None:
    """Without the switch (EarlyStage._edge_paths), the fade evaluates the paths over
    edges that are there and whose bound (EdgeFade._bound: the free-field wave over their
    own length in the source's loudest direction, with the air, times 2 for each edge)
    allows at least a quarter of the floor in some band: the floor of the paths join
    keeps, here raised to 20 times the direct sound in free field so that the longer
    paths are left out, in the w scene with an absorbing roof and wall and the directive
    source. At the default floor none is left out there."""
    room = _absorbing_room(tmp_path, "second_order", 0.62, wall=True)
    room.scene.simulation.early._edge_paths = False
    got = _pairs_captured(room)
    for name in ("singles", "doubles"):
        assert got[name]["chains"]["kept"].all()
    monkeypatch.setattr(edge_fade, "MIN_RELATIVE_ENERGY", 20.0)
    fade, listener, delay = got["fade"], got["listener"], got["max_delay_s"]
    floor = 20.0 / (4.0 * np.pi * np.sum((listener - fade.d.source) ** 2))
    singles = fade._singles(listener, got["paths"], delay, all=True)
    doubles = fade._doubles(listener, got["paths"], delay, singles, all=True)
    for n, chains in ((1, singles["chains"]), (2, doubles["chains"])):
        if n == 1:
            length = chains["r1"] + chains["r2"]
        else:
            geometry = chains["geometry"]
            length = geometry["r0"] + geometry["r1"] + geometry["r2"]
        bound = _free_field(fade, length) * 2.0**n
        kept = (4.0 * bound**2).max(axis=1) >= floor
        np.testing.assert_array_equal(chains["kept"], kept)
        assert kept.any() and not kept.all()
        assert length[kept].max() < length[~kept].min()
        evaluated = np.unique(chains["terms"]["chain"])
        np.testing.assert_array_equal(evaluated, np.flatnonzero(chains["exists"] & kept))


def _carried_energy(chains: dict) -> np.ndarray:
    """(K,) the most energy each path over edges ``chains`` (EdgeFade._singles or
    EdgeFade._doubles) carries in a band, all its waves' terms added in pressure (0 for
    one without terms)."""
    terms = chains["terms"]
    waves = terms["waves"].reshape(len(terms["chain"]), -1, *terms["waves"].shape[-2:])
    pressure = np.zeros((len(chains["exists"]), *waves.shape[-2:]), dtype=complex)
    np.add.at(pressure, terms["chain"], waves.sum(axis=1))
    return (np.abs(pressure) ** 2).mean(axis=-1).max(axis=-1)


def test_with_edge_paths_a_path_over_edges_is_evaluated_where_its_terms_bound_reaches_the_fade(
    tmp_path: Path,
) -> None:
    """In the w scene with an absorbing roof and wall and the directive source, with the
    switch on (EarlyStage._edge_paths), the fade leaves out the paths over one edge and
    over two whose terms' bound (EdgeDiffraction._term_bound, EdgeDiffraction._pair_bound),
    times 8 (edge_fade._TERMS_MARGIN), stays under the bottom of the floor's fade (half
    the floor, FLOOR_FADE) in every band: here 14 of the 26 paths over one edge that are
    its own to evaluate; of the 434 over two that are there, 64 before they are sought,
    by their cone (EdgeFade._sought, with the margin of one that a path over three edges
    comes on: each carries under a thirty-second of the floor), and 67 of the others.
    Each left out carries under a sixteenth of the floor (under a hundredth here), and
    those evaluated have the terms they have among all of them, bit for bit
    (EdgeFade._check_bound checks both within too)."""
    room = _absorbing_room(tmp_path, "second_order", 0.62, wall=True)
    room.scene.simulation.early._edge_paths = True
    got = _pairs_captured(room)
    fade, listener, delay, paths = got["fade"], got["listener"], got["max_delay_s"], got["paths"]
    floor = fade._floor(listener)
    singles = fade._singles(listener, paths, delay)
    doubles = fade._doubles(listener, paths, delay, singles)
    for name, chains in (("singles", singles["chains"]), ("doubles", doubles["chains"])):
        every = got[name]["chains"]  # with all: none left out, the edge diffraction's too
        index = {key: i for i, key in enumerate(_keys_of(every))}
        own = np.array([index[key] for key in _keys_of(chains)])
        np.testing.assert_array_equal(chains["exists"], every["exists"][own])
        left = chains["exists"] & ~chains["kept"]
        evaluated = np.unique(chains["terms"]["chain"])
        assert left.any() and len(evaluated), name
        assert not np.isin(np.flatnonzero(left), evaluated).any(), name
        carried = _carried_energy(every)
        assert carried[own[left]].max() < floor / 16.0, name
        cut = np.ones(len(every["exists"]), dtype=bool)
        cut[own] = False
        if name == "doubles":
            assert (cut & every["exists"]).any()
            assert carried[cut].max() < floor / 32.0
        for key in ("waves", "counted", "distance"):
            mine = chains["terms"][key]
            for chain in evaluated:
                theirs = every["terms"][key][every["terms"]["chain"] == own[chain]]
                np.testing.assert_array_equal(mine[chains["terms"]["chain"] == chain], theirs)


def test_with_edge_paths_the_spans_narrowed_by_the_edges_cones_hold_every_path_found(
    tmp_path: Path,
) -> None:
    """With edge_paths, the spans of two edges' lines where a path over both can touch
    them (EdgeDiffraction._pair_spans), narrowed by the law of each edge's cone
    (EdgeDiffraction._pair_narrowed), hold where each path EdgeDiffraction._pair_ways
    finds touches them, before its points move to an end: in the w scene with the wall
    behind the source, from 8 sources to 8 listeners at random around it, over every
    two of its 20 edges in turn, 766 paths found of 24,320 pairs. The narrowing takes
    the spans' length from 12,627 km down to 2,339 km, and leaves 7,754 pairs with a
    span empty, none of them found."""
    room, model = _w_scene(tmp_path, 1.0 / 6.0, wall=True)
    d = EdgeDiffraction(
        model, np.array(SOURCE), speed_of_sound=343.0, air=np.zeros(8), edge_paths=True
    )
    edges = d.edges
    first, second = (a.ravel() for a in np.meshgrid(*[np.arange(len(edges.length))] * 2))
    e1, e2 = first[first != second], second[first != second]
    rng = np.random.default_rng(5)
    delay = 0.2
    found, pairs, before, after, empty = 0, 0, 0.0, 0.0, 0
    for source in rng.uniform((-12.0, -4.0, -2.0), (16.0, 4.0, 6.0), (8, 3)):
        for listener in rng.uniform((-12.0, -4.0, -2.0), (16.0, 4.0, 6.0), (8, 3)):
            ways = d._pair_ways(e1, e2, source, listener, delay)
            d1, d21 = edges.direction[e1], edges.direction[e2]
            ends = d._goes_past(e1, d21), d._goes_past(e2, d1)
            start2 = edges.start[e2]
            spans = d._pair_spans(e1, e2, source, listener, start2, d21, delay, ends)
            narrowed = d._pair_narrowed(e1, source, listener, start2, d21, spans, delay)
            low1, high1, low2, high2 = narrowed
            there = ways["found"]
            for low, high, t in ((low1, high1, ways["t_line1"]), (low2, high2, ways["t_line2"])):
                assert np.all((low[there] <= t[there]) & (t[there] <= high[there]))
            gone = (low1 > high1) | (low2 > high2)
            assert not (gone & there).any()
            widths = [np.clip(spans[1] - spans[0], 0, None) + np.clip(spans[3] - spans[2], 0, None)]
            widths.append(np.clip(high1 - low1, 0, None) + np.clip(high2 - low2, 0, None))
            before, after = before + widths[0].sum(), after + widths[1].sum()
            found, pairs, empty = found + int(there.sum()), pairs + len(e1), empty + int(gone.sum())
    print(f"found {found} of {pairs}, spans {before:.0f} -> {after:.0f} m, empty {empty}")
    assert found > 500 and after < 0.3 * before and empty > 0.2 * pairs


def test_with_edge_paths_the_cone_leaves_out_paths_over_two_edges_before_they_are_sought(
    tmp_path: Path, monkeypatch
) -> None:
    """In the w scene with an absorbing roof and wall and the directive source, with the
    switch on (EarlyStage._edge_paths), the fade does not seek the paths over two edges
    whose cone (EdgeFade._pair_cone), with the margins of one that a path over three
    edges comes on, stays under the bottom of the floor's fade in every band
    (EdgeFade._sought): 25,262 of the 39,252 keys, 4,454 of the 12,756 paths found among
    them. With edge_fade._CHECK_CONE each key is sought as well in every way of writing
    it, and the bound EdgeFade._double_terms takes of each one found stays within its
    cone. The early stage's paths come out as they do with every key sought: the same
    rows, bit for bit but for their energies, which agree to round-off (1e-14 here)."""
    room = _absorbing_room(tmp_path, "second_order", 0.62, wall=True)
    room.scene.simulation.early._edge_paths = True
    check = EdgeFade._check_cone
    counts = []

    def counted(self, *args):
        counts.append(check(self, *args))
        return counts[-1]

    with monkeypatch.context() as patch:
        patch.setattr(edge_fade, "_CHECK_CONE", True)
        patch.setattr(EdgeFade, "_check_cone", counted)
        pruned = early_paths(room, threads=1)
    with monkeypatch.context() as patch:
        _cone_leaves_none_out(patch)
        every = early_paths(room, threads=1)
    ours, theirs = vars(pruned), vars(every)
    np.testing.assert_allclose(ours.pop("energy"), theirs.pop("energy"), rtol=1e-12, atol=0.0)
    _same_bits(ours, theirs)
    (got,) = counts
    print(got)
    assert got["worst"] <= 1.0 and 0 < got["found_left"] < got["found"] < got["keys"]
    assert 0.5 * got["keys"] < got["left"]


def test_a_path_over_an_edge_from_an_array_near_it_is_within_its_bound(tmp_path: Path) -> None:
    """A line array whose sound near it is added up element by element (the concert
    stage's main array, near_field) 1.5 m under a thin screen's top, the listener 6 m
    above the top (first_order): near the array its weight is larger than its pattern's
    largest, and the fade's path over the top carries 1.5 times the bound from that at
    63 Hz. The bound takes the elements' pressures added in phase at the distance from
    the source the weight is taken at instead (_largest_near_weights), without bound
    where that lies within the elements' reach, as here; the paths the fade evaluates
    are checked against it. The array's weights in every direction stay under it from
    just past the elements' reach on, and far away it comes down to the pattern's
    largest at 63 Hz."""
    array = {"file": str(EXAMPLES / "concert_stage" / "main_array.yaml"), "near_field": True}
    room = _grouped_room(
        tmp_path,
        "array",
        [("hard", edge_diffraction.screen_quads(0.0, 0.0))],
        "first_order",
        {"position": [-0.1, 0.0, -1.5], "directivity": array},
        (0.6, 0.0, 6.0),
    )
    got = _pairs_captured(room)
    fade = got["fade"]
    d, chains = fade.d, got["singles"]["chains"]
    terms = chains["terms"]
    i = _keys_of(chains).index(((_edge(fade.edges, 0.0, 0.0),), ((), ())))
    j = np.flatnonzero(terms["chain"] == i)
    length = chains["r1"][i] + chains["r2"][i]
    pattern = edge_fade._largest_weights(d.directivity, len(d.air))
    free = np.sqrt(pattern * np.exp(-length * d.air) / (4.0 * np.pi)) / length
    carried = np.abs(terms["waves"][j]).sum(axis=(0, 1)).max(axis=-1)
    assert carried[0] / (free[0] * edge_fade._EDGE_BOUND) > 1.4
    assert np.isinf(fade._bound(np.array([length]), 1, chains["r1"][[i]])).all()
    near = d.directivity.near
    reach = float(np.max(np.linalg.norm(near.positions, axis=1)))
    rng = np.random.default_rng(1)
    directions = rng.normal(size=(2000, 3))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    for far in (1.01, 1.1, 2.0, 10.0, 100.0):
        distance = np.full(len(directions), far * reach)
        weights = source_weights(d.directivity, None, directions, len(d.air), distance)
        bound = edge_fade._largest_near_weights(near, len(d.air), distance[:1])
        assert (weights <= bound).all(), far
    assert bound[0, 0] < 1.1 * pattern[0]


def _pieces_captured(room: Room) -> dict:
    """What the simulation of ``room`` (one source, one listener) has once the edge
    diffraction has applied and as the edge fade's terms are asked for: the edge
    diffraction (``d``, with its record ``d.chains``), the paths it returned (``out``)
    and its clusters (``ledger``); what EdgeDiffraction._chain_pieces was given in its
    _single and _double (``given``: "single", "double"); the fade (``fade``), the
    specular paths (``paths``), the listener (``listener``), the fade's paths over one
    edge and over two (``singles``, ``doubles``, with all: the edge diffraction's too)
    and the clusters EdgeFade._own_pieces put their pieces in (``clusters``); and each
    Clusters.add of the edge diffraction's _single and _double and of _own_pieces
    (``adds``: "single", "double", "fade"), in turn: the clusters, rows, waves, pressure
    and distance."""
    got: dict = {"adds": defaultdict(list), "given": {}}
    within: list = []
    add, chain_pieces = Clusters.add, EdgeDiffraction._chain_pieces
    apply, terms = EdgeDiffraction.apply, EdgeFade.terms

    def keep_add(self, rows, keys, pressure, distance, anchor=False, own=None):
        if within and not anchor:
            rows = np.asarray(rows).reshape(-1)
            keys = np.broadcast_to(keys, rows.shape).copy()
            values = np.array(pressure, dtype=complex)
            got["adds"][within[-1]].append((self, rows.copy(), keys, values, np.array(distance)))
        return add(self, rows, keys, pressure, distance, anchor, own)

    def by(name: str, method):
        def call(self, *args, **kwargs):
            within.append(name)
            try:
                return method(self, *args, **kwargs)
            finally:
                within.pop()

        return call

    def keep_given(self, *args, **kwargs):
        if within and within[-1] != "fade":
            got["given"][within[-1]] = args
        return chain_pieces(self, *args, **kwargs)

    def keep_apply(self, listener, paths, max_delay_s, **kwargs):
        got["out"] = apply(self, listener, paths, max_delay_s, **kwargs)
        got.update(d=self, ledger=self.ledger[1])
        return got["out"]

    def keep_chains(self, listener, paths, max_delay_s, bent=None):
        at = np.asarray(listener, dtype=float)
        got.update(fade=self, paths=paths, listener=at)
        got["singles"] = self._singles(at, paths, max_delay_s, all=True)
        got["doubles"] = self._doubles(at, paths, max_delay_s, got["singles"], all=True)
        got["clusters"] = self.d.clusters(at, paths)
        self._own_pieces(got["clusters"], at, paths, got["singles"], got["doubles"])
        return terms(self, listener, paths, max_delay_s, bent)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Clusters, "add", keep_add)
        patch.setattr(EdgeDiffraction, "_chain_pieces", keep_given)
        patch.setattr(EdgeDiffraction, "apply", keep_apply)
        for cls, name, method in (
            (EdgeDiffraction, "single", EdgeDiffraction._single),
            (EdgeDiffraction, "double", EdgeDiffraction._double),
            (EdgeFade, "fade", EdgeFade._own_pieces),
        ):
            patch.setattr(cls, method.__name__, by(name, method))
        patch.setattr(EdgeFade, "terms", keep_chains)
        simulate(room, threads=1)
    return got


def _pieces_by_row(adds: list, clusters: Clusters) -> dict:
    """Each row's pieces among ``adds`` (from :func:`_pieces_captured`) to ``clusters``,
    in turn: the wave (the bytes clusters tells it apart by, or a private id), the
    pressure and the distance."""
    names = {number: key for key, number in clusters._ids.items()}
    out = defaultdict(list)
    for into, rows, keys, pressure, distance in adds:
        if into is clusters:
            for k, row in enumerate(rows.tolist()):
                wave = int(keys[k])
                out[row].append((names.get(wave, wave), pressure[k], distance[k]))
    return out


def _same_pieces(ours: list, theirs: list, private: dict) -> None:
    """The pieces ``ours`` and ``theirs`` (each a row's, from :func:`_pieces_by_row`) are
    the same, bit for bit: the same waves, each private id of ours with one of theirs
    (``private``, kept from row to row), the same pressure and distance."""
    assert len(ours) == len(theirs)
    for (wave, pressure, distance), (other, other_pressure, other_distance) in zip(
        ours, theirs, strict=True
    ):
        if isinstance(wave, int):
            assert private.setdefault(wave, other) == other
            assert len(set(private.values())) == len(private)
        else:
            assert wave == other
        np.testing.assert_array_equal(pressure, other_pressure)
        assert distance == other_distance


def _kept_adds(clusters: Clusters) -> list:
    """The list each later Clusters.add to ``clusters`` goes to, as in
    :func:`_pieces_captured`."""
    adds: list = []
    add = clusters.add

    def keep(rows, keys, pressure, distance):
        adds.append((clusters, np.asarray(rows), np.array(keys), np.array(pressure), distance))
        add(rows, keys, pressure, distance)

    clusters.add = keep
    return adds


def _forced(d: EdgeDiffraction, given: tuple, rows, waves_of: tuple) -> list:
    """The pieces of the edge diffraction's terms of its rows ``rows`` (as they were
    ``given`` to its _chain_pieces) as one row in clusters of their own, with the waves
    ``waves_of`` (geometric, diffracted) of the fade's description of the path."""
    clusters = Clusters(d.slice_hz[d.coherent :], d.speed_of_sound, d.size)
    adds = _kept_adds(clusters)
    _, _, waves, counted, kl, angle, lit, distance, _, _ = given
    d._chain_pieces(
        clusters,
        np.zeros(len(rows), dtype=np.int64),
        waves[rows],
        counted[rows],
        tuple(a[rows] for a in kl),
        tuple(a[rows] for a in angle),
        tuple(a[rows] for a in lit),
        distance[rows],
        *waves_of,
    )
    return _pieces_by_row(adds, clusters)[0]


def test_the_fade_s_pieces_of_a_path_over_edges_are_the_edge_diffraction_s(
    tmp_path: Path,
) -> None:
    """The pieces, in the bands that add in energy, of each of the edge diffraction's
    paths over one edge and over two (second_order) in the w scene with the screen's
    top at 0.62 m, each of which the fade evaluates too: the edge diffraction's terms
    with the waves of the fade's description of the path
    (EdgeDiffraction._single_waves from its planes, source side and angle;
    _double_waves from its edges and planes) give the edge diffraction's pieces bit for
    bit; and where the fade's terms of the path are the edge diffraction's (its waves
    and which count), the fade's own pieces (EdgeFade._own_pieces) are too: the same
    waves (each private one of the edge diffraction's with one of the fade's), pressure
    and distance. Every path over one edge counts alike, and the paths over two edges
    at the roof's two edges and the screen's top. Some over the screen's upright ends
    count otherwise: the fade's paths over those edges alone run past their ends,
    where the edge diffraction's do not (EdgeDiffraction._alone). The edge diffraction
    keeps the waves its pieces went to with each path (EdgeDiffraction.chains), and the
    path's row among the paths it returned; given those, its pieces go to them again,
    and the clusters make no new wave."""
    quads = edge_diffraction.barrier_quads(9.0) + edge_diffraction.screen_quads(10.0, 0.62)
    got = _pieces_captured(_rigid_room(tmp_path, "w", quads, SOURCE, LISTENER))
    d, fade, out, ledger = got["d"], got["fade"], got["out"], got["ledger"]
    edges = fade.edges
    names = {number: key for key, number in ledger._ids.items()}
    ed = _pieces_by_row(got["adds"]["single"] + got["adds"]["double"], ledger)
    mine = _pieces_by_row(got["adds"]["fade"], got["clusters"])
    private: dict = {}
    record, chains = d.chains["single"], got["singles"]["chains"]
    terms, count = chains["terms"], len(chains["edge"])
    start = int(got["given"]["single"][1][0])
    among = dict(chains["key"], ok=chains["exists"])
    for r, i in enumerate(edge_paths.find(record["key"], among)):
        (j,) = np.flatnonzero(terms["chain"] == i)
        geometric, diffracted = d._single_waves(
            got["listener"],
            got["paths"],
            chains["edge"][[i]],
            chains["phi_s"][[i]],
            chains["source_side"][[i]],
            chains["planes"][[i]],
            terms["found"][[j]],
        )
        forced = _forced(d, got["given"]["single"], [r], (geometric, (diffracted,)))
        _same_pieces(ed[start + r], forced, {})
        np.testing.assert_array_equal(record["waves"][r], terms["waves"][j])
        np.testing.assert_array_equal(record["counted"][r], terms["counted"][j])
        _same_pieces(ed[start + r], mine[i], private)
        # The waves its pieces went to: those of its terms that count, then its own
        # diffracted wave.
        keys = record["keys"]
        waves = [*keys["geometric"][r][record["counted"][r]], keys["diffracted"][r]]
        assert [wave for wave, _, _ in ed[start + r]] == [names.get(w, w) for w in waves]
        if record["path"][r] >= 0:
            assert out.edge[record["path"][r]] == record["key"]["edges"][r, 0]
            assert out.distance_m[record["path"][r]] == record["length"][r]
    assert (record["path"] >= 0).any()
    record, chains = d.chains["double"], got["doubles"]["chains"]
    terms = chains["terms"]
    start = int(got["given"]["double"][1][0] - record["chain"][0])
    e0, f, e = (_edge(edges, x, z) for x, z in ((0.0, 0.0), (9.0, 0.0), (10.0, 0.62)))
    upright = set(np.flatnonzero(np.abs(edges.direction[:, 2]) > 0.999).tolist())
    alike = set()
    among = dict(chains["key"], ok=chains["exists"])
    for w, i in enumerate(edge_paths.find(record["key"], among)):
        # A path's two ways along a screen, in their order.
        ways = np.flatnonzero(record["chain"] == record["chain"][w])
        if w != ways[0]:
            continue
        theirs = np.flatnonzero(terms["chain"] == i)
        forced = d._double_waves(
            terms["e1"][theirs],
            terms["e2"][theirs],
            terms["phi_s1"][theirs],
            terms["phi_12"][theirs],
            chains["planes"][terms["chain"][theirs]],
        )
        row = start + record["chain"][w]
        _same_pieces(ed[row], _forced(d, got["given"]["double"], ways, forced), {})
        np.testing.assert_array_equal(record["waves"][ways], terms["waves"][theirs])
        keys = record["keys"]
        waves = np.concatenate(
            [keys[name][ways].reshape(-1) for name in ("geometric", "bent1", "bent2", "own")]
        )
        assert {wave for wave, _, _ in ed[row]} == {names.get(w, w) for w in waves.tolist()}
        pair = tuple(record["key"]["edges"][w].tolist())
        if np.array_equal(record["counted"][ways], terms["counted"][theirs]):
            _same_pieces(ed[row], mine[count + i], private)
            alike.add(pair)
        else:
            assert upright & set(pair)
    assert {(e0, e), (f, e)} <= alike
    clusters = got["clusters"]
    made = (len(clusters._ids), clusters._private)
    adds = _kept_adds(clusters)
    at = terms["chain"]
    d._chain_pieces(
        clusters,
        count + at,
        terms["waves"],
        terms["counted"],
        (terms["kl1"], terms["kl2"]),
        (terms["angle1"], terms["angle2"]),
        (terms["lit1"], terms["lit2"]),
        terms["distance"],
        *d._double_waves(
            terms["e1"], terms["e2"], terms["phi_s1"], terms["phi_12"], chains["planes"][at]
        ),
        keys=terms["keys"],
    )
    assert (len(clusters._ids), clusters._private) == made
    # The fade's pieces of its paths over two edges were its last.
    first = got["adds"]["fade"][-len(adds) :]
    for (_, rows, keys, pressure, _), (_, again, waves, values, _) in zip(first, adds, strict=True):
        np.testing.assert_array_equal(again, rows)
        np.testing.assert_array_equal(waves, keys)
        np.testing.assert_array_equal(values, pressure)


# -- the switch (edge_paths): the paths over edges counting by their own boundaries ----


def test_the_edge_paths_switch_reaches_both_modules_and_max_order_the_edge_diffraction(
    tmp_path: Path, monkeypatch
) -> None:
    """The switch for the paths over edges that count by their own boundaries
    (EarlyStage._edge_paths, not part of the scene while they are built) is off by
    default, on where a run's settings set it, and on in the settings made while the
    environment variable ACOUSTIC_SPACES_EDGE_PATHS is "1". simulate() and early_paths()
    give it to the edge diffraction and to the edge fade, with the early stage's
    max_order (3) to the edge diffraction as the most reflections of the specular paths
    it follows (EdgeDiffraction.top). The fade refuses a switch other than its edge
    diffraction's."""
    seen, fades = [], []
    terms = EdgeFade.terms

    def keep(self, listener, paths, max_delay_s, bent=None):
        seen.append((self.d.edge_paths, self.edge_paths, self.d.top))
        fades.append((self, paths))
        return terms(self, listener, paths, max_delay_s, bent)

    monkeypatch.setattr(EdgeFade, "terms", keep)
    quads = edge_diffraction.barrier_quads(9.0) + edge_diffraction.screen_quads(10.0, 0.62)
    room = _rigid_room(tmp_path, "w_off", quads, SOURCE, LISTENER)
    early = room.scene.simulation.early
    assert early._edge_paths is False
    simulate(room, threads=1)
    early._edge_paths = True
    simulate(room, threads=1)
    monkeypatch.setenv("ACOUSTIC_SPACES_EDGE_PATHS", "1")
    room = _rigid_room(tmp_path, "w_on", quads, SOURCE, LISTENER)
    assert room.scene.simulation.early._edge_paths is True
    early_paths(room, threads=1)
    top = early.max_order
    assert top == 3
    assert seen == [(False, False, top)] + [(True, True, top)] * 2
    fade, _ = fades[-1]
    with pytest.raises(ValueError, match="edge_paths"):
        EdgeFade(fade.d, [], edge_paths=False)


def _counted_alike(got: dict) -> set:
    """Each of the edge diffraction's paths over two edges (``got``, from
    :func:`_pairs_captured`, with edge_paths) is among the fade's with its waves bit for
    bit (:func:`_each_ed_pair_is_the_fade_s`), and its terms count as the fade's, with
    the paths over the other edge alone that its geometric waves continue there in both
    or in neither; the pairs of edges."""
    pairs = _each_ed_pair_is_the_fade_s(got)
    d, terms = got["fade"].d, got["doubles"]["chains"]["terms"]
    for out in got["ed"]:
        lit, has = (out["lit1"], out["lit2"]), (out["has1"], out["has2"])
        none = np.full((len(out["e1"]), 0), -1, dtype=np.int64)
        classed = (d._within_top(out["e1"], none), d._within_top(out["e2"], none))
        cannot = (out["cannot1"], out["cannot2"])
        counted = d._count(lit, has, cannot=cannot, exact=out["exact"], classed=classed)
        for w in range(len(out["e1"])):
            pair = (int(out["e1"][w]), int(out["e2"][w]))
            _, ways = _fade_pair(got, (pair, ((), (), ())))
            way = ways[np.flatnonzero(out["rows"] == out["rows"][w]).tolist().index(w)]
            for name in ("has1", "has2"):
                np.testing.assert_array_equal(terms[name][way] >= 0, out[name][w] >= 0)
            np.testing.assert_array_equal(terms["counted"][way], counted[w])
    return pairs


def test_with_edge_paths_the_paths_over_two_edges_count_alike_in_both_modules(
    tmp_path: Path,
) -> None:
    """In the w scene with the screen's top at 0.62 m (second_order), with the switch on
    (EarlyStage._edge_paths), each of the edge diffraction's paths over two edges counts
    as the fade's: also those from the roof's edge at x = 0 to the screen's upright
    ends, whose geometric wave at the roof's edge continues the path over the upright
    end alone, which runs past the end's top. The edge diffraction finds that path
    there now (EdgeDiffraction._alone), as the fade's paths over one edge have it; with
    the switch off it does not, and those terms count otherwise (the fade's pieces of
    them differ from the edge diffraction's, see
    test_the_fade_s_pieces_of_a_path_over_edges_are_the_edge_diffraction_s)."""
    quads = edge_diffraction.barrier_quads(9.0) + edge_diffraction.screen_quads(10.0, 0.62)
    room = _rigid_room(tmp_path, "w", quads, SOURCE, LISTENER)
    room.scene.simulation.early._edge_paths = True
    got = _pairs_captured(room)
    edges = got["fade"].edges
    e0 = _edge(edges, 0.0, 0.0)
    upright = np.flatnonzero((np.abs(edges.direction[:, 2]) > 0.999) & (edges.start[:, 0] > 9.0))
    pairs = _counted_alike(got)
    assert {(e0, int(end)) for end in upright} <= pairs
    for out in got["ed"]:
        to_end = (out["e1"] == e0) & np.isin(out["e2"], upright)
        assert (out["has1"][to_end, 0] >= 0).all()


def test_with_edge_paths_a_path_over_two_edges_along_a_roof_counts_its_waves_off_it_by_side(
    tmp_path: Path,
) -> None:
    """In the w scene with the screen's top at 0.63 m (second_order), the path over the
    roof's far edge F and its edge at x = 0, E0, runs along the roof: at each edge the
    other lies in the roof's plane and behind the plane of the edge's other face, so the
    waves off both faces cannot be there (EdgeDiffraction._pair_waves' cannot1 and
    cannot2). With the switch on (EarlyStage._edge_paths) those count by the side of
    their boundaries their paths are found on, as with it off, where their paths are in
    the model class (EdgeDiffraction._count): the wave off the roof at F, lit with no
    path over E0 alone found for it, on neither side; and the fade counts the path's
    terms alike (_counted_alike)."""
    quads = edge_diffraction.barrier_quads(9.0) + edge_diffraction.screen_quads(10.0, 0.63)
    room = _rigid_room(tmp_path, "w", quads, SOURCE, LISTENER)
    room.scene.simulation.early._edge_paths = True
    got = _pairs_captured(room)
    d = got["fade"].d
    e0, f = _edge(d.edges, 0.0, 0.0), _edge(d.edges, 9.0, 0.0)
    assert (f, e0) in _counted_alike(got)
    (out,) = [out for out in got["ed"] if ((out["e1"] == f) & (out["e2"] == e0)).any()]
    (w,) = np.flatnonzero((out["e1"] == f) & (out["e2"] == e0))
    assert out["cannot1"][w].tolist() == out["cannot2"][w].tolist() == [False, True, True]
    assert out["lit1"][w].tolist() == [True, True, False] and out["has1"][w, 1] == -1
    none = np.full((len(out["e1"]), 0), -1, dtype=np.int64)
    classed = (d._within_top(out["e1"], none), d._within_top(out["e2"], none))
    assert classed[0][w].all() and classed[1][w].all()
    lit, has = (out["lit1"], out["lit2"]), (out["has1"], out["has2"])
    cannot = (out["cannot1"], out["cannot2"])
    counted = d._count(lit, has, cannot=cannot, exact=out["exact"], classed=classed)[w]
    assert out["lit2"][w].tolist() == [True, True, False] and (out["has2"][w] == -1).all()
    sides = np.array([True, False, True])
    np.testing.assert_array_equal(counted, sides[:, None] & sides[None, :])
    assert not counted[1].any()


def _screen_from(x: float, y: float) -> list:
    """A screen in the plane x = ``x`` with its top at z = 0, from its end at y = ``y``
    on towards +y."""
    far = edge_diffraction.EXTENT
    return [[(x, y, -far), (x, far, -far), (x, far, 0.0), (x, y, 0.0)]]


def test_with_edge_paths_a_path_over_two_tops_goes_on_past_the_end_of_one(
    tmp_path: Path,
) -> None:
    """A long screen and, 10 m behind it, one that ends at y = 0 (their tops at z = 0),
    the source and the listener 0.1 m above the line of the tops, the way a millimetre
    past that end (second_order). With the switch on (EarlyStage._edge_paths) the path
    over the first top and then the second's is there, past the second's end within
    the reach of that end's fade (EdgeDiffraction._pair_geometry), its geometric wave
    at the first top continuing the path over the second top alone, which runs past
    its end too, and it is the fade's, counting alike; with the switch off it is not
    there."""
    quads = edge_diffraction.screen_quads(0.0) + _screen_from(10.0, 0.0)
    source, listener = (-10.0, -1e-3, 0.1), (15.0, -1e-3, 0.1)
    found = {}
    for on in (False, True):
        room = _rigid_room(tmp_path, f"row_{on}", quads, source, listener)
        room.scene.simulation.early._edge_paths = on
        found[on] = got = _pairs_captured(room)
    edges = got["fade"].edges
    first, second = _edge(edges, 0.0, 0.0), _edge(edges, 10.0, 0.0)
    assert edges.start[second, 1] == 0.0
    assert (first, second) not in _each_ed_pair_is_the_fade_s(found[False])
    assert (first, second) in _counted_alike(got)
    out, w = _ed_pair(got, first, second)
    assert out["has1"][w, 0] >= 0


def test_with_edge_paths_the_level_past_the_end_of_a_screen_in_a_row_steps_little(
    tmp_path: Path,
) -> None:
    """The screens of the test above, the way a millimetre either side of the second's
    end, with the switch on (EarlyStage._edge_paths), in the whole early stage
    (second_order, pressure up to 500 Hz). The paths over both tops go on past the
    second's end in their own geometry, so the level steps there by no more than BTM's
    does (0.02 dB at 63 Hz, less above). With the switch off the path over two edges
    stops at the end, and the level steps by 3.5 to 4.3 dB up to 1 kHz (docs/validation.md,
    Known issues of the edge fade, Corners of edges). BTM (the direct sound, the three
    edges and the paths over the first top and then the second's top or its upright end
    and back, each edge over its own extent: validation/edge_diffraction.py's btm_first
    and btm_second) is within 0.32 dB on either side up to 500 Hz and 0.46 dB above,
    where with the switch off the level is 1.4 to 2.7 dB off it. With paths over the
    first top and then the upright end past that end's top as well, it was 0.59 to
    0.61 dB off at 63 Hz."""
    quads = edge_diffraction.screen_quads(0.0) + _screen_from(10.0, 0.0)
    ends = np.array([[-10.0, 0.0, 0.1], [15.0, 0.0, 0.1]])

    def level(shift: float, on: bool) -> np.ndarray:
        simulation = {"early": {"diffraction": "second_order", "coherent_max_band_hz": 500}}
        source, listener = ends + [0.0, shift, 0.0]
        name = f"row_{shift}_{on}"
        room = edge_diffraction._room(tmp_path, name, quads, source, listener, simulation)
        room.scene.simulation.early._edge_paths = on
        return edge_diffraction.whole_early_stage(room)

    outside, inside = level(-1e-3, True), level(1e-3, True)
    btm_outside = [-5.885, -6.487, -6.646, -6.727, -6.580, -6.358, -5.617, -4.735]
    btm_inside = [-5.862, -6.465, -6.624, -6.710, -6.568, -6.356, -5.624, -4.753]
    np.testing.assert_allclose(inside - outside, np.subtract(btm_inside, btm_outside), atol=0.05)
    for level_, btm in ((outside, btm_outside), (inside, btm_inside)):
        np.testing.assert_allclose(level_[:4], btm[:4], atol=0.35)
        np.testing.assert_allclose(level_, btm, atol=0.5)
    step = level(1e-3, False) - level(-1e-3, False)
    assert step[:5].min() > 3.0, step


def _upright_edge(edges, x: float, y: float) -> int:
    """The edge along z at ``x`` and ``y``."""
    up = np.abs(edges.direction[:, 2]) > 0.999
    (index,) = np.flatnonzero(
        up & np.isclose(edges.start[:, 0], x) & np.isclose(edges.start[:, 1], y)
    )
    return int(index)


def test_with_edge_paths_a_path_over_two_edges_goes_on_past_a_top_s_end_not_past_the_upright_s(
    tmp_path: Path,
) -> None:
    """The screens of the tests above, the source and the listener a centimetre past the
    second screen's end and a centimetre above the line of the tops (second_order). The
    second screen's top and its upright end meet at a corner. With the switch on
    (EarlyStage._edge_paths) the path over the first top and then the second's goes on
    past the second top's end, but the path over the first top and then the upright end
    does not go on past the end's top: at that corner the upright crosses the first top
    (at right angles) more than the second top does (along it), and past the end of the
    edge that crosses the path's other edge more no path over two edges goes on
    (EdgeDiffraction._goes_past); on that end itself none is there. The edge fade has the
    same paths over two edges."""
    quads = edge_diffraction.screen_quads(0.0) + _screen_from(10.0, 0.0)
    room = _rigid_room(tmp_path, "corner", quads, (-10.0, -0.01, 0.01), (15.0, -0.01, 0.01))
    room.scene.simulation.early._edge_paths = True
    got = _pairs_captured(room)
    edges = got["fade"].edges
    first, second = _edge(edges, 0.0, 0.0), _edge(edges, 10.0, 0.0)
    upright = _upright_edge(edges, 10.0, 0.0)
    assert got["fade"].d.two_fade[upright].any()
    pairs = _counted_alike(got)
    assert (first, second) in pairs
    chains = got["doubles"]["chains"]
    there = chains["exists"] & chains["kept"]
    fade_pairs = {tuple(pair) for pair in chains["edges"][there].tolist()}
    assert (first, second) in fade_pairs
    assert (first, upright) not in pairs | fade_pairs
    assert (upright, first) not in pairs | fade_pairs


def test_with_edge_paths_a_roof_and_then_a_screen_level_with_it_are_alike_both_ways_round(
    tmp_path: Path,
) -> None:
    """A roof from x = 0 to 5 m, a screen at x = 7 m level with it that ends half a metre
    beside the way and a roof from 9 to 19 m, the source and the listener a millimetre
    above their plane (second_order, pressure up to 500 Hz, no share of the surfaces'
    sizes). With the switch on (EarlyStage._edge_paths) the level is the same both ways
    round, to 0.001 dB up to 500 Hz: the paths over a top and then the screen's upright
    end past the end's top, which went on past it there, were 0.02 dB from it. The
    sizes are off (simulation.scattering.from_size): the closure's paths over three
    edges take, through their lower paths, the share of the size of each surface they
    meet from the point before it from the source on, which is not the same both ways
    round. With the sizes on the level is 0.039 0.031 0.024 0.017 dB higher from the
    listener's end at 63 to 500 Hz, and without the closure the same both ways round."""
    extent = edge_diffraction.EXTENT
    screen = [[(7.0, 0.0, -extent), (7.0, extent, -extent), (7.0, extent, 0.0), (7.0, 0.0, 0.0)]]
    far = [[(x + 9.0, y, z) for x, y, z in quad] for quad in edge_diffraction.barrier_quads(10.0)]
    quads = edge_diffraction.barrier_quads(5.0) + screen + far
    source, listener = (-10.0, 0.5, 1e-3), (25.0, 0.5, 1e-3)
    simulation = {
        "early": {"diffraction": "second_order", "coherent_max_band_hz": 500},
        "scattering": {"from_size": False},
    }
    levels = []
    for way, (a, b) in enumerate(((source, listener), (listener, source))):
        room = edge_diffraction._room(tmp_path, f"roof_{way}", quads, a, b, simulation)
        room.scene.simulation.early._edge_paths = True
        levels.append(edge_diffraction.whole_early_stage(room))
    np.testing.assert_allclose(levels[1][:4], levels[0][:4], atol=1e-3)


def test_with_edge_paths_the_roof_and_the_screen_turned_are_heard_alike(tmp_path: Path) -> None:
    """The scene of the test above turned 46 degrees about the x axis, and 90 degrees about
    the y axis, with the source and the listener turned with it (no share of the
    surfaces' sizes, as there): with the switch on (EarlyStage._edge_paths) the whole
    early stage is the unturned scene's within 1e-4 dB up to 500 Hz, both ways round.
    Whether paths over two edges go on past the end of an edge at a corner depends on
    how the edges at the corner cross the path's other edge
    (EdgeDiffraction._goes_past), not on which way is up: taken by how much each edge
    rises from the corner, the paths over the first roof's edge and then the screen's
    upright end went on past the end's top from 45 degrees on, and the level there was
    8.2 dB below the unturned scene's at 63 Hz. With the sizes on each turn is the
    unturned scene's from the same end too, and from the listener's end 0.039 dB higher
    at 63 Hz (the test above)."""
    extent = edge_diffraction.EXTENT
    screen = [[(7.0, 0.0, -extent), (7.0, extent, -extent), (7.0, extent, 0.0), (7.0, 0.0, 0.0)]]
    far = [[(x + 9.0, y, z) for x, y, z in quad] for quad in edge_diffraction.barrier_quads(10.0)]
    quads = edge_diffraction.barrier_quads(5.0) + screen + far
    simulation = {
        "early": {"diffraction": "second_order", "coherent_max_band_hz": 500},
        "scattering": {"from_size": False},
    }
    c, s = np.cos(np.radians(46.0)), np.sin(np.radians(46.0))
    turns = {
        "none": np.eye(3),
        "about x": np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]),
        "about y": np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]),
    }
    levels = {}
    for name, turn in turns.items():

        def turned(point, turn=turn) -> tuple:
            return tuple(float(v) for v in np.einsum("ij,j->i", turn, point))

        moved = [[turned(point) for point in quad] for quad in quads]
        ends = turned((-10.0, 0.5, 1e-3)), turned((25.0, 0.5, 1e-3))
        for way, (a, b) in enumerate((ends, ends[::-1])):
            label = f"turned_{name.replace(' ', '_')}_{way}"
            room = edge_diffraction._room(tmp_path, label, moved, a, b, simulation)
            room.scene.simulation.early._edge_paths = True
            levels[name, way] = edge_diffraction.whole_early_stage(room)[:4]
    for key, level in levels.items():
        np.testing.assert_allclose(level, levels["none", 0], rtol=0.0, atol=1e-4, err_msg=str(key))


def test_with_edge_paths_the_level_steps_little_where_a_path_leaves_a_corner_past_an_end(
    tmp_path: Path,
) -> None:
    """A long screen with its top at z = 0 and, 10 m behind it, a screen from y = 0 on
    with its top at z = -1 m (free field), the source at (-10, 0.5, 2) and the listener at
    (15, 0.5, z) for z from -1.5045 to -1.5005 m, a millimetre apart, the way the path
    over the first top and then the second screen's upright end crosses the end's top
    (second_order, pressure up to 500 Hz). With the switch on (EarlyStage._edge_paths)
    no such path goes on past that end, the upright crossing the first top more than the
    second top does (EdgeDiffraction._goes_past), and its share falls to nothing on the
    end itself (EdgeDiffraction._pair_waves): the level steps by no more than 0.01 dB a
    millimetre up to 500 Hz, and it is the same both ways round within 0.001 dB. Where
    the path was left out past the end and kept whole on it, the level stepped there by
    1.34 dB at 63 Hz."""
    far = edge_diffraction.EXTENT
    upright = [[(10.0, 0.0, -far), (10.0, far, -far), (10.0, far, -1.0), (10.0, 0.0, -1.0)]]
    quads = edge_diffraction.screen_quads(0.0) + upright
    simulation = {"early": {"diffraction": "second_order", "coherent_max_band_hz": 500}}
    source = (-10.0, 0.5, 2.0)
    levels = []
    for z in (-1.5045, -1.5035, -1.5025, -1.5015, -1.5005):
        listener = (15.0, 0.5, z)
        ways = []
        for way, (a, b) in enumerate(((source, listener), (listener, source))):
            room = edge_diffraction._room(tmp_path, f"corner_{z}_{way}", quads, a, b, simulation)
            room.scene.simulation.early._edge_paths = True
            ways.append(edge_diffraction.whole_early_stage(room)[:4])
        np.testing.assert_allclose(ways[1], ways[0], rtol=0.0, atol=1e-3, err_msg=str(z))
        levels.append(ways[0])
    assert np.abs(np.diff(levels, axis=0)).max() < 0.01


def _ledger(d: EdgeDiffraction, name: str) -> dict:
    """The rows of the edge diffraction's record of the paths over one edge ("single") or
    two ("double") it evaluated last (EdgeDiffraction.chains), by key
    (edge_paths.key_tuples)."""
    return {key: i for i, key in enumerate(edge_paths.key_tuples(d.chains[name]["key"]))}


def _of_direct(d: EdgeDiffraction, waves: np.ndarray) -> np.ndarray:
    """``waves`` (..., B, M) in the first band, each over the direct sound of the w scene
    in free field, averaged over the band's frequencies."""
    k = d.wavenumber[0]
    distance = np.sqrt(np.sum(np.subtract(LISTENER, SOURCE) ** 2))
    direct = np.exp(-1j * k * distance) / (np.sqrt(4.0 * np.pi) * distance)
    return np.mean(waves[..., 0, :] / direct, axis=-1)


def _singles_count_alike(got: dict) -> int:
    """Each of the edge diffraction's paths over one edge (``got``, from
    :func:`_captured`, with edge_paths) that the fade has among its paths over one edge
    with terms, and on no way with edges in a row, counts its terms as the fade's does;
    how many those are."""
    chains = got["singles"]["chains"]
    index = {key: i for i, key in enumerate(_chain_keys(chains))}
    at = {int(i): j for j, i in enumerate(chains["terms"]["chain"])}
    single, d = got["single"], got["fade"].d
    in_line = set(single["in_line"].tolist())
    record = d.chains["single"]
    compared = 0
    for key, r in _ledger(d, "single").items():
        if r in in_line or at.get(index.get(key, -1)) is None:
            continue
        counted = chains["terms"]["counted"][at[index[key]]]
        np.testing.assert_array_equal(counted, record["counted"][r], err_msg=str(key))
        compared += 1
    return compared


def test_with_edge_paths_a_wave_lit_where_something_else_blocks_its_path_counts(
    tmp_path: Path,
) -> None:
    """In the w scene (second_order), the path over the roof's edge at x = 0 (E0) has its
    wave off the roof on the lit side of that wave's boundary. With the screen's top at
    0.62 m the wave's specular path, off the roof, is missed: its leg after the roof
    crosses the screen's plane below the top (from 0.6 m up). With the switch on
    (EarlyStage._edge_paths) it is a path the early stage follows (EdgeFade.in_class,
    found or not), and the wave counts there as with the top at 0.5 m, where the path is
    found: the path over E0 carries -0.8004+0.1529j of the direct sound at 63 Hz in both
    (BTM -0.7992+0.1501j, DESIGN.md section 6.1), its wave off the roof
    -0.4681+0.0711j. With the switch off that wave counts with the top at 0.5 m only.
    With the switch on, each of the edge diffraction's paths over one edge counts its
    terms as the fade's path with its key does (EdgeDiffraction._count)."""
    quads = edge_diffraction.barrier_quads(9.0)
    total = {}
    for top in (0.5, 0.62):
        for on in (False, True):
            screen = edge_diffraction.screen_quads(10.0, top)
            room = _rigid_room(tmp_path, f"w_{top}_{on}", quads + screen, SOURCE, LISTENER)
            room.scene.simulation.early._edge_paths = on
            got = _captured(room)
            d = got["fade"].d
            r = _ledger(d, "single")[((_edge(d.edges, 0.0, 0.0),), ((), ()))]
            record = d.chains["single"]
            waves = _of_direct(d, record["waves"][r])
            np.testing.assert_allclose(waves[1], -0.4681 + 0.0711j, atol=1e-4)
            counted = record["counted"][r]
            assert counted.tolist() == [True, on or top == 0.5, True]
            total[top, on] = np.sum(waves * counted)
            if on:
                assert _singles_count_alike(got) >= 3
    for key in ((0.5, False), (0.5, True), (0.62, True)):
        np.testing.assert_allclose(total[key], -0.8004 + 0.1529j, atol=1e-4)


def test_with_edge_paths_a_path_over_two_edges_counts_each_pair_of_waves_where_it_is_there(
    tmp_path: Path,
) -> None:
    """In the w scene (second_order) with the screen's top at 0.05 m, the path over the
    screen's top from the source's image in the roof is not there (it would reflect off
    the roof past its far edge F; it is there from 0.0526 m up). The path over the
    roof's edge at x = 0 and the top, D(E0, E), has its wave off the roof at E0 lit,
    which continues that path. With the switch off (EarlyStage._edge_paths) its terms
    of that wave count only where that path is there, at 0.055 m and not at 0.05 m;
    with it on they count at both, all nine pairs of waves, as the path over the two
    edges is there at both."""
    quads = edge_diffraction.barrier_quads(9.0)
    for top in (0.05, 0.055):
        for on in (False, True):
            screen = edge_diffraction.screen_quads(10.0, top)
            room = _rigid_room(tmp_path, f"w_{top}_{on}", quads + screen, SOURCE, LISTENER)
            room.scene.simulation.early._edge_paths = on
            got = _pairs_captured(room)
            d = got["fade"].d
            pair = (_edge(d.edges, 0.0, 0.0), _edge(d.edges, 10.0, top))
            out, w = _ed_pair(got, *pair)
            assert out["lit1"][w, 1]
            assert (out["has1"][w, 1] >= 0) == (top > 0.0526)
            counted = d.chains["double"]["counted"][_ledger(d, "double")[pair, ((), (), ())]]
            assert counted.all() == (on or top > 0.0526), counted
            if on:
                _counted_alike(got)


@pytest.mark.parametrize("max_order", [1, 2])
def test_with_edge_paths_a_wave_whose_path_has_more_reflections_than_max_order_counts_nowhere(
    tmp_path: Path, max_order: int
) -> None:
    """In the w scene (first_order) with the screen's top at 0.62 m, the path over the
    top from the source's image in the roof has its waves off the screen's faces on
    the dark side of their boundaries; their specular paths, off the roof and the
    screen, cannot be (the listener lies behind the screen's plane from the source's
    image), with two reflections. With the switch on (EarlyStage._edge_paths) those
    waves count only where the early stage follows paths of two reflections
    (max_order 2, EdgeDiffraction.top): with max_order 1 the path is not one the early
    stage would follow, on either side of its boundary, and its waves count on neither.
    With the switch off they count on the dark side whatever the order."""
    quads = edge_diffraction.barrier_quads(9.0) + edge_diffraction.screen_quads(10.0, 0.62)
    for on in (False, True):
        source = {"position": list(SOURCE)}
        name = f"w_{max_order}_{on}"
        room = _grouped_room(tmp_path, name, [("hard", quads)], "first_order", source, LISTENER)
        room.scene.simulation.early.max_order = max_order
        room.scene.simulation.early._edge_paths = on
        got = _captured(room)
        d = got["fade"].d
        assert d.top == max_order
        key = ((_edge(d.edges, 10.0, 0.62),), ((_plane(d.model, 2, 0.0),), ()))
        counted = d.chains["single"]["counted"][_ledger(d, "single")[key]]
        assert counted.tolist() == [True] + [not on or max_order == 2] * 2
        if on:
            _singles_count_alike(got)


def test_with_edge_paths_a_path_over_a_low_screen_off_the_floor_counts_by_its_own_key(
    tmp_path: Path, monkeypatch
) -> None:
    """The floor and the screen 0.3 m high of
    test_a_path_over_a_low_screen_off_the_floor_after_it_counts_as_the_edge_diffraction_s,
    with the switch on (EarlyStage._edge_paths): the path over the screen's top that
    reflects off the floor after it has its incident wave on the dark side of its
    boundary, and that wave's specular path, off the floor, is found. The terms count by
    whether that path is one the early stage follows, as it is, not by the side it was
    found on: they all count, as without the switch, and the fade's path with that key
    keeps the found path as its wave's (without the switch it drops it as not the
    term's own, EdgeDiffraction._own_paths, which is not called now). The fade's paths
    over one edge count alike."""
    floor = [[(-60.0, -300.0, 0.0), (60.0, -300.0, 0.0), (60.0, 300.0, 0.0), (-60.0, 300.0, 0.0)]]
    screen = [[(20.0, -300.0, 0.0), (20.0, 300.0, 0.0), (20.0, 300.0, 0.3), (20.0, -300.0, 0.3)]]
    room = _grouped_room(
        tmp_path,
        "floor",
        [("hard", floor + screen)],
        "first_order",
        {"position": [0.0, 0.0, 2.0]},
        (30.0, 0.0, 2.0),
    )
    room.scene.simulation.early._edge_paths = True

    def refuse(*args, **kwargs):
        raise AssertionError("_own_paths with edge_paths")

    monkeypatch.setattr(EdgeDiffraction, "_own_paths", refuse)
    got = _captured(room)
    d = got["fade"].d
    key = ((_edge(d.edges, 20.0, 0.3),), ((), (_plane(d.model, 2, 0.0),)))
    assert d.chains["single"]["counted"][_ledger(d, "single")[key]].all()
    chains = got["singles"]["chains"]
    i = _chain_keys(chains).index(key)
    (j,) = np.flatnonzero(chains["terms"]["chain"] == i)
    assert chains["terms"]["found"][j, 0] >= 0
    assert chains["terms"]["counted"][j].all()
    assert _singles_count_alike(got) >= 2


def _l_room(mode: str, on: bool, max_order: int = 2) -> Room:
    """The L-shaped room of test_both_sides_in_a_room (a reflection off the floor or the
    ceiling on either side of the room's inner corner), ``max_order``, the paths over the
    corner in ``mode`` with reflections on both sides, with the switch ``on``."""
    scene = {
        "geometry": {
            "floor_plan": [[0, 0], [10, 0], [10, 4], [4, 4], [4, 10], [0, 10]],
            "height": 3.0,
        },
        "materials": {"m": {"absorption": [0.3] * 8, "scattering": 0.0}},
        "default_material": "m",
        "sources": [{"name": "s", "position": [8.0, 2.0, 1.5]}],
        "listeners": [{"name": "l", "position": [2.0, 8.0, 1.5]}],
        "simulation": {
            "ir_length_s": 0.5,
            "early": {
                "max_order": max_order,
                "diffraction": mode,
                "diffraction_reflections": "both_sides",
            },
            "late": {"rays": 1000, "batches": 1},
            "seed": 1,
        },
    }
    room = Room.from_scene(Scene.model_validate(scene))
    room.scene.simulation.early._edge_paths = on
    return room


def _single_captured(room: Room) -> dict:
    """What the simulation of ``room`` (one source, one listener) has of the edge
    diffraction's paths over one edge: the edge diffraction (``d``), what
    EdgeDiffraction._single gives (``single``) and what EdgeDiffraction._term_core gives
    it (``term``; with edge_paths the fade's paths over one edge take it too)."""
    got: dict = {}
    single, core = EdgeDiffraction._single, EdgeDiffraction._term_core
    inside = []

    def keep(self, *args, **kwargs):
        inside.append(True)
        try:
            got["single"] = single(self, *args, **kwargs)
        finally:
            inside.pop()
        got["d"] = self
        return got["single"]

    def keep_core(self, *args, **kwargs):
        out = core(self, *args, **kwargs)
        if inside:
            got["term"] = out
        return out

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(EdgeDiffraction, "_single", keep)
        patch.setattr(EdgeDiffraction, "_term_core", keep_core)
        simulate(room, threads=1)
    return got


@pytest.mark.parametrize("max_order", [2, 3])
def test_with_edge_paths_the_waves_that_cannot_be_count_by_their_side_and_order(
    max_order: int,
) -> None:
    """In the L-shaped room (first_order), the paths over the inner corner with a
    reflection off the floor or the ceiling on either side have their source side or
    their listener side behind the plane of one of the corner's faces: their waves off
    that face cannot be (EdgeDiffraction._term_core's cannot). With the switch on
    (EarlyStage._edge_paths) those count as with it off, by the side of their boundary
    their paths are found on (EdgeDiffraction._count), where the early stage follows
    paths with their reflections (``max_order``), and on neither side where it does not:
    the paths with a reflection on either side and off the face, three, at max_order 2."""
    counted, cannot = {}, {}
    for on in (False, True):
        got = _single_captured(_l_room("first_order", on, max_order))
        counted[on], cannot[on] = got["single"]["counted"], got["term"]["cannot"]
    np.testing.assert_array_equal(cannot[True], cannot[False])
    d, kind = got["d"], got["single"]["c"]["kind"]
    assert d.top == max_order
    three = cannot[True] & (kind == 3)[:, None]
    assert (three & counted[False]).sum() >= 10
    fewer = cannot[True] & (kind < 3)[:, None]
    assert (fewer & counted[False]).sum() >= 10
    np.testing.assert_array_equal(counted[True][fewer], counted[False][fewer])
    if max_order == 2:
        assert not counted[True][three].any()
    else:
        np.testing.assert_array_equal(counted[True][three], counted[False][three])


def test_with_edge_paths_a_wave_off_a_roof_its_source_lies_in_counts_by_its_side(
    tmp_path: Path,
) -> None:
    """In the w scene with the source in the plane of the roof, 10 m before its edge at
    x = 0 (E0; second_order), the waves off both of E0's faces cannot be on its paths
    (EdgeDiffraction._term_core's cannot): in that plane the source is its own image in
    the roof, and the wave off the roof runs along the incident wave's way. On the path
    over E0 with a reflection before it, the wave off the roof is lit and its path is not
    found. With the switch on (EarlyStage._edge_paths) it counts by that side, as with
    the switch off, on neither, though its path is in the model class
    (EdgeDiffraction._count). The fade's paths over one edge count alike."""
    quads = edge_diffraction.barrier_quads(9.0) + edge_diffraction.screen_quads(10.0, 0.63)
    for on in (False, True):
        room = _rigid_room(tmp_path, f"roof_{on}", quads, (-10.0, 0.0, 0.0), LISTENER)
        room.scene.simulation.early._edge_paths = on
        got = _single_captured(room)
        c, term = got["single"]["c"], got["term"]
        e0 = _edge(got["d"].edges, 0.0, 0.0)
        assert term["cannot"][c["edge"] == e0][:, 1:].all()
        (r,) = np.flatnonzero((c["edge"] == e0) & (c["kind"] == 1))
        assert term["lit"][r].tolist() == [True, True, False]
        assert not got["single"]["counted"][r, 1]
    assert _singles_count_alike(_captured(room)) >= 3


def test_with_edge_paths_a_wave_off_a_face_its_source_is_behind_counts_by_its_order(
    tmp_path: Path, monkeypatch
) -> None:
    """In the w scene with the wall behind the source (first_order, the screen's top at
    0.63 m), the path over the wall's top has its wave off the wall's far face, which the
    source is behind, on the dark side of its boundary: that reflection cannot be, and
    it is not found. The face's plane is the near face's (the wall is thin), and the
    path off that plane is the one found for the wave off the near face. With the switch
    on (EarlyStage._edge_paths) the wave counts by its order, one reflection, which the
    early stage follows (max_order 3, EdgeDiffraction._classed), as it counts with the
    switch off, on the dark side of its boundary where its path is not found."""
    quads = edge_diffraction.barrier_quads(9.0) + edge_diffraction.screen_quads(10.0, 0.63)
    calls = []
    classed_of = EdgeDiffraction._classed

    def keep(self, listener, paths, edge, phi_s, planes, found, max_delay_s):
        out = classed_of(self, listener, paths, edge, phi_s, planes, found, max_delay_s)
        calls.append((edge, planes, found, out))
        return out

    monkeypatch.setattr(EdgeDiffraction, "_classed", keep)
    counted = {}
    for on in (False, True):
        source = {"position": list(SOURCE)}
        groups = [("hard", quads + _WALL_BEHIND)]
        room = _grouped_room(tmp_path, f"wall_{on}", groups, "first_order", source, LISTENER)
        room.scene.simulation.early._edge_paths = on
        got = _single_captured(room)
        top = _edge(got["d"].edges, -11.0, 5.0)
        (r,) = np.flatnonzero(got["single"]["c"]["edge"] == top)
        assert got["single"]["c"]["kind"][r] == 0
        assert got["term"]["lit"][r].tolist() == [True, True, False]
        assert not got["term"]["cannot"][r].any()
        counted[on] = got["single"]["counted"][r]
    assert got["d"].top == 3
    (edge, planes, found, out), *_ = calls
    (r,) = np.flatnonzero((edge == top) & (np.sum(planes >= 0, axis=(1, 2)) == 0))
    assert found[r, 1] >= 0 and found[r, 2] == -1
    assert out[r].all()
    assert counted[True].all() and counted[False].all()


def _outdoor_scene(source, listeners, geometry: dict, atmosphere=None, **early) -> Scene:
    """An outdoor scene over hard ground with the ``geometry`` given (barriers,
    buildings, a model file), the source ``source`` and the ``listeners``, in
    ``atmosphere``: the early stage's image sources up to max_order 1 with the edge
    diffraction in first_order, and the ``early`` settings given."""
    ground = {"extent": [[-60.0, -60.0], [90.0, 60.0]], "sky": 20.0}
    data = {
        "geometry": {"ground": ground, **geometry},
        "materials": {"hard": {"absorption": [0.02] * 8, "scattering": 0.0}},
        "default_material": "hard",
        "sources": [{"name": "s", "position": list(source)}],
        "listeners": [{"name": f"l{k}", "position": list(p)} for k, p in enumerate(listeners)],
        "simulation": {
            "seed": 1,
            "ir_length_s": 0.3,
            "early": {
                "method": "image_sources",
                "max_order": 1,
                "diffraction": "first_order",
                "rows": "edges",
                **early,
            },
            "late": {"rays": 200},
        },
    }
    if atmosphere is not None:
        data["atmosphere"] = atmosphere
    return Scene.model_validate(data)


def test_with_edge_paths_outdoors_a_wave_off_a_roof_after_another_counts_by_the_order(
    tmp_path: Path,
) -> None:
    """Outdoors over hard ground, max_order 1 (first_order, the switch on,
    EarlyStage._edge_paths): a building 6 m high (x 0..10) with the source 1 m over its
    flat roof, and a thin level canopy 8 m up (x 15..25) with the listener under it. The
    path off the roof and over the canopy's near edge has its wave off the canopy's top
    coming to the top from behind; its specular path, off the roof and the canopy, two
    reflections off planes that are neither the ground nor upright walls, is not one
    the early stage follows with max_order 1 (EdgeDiffraction._followed counts orders as
    early.held does: the ground's bounces free, top = max_order), and the wave counts
    nowhere. Before, it counted on both sides, as the early stage's candidates go up to
    two planes (the ground's copies of the reflections off the building's walls). The
    fade's paths over one edge count alike."""
    obj = tmp_path / "canopy.obj"
    obj.write_text("v 15 -10 8\nv 25 -10 8\nv 25 10 8\nv 15 10 8\nf 1 2 3 4\n")
    building = {"name": "a", "footprint": [[0, -10], [10, -10], [10, 10], [0, 10]], "height": 6}
    geometry = {"buildings": [building], "file": str(obj), "up_axis": "z"}
    scene = _outdoor_scene((5.0, 0.0, 7.0), [(20.0, 0.0, 4.0)], geometry)
    room = Room.from_scene(scene)
    room.scene.simulation.early._edge_paths = True
    got = _captured(room)
    fade = got["fade"]
    d, model = fade.d, fade.model
    assert d.top == 1
    assert max(fade.candidates) == 2
    edge = _edge(d.edges, 15.0, 8.0)
    roof, canopy = _plane(model, 2, 6.0), _plane(model, 2, 8.0)
    ground, wall, other = _plane(model, 2, 0.0), _plane(model, 0, 10.0), _plane(model, 0, 0.0)
    assert model.geometric_plane[d.edges.plane[edge]].tolist() == [canopy, canopy]
    sequences = np.array(
        [[roof, canopy], [ground, wall], [roof, -1], [wall, other], [ground, -1], [canopy, ground]]
    )
    followed = d._followed(sequences)
    assert followed.tolist() == [False, True, True, False, True, False]
    counted = d.chains["single"]["counted"][_ledger(d, "single")[((edge,), ((roof,), ()))]]
    assert counted.tolist() == [True, False, False]
    assert _singles_count_alike(got) >= 3


def test_with_edge_paths_in_a_breath_of_wind_the_paths_over_edges_are_still_air_s(
    monkeypatch,
) -> None:
    """Outdoors over hard ground with a barrier 4 m high 15 m from the source (the scene
    of test_a_breath_of_wind_behind_a_barrier_is_still_air), the switch on
    (EarlyStage._edge_paths): in a wind of 0.01 m/s the edge diffraction and the edge
    fade take the plane sequences the early stage tests in still air (the ground's
    bounces counting for no order, simulate._edge_candidates), whose specular paths
    their paths over edges count by, while the early stage itself tests the straight
    ones of the wind (without the ground's copies of the reflections off the barrier,
    with max_order 1). The paths over edges are then those of still air, which the
    weather layer bends: the level behind the barrier, in the middle and near its end,
    is within 0.02 dB of still air's at 63 Hz (it was 2.3 dB below, with the wave off
    the barrier's face of the path over its top with the ground before and after it
    counting nowhere in wind), and within the bounds of that test elsewhere."""
    listeners = ((40.0, 0.0, 1.5), (40.0, 18.0, 1.5))
    barrier = {"name": "screen", "path": [[15, -20], [15, 20]], "height": 4}
    breath = {"wind": {"speed_m_s": 0.01, "direction_deg": 0}}
    seen: dict = defaultdict(list)
    init, find = EdgeFade.__init__, early_stage.find_paths

    def keep_init(self, diffraction, candidates, *args, **kwargs):
        seen["fade"].append([np.array(seqs) for seqs in candidates])
        seen["top"].append(diffraction.top)
        return init(self, diffraction, candidates, *args, **kwargs)

    def keep_find(model, source, listener, candidates, **kwargs):
        seen["early"].append([np.array(seqs) for seqs in candidates])
        return find(model, source, listener, candidates, **kwargs)

    monkeypatch.setattr(EdgeFade, "__init__", keep_init)
    monkeypatch.setattr(early_stage, "find_paths", keep_find)
    levels = []
    for atmosphere in (None, breath):
        scene = _outdoor_scene(
            (0.0, 0.0, 1.0),
            listeners,
            {"barriers": [barrier]},
            atmosphere,
            diffraction_reflections="both_sides",
        )
        room = Room.from_scene(scene)
        room.scene.simulation.early._edge_paths = True
        result = simulate(room, threads=1)
        levels.append([10 * np.log10(total_energy(result["s", f"l{k}"].early)) for k in range(2)])
    assert seen["top"] == [1, 1]
    still, windy = seen["fade"]
    for a, b in zip(still, windy, strict=True):
        np.testing.assert_array_equal(a, b)
    # The ground's copies of the reflection off the barrier: tested in still air only.
    assert len(still[1]) == 2
    for a, b in zip(seen["early"][0], still, strict=True):
        np.testing.assert_array_equal(a, b)
    assert len(seen["early"][-1]) == 1
    np.testing.assert_array_equal(seen["early"][-1][0], still[0])
    step = np.subtract(levels[1], levels[0])
    assert np.all(np.abs(step[:, 0]) <= 0.02), step
    assert np.all(np.abs(step) <= np.where(np.arange(8) < 6, 0.2, 0.02)), step


def test_with_edge_paths_a_wave_counts_by_its_path_s_class_or_by_its_side() -> None:
    """With edge_paths, EdgeDiffraction._count counts each wave of a path over one edge by
    whether its path is in the model class (``classed``), whether the wave is lit or its
    path found, near an end that fades or not; but the rows ``as_found`` (on ways with
    edges in a row and at corners) count by the side of their boundaries their paths are
    found on, as without it, and the reflections that cannot be (``cannot``) count by
    that side where their paths are in the class and on neither side where they are not.
    Without ``classed`` it raises ValueError."""
    lit = np.array(
        [
            [True, True, False],
            [True, False, False],
            [True, True, False],
            [False, True, False],
            [True, False, False],
            [True, False, False],
        ]
    )
    found = np.array([[0, -1, -1], [0, 1, -1], [0, -1, 2], [0, -1, -1], [0, -1, -1], [0, -1, -1]])
    near = np.array([False, False, False, True, False, False])
    cannot = np.zeros((6, 3), dtype=bool)
    cannot[2, 2] = cannot[3, 1] = cannot[4, 2] = cannot[5, 1] = True
    as_found = np.array([False, True, False, False, False, False])
    classed = np.array(
        [
            [False, True, False],
            [False, True, False],
            [False, True, True],
            [True, True, False],
            [True, False, False],
            [True, True, False],
        ]
    )
    main = EdgeDiffraction._count(
        SimpleNamespace(edge_paths=False), (lit,), (found,), near=near, cannot=(cannot,)
    )
    assert main.tolist() == [
        [True, False, True],
        [True, False, True],
        [True, False, False],
        [True, False, True],
        [True, True, True],
        [True, True, True],
    ]
    d = SimpleNamespace(edge_paths=True)
    counted = EdgeDiffraction._count(
        d, (lit,), (found,), near=near, cannot=(cannot,), classed=(classed,), as_found=as_found
    )
    assert counted.tolist() == [
        [False, True, False],
        [True, False, True],
        [False, True, False],
        [True, False, False],
        [True, False, False],
        [True, True, False],
    ]
    with pytest.raises(ValueError, match="classed"):
        EdgeDiffraction._count(d, (lit,), (found,), near=near, cannot=(cannot,))


def test_with_edge_paths_a_wave_over_two_edges_that_cannot_be_counts_by_its_side_and_class() -> (
    None
):
    """With edge_paths, EdgeDiffraction._count counts each wave of a path over two edges at
    each edge by whether its path is in the model class there (``classed``), but the
    reflections that cannot be at an edge (``cannot``) by the side of their boundary
    their paths are found on there too where the class has them, as without edge_paths,
    and on neither side where it does not; the waves over both edges count where they
    count at each edge, but not where both are lit on the paths ``exact``."""
    lit1 = np.array([[True, True, False], [True, False, True]])
    has1 = np.array([[0, -1, -1], [0, -1, -1]])
    lit2 = np.array([[True, False, False], [True, True, False]])
    has2 = np.array([[0, -1, 2], [0, 1, -1]])
    cannot1 = np.array([[False, False, True], [False, True, True]])
    cannot2 = np.array([[False, True, True], [False, False, False]])
    classed1 = np.array([[True, False, True], [True, True, False]])
    classed2 = np.array([[True, False, True], [True, False, True]])
    exact = np.array([False, True])
    lit, has, cannot = (lit1, lit2), (has1, has2), (cannot1, cannot2)
    both_lit = lit1[:, :, None] & lit2[:, None, :] & exact[:, None, None]
    main = EdgeDiffraction._count(
        SimpleNamespace(edge_paths=False), lit, has, cannot=cannot, exact=exact
    )
    sides = (lit1 == (has1 >= 0), lit2 == (has2 >= 0))
    np.testing.assert_array_equal(main, sides[0][:, :, None] & sides[1][:, None, :] & ~both_lit)
    d = SimpleNamespace(edge_paths=True)
    counted = EdgeDiffraction._count(
        d, lit, has, cannot=cannot, exact=exact, classed=(classed1, classed2)
    )
    at1 = np.array([[True, False, True], [True, True, False]])
    at2 = np.array([[True, False, False], [True, False, True]])
    np.testing.assert_array_equal(counted, at1[:, :, None] & at2[:, None, :] & ~both_lit)


#: BTM's paths of the w scene (each edge over its own extent; its paths over one edge and
#: over two, DESIGN.md section 6.1's BTM rows) with the screen's top at 0.599, 0.601,
#: 0.665, 0.668 and 0.8 m, by name (:func:`_w_name`): each one's pressure over the
#: free-field direct sound at 63 and 125 Hz, averaged over each band's frequencies.
_BTM_W = {
    0.599: {
        "S": (1.0, 1.0),
        "Sr": (0.9919 - 0.0972j, 0.9775 - 0.1919j),
        "E0<S": (-0.7992 + 0.1501j, -0.7337 + 0.2554j),
        "E0<Sx": (-0.0070 + 0.0006j, 0.0022 + 0.0013j),
        "E<S": (-0.3703 - 0.0011j, -0.3655 + 0.0390j),
        "E<Sr": (-0.4342 - 0.0178j, -0.4507 + 0.0437j),
        "E0E<S": (0.3408 - 0.0253j, 0.3242 - 0.0920j),
        "E0E<Sx": (0.0029 + 0.0001j, -0.0009 - 0.0007j),
        "FE0<S": (0.0001 + 0.0005j, 0.0001 - 0.0002j),
        "FE0<Sx": (0.0031 - 0.0003j, -0.0011 - 0.0005j),
        "FE<S": (-0.1078 + 0.1651j, -0.0274 + 0.1351j),
        "FE<Sx": (-0.0719 + 0.0199j, 0.0314 + 0.0058j),
        "EE0<S": (0.0036 - 0.0008j, -0.0013 - 0.0004j),
        "EE0<Sr": (0.0030 - 0.0012j, -0.0012 - 0.0000j),
    },
    0.601: {
        "S": (1.0, 1.0),
        "E0<S": (-0.7992 + 0.1501j, -0.7337 + 0.2554j),
        "E0<Sx": (-0.0070 + 0.0006j, 0.0022 + 0.0013j),
        "E<S": (-0.3706 - 0.0014j, -0.3659 + 0.0386j),
        "E<Sr": (0.5574 - 0.1153j, 0.5263 - 0.1486j),
        "E0E<S": (0.3412 - 0.0251j, 0.3247 - 0.0918j),
        "E0E<Sx": (0.0029 + 0.0001j, -0.0009 - 0.0007j),
        "FE0<S": (0.0001 + 0.0005j, 0.0001 - 0.0002j),
        "FE0<Sx": (0.0031 - 0.0003j, -0.0011 - 0.0005j),
        "FE<S": (-0.1071 + 0.1649j, -0.0269 + 0.1348j),
        "FE<Sx": (-0.0717 + 0.0200j, 0.0313 + 0.0057j),
        "EE0<S": (0.0036 - 0.0008j, -0.0013 - 0.0004j),
        "EE0<Sr": (0.0030 - 0.0012j, -0.0012 - 0.0000j),
    },
    0.665: {
        "S": (1.0, 1.0),
        "E0<S": (-0.7992 + 0.1501j, -0.7337 + 0.2554j),
        "E0<Sx": (-0.0070 + 0.0006j, 0.0022 + 0.0013j),
        "E<S": (-0.3803 - 0.0105j, -0.3799 + 0.0259j),
        "E<Sr": (0.5464 - 0.1241j, 0.5098 - 0.1594j),
        "E0E<S": (0.3571 - 0.0163j, 0.3472 - 0.0859j),
        "E0E<Sx": (0.0028 + 0.0009j, -0.0009 - 0.0011j),
        "FE0<S": (0.0001 + 0.0005j, 0.0001 - 0.0002j),
        "FE0<Sx": (0.0031 - 0.0003j, -0.0011 - 0.0005j),
        "FE<S": (-0.0878 + 0.1594j, -0.0108 + 0.1243j),
        "FE<Sx": (-0.0648 + 0.0230j, 0.0283 + 0.0023j),
        "EE0<S": (0.0036 - 0.0009j, -0.0013 - 0.0004j),
        "EE0<Sr": (0.0029 - 0.0013j, -0.0012 + 0.0000j),
    },
    0.668: {
        "S": (1.0, 1.0),
        "E<S": (-0.3808 - 0.0110j, -0.3805 + 0.0253j),
        "E<Sr": (0.5459 - 0.1245j, 0.5090 - 0.1599j),
        "E0E<S": (-0.4522 + 0.1325j, -0.3992 + 0.1766j),
        "E0E<Sx": (-0.0038 - 0.0001j, 0.0012 + 0.0010j),
        "FE<S": (-0.0870 + 0.1591j, -0.0101 + 0.1238j),
        "FE<Sx": (-0.0645 + 0.0231j, 0.0282 + 0.0022j),
    },
    0.8: {
        "S": (1.0, 1.0),
        "E<S": (-0.4011 - 0.0303j, -0.4092 - 0.0017j),
        "E<Sr": (0.5230 - 0.1427j, 0.4745 - 0.1824j),
        "E0E<S": (-0.4237 + 0.1462j, -0.3600 + 0.1845j),
        "E0E<Sx": (-0.0039 + 0.0009j, 0.0013 + 0.0004j),
        "FE<S": (-0.0542 + 0.1482j, 0.0162 + 0.1032j),
        "FE<Sx": (-0.0524 + 0.0277j, 0.0226 - 0.0032j),
    },
}


def _w_name(points: np.ndarray, top: float) -> str:
    """The name of a path of the w scene with the screen's top at ``top``, from its
    ``points`` (the source, where it reflects and where it meets edges, the listener):
    the edges it goes over in turn (E0 the roof's edge at x = 0, F its edge at x = 9, E
    the screen's top) with each reflection after the first edge in its place (r off the
    roof, x off the screen's face towards the source), "<S", and the reflections before
    the first edge; a path over no edge is S and its reflections."""
    names = []
    for x, _, z in np.asarray(points)[1:-1]:
        on_roof, at_screen = np.isclose(z, 0.0, atol=1e-6), np.isclose(x, 10.0, atol=1e-6)
        if on_roof and np.isclose(x, 0.0, atol=1e-6):
            names.append("E0")
        elif on_roof and np.isclose(x, 9.0, atol=1e-6):
            names.append("F")
        elif at_screen and np.isclose(z, top, atol=1e-6):
            names.append("E")
        elif on_roof and 0.0 < x < 9.0:
            names.append("r")
        elif at_screen and z < top:
            names.append("x")
        else:
            raise AssertionError(f"a point of no edge or face: {(x, z)}")
    first = next((i for i, name in enumerate(names) if name[0].isupper()), len(names))
    if first == len(names):
        return "S" + "".join(names)
    return "".join(names[first:]) + "<S" + "".join(names[:first])


def _w_paths(
    tmp_path: Path, top: float, mode: str = "first_order", coherent=500, wall: bool = False
):
    """The paths of the whole early stage of the w scene with the screen's top at ``top``
    (``mode``, image sources, pressure up to ``coherent`` Hz), with the wall behind the
    source for ``wall``, with the switch on (EarlyStage._edge_paths), and the room."""
    quads = edge_diffraction.barrier_quads(9.0) + edge_diffraction.screen_quads(10.0, top)
    if wall:
        quads += _WALL_BEHIND
    early = {"diffraction": mode, "method": "image_sources", "coherent_max_band_hz": coherent}
    name = f"w_{top}_{mode}_{coherent}_{wall}"
    room = edge_diffraction._room(tmp_path, name, quads, SOURCE, LISTENER, {"early": early})
    room.scene.simulation.early._edge_paths = True
    return early_paths(room, threads=1), room


def _w_rows(tmp_path: Path, top: float, mode: str = "first_order") -> dict:
    """The paths over at most two edges of the whole early stage of the w scene with the
    screen's top at ``top`` (:func:`_w_paths`, pressure up to 500 Hz), one for each name
    (:func:`_w_name`), by name: each one's pressure over the free-field direct sound at
    63 and 125 Hz, averaged over each band's frequencies. The closure's paths over three
    edges (EdgeFade._closure) are left out: it gives a path over three edges once for
    each of its parts that carries a cut (an edge and a wave of it), so their names
    come more than once."""
    paths, room = _w_paths(tmp_path, top, mode)
    frequencies, _ = band_frequencies(bands="octave")
    k = 2.0 * np.pi * frequencies[:2] / room.speed_of_sound()  # (2, M)
    length = float(np.linalg.norm(np.subtract(LISTENER, SOURCE)))
    direct = np.exp(-1j * k * length) / (np.sqrt(4.0 * np.pi) * length)
    late = np.exp(-1j * k[None] * paths.distance_m[:, None, None])
    pressure = np.sqrt(paths.energy[:, :2, None]) * paths.spectrum[:, :2] * late
    names = [_w_name(points, top) for points in paths.points]
    rows = {}
    for name, value in zip(names, np.mean(pressure / direct, axis=2), strict=True):
        if sum(letter in "EF" for letter in name.split("<")[0]) <= 2:
            assert name not in rows, names
            rows[name] = value
    return rows


@pytest.mark.parametrize("top", sorted(_BTM_W))
def test_with_edge_paths_the_w_scene_s_paths_are_btm_s_term_by_term(
    tmp_path: Path, top: float
) -> None:
    """In the w scene (first_order, pressure up to 500 Hz) with the switch on
    (EarlyStage._edge_paths), on both sides of the boundary at 0.600 m (where the leg of
    the path off the roof after its reflection meets the screen's top) and of that at
    0.667 m (where the way from the roof's edge at x = 0 to the listener meets it), and
    at 0.8 m, each path over at most two edges is there once and is BTM's (_BTM_W)
    within 0.02 of the direct sound at 63 and 125 Hz (the closure's paths over three
    edges, which BTM to second order does not have, leave them as they are: the test
    below): the paths over one edge each module evaluates, D(E0, E) and
    D(F, E), which the fade evaluates here, and the path off the screen and then over
    the roof's far edge and the screen's top (FE<Sx), which is the fade's alone; but
    D(F, E) (FE<S) within 0.025, 0.021 off at 63 Hz at 0.599 and 0.601, as the edge
    diffraction's own has it (DESIGN.md section 6.1). Up to 0.667 m there is the path
    over the roof's edge at x = 0, off the screen's foot and back over that edge
    (E0xE0<S), which BTM does not have, and BTM has the path over the roof's far edge
    and then along the roof over the other (FE0<S, in the roof's plane, 0.0005 of the
    direct sound), which the paths here do not."""
    rows, btm = _w_rows(tmp_path, top), _BTM_W[top]
    assert set(rows) - set(btm) == ({"E0xE0<S"} if top < 0.667 else set())
    assert set(btm) - set(rows) == ({"FE0<S"} if top < 0.667 else set())
    for name in set(rows) & set(btm):
        tolerance = 0.025 if name == "FE<S" else 0.02
        np.testing.assert_allclose(rows[name], btm[name], rtol=0.0, atol=tolerance, err_msg=name)


def test_with_edge_paths_the_closure_leaves_the_paths_over_two_edges_as_they_are(
    tmp_path: Path, monkeypatch
) -> None:
    """The w scene with the screen's top at 0.599 m (first_order, pressure up to 500 Hz),
    with the switch on (EarlyStage._edge_paths): the closure's paths over three edges
    (EdgeFade._closure, 13 here that carry the floor, three names of them more than once,
    and 4 more in their fade under the floor, over CLOSURE_FLOOR_FADE: floor_weights) are
    rows of their own in the bands that add in pressure, and there the paths over at
    most two edges (14, all of them over the floor) are the same, bit for bit, as
    without the closure (in the bands that add in energy the closure's pieces join the
    waves of the paths it closes)."""
    floor = _free_floor(SOURCE, LISTENER)
    paths = {}
    for closed in (True, False):
        if not closed:
            monkeypatch.setattr(EdgeFade, "_closure", lambda self, *args: None)
        folder = tmp_path / str(closed)
        folder.mkdir()
        paths[closed] = _w_paths(folder, 0.599)[0]
    rows = {}
    for closed, found in paths.items():
        names = [_w_name(points, 0.599) for points in found.points]
        more = np.array(
            [sum(letter in "EF" for letter in name.split("<")[0]) > 2 for name in names]
        )
        loud = found.energy.max(axis=1) >= floor
        three = [name for name, over in zip(names, more & loud, strict=True) if over]
        assert len(three) == (13 if closed else 0)
        assert len(set(three)) == (8 if closed else 0)
        assert np.sum(more & ~loud) == (4 if closed else 0)
        rows[closed] = np.flatnonzero(~more)
        assert loud[rows[closed]].all()
    assert len(rows[True]) == len(rows[False]) == 14
    coherent = paths[True].spectrum.shape[1]
    for name in ("order", "edge", "distance_m", "energy", "spectrum"):
        ours, theirs = getattr(paths[True], name), getattr(paths[False], name)
        if name == "energy":
            ours, theirs = ours[:, :coherent], theirs[:, :coherent]
        np.testing.assert_array_equal(ours[rows[True]], theirs[rows[False]], err_msg=name)
    for i, j in zip(rows[True], rows[False], strict=True):
        np.testing.assert_array_equal(paths[True].points[i], paths[False].points[j])


@pytest.mark.parametrize("where", ["w_0.5", "w_0.62", "w_0.668", "w_0.62_energy", "garden"])
def test_with_edge_paths_who_evaluates_a_path_over_edges_changes_no_number(
    tmp_path: Path, monkeypatch, where: str
) -> None:
    """In the w scene (pressure up to 500 Hz, or every band in energy) and in the street
    example's garden (the car at x = -41.61 m), with the switch on
    (EarlyStage._edge_paths), first_order and second_order give the same paths: in
    second_order the edge diffraction evaluates the paths over two edges without
    planes, D(E0, E) and D(F, E) in the w scene, in first_order the fade does
    (EdgeFade._double_rows; in the garden some of them on two ways), each path as the
    edge diffraction's own, with its points, faces, reflections' cosines and energy,
    bit for bit in the bands that add in pressure, and its spectrum there, however many
    paths each module takes together (EdgeDiffraction._spectrum). In the other bands
    within 1e-12 of its energy (the waves take their pieces in another order):
    the edge diffraction's paths that carry less than the floor before the fade's
    pieces join their waves stay, with their pieces, until the fade's join leaves out
    those that still do (EdgeDiffraction.apply without the floor, EdgeFade.join). The
    fade evaluates every path over one edge or two here (EdgeFade._bounded leaves none
    out): it leaves out some the edge diffraction evaluates in second_order, whose
    pieces join the waves of the paths kept in the bands that add in energy (up to
    6.3e-7 of their energy at 0.5 m). With every band in energy at 0.62 m there are 15
    paths both ways that carry the floor: 8 over at most two edges and 7 of the
    closure's over three (EdgeFade._closure), and one more of the closure's in its fade
    under the floor (floor_weights, over CLOSURE_FLOOR_FADE). Without the closure there
    were 13, five of them some 45 m long that carry less than the floor once the
    closure's pieces have joined their waves (it gives them to the waves of the paths
    over two edges it closes) and go: among them D(E, E0), the edge diffraction's in
    second_order, which carries less than the floor before the fade's pieces join its
    waves and, without the closure, more after."""

    def run(mode: str):
        if where == "garden":
            room = Room.from_scene(_garden_scene(mode))
            room.scene.simulation.early._edge_paths = True
            return early_paths(room, threads=1)
        top, coherent = float(where.split("_")[1]), None if where.endswith("energy") else 500
        return _w_paths(tmp_path, top, mode, coherent)[0]

    _bound_leaves_none_out(monkeypatch)
    first, second = run("first_order"), run("second_order")
    if where == "w_0.62_energy":
        floor = _free_floor(SOURCE, LISTENER)
        for paths in (first, second):
            assert len(paths) == 16 and np.sum(paths.energy.max(axis=1) >= floor) == 15
    np.testing.assert_array_equal(first.order, second.order)
    np.testing.assert_array_equal(first.edge, second.edge)
    np.testing.assert_array_equal(first.distance_m, second.distance_m)
    for name in ("points", "faces", "cosines"):
        for ours, theirs in zip(getattr(first, name), getattr(second, name), strict=True):
            np.testing.assert_array_equal(ours, theirs, err_msg=name)
    coherent = 0
    if first.spectrum is not None:
        np.testing.assert_array_equal(first.spectrum, second.spectrum)
        coherent = first.spectrum.shape[1]
    np.testing.assert_array_equal(first.energy[:, :coherent], second.energy[:, :coherent])
    np.testing.assert_allclose(first.energy, second.energy, rtol=1e-12, atol=0.0)


def _floor_captured(run) -> dict:
    """What the early stage ``run()`` gives (``paths``, one source and one listener) has:
    the keyword arguments simulate gives EdgeDiffraction.apply (``given``), the paths it
    returns (``out``, with their ``energy`` as they come out of it) and those it returns
    with the floor (``floored``, from the same inputs); its ``unfloored``
    (EdgeDiffraction.unfloored as it returns); the ``floor`` EdgeFade.join takes and
    how many paths the fade gives it (``count``); how many pieces have no row (-1) at
    each Clusters.resolve (``rowless``); and, for each path over edges the floor's fade
    weighs in the fade (floor_weights in EdgeFade.join and EdgeFade._floored), the most
    it carries in a band before the fade, the share of it the fade leaves it and whether
    it is one of the closure's, which fade in over a narrower band (EdgeFade.join)
    (``weighed``)."""
    got: dict = {"rowless": [], "weighed": []}
    apply, join, resolve = EdgeDiffraction.apply, EdgeFade.join, Clusters.resolve

    def keep_weights(energy, floor, closure=None):
        weight = floor_weights(energy, floor, closure)
        if closure is None:
            closure = np.zeros(len(weight), dtype=bool)
        got["weighed"].append((energy.max(axis=1, initial=0.0), weight, closure))
        return weight

    def keep_apply(self, listener, paths, max_delay_s, **kwargs):
        got["floored"] = apply(self, listener, paths, max_delay_s)
        got["out"] = apply(self, listener, paths, max_delay_s, **kwargs)
        got.update(given=kwargs, energy=got["out"].energy.copy(), unfloored=self.unfloored)
        return got["out"]

    def keep_join(self, paths, terms):
        got.update(floor=terms["floor"], count=terms["count"])
        return join(self, paths, terms)

    def keep_resolve(self, count):
        rows = [part["rows"] for part in self._parts] + [rows for rows, _ in self._alone]
        got["rowless"].append(int(sum(np.sum(r < 0) for r in rows)))
        return resolve(self, count)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(EdgeDiffraction, "apply", keep_apply)
        patch.setattr(EdgeFade, "join", keep_join)
        patch.setattr(Clusters, "resolve", keep_resolve)
        patch.setattr(edge_fade, "floor_weights", keep_weights)
        got["paths"] = run()
    return got


def _bound_leaves_none_out(patch) -> None:
    """With ``patch`` (a pytest MonkeyPatch), the fade seeks every path over two edges
    (:func:`_cone_leaves_none_out`) and evaluates every path over one edge or two, and
    every lower path the closure takes (EdgeFade._bounded keeps them all)."""
    _cone_leaves_none_out(patch)
    patch.setattr(
        EdgeFade,
        "_bounded",
        lambda self, bound, chain, count, margin, listener: np.ones(count, dtype=bool),
    )


def _cone_leaves_none_out(patch) -> None:
    """With ``patch`` (a pytest MonkeyPatch), the fade seeks every path over two edges:
    the cone of each (EdgeFade._pair_cone) is inf, so EdgeFade._sought leaves none out."""
    patch.setattr(
        EdgeFade,
        "_pair_cone",
        lambda self, listener, chain_edges, *args: np.full(
            (len(chain_edges), *self.d.wavenumber.shape), np.inf
        ),
    )


def _free_floor(source, listener) -> float:
    """The floor of the paths over edges kept at ``listener`` with the source at ``source``
    (EdgeFade._floor): MIN_RELATIVE_ENERGY of the direct sound in free field."""
    squared = float(np.sum(np.subtract(listener, source) ** 2))
    return diffraction.MIN_RELATIVE_ENERGY / (4.0 * np.pi * squared)


def test_with_edge_paths_the_floor_waits_for_the_fade_s_pieces(tmp_path: Path, monkeypatch) -> None:
    """The w scene with the screen's top at 0.62 m (second_order, every band in energy),
    with the switch on (EarlyStage._edge_paths): the edge diffraction keeps its paths
    over edges that carry less than the floor, with their pieces, until the fade's
    pieces have joined their waves (EdgeDiffraction.apply without the floor), and the
    fade's join weighs those and its own with the floor's fade (EdgeFade.join,
    floor_weights): those that carry less than the bottom of the fade go, and the
    others keep the share of their energy it gives (all of it at or over the floor);
    the closure's rows fade in so from the floor over CLOSURE_FLOOR_FADE. No piece is
    without its path when the waves give the paths their energy. The path over the
    screen's top and then back over the roof's edge at x = 0 (D(E, E0), 45 m) carries
    less than the floor before the fade's pieces join (4.5e-9 in its loudest band, the
    floor 1.3e-8).
    Without the closure (EdgeFade._closure) it carries more after (5.3e-8): it stays.
    With it, whose pieces go to the waves of the paths over two edges it closes, it
    carries 1.9e-10 after, under the bottom of the fade (half the floor): it goes. The paths
    some 600 m long over the far ends of the edges carry less after too: they go."""
    for closed in (True, False):
        if not closed:
            monkeypatch.setattr(EdgeFade, "_closure", lambda self, *args: None)
        folder = tmp_path / str(closed)
        folder.mkdir()
        got = _floor_captured(lambda folder=folder: _w_paths(folder, 0.62, "second_order", None)[0])
        out, paths, floor = got["out"], got["paths"], got["floor"]
        assert got["given"] == {"floored": False}
        assert got["rowless"] and not any(got["rowless"])
        owner, rows = got["unfloored"]
        assert owner is out
        np.testing.assert_array_equal(rows, np.flatnonzero(out.edge >= 0))
        below = rows[got["energy"][rows].max(axis=1) < floor]
        names = [_w_name(points, 0.62) for points in paths.points]
        near = below[out.distance_m[below] < 100.0]
        assert "EE0<S" in [_w_name(out.points[r], 0.62) for r in near]
        assert ("EE0<S" in names) is not closed
        if not closed:
            assert paths.energy[names.index("EE0<S")].max() > floor
        over = paths.edge >= 0
        top, weight, ours = (np.concatenate(part) for part in zip(*got["weighed"], strict=True))
        stays = weight > 0.0
        bottom = np.where(ours, floor / CLOSURE_FLOOR_FADE, floor / FLOOR_FADE)
        assert (top[stays] >= bottom[stays]).all()
        assert not (top[~stays] >= bottom[~stays]).any()
        assert bool(ours.any()) is closed
        np.testing.assert_array_equal(
            np.sort(paths.energy[over].max(axis=1)), np.sort(top[stays] * weight[stays])
        )
        long = below[out.distance_m[below] > 600.0]
        assert len(long) >= 10
        final = {tuple(np.ravel(points)) for points in paths.points}
        assert not {tuple(np.ravel(out.points[r])) for r in long} & final


def test_with_edge_paths_the_join_floors_the_edge_diffraction_s_paths_where_the_fade_has_none(
    tmp_path: Path, monkeypatch
) -> None:
    """A thin screen alone with its top at 0.62 m (the w scene without the roof; every
    band in energy), with the switch on (EarlyStage._edge_paths): in second_order the
    fade has no paths of its own but the closure's (EdgeFade._closure), two over the
    top, the screen's foot 300 m down and the top again (626 m), whose energy is all in
    their pieces (every band adds in energy here), and its join still leaves out those
    and the edge diffraction's paths over edges that carry less than the floor (those
    over the screen's far ends), so that first_order, where the fade gives the paths
    over two edges, ends with the same paths: the direct sound, there over the top, and
    the path over the top. Their energies are the edge diffraction's, but for the
    closure's pieces in their waves (within 1e-9 of them). That is with the fade
    evaluating every lower path the closure takes (EdgeFade._bounded leaving none out);
    with the bound the closure leaves those two out, so the fade has no paths at all,
    and its join floors the edge diffraction's paths the same: the same paths, their
    energies within 1e-9 of those with the closure's pieces."""
    closure = []
    closed, bounded_of = EdgeFade._closure, EdgeFade._bounded

    def keep(self, *args):
        rows = closed(self, *args)
        closure.append(rows)
        return rows

    monkeypatch.setattr(EdgeFade, "_closure", keep)
    _bound_leaves_none_out(monkeypatch)

    def run(mode: str):
        early = {"diffraction": mode, "method": "image_sources", "coherent_max_band_hz": None}
        quads = edge_diffraction.screen_quads(10.0, 0.62)
        name = f"screen_{mode}"
        room = edge_diffraction._room(tmp_path, name, quads, SOURCE, LISTENER, {"early": early})
        room.scene.simulation.early._edge_paths = True
        return early_paths(room, threads=1)

    got = _floor_captured(lambda: run("second_order"))
    out, paths, floor = got["out"], got["paths"], got["floor"]
    (rows_closed,) = closure
    assert got["count"] == len(rows_closed["distance"]) == 2
    np.testing.assert_allclose(rows_closed["distance"], 626.258, rtol=0.0, atol=1e-3)
    assert not rows_closed["energy"].any()
    rows = got["unfloored"][1]
    low = rows[~(out.energy[rows].max(axis=1) >= floor)]
    assert len(low) >= 3
    keep = np.setdiff1d(np.arange(len(out)), low)
    np.testing.assert_array_equal(paths.distance_m, out.distance_m[keep])
    # The closure's pieces join the waves of the paths they close (1e-9 of their energy).
    np.testing.assert_allclose(paths.energy, out.energy[keep], rtol=1e-8, atol=0.0)
    assert [_w_name(points, 0.62) for points in paths.points] == ["S", "E<S"]
    first = run("first_order")
    np.testing.assert_array_equal(first.distance_m, paths.distance_m)
    np.testing.assert_allclose(first.energy, paths.energy, rtol=1e-12, atol=0.0)
    closure.clear()
    monkeypatch.setattr(EdgeFade, "_bounded", bounded_of)
    tmp_path = tmp_path / "bounded"
    tmp_path.mkdir()
    bounded = _floor_captured(lambda: run("second_order"))
    assert closure == [None] and bounded["count"] == 0
    np.testing.assert_array_equal(bounded["paths"].distance_m, paths.distance_m)
    np.testing.assert_allclose(bounded["paths"].energy, paths.energy, rtol=1e-9, atol=0.0)


@pytest.mark.parametrize("where", ["pressure", "energy", "garden"])
def test_without_the_floor_the_edge_diffraction_returns_its_paths_below_it_too(
    tmp_path: Path, where: str
) -> None:
    """The w scene with the screen's top at 0.62 m (second_order, pressure up to 500 Hz,
    or every band in energy) and the street example's garden (the car at x = -41.61 m,
    second_order, every band in pressure), with the switch on (EarlyStage._edge_paths):
    EdgeDiffraction.apply without the floor returns what it returns with it and, where
    some bands add in energy, its paths over edges that carry less than the bottom of
    the floor's fade, in their places by arrival (EdgeDiffraction.unfloored names its
    paths over edges), and all the energy of those in the fade, which with the floor
    keep the share floor_weights gives; with every band in pressure their energy is all
    they will have, and it leaves them out as with the floor."""

    def run():
        if where == "garden":
            room = Room.from_scene(_garden_scene("second_order"))
            room.scene.simulation.early._edge_paths = True
            return early_paths(room, threads=1)
        return _w_paths(tmp_path, 0.62, "second_order", 500 if where == "pressure" else None)[0]

    got = _floor_captured(run)
    out, floored = got["out"], got["floored"]
    assert got["given"] == {"floored": False}
    weight = np.ones(len(out))
    if where == "garden":
        assert got["unfloored"] is None
        keep = np.arange(len(out))
    else:
        rows = got["unfloored"][1]
        low = rows[~(got["energy"][rows].max(axis=1) >= got["floor"] / FLOOR_FADE)]
        assert len(low) >= 10
        keep = np.setdiff1d(np.arange(len(out)), low)
        weight[rows] = floor_weights(got["energy"][rows], got["floor"])
    assert len(keep) == len(floored)
    for name in ("order", "delay_s", "distance_m", "direction", "energy", "edge", "spectrum"):
        ours, theirs = getattr(out, name), getattr(floored, name)
        if name == "energy":
            ours = ours * weight[:, None]
        if theirs is None:
            assert ours is None
        else:
            np.testing.assert_array_equal(ours[keep], theirs, err_msg=name)
    for name in ("points", "faces", "cosines"):
        ours, theirs = getattr(out, name), getattr(floored, name)
        assert len(ours) == len(out) or not ours
        for i, value in zip(keep if ours else [], theirs, strict=True):
            np.testing.assert_array_equal(ours[i], value, err_msg=name)


def test_simulate_early_paths_and_maps_give_the_paths_the_floor_fades_to_the_wind(
    monkeypatch,
) -> None:
    """simulate(), early_paths() and coverage_map() give the paths bent by the wind and
    the temperature each listener's paths over edges that the floor fades out
    (_Diffraction.faded, Refraction.plan's faded) with the switch on
    (EarlyStage._edge_paths), and none with it off: the barrier and the shed of
    tests/test_barriers_in_wind.py's who-asks test in wind, first_order, with what
    Refraction._listener takes recorded and the parabolic equation not run. Each of
    them gives some such paths."""
    from test_barriers_in_wind import scene as windy_scene

    from acoustic_spaces.engine import parabolic, refracted
    from acoustic_spaces.engine.coverage import coverage_map
    from acoustic_spaces.scene import Coverage

    seen = []
    listener_of = refracted.Refraction._listener

    def listener(self, k, at, straight, paths, cutoff, faded=None):
        seen.append((len(paths), faded if faded is None else (faded, np.asarray(paths.edge))))
        return listener_of(self, k, at, straight, paths, cutoff, faded)

    def march(frequencies, speed, impedance, zs, ranges, heights, top, **options):
        return np.ones((len(np.atleast_1d(frequencies)), len(ranges)), dtype=complex)

    monkeypatch.setattr(refracted.Refraction, "_listener", listener)
    monkeypatch.setattr(parabolic, "march", march)
    monkeypatch.delenv("ACOUSTIC_SPACES_EDGE_PATHS", raising=False)
    building = {
        "name": "shed",
        "footprint": [[-25, -5], [-35, -5], [-35, 5], [-25, 5]],
        "height": 6,
    }
    listeners = ((40.0, 0.0, 1.5), (30.0, 60.0, 1.5))
    for switch in (False, True):
        room = Room.from_scene(
            windy_scene(listeners=listeners, buildings=[building], diffraction="first_order")
        )
        assert room.scene.simulation.early._edge_paths is False
        room.scene.simulation.early._edge_paths = switch
        calls = [
            lambda room=room: simulate(room, threads=1),
            lambda room=room: early_paths(room, listener="l1", threads=1),
            lambda room=room: coverage_map(room, settings=Coverage(spacing=60.0, rays=200)),
        ]
        for call in calls:
            call()
            assert seen
            given = [entry for _, entry in seen]
            if not switch:
                assert given == [None] * len(seen)
            else:
                for count, (faded, edge) in seen:
                    assert faded.dtype == bool and len(faded) <= count
                    assert np.all(edge[: len(faded)][faded] >= 0)
                assert any(faded.any() for faded, _ in given)
            seen.clear()


def test_with_edge_paths_the_paths_over_edges_under_the_floor_ask_for_no_runs_in_wind(
    monkeypatch,
) -> None:
    """The barrier and the shed of tests/test_barriers_in_wind.py's who-asks test in wind
    (second_order, its first two listeners), with the switch on (EarlyStage._edge_paths)
    and the parabolic equation recorded, not run: some paths over edges come to the
    weather under the floor, which its fade keeps in part (floor_weights), and they keep
    their legs (Refraction._faded): the requests for runs behind barriers and round ends,
    and the runs, are those of the floor as a step. With them in the planning, listener
    1 asked a second time behind the barrier, for three paths over the shed's front edge
    past its end at 0.15 to 0.25 of the floor, and both listeners for two more ways round
    ends: 120 runs and 1520 frequencies for 74 and 948."""
    from test_barriers_in_wind import scene as windy_scene

    from acoustic_spaces.engine import parabolic, refracted

    def run(step: bool) -> tuple[list, list, int]:
        runs, asked = [], []

        def march(frequencies, speed, impedance, zs, ranges, heights, top, **options):
            weather = bool(np.ptp(speed(np.array([0.0, 5.0, 50.0]))) > 0.0)
            count = len(np.atleast_1d(frequencies))
            runs.append((count, tuple(ranges), repr(options.get("obstacles")), weather))
            return np.ones((count, len(ranges)), dtype=complex)

        def barrier(self, request, pressures, parts):
            asked.append(("barrier", request.listener, repr(request.cuts)))
            return place_barrier(self, request, pressures, parts)

        def ends(self, request, pressures, parts):
            asked.append(("ends", request.listener, len(request.ways)))
            return place_ends(self, request, pressures, parts)

        faded = [0]

        def quiet(paths, given):
            out = faded_of(paths, given)
            faded[0] += int(out.sum())
            return out

        with monkeypatch.context() as patch:
            patch.setattr(parabolic, "march", march)
            patch.setattr(refracted.Refraction, "_place_barrier", barrier)
            patch.setattr(refracted.Refraction, "_place_ends", ends)
            patch.setattr(refracted.Refraction, "_faded", staticmethod(quiet))
            if step:

                def weights(energy, floor, closure=None):
                    return (energy.max(axis=1, initial=0.0) >= floor).astype(float)

                patch.setattr(diffraction, "floor_weights", weights)
                patch.setattr(edge_fade, "floor_weights", weights)
            building = {
                "name": "shed",
                "footprint": [[-25, -5], [-35, -5], [-35, 5], [-25, 5]],
                "height": 6,
            }
            listeners = ((40.0, 0.0, 1.5), (30.0, 60.0, 1.5))
            room = Room.from_scene(
                windy_scene(listeners=listeners, buildings=[building], diffraction="second_order")
            )
            room.scene.simulation.early._edge_paths = True
            simulate(room)
        return runs, sorted(asked), faded[0]

    place_barrier = refracted.Refraction._place_barrier
    place_ends = refracted.Refraction._place_ends
    faded_of = refracted.Refraction._faded
    runs, asked, faded = run(step=False)
    runs_step, asked_step, faded_step = run(step=True)
    assert faded >= 10 and faded_step == 0
    assert asked == asked_step
    assert sorted(runs) == sorted(runs_step)
    assert len(runs) == 74 and sum(run[0] for run in runs) == 948


def test_with_edge_paths_the_paths_the_solver_takes_under_the_floor_take_the_wind() -> None:
    """Behind the long barrier of tests/test_row_paths.py's weather test in wind, with
    the solver for whole rows and the switch on (EarlyStage._edge_paths): the solver
    takes the plane's paths over the top down by its share, three of them under the
    floor of the paths over edges, but the floor did not fade those (the diffraction
    tells them before the solver, _Diffraction.faded), so they take the weather's
    effect with the rest of the plane, the same in each band for all of them."""
    from test_row_paths import WINDY
    from test_row_paths import scene as row_scene

    place = {"listener": (40.0, 0.0, 1.5), "band": 500, "barrier_frequencies": 8}
    found = {}
    for wind in (False, True):
        room = Room.from_scene(
            row_scene(**place, rows="solver", atmosphere=WINDY if wind else None)
        )
        room.scene.simulation.early._edge_paths = True
        found[wind] = early_paths(room)
    still, windy = found[False], found[True]
    size = float(np.ptp(room.mesh.vertices, axis=0).max())
    source = np.array(room.scene.sources[0].position, dtype=float)
    floor = energy_floor(np.array(place["listener"]), source, size)
    plane = [i for i in range(len(still)) if abs(still.points[i][-2][1]) < 1e-6]
    under = [i for i in plane if still.edge[i] >= 0 and still.energy[i].max() < floor]
    assert len(plane) >= 5 and len(under) == 3
    again = [
        int(
            np.flatnonzero(
                (windy.edge == still.edge[i]) & (windy.distance_m == still.distance_m[i])
            )[0]
        )
        for i in plane
    ]
    assert len(set(again)) == len(plane) and len(windy) == len(still)
    with np.errstate(divide="ignore", invalid="ignore"):
        effect = windy.energy[again] / still.energy[plane]
    for band in range(effect.shape[1]):
        held = still.energy[plane][:, band] > 0.0
        np.testing.assert_allclose(effect[held, band], effect[held, band][0], rtol=1e-12)
    # The wind does change those under the floor.
    held = still.energy[under] > 0.0
    assert held.any()
    assert np.all(np.abs(10 * np.log10(effect[[plane.index(i) for i in under]][held])) > 0.05)


def test_with_edge_paths_a_path_over_one_edge_of_the_fade_carries_the_terms_that_count(
    tmp_path: Path, monkeypatch
) -> None:
    """The w scene with the wall behind the source (first_order, the screen's top at
    0.63 m, pressure up to 500 Hz), with the switch on (EarlyStage._edge_paths): the fade
    gives the paths over one edge the edge diffraction does not evaluate, each with two
    reflections or more (EdgeFade._single_rows; the edge diffraction evaluates those
    with at most one on each side of the edge that it tries), some of them with terms
    that do not count. Each carries the sum of its terms that count: its energy in the bands
    that add in pressure is that sum's, and its length is its own. The fade evaluates
    every path over one edge here (EdgeFade._bounded leaves none out; with the bound it
    gives 12 of them)."""
    _bound_leaves_none_out(monkeypatch)
    got = []
    rows_of = EdgeFade._single_rows

    def keep(self, listener, paths, singles):
        out = rows_of(self, listener, paths, singles)
        got.append((singles, out))
        return out

    monkeypatch.setattr(EdgeFade, "_single_rows", keep)
    _w_paths(tmp_path, 0.63, wall=True)
    ((singles, out),) = got
    terms = singles["chains"]["terms"]
    coherent = out["spectrum"].shape[1]
    assert (out["order"] >= 2).all()
    edges = singles["chains"]["edge"][terms["chain"]]
    dropped = 0
    for r, (edge, distance) in enumerate(zip(out["edge"], out["distance"], strict=True)):
        # The terms of the paths over that edge that long (one, or a few alike).
        same = np.flatnonzero((terms["distance"] == distance) & (edges == edge))
        waves, counted = terms["waves"][same, :, :coherent], terms["counted"][same]
        pressure = np.sum(waves * counted[:, :, None, None], axis=1)
        energy = np.mean(np.abs(pressure) ** 2, axis=2)
        assert np.isclose(energy, out["energy"][r, :coherent], rtol=1e-12, atol=0.0).all(1).any()
        dropped += bool(np.any(~counted & (np.abs(waves).max(axis=(2, 3)) > 0)))
    assert len(out["edge"]) >= 20 and dropped >= 5


@pytest.mark.parametrize("mode", ["first_order", "second_order"])
@pytest.mark.parametrize("coherent", [500, None], ids=["pressure", "energy"])
def test_with_edge_paths_the_level_steps_little_where_the_leg_off_the_roof_meets_the_top(
    tmp_path: Path, mode: str, coherent
) -> None:
    """The w scene with the screen's top 0.1 mm either side of 0.600 m, where the leg of
    the path off the roof after its reflection meets the screen's top (``mode``,
    pressure up to 500 Hz, or every band in energy), with the switch on
    (EarlyStage._edge_paths): the path off the roof goes, and the path off the roof and
    over the top (E<Sr) takes its place, lit or not, in each module that has it (the
    edge diffraction over one edge, in its own geometry). The whole early stage's level
    steps by less than 0.01 dB in every band (DESIGN.md section 6.1)."""
    levels = []
    for top in (0.5999, 0.6001):
        paths, room = _w_paths(tmp_path, top, mode, coherent)
        length = float(np.linalg.norm(np.subtract(LISTENER, SOURCE)))
        energy = total_energy(paths) * np.exp(room.air_attenuation() * length)
        levels.append(10.0 * np.log10(energy * 4.0 * np.pi * length**2))
    np.testing.assert_allclose(levels[1], levels[0], rtol=0.0, atol=0.01)


def test_with_edge_paths_the_level_steps_little_10_micrometres_either_side_of_a_cut(
    tmp_path: Path,
) -> None:
    """The w scene with the screen's top 10 micrometres either side of 1/6 m, where it
    crosses the way from the roof's far edge to the listener (first_order, pressure up to
    500 Hz), with the switch on (EarlyStage._edge_paths). The path over the roof's edges
    is cut there by the test of its legs, whose rays start a ray offset (0.1 mm here) off
    the edges, while the screen's top changes its side exactly at 1/6 m; within reach of
    its boundary the closure takes the top's side from that same test
    (edge_fade._HELD_REACH), so the path over the roof's edges and the closure's part
    over the top do not both count between the two. The whole early stage's level steps
    by less than 0.01 dB in every band (it stepped 7.5 dB at 63 Hz when the top's side was
    exact)."""
    levels = []
    for top in (1.0 / 6.0 - 1e-5, 1.0 / 6.0 + 1e-5):
        paths, room = _w_paths(tmp_path, top)
        length = float(np.linalg.norm(np.subtract(LISTENER, SOURCE)))
        energy = total_energy(paths) * np.exp(room.air_attenuation() * length)
        levels.append(10.0 * np.log10(energy * 4.0 * np.pi * length**2))
    np.testing.assert_allclose(levels[1], levels[0], rtol=0.0, atol=0.01)


def test_with_edge_paths_the_path_over_both_edges_takes_the_jump_of_the_one_over_the_first(
    tmp_path: Path,
) -> None:
    """The w scene with the screen's top 0.5 mm either side of 0.667 m, where the way from
    the roof's edge at x = 0 to the listener meets the screen's top (first_order,
    pressure up to 500 Hz), with the switch on (EarlyStage._edge_paths): the path over
    that edge (E0<S) goes, and the path over it and then the top (E0E<S, D(E0, E), the
    fade's here) steps by what it was, within 0.002 of the direct sound at 63 and 125 Hz
    (its geometric wave at the top continues E0<S, DESIGN.md section 5, B2)."""
    before, after = _w_rows(tmp_path, 0.6665), _w_rows(tmp_path, 0.6675)
    assert "E0<S" in before and "E0<S" not in after
    jump = after["E0E<S"] - before["E0E<S"]
    np.testing.assert_allclose(jump, before["E0<S"], rtol=0.0, atol=2e-3)
    assert abs(before["E0<S"][0]) > 0.8


#: A wall in the plane y = -6 m on the side x < 0, its upright end at x = 0, and a
#: barrier in the plane y = 6 m with its top along x at z = 3 m: the wall's end and the
#: barrier's top cross.
_CROSSED = [
    [(-40.0, -6.0, -40.0), (0.0, -6.0, -40.0), (0.0, -6.0, 10.0), (-40.0, -6.0, 10.0)],
    [(-40.0, 6.0, -40.0), (40.0, 6.0, -40.0), (40.0, 6.0, 3.0), (-40.0, 6.0, 3.0)],
]
#: The listener of the crossed scene, behind the barrier.
_CROSSED_LISTENER = (-10.0, 10.0, 0.0)


def _crossed_room(
    folder: Path, x: float, mode: str, swapped: bool = False, sizes: bool = True
) -> Room:
    """The crossed scene (_CROSSED) with the source at (``x``, -2, 0) in front of the
    wall and the listener behind the barrier, or the other way round for ``swapped``:
    image sources, the paths over edges in ``mode``, pressure up to 500 Hz, with the
    switch on (EarlyStage._edge_paths), and with the share of the surfaces' sizes only
    for ``sizes`` (simulation.scattering.from_size)."""
    source, listener = (x, -2.0, 0.0), _CROSSED_LISTENER
    if swapped:
        source, listener = listener, source
    simulation = {
        "early": {"diffraction": mode, "method": "image_sources", "coherent_max_band_hz": 500},
        "scattering": {"from_size": sizes},
    }
    name = f"crossed_{x}_{mode}_{swapped}_{sizes}"
    room = edge_diffraction._room(folder, name, _CROSSED, source, listener, simulation)
    room.scene.simulation.early._edge_paths = True
    return room


def _crossed_rows(folder: Path, x: float, mode: str) -> dict:
    """The paths of the crossed scene with the source at (``x``, -2, 0)
    (:func:`_crossed_room`) that go over the barrier's top right after the wall: off the
    wall and over the top (T<Sw), and over the wall's end and then the top (WT<S); by
    name, each one's pressure over the free-field direct sound at 63 and 125 Hz,
    averaged over each band's frequencies."""
    room = _crossed_room(folder, x, mode)
    paths = early_paths(room, threads=1)
    frequencies, _ = band_frequencies(bands="octave")
    k = 2.0 * np.pi * frequencies[:2] / room.speed_of_sound()  # (2, M)
    length = float(np.linalg.norm(np.subtract(_CROSSED_LISTENER, (x, -2.0, 0.0))))
    direct = np.exp(-1j * k * length) / (np.sqrt(4.0 * np.pi) * length)
    late = np.exp(-1j * k[None] * paths.distance_m[:, None, None])
    pressure = np.sqrt(paths.energy[:, :2, None]) * paths.spectrum[:, :2] * late
    rows = {}
    for i, points in enumerate(paths.points):
        inner = np.asarray(points)[1:-1]
        if len(inner) != 2 or not np.allclose(inner[1, 1:], (6.0, 3.0)):
            continue
        if len(paths.faces[i]):
            name = "T<Sw"
        elif np.allclose(inner[0, :2], (0.0, -6.0), rtol=0.0, atol=1e-9):
            name = "WT<S"
        else:
            continue
        assert name not in rows
        rows[name] = np.mean(pressure[i] / direct, axis=1)
    return rows


@pytest.mark.parametrize("mode", ["first_order", "second_order"])
def test_with_edge_paths_a_path_over_crossed_edges_takes_the_jump_of_the_one_over_the_second(
    tmp_path: Path, mode: str
) -> None:
    """The crossed scene (_CROSSED, ``mode``, pressure up to 500 Hz) with the source
    0.01 mm either side of where the path off the wall and over the barrier's top (T<Sw)
    meets the wall's end, with the switch on (EarlyStage._edge_paths): that path goes,
    and the path over the wall's end and then the top (WT<S: the fade's in first_order,
    the edge diffraction's in second_order) steps by what it was, within 0.01 % of it at
    63 and 125 Hz. On the end's boundary its wave at the top is curved like the source's
    image's in the wall, across the path and in the plane through the path and the top
    alike, so that the top's distance parameter and the spreading after it are those of
    T<Sw (EdgeDiffraction._pair_waves). The level steps by less than 0.001 dB in every
    band, and it is the same both ways round within 0.01 dB (with the wave curved so
    across the path only, WT<S takes 0.97 to 0.98 of the jump, the level steps by 0.04
    to 0.07 dB and the two ways round are up to 0.035 dB apart)."""
    # Where T<Sw's reflection point is the wall's end: its point on the top divides the
    # way from the source's image (y = -10) to the listener in the ratio of their
    # distances from the top's line, and the leg to it meets the wall's plane a quarter
    # of the way along.
    near, far = np.hypot(16.0, 3.0), np.hypot(4.0, 3.0)
    share = 0.25 * near / (near + far)
    boundary = -share * _CROSSED_LISTENER[0] / (1.0 - share)
    h = 1e-5
    before = _crossed_rows(tmp_path, boundary - h, mode)
    after = _crossed_rows(tmp_path, boundary + h, mode)
    assert "T<Sw" in before and "T<Sw" not in after
    jump = after["WT<S"] - before["WT<S"]
    np.testing.assert_allclose(jump, before["T<Sw"], rtol=1e-4, atol=0.0)
    levels = {}
    for x in (boundary - h, boundary + h):
        for swapped in (False, True):
            room = _crossed_room(tmp_path, x, mode, swapped)
            levels[x, swapped] = edge_diffraction.whole_early_stage(room)
    step = levels[boundary + h, False] - levels[boundary - h, False]
    np.testing.assert_allclose(step, 0.0, atol=1e-3)
    for x in (boundary - h, boundary + h):
        np.testing.assert_allclose(levels[x, True], levels[x, False], rtol=0.0, atol=0.01)


def _garden_waves(x: float) -> dict:
    """The street example's car at x = ``x`` m heard in the garden (:func:`_garden_scene`,
    first_order), with the switch on (EarlyStage._edge_paths): the pressure of each path
    at the frequencies of the 63 Hz band, with the phase of its length, by its first
    edge, its faces and its length in whole 2 m (the paths alike in all three added)."""
    room = Room.from_scene(_garden_scene("first_order", x))
    room.scene.simulation.early._edge_paths = True
    paths = early_paths(room, threads=1)
    frequencies, _ = band_frequencies(bands="octave")
    k = 2.0 * np.pi * frequencies[0] / room.speed_of_sound()  # (M,)
    waves: dict = {}
    for i, faces in enumerate(paths.faces):
        length = float(paths.distance_m[i])
        key = (int(paths.edge[i]), tuple(int(face) for face in faces), round(length / 2.0))
        wave = np.sqrt(paths.energy[i, 0]) * paths.spectrum[i, 0] * np.exp(-1j * k * length)
        waves[key] = waves.get(key, 0.0) + wave
    return waves


def test_with_edge_paths_a_path_over_two_edges_fades_near_a_solid_s_end_as_over_one() -> None:
    """The street example's car crossing x = -43.33333356 m, heard in the garden
    (first_order), with the switch on (EarlyStage._edge_paths): there the path off the
    offices' façade (face 28) and over a house's upright corner (edge 16) leaves the
    façade at its end (edge 10), and the path over the two edges, D(10, 16), takes it
    over. Both touch edge 16 7.8 m below its top, a solid's end that the paths over one
    edge fade at (end_fades), within the reach of that fade at 63 Hz: the path over two
    edges fades there as the path over one edge does, so that its jump is that path's,
    within 2e-3 of it at each frequency of the 63 Hz band (with the paths over two edges
    fading at thin screens' ends only, it was 0.93 of it there)."""
    boundary, h = -43.33333356, 1e-6
    before, after = _garden_waves(boundary - h), _garden_waves(boundary + h)
    single, double = (16, (28,), 38), (10, (), 38)
    assert single not in before and single in after
    jump = after[double] - before[double]
    np.testing.assert_allclose(jump, -after[single], rtol=2e-3, atol=0.0)


def _crossed_pair(folder: Path, x: float, mode: str, swapped: bool) -> np.ndarray:
    """The pressure (B, M: each coherent band's frequencies, with the phase of its length)
    of the path of the crossed scene (:func:`_crossed_room`, the source at (``x``, -2, 0),
    or the listener there for ``swapped``) over the wall's end and the barrier's top with
    no reflection, from the source to the listener."""
    room = _crossed_room(folder, x, mode, swapped)
    paths = early_paths(room, threads=1)
    bands = paths.coherent_bands
    frequencies, _ = band_frequencies(bands="octave")
    k = 2.0 * np.pi * frequencies[:bands] / room.speed_of_sound()  # (B, M)
    found = []
    for i, points in enumerate(paths.points):
        inner = np.asarray(points)[1:-1]
        if len(inner) != 2 or len(paths.faces[i]):
            continue
        end, top = (inner[1], inner[0]) if swapped else (inner[0], inner[1])
        if np.allclose(end[:2], (0.0, -6.0), rtol=0.0, atol=1e-9) and np.allclose(
            top[1:], (6.0, 3.0)
        ):
            late = np.exp(-1j * k * paths.distance_m[i])
            found.append(np.sqrt(paths.energy[i, :bands, None]) * paths.spectrum[i, :bands] * late)
    assert len(found) == 1
    return found[0]


@pytest.mark.parametrize("mode", ["first_order", "second_order"])
def test_with_edge_paths_a_path_over_crossed_edges_is_the_same_both_ways_round(
    tmp_path: Path, mode: str
) -> None:
    """The crossed scene (_CROSSED, ``mode``, pressure up to 500 Hz) with the source at
    x = 1, 3 and 5 m, off the boundaries of the path over the wall's end and then the
    barrier's top, with the switch on (EarlyStage._edge_paths): that path's pressure is the
    same from the listener to the source as from the source to the listener within 1e-8 of
    it at every frequency, and the whole early stage, without the share of the surfaces'
    sizes, within 1e-4 dB in every band. Each edge's distance parameter and the path's
    spreading are the geometric means of the two ways round
    (EdgeDiffraction._pair_waves). Taken one way only (the first edge's for the source's
    wave, the second edge's for the first edge's), the path over these edges at right
    angles is 1.0 to 3.6 % apart both ways round here, and the whole level 0.007 to 0.013
    dB. The sizes are off for the level (simulation.scattering.from_size): the closure's
    paths over three edges take, through their lower paths, the share of the size of each
    surface they meet from the point before it from the source on, which is not the same
    both ways round. With the sizes on the level from the listener's end is 0.0014 dB
    lower at 63 Hz at x = 1 m and 0.0025 dB at 5 m (first_order), and without the closure
    the same both ways round."""
    for x in (1.0, 3.0, 5.0):
        there = _crossed_pair(tmp_path, x, mode, swapped=False)
        back = _crossed_pair(tmp_path, x, mode, swapped=True)
        np.testing.assert_allclose(back, there, rtol=1e-8, atol=0.0)
        levels = [
            edge_diffraction.whole_early_stage(
                _crossed_room(tmp_path, x, mode, swapped, sizes=False)
            )
            for swapped in (False, True)
        ]
        np.testing.assert_allclose(levels[1], levels[0], rtol=0.0, atol=1e-4)


#: A block's corner and a screen in one plane: the block on the side x <= 0, y >= 0 (its
#: front in the plane y = 0, its side in x = 0), and a screen in the plane y = 0 from
#: x = 4 m on; the corner's edge (x = 0) and the screen's end (x = 4 m) are upright.
_IN_PLANE = [
    [(-40.0, 0.0, -40.0), (0.0, 0.0, -40.0), (0.0, 0.0, 10.0), (-40.0, 0.0, 10.0)],
    [(0.0, 0.0, -40.0), (0.0, 40.0, -40.0), (0.0, 40.0, 10.0), (0.0, 0.0, 10.0)],
    [(4.0, 0.0, -40.0), (44.0, 0.0, -40.0), (44.0, 0.0, 10.0), (4.0, 0.0, 10.0)],
]
#: The source in front of the block and the screen, and the listener behind the screen.
_IN_PLANE_SOURCE, _IN_PLANE_LISTENER = (20.4, -8.0, 0.0), (18.0, 8.0, 0.0)


def _in_plane_pairs(folder: Path, swapped: bool, absorption: float) -> dict:
    """The fade's paths over the corner's edge and the screen's end of _IN_PLANE, with no
    reflection, from the source to the listener (from the listener to the source for
    ``swapped``): first_order, image sources, pressure up to 500 Hz, faces of
    ``absorption``, with the switch on (EarlyStage._edge_paths). By the order of the two
    edges from the source to the listener ("corner, end" or "end, corner"), each one's
    pressure (its counted waves) over the free-field direct sound at 63 and 125 Hz,
    averaged over each band's frequencies."""
    source, listener = _IN_PLANE_SOURCE, _IN_PLANE_LISTENER
    if swapped:
        source, listener = listener, source
    early = {"diffraction": "first_order", "method": "image_sources", "coherent_max_band_hz": 500}
    name = f"in_plane_{swapped}_{absorption}"
    room = edge_diffraction._room(
        folder, name, _IN_PLANE, source, listener, {"early": early}, absorption=absorption
    )
    room.scene.simulation.early._edge_paths = True
    found = []
    doubles = EdgeFade._doubles

    def keep(self, *args, **kwargs):
        out = doubles(self, *args, **kwargs)
        found.append((self, out))
        return out

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(EdgeFade, "_doubles", keep)
        early_paths(room, threads=1)
    fade, out = found[-1]
    edges, chains = fade.edges, out["chains"]
    terms = chains["terms"]
    length = float(np.linalg.norm(np.subtract(listener, source)))
    k = fade.d.wavenumber[:2]  # (2, M)
    direct = np.exp(-1j * k * length) / (np.sqrt(4.0 * np.pi) * length)
    names = {0.0: "corner", 4.0: "end"}
    rows = {}
    for i, pair in enumerate(chains["edges"]):
        ends = np.concatenate([edges.start[pair], edges.end[pair]])
        if not np.allclose(ends[:, 1], 0.0) or np.any(chains["key"]["planes"][i] >= 0):
            continue
        x = [float(v) for v in edges.start[pair, 0]]
        if not (set(x) <= set(names) and np.allclose(ends[:, 0], np.tile(x, 2))):
            continue
        ways = np.flatnonzero(terms["chain"] == i)
        counted = terms["counted"][ways][:, :, :, None, None]
        pressure = np.sum(terms["waves"][ways] * counted, axis=(0, 1, 2))[:2]
        order = [names[v] for v in x]
        if swapped:
            order = order[::-1]
        rows[", ".join(order)] = np.mean(pressure / direct, axis=1)
    return rows


def test_with_edge_paths_a_path_over_two_edges_in_one_plane_is_the_same_both_ways_round(
    tmp_path: Path,
) -> None:
    """A block's corner and a screen's end in one plane, with a gap between them
    (_IN_PLANE, faces absorbing 0.1, pressure up to 500 Hz, first_order), with the switch
    on (EarlyStage._edge_paths): each path over the two edges (either order) has the same
    pressure from the source as, taken the other way round, from the listener, within
    1e-9 of it. Its wave comes to the second edge along the plane of that edge's faces,
    where a plane wave's reflection factor is -1 at grazing incidence; the face's
    reflection at the second edge of every path over two edges is taken at the angle of
    the wave on to the listener side, as the path the other way round takes it at its
    first edge (EdgeDiffraction._pair_waves), in the plane and off it alike. Each is at
    most 0.001 of the direct sound at 63 and 125 Hz, and 0 with rigid faces, as BTM's:
    BTM's path over a thin rigid screen's end with the way in or out in the screen's plane
    is 0, its coefficient there being 0 (validation/edge_diffraction.py, _beta). As the
    faces' absorption goes to 0 the pressure goes to the rigid faces': with faces
    absorbing 1e-4 each is at most 1e-5 of the direct sound (a plane wave's factor at
    grazing incidence is -1 for any absorption above 0, and 1 for none)."""
    plain = _in_plane_pairs(tmp_path, False, 0.1)
    swapped = _in_plane_pairs(tmp_path, True, 0.1)
    assert set(plain) == set(swapped) == {"corner, end", "end, corner"}
    for order in plain:
        np.testing.assert_allclose(swapped[order], plain[order], rtol=1e-9, atol=0.0)
        assert np.all(np.abs(plain[order]) <= 1e-3)
    rigid = _in_plane_pairs(tmp_path, False, 0.0)
    assert set(rigid) == {"corner, end", "end, corner"}
    for order, pressure in rigid.items():
        np.testing.assert_allclose(pressure, 0.0, rtol=0.0, atol=1e-12, err_msg=order)
    nearly = _in_plane_pairs(tmp_path, False, 1e-4)
    assert set(nearly) == {"corner, end", "end, corner"}
    for order, pressure in nearly.items():
        assert np.all(np.abs(pressure) <= 1e-5), order
    assert abs(float(edge_diffraction._beta(0.5, 2.0, np.pi, 1.0))) < 1e-12


def test_with_edge_paths_two_edges_a_hair_out_of_one_plane_are_heard_as_in_it(
    tmp_path: Path,
) -> None:
    """The scene of the test above (_IN_PLANE, faces absorbing 0.1, image sources, pressure
    up to 500 Hz) with the screen moved out of the block's front plane by 1e-7 and 1e-5 m
    either way, with the switch on (EarlyStage._edge_paths), first_order and
    second_order: the whole early stage is the same both ways round within 1e-4 dB, and
    within 0.01 dB of the level with the screen in the plane, up to 500 Hz. The face's
    reflection at the second edge is taken the same way in the plane and off it
    (EdgeDiffraction._pair_waves); taken at the angle of the wave from the first edge off
    the plane, the level 1e-7 m off it was 0.95 dB above the level in it at 125 Hz, and
    1.82 dB apart both ways round."""

    def level(offset: float, mode: str, swapped: bool) -> np.ndarray:
        quads = [list(quad) for quad in _IN_PLANE]
        quads[2] = [(x, y + offset, z) for x, y, z in quads[2]]
        source, listener = _IN_PLANE_SOURCE, _IN_PLANE_LISTENER
        if swapped:
            source, listener = listener, source
        early = {"diffraction": mode, "method": "image_sources", "coherent_max_band_hz": 500}
        name = f"off_plane_{offset}_{mode}_{swapped}"
        room = edge_diffraction._room(
            tmp_path, name, quads, source, listener, {"early": early}, absorption=0.1
        )
        room.scene.simulation.early._edge_paths = True
        return edge_diffraction.whole_early_stage(room)[:4]

    for mode in ("first_order", "second_order"):
        in_plane = level(0.0, mode, False)
        np.testing.assert_allclose(level(0.0, mode, True), in_plane, rtol=0.0, atol=1e-4)
        for offset in (1e-7, -1e-7, 1e-5, -1e-5):
            there, back = level(offset, mode, False), level(offset, mode, True)
            np.testing.assert_allclose(back, there, rtol=0.0, atol=1e-4, err_msg=str(offset))
            np.testing.assert_allclose(there, in_plane, rtol=0.0, atol=0.01, err_msg=str(offset))


def _wall_in_line(y: float, on: bool) -> Room:
    """A rigid building 10 m deep outdoors, its wall along y = 0 from x = 10 to 20 m (the
    building on the side y < 0) and 6 m high, the source at (0, ``y``, 1) and the
    listener at (40, ``y``, 1.5): in the wall's plane or just off it; reflections up to
    the first order, the paths over edges in second_order, with the switch ``on``
    (EarlyStage._edge_paths)."""
    scene = {
        "geometry": {
            "ground": {"extent": [[-45, -45], [45, 45]], "sky": 20.0},
            "buildings": [
                {"name": "h", "footprint": [[10, 0], [20, 0], [20, -10], [10, -10]], "height": 6}
            ],
        },
        "materials": {"hard": {"absorption": [0.0] * 8, "scattering": 0.0}},
        "default_material": "hard",
        "sources": [{"name": "s", "position": [0.0, y, 1.0]}],
        "listeners": [{"name": "l", "position": [40.0, y, 1.5]}],
        "simulation": {
            "early": {"max_order": 1, "diffraction": "second_order"},
            "late": {"rays": 1000, "batches": 1},
            "seed": 1,
        },
    }
    room = Room.from_scene(Scene.model_validate(scene))
    room.scene.simulation.early._edge_paths = on
    return room


def _found_otherwise(got: dict) -> set:
    """The edge diffraction's paths over two edges (``got``, from :func:`_pairs_captured`)
    whose geometric waves continue paths over the other edge alone (has) that the fade's
    do not, or the other way round; their pairs of edges."""
    terms, pairs = got["doubles"]["chains"]["terms"], set()
    for out in got["ed"]:
        for w in range(len(out["e1"])):
            pair = (int(out["e1"][w]), int(out["e2"][w]))
            _, ways = _fade_pair(got, (pair, ((), (), ())))
            way = ways[np.flatnonzero(out["rows"] == out["rows"][w]).tolist().index(w)]
            for name in ("has1", "has2"):
                if not np.array_equal(terms[name][way] >= 0, out[name][w] >= 0):
                    pairs.add(pair)
    return pairs


@pytest.mark.parametrize("y", [0.0, 1e-3])
def test_with_edge_paths_the_paths_over_two_edges_by_a_wall_in_line_count_alike_in_both_modules(
    y: float,
) -> None:
    """A wall with the source and the listener in its plane, or a millimetre off it
    (second_order, max_order 1). With the switch on (EarlyStage._edge_paths) each of
    the edge diffraction's paths over two edges counts as the fade's, with the paths
    over the other edge alone that its geometric waves continue (has) alike: the fade
    takes those of the edge diffraction's kinds from its record (EdgeDiffraction.chains,
    EdgeFade._continued_singles). With the switch off it takes them from its own paths
    over one edge, which in the wall's plane the rays find on the other side of it: there
    three paths over two edges have them otherwise."""
    got = _pairs_captured(_wall_in_line(y, True))
    pairs = _counted_alike(got)
    assert len(pairs) >= 5
    # The paths over one edge of the edge diffraction's kinds with terms that count that
    # it does not evaluate (none a millimetre off the wall's plane, five in it): the
    # fade gives none of them (EdgeFade._single_rows), nor any other here.
    fade, singles = got["fade"], got["singles"]
    chains = singles["chains"]
    at = chains["terms"]["chain"]
    sides = np.sum(chains["planes"][at] >= 0, axis=2)
    keys = {name: value[at] for name, value in chains["key"].items()}
    left = fade.covered(sides[:, 0], sides[:, 1]) & ~fade._recorded("single", keys)
    left &= chains["terms"]["counted"].any(axis=1)
    assert left.sum() == (5 if y == 0.0 else 0)
    # The edge diffraction tried those five and left them out (EdgeDiffraction._in_front):
    # they are its own (EdgeFade._theirs), and out.
    tried = fade.d.chains["tried"]
    fates = defaultdict(set)
    for key, fate in zip(edge_paths.key_tuples(tried["key"]), tried["fate"].tolist(), strict=True):
        fates[key].add(fate)
    rows = np.flatnonzero(left)
    for key in _chain_keys({"edge": rows, "key": _subset(keys, rows)}):
        assert _LEFT_OUT in fates[key], key
    assert fade._theirs(chains["planes"][at][rows], _subset(keys, rows)).all()
    assert fade._single_rows(got["listener"], got["paths"], singles) is None
    otherwise = _found_otherwise(_pairs_captured(_wall_in_line(y, False)))
    assert otherwise <= pairs
    assert len(otherwise) == (3 if y == 0.0 else 0)


def test_with_edge_paths_the_fade_takes_no_path_of_the_edge_diffraction_s(
    tmp_path: Path, monkeypatch
) -> None:
    """With the switch on (EarlyStage._edge_paths) the fade evaluates the paths over edges
    the edge diffraction leaves to it each in its own geometry (EdgeFade._chain_terms):
    it nets no terms with the edge diffraction's paths (EdgeFade._combine), makes no
    pieces of its own kind (EdgeFade._pieces) and groups no paths
    (EdgeFade._group_terms). simulate() gives it no paths over edges, and it refuses
    them."""
    for name in ("_combine", "_pieces", "_group_terms"):

        def refuse(*args, name=name, **kwargs):
            raise AssertionError(f"EdgeFade.{name} is called")

        monkeypatch.setattr(EdgeFade, name, refuse)
    fades = []
    terms = EdgeFade.terms

    def keep(self, listener, paths, max_delay_s, bent=None):
        fades.append((self, listener, paths, max_delay_s, bent))
        return terms(self, listener, paths, max_delay_s, bent)

    monkeypatch.setattr(EdgeFade, "terms", keep)
    for mode in ("first_order", "second_order"):
        for coherent in (500, None):
            _w_paths(tmp_path, 0.62, mode, coherent)
    assert len(fades) == 4
    assert all(bent is None for *_, bent in fades)
    fade, listener, paths, max_delay_s, _ = fades[-1]
    with pytest.raises(ValueError, match="edge_paths"):
        terms(fade, listener, paths, max_delay_s, paths)


def _same(ours, theirs, name: str = "") -> None:
    """Assert that ``ours`` and ``theirs`` (arrays, or dicts, lists and tuples of them)
    are equal bit for bit (NaN equal to NaN)."""
    if isinstance(ours, dict):
        assert ours.keys() == theirs.keys(), name
        for key in ours:
            _same(ours[key], theirs[key], f"{name}/{key}")
    elif isinstance(ours, (list, tuple)):
        assert len(ours) == len(theirs), name
        for i, (a, b) in enumerate(zip(ours, theirs, strict=True)):
            _same(a, b, f"{name}/{i}")
    elif isinstance(ours, np.ndarray):
        np.testing.assert_array_equal(ours, theirs, err_msg=name)
    else:
        assert ours == theirs, name


def test_with_edge_paths_the_fade_evaluates_only_the_paths_over_edges_the_edge_diffraction_does_not(
    tmp_path: Path, monkeypatch
) -> None:
    """The w scene with an absorbing roof and wall, the directive source, the screen's top
    at 0.62 m (second_order, pressure up to 500 Hz), with the switch on
    (EarlyStage._edge_paths), the fade evaluating every path over one edge or two whose
    terms are its own (EdgeFade._bounded leaves none out: the test of the paths it
    evaluates where its terms' bound reaches the fade has the bound). The fade's paths
    over one edge and over two are all there, and kept, as with ``all``
    (EdgeFade._singles, EdgeFade._doubles); but it evaluates
    none the edge diffraction evaluates: over one edge those of its kinds and in its
    record (EdgeFade._theirs), over two those in its record (EdgeDiffraction.chains'
    "double"), whose terms are the edge diffraction's own. The others have their terms
    bit for bit as with ``all``, and the rows and pieces the fade gives
    (EdgeFade._single_rows, EdgeFade._double_rows) are the same bit for bit."""
    room = _absorbing_room(tmp_path, "second_order", 0.62, wall=True)
    room.scene.simulation.early._edge_paths = True
    got: dict = {}
    singles_of, doubles_of = EdgeFade._singles, EdgeFade._doubles
    _bound_leaves_none_out(monkeypatch)

    def keep_singles(self, listener, paths, max_delay_s, all=False):
        got.update(fade=self, listener=listener, paths=paths)
        got["singles"] = singles_of(self, listener, paths, max_delay_s)
        got["every single"] = singles_of(self, listener, paths, max_delay_s, all=True)
        return got["singles"]

    def keep_doubles(self, listener, paths, max_delay_s, singles=None, all=False):
        got["doubles"] = doubles_of(self, listener, paths, max_delay_s, singles)
        got["every double"] = doubles_of(self, listener, paths, max_delay_s, singles, all=True)
        return got["doubles"]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(EdgeFade, "_singles", keep_singles)
        patch.setattr(EdgeFade, "_doubles", keep_doubles)
        early_paths(room, threads=1)
    fade, listener, paths = got["fade"], got["listener"], got["paths"]
    for name in ("single", "double"):
        ours, every = got[f"{name}s"]["chains"], got[f"every {name}"]["chains"]
        for key in ("exists", "kept"):
            np.testing.assert_array_equal(ours[key], every[key])
        chain = every["terms"]["chain"]
        keys = {key: value[chain] for key, value in every["key"].items()}
        if name == "single":
            theirs = fade._theirs(every["planes"][chain], keys)
        else:
            theirs = fade._recorded("double", keys)
        assert theirs.sum() >= 5 and (~theirs).sum() >= 5, (name, theirs.sum(), len(theirs))
        for key, value in every["terms"].items():
            if key == "ways" or key.startswith("out_"):
                continue  # numbered within each block of paths evaluated, or per path there
            axis = 1 if key == "leg_cosines" else 0
            np.testing.assert_array_equal(
                ours["terms"][key], np.compress(~theirs, value, axis=axis), err_msg=key
            )
    _same(
        fade._single_rows(listener, paths, got["singles"]),
        fade._single_rows(listener, paths, got["every single"]),
    )
    _same(
        fade._double_rows(listener, got["doubles"]),
        fade._double_rows(listener, got["every double"]),
    )


def _row_level(folder: Path) -> Room:
    """Two rigid screens at x = 0 and 10 m with their tops at z = 0, the source and the
    listener level with the tops (second_order, pressure up to 500 Hz)."""
    quads = edge_diffraction.screen_quads(0.0) + edge_diffraction.screen_quads(10.0)
    return _rigid_room(folder, "row_level", quads, (-10.0, 0.0, 0.0), (15.0, 0.0, 0.0))


@pytest.mark.parametrize(
    ("scene", "on", "left_out", "in_line"),
    [
        ("wall 0", True, 6, 0),
        ("wall 1 mm", True, 0, 0),
        ("wall 0", False, 5, 0),
        ("row", True, 0, 2),
    ],
)
def test_the_edge_diffraction_records_what_became_of_each_path_over_one_edge_it_tried(
    tmp_path: Path, scene: str, on: bool, left_out: int, in_line: int
) -> None:
    """Each path over one edge the edge diffraction tries (EdgeDiffraction._combos, its
    chains' "tried") has what became of it: not there where _combos does not keep it,
    left out where _in_front leaves it out (five with the source and the listener in a
    wall's plane, six with the switch on, which tries those that reflect before the edge
    and after it too; none a millimetre off it), on a way with edges in a row where _in_line
    puts it (two screens, the source and the listener level with their tops), and
    evaluated otherwise. The evaluated ones and those in a row are the edge diffraction's
    record (its chains' "single") in turn. With the switch on (EarlyStage._edge_paths)
    each has its key there; without it none has."""
    if scene == "row":
        room = _row_level(tmp_path)
        room.scene.simulation.early._edge_paths = on
    else:
        room = _wall_in_line(0.0 if scene == "wall 0" else 1e-3, on)
    got = _captured(room)
    d, c, single = got["fade"].d, got["combos"], got["single"]
    tried = d.chains["tried"]
    fate = tried["fate"]
    counts = np.bincount(fate, minlength=4)
    assert counts[_NOT_THERE] == len(fate) - len(c["edge"]) > 0
    assert counts[_LEFT_OUT] == left_out
    assert counts[_IN_LINE] == len(single["in_line"]) == in_line
    kept = np.flatnonzero((fate == _EVALUATED) | (fate == _IN_LINE))
    np.testing.assert_array_equal(tried["edge"][kept], single["edge"])
    np.testing.assert_array_equal(np.flatnonzero(fate[kept] == _IN_LINE), single["in_line"])
    assert ("key" in tried) == on
    if on:
        record = edge_paths.key_tuples(d.chains["single"]["key"])
        assert edge_paths.key_tuples(_subset(tried["key"], kept)) == record


@pytest.mark.parametrize("mode", ["first_order", "second_order"])
def test_with_edge_paths_a_path_over_one_edge_the_edge_diffraction_never_tried_is_the_fade_s(
    tmp_path: Path, mode: str
) -> None:
    """The w scene with an absorbing roof and wall and the directive source, the screen's
    top at 0.62 m (``mode``, pressure up to 500 Hz), with the switch on
    (EarlyStage._edge_paths). The path over the screen's top off the roof before it is
    of the edge diffraction's kinds, and it evaluates it. Left out of its enumeration
    (EdgeDiffraction._combos, and so of its chains' "tried") on purpose, the edge
    diffraction never tries it: the fade evaluates it (EdgeFade._theirs) and gives it
    as its row (EdgeFade._single_rows), with the edge diffraction's terms and energy bit
    for bit, and the paths together have the level they had. The paths over two edges
    whose geometric waves continue it (has, EdgeFade._continued_singles) take it from
    the fade's own paths over one edge then, as they took it from the edge
    diffraction's record: over the roof's edge and the top, off the roof; the fade's in
    first_order, the edge diffraction's own in second_order (EdgeDiffraction._double)."""
    room = _absorbing_room(tmp_path, mode, 0.62, wall=True)
    room.scene.simulation.early._edge_paths = True
    model = TraceModel.from_room(room)
    top, roof = _edge(find_edges(model), 10.0, 0.62), _plane(model, 2, 0.0)
    combos, single_of, rows_of, doubles_of = (
        EdgeDiffraction._combos,
        EdgeDiffraction._single,
        EdgeFade._single_rows,
        EdgeFade._doubles,
    )
    double_of, pair_waves = EdgeDiffraction._double, EdgeDiffraction._pair_waves
    got: dict = {"single": [], "rows": [], "has": [], "ed_has": []}
    inside = []

    def off_the_roof(edge, before, after) -> np.ndarray:
        geometric = model.geometric_plane[np.maximum(before, 0)]
        return (edge == top) & (before >= 0) & (geometric == roof) & (after < 0)

    def sides(c: dict) -> tuple:
        return tuple(np.where(c["kind"] == kind, c["plane"], -1) for kind in (1, 2))

    def never_tried(self, listener, max_delay_s, chains=None):
        c = combos(self, listener, max_delay_s, chains)
        tried = chains["tried"]
        drop = off_the_roof(tried["edge"], tried["planes"][:, 0, 0], tried["planes"][:, 1, 0])
        assert drop.sum() == 1
        keep = np.flatnonzero(~drop)
        chains["tried"] = {
            name: _subset(value, keep) if isinstance(value, dict) else value[keep]
            for name, value in tried.items()
        }
        return _subset(c, np.flatnonzero(~off_the_roof(c["edge"], *sides(c))))

    def keep_single(self, *args, **kwargs):
        got["single"].append(single_of(self, *args, **kwargs))
        return got["single"][-1]

    def keep_rows(self, listener, paths, singles):
        got["rows"].append(rows_of(self, listener, paths, singles))
        return got["rows"][-1]

    def keep_doubles(self, *args, **kwargs):
        out = doubles_of(self, *args, **kwargs)
        chains = out["chains"]
        terms = chains["terms"]
        keys = edge_paths.key_tuples(dict(chains["key"], ok=np.ones(len(chains["edges"]), bool)))
        has = defaultdict(list)
        for way, chain in enumerate(terms["chain"].tolist()):
            has[keys[chain]].append((terms["has1"][way] >= 0, terms["has2"][way] >= 0))
        got["has"].append(has)
        return out

    def keep_double(self, *args, **kwargs):
        inside.append(defaultdict(list))
        try:
            return double_of(self, *args, **kwargs)
        finally:
            got["ed_has"].append(inside.pop())

    def keep_pair_waves(self, *args, **kwargs):
        out = pair_waves(self, *args, **kwargs)
        if inside and out is not None:
            for way in range(len(out["e1"])):
                key = ((int(out["e1"][way]), int(out["e2"][way])), ((), (), ()))
                inside[-1][key].append((out["has1"][way] >= 0, out["has2"][way] >= 0))
        return out

    levels = []
    for leave_out in (False, True):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(EdgeDiffraction, "_single", keep_single)
            patch.setattr(EdgeFade, "_single_rows", keep_rows)
            patch.setattr(EdgeFade, "_doubles", keep_doubles)
            patch.setattr(EdgeDiffraction, "_double", keep_double)
            patch.setattr(EdgeDiffraction, "_pair_waves", keep_pair_waves)
            if leave_out:
                patch.setattr(EdgeDiffraction, "_combos", never_tried)
            levels.append(total_energy(early_paths(room, threads=1)))
    theirs, mine = got["single"]
    (row,) = np.flatnonzero(off_the_roof(theirs["edge"], *sides(theirs["c"])))
    assert row not in theirs["in_line"] and theirs["counted"][row].any()
    assert len(mine["edge"]) == len(theirs["edge"]) - 1

    def over_the_top(rows) -> np.ndarray:
        if rows is None:
            return np.zeros(0, dtype=np.int64)
        there = (rows["edge"] == top) & (rows["distance"] == theirs["distance"][row])
        return np.flatnonzero(there)

    assert not len(over_the_top(got["rows"][0]))
    ours = got["rows"][1]
    (at,) = over_the_top(ours)
    assert ours["order"][at] == 1
    # In the bands that add in pressure; in the others the pieces give the energy.
    coherent = len(theirs["spectrum"][row])
    np.testing.assert_array_equal(ours["energy"][at, :coherent], theirs["energy"][row, :coherent])
    np.testing.assert_array_equal(ours["spectrum"][at], theirs["spectrum"][row])
    np.testing.assert_allclose(levels[1], levels[0], rtol=1e-12)
    corner = _edge(find_edges(model), 9.0, 0.0)
    over_both = ((corner, top), ((), (), ()))
    # In second_order the edge diffraction evaluates the path over the two edges itself.
    own = mode == "second_order"
    assert len(got["ed_has"]) == (2 if own else 0)
    evaluated, _ = got["ed_has"] if own else got["has"]
    assert any(first[face].any() for first, _ in evaluated[over_both] for face in (1, 2))
    for name in ("has", "ed_has"):
        if not got[name]:
            continue
        before, after = got[name]
        for key in before.keys() & after.keys():
            pairs = zip(before[key], after[key], strict=True)
            for (first, second), (first_now, second_now) in pairs:
                np.testing.assert_array_equal(first_now, first, err_msg=f"{name} {key}")
                np.testing.assert_array_equal(second_now, second, err_msg=f"{name} {key}")


def _panel_past_an_end(folder: Path, start: float, swapped: bool) -> Room:
    """A thin rigid screen in the plane x = 0 with its top along y at z = 0 from y = -50
    to 5 m (an end that fades, at the corner with the screen's upright end) and a rigid
    panel in the plane x = -2 from y = ``start`` to 12 m; the source at (-1, 6, -1) and
    the listener at (3, 6, -1), or the other way round for ``swapped``; first_order,
    pressure up to 500 Hz, with the switch on (EarlyStage._edge_paths)."""
    screen = [[(0, -50, -20), (0, 5, -20), (0, 5, 0), (0, -50, 0)]]
    panel = [[(-2, start, -5), (-2, 12, -5), (-2, 12, 3), (-2, start, 3)]]
    source, listener = (-1.0, 6.0, -1.0), (3.0, 6.0, -1.0)
    if swapped:
        source, listener = listener, source
    name = f"panel_{start}_{swapped}"
    room = _grouped_room(
        folder, name, [("hard", screen + panel)], "first_order", {"position": source}, listener
    )
    room.scene.simulation.early._edge_paths = True
    return room


@pytest.mark.parametrize(
    ("start", "swapped", "fate"),
    [(5.5, False, _EVALUATED), (5.85, False, None), (5.85, True, _NOT_THERE)],
)
def test_with_edge_paths_a_path_off_a_panel_past_an_end_is_there_for_both_modules_or_neither(
    tmp_path: Path, start: float, swapped: bool, fate: int | None
) -> None:
    """The path over the screen's top off the panel (before the top; after it with the
    source and the listener swapped) touches the top's line 1 m past its end. Both
    modules test it with rays from just inside the end (EdgeDiffraction._ray_starts,
    _chain_clear): the ray from the end towards the image in the panel's plane meets
    that plane at y = 5 + 2/3 m, on the panel from y = 5.5 m and off it from 5.85 m. So
    the path is there with the panel from 5.5 m: the edge diffraction tries and
    evaluates it. From 5.85 m it is not there: the edge diffraction does not try it
    before the top (the source's images are taken only where the edge as it is can
    reflect towards them, _reflecting_pairs), and tries it after the top (the
    listener's images are taken where the edge past its ends that fade can,
    EdgeDiffraction._reaching) and finds it not there. The fade's path with that key is
    there exactly where the edge diffraction evaluates it, and each path of the edge
    diffraction's kinds the fade finds there is one the edge diffraction tried and
    evaluates (EdgeFade._theirs): no gap either way."""
    got = _captured(_panel_past_an_end(tmp_path, start, swapped))
    fade = got["fade"]
    model, edges, chains = fade.model, fade.edges, got["singles"]["chains"]
    top, panel = _edge(edges, 0.0, 0.0), _plane(model, 0, -2.0)
    side = 1 if swapped else 0
    off = model.geometric_plane[np.maximum(chains["planes"][:, :, 0], 0)] == panel
    off &= chains["planes"][:, :, 0] >= 0
    lone = np.sum(chains["planes"] >= 0, axis=(1, 2)) == 1
    (at,) = np.flatnonzero((chains["edge"] == top) & lone & off[:, side])
    assert chains["t_line"][at] == pytest.approx(edges.length[top] + 1.0)
    keys = _subset(chains["key"], [at])
    (key,) = _chain_keys({"edge": chains["edge"][[at]], "key": keys})
    tried = fade.d.chains["tried"]
    fates = defaultdict(set)
    for name, became in zip(
        edge_paths.key_tuples(tried["key"]), tried["fate"].tolist(), strict=True
    ):
        fates[name].add(became)
    assert fates.get(key) == (None if fate is None else {fate})
    assert chains["exists"][at] == (fate == _EVALUATED)
    record = edge_paths.key_tuples(fade.d.chains["single"]["key"])
    assert (key in record) == (fate == _EVALUATED)
    assert fade._tried(dict(keys, ok=np.ones(1, dtype=bool)))[0] == (fate is not None)
    assert fade._theirs(chains["planes"][[at]], keys)[0] == (fate is not None)
    sides = np.sum(chains["planes"] >= 0, axis=2)
    there = chains["exists"] & fade.covered(sides[:, 0], sides[:, 1])
    assert fade._theirs(chains["planes"][there], _subset(chains["key"], there)).all()


def test_with_edge_paths_the_candidate_paths_at_a_listener_are_made_once(
    tmp_path: Path, monkeypatch
) -> None:
    """In the w scene with an absorbing roof and wall (second_order), with the switch on
    (EarlyStage._edge_paths), the candidate specular paths at the listener are made once
    for each order and each set of specular paths they are asked about: for the paths the
    edge diffraction returns, those found (EdgeFade._found) and those not found, whatever
    stops them (EdgeFade._missed without explained), once for the fade's paths over one
    edge and over two (EdgeFade._paths) and the model class of their waves
    (EdgeFade.in_class). The fade keeps none of them once its terms are made."""
    asked, fades = [], []
    found, missed, chain_terms = EdgeFade._found, EdgeFade._missed, EdgeFade._chain_terms

    def keep_found(self, paths, k):
        asked.append(("found", id(paths), k))
        return found(self, paths, k)

    def keep_missed(self, seqs, listener, paths, max_delay_s, explained=True):
        if not explained:
            asked.append(("missed", id(paths), seqs.shape[1]))
        return missed(self, seqs, listener, paths, max_delay_s, explained)

    def keep_terms(self, listener, paths, max_delay_s):
        fades.append((self, id(paths)))
        return chain_terms(self, listener, paths, max_delay_s)

    monkeypatch.setattr(EdgeFade, "_found", keep_found)
    monkeypatch.setattr(EdgeFade, "_missed", keep_missed)
    monkeypatch.setattr(EdgeFade, "_chain_terms", keep_terms)
    room = _absorbing_room(tmp_path, "second_order", 0.62, wall=True)
    room.scene.simulation.early._edge_paths = True
    early_paths(room, threads=1)
    ((fade, returned),) = fades
    assert len(asked) == len(set(asked)), asked
    for name in ("found", "missed"):
        orders = sorted(k for what, at, k in asked if what == name and at == returned)
        assert orders == sorted(fade.candidates), (name, orders)
    assert fade._listener_paths is None


def test_with_edge_paths_a_path_over_two_edges_whose_lines_meet_is_found_by_the_corner() -> None:
    """The lines of the houses' front top edge (y = 6, z = 9) and of their end's top edge
    (x = 10, z = 9) in the street example meet at the corner (10, 6, 9), where the length
    of a path over both has a kink. From the car at x = -41.61 m (y = -2, z = 0.05) off
    the offices' façade (y = -6) to the garden, Newton's method (_shortest) stops at that
    corner, short of the path over both 2.1 m from it, which it finds 2 mm before. With
    the switch on (EarlyStage._edge_paths) the pair's geometry seeks the paths Newton's
    method does not find again by bisection (_shortest_by_bisection), which finds the
    same path as Newton's method where that finds it. The path over the two edges was
    left out at -41.61 m alone, and the level in the garden stepped by 0.93 dB at 63 Hz
    in its second difference over 1 cm (0.17 dB with it)."""
    from acoustic_spaces.engine.diffraction import _shortest, _shortest_by_bisection

    lines = [np.array([v]) for v in ((-30, 6, 9), (1, 0, 0), (10, 6, 9), (0, 1, 0))]
    garden = np.array([[28.0, 14.0, 1.6]])
    for x, newton in ((-41.61, False), (-41.612, True)):
        image = np.array([[x, -10.0, 0.05]])  # the car's image in the façade
        t1, t2, ok = _shortest(*lines, image, garden)
        assert ok[0] == newton
        found_t1, found_t2, found = _shortest_by_bisection(*lines, image, garden)
        assert found[0]
        np.testing.assert_allclose([found_t1[0], found_t2[0]], [37.87, 0.789], atol=2e-3)
        if newton:
            np.testing.assert_allclose([found_t1[0], found_t2[0]], [t1[0], t2[0]], atol=1e-9)
    scene = _garden_scene("first_order")
    room = Room.from_scene(scene)
    levels = []
    for x in (-41.62, -41.61, -41.60):
        car = scene.sources[0].model_copy(update={"position": (x, -2.0, 0.05)})
        moved = Room.from_scene(scene.model_copy(update={"sources": [car]}), reuse=room)
        moved.scene.simulation.early._edge_paths = True
        levels.append(10.0 * np.log10(total_energy(early_paths(moved))))
    before, after = np.diff(levels, axis=0)
    assert np.abs(after - before).max() < 0.25


def test_the_bisection_does_not_seek_paths_through_the_point_where_the_lines_meet() -> None:
    """_shortest_by_bisection leaves out the rows whose shortest path runs through the
    point where the lines meet (_at_meeting: a house's corner edge and its roof's edge,
    which meet where the path is drawn): they are not found. On the street's corner it
    finds the path 2.1 m from the corner, bit for bit as without the other row beside it."""
    from acoustic_spaces.engine.diffraction import _shortest_by_bisection

    rows = [
        [(0, 0, 0), (0, 0, 1), (0, 0, 10), (1, 0, 0), (-8, -6, 3), (6, 8, 14)],
        [(-30, 6, 9), (1, 0, 0), (10, 6, 9), (0, 1, 0), (-41.61, -10.0, 0.05), (28.0, 14.0, 1.6)],
    ]
    lines = [np.array([row[i] for row in rows], float) for i in range(6)]
    t1, t2, found = _shortest_by_bisection(*lines, tolerance=1e-7)
    assert found.tolist() == [False, True]
    alone = _shortest_by_bisection(*(x[1:] for x in lines), tolerance=1e-7)
    assert (t1[1], t2[1], found[1]) == (alone[0][0], alone[1][0], alone[2][0])
    np.testing.assert_allclose([t1[1], t2[1]], [37.87, 0.789], atol=2e-3)


def _sides_room(folder: Path, where: str, sides: str) -> Room:
    """The w scene with a screen 0.45 m high at x = -5, between the source and the roof,
    and the screen's top at 0.6 m ("G"), the w scene with the wall behind the source and
    the screen's top at 0.63 m ("wall", both image sources, pressure up to 500 Hz), or
    the archway example (:func:`_archway_room`), first_order, the paths over one edge
    reflecting on ``sides`` (diffraction_reflections), with the switch on
    (EarlyStage._edge_paths)."""
    if where == "archway":
        room = _archway_room(False)
    else:
        top, extra = (0.6, edge_diffraction.screen_quads(-5.0, 0.45))
        if where == "wall":
            top, extra = 0.63, _WALL_BEHIND
        quads = edge_diffraction.barrier_quads(9.0) + edge_diffraction.screen_quads(10.0, top)
        early = {"diffraction": "first_order", "method": "image_sources"}
        early["coherent_max_band_hz"] = 500
        name = f"{where}_{sides}"
        room = edge_diffraction._room(
            folder, name, quads + extra, SOURCE, LISTENER, {"early": early}
        )
    early = room.scene.simulation.early
    early.diffraction_reflections = sides
    early._edge_paths = True
    return room


@pytest.mark.parametrize("where", ["G", "wall", "archway"])
def test_with_edge_paths_the_paths_are_the_same_on_one_side_or_both(
    tmp_path: Path, where: str
) -> None:
    """With the switch on (EarlyStage._edge_paths) the edge diffraction tries the paths
    over one edge that reflect before the edge and after it whether its paths over one
    edge reflect on one side of the edge or on both (diffraction_reflections;
    EdgeDiffraction.both_sides), as the fade's model has them either way: the paths are
    the same bit for bit, and so are the fade's paths over two edges (EdgeFade._doubles:
    their keys, those there and those with terms), in the w scene with a low screen
    between the source and the roof (G, the screen's top at 0.6 m), with the wall behind
    the source (the top at 0.63 m) and in the archway example, first_order."""
    doubles_of, got = EdgeFade._doubles, []

    def keep(self, *args, **kwargs):
        out = doubles_of(self, *args, **kwargs)
        got.append((self, out))
        return out

    found, paths = {}, {}
    for sides in ("one_side", "both_sides"):
        got.clear()
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(EdgeFade, "_doubles", keep)
            paths[sides] = early_paths(_sides_room(tmp_path, where, sides), threads=1)
        ((fade, out),) = got
        chains = out["chains"]
        keys = _keys_of(chains)
        there = {key for key, ok in zip(keys, chains["exists"], strict=True) if ok}
        evaluated = {keys[chain] for chain in np.unique(chains["terms"]["chain"])}
        found[sides] = (set(keys), there, evaluated)
        # Reflecting before the edge and after it, on one side too.
        tried = fade.d.chains["tried"]["planes"]
        assert fade.d.both_sides and np.all(tried[:, :, 0] >= 0, axis=1).any()
    assert found["one_side"] == found["both_sides"]
    one, both = paths["one_side"], paths["both_sides"]
    for name in ("delay_s", "energy", "spectrum", "order", "edge", "distance_m"):
        _same(getattr(one, name), getattr(both, name), name)
    _same(list(one.points), list(both.points), "points")
    _same(list(one.faces), list(both.faces), "faces")


def test_with_edge_paths_a_path_over_one_edge_has_the_same_waves_in_both_modules() -> None:
    """In the archway example (first_order, :func:`_archway_room`, with image sources,
    whose candidate specular paths give the fade all the edge diffraction's paths over
    one edge, and the paths over one edge reflecting on both sides of the edge) with
    the switch on (EarlyStage._edge_paths), each path over one edge the edge diffraction
    evaluates has the waves of the fade's path with its key bit for bit
    (EdgeFade._singles), those that reflect before the edge and after it too. Their
    waves off a face of the edge reflect three times, and the early stage weakens the
    third reflection by the size of its surface (TraceModel.size_from_order): in both
    modules (EdgeDiffraction._own_sizes), and some of those waves keep less than their
    whole pressure at 63 Hz."""
    room = _archway_room(False)
    early = room.scene.simulation.early
    early.method, early.diffraction_reflections = "image_sources", "both_sides"
    early._edge_paths = True
    own_sizes, single_of = EdgeDiffraction._own_sizes, EdgeDiffraction._single
    sizes, inside = [], []

    def keep_sizes(self, *args, **kwargs):
        out = own_sizes(self, *args, **kwargs)
        if inside:
            sizes.append(out)
        return out

    def keep_single(self, *args, **kwargs):
        inside.append(True)
        try:
            return single_of(self, *args, **kwargs)
        finally:
            inside.pop()

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(EdgeDiffraction, "_own_sizes", keep_sizes)
        patch.setattr(EdgeDiffraction, "_single", keep_single)
        got = _captured(room)
    fade, chains, single = got["fade"], got["singles"]["chains"], got["single"]
    keys, tau, terms = _chain_keys(chains), chains["key"]["tau"], chains["terms"]
    index = {key: i for i, key in enumerate(keys)}
    at = {int(i): j for j, i in enumerate(terms["chain"])}
    in_line = set(single["in_line"].tolist())
    seen = defaultdict(int)
    for r, key in enumerate(_combo_keys(fade.model, fade.edges, single["c"])):
        if r in in_line:
            continue
        j = at[index[key]]
        np.testing.assert_array_equal(terms["waves"][j], single["waves"][r], err_msg=str(key))
        seen[tuple(tau[index[key]].tolist())] += 1
    assert seen[(1, 1, 1)] >= 10, dict(seen)
    # Off a face of the edge (columns 1 and 2) at 63 Hz.
    assert (np.concatenate(sizes)[:, 1:, 0] < 1.0).any()


def test_with_edge_paths_a_path_s_spectrum_is_the_same_however_many_are_taken_with_it(
    tmp_path: Path,
) -> None:
    """With the switch on (EarlyStage._edge_paths) the spectrum of a path over edges
    (EdgeDiffraction._spectrum, which both modules use) is the same bit for bit taken
    alone and among a thousand: numpy reuses a large temporary for a product, and
    swaps a complex product's operands to do it, which rounds differently with fused
    multiply-adds."""
    room = _absorbing_room(tmp_path, "first_order", 0.62, wall=False)
    room.scene.simulation.early._edge_paths = True
    d = _captured(room)["fade"].d
    assert d.edge_paths and d.coherent
    rng = np.random.default_rng(1)
    shape = (1000, *d.wavenumber.shape)
    pressure = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    distance = rng.uniform(5.0, 50.0, len(pressure))
    together = d._spectrum(pressure, distance)
    for i in range(len(pressure)):
        alone = d._spectrum(pressure[i : i + 1], distance[i : i + 1])
        np.testing.assert_array_equal(alone[0], together[i], err_msg=str(i))


def _wall_beside_two_screens(folder: Path, up: float) -> dict:
    """Two thin rigid screens across the way at x = 0 and 10 m, their tops at z = 0, both
    ending at a wall 2 m beside the way (along y = 2 m from x = -50 to 50 m, 20 m high),
    the source at (-10, 0, ``up``) and the listener at (15, 0, ``up``) (second_order,
    pressure up to 500 Hz), with the switch on (EarlyStage._edge_paths): the level (dB re
    the direct sound in free field, without the air) of the rows as long as the direct way,
    of those as long as the way reflected off the wall, and of all of them."""
    far = edge_diffraction.EXTENT
    quads = [[(x, -far, -far), (x, 2.0, -far), (x, 2.0, 0.0), (x, -far, 0.0)] for x in (0.0, 10.0)]
    quads.append([(-50.0, 2.0, -far), (50.0, 2.0, -far), (50.0, 2.0, 20.0), (-50.0, 2.0, 20.0)])
    simulation = {"early": {"diffraction": "second_order", "coherent_max_band_hz": 500}}
    room = edge_diffraction._room(
        folder, "beside", quads, (-10.0, 0.0, up), (15.0, 0.0, up), simulation
    )
    room.scene.simulation.early._edge_paths = True
    paths = early_paths(room)
    free = np.exp(room.air_attenuation() * 25.0) * 4.0 * np.pi * 25.0**2
    levels = {"all": 10.0 * np.log10(total_energy(paths) * free)}
    for name, length in (("direct", 25.0), ("wall", float(np.hypot(25.0, 4.0)))):
        rows = np.abs(paths.distance_m - length) < 1e-4
        levels[name] = 10.0 * np.log10(total_energy(paths[rows]) * free)
    return levels


def test_with_edge_paths_a_way_in_a_row_reflected_between_its_edges_is_one_as_the_others(
    tmp_path: Path,
) -> None:
    """Two screens in a row that end at a wall beside the way, the source and the listener
    exactly level with the tops (_wall_beside_two_screens). The way reflected off the wall
    passes over both tops with the wall between them: its path over the first top
    reflects after the top, the one over the second before it. Without the switch the
    edge fade's products of the two tops' terms take that way (EdgeDiffraction._in_line).
    With it (EarlyStage._edge_paths) the fade has no such products, and the way is one
    like the direct way, one of its rows carrying the wave: its rows add up to what they
    do a millimetre above the tops within 0.05 dB in every band, as the direct way's do
    (taken as two ways, each with the reflection, they were 12.4 to 14.0 dB above that).
    The whole level is within 0.2 dB of the one a millimetre above (it was 7.6 to 13.3
    dB above it). Of that, 0.16 dB at 500 Hz comes from the path over the second top and
    back over the first, and its copy off the wall: exactly level with the tops the path
    lies on a reflection boundary at each top, where the hand-off of curvature between
    its edges (EdgeDiffraction._pair_waves) takes it as on the first edge's boundary
    only, the second edge taking all of the first's curvature and the first none of the
    second's. Just above the tops each takes its share (the second 0.56 of the first's),
    and the path is 0.29 dB lower; without the switch it is the same."""
    level = _wall_beside_two_screens(tmp_path, 0.0)
    above = _wall_beside_two_screens(tmp_path, 1e-3)
    for name in ("direct", "wall"):
        np.testing.assert_allclose(level[name], above[name], atol=0.05, err_msg=name)
    np.testing.assert_allclose(level["all"], above["all"], atol=0.2)


def _archway_edge_diffraction() -> tuple:
    """The edge diffraction of the archway example (:func:`_archway_room`) with the switch
    on (EarlyStage._edge_paths), the listener it was asked for last and the specular paths
    there."""
    room = _archway_room(False)
    room.scene.simulation.early._edge_paths = True
    got: dict = {}
    apply = EdgeDiffraction.apply

    def keep_apply(self, listener, paths, *args, **kwargs):
        got.update(d=self, listener=np.asarray(listener, dtype=float), paths=paths)
        return apply(self, listener, paths, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(EdgeDiffraction, "apply", keep_apply)
        early_paths(room)
    return got["d"], got["listener"], got["paths"]


def test_with_edge_paths_a_plane_an_edge_stands_on_is_written_after_it_for_its_wave() -> None:
    """The corners of the archway's arch stand on the floor and reach the ceiling: past
    either end each goes on as its image in that plane (Edges.closed). The path over the
    image past the foot, off the floor just before the corner, is the path over the
    corner off the floor just after it, mirrored in the floor: one diffracted wave, from
    the source's image without the floor to the listener's with it. With the switch on
    (EarlyStage._edge_paths) both are written with the floor after the corner
    (EdgeDiffraction._standing_after), also with a wall perpendicular to the floor between
    the floor and the corner, and the ceiling, which comes next to the corner once the
    floor is after it, ahead of the floor; a wall along the corner stays where it is. Any
    other edge's paths are written so too
    (test_with_edge_paths_a_screen_on_the_ground_is_heard_alike_both_ways_round_in_energy). The
    paths over one corner have one diffracted wave either way
    (EdgeDiffraction._single_waves), and so do the paths over two corners at each corner
    a term is bent at (EdgeDiffraction._double_waves)."""
    d, listener, paths = _archway_edge_diffraction()
    model, edges = d.model, d.edges
    corner, other = _upright_edge(edges, 10.0, 5.0), _upright_edge(edges, 10.4, 3.0)
    assert d.closed[[corner, other]].all()
    floor, ceiling = _plane(model, 2, 0.0), _plane(model, 2, 3.2)
    wall, far = _plane(model, 1, 8.0), _plane(model, 0, 0.0)

    def written(before: list, after: list) -> tuple:
        runs = [np.array([run + [-1] * (3 - len(run))]) for run in (before, after)]
        moved = d._standing_after(np.array([corner]), *runs)
        return tuple([p for p in run[0].tolist() if p >= 0] for run in moved)

    assert written([floor], []) == ([], [floor])
    assert written([floor, wall], [far]) == ([wall], [floor, far])
    assert written([ceiling, floor], []) == ([], [ceiling, floor])
    assert written([wall], [floor]) == ([wall], [floor])
    assert written([far, wall], []) == ([far, wall], [])

    def one_wave(*pairs) -> None:
        # Each pair: the planes of one side of the two writings, mirroring the same point.
        for first, second in pairs:
            np.testing.assert_array_equal(d._mirror(first[None]), d._mirror(second[None]))

    # Over one corner: off the wall, then the floor and over the corner, and off the wall,
    # over the corner and then off the floor; each to the listener off the far wall.
    planes = np.full((2, 2, 2), -1, dtype=np.int64)
    planes[0, 0], planes[0, 1, 0] = (wall, floor), far
    planes[1, 0, 0], planes[1, 1] = wall, (floor, far)
    source_side = np.stack(
        [
            model.mirror(model.mirror(d.source[None], [wall]), [floor])[0],
            model.mirror(d.source[None], [wall])[0],
        ]
    )
    phi_s = edges.frame(np.array([corner, corner]), source_side)[2]
    _, (before, after) = d._single_waves(
        listener, paths, np.array([corner, corner]), phi_s, source_side, planes, np.full((2, 3), -1)
    )
    one_wave((before[0], before[1]), (after[0], after[1]))
    # Over two corners, the floor before the first, between them, or after the second.
    planes = np.full((3, 3, 1), -1, dtype=np.int64)
    planes[0, 0, 0], planes[1, 1, 0], planes[2, 2, 0] = floor, floor, floor
    e1, e2 = np.full(3, corner), np.full(3, other)
    _, (bent1, bent2) = d._double_waves(e1, e2, np.full(3, 1.0), np.full(3, 1.0), planes)
    for k in range(3):
        one_wave((bent1[0][0, k], bent1[0][1, k]), (bent1[1][0, k], bent1[1][1, k]))
        one_wave((bent2[0][1, k], bent2[0][2, k]), (bent2[1][1, k], bent2[1][2, k]))


def test_with_edge_paths_the_level_goes_on_past_the_foot_of_an_edge_in_the_energy_bands() -> None:
    """Behind the archway's wall, between y = 6.32 and 6.33 m, paths over the arch's
    corner go on past its foot as paths over its image in the floor
    (test_edge_fade's test_a_term_goes_on_past_the_foot_of_its_edge_as_the_edge_s_image).
    With the switch on (EarlyStage._edge_paths), in the bands where the paths add in
    energy (250 Hz to 1 kHz), the level changes over that centimetre as over the
    centimetres either side, within 0.004 dB: the path off the floor before the corner and
    the one off it after the corner are one diffracted wave
    (EdgeDiffraction._standing_after). Taken as two waves they step the level there by
    0.012 dB at 250 Hz and 0.010 dB at 500 Hz."""
    scene = Scene.from_yaml(EXAMPLES / "archway" / "scene.yaml")
    room = Room.from_scene(scene)
    listener = next(item for item in scene.listeners if item.name == "behind the wall")
    levels = []
    for at in (6.31, 6.32, 6.33, 6.34):
        moved = listener.model_copy(update={"position": (7.6, at, 1.2)})
        moved_room = Room.from_scene(scene.model_copy(update={"listeners": [moved]}), reuse=room)
        moved_room.scene.simulation.early._edge_paths = True
        levels.append(10 * np.log10(total_energy(early_paths(moved_room, "singer", moved.name))))
    change = np.diff(levels, axis=0)[:, 2:5]
    assert np.abs(change[1] - 0.5 * (change[0] + change[2])).max() < 0.004


def test_with_edge_paths_a_screen_on_the_ground_is_heard_alike_both_ways_round_in_energy(
    tmp_path: Path,
) -> None:
    """A screen 10 m long and 2 m high standing on a ground quad (faces absorbing 0.1,
    second_order, reflections up to the second order, pressure up to 125 Hz), the source at
    (-4, 1, 1) and the listener behind the screen at (10, 6, 0.5), past its end, or
    (4, 4, 0.5): with the switch on (EarlyStage._edge_paths) the whole early stage is the
    same both ways round within 0.01 dB in every band. The screen's ends stand on the
    ground, and the ground is written after the edge, whatever the edge, for each path
    over an edge off it next to the edge (EdgeDiffraction._standing_after): the paths
    over the screen's top off the ground before or after it then fall in the same waves
    from either end (Clusters.diffracted), whose paths add in pressure in the bands
    above. With the ground written after the upright ends only, the paths over the top
    fell in other waves taken one way round than the other, and the level was 2.5 dB
    apart both ways round at 250 Hz and 0.83 dB at 1 kHz."""
    screen = [(0.0, -5.0, 0.0), (0.0, 5.0, 0.0), (0.0, 5.0, 2.0), (0.0, -5.0, 2.0)]
    ground = [(-40.0, -40.0, 0.0), (40.0, -40.0, 0.0), (40.0, 40.0, 0.0), (-40.0, 40.0, 0.0)]
    early = {"max_order": 2, "diffraction": "second_order", "coherent_max_band_hz": 125}
    source = (-4.0, 1.0, 1.0)
    for listener in ((10.0, 6.0, 0.5), (4.0, 4.0, 0.5)):
        levels = []
        for way, (a, b) in enumerate(((source, listener), (listener, source))):
            name = f"on_ground_{listener[0]}_{way}"
            room = edge_diffraction._room(
                tmp_path, name, [screen, ground], a, b, {"early": early}, absorption=0.1
            )
            room.scene.simulation.early._edge_paths = True
            levels.append(edge_diffraction.whole_early_stage(room))
        np.testing.assert_allclose(levels[1], levels[0], rtol=0.0, atol=0.01, err_msg=str(listener))


def test_with_edge_paths_a_reflection_past_an_edge_s_end_stays_where_no_path_over_two_goes_on() -> (
    None
):
    """The street example's car near x = -41.61 m, heard in the garden, with the switch on
    (EarlyStage._edge_paths): paths over the barrier's top (edge 14) off the offices'
    façade before it touch the top's line some 9 m past its end at x = 14 m. The rays
    that test them start just inside that end, and from there the façade reflects them;
    from the point on the line the reflection lies past the façade's end at x = -30 m,
    across the edge there (edge 10). No path over edges 10 and 14 goes on past the top's
    end: the top crosses edge 10 more than the screen's upright end there does
    (EdgeDiffraction._goes_past). So the ray decides (_combos, _chain_clear,
    _face_from_point): the paths off the façade alone and off the ground and then the
    façade are there on both sides of where the reflection seen from the point leaves
    the façade (-41.6075 and -41.6125 m), and the level for cars 1 mm apart steps by
    less than 0.03 dB in every band there. Judged from the point with no path over two
    edges to take the reflection on, the level stepped by 0.12 and 0.26 dB at 63 Hz."""
    scene = _garden_scene("first_order")
    room = Room.from_scene(scene)
    levels, past = [], []
    for x in (-41.613, -41.612, -41.608, -41.607):
        car = scene.sources[0].model_copy(update={"position": (x, -2.0, 0.05)})
        moved = Room.from_scene(scene.model_copy(update={"sources": [car]}), reuse=room)
        moved.scene.simulation.early._edge_paths = True
        paths = early_paths(moved)
        levels.append(10.0 * np.log10(total_energy(paths)))
        # Over the top's line more than 4 m past its end, off the façade (y = -6) just
        # before it, not over the façade's end (x = -30).
        over = []
        for i in np.flatnonzero(paths.diffracted):
            points = np.asarray(paths.points[i])
            on_top = np.flatnonzero(np.isclose(points[:, 1], 6.0) & np.isclose(points[:, 2], 3.0))
            if len(on_top) and points[on_top[0], 0] < 10.0:
                before = points[on_top[0] - 1]
                if np.isclose(before[1], -6.0) and before[0] > -29.0:
                    over.append(int(paths.order[i]))
        past.append(sorted(over))
    assert past == [[1, 2, 2, 3]] * 4
    assert np.abs(levels[1] - levels[0]).max() < 0.03
    assert np.abs(levels[3] - levels[2]).max() < 0.03


def _doorway_room(folder: Path, x: float) -> Room:
    """test_transmission's doorway room (_doorway: a 10 x 8 x 3 m room with a doorway from
    x = 4 to 6 m in its wall y = 0, as high as the room), as its
    test_no_step_where_a_reflection_crosses_a_doorway_s_side takes it: the source at
    (3, 3, 1.5) and the listener at (``x``, 2, 1.5), paths up to the third order,
    first_order; with the switch on (EarlyStage._edge_paths)."""
    from test_transmission import _doorway, _flat, _scene

    scene = _scene(
        _doorway(folder / "doorway.obj"),
        {"hard": _flat(0.05, scattering=0.05), "open": {"transmission": 1}},
        {"walls": "hard", "floor": "hard", "ceiling": "hard", "door": "open"},
        {"l": [x, 2.0, 1.5]},
        source=[3.0, 3.0, 1.5],
        early={"max_order": 3, "diffraction": "first_order"},
    )
    room = Room.from_scene(scene)
    room.scene.simulation.early._edge_paths = True
    return room


def test_with_edge_paths_a_reflection_past_an_edge_s_end_stays_where_its_face_ends_at_a_corner(
    tmp_path: Path,
) -> None:
    """In the doorway room, for the listener at x = 8.001 m, paths over the threshold and
    the lintel (along x at y = 0) touch their lines 0.65 m past the doorway's side at
    x = 6 m, and reflect off the ceiling or the floor next to the line and then off the
    end wall x = 10 m. Seen from the point on the line, the reflection off the ceiling
    (the floor) lies past the room's corner with the end wall, where no edge bounds the
    ceiling and no path over edges takes it on: with the switch on
    (EarlyStage._edge_paths) the ray from just inside the line's end decides, as without
    it, and those paths stay (_crossed_edge). Judged from the point they went, and the
    level for listeners 2 mm apart where the reflection off the wall crosses the
    doorway's side stepped by 0.13 dB at 63 Hz (test_transmission's
    test_no_step_where_a_reflection_crosses_a_doorway_s_side, which runs with the switch
    on too)."""
    from acoustic_spaces.engine.diffraction import _crossed_edge

    room = _doorway_room(tmp_path, 8.001)
    paths = early_paths(room)
    past = []
    for i in np.flatnonzero(paths.diffracted):
        points = np.asarray(paths.points[i])
        if np.isclose(points[1, 1], 0.0) and 6.0 < points[1, 0] < 7.0 and len(points) == 5:
            past.append(np.round(points[1:4], 1).tolist())
    assert sorted(past) == [
        [[6.6, 0.0, 0.0], [10.0, 1.3, 3.0], [10.0, 1.3, 3.0]],
        [[6.6, 0.0, 3.0], [10.0, 1.3, 0.0], [10.0, 1.3, 0.0]],
    ]
    # The ceiling ends at the corner with the end wall, the wall y = 0 at the doorway's
    # side, an edge (upright at x = 6).
    model = TraceModel.from_room(room)
    edges = find_edges(model)
    normal, offset = model.plane_normal, model.plane_offset
    ceiling = np.flatnonzero((normal[:, 2] < -0.999) & np.isclose(-offset, 3.0))[0]
    wall = np.flatnonzero((np.abs(normal[:, 1]) > 0.999) & np.isclose(offset, 0.0))[0]
    crossed = _crossed_edge(
        model,
        edges,
        np.array([ceiling, wall]),
        np.array([[9.99, 1.33, 3.0], [7.0, 0.0, 1.5]]),
        np.array([[10.3, 1.4, 3.0], [5.0, 0.0, 1.5]]),
        1e-9 * 10.0,
    )
    assert crossed[0] == -1
    assert np.allclose(edges.start[crossed[1], :2], [6.0, 0.0])
    assert np.allclose(edges.end[crossed[1], :2], [6.0, 0.0])


def test_with_edge_paths_a_path_over_one_edge_that_a_path_over_two_continues_is_a_row() -> None:
    """The street example's car near x = 30.38 m, heard in the garden, with the switch on
    (EarlyStage._edge_paths): the path off the ground, over the offices' façade's end at
    x = 30 m (edge 11) and the barrier's top (edge 14) and off the ground again has a
    wave off the façade at the façade's end, whose boundary the car crosses between
    30.3795 and 30.38 m. On one side of it the path over the barrier's top alone, off the
    ground and the façade before the top and off the ground after it, is there (its
    reflection off the façade short of the façade's end), and the path over two edges
    steps there by that path's pressure. Neither module looked for that path, and the
    level stepped by 0.64 dB at 125 Hz; found from its key (EdgeFade._lower_singles), it
    is a row at 30.3795 m and not at 30.38 m, and the level steps by less than 0.05 dB
    in every band."""
    scene = _garden_scene("first_order")
    room = Room.from_scene(scene)
    levels, rows = [], []
    for x in (30.3795, 30.38):
        car = scene.sources[0].model_copy(update={"position": (x, -2.0, 0.05)})
        moved = Room.from_scene(scene.model_copy(update={"sources": [car]}), reuse=room)
        moved.scene.simulation.early._edge_paths = True
        paths = early_paths(moved)
        levels.append(10.0 * np.log10(total_energy(paths)))
        # Over the barrier's top alone, off the ground and the façade (y = -6) before it
        # and off the ground after it.
        found = 0
        for i in np.flatnonzero(paths.diffracted & (paths.edge == 14) & (paths.order == 3)):
            points = np.asarray(paths.points[i])
            before = sorted(np.isclose(points[1:3, [1, 2]], [-6.0, 0.0]).tolist())
            if before == [[False, True], [True, False]] and np.isclose(points[4, 2], 0.0):
                found += 1
        rows.append(found)
    assert rows == [1, 0]
    assert np.abs(levels[1] - levels[0]).max() < 0.05


def test_with_edge_paths_a_path_over_one_edge_from_its_key_reflects_where_the_listener_is_not(
    monkeypatch,
) -> None:
    """A rigid building outdoors, its wall along y = 0 from x = 10 to 20 m, the source at
    (0, 0, 1) in the wall's plane and the listener at the wall's far corner (20, 0, 1.5),
    in the plane of the building's end (x = 20) too, with the switch on
    (EarlyStage._edge_paths). The paths over the near corner and the far one continue
    at the far one, off its face in the end's plane, the path over the near corner alone
    that reflects off that plane after it, at the listener's own point. Found from its
    key (EdgeFade._lower_singles), such a path is taken as the edge diffraction takes a
    reflection (EdgeDiffraction._facing): only off a plane the listener (the source, before
    the edge) lies in front of. Without that the path over the near corner came twice,
    once with a leg of no length after it, and the level at the corner rose by 3.4 dB at
    63 Hz. No row has such a leg; one is over the near corner as long as the way over it,
    and the level is that with no path over one edge found from its key."""
    scene = {
        "geometry": {
            "ground": {"extent": [[-45, -45], [45, 45]], "sky": 20.0},
            "buildings": [
                {"name": "h", "footprint": [[10, 0], [20, 0], [20, 10], [10, 10]], "height": 6}
            ],
        },
        "materials": {"hard": {"absorption": [0.0] * 8, "scattering": 0.0}},
        "default_material": "hard",
        "sources": [{"name": "s", "position": [0.0, 0.0, 1.0]}],
        "listeners": [{"name": "l", "position": [20.0, 0.0, 1.5]}],
        "simulation": {"early": {"diffraction": "second_order"}},
    }
    room = Room.from_scene(Scene.model_validate(scene))
    room.scene.simulation.early._edge_paths = True
    paths = early_paths(room, threads=1)
    legs = [np.linalg.norm(np.diff(np.asarray(p), axis=0), axis=1).min() for p in paths.points]
    assert min(legs) > 1e-6
    way = float(np.hypot(10.0, 0.25) + np.hypot(10.0, 0.25))
    over_near = [
        i
        for i in np.flatnonzero(paths.diffracted)
        if np.allclose(np.asarray(paths.points[i])[1, :2], [10.0, 0.0])
        and abs(paths.distance_m[i] - way) < 1e-6
    ]
    assert len(over_near) == 1
    monkeypatch.setattr(EdgeFade, "_lower_singles", lambda self, *args: None)
    np.testing.assert_allclose(
        total_energy(early_paths(room, threads=1)), total_energy(paths), rtol=1e-12
    )


def _stepped_room(folder: Path, extra: list, source, listener, **early) -> Room:
    """A room 3 m high whose plan steps once: 7 x 5 m, and beside it 7 x 4.5 m 3 m
    further along, the two open to each other from x = 3 to 7 m. The plane y = 5 m holds
    two of its walls, which face opposite ways (from x = 0 to 3 m, with its room on the
    side y < 5 m, and from x = 7 to 10 m, with its room on the side y > 5 m). ``extra``:
    the faces it has besides (each a list of its corners); ``early``: the early stage's
    settings."""
    plan = [(0, 0), (7, 0), (7, 5), (10, 5), (10, 9.5), (3, 9.5), (3, 5), (0, 5)]
    quads = [
        [(x0, y0, 0), (x1, y1, 0), (x1, y1, 3), (x0, y0, 3)]
        for (x0, y0), (x1, y1) in zip(plan, plan[1:] + plan[:1], strict=True)
    ]
    for z in (0, 3):
        for x0, y0, x1, y1 in ((0, 0, 7, 5), (3, 5, 10, 9.5)):
            quads.append([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)])
    quads += extra
    lines = []
    for n, quad in enumerate(quads):
        lines += [f"v {x} {y} {z}" for x, y, z in quad]
        lines.append("f " + " ".join(str(4 * n + i + 1) for i in range(4)))
    obj = folder / f"stepped_{extra[0][0][0]:g}.obj"
    obj.write_text("\n".join(lines) + "\n")
    return Room.from_scene(
        Scene.model_validate(
            {
                "geometry": {"file": str(obj)},
                "materials": {"wall": {"absorption": [0.1] * 8, "scattering": 0.0}},
                "default_material": "wall",
                "sources": [{"name": "s", "position": list(source)}],
                "listeners": [{"name": "l", "position": list(listener)}],
                "simulation": {
                    "seed": 1,
                    "ir_length_s": 0.3,
                    "scattering": {"from_size": False},
                    "early": early,
                },
            }
        )
    )


def _stepped_model(folder: Path) -> TraceModel:
    """The model of :func:`_stepped_room` with a panel 2 m high standing free in the
    opening, in the plane y = 5 m (from x = 3.5 to 6.5 m)."""
    panel = [(3.5, 5, 0), (6.5, 5, 0), (6.5, 5, 2), (3.5, 5, 2)]
    return TraceModel.from_room(_stepped_room(folder, [panel], (5.5, 4.0, 1.0), (5.0, 7.0, 1.0)))


def test_with_edge_paths_a_reflection_is_on_a_face_of_any_plane_in_its_place(
    tmp_path: Path,
) -> None:
    """Two walls that face opposite ways and a panel standing free between them lie in
    one geometric plane (TraceModel.geometric_plane), which is two of the model's planes
    (_stepped_model). With the switch on (EarlyStage._edge_paths) a path over edges that
    reflects off either is on a face of any plane in that place that it meets from the
    front, or that has a room on both sides (_face_in_place), whichever of the two
    planes it is written with. The planes in the places of a row of planes are all the
    planes there (_in_places)."""
    model = _stepped_model(tmp_path)
    planes = np.flatnonzero(
        (np.abs(model.plane_normal[:, 1]) > 0.999) & np.isclose(np.abs(model.plane_offset), 5.0)
    )
    assert len(planes) == 2
    assert model.geometric_plane[planes[0]] == model.geometric_plane[planes[1]]
    np.testing.assert_array_equal(
        _in_places(model, np.array([[planes[1], -1], [-1, -1]])), [planes, [-1, -1]]
    )
    tolerance = 1e-9 * 15.0

    def face(plane, x: float, z: float, side: float) -> int:
        point, image = np.array([x, 5.0, z]), np.array([x, side, z])
        return _face_in_place(model, int(plane), point, image, tolerance)

    for plane in planes:
        # The wall from x = 7 to 10 m, met from its room and not from behind, and the
        # one from x = 0 to 3 m, in the other of the two planes.
        far = face(plane, 8.5, 1.5, 7.0)
        near = face(plane, 1.5, 1.5, 3.0)
        assert far >= 0 and near >= 0
        assert model.face_plane[far] != model.face_plane[near]
        assert face(plane, 8.5, 1.5, 3.0) == -1 and face(plane, 1.5, 1.5, 7.0) == -1
        # The panel, met from either side, and nothing in the opening beside it.
        panel = face(plane, 5.0, 1.0, 3.0)
        assert model.face_two_sided[panel] and face(plane, 5.0, 1.0, 7.0) == panel
        assert face(plane, 3.2, 1.0, 3.0) == -1


def test_with_edge_paths_the_planes_that_hold_an_edge_go_by_place_less_its_own_faces(
    tmp_path: Path,
) -> None:
    """With the switch on (EarlyStage._edge_paths) the rays from an edge pass the faces
    of the planes in the places of the planes that hold it (_places_holding). The free
    panel of _stepped_model lies in one of the two planes y = 5 m, with the wall that
    faces the other way from x = 7 to 10 m: the rays from its top pass the walls in that
    place, but not the panel itself, whose faces follow the planes as -2 - face. A ray
    across the plane through the panel is stopped, and one through either wall is not
    (_clear). With an edge's own planes passed whole, the rays from it crossed its own
    faces: in the Z room (_z_room) turned by 30 degrees, with the source in the plane
    in the opening beside the panel, the level at 250 Hz was 0.3 dB higher (-15.06 dB
    for -15.37 dB)."""
    model = _stepped_model(tmp_path)
    diffraction = EdgeDiffraction(
        model, np.array([5.5, 4.0, 1.0]), speed_of_sound=343.0, air=np.zeros(8), edge_paths=True
    )
    edges = diffraction.edges
    planes = np.flatnonzero(
        (np.abs(model.plane_normal[:, 1]) > 0.999) & np.isclose(np.abs(model.plane_offset), 5.0)
    )
    panel = np.flatnonzero(model.face_two_sided)
    assert len(panel) == 2 and np.isin(model.face_plane[panel], planes).all()
    (top,) = np.flatnonzero(np.isclose(edges.start[:, 2], 2.0) & np.isclose(edges.end[:, 2], 2.0))
    row = diffraction.holding[top]
    np.testing.assert_array_equal(np.sort(row[row >= 0]), planes)
    np.testing.assert_array_equal(np.sort(-2 - row[row < -1]), panel)
    start = np.array([[5.0, 4.9, 1.0], [1.5, 4.9, 1.5], [8.5, 4.9, 1.5]])
    end = start + [0.0, 0.2, 0.0]
    beside = np.repeat(row[None], len(start), axis=0)
    np.testing.assert_array_equal(_clear(model, start, end, beside=beside), [False, True, True])


def test_with_edge_paths_no_path_goes_round_the_end_of_a_screen_that_meets_a_wall(
    tmp_path: Path,
) -> None:
    """A screen 2 m high across the first part of _stepped_room (x = 1.5 m, from y = 2
    m to the wall y = 5 m, whose plane holds a wall facing the other way elsewhere) is
    closed where it meets the wall: no path over the edge at that end. With the switch
    on (EarlyStage._edge_paths) the planes that hold that edge go by place
    (_places_holding), and leave out the plane of the wall it meets, as _planes_holding
    does, while the other plane in its place holds it: when they did not, rays from the
    edge passed the wall, and 65 early paths for 41 went round the end through it
    (-15.95 dB for -20.52 dB at 63 Hz). The 41 carry the floor (EdgeFade._floor), and 3
    more over edges are in its fade (floor_weights)."""
    screen = [(1.5, 2, 0), (1.5, 5, 0), (1.5, 5, 2), (1.5, 2, 2)]
    room = _stepped_room(
        tmp_path,
        [screen],
        (0.5, 4.2, 1.0),
        (2.5, 4.3, 1.1),
        method="image_sources",
        max_order=1,
        diffraction="first_order",
    )
    room.scene.simulation.early._edge_paths = True
    model = TraceModel.from_room(room)
    diffraction = EdgeDiffraction(
        model, np.array([0.5, 4.2, 1.0]), speed_of_sound=343.0, air=np.zeros(8), edge_paths=True
    )
    edges = diffraction.edges
    (end,) = np.flatnonzero(
        np.isclose(edges.start[:, :2], [1.5, 5.0]).all(axis=1)
        & np.isclose(edges.end[:, :2], [1.5, 5.0]).all(axis=1)
    )
    planes = np.flatnonzero(
        (np.abs(model.plane_normal[:, 1]) > 0.999) & np.isclose(np.abs(model.plane_offset), 5.0)
    )
    # The plane of the wall the screen meets: the one with the face above the screen.
    above, front = np.array([1.5, 5.0, 2.5]), np.array([1.5, 4.0, 2.5])
    wall = model.face_plane[_face_in_place(model, int(planes[0]), above, front, 1e-9)]
    row = diffraction.holding[end]
    np.testing.assert_array_equal(row[row >= 0], planes[planes != wall])
    paths = early_paths(room, threads=1)
    loud = paths.energy.max(axis=1) >= _free_floor((0.5, 4.2, 1.0), (2.5, 4.3, 1.1))
    assert np.sum(loud) == 41 and len(paths.order) == 44
    assert (paths.edge[~loud] >= 0).all()
    assert end not in paths.edge


def _z_room(folder: Path, source, listener) -> Room:
    """A Z-shaped room 3 m high: 5 x 6 m, and beside it 6 x 5 m from y = 4 to 9 m, the
    two open to each other from y = 4 to 6 m. The plane x = 5 m holds two of its walls,
    which face opposite ways (from y = 0 to 4 m, with its room on the side x < 5 m, and
    from y = 6 to 9 m, with its room on the side x > 5 m), and a panel 2 m high standing
    free in the opening (from y = 4.5 to 5.5 m), drawn first. Second-order diffraction,
    image sources to the second order and the switch on (EarlyStage._edge_paths)."""
    plan = [(0, 0), (5, 0), (5, 4), (11, 4), (11, 9), (5, 9), (5, 6), (0, 6)]
    quads = [[(5, 4.5, 0), (5, 5.5, 0), (5, 5.5, 2), (5, 4.5, 2)]]
    quads += [
        [(x0, y0, 0), (x1, y1, 0), (x1, y1, 3), (x0, y0, 3)]
        for (x0, y0), (x1, y1) in zip(plan, plan[1:] + plan[:1], strict=True)
    ]
    for z in (0, 3):
        for x0, y0, x1, y1 in ((0, 0, 5, 6), (5, 4, 11, 9)):
            quads.append([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)])
    lines = []
    for quad in quads:
        lines += [f"v {x} {y} {z}" for x, y, z in quad]
        lines.append("f -4 -3 -2 -1")
    obj = folder / "z.obj"
    obj.write_text("\n".join(lines) + "\n")
    room = Room.from_scene(
        Scene.model_validate(
            {
                "geometry": {"file": str(obj)},
                "materials": {"wall": {"absorption": [0.1] * 8, "scattering": 0.0}},
                "default_material": "wall",
                "sources": [{"name": "s", "position": list(source)}],
                "listeners": [{"name": "l", "position": list(listener)}],
                "simulation": {
                    "seed": 1,
                    "ir_length_s": 0.3,
                    "scattering": {"from_size": False},
                    "early": {
                        "method": "image_sources",
                        "max_order": 2,
                        "diffraction": "second_order",
                    },
                },
            }
        )
    )
    room.scene.simulation.early._edge_paths = True
    return room


def test_with_edge_paths_a_way_along_a_panel_in_line_with_two_walls_is_there_both_ways(
    tmp_path: Path,
) -> None:
    """In the Z room (_z_room) with the source and the listener in the plane of its
    walls and panel, at either end: with the switch on (EarlyStage._edge_paths) the
    paths are the same both ways round, and so is the level from 250 Hz up. A way over
    the corners at the two walls' ends with a reflection off the floor between them runs
    along the panel: the way from one corner to the floor passed the panel (the rays
    from an edge pass the planes that hold it, by place), and the way on from the floor
    to the other corner did not (it does now: _reflect_all's ``after``), so that such
    ways were there one way round only (0.29 dB from 250 Hz up). Below, the two paths
    over one corner and off one wall, with the source or the listener on the corner's
    face, are not the same both ways round, as without the switch (0.39 dB at 63 Hz and
    1.29 dB at 125 Hz; without it 0.91 and 0.31 dB)."""
    source, listener = (5.0, 0.8, 1.0), (5.0, 8.2, 1.5)
    ways = [
        early_paths(_z_room(tmp_path, a, b), threads=1)
        for a, b in ((source, listener), (listener, source))
    ]
    there, back = (np.sort(np.round(paths.distance_m, 9)) for paths in ways)
    np.testing.assert_array_equal(there, back)
    levels = [10.0 * np.log10(total_energy(paths)) for paths in ways]
    np.testing.assert_allclose(levels[0][2:], levels[1][2:], atol=0.01)


def _free_panel_room(folder: Path, turn: float) -> Room:
    """A room 10 x 8 x 3 m with a panel 2 m wide and 2 m high standing free in the plane
    x = 5 m (from y = 3 to 5 m), turned by ``turn`` degrees about z, with second-order
    diffraction and the switch on (EarlyStage._edge_paths): the source just past one end
    of the panel and above its top, the listener on its other side."""
    walls = [
        [(0, 0, 0), (10, 0, 0), (10, 0, 3), (0, 0, 3)],
        [(10, 0, 0), (10, 8, 0), (10, 8, 3), (10, 0, 3)],
        [(10, 8, 0), (0, 8, 0), (0, 8, 3), (10, 8, 3)],
        [(0, 8, 0), (0, 0, 0), (0, 0, 3), (0, 8, 3)],
        [(0, 0, 0), (0, 8, 0), (10, 8, 0), (10, 0, 0)],
        [(0, 0, 3), (10, 0, 3), (10, 8, 3), (0, 8, 3)],
    ]
    panel = [(5, 3, 0), (5, 5, 0), (5, 5, 2), (5, 3, 2)]
    cos, sin = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    rotation = np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])
    lines = []
    for quad in [*walls, panel]:
        lines += ["v " + " ".join(f"{c:.15g}" for c in rotation @ corner) for corner in quad]
        lines.append("f -4 -3 -2 -1")
    obj = folder / f"free_panel_{turn:g}.obj"
    obj.write_text("\n".join(lines) + "\n")
    room = Room.from_scene(
        Scene.model_validate(
            {
                "geometry": {"file": str(obj)},
                "materials": {"wall": {"absorption": [0.1] * 8, "scattering": 0.0}},
                "default_material": "wall",
                "sources": [{"name": "s", "position": (rotation @ [5.52, 5.93, 2.21]).tolist()}],
                "listeners": [{"name": "l", "position": (rotation @ [2.37, 2.82, 0.97]).tolist()}],
                "simulation": {
                    "seed": 1,
                    "ir_length_s": 0.3,
                    "scattering": {"from_size": False},
                    "early": {"max_order": 1, "diffraction": "second_order"},
                },
            }
        )
    )
    room.scene.simulation.early._edge_paths = True
    return room


@pytest.mark.parametrize("turn", [0.0, 30.0])
def test_with_edge_paths_a_way_off_the_floor_along_a_panel_is_there_turned_or_not(
    tmp_path: Path, turn: float
) -> None:
    """The path over a free panel's top past its end, down off the floor and back up over
    the top (_free_panel_room) runs in the panel's plane from the floor to the top,
    along the panel: it is not stopped by it there (_reflect_all, as _clear_along). In
    the room turned by 30 degrees that way lies in the plane within rounding, where a
    ray would meet the panel or not by how the coordinates round: the path is there
    both ways."""
    room = _free_panel_room(tmp_path, turn)
    got = _pairs_captured(room)
    fade = got["fade"]
    edges, model = fade.edges, fade.model
    (top,) = np.flatnonzero(np.isclose(edges.start[:, 2], 2.0) & np.isclose(edges.end[:, 2], 2.0))
    floor = _plane(model, 2, 0.0)
    chains = got["doubles"]["chains"]
    planes = chains["planes"]
    way = (chains["edges"] == top).all(axis=1) & (planes[:, 1, 0] == floor)
    way &= (planes[:, 1, 1:] < 0).all(axis=1) & (planes[:, [0, 2]] < 0).all(axis=(1, 2))
    (chain,) = np.flatnonzero(way)
    assert chains["exists"][chain]
    t1 = chains["geometry"]["t1"][chain]
    assert t1 < 0.0 or t1 > edges.length[top]  # past the top's end


def _drawn_panel_room(folder: Path, faces: list) -> Room:
    """A room 6 x 4 x 3 m with a panel 2 m wide and 2 m high standing free in the plane x =
    3 m, drawn as ``faces`` (each a list of its corners), with first-order diffraction,
    the image sources and the switch on (EarlyStage._edge_paths): the source on one side
    of the panel, the listener on the other."""
    box = [
        [(0, 0, 0), (0, 4, 0), (6, 4, 0), (6, 0, 0)],
        [(0, 0, 3), (6, 0, 3), (6, 4, 3), (0, 4, 3)],
        [(0, 0, 0), (6, 0, 0), (6, 0, 3), (0, 0, 3)],
        [(0, 4, 0), (0, 4, 3), (6, 4, 3), (6, 4, 0)],
        [(0, 0, 0), (0, 0, 3), (0, 4, 3), (0, 4, 0)],
        [(6, 0, 0), (6, 4, 0), (6, 4, 3), (6, 0, 3)],
    ]
    lines = ["g room"]
    for n, quad in enumerate([*box, *faces]):
        if n == len(box):
            lines.append("g panel")
        lines += [f"v {x} {y} {z}" for x, y, z in quad]
        lines.append("f -4 -3 -2 -1")
    obj = folder / f"drawn_panel_{len(faces)}_{faces[0][1][1]}.obj"
    obj.write_text("\n".join(lines) + "\n")
    room = Room.from_scene(
        Scene.model_validate(
            {
                "geometry": {"file": str(obj)},
                "materials": {"wall": {"absorption": [0.1] * 8, "scattering": 0.0}},
                "default_material": "wall",
                "sources": [{"name": "s", "position": [1.5, 2.0, 1.0]}],
                "listeners": [{"name": "l", "position": [4.5, 2.1, 1.1]}],
                "simulation": {
                    "ir_length_s": 0.5,
                    "scattering": {"from_size": False},
                    "early": {
                        "method": "image_sources",
                        "max_order": 2,
                        "diffraction": "first_order",
                    },
                },
            }
        )
    )
    room.scene.simulation.early._edge_paths = True
    return room


def test_with_edge_paths_a_panel_is_heard_alike_however_its_faces_are_drawn(
    tmp_path: Path,
) -> None:
    """A free-standing panel drawn once, drawn once the other way round, and drawn as two
    faces back to back (_drawn_panel_room): with the switch on (EarlyStage._edge_paths)
    the same early paths, bit for bit. Each edge open all round takes its frame with its
    normal's first component positive (_screen_frames), so that the angles round it do
    not depend on the drawing. With the frames as drawn, the panel drawn back to back
    was the panel drawn once to 3.5e-9 of a path's strongest band (500 Hz, the path over
    the panel's two upright ends along it): a frame and its mirror image give the paths
    only to rounding, which the phase curvature by finite differences
    (_phase_curvature) and the transition function's power series near its end (1e-8)
    make that large; with the curvature worked out exactly it was still 1.3e-9. And a
    ray that looks for a reflection off the panel away from its edges meets the face it
    passes from behind as soon as the one it reflects off (_reflect_all): drawn back to
    back, the panel lost the five paths that reflect off it and then off the wall behind
    the source on their way over its edges (295 paths for 300; -42.5 to -57.6 dB at
    63 Hz)."""
    front = [(3, 1, 0), (3, 3, 0), (3, 3, 2), (3, 1, 2)]
    found = []
    for faces in ([front], [front[::-1]], [front, front[::-1]]):
        paths = early_paths(_drawn_panel_room(tmp_path, faces))
        order = np.lexsort((paths.energy[:, 0], paths.distance_m, paths.edge))
        found.append((paths.edge[order], paths.order[order], paths.energy[order]))
        edges = _screen_frames(find_edges(TraceModel.from_room(_drawn_panel_room(tmp_path, faces))))
        panel = np.isclose(edges.wedge, 2.0)
        assert panel.sum() == 4
        np.testing.assert_array_equal(edges.normal[panel], [[1.0, 0.0, 0.0]] * 4)
    for other in found[1:]:
        for got, want in zip(other, found[0], strict=True):
            np.testing.assert_array_equal(got, want)
