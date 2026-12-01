"""The keys of paths over edges (chains): one key for all the ways of writing a chain,
and the reversed key for the chain taken the other way round. The edge fade's paths over
one edge, each in its own geometry: those the edge diffraction has too, as it has them,
and the jump of each wave across the boundary of its specular path."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from acoustic_spaces import Room, Scene
from acoustic_spaces.engine import edge_paths
from acoustic_spaces.engine.diffraction import EdgeDiffraction, find_edges
from acoustic_spaces.engine.edge_fade import EdgeFade
from acoustic_spaces.engine.model import TraceModel
from acoustic_spaces.engine.simulate import simulate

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


#: An absorbing, scattering roof and wall; the other faces rigid.
ROOF = {"absorption": [0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.7, 0.8], "scattering": 0.15}
WALL = {"absorption": [0.3, 0.25, 0.2, 0.15, 0.1, 0.1, 0.1, 0.1], "scattering": 0.05}
#: A directive source, turned so that it sends differently along each way.
DIRECTIVITY = {"pattern": [0.9, 0.8, 0.7, 0.5, 0.37, 0.25, 0.25, 0.25]}
ORIENTATION = {"yaw": 25.0, "pitch": 35.0, "roll": 0.0}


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
    lines, faces = [], []
    for name, quads in groups:
        faces.append(f"g {name}")
        for quad in quads:
            base = len(lines)
            lines += [f"v {x} {y} {z}" for x, y, z in quad]
            faces.append("f " + " ".join(str(base + i + 1) for i in range(4)))
    obj = folder / f"absorbing_{mode}_{top}_{wall}_{listener[2]}.obj"
    obj.write_text("\n".join(lines + faces) + "\n")
    scene = {
        "geometry": {"file": str(obj)},
        "materials": {
            "hard": {"absorption": [0.0] * 8, "scattering": 0.0},
            "roof": ROOF,
            "wall": WALL,
        },
        "default_material": "hard",
        "assignments": {"roof": "roof", "wall": "wall"} if wall else {"roof": "roof"},
        "sources": [
            {
                "name": "s",
                "position": list(SOURCE),
                "directivity": DIRECTIVITY,
                "orientation": ORIENTATION,
            }
        ],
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


def _captured(room: Room) -> dict:
    """What the simulation of ``room`` (one source, one listener) has as the edge fade's
    terms are asked for: the fade (``fade``), the specular paths (``paths``), the fade's
    paths over one edge (``singles``, EdgeFade._singles), the rows of the edge
    diffraction's paths over one edge that EdgeDiffraction._combos keeps (``combos``)
    and what EdgeDiffraction._single gives for them (``single``)."""
    got: dict = {}
    in_front, single, terms = EdgeDiffraction._in_front, EdgeDiffraction._single, EdgeFade.terms

    def keep_combos(self, listener, paths, c):
        got["combos"] = c
        return in_front(self, listener, paths, c)

    def keep_single(self, *args, **kwargs):
        got["single"] = single(self, *args, **kwargs)
        return got["single"]

    def keep_singles(self, listener, paths, max_delay_s, bent=None):
        got.update(fade=self, paths=paths)
        got["singles"] = self._singles(np.asarray(listener, dtype=float), paths, max_delay_s)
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
