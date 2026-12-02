"""The edge fade: every specular path takes the terms at the edges it passes, so that it
fades in and out at them, as exact solutions do."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from acoustic_spaces import Room, Scene
from acoustic_spaces.engine import early as early_stage
from acoustic_spaces.engine import early_paths
from acoustic_spaces.engine.clusters import Clusters
from acoustic_spaces.engine.coherent import total_energy
from acoustic_spaces.engine.diffraction import EdgeDiffraction, diffract, find_edges, sheets
from acoustic_spaces.engine.edge_fade import _FACE, EdgeFade
from acoustic_spaces.engine.model import TraceModel

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
#: The surfaces' extent (m): their far edges arrive too late to count.
EXTENT = 300.0
BANDS = 8


def _ground() -> list:
    a = EXTENT
    return [[(-a, -a, 0.0), (a, -a, 0.0), (a, a, 0.0), (-a, a, 0.0)]]


def _screen(y0: float, y1: float) -> list:
    """A thin screen in the plane x = 0 from y0 to y1, through the ground and far up."""
    a = EXTENT
    return [[(0.0, y0, -a), (0.0, y1, -a), (0.0, y1, a), (0.0, y0, a)]]


def _corner() -> list:
    """A building filling x > 0, y > 0, through the ground and far up."""
    a = EXTENT
    return [
        [(0.0, 0.0, -a), (0.0, 0.0, a), (0.0, a, a), (0.0, a, -a)],
        [(0.0, 0.0, -a), (a, 0.0, -a), (a, 0.0, a), (0.0, 0.0, a)],
    ]


def _free_strip() -> list:
    """A thin strip 1 m high standing free in the plane x = 0, its top at z = 0."""
    a = EXTENT
    return [[(0.0, -a, -1.0), (0.0, a, -1.0), (0.0, a, 0.0), (0.0, -a, 0.0)]]


def _two_screens(x0: float, x1: float, top0: float = 0.0, top1: float = 0.0) -> list:
    """Thin screens in the planes x = ``x0`` and x = ``x1``, their tops at z = ``top0``
    and ``top1``, and far down."""
    a = EXTENT
    return [
        [(x, -a, -a), (x, a, -a), (x, a, top), (x, -a, top)] for x, top in ((x0, top0), (x1, top1))
    ]


def _ceiling(height: float) -> list:
    a = EXTENT
    return [[(-a, -a, height), (-a, a, height), (a, a, height), (a, -a, height)]]


MODELS = {
    "screen end": lambda: _ground() + _screen(0.0, EXTENT),
    "gap": lambda: _ground() + _screen(2.0, EXTENT) + _screen(-EXTENT, -2.0),
    "corner": lambda: _ground() + _corner(),
    "strip": lambda: _ground() + _screen(-1.0, 1.0),
    "free strip": _free_strip,
    "two screens": lambda: _two_screens(0.0, 1.0),
    "two screens, the second higher": lambda: _two_screens(0.0, 2.0, 0.0, 0.4),
    "two screens close, the second 1 m higher": lambda: _two_screens(0.0, 0.5, 0.0, 1.0),
    "two screens close, the second 1 m lower": lambda: _two_screens(0.0, 0.5, 0.0, -1.0),
    "ceiling over two screens": lambda: _ceiling(1.0) + _two_screens(-1.0, 1.0),
}


class _Engine:
    """The early paths from ``source`` with the edge diffraction in ``mode``, every
    band added in pressure, with or without the fade."""

    def __init__(self, folder: Path, name: str, source, mode: str = "direct") -> None:
        lines, faces = [], []
        for quad in MODELS[name]():
            base = len(lines)
            lines += [f"v {x} {y} {z}" for x, y, z in quad]
            faces.append("f " + " ".join(str(base + i + 1) for i in range(4)))
        obj = folder / "fade.obj"
        obj.write_text("\n".join(lines + ["g surfaces"] + faces) + "\n")
        self.source = np.asarray(source, dtype=float)
        room = Room.from_scene(
            Scene.model_validate(
                {
                    "geometry": {"file": str(obj)},
                    "materials": {"hard": {"absorption": [0.0] * BANDS, "scattering": 0.0}},
                    "default_material": "hard",
                    "sources": [{"name": "s", "position": self.source.tolist()}],
                    "listeners": [{"name": "l", "position": (self.source + 1.0).tolist()}],
                }
            )
        )
        self.model = TraceModel.from_room(room)
        self.c = room.speed_of_sound()
        self.air = np.zeros(BANDS)
        self.candidates = early_stage.exhaustive_candidates(self.model, self.source, 2)
        self.diffraction = EdgeDiffraction(
            self.model,
            self.source,
            speed_of_sound=self.c,
            air=self.air,
            mode=mode,
            edges=find_edges(self.model),
            coherent=BANDS,
        )
        self.fade = EdgeFade(self.diffraction, self.candidates)

    def level(self, receiver, fade: bool = True) -> np.ndarray:
        """The level in each band, dB re the direct sound in free field."""
        receiver = np.asarray(receiver, dtype=float)
        paths = early_stage.find_paths(
            self.model,
            self.source,
            receiver,
            self.candidates,
            speed_of_sound=self.c,
            air=self.air,
            max_delay_s=0.5,
            coherent=BANDS,
        )
        bent = self.diffraction.apply(receiver, paths, 0.5)
        if fade:
            bent = self.fade.join(bent, self.fade.terms(receiver, paths, 0.5, bent))
        paths = bent
        squared = float(np.sum((receiver - self.source) ** 2))
        return 10.0 * np.log10(total_energy(paths) * 4.0 * np.pi * squared)


# The level (dB re the direct sound in free field) over a rigid ground, by images: the
# geometric paths from the source and its image in the ground, and each edge's exact
# term (Biot-Tolstoy-Medwin, validation/edge_diffraction.py), averaged over 96
# frequencies in each band (validation/edge_fade.py). The screen end's shadow boundary
# is at y = 1, the gap's at y = +-4, the corner's reflection boundary at x = -4.5 and its
# shadow boundary at x = 4.5; the reflection off the ground crosses each with the
# direct sound, and only the fade bends it with diffraction: direct. Off the strip 2 m
# wide, the reflection's boundary is at y = 2.875, and the edge diffraction bends only
# the reflection, not its copy off the ground.
EXACT = {
    ("screen end", (-4.0, -1.0, 0.5), (4.0, 0.95, 1.5)): [
        1.61, 0.99, 0.03, -3.02, -8.34, -1.37, -2.43, -2.05,
    ],
    ("screen end", (-4.0, -1.0, 0.5), (4.0, 1.05, 1.5)): [
        1.47, 0.79, -0.27, -3.42, -9.11, -2.27, -3.85, -4.0,
    ],
    ("screen end", (-4.0, -1.0, 0.5), (4.0, 2.5, 1.5)): [
        -0.26, -1.75, -3.9, -8.12, -17.77, -11.58, -16.87, -18.47,
    ],
    ("gap", (-4.0, 0.0, 0.5), (4.0, 3.9, 1.5)): [
        2.11, 1.03, 0.35, -2.27, -9.43, -0.53, -2.63, -0.91,
    ],
    ("gap", (-4.0, 0.0, 0.5), (4.0, 4.1, 1.5)): [
        1.87, 0.7, -0.17, -2.94, -10.73, -2.16, -5.08, -4.28,
    ],
    ("corner", (-3.0, 2.0, 0.5), (-4.6, -3.0, 1.5)): [
        5.68, 5.59, 4.16, -1.9, 4.03, 3.49, 2.81, 3.3,
    ],
    ("corner", (-3.0, 2.0, 0.5), (4.6, -3.0, 1.5)): [
        3.89, 2.75, 1.34, -1.65, -9.79, -1.19, -4.11, -3.09,
    ],
    ("corner", (-3.0, 2.0, 0.5), (6.5, -3.0, 1.5)): [
        3.34, 1.91, 0.12, -2.97, -11.72, -6.76, -10.14, -13.22,
    ],
    ("strip", (-4.0, -1.5, 0.5), (-3.0, 2.8031, 1.5)): [
        4.48, 5.67, 3.74, -3.49, 4.35, 2.29, 3.5, 3.02,
    ],
}  # fmt: skip


@pytest.mark.parametrize("case", list(EXACT), ids=lambda c: f"{c[0]} at {c[2]}")
def test_the_exact_solution(tmp_path: Path, case) -> None:
    name, source, receiver = case
    engine = _Engine(tmp_path, name, source)
    exact = np.array(EXACT[case])
    assert np.abs(engine.level(receiver) - exact).max() < 0.2
    # Without the fade the reflection off the ground steps at full strength: over 1 dB off.
    assert np.abs(engine.level(receiver, fade=False) - exact).max() > 1.0


def test_no_step_at_a_boundary(tmp_path: Path) -> None:
    """Across the screen end's shadow boundary, 1 cm at a time: the level changes no
    faster than the exact solution's, about 0.1 dB a centimetre at 1 kHz."""
    engine = _Engine(tmp_path, "screen end", (-4.0, -1.0, 0.5))
    ys = np.arange(0.9, 1.1, 0.01) + 0.0031  # none exactly on the boundary
    faded = np.array([engine.level((4.0, y, 1.5)) for y in ys])
    plain = np.array([engine.level((4.0, y, 1.5), fade=False) for y in ys])
    assert np.abs(np.diff(faded, axis=0)).max() < 0.25
    assert np.abs(np.diff(plain, axis=0)).max() > 5.0


def test_nothing_twice_where_the_edge_diffraction_bends_it(tmp_path: Path) -> None:
    """With first_order the edge diffraction bends the reflections off the corner's
    walls and off the ground; the fade adds nothing to what it does there."""
    engine = _Engine(tmp_path, "corner", (-3.0, 2.0, 0.5), mode="first_order")
    for x in (-4.6, 4.6, 6.5):
        faded, plain = engine.level((x, -3.0, 1.5)), engine.level((x, -3.0, 1.5), False)
        assert np.abs(faded - plain).max() < 0.01


#: BTM over the free strip's top and foot and over both along each face, with the direct
#: sound, 0.1 mm above the line of sight over the top from (-5, 0, -0.5) at (5, 0, 0.5),
#: averaged over 96 frequencies in each band (validation/edge_diffraction.py,
#: strip_sight).
_STRIP_SIGHT = [0.92, -0.33, -4.0, -7.67, -5.95, -5.57, -5.46, -5.9]


@pytest.mark.parametrize("mode", ["direct", "second_order"])
def test_no_step_at_the_line_of_sight_over_a_free_standing_strip(tmp_path: Path, mode: str) -> None:
    """Past the foot of a strip standing free, where the direct sound is found over its
    top, the edge diffraction leaves the foot's incident term out and the fade has it:
    the level does not step where the listener crosses the line of sight over the top,
    0.2 mm, and with ``second_order`` it is BTM's. The edge diffraction alone steps by
    3.4 dB at 63 Hz there (2.8 dB with ``second_order``)."""
    engine = _Engine(tmp_path, "free strip", (-5.0, 0.0, -0.5), mode)
    below, above = ((5.0, 0.0, 0.5 + dz) for dz in (-1e-4, 1e-4))
    assert np.abs(engine.level(above) - engine.level(below)).max() < 0.02
    plain = engine.level(above, fade=False) - engine.level(below, fade=False)
    assert abs(plain[0]) > 2.5
    if mode == "second_order":
        assert np.abs(engine.level(above) - np.array(_STRIP_SIGHT)).max() < 0.1


@pytest.mark.parametrize(
    ("name", "source", "receiver"),
    [
        ("two screens", (-3.0, 0.0, -1.0), (4.0, 0.0, -1.5)),
        ("two screens, the second higher", (-3.0, 0.0, -1.0), (5.0, 0.0, -1.5)),
        ("two screens close, the second 1 m higher", (-1.0, 0.0, -0.5), (1.5, 0.0, -0.5)),
        ("two screens close, the second 1 m lower", (-3.0, 0.0, -0.5), (1.5, 0.0, -2.5)),
    ],
)
def test_no_reflection_in_the_gap_between_two_screens(
    tmp_path: Path, name: str, source, receiver
) -> None:
    """Over two thin screens in a row the image sources test the reflections off the
    second screen's front and then the first's back, in the gap between them, and both
    screens stop that path. Each top's term reaches it with the other leg straight, but
    the two together make no path over both tops: with screens of one height its
    reflections lie at the tops, and with one higher, the reflection off the lower one's
    plane lies past its top, where only the tail of its own face's zone reaches. The
    fade adds nothing: the level is the edge diffraction's, as with ray tracing, which
    never tests that sequence. The product of the two terms moved the level by up to
    0.76 dB there (0.76 dB lower at 63 Hz and 0.53 dB higher at 125 Hz with the screens
    1 m apart, 0.37 dB higher at 125 Hz with the second 0.4 m higher), as a path 2.25 m
    longer than the one over both tops in the first; and by 0.47 and 0.54 dB at 125 Hz
    with the screens 0.5 m apart and 1 m apart in height, where the tail of the lower
    screen's face counted."""
    engine = _Engine(tmp_path, name, source, "second_order")
    assert np.abs(engine.level(receiver) - engine.level(receiver, fade=False)).max() < 1e-9


def test_a_product_over_two_edges_is_kept_where_its_path_can_be(tmp_path: Path) -> None:
    """Under a ceiling over two screens the reflection off the ceiling is stopped by both,
    and the path over both tops by way of the ceiling can be: the fade keeps the product
    of the two tops' terms, which makes the level 10.6 dB higher at 63 Hz than the edge
    diffraction's alone."""
    engine = _Engine(tmp_path, "ceiling over two screens", (-3.0, 0.0, -3.0), "second_order")
    receiver = (3.0, 0.0, -3.0)
    assert engine.level(receiver)[0] - engine.level(receiver, fade=False)[0] > 10.0


def _channel(closing: float) -> list:
    """Two walls 3 m high and 10 m long on a ground, x = 10 and x = 14 from y = -10 to
    0, and a closing wall ``closing`` m high between them at y = 0."""
    a = EXTENT

    def wall(x0, y0, x1, y1, top):
        return [(x0, y0, 0.0), (x1, y1, 0.0), (x1, y1, top), (x0, y0, top)]

    return [
        [(-a, -a, 0.0), (a, -a, 0.0), (a, a, 0.0), (-a, a, 0.0)],
        wall(10.0, -10.0, 10.0, 0.0, 3.0),
        wall(14.0, -10.0, 14.0, 0.0, 3.0),
        wall(10.0, 0.0, 14.0, 0.0, closing),
    ]


@pytest.mark.parametrize("mode", ["first_order", "second_order"])
def test_no_step_where_a_path_over_two_edges_reflects_at_a_third(tmp_path: Path, mode: str) -> None:
    """Over the walls of a channel, the path over both tops by way of the closing wall
    reflects off it at the tops' height: with the closing wall as high, exactly at its
    top. The product of the tops' terms takes what the wall gives back of that
    reflection (the Fresnel integral over it), a half at its top, and the level does
    not step as the closing wall's top moves by 0.2 mm across that point (under 0.01
    dB; a gate on whether the path can be stepped by 5 dB at 63 Hz and 9 dB at
    250 Hz)."""
    levels = []
    for closing in (3.0 - 1e-4, 3.0 + 1e-4):
        MODELS["channel"] = lambda closing=closing: _channel(closing)
        engine = _Engine(tmp_path, "channel", (0.0, -8.0, 1.5), mode)
        levels.append(engine.level((20.0, -4.0, 1.7)))
    del MODELS["channel"]
    assert np.abs(levels[1] - levels[0])[:4].max() < 0.01


def _top_and_plane(engine: _Engine, x: float) -> tuple[int, int]:
    """The edge along the top, at z = 0, of the screen in the plane x = ``x``, and that
    plane."""
    model, edges = engine.model, engine.diffraction.edges
    level = np.isclose(edges.start[:, 2], 0.0) & np.isclose(edges.end[:, 2], 0.0)
    top = int(np.flatnonzero(level & np.isclose(edges.start[:, 0], x))[0])
    upright = np.isclose(np.abs(model.plane_normal[:, 0]), 1.0)
    plane = int(np.flatnonzero(upright & np.isclose(np.abs(model.plane_offset), abs(x)))[0])
    return top, plane


def test_a_reflection_by_its_own_edge_gives_back_none_where_they_meet(tmp_path: Path) -> None:
    """A reflection off a screen's plane beside its top, on a path over the top that
    comes back to it, gives back none where it meets the top, from either side, though
    the zones of the long waves near the source lie off centre (a half-plane through
    the reflection gives back 0.92 of the whole plane at 63 Hz here): it rises from none
    on the screen, the share of the strip as wide on either side of the reflection as
    the top is from it, and is none past the top, where only the tail of the screen's
    zone reaches. Taking off the half-plane past the top on the screen side gave back
    0.85 there at 63 Hz from that side, and none from the other: a step."""
    engine = _Engine(tmp_path, "two screens", (-3.0, 0.0, -1.0), "second_order")
    top, plane = _top_and_plane(engine, 0.0)
    wavelength = (2.0 * np.pi / engine.diffraction.wavenumber).reshape(-1)
    own = np.array([top, top])

    def share(gap: float, edges=own) -> np.ndarray:
        at = np.array([0.0, 0.0, -gap])
        before, after = (
            at + 0.3 * np.array([-1.0, 0.0, 3.0]),
            at + 3.0 * np.array([-1.0, 0.0, -3.0]),
        )
        return engine.fade._zone_share(plane, at, before, after, edges, wavelength)

    assert share(1e-6, np.zeros(0, dtype=np.int64))[0] > 0.9
    for gap in (-1e-6, 1e-6):
        assert np.abs(share(gap)).max() < 1e-4
    assert np.abs(share(1e-3)).max() < 0.01
    assert np.abs(share(-0.3)).max() < 1e-6
    assert 0.05 < share(0.3)[0] < share(3.0)[0]


def test_a_reflection_by_its_own_edge_gives_back_none_on_a_face_that_ends(
    tmp_path: Path,
) -> None:
    """The same on a wall 1 m high that stands on a ground, as a face of its own: the
    long waves' zones reach past the wall's foot, and what is taken off near the top is
    what the faces give back past the line, so the reflection gives back none where it
    meets the top, and the share of the strip on either side of it away from there.
    Taking off the half-plane past the line, which takes off too what lies below the
    foot, where no face gives anything back, left 0.53 of the whole plane at 63 Hz
    where the reflection meets the top: over two roofs on a ground a path reflecting
    in the gap between them at their tops, which no path over both tops can take,
    counted one way round and not the other (0.7 dB at 63 Hz)."""
    a = EXTENT
    MODELS["wall on a ground"] = lambda: [
        [(-a, -a, 0.0), (a, -a, 0.0), (a, a, 0.0), (-a, a, 0.0)],
        [(0.0, -a, 0.0), (0.0, a, 0.0), (0.0, a, 1.0), (0.0, -a, 1.0)],
    ]
    engine = _Engine(tmp_path, "wall on a ground", (-3.0, 0.0, 1.5), "second_order")
    del MODELS["wall on a ground"]
    model, edges = engine.model, engine.diffraction.edges
    level = np.isclose(edges.start[:, 2], 1.0) & np.isclose(edges.end[:, 2], 1.0)
    top = int(np.flatnonzero(level & np.isclose(edges.start[:, 0], 0.0))[0])
    upright = np.isclose(np.abs(model.plane_normal[:, 0]), 1.0)
    plane = int(np.flatnonzero(upright & np.isclose(model.plane_offset, 0.0))[0])
    wavelength = (2.0 * np.pi / engine.diffraction.wavenumber).reshape(-1)

    def share(gap: float, own=None) -> np.ndarray:
        own = np.array([top, top]) if own is None else own
        at = np.array([0.0, 0.0, 1.0 - gap])
        before, after = (
            at + 0.3 * np.array([-1.0, 0.0, 0.3]),
            at + 3.0 * np.array([-1.0, 0.0, -0.3]),
        )
        return engine.fade._zone_share(plane, at, before, after, own, wavelength)

    assert 0.3 < share(1e-6, np.zeros(0, dtype=np.int64))[0] < 0.7
    for gap in (-1e-6, 1e-6):
        assert np.abs(share(gap)).max() < 1e-4
    assert np.abs(share(1e-3)).max() < 0.05
    assert 0.05 < share(0.1)[0] < share(0.3)[0] < share(0.6)[0]


def test_a_path_that_leaves_an_edge_off_its_own_face_carries_nothing(tmp_path: Path) -> None:
    """Under a ceiling over a block 1 m wide, the path from one top edge of the block
    to the other by way of the block's top and the ceiling leaves the first off the
    plane of its own face, just past it: the waves an edge bends hold its faces'
    reflections, so the product of the two edges' terms carries none of it, in either
    order. With the focus of the reflection's zones on its plane the zones' shares gave
    it up to 1.7 of it."""
    a = 20.0

    def block(x0, x1, z0, z1):
        return [
            [(x0, -a, z1), (x1, -a, z1), (x1, a, z1), (x0, a, z1)],
            [(x0, -a, z0), (x0, a, z0), (x1, a, z0), (x1, -a, z0)],
            [(x0, -a, z0), (x0, -a, z1), (x0, a, z1), (x0, a, z0)],
            [(x1, -a, z0), (x1, a, z0), (x1, a, z1), (x1, -a, z1)],
            [(x0, -a, z0), (x1, -a, z0), (x1, -a, z1), (x0, -a, z1)],
            [(x0, a, z0), (x0, a, z1), (x1, a, z1), (x1, a, z0)],
        ]

    MODELS["block under a ceiling"] = lambda: (
        block(0.0, 1.0, -0.8, 0.0)
        + [[(-60.0, -60.0, 1.5), (-60.0, 60.0, 1.5), (60.0, 60.0, 1.5), (60.0, -60.0, 1.5)]]
    )
    engine = _Engine(tmp_path, "block under a ceiling", (-3.0, 0.0, 0.5), "second_order")
    del MODELS["block under a ceiling"]
    model, edges, fade = engine.model, engine.diffraction.edges, engine.fade
    level = np.isclose(edges.start[:, 2], 0.0) & np.isclose(edges.end[:, 2], 0.0)
    level &= np.abs(edges.end[:, 1] - edges.start[:, 1]) > 10.0
    tops = [int(np.flatnonzero(level & np.isclose(edges.start[:, 0], x))[0]) for x in (1.0, 0.0)]
    flat = np.isclose(np.abs(model.plane_normal[:, 2]), 1.0)
    top = int(np.flatnonzero(flat & np.isclose(model.plane_offset, 0.0))[0])
    ceiling = int(np.flatnonzero(flat & np.isclose(np.abs(model.plane_offset), 1.5))[0])
    wavelength = (2.0 * np.pi / engine.diffraction.wavenumber).reshape(-1)
    offset = engine.diffraction.offset * fade._bisector
    start = np.array([[1.0, 0.0, 0.0]]) + offset[tops[0]]
    end = np.array([[0.0, 0.0, 0.0]]) + offset[tops[1]]
    for seq in ([top, ceiling], [ceiling, top]):
        weight = fade._joint_path(start, end, np.array([seq]), np.array([tops]), wavelength)
        assert np.all(weight == 0.0)
    # Off the ceiling alone, the path over the two edges is kept.
    weight = fade._joint_path(start, end, np.array([[ceiling]]), np.array([tops]), wavelength)
    assert weight.min() > 0.0


def test_a_path_over_two_edges_takes_the_order_its_reflections_come_in(tmp_path: Path) -> None:
    """Between two walls 2 m high that end at a facade, the path from one top to the
    other by way of the ground and the facade, whose planes are perpendicular and whose
    images commute, meets them in the order the geometry gives, not in the order of the
    path the image sources tested: the product of the tops' terms takes the weight of
    the order its points come in."""
    a = EXTENT

    def wall(x):
        return [(x, -a, 0.0), (x, 5.0, 0.0), (x, 5.0, 2.0), (x, -a, 2.0)]

    MODELS["walls at a facade"] = lambda: [
        [(-a, -a, 0.0), (a, -a, 0.0), (a, a, 0.0), (-a, a, 0.0)],
        wall(0.0),
        wall(2.0),
        [(-a, 5.0, 0.0), (a, 5.0, 0.0), (a, 5.0, a), (-a, 5.0, a)],
    ]
    engine = _Engine(tmp_path, "walls at a facade", (-1.0, 2.0, 1.0), "second_order")
    del MODELS["walls at a facade"]
    model, edges, fade = engine.model, engine.diffraction.edges, engine.fade
    ground = int(np.flatnonzero(np.isclose(model.plane_normal[:, 2], 1.0))[0])
    facade = int(np.flatnonzero(np.isclose(np.abs(model.plane_normal[:, 1]), 1.0))[0])
    level = np.isclose(edges.start[:, 2], 2.0) & np.isclose(edges.end[:, 2], 2.0)
    tops = [int(np.flatnonzero(level & np.isclose(edges.start[:, 0], x))[0]) for x in (0.0, 2.0)]
    wavelength = 2.0 * np.pi / engine.diffraction.wavenumber
    # From the first top 0.5 m from the facade to the second 2 m from it: the path
    # meets the facade first, then the ground.
    points = np.array([[(0.0, 4.5, 2.0), (2.0, 3.0, 2.0)]])
    start = points[:, 0] + engine.diffraction.offset * fade._bisector[[tops[0]]]
    end = points[:, 1] + engine.diffraction.offset * fade._bisector[[tops[1]]]
    weights = [
        fade._joint_path(start, end, np.array([seq]), np.array([tops]), wavelength.reshape(-1))
        for seq in ([ground, facade], [facade, ground])
    ]
    assert np.all(weights[0] == 0.0)
    assert np.all(weights[1] > 0.4)
    geometry = {"planes": np.array([[ground, facade]]), "order": np.array([2])}
    joint = fade._joint_weights(
        np.array([0]), points, np.array([tops]), np.array([[0, 4]]), geometry
    )
    assert np.allclose(joint.reshape(1, -1), weights[1])


def test_a_wall_of_another_room_in_the_plane_holds_no_zone() -> None:
    """In the bar and dining room joined by an archway in a thick wall, the bar's long
    wall lies in the plane of the dining room's, on the far side of the wall between
    them. A reflection off the dining room's wall gives back what that wall and its
    images in the walls it meets at the inside corners hold of the zone, and nothing
    of the bar's wall, which the wall between them hides: as much as with the bar's
    wall left out, and at 8 kHz what the whole plane would. Counting both made it 2,
    twice the whole plane's, at 8 kHz."""
    room = Room.from_yaml(EXAMPLES / "archway" / "scene.yaml")
    model = TraceModel.from_room(room)
    source = np.array([12.6, 6.4, 1.6])
    diffraction = EdgeDiffraction(
        model,
        source,
        speed_of_sound=room.speed_of_sound(),
        air=np.zeros(BANDS),
        mode="second_order",
        edges=find_edges(model),
        coherent=BANDS,
    )
    fade = EdgeFade(diffraction, early_stage.exhaustive_candidates(model, source, 2))
    wall = int(
        np.flatnonzero(
            np.isclose(model.plane_normal[:, 1], 1.0) & np.isclose(model.plane_offset, 0.0)
        )[0]
    )
    edges = diffraction.edges
    upright = np.isclose(edges.start[:, 0], 10.4) & np.isclose(edges.end[:, 0], 10.4)
    jamb = np.flatnonzero(upright & np.isclose(edges.start[:, 1], 3.0))[:1]
    own = np.concatenate([jamb, jamb])
    wavelength = (2.0 * np.pi / diffraction.wavenumber).reshape(-1)
    at, before, after = (16.25, 0.0, 1.427), (10.4, 3.0, 1.53), (26.0, 5.0, 1.25)
    args = (wall, np.array(at), np.array(before), np.array(after), own, wavelength)
    share = fade._zone_share(*args)
    faces = np.flatnonzero(np.isin(model.face_plane, fade._in_place(wall)))
    bar = faces[model.room.mesh.triangles[faces][:, :, 0].max(axis=1) < 10.2]
    assert len(bar) and len(bar) < len(faces)
    transparent = model.transparent.copy()
    try:
        model.transparent[bar] = True
        alone = fade._zone_share(*args)
    finally:
        model.transparent[:] = transparent
    assert np.allclose(share, alone, atol=1e-9)
    assert np.abs(share[-8:] - 1.0).max() < 0.02


def test_a_corner_on_a_clipping_line_adds_no_side() -> None:
    """On the bar's floor of the archway example the zones of a reflection lie on the
    floor, and the share is about all of it. A corner of a piece of the floor lies on
    the line of an inside corner's shadow; the point where the piece's side crosses
    that line, worked out from the corner, lay a rounding off it and made a side that
    turned back, which put each zone that did not reach it outside the piece: the
    share was 5.7 at 0.1 m."""
    room = Room.from_yaml(EXAMPLES / "archway" / "scene.yaml")
    model = TraceModel.from_room(room)
    diffraction = EdgeDiffraction(
        model,
        model.room.mesh.vertices.mean(axis=0),
        speed_of_sound=room.speed_of_sound(),
        air=np.zeros(BANDS),
        mode="second_order",
        edges=find_edges(model),
        coherent=BANDS,
    )
    fade = EdgeFade(diffraction, [])
    floor = int(
        np.flatnonzero(
            np.isclose(model.plane_normal[:, 2], 1.0) & np.isclose(model.plane_offset, 0.0)
        )[0]
    )
    at = np.array([3.81597713112511, 6.015272086267256, 1.1102230246251565e-16])
    before = np.array([4.238740560023109, 5.0082901254990695, 0.898539312376851])
    after = np.array([2.899648241887276, 8.197879659487306, 1.9475609141335186])
    own = np.array([0, 0])
    share = fade._zone_share(floor, at, before, after, own, np.array([0.1, 0.3, 1.0, 3.0]))
    assert np.abs(share[:2] - 1.0).max() < 1e-3
    assert share.max() < 1.1


def _leg(engine: _Engine, points, edges, seqs=()) -> np.ndarray:
    """(B,) the share of the legs of a path over ``edges`` (2,) through ``points``, off
    the planes ``seqs`` (:meth:`EdgeFade._leg_shares`), at each band's first frequency."""
    model, fade = engine.model, engine.fade
    points = np.asarray(points, dtype=float)
    seqs = np.asarray(seqs, dtype=np.int64)
    sources, targets = [points[0]], [points[-1]]
    for plane in seqs.tolist():
        sources.append(model.mirror(sources[-1][None], np.array([plane]))[0])
    for plane in seqs[::-1].tolist():
        targets.insert(0, model.mirror(targets[0][None], np.array([plane]))[0])
    wavelength = (2.0 * np.pi / engine.diffraction.wavenumber).reshape(-1)
    share = fade._leg_shares(
        points, np.stack(sources), np.stack(targets), seqs, np.asarray(edges), wavelength
    )
    return share.reshape(engine.diffraction.wavenumber.shape)[:, 0]


def _far_plate() -> list:
    """A plate far off whose upright edges stand in for the edges a path goes over."""
    return [[(-1.0, 60.0, -50.0), (1.0, 60.0, -50.0), (1.0, 60.0, -49.0), (-1.0, 60.0, -49.0)]]


def _far_edges(engine: _Engine) -> np.ndarray:
    edges = engine.diffraction.edges
    upright = np.isclose(edges.start[:, 1], 60.0) & np.isclose(edges.end[:, 1], 60.0)
    upright &= np.isclose(edges.start[:, 0], edges.end[:, 0])
    return np.flatnonzero(upright)[:2]


def test_a_leg_lets_by_what_kirchhoff_s_integral_over_the_planes_it_passes_does(
    tmp_path: Path,
) -> None:
    """A leg of a path over two edges lets by what the faces in each plane it passes
    through leave free of the Fresnel integral over the plane: a quarter of it at the
    corner of a quarter plane, from either side of either edge; a half where it grazes
    the top of a long screen, from above and below; next to all of it past a square 6 cm
    wide on a leg 10 m long; and all of it beside a shelf it runs along. A face the leg
    passed through let by the half-plane past the nearest edge of its plane, and an edge
    it passed by only the strip of the half-plane beside it, so that the level stepped by
    3 to 7 dB where a small panel moved a tenth of a millimetre across a leg."""
    a, h = EXTENT, 0.03
    cases = {
        "quarter plane": [[(0.0, 0.0, 0.0), (0.0, a, 0.0), (0.0, a, a), (0.0, 0.0, a)]],
        "long screen": [[(0.0, -a, -a), (0.0, a, -a), (0.0, a, 0.0), (0.0, -a, 0.0)]],
        "small square": [[(0.0, -h, -h), (0.0, h, -h), (0.0, h, h), (0.0, -h, h)]],
        "shelf": [[(-2.0, -0.5, 0.05), (1.0, -0.5, 0.05), (1.0, 0.5, 0.05), (-2.0, 0.5, 0.05)]],
    }
    shares = {}
    for name, faces in cases.items():
        MODELS[name] = lambda faces=faces: faces + _far_plate()
        engine = _Engine(tmp_path, name, (-5.0, -1.0, 1.0))
        del MODELS[name]
        edges = _far_edges(engine)
        shares[name] = {
            (y, z): _leg(engine, [(-5.0, y, z), (5.0, y, z)], edges)
            for y, z in ((1e-6, 1e-6), (-1e-6, -1e-6), (1e-6, -1e-6), (0.0, 0.0))
        }
    for y, z in ((1e-6, 1e-6), (-1e-6, -1e-6), (1e-6, -1e-6)):
        assert np.abs(shares["quarter plane"][y, z] - 0.75).max() < 1e-3
    for y, z in ((1e-6, 1e-6), (-1e-6, -1e-6)):
        assert np.abs(shares["long screen"][y, z] - 0.5).max() < 1e-3
    assert np.abs(shares["small square"][0.0, 0.0] - 1.0).max() < 0.005
    assert np.allclose(shares["shelf"][0.0, 0.0], 1.0)


def test_a_small_panel_across_a_leg_moves_the_level_smoothly(tmp_path: Path) -> None:
    """Under the ceiling over two screens, a panel 6 cm wide and 2 m long stands across
    the leg from the first top to the ceiling of the path over both tops: as its end
    moves a tenth of a millimetre across the leg, the level changes by less than 0.01 dB
    in every band (it stepped by 3 to 7 dB)."""
    corner = np.array([-0.5, 0.0, 0.5])
    across = np.array([1.0, 0.0, -1.0]) / np.sqrt(2.0)

    def panel(end: float) -> list:
        return [
            tuple(corner + s * across + (0.0, y, 0.0))
            for s, y in ((-0.03, end), (0.03, end), (0.03, end + 2.0), (-0.03, end + 2.0))
        ]

    levels = []
    for end in (5e-5, -5e-5):
        MODELS["panel"] = lambda end=end: _ceiling(1.0) + _two_screens(-1.0, 1.0) + [panel(end)]
        engine = _Engine(tmp_path, "panel", (-3.0, 0.0, -3.0), "second_order")
        del MODELS["panel"]
        levels.append(engine.level((3.0, 0.0, -3.0)))
    assert np.abs(levels[1] - levels[0]).max() < 0.01


def test_a_leg_leaves_out_what_lies_inside_its_edge_and_past_its_mirror(
    tmp_path: Path,
) -> None:
    """A block's end wall lies behind its front and under its top: a leg from the edge
    between the front and the top that passes the end wall's plane in front of the
    block leaves the end wall out, as the waves the edge bends are those of a wedge
    that goes on there; so does a leg from a reflection off the front near its end, as
    the path goes on straight through the mirror there. Taken from the far plate's edge
    instead, the same leg counts the end wall."""
    a = 30.0
    MODELS["block"] = lambda: [
        [(-a, -6.0, 0.0), (a, -6.0, 0.0), (a, -6.0, 15.0), (-a, -6.0, 15.0)],
        [(-a, -6.0, 15.0), (a, -6.0, 15.0), (a, -20.0, 15.0), (-a, -20.0, 15.0)],
        [(a, -6.0, 0.0), (a, -20.0, 0.0), (a, -20.0, 15.0), (a, -6.0, 15.0)],
        [(-a, -6.0, 0.0), (-a, -6.0, 15.0), (-a, -20.0, 15.0), (-a, -20.0, 0.0)],
        [(-a, -20.0, 0.0), (-a, -20.0, 15.0), (a, -20.0, 15.0), (a, -20.0, 0.0)],
        *_far_plate(),
    ]
    engine = _Engine(tmp_path, "block", (0.0, 0.0, 1.0))
    del MODELS["block"]
    edges, model = engine.diffraction.edges, engine.model
    far = _far_edges(engine)
    level = np.isclose(edges.start[:, 2], 15.0) & np.isclose(edges.end[:, 2], 15.0)
    top = int(np.flatnonzero(level & np.isclose(edges.start[:, 1], -6.0))[0])
    leg = [(-14.4, -6.0, 15.0) + 1e-3 * engine.fade._bisector[top], (44.0, 6.0, 1.3)]
    assert np.allclose(_leg(engine, leg, [top, far[0]]), 1.0)
    assert np.abs(_leg(engine, leg, far) - 1.0).max() > 0.1
    front = int(
        np.flatnonzero(
            np.isclose(np.abs(model.plane_normal[:, 1]), 1.0)
            & np.isclose(np.abs(model.plane_offset), 6.0)
        )[0]
    )
    # Off the front near its end, on to beyond the end wall.
    start, end = np.array([0.0, 0.0, 2.0]), np.array([40.0, -3.0, 2.0])
    image = model.mirror(start[None], np.array([front]))[0]
    t = (-6.0 - image[1]) / (end[1] - image[1])
    at = image + t * (end - image)
    assert at[0] < a
    assert np.allclose(_leg(engine, [start, at, end], far, [front]), 1.0)
    assert np.abs(_leg(engine, [at, end], far) - 1.0).max() > 0.1


def test_diffract_adds_the_fade_with_the_plane_sequences(tmp_path: Path) -> None:
    """``diffract`` with the plane sequences the early stage tested adds the fade's terms
    to the edge diffraction's, as a simulation does; without them it is the edge
    diffraction alone."""
    engine = _Engine(tmp_path, "free strip", (-5.0, 0.0, -0.5))
    receiver = np.array([5.0, 0.0, 0.5001])
    paths = early_stage.find_paths(
        engine.model,
        engine.source,
        receiver,
        engine.candidates,
        speed_of_sound=engine.c,
        air=engine.air,
        max_delay_s=0.5,
        coherent=BANDS,
    )
    squared = float(np.sum((receiver - engine.source) ** 2))
    for candidates, fade in ((engine.candidates, True), (None, False)):
        found = diffract(
            engine.model,
            engine.source,
            receiver,
            paths,
            speed_of_sound=engine.c,
            air=engine.air,
            max_delay_s=0.5,
            mode="direct",
            coherent=BANDS,
            candidates=candidates,
        )
        level = 10.0 * np.log10(total_energy(found) * 4.0 * np.pi * squared)
        assert np.allclose(level, engine.level(receiver, fade=fade), rtol=0.0, atol=1e-9)


def test_the_street_garden_has_no_step() -> None:
    """The passing car in the street example, heard in the garden: where its reflection
    off the offices and the road comes through the gap between the houses and the
    barrier, the level stepped by 11.9 dB(A) in 0.5 m of road."""
    scene = Scene.from_yaml(EXAMPLES / "street" / "scene.yaml")
    car = next(s for s in scene.sources if s.name == "car")
    weights = 10 ** ((np.array(car.level_db) + [-26.2, -16.1, -8.6, -3.2, 0, 1.2, 1, -1.1]) / 10)
    levels = []
    for x in (-42.5, -42.0):
        moved = car.model_copy(update={"position": (x, -2.0, 0.05), "trajectory": None})
        moved = moved.model_copy(update={"enabled": True})
        paths = early_paths(scene.model_copy(update={"sources": [moved]}), "car", "garden")
        levels.append(10 * np.log10(np.sum(total_energy(paths) * weights)))
    assert abs(levels[1] - levels[0]) < 1.5


@pytest.mark.parametrize("x", [-41.61, 30.40])
def test_the_street_garden_goes_on_where_a_second_event_stops_a_path(x: float) -> None:
    """Where the reflection off the offices of a path that the barrier or the houses
    block reaches an end of the façade, two events stop the path instead of one: 1 cm
    further on, the level in the garden changes in every band as it did over the
    centimetre before, to 0.25 dB. Such a path was left out with its terms (up to 1.9 dB
    at 500 Hz at once); then the products of its terms took the delay of one of them,
    so that the band's frequencies stopped interfering with them unlike on the other
    side of the step (0.28 dB at 125 Hz). What is left at -41.61 m (0.23 dB at 125 Hz)
    is the legs of the products of the façade's end's and the garden wall's terms,
    which pass 1.1 m beside the houses' corner and take what Kirchhoff's integral over
    the plane of the houses' end wall lets by there (0.65 to 0.71 at 63 Hz), while the
    garden wall's term alone, 1 cm on, takes nothing for its leg (a known issue); at
    30.40 m 0.08 dB, the paths over the edges below the edge diffraction's least
    energy, which are left out, as they change from one side to the other."""
    scene = Scene.from_yaml(EXAMPLES / "street" / "scene.yaml")
    car = next(s for s in scene.sources if s.name == "car")
    levels = []
    for at in (x - 0.01, x, x + 0.01):
        moved = car.model_copy(update={"position": (at, -2.0, 0.05), "trajectory": None})
        moved = moved.model_copy(update={"enabled": True})
        paths = early_paths(scene.model_copy(update={"sources": [moved]}), "car", "garden")
        levels.append(10 * np.log10(total_energy(paths)))
    before, after = np.diff(levels, axis=0)
    assert np.abs(after - before).max() < 0.25


@pytest.mark.parametrize(
    ("listener", "x", "most"),
    [
        ("garden", 0.0, 0.5),
        ("garden", 60.01, 0.5),
        ("pavement", 50.01, 0.5),
        ("garden", 10.01, 1.0),
    ],
)
def test_the_street_does_not_step_where_the_barrier_s_top_fades(
    listener: str, x: float, most: float
) -> None:
    """Paths over the barrier's top fade out past its ends. Where the edge diffraction's
    term of a path fades, the fade must leave it out whether its path is found or not
    (in the garden at x = 0.00 and 60.01 m it counted it again, by up to 2.1 dB at 63
    and 500 Hz in 1 cm), and must count it on the lit side where the path's reflection
    lies on another face in the same plane, the houses' façade (on the pavement at
    x = 50.01 m, 0.95 dB at 63 Hz). Where the car crosses the plane of the houses' end
    wall, at x = 10.01 m, the fade's path off the plane over the top was taken for the
    edge diffraction's over the top's image in the plane, which is as long, and taken
    off as if it were there (1.7 dB at 125 Hz); the sound over the houses' corner dips
    there anyway, by 0.6 dB at 250 Hz in that centimetre before the fade."""
    scene = Scene.from_yaml(EXAMPLES / "street" / "scene.yaml")
    car = next(s for s in scene.sources if s.name == "car")
    levels = []
    for at in (x - 0.01, x):
        moved = car.model_copy(update={"position": (at, -2.0, 0.05), "trajectory": None})
        moved = moved.model_copy(update={"enabled": True})
        paths = early_paths(scene.model_copy(update={"sources": [moved]}), "car", listener)
        levels.append(10 * np.log10(total_energy(paths)))
    # But 8 kHz, where a centimetre is a quarter of a wavelength.
    assert np.abs(levels[1] - levels[0])[:-1].max() < most


@pytest.mark.parametrize("y", [6.135, 7.325])
def test_the_terms_of_a_narrow_face_cancel_in_energy_too(y: float) -> None:
    """Behind the archway's wall, where the reflection off the arch's jamb (40 cm deep)
    appears: the terms of the jamb's two edges nearly cancel in pressure, and added in
    energy (from 250 Hz up) they made the level step by up to 4.4 dB in 1 cm; with the
    cross terms between the terms of one event, by 1.4 dB. As pieces of the waves they
    join (the jamb's diffracted wave and the reflection's), with the events a path gets
    past split alike, by 0.03 dB or less up to 1 kHz and 0.12 dB at 8 kHz, as it does
    with every band in pressure."""
    scene = Scene.from_yaml(EXAMPLES / "archway" / "scene.yaml")
    room = Room.from_scene(scene)
    listener = next(item for item in scene.listeners if item.name == "behind the wall")
    levels = []
    for at in (y - 0.005, y + 0.005):
        moved = listener.model_copy(update={"position": (7.6, at, 1.2)})
        moved_room = Room.from_scene(scene.model_copy(update={"listeners": [moved]}), reuse=room)
        levels.append(10 * np.log10(total_energy(early_paths(moved_room, "singer", moved.name))))
    assert np.abs(levels[1] - levels[0])[2:].max() < 0.15


def test_a_term_goes_on_past_the_foot_of_its_edge_as_the_edge_s_image() -> None:
    """Behind the archway's wall at y = 6.32 m, a third-order reflection that the jamb
    cuts off (off the bar's side wall, the floor and the dining room's far wall) takes
    the term of the jamb's corner on the leg the jamb blocks, where the path over the
    corner touches it just above the floor. A centimetre on, that point lies below the
    corner's foot: the corner goes on as its image in the floor, the path over the
    image is the path over the corner on the leg after the floor bounce, and its term
    is the blocked leg's. The term ended there instead, and the level stepped by
    0.63 dB at 125 Hz and 0.11 dB from 250 Hz to 1 kHz; now it changes over that
    centimetre as it does over the centimetres either side, within 0.04 dB. The level
    has a slope of its own there (up to 0.05 dB a centimetre at 63 Hz, where the
    reflections and the terms nearly cancel), which is no step."""
    scene = Scene.from_yaml(EXAMPLES / "archway" / "scene.yaml")
    room = Room.from_scene(scene)
    listener = next(item for item in scene.listeners if item.name == "behind the wall")
    levels = []
    for at in (6.31, 6.32, 6.33, 6.34):
        moved = listener.model_copy(update={"position": (7.6, at, 1.2)})
        moved_room = Room.from_scene(scene.model_copy(update={"listeners": [moved]}), reuse=room)
        levels.append(10 * np.log10(total_energy(early_paths(moved_room, "singer", moved.name))))
    change = np.diff(levels, axis=0)[:, :5]
    assert np.abs(change[1] - 0.5 * (change[0] + change[2])).max() < 0.04


@pytest.fixture(scope="module")
def gallery() -> Room:
    return Room.from_yaml(EXAMPLES / "gallery" / "scene.yaml")


@pytest.mark.parametrize(
    ("x", "y", "band"),
    [
        # The terms' cross terms with their paths (in the bands added in energy) went to
        # other paths: the edge diffraction hands its paths back sorted by arrival.
        (4.0, 14.66, 7),
        # Of the two orders of a reflection off the floor and off wall_1 (perpendicular
        # planes, one image), the one that cannot be was kept, and that one never fades.
        (5.5, 10.49, 0),
        # The floor bounce of a path off the floor and wall_6 lies just behind wall_3,
        # where the corner stands on the floor: the leg blocked by the corner's face
        # next to it stops the path, and the path over the corner reflects off the floor
        # in front of wall_3, which is what has to be clear.
        (3.0, 12.0, 0),
        # The same for the last bounce of ceiling, floor, ceiling, where the corner
        # meets the ceiling.
        (5.5, 8.92, 0),
        # Into the plane of wall_3 the size scattering weakens a third reflection off it
        # (as the early stage has it), and the wave of the corner that takes over from
        # it behind the plane was not weakened alike.
        (3.0, 7.99, 0),
        # At 7.20 a path missed reflects where the planes of wall_3 and wall_6 meet,
        # and was left out.
        (4.0, 7.19, 0),
        # At 12.00 the paths over the corner reach it at its top, where it meets the
        # ceiling, and neither the leg before the reflection off the ceiling nor the leg
        # after it took them.
        (4.0, 11.99, 2),
        # A path off the ceiling, the floor and the ceiling again, whose last reflection
        # lies past the ceiling's face where the corner blocks the leg after it: two
        # events stop it, and it was left out with its terms.
        (5.5, 11.99, 0),
        # Off wall_6, wall_7 and wall_2 (wall_7 perpendicular to the others): before
        # 16.40 the path reflects off wall_2 before wall_7, an order the rays had not
        # found, and the fade looked at no other.
        (3.0, 16.39, 0),
    ],
)
def test_no_step_round_the_gallery_corner(gallery: Room, x: float, y: float, band: int) -> None:
    """Round the gallery's corner (8, 8), with reflections of up to third order: 1 cm
    further on, the level changes by less than 0.1 dB; with each of these bugs it
    stepped by 0.2 to 2.2 dB there."""
    scene = gallery.scene
    visitor = scene.listeners[1]
    levels = []
    for at in (y, y + 0.01):
        moved = visitor.model_copy(update={"position": (x, at, 1.6)})
        room = Room.from_scene(scene.model_copy(update={"listeners": [moved]}), reuse=gallery)
        levels.append(10 * np.log10(total_energy(early_paths(room, max_order=3))[band]))
    assert abs(levels[1] - levels[0]) < 0.1


def test_a_path_missed_at_the_foot_of_the_gallery_s_wall_4(gallery: Room) -> None:
    """For the listener round the gallery's corner, as anywhere on the line x = 4 m 1.6 m
    high, a path off the floor and wall_6 that the early stage does not find reflects
    off the floor (as the image method places it) right at the foot of wall_4, where the
    floor's face stops. That face goes on only inside, so the leg arriving there is the
    one that crosses wall_4's plane, as for a listener 1 um farther from wall_6, where
    the reflection lies on the face; the level lies within 0.01 dB of the levels 1 um
    either side in every band. Taking the leg leaving it, as where the reflection lies
    past the face, gave 1.1 dB less at 63 Hz."""
    scene = gallery.scene
    listener = next(item for item in scene.listeners if item.name == "round the corner")
    levels = []
    for x in (4.0 - 1e-6, 4.0, 4.0 + 1e-6):
        moved = listener.model_copy(update={"position": (x, 15.0, 1.6)})
        room = Room.from_scene(scene.model_copy(update={"listeners": [moved]}), reuse=gallery)
        levels.append(10 * np.log10(total_energy(early_paths(room))))
    assert np.abs(levels[1] - levels[0]).max() < 0.01
    assert np.abs(levels[1] - levels[2]).max() < 0.01


def test_the_waves_keep_the_edge_fade_s_pieces_as_they_come(gallery: Room, monkeypatch) -> None:
    """The edge fade leaves out the pieces with nothing in them before it keeps their
    pressure, so that the waves keep the others as they come: they left those out by
    copying the rest, while the pages they came from stayed for the pieces next to them."""
    kept, left_out = [], []
    add, heard = Clusters.add, EdgeFade._heard

    def counted_add(self, rows, keys, pressure, distance, anchor=False, own=None):
        if np.asarray(pressure).dtype == np.complex64:
            energy = np.mean(np.abs(pressure) ** 2, axis=2)
            kept.append(energy.max(axis=1, initial=0.0) > 0.0)
        return add(self, rows, keys, pressure, distance, anchor, own)

    def counted_heard(self, pressure):
        out = heard(self, pressure)
        left_out.append(int(np.sum(~out["heard"])))
        return out

    monkeypatch.setattr(Clusters, "add", counted_add)
    monkeypatch.setattr(EdgeFade, "_heard", counted_heard)
    early_paths(gallery, max_order=3)
    assert sum(left_out) > 0 and kept and all(some.all() for some in kept)


def test_a_block_of_reflections_alone(tmp_path: Path) -> None:
    """A block of events with no leg in it still gives the edges of its reflections'
    planes to test, and an empty one gives none (in a city of 1,600 buildings a block
    had no leg, and the fade failed)."""
    fade = _Engine(tmp_path, "corner", (-3.0, 2.0, 0.5)).fade
    table = {"kind": np.array([_FACE]), "plane": np.array([1]), "ends": np.full((1, 2, 1), -1)}
    slot, edge = fade._pairs(table, np.array([0]))
    assert len(slot) == len(edge) > 0
    assert np.all(slot == 0)
    slot, edge = fade._pairs(table, np.array([], dtype=int))
    assert len(slot) == len(edge) == 0


@pytest.mark.parametrize(("order", "mode", "y"), [(0, "direct", 8.5), (1, "first_order", 16.3)])
def test_nothing_where_the_edge_diffraction_has_every_path(
    gallery: Room, monkeypatch, order: int, mode: str, y: float
) -> None:
    """Round the gallery's corner, where the edge diffraction bends every path the early
    stage follows, the fade changes nothing (past the foot of a strip standing free it
    adds the term the edge diffraction leaves out:
    :func:`test_no_step_at_the_line_of_sight_over_a_free_standing_strip`). It took away
    the terms of reflections off faces whose planes the listener is behind, though the
    early stage follows them nowhere at that order: at 63 Hz the level stepped by 2.9 dB
    where the listener crossed wall_3's plane (y = 8) and was up to 4.1 dB low beyond
    it."""
    scene = gallery.scene
    moved = scene.listeners[1].model_copy(update={"position": (4.0, y, 1.6)})
    room = Room.from_scene(scene.model_copy(update={"listeners": [moved]}), reuse=gallery)
    faded = total_energy(early_paths(room, max_order=order, diffraction=mode))
    monkeypatch.setattr(EdgeFade, "terms", lambda self, *args: None)
    plain = total_energy(early_paths(room, max_order=order, diffraction=mode))
    assert np.abs(10 * np.log10(faded / plain)).max() < 0.05


def _outdoors(
    listener,
    *,
    barrier_m: float = 3.0,
    shed: bool = False,
    source=(0.0, 0.0, 1.0),
    path=((10, -30), (10, 30)),
    behind=None,
    half_m: float = 100.0,
    hard: float = 0.05,
    **early,
) -> Room:
    """A ``source`` (by default 1 m over a ground that reaches ``half_m`` each way), a
    barrier ``barrier_m`` high along ``path`` (by default 10 m away, along y), with
    ``behind`` another as high along that path, and, with ``shed``, a shed as high as the
    barrier out of the way; the barriers and the shed absorb ``hard`` in every band."""
    geometry = {
        "ground": {"extent": [[-half_m, -half_m], [half_m, half_m]], "sky": 40},
        "barriers": [
            {"name": name, "path": [list(p) for p in line], "height": barrier_m}
            for name, line in (("wall", path), ("wall_2", behind))
            if line is not None
        ],
    }
    if shed:
        footprint = [[20, 20], [26, 20], [26, 26], [20, 26]]
        geometry["buildings"] = [{"name": "shed", "footprint": footprint, "height": barrier_m}]
    return Room.from_scene(
        Scene.model_validate(
            {
                "geometry": geometry,
                "materials": {
                    "ground": {"absorption": [1.0 if shed else 0.0] * 8, "scattering": 0.0},
                    "hard": {"absorption": [hard] * 8, "scattering": 0.0},
                },
                "default_material": "ground",
                "assignments": {"wall": "hard", "wall_2": "hard", "shed": "hard"},
                "sources": [{"name": "s", "position": list(source)}],
                "listeners": [{"name": "l", "position": list(listener)}],
                "simulation": {
                    "ir_length_s": 0.3,
                    "early": {"method": "image_sources", **early},
                },
            }
        )
    )


@pytest.mark.parametrize("height", [1.5, 8.0])
def test_a_barrier_top_is_not_on_the_leg_before_the_ground(monkeypatch, height: float) -> None:
    """Behind a barrier on a rigid ground the edge diffraction bends the direct sound and
    the reflection off the ground before the barrier and after it: the fade adds
    nothing. The leg before the reflection had taken the top's term too, where the line
    to the listener's image passes the barrier beyond the ground, as well as the leg
    after it, which the top blocks: up to 0.8 dB less at 125 Hz."""
    room = _outdoors((20.0, 0.0, height), max_order=2, diffraction="first_order")
    faded = total_energy(early_paths(room))
    monkeypatch.setattr(EdgeFade, "terms", lambda self, *args: None)
    plain = total_energy(early_paths(room))
    assert np.abs(10 * np.log10(faded / plain)).max() < 0.01


#: Behind a barrier 20 m long on a rigid ground, from a source 1.5 m up 2 m in from its
#: end: the listeners either side of the heights where the reflection off the ground
#: crosses the barrier's foot (1.5 m) and where the paths over the end and the top that
#: reflect off the ground before them pass the ground there, and on the plane of the
#: top with the source there too; and behind the barrier bent 5 m from that end, where
#: the face of its far end lies in the other part's plane, and where the reflection lies
#: in front of the bent part's foot, past the plane of the near end's face; so behind a
#: curved one (six parts 4 m long, each turned 8 degrees from the last), too slightly
#: bent anywhere for an edge there; and behind barriers bent by 30 and 45 degrees away
#: from the source and by 18 degrees towards it, whose bends diffract.
_STRAIGHT, _BENT = ((10, -10), (10, 10)), ((10, -10), (10, -5), (13, 10))
_BENT_30, _BENT_45 = ((10, -10), (10, -5), (18.66, 10)), ((10, -10), (10, -5), (25, 10))
_BENT_IN = ((10, -10), (10, -5), (5, 10))
_TURNS = np.radians(90.0 - 8.0 * np.arange(6))
_CURVED = tuple(
    map(
        tuple,
        np.cumsum(
            [[10.0, -10.0], *(4.0 * np.column_stack([np.cos(_TURNS), np.sin(_TURNS)]))], axis=0
        ).tolist(),
    )
)
_FOOT_LISTENERS = (
    [(_STRAIGHT, (0.0, -8.0, 1.5), (20.0, -9.9, z)) for z in (1.47, 1.4725, 1.49, 1.4999, 1.5001)]
    + [
        (_STRAIGHT, (0.0, -8.0, 1.5), (20.0, -4.0, z))
        for z in (1.37, 1.39, 1.49, 1.51, 1.65, 1.67, 1.73)
    ]
    + [(_STRAIGHT, (0.0, -10.0, 3.0), (20.0, y, 3.0)) for y in (-9.9, -9.5)]
    + [(_BENT, (0.0, -8.0, 1.5), (20.0, -4.0, z)) for z in (1.49, 1.51)]
    + [(_BENT, (0.0, 0.0, 2.5), (20.0, 0.0, 2.2)), (_CURVED, (0.0, -8.0, 1.5), (20.0, 4.0, 1.4))]
    + [
        (_BENT_30, (0.0, 0.0, 2.5), (25.0, 0.0, 2.38)),
        (_BENT_45, (0.0, 0.0, 2.5), (25.0, 0.0, 2.2)),
    ]
    + [(_BENT_IN, (0.0, -8.0, 1.5), (20.0, -4.0, 1.6))]
)


@pytest.mark.parametrize(("path", "source", "listener"), _FOOT_LISTENERS)
def test_a_reflection_off_the_ground_behind_a_barrier_s_foot_is_bent_once(
    monkeypatch, path, source, listener
) -> None:
    """The reflection off the ground just behind a barrier's foot, which the barrier stops
    on the leg before it (or just in front, on the leg after it): the edge diffraction
    bends it over the top and round the ends, before the reflection and after it, and the
    fade adds nothing. The leg that gets past the barrier took terms of the one it stops,
    as one more event: of an end, whose path over it reflects off the ground on that
    leg's side (the leg it stops took it only where no other edge explained the stop and
    a face of that end blocked it), and of the top, where the line from the source's
    image to the listener came nearest to it above the ground though the barrier's face
    crosses it below; behind a bent or curved barrier, of its near end, whose face's
    plane crosses the leg that gets past in front of the part that stops the other (the
    leg it stops took it only where a face of that end blocked it, not where the face it
    bends into does). Their products with the stop's terms replaced the edge
    diffraction's own paths: the level stepped by up to 4.4 dB at 125 Hz between
    listeners 2.5 mm apart, and 5.3 dB 2 cm apart; they took 3.1 dB off the level at
    63 Hz behind the bent barrier, 1.1 dB at 250 Hz behind the curved one, and 3.6, 1.4
    and 6.3 dB in a band behind the bends of 30, 45 and 18 degrees. Where the bend
    itself diffracts, its two parts must still count as one obstacle, not two: else
    1.4 dB at 125 Hz is lost behind the bends of 30 and 45 degrees."""
    room = _outdoors(listener, source=source, path=path, max_order=2, diffraction="first_order")
    faded = total_energy(early_paths(room))
    monkeypatch.setattr(EdgeFade, "terms", lambda self, *args: None)
    plain = total_energy(early_paths(room))
    assert np.abs(10 * np.log10(faded / plain)).max() < 0.01


def test_a_barrier_bent_or_not_is_one_sheet_and_a_room_s_walls_are_not() -> None:
    """A barrier is one obstacle whether its bends diffract or not, and a building is
    one, but the walls of a room, which meet at inside corners, are six."""
    for path in (_STRAIGHT, _BENT, _BENT_30, _BENT_45, _BENT_IN, _CURVED):
        model = TraceModel.from_room(_outdoors((20.0, 0.0, 1.5), path=path))
        barrier = model.plane_two_sided[model.face_plane]
        assert len(np.unique(sheets(model)[barrier])) == 1
    model = TraceModel.from_room(_outdoors((20.0, 0.0, 1.5), shed=True))
    corners = np.asarray(model.room.mesh.vertices)[model.room.mesh.faces]
    shed = (corners[:, :, :2].min(axis=(1, 2)) >= 20.0) & (
        corners[:, :, :2].max(axis=(1, 2)) <= 26.0
    )
    assert shed.sum() == 10 and len(np.unique(sheets(model)[shed])) == 1
    room = Room.from_yaml(EXAMPLES / "shoebox" / "scene.yaml")
    labels = sheets(TraceModel.from_room(room))
    assert np.array_equal(np.unique(labels, return_counts=True)[1], [2] * 6)


def test_in_a_model_not_oriented_only_the_faces_of_a_plane_join() -> None:
    """Where the model says not which side of its faces is solid (an open model, such as
    the leaky classroom's), an inside corner cannot be told from a bend that diffracts:
    the six surfaces of the room are six sheets, not one."""
    model = TraceModel.from_room(Room.from_yaml(EXAMPLES / "leaky_classroom" / "scene.yaml"))
    assert not model.oriented
    labels = sheets(model)
    assert len(np.unique(labels)) == model.plane_count
    assert all(len(np.unique(model.face_plane[labels == label])) == 1 for label in labels)


#: Two barriers 4 m apart, one shaped like a U and one like a Z, from the source at
#: (0, -8, 1.5) 2 m in from their ends: listeners either side of the height (1.715 m)
#: where the path from the source round the first barrier's end to the listener's image
#: in the ground passes the end's foot.
_BEHIND = {
    "two barriers": {"path": _STRAIGHT, "behind": ((14, -10), (14, 10))},
    "U": {"path": ((10, -10), (10, 10), (14, 10), (14, -10))},
    "Z": {"path": ((10, -10), (10, 0), (14, 0), (14, -10))},
}


@pytest.mark.parametrize("mode", ["first_order", "second_order"])
@pytest.mark.parametrize("shape", list(_BEHIND))
def test_a_path_over_an_edge_is_clear_past_the_ground(shape: str, mode: str) -> None:
    """Behind two barriers the paths over an edge that reflect off the ground are clear
    on every leg, not only up to the ground: the level does not step between 1.70 and
    1.72 m (under 0.15 dB from 63 to 500 Hz). Below, the paths of the missed reflection
    off the ground round the first barrier's end, on to the listener, and round the
    second's, back from the ground past the first's foot to the source, went through the
    other barrier: the level stepped by up to 15.7 dB at 63 Hz. The paths over the edges
    are looked at (``rows: edges``): the solver's field, which at 500 Hz has a share
    here, rises with the height by itself (0.11 to 0.25 dB every 2 cm from 1.62 to
    1.80 m, 0.18 dB over these 2 cm)."""
    levels = [
        10
        * np.log10(
            total_energy(
                early_paths(
                    _outdoors(
                        (20.0, -4.0, z),
                        source=(0.0, -8.0, 1.5),
                        max_order=2,
                        diffraction=mode,
                        rows="edges",
                        **_BEHIND[shape],
                    )
                )
            )
        )
        for z in (1.70, 1.72)
    ]
    assert np.abs(levels[1] - levels[0])[:4].max() < 0.15


def test_image_sources_and_ray_tracing_agree_behind_two_barriers() -> None:
    """Behind two barriers 100 m long, with ``second_order``, the image sources test the
    reflections in the gap between them, which both barriers stop, and the fade's
    product of the two tops' terms makes no path there: the level is the one ray
    tracing finds, within 0.01 dB from 63 to 500 Hz, where the product made it 0.3 to
    0.8 dB higher. Behind barriers 20 m long the paths round both barriers' ends by way
    of the gap, which no ray finds, add 0.2 dB with image sources."""
    levels = [
        10
        * np.log10(
            total_energy(
                early_paths(
                    _outdoors(
                        (20.0, -4.0, 1.7),
                        source=(0.0, -8.0, 1.5),
                        max_order=2,
                        diffraction="second_order",
                        rows="edges",
                        method=method,
                        path=((10, -50), (10, 50)),
                        behind=((14, -50), (14, 50)),
                    )
                )
            )
        )
        for method in ("image_sources", "ray_tracing")
    ]
    assert np.abs(levels[1] - levels[0])[:4].max() < 0.01


def test_a_leg_shorter_than_the_rays_offset_is_clear() -> None:
    """A source 2 mm from both arms of a barrier bent by 30 degrees, inside the bend,
    and a listener behind an arm: the reflections between the arms next to the source
    have legs a few millimetres long. The rays that tell whether a path over an edge is
    clear leg after leg start a millionth of the model's size along the leg, 1 cm in a
    model 10 km wide: no further than the leg's middle, so that the paths and the level
    are those of the same scene in a model 200 m wide."""
    bend = np.radians(30.0)
    reach = 0.002 / np.sin(0.5 * bend)
    scene = {
        "source": (reach * np.cos(0.5 * bend), reach * np.sin(0.5 * bend), 1.5),
        "path": ((12.0, 0.0), (0.0, 0.0), (12.0 * np.cos(bend), 12.0 * np.sin(bend))),
        "barrier_m": 4.0,
        "max_order": 2,
        "diffraction": "first_order",
    }
    wide, narrow = (
        early_paths(_outdoors((6.0, -3.0, 2.0), half_m=half_m, **scene))
        for half_m in (5000.0, 100.0)
    )
    assert len(wide.order) == len(narrow.order) > 1
    assert np.abs(10 * np.log10(total_energy(wide) / total_energy(narrow))).max() < 0.01


# The level (dB re the direct sound in free field) behind that barrier, from the source
# at (0, -8, 1.5): the exact solution by images in the ground (the barrier and its image,
# a screen 6 m high, each of its four edges' BTM terms from the source and its image,
# validation/edge_diffraction.py's btm_first), averaged over 96 frequencies in each band.
_FOOT_EXACT = {
    (20.0, -9.9, 1.49): [2.46, -1.59, -3.11, -4.7, -10.88, -13.28, -14.0, -16.93],
    (20.0, -4.0, 1.45): [2.83, -5.2, -10.41, -9.81, -11.64, -14.98, -18.97, -22.25],
    (20.0, -4.0, 1.6): [2.61, -5.75, -9.4, -10.34, -11.56, -15.87, -19.32, -21.27],
}


#: Behind the curved barrier, from the source at (0, -8, 1.5), as _FOOT_EXACT has it (the
#: barrier and its image, each part's top and its image, the two ends) from 63 to 500 Hz.
_CURVED_EXACT = {(20.0, 4.0, 1.4): [-1.06, -4.09, -11.22, -7.1]}


@pytest.mark.parametrize("listener", list(_FOOT_EXACT))
def test_behind_a_barrier_s_foot_as_the_exact_solution(listener) -> None:
    """With both_sides the edge diffraction has the four paths over the top and the two
    round each end, and with the fade the level is the exact one, to 0.2 dB from 63 Hz
    to 1 kHz (the exact solution leaves out the air's absorption, 0.1 dB at 1 kHz over
    these 20 m, and the barrier's 5 %). Where the reflection off the ground lies just
    behind the barrier's foot or just in front of it, it was up to 7.1 dB too low."""
    source = (0.0, -8.0, 1.5)
    room = _outdoors(
        listener,
        source=source,
        path=_STRAIGHT,
        max_order=2,
        diffraction="first_order",
        diffraction_reflections="both_sides",
    )
    squared = float(np.sum((np.asarray(listener) - np.asarray(source)) ** 2))
    level = 10 * np.log10(total_energy(early_paths(room)) * 4 * np.pi * squared)
    assert np.abs(level - _FOOT_EXACT[listener])[:5].max() < 0.2


@pytest.mark.parametrize("listener", list(_CURVED_EXACT))
def test_behind_a_curved_barrier_as_the_exact_solution(monkeypatch, listener) -> None:
    """Behind the curved barrier, where the reflection off the ground lies in front of a
    part's foot and the plane of the near end's face crosses the leg before it, with
    both_sides the level is the exact one to 0.1 dB from 63 to 500 Hz (0.09 dB here),
    with the barrier rigid and no air, as the exact solution has them (the barrier's 5 %
    takes up to 0.07 dB off, at 125 and 250 Hz, and the air 0.07 dB at 500 Hz; both
    together up to 0.12 dB). The fade gave the leg before the
    reflection the near end's term as one more event: 0.6 dB too loud at 63 Hz, 1.2 and
    1.5 dB too soft at 125 and 250 Hz."""
    air = Room.air_attenuation
    monkeypatch.setattr(Room, "air_attenuation", lambda self, bands="octave": 0 * air(self, bands))
    source = (0.0, -8.0, 1.5)
    room = _outdoors(
        listener,
        source=source,
        path=_CURVED,
        max_order=2,
        diffraction="first_order",
        diffraction_reflections="both_sides",
        hard=0.0,
    )
    squared = float(np.sum((np.asarray(listener) - np.asarray(source)) ** 2))
    level = 10 * np.log10(total_energy(early_paths(room)) * 4 * np.pi * squared)
    assert np.abs(level[:4] - _CURVED_EXACT[listener]).max() < 0.1


def test_a_wall_as_high_as_a_roof_does_not_stand_on_its_plane() -> None:
    """Right on the shadow line of a wall's end, with a shed as high as the wall 40 m
    away: no path reflects off the plane of the shed's roof from below. The end of the
    wall, which lies in that plane, counted as standing on it, so the reflection off it
    past the end came as strong as the sound round the end: 2.8 to 6.3 dB louder, and at
    1 kHz, where the two cancelled, 3.1 dB softer."""
    room = _outdoors((12.0, -36.0, 1.5), shed=True, max_order=1, diffraction="direct")
    model = TraceModel.from_room(room)
    plane = model.face_plane
    roof = np.flatnonzero(
        (np.abs(np.abs(model.plane_normal[plane, 2]) - 1.0) < 1e-9)
        & (np.abs(np.abs(model.plane_offset[plane]) - 3.0) < 1e-9)
    )
    assert len(roof)
    paths = early_paths(room)
    assert paths.diffracted.any()
    assert not any(np.isin(faces, roof).any() for faces in paths.faces)


@pytest.mark.parametrize("gap", [0.5, 0.0002])
def test_a_barrier_s_end_stands_on_ground_that_ends_just_past_it(gap: float) -> None:
    """Round the end of a barrier, with the ground ending ``gap`` (m) past it, in a model
    10 km long and in one 200 m long: the number of paths and the early level are those
    with the ground going on 90 m past the end, to 0.01 dB (no path has a point past the
    end). Whether the ground goes on round the barrier's end was looked up a
    ten-thousandth of the model's size past it, 1 m in the long model and 2 cm in the
    short one: where that was off the ground the end did not stand on it, and the
    listener had 10 paths for 8 and a level 3.0 dB lower at 63 Hz and 5.0 dB lower at
    125 Hz."""
    room = _outdoors(
        (9.0, 4.0, 1.5),
        source=(6.0, -2.0, 1.5),
        path=((-10, 0), (10, 0)),
        max_order=2,
        diffraction="first_order",
    )
    on = early_paths(room)
    assert len(on.order) > 1 and max(points[:, 0].max() for points in on.points) < 10.0 + 1e-9
    for low in (-9990.0, -190.0):
        scene = room.scene.model_dump()
        scene["geometry"]["ground"]["extent"] = [[low, -100.0], [10.0 + gap, 100.0]]
        paths = early_paths(Room.from_scene(Scene.model_validate(scene)))
        assert len(paths.order) == len(on.order)
        assert np.abs(10 * np.log10(total_energy(paths) / total_energy(on))).max() < 0.01


@pytest.mark.parametrize("x", [-95.333, -78.0])
def test_no_path_reflects_off_a_roof_s_plane_from_below(x: float) -> None:
    """The train horn in the railway example, heard 25 m behind the barrier, where its
    reflection off the house's front wall and then off the plane of the roof, from below
    and 10 m in front of the house, has its point on the wall at an end of the wall.
    The house's corners, whose tops touch only the roof's corners, stood on the roof's
    plane, and the roof's front edge explained a reflection off the back of the roof:
    the level stepped by up to 2.0 dB at 2 kHz there, and such terms made it up to
    1.6 dB too loud at 250 Hz over 50 m of track. Now no path reflects off that plane
    outside the roof, and the level does not step. (A path over the roof's front edge
    touches the edge's line past its end, where it fades out.)"""
    scene = Scene.from_yaml(EXAMPLES / "railway" / "scene.yaml")
    edges = find_edges(TraceModel.from_room(Room.from_scene(scene)))
    horn = next(s for s in scene.sources if s.name == "train_horn")
    levels = []
    for at in (x - 0.01, x + 0.01):
        moved = horn.model_copy(
            update={"position": (at, 0.0, 2.2), "trajectory": None, "enabled": True}
        )
        paths = early_paths(
            scene.model_copy(update={"sources": [moved]}), "train_horn", "behind_barrier_25m"
        )
        levels.append(10 * np.log10(total_energy(paths)))
        for points, edge in zip(paths.points, paths.edge, strict=True):
            for p in points[1:-1]:
                if abs(p[2] - 7.0) > 1e-6:
                    continue
                if edge >= 0:  # the point on the edge's line, where the path bends
                    off = p - edges.start[edge]
                    off -= (off @ edges.direction[edge]) * edges.direction[edge]
                    if np.linalg.norm(off) < 1e-6:
                        continue
                assert -66.0 - 1e-6 <= p[0] <= -54.0 + 1e-6 and p[1] >= 20.0 - 1e-6
    # But 8 kHz, where 2 cm is half a wavelength.
    assert np.abs(levels[1] - levels[0])[:-1].max() < 0.1


def test_a_sequence_is_found_by_a_path_with_its_image_off_its_planes(tmp_path: Path) -> None:
    """A source by a screen's end over the ground: its reflection off the screen and then
    the ground reaches a listener beside the screen; for one past the screen's end the
    sequence is a miss that one event stops, its reflection off the screen's plane past
    the screen. A path there with the sequence's image that reflects off its planes, in
    whatever order they are numbered, is that sequence found, and no miss; a path with
    its image off other planes is not."""
    engine = _Engine(tmp_path, "screen end", (-1.0, 2.0, 3.0))
    model = engine.model

    def found(listener) -> early_stage.EarlyReflections:
        return early_stage.find_paths(
            model,
            engine.source,
            listener,
            engine.candidates,
            speed_of_sound=engine.c,
            air=engine.air,
            max_delay_s=0.5,
            coherent=BANDS,
        )

    beside, past = np.array([-6.0, 3.0, 0.5]), np.array([-6.0, -14.0, 0.5])
    paths = found(beside)
    (twice,) = np.flatnonzero(paths.order == 2)
    sequence = model.face_plane[paths.faces[twice]][None, :]
    assert sequence[0, 0] > sequence[0, 1]  # the screen's plane, then the ground's
    missed = engine.fade._missed(sequence, past, found(past), 0.5)
    assert missed["planes"].tolist() == sequence.tolist() and missed["fail"].tolist() == [1]
    image = model.mirror(model.mirror(engine.source[None, :], sequence[:, 0]), sequence[:, 1])
    distance = np.linalg.norm(image - past, axis=1)
    there = dataclasses.replace(
        paths[np.array([twice])], direction=(image - past) / distance, distance_m=distance
    )
    assert engine.fade._missed(sequence, past, there, 0.5) is None
    ground = dataclasses.replace(there, faces=[np.repeat(there.faces[0][1:], 2)])
    missed = engine.fade._missed(sequence, past, ground, 0.5)
    assert missed["planes"].tolist() == sequence.tolist()


@pytest.mark.parametrize(
    ("bend", "gap", "height"), [(20.0, 1e-4, 1.5), (45.0, 3e-4, 1.5), (20.0, 1e-4, 1e-4)]
)
def test_a_corner_the_search_joins_takes_its_terms(bend: float, gap: float, height: float) -> None:
    """A source ``gap`` (m) from both arms of a barrier bent by ``bend`` degrees and
    ``height`` over the ground and a listener in the bend, with reflections up to the
    third order and ``first_order``, in a model 10 km wide and in one 200 m wide: the
    same paths and early levels to 0.01 dB. The search joins reflections off the two arms
    within its tolerance for planes (1 mm in the wide model) into one corner, with a leg
    of no length between them, and the edge fade dropped such a path with all its terms:
    the wide model had 51 paths for 135 and 1.16 dB less at 63 Hz at 20 degrees, 70 for
    110 and 0.54 dB less at 45, and 66 for 114 and 0.40 dB less with the source as near
    the ground. There a path off an arm and the ground, perpendicular to each other, can
    meet them in another order than the search's."""
    turn = np.radians(bend)
    reach = gap / np.sin(turn / 2)
    source = (float(np.cos(turn / 2) * reach), float(np.sin(turn / 2) * reach), height)
    path = ((12.0, 0.0), (0.0, 0.0), (12.0 * float(np.cos(turn)), 12.0 * float(np.sin(turn))))
    wide, narrow = (
        early_paths(
            _outdoors(
                (8.0, 1.0, 1.0),
                source=source,
                path=path,
                barrier_m=4.0,
                half_m=half,
                max_order=3,
                diffraction="first_order",
            )
        )
        for half in (5000.0, 100.0)
    )
    assert len(wide.order) == len(narrow.order)
    level = 10 * np.log10(total_energy(wide) / total_energy(narrow))
    assert np.abs(level).max() < 0.01


def _open_box(folder: Path, degrees: float, decimals: int | None) -> Room:
    """The box of test_engine's ``_box_of_triangles`` without its ceiling, its sides in
    quarters, turned ``degrees`` about the z axis and written with ``decimals`` (all
    digits for None), with a source and a listener in it, first-order diffraction and
    reflections up to the third order."""
    from test_engine import _box_of_triangles, _turned

    obj = _box_of_triangles(
        folder / f"open_{degrees:g}_{decimals}.obj",
        degrees=degrees,
        decimals=decimals,
        quarters=True,
        ceiling=False,
    )
    return Room.from_scene(
        Scene.model_validate(
            {
                "geometry": {"file": str(obj)},
                "materials": {"m": {"absorption": [0.1] * BANDS, "scattering": 0.0}},
                "default_material": "m",
                "sources": [{"name": "s", "position": _turned((2.0, 2.5, 1.5), degrees).tolist()}],
                "listeners": [
                    {"name": "l", "position": _turned((6.4096, 2.462, 1.486), degrees).tolist()}
                ],
                "simulation": {
                    "ir_length_s": 0.3,
                    "scattering": {"from_size": False},
                    "early": {
                        "method": "image_sources",
                        "max_order": 3,
                        "diffraction": "first_order",
                    },
                },
            }
        )
    )


@pytest.mark.parametrize("degrees", [17.0, 45.0, 50.0])
def test_a_model_turned_with_its_corners_rounded_takes_the_terms_it_takes_exact(
    tmp_path: Path, degrees: float
) -> None:
    """The open box (with no inside known, every face reflects on both sides; its walls'
    tops are free edges) turned ``degrees`` and written with six decimals, as most files
    carry a model: the paths and the early level of the box exact and unturned. The
    rounding leaves its walls at right angles to within 4e-7 (the cosine between their
    normals) and its faces up to 1.4 um off their planes.
    The edge fade took reflections off perpendicular planes for commuting only to 1e-9
    (turned 17 degrees, the box then had 411 paths for 437, 0.21 dB less at 63 Hz), its
    terms' rays stopped at a face of the plane they reflect off just in front of that
    plane (394, 0.58 dB more), and it took the terms of an event of another order of
    the reflections once by its images rounded to a billionth of the model's size (592,
    0.96 dB more at 125 Hz); with all three, 309 to 411 paths at these angles and up to
    0.43 dB off at 63 Hz."""
    exact = early_paths(_open_box(tmp_path, 0.0, None))
    rounded = early_paths(_open_box(tmp_path, degrees, 6))
    assert len(rounded) == len(exact)
    level = 10 * np.log10(total_energy(rounded) / total_energy(exact))
    assert np.abs(level).max() < 0.001


def test_a_wave_s_mirror_takes_perpendicular_planes_in_either_order_as_one(
    tmp_path: Path,
) -> None:
    """In the open box turned 17 degrees and written with six decimals, two planes at
    right angles make one mirror in either order, wherever a -1 stands among them
    (``EdgeDiffraction._mirror``, which tells the waves of the bands in energy apart),
    though the mirror worked out in the one order and in the other parts by a few of its
    steps; two planes that face each other make two. ``early._canonical`` puts the lowest
    plane first where it can come first, and leaves planes that do not commute in
    their order."""
    from acoustic_spaces.engine.early import _canonical

    room = _open_box(tmp_path, 17.0, 6)
    model = TraceModel.from_room(room)
    diffraction = EdgeDiffraction(
        model,
        model.room.mesh.vertices.mean(axis=0),
        speed_of_sound=room.speed_of_sound(),
        air=np.zeros(BANDS),
    )
    normal = model.plane_normal
    cos = np.abs(np.clip(np.sum(normal[:, None] * normal[None], axis=2), -1.0, 1.0))
    across = np.argwhere(np.triu(cos < 1e-3, 1))
    facing = np.argwhere(np.triu(cos > 1.0 - 1e-9, 1))
    assert len(across) >= 8 and len(facing) >= 2
    for a, b in across:
        keys = diffraction._mirror(np.array([[a, b, -1], [b, a, -1], [-1, b, a], [b, -1, a]]))
        assert (keys == keys[0]).all()
        assert _canonical(model, np.array([[max(a, b), -1, min(a, b)]])).tolist() == [
            [min(a, b), max(a, b), -1]
        ]
    for a, b in facing:
        keys = diffraction._mirror(np.array([[a, b], [b, a]]))
        assert not (keys[0] == keys[1]).all()
        assert _canonical(model, np.array([[b, a]])).tolist() == [[b, a]]


def test_of_two_orders_at_a_corner_the_edge_fade_takes_the_one_along_the_way() -> None:
    """A source 3 mm from both arms of a barrier bent by 30 degrees and 2 mm above the
    ground, with reflections up to the third order, in a model 10 km wide and in one
    200 m wide: the same paths and early levels to 0.01 dB. A path off an arm, the other
    arm and the ground, which meets that arm 4 um above the ground, has the image of the
    same reflections off the arm, the ground and the other arm; the corner of the arm and
    the ground admits that order too within its tolerance (1e-5 m in the wide model). The
    edge fade kept whichever came first: in the wide model the one with two legs
    blocked, where the path has one, and 5 paths for 7, 0.55 dB less at 63 Hz."""
    turn = np.radians(30.0)
    reach = 3e-3 / np.sin(turn / 2)
    source = (float(np.cos(turn / 2) * reach), float(np.sin(turn / 2) * reach), 2e-3)
    path = ((12.0, 0.0), (0.0, 0.0), (12.0 * float(np.cos(turn)), 12.0 * float(np.sin(turn))))
    angle = 2.0 * np.pi * 2.5 / 8.0
    listener = (8.0 * np.cos(angle), 8.0 * np.sin(angle), 1.8)
    wide, narrow = (
        early_paths(
            _outdoors(
                listener,
                source=source,
                path=path,
                barrier_m=4.0,
                half_m=half,
                max_order=3,
                diffraction="first_order",
            )
        )
        for half in (5000.0, 100.0)
    )
    assert len(wide.order) == len(narrow.order)
    level = 10 * np.log10(total_energy(wide) / total_energy(narrow))
    assert np.abs(level).max() < 0.01


@pytest.mark.parametrize(
    ("bend", "gap", "listener", "early", "bands"),
    [
        (
            120.0,
            0.01,
            (14.0 * np.cos(2.75 * np.pi / 2.0), 14.0 * np.sin(2.75 * np.pi / 2.0), 2.7),
            {
                "max_order": 2,
                "diffraction": "first_order",
                "diffraction_reflections": "both_sides",
                "hard": 0.0,
            },
            8,
        ),
        (
            60.0,
            1.2e-3,
            (8.0 * np.cos(np.pi / 6.0), 8.0 * np.sin(np.pi / 6.0), 1.0),
            {"coherent_max_band_hz": 500},
            4,
        ),
    ],
)
def test_the_paths_over_an_edge_are_tested_as_near_it_in_a_wide_model(
    bend: float, gap: float, listener, early: dict, bands: int
) -> None:
    """A source ``gap`` (m) from both arms of a barrier bent by ``bend`` degrees, on the
    bisector, in a model 10 km wide and in one 200 m wide: the same paths and early
    levels to 0.01 dB. The rays that test a path over an edge start a millionth of the
    model's size off the edge, but no farther than a tenth of a millimetre. At 1 cm in
    the wide model, behind the 120 degree bend, where the image of the source in one arm
    lies in the other arm's plane, it had 4 paths for 3 and 1.92 dB more at 63 Hz; in the
    60 degree bend it lacked the paths over the arms' tops that reflect a few
    millimetres below the other arm's top, and the edge fade added 2 terms for them
    (0.14 dB at 63 Hz). The levels of the 60 degree bend are compared where the paths add
    in pressure: in the bands that add in energy the waves' images are grouped to a
    share of the model's size. The 120 degree bend is rigid: with 5 % its faces reflect
    at the source's grazing angle with a factor near -1, the source and its image nearly
    cancel, and so do the paths round the arms' ends, which fall below the floor of
    the diffracted paths (they fell 23 dB at 63 Hz and 6 dB at 8 kHz once the incident
    wave's terms and those of the faces' reflections faded alike at the ends' corners)."""
    turn = np.radians(bend)
    reach = gap / np.sin(turn / 2)
    source = (float(np.cos(turn / 2) * reach), float(np.sin(turn / 2) * reach), 1.5)
    path = ((12.0, 0.0), (0.0, 0.0), (12.0 * float(np.cos(turn)), 12.0 * float(np.sin(turn))))
    wide, narrow = (
        early_paths(
            _outdoors(listener, source=source, path=path, barrier_m=4.0, half_m=half, **early)
        )
        for half in (5000.0, 100.0)
    )
    assert len(wide.order) == len(narrow.order)
    level = 10 * np.log10(total_energy(wide) / total_energy(narrow))
    assert np.abs(level[:bands]).max() < 0.01
