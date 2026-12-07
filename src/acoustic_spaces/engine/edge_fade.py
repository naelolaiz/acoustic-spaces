"""The terms at the edges of every specular path, so that each path fades in and out at
the edges that cut it off instead of stepping.

The edge diffraction (:mod:`~acoustic_spaces.engine.diffraction`) bends the direct sound
round each edge and, with ``first_order``, the first-order reflections, one event at a
time: each term it adds stands alone. A path with more reflections, such as the copy of
a first-order reflection off the ground, or a second-order reflection, would come or go
at full strength where an edge cuts it off: where a leg of it passes an edge, or where a
point it reflects at passes the edge of the face. Here every specular path, found or
just missed, takes the terms of the uniform theory of diffraction (Kouyoumjian and
Pathak, 1974) at each of its events.

An event is a leg of the path, where it passes edges, or a reflection, near the edges
of the face it reflects off. Its term at an edge is the UTD's term of the boundary that
belongs to it: the incident wave's at a leg, the reflection's off the face at a
reflection. It runs from the path's image on the source side (the source mirrored in
the reflections before) to its image on the listener side (the listener mirrored in
the reflections after), so that the path over the edge has the path's own length near
the boundary, relative to the path.

The terms of one event add: every edge counts on its own side of its boundary, as the
edges round an opening do in the boundary diffraction wave (Rubinowicz, 1917), so that
both edges of a gap count where the path goes through it, and both where one of them
cuts it off. The events of a path multiply, as the path must get past each in turn:
with b = 1 where the path gets past an event and 0 where it does not, and G the sum of
the event's terms, the path carries the product of b + G over its events. Each product
of terms in it is a path of its own, which arrives later by the detours of all its
terms. Off the terms comes what the edge diffraction already adds where it has the path
over the edge (the term on the lit side where the path is found, on the dark side where
it is not), so that both together make the product.

A path that is not found is followed where one event stops it and an edge of what stops
it explains that, on the dark side of its boundary: a leg blocked by a face of the edge
(where the path crosses the face right at a point of reflection, as at the foot of a
barrier standing on the ground it reflects off, the leg that crosses the face's plane),
or a point of reflection past the edge of its face. Where a point of reflection lies
past the end of its plane's faces at an edge that stands on one of them (a corner of the
room on the floor; not a wall as high as a roof elsewhere in the plane, nor a building's
corner under its roof, where the roof's plane does not go on round it), the face of the
edge that blocks a leg next to it stops the path, and the reflection takes the face
nearest to that point. Where several events stop it, in at most two runs (the events
with no reflection on its face between them), the path is followed where one edge
explains each run, with its images in the planes it has a face in or stands on (its
blocked legs blocked by the edge's faces, its reflections past the end of their faces
in such a plane, in front of the edge's face where it has one there: not under a roof),
or two edges explain the stops between them, each a part in a row; the path then takes
the terms of both stops. Its reflection points are those of the image method; of the
orders of reflections off perpendicular planes, which have one image, the one that can
be (each is tried, as the early stage may have found only one). Paths that pass through
a surface that lets sound through take no terms, as they are not the geometric wave the
terms continue.

Reflections off perpendicular planes commute: in either order they give one image, and
the path takes the order its points come in along the way. The path over an edge may
take another, such as off the floor after a corner that stands on it rather than before,
so each path also takes the terms of the events of every other order of its reflections
that gives its image, those that differ from its own once each (all orders up to four
reflections, beyond that those that swap two next to each other). Other sequences with
its image, off parallel planes (three in the reverse order, or two pairs as far apart),
are other paths, each with its own terms.

At a leg, the terms of the edge's reflections whose paths cannot be, with the source or
the listener side behind the face's plane, stand in for those reflections, which the
early stage follows in front of the plane only for paths of a lower order than the
highest; they take what the face gives the reflection where it meets the plane, the
scattering of its surface's size included where the early stage weakens the
reflection for it (:func:`~acoustic_spaces.engine.model.size_scattering`).

A leg that gets past an edge on the dark side of its boundary, as beside the end of a
strip, takes the edge's term where the edge's face crosses the leg's line on the leg:
where the line crosses the plane of the edge's face (of a solid wedge, the plane through
the middle of its solid side), it must lie on the leg's side of the planes the leg
reflects off at its ends. Beyond one of them the edge belongs to the next leg
(a barrier's top past the reflection off the ground that ends a leg, which blocks the
leg after it), save for an edge along the plane's normal, its own image there. A point
of another edge in such a plane (on a barrier's top level with the roof a path reflects
off) belongs to the leg it stands beside: the one before the point of reflection or the
one after it.

Each term makes a path over its edge, which must be clear from the edge to where it
reflects first before and after it (where the line from the edge to the image on either
side first meets a plane it may reflect off there), save where two events stop the path
and it reflects next to the other's blocked leg, which blocks the way there too. Where
it stands in for a missed path (at an event that stops it, and where several do, at the
legs next to a stopped reflection) it must be clear on from there too, leg after leg
off the path's planes to the source and the listener, as it reflects at other points
than the path does (past a barrier's foot, behind another barrier), up to another event
that stops the path, whose terms go on from there: the terms of one event add, each one
way past all that stops the path there, so each must get past all of it on its own. At
an event the path gets past, the term goes on with the path's wave, and an obstacle on
its further legs is mostly another event of the path, whose terms multiply it already:
checked there too, that obstacle would count twice (in validation/edge_diffraction.py's
hall with alcoves the level then steps by 4.2 dB at 63 Hz over 2 cm, against 1.7 dB).
In the bands where paths add in pressure it carries its phase. In the others it is a
piece of two waves (:mod:`~acoustic_spaces.engine.clusters`): it continues the
geometric wave of its boundary, the path's, by c, its coherence with that wave over the
band on the lit side of the boundary and the UTD's ``sqrt(1 - |F(X)|^2)`` on the dark
side, where the wave is gone, and is part of its event's diffracted wave by
sqrt(1 - c^2), with the terms
the edge diffraction adds there (round a narrow face the two edges' terms nearly
cancel). A product of terms is split alike, term by term, and so are the events the
path gets past before a term: the part of their terms in an event's diffracted wave,
times what continues the path at its other events, is part of that wave. A term stops
where the point it diffracts at leaves the end of its edge (the UTD has no terms for
the corners of edges); near an end that fades, the edge diffraction's own term, which
fades out past the end, counts in its place whether the path is found or not, so the
level steps there only for the terms the edge diffraction does not have
(docs/validation.md, Corners of edges). Where that end lies in a plane the path reflects
off next to the event, the edge goes on as its image in the plane, and the leg on one
side of the reflection or the other takes the term. Where
such a leg stops a path and the edge belongs to the obstacle that stops it (its own
face, or one joined to it by no inside corner, as the far part of a bent or curved
barrier or another wall of a building), the term of the edge's image, found on the leg
on the other side, is the stopping leg's: in the plane's image the two legs are one
line, and the edge is one more way round that one obstacle.
"""

from __future__ import annotations

import functools
import itertools

import numpy as np

from acoustic_spaces.directivity import Balloon, FirstOrder
from acoustic_spaces.engine import diffraction, edge_paths
from acoustic_spaces.engine.clusters import Pages, hand_back
from acoustic_spaces.engine.coherent import ground_factors, reflection_phases
from acoustic_spaces.engine.diffraction import (
    _BOUND_SLACK,
    _FADE_MIN_SINE,
    _NOT_THERE,
    _ON_BOUNDARY,
    _TOLERANCE,
    FADE_REACH,
    FLOOR_FADE,
    MIN_RELATIVE_ENERGY,
    EdgeDiffraction,
    _azimuths,
    _clear,
    _face_in_place,
    _fade_reach,
    _first_solid,
    _image_sources,
    _in_front_of_faces,
    _in_places,
    _least_incident_angle,
    _least_term_angles,
    _lying_in,
    _match,
    _merge,
    _mirrored,
    _on_faces,
    _past_face,
    _planes_hit,
    _reach,
    _reflects_off,
    _replace_energy,
    _segment_distance,
    _segments_distance,
    _sequences,
    _share,
    _subset,
    _term_angles,
    _turned,
    _waves,
    along_edge,
    boundary_angles,
    floor_weights,
    near_fading_end,
    sheets,
    term_boundaries,
    way_names,
    wedge_prefactor,
)
from acoustic_spaces.engine.early import (
    _EDGE_TOLERANCE,
    EarlyReflections,
    _canonical,
    _crossed_at,
    _face_at,
    _faces_at,
    _goes_on,
    _image_points,
    _over,
    _perpendicular,
    assemble_paths,
)
from acoustic_spaces.engine.edge_paths import _distinct, _packed

#: Kinds of event: a leg of a path passes an edge, or the path reflects near the edge of
#: the face it reflects off. Along a path of k reflections, leg j is event 2j and
#: reflection j (from 1) event 2j - 1.
_LEG, _FACE = 0, 1
#: Pairs of an event and an edge tested at once for whether the path over the edge
#: arrives in time, and of those that do, pairs evaluated at once.
_BLOCK = 1 << 18
_CHUNK = 4096
#: Up to this order every order of a path's reflections that gives its image is looked
#: at; above it, those that swap two reflections next to each other.
_ALL_ORDERS = 4
#: The pressure of a term, relative to its path, below which it is left out (-60 dB).
_NEGLIGIBLE = 1e-3
#: Each edge's factor in the bound of the pressure a path over three edges can carry
#: before the closure has its third edge's wave (:meth:`EdgeFade._bound`): each of the
#: UTD coefficient's four terms carries at most half the free-field wave over the path's
#: own length (:func:`~acoustic_spaces.engine.diffraction.term_bounds`: at most n sqrt(2 pi
#: kL) times the prefactor), so the waves at one edge carry at most twice it. One is not
#: a bound: over a flat top with the source and the listener in its plane, the incident
#: wave and the reflection off the top carry 1.08 times it.
_EDGE_BOUND = 2.0
#: A path over three edges is evaluated where the energy its bound before its third
#: edge's wave (:meth:`EdgeFade._bound`) allows, times this, reaches the floor of the
#: paths :meth:`EdgeFade.join` keeps: one left out carries less than a quarter of the
#: floor. Without edge_paths the paths over one edge or two are left out so too.
_BOUND_MARGIN = 4.0
#: With edge_paths a path over one edge or two is evaluated where the energy the bound
#: of its terms allows (EdgeDiffraction._term_bound, EdgeDiffraction._pair_bound), times
#: this, reaches the bottom of the floor's fade (the floor over
#: :data:`~acoustic_spaces.engine.diffraction.FLOOR_FADE`, where a path keeps none of
#: its energy): one left out carries less than a sixteenth of the floor.
_TERMS_MARGIN = 8.0
#: The margin is this many times larger for a path over two edges that a path over three
#: carrying its cut comes on (:meth:`EdgeFade._triples`).
_FEEDING_MARGIN = 2.0
#: Set by the tests and scripts: each path over one edge or two the fade evaluates is
#: checked against :meth:`EdgeFade._bound` (:meth:`EdgeFade._within_bound`), and with
#: edge_paths, each one left out by the bound of its terms is evaluated as well
#: (:meth:`EdgeFade._check_bound`): none may carry more than that bound, nor one left
#: out reach the bottom of the floor's fade, nor one kept come out other than it does
#: among all of them, bit for bit. AssertionError where one does.
_CHECK_BOUND = False
#: Set by the tests and scripts: with edge_paths, the paths over two edges that
#: :meth:`EdgeFade._doubles` leaves out before they are sought (:meth:`EdgeFade._sought`)
#: are sought as well, each in every way of writing it, and so are the others
#: (:meth:`EdgeFade._check_cone`): the bound :meth:`EdgeFade._double_terms` takes of one
#: that is found may not exceed its cone (:meth:`EdgeFade._pair_cone`) in any band, nor
#: one left out reach the bottom of the floor's fade with the margin of a path that a
#: path over three edges comes on. AssertionError where one does.
_CHECK_CONE = False
#: The least n_y of an edge in the weights of the closure (EdgeFade._closure).
_CLOSURE_FLOOR = 1e-9
#: The closure evaluates its paths over three edges this many at a time
#: (EdgeFade._closure), so that the working arrays of a block stay bounded: each wave of
#: each edge holds (K, 3, B, M) values for K paths. The paths themselves and the rows of
#: the blocks before are held throughout. Its rows are those of one block, in the same
#: order; their values agree with one block's to round-off, not bit for bit.
_CLOSURE_BLOCK = 8192
#: Within this many ray offsets (EdgeDiffraction.offset: the rays that test a path start
#: that far off its edges) of the boundary of an edge's wave, the closure takes the side
#: of that wave from the test that stops the wave's lower path where the edge is not
#: passed (EdgeFade._closure_column), not from the exact angle: there the path over two
#: edges that the wave carries stops by that test, a few tens of micrometres from the
#: boundary, and the two change together.
_HELD_REACH = 4.0
#: A way over three edges carries the cut of the path over two edges it comes on
#: (EdgeFade._carries) only where the wave of the edge it adds is in that wave's
#: transition zone at the lowest wave number: |F(X)| there (0 on the wave's boundary, 1
#: far from it) under this. |F(X)| grows with the wave number, so beyond this the wave
#: is out of its transition zone in every band.
_CARRIER_NEAR = 0.99
#: The Fresnel integrals of the paths over two edges (:meth:`EdgeFade._joint_weights`)
#: run over path differences up to this many half wavelengths (nine Fresnel zones), in
#: steps of :data:`_LEVEL_STEP`. For a straight edge that is within 0.002 of the exact
#: integral of the half-plane in front of it up to 2.8 first-zone radii away (0.03 near
#: 3), and within 0.004 of that of the half-plane past it up to 2 radii (0.016 to 2.9);
#: edges from 3 radii on, where the exact integral past them is 0.05 or less, add none.
_LEVELS = 9.0
_LEVEL_STEP = 0.1
#: The polygons :func:`_ellipses_covered` takes at once, to bound its memory.
_POLYGONS_AT_ONCE = 16


class EdgeFade:
    """The terms at the edges of ``diffraction``'s model of one source's specular paths
    (see the module notes), for any number of listeners. ``candidates`` are the plane
    sequences the early stage tests at each listener (as
    :func:`~acoustic_spaces.engine.early.find_paths` takes them; with edge_paths the
    simulation gives those it tests in still air, whatever the atmosphere); those not
    found there may still be found past an edge. ``edge_paths`` is
    ``diffraction``'s (:class:`~acoustic_spaces.engine.diffraction.EdgeDiffraction`),
    whose cores the paths over edges here take; None takes it from there, and another
    value raises ValueError. With it, this is ``diffraction``'s edge fade
    (EdgeDiffraction.edge_fade), which tells it which specular paths the early stage
    would follow (:meth:`in_class`), by the orders ``diffraction`` takes
    (EdgeDiffraction.top)."""

    def __init__(
        self,
        diffraction: EdgeDiffraction,
        candidates: list[np.ndarray],
        edge_paths: bool | None = None,
    ) -> None:
        if edge_paths is not None and bool(edge_paths) != diffraction.edge_paths:
            raise ValueError("the edge fade takes edge_paths as its edge diffraction does")
        self.d = diffraction
        self.edge_paths = diffraction.edge_paths
        self.model = diffraction.model
        self.edges = diffraction.edges
        self.candidates = {0: np.zeros((1, 0), dtype=np.int64)}  # the direct sound
        for seqs in candidates:
            if len(seqs) and seqs.shape[1]:
                self.candidates[seqs.shape[1]] = _commuted(
                    self.model, np.asarray(seqs, dtype=np.int64)
                )
        self.tolerance = _TOLERANCE * diffraction.size
        self._bisector = self.edges.bisector()
        # _joint_weights by its inputs, for the listener of the last terms() call: the
        # paths' explaining and their products ask for the same ones.
        self._joint: dict = {}
        # The geometric plane of each face of each edge (TraceModel.geometric_plane): the
        # edges a path meets in a plane are those with a face there, whichever of the
        # planes in one place holds it (two walls facing opposite ways, and a panel in
        # line with them in the plane of one of them), as a scene and its mirror image
        # have them alike.
        self._edge_plane = self.model.geometric_plane[self.edges.plane]
        # The largest TraceModel.plane_spread of the planes in each plane's place.
        spread = np.zeros(self.model.plane_count)
        np.maximum.at(spread, self.model.geometric_plane, self.model.plane_spread)
        self._place_spread = spread[self.model.geometric_plane]
        # The edges of each geometric plane (of either face), by plane.
        pairs = np.unique(
            np.concatenate(
                [
                    np.column_stack([self._edge_plane[:, side], np.arange(len(self.edges))])
                    for side in (0, 1)
                ]
            ),
            axis=0,
        )
        self._plane_edges = pairs[:, 1]
        self._plane_start = np.searchsorted(pairs[:, 0], np.arange(self.model.plane_count + 1))
        self._standing: dict[tuple[int, int], bool] = {}  # see _stands
        self._sheet: np.ndarray | None = None  # the faces' sheets, once needed (_by_image)
        self._pages: Pages | None = None  # the pieces' pressure, while terms runs
        self._legs: tuple | None = None  # the faces in legs' way, once needed (_leg_faces)
        # The candidate paths at the listener, with the paths and delay, last asked about
        # (_candidates_at).
        self._listener_paths: dict | None = None
        if self.edge_paths:
            diffraction.edge_fade = self

    def covered(self, before, after):
        """Whether the edge diffraction bends the waves from a source side mirrored in
        ``before`` planes to a listener side mirrored in ``after`` planes (numbers, or
        arrays of them, each pair in turn): its kinds of path over one edge."""
        before, after = np.asarray(before), np.asarray(after)
        if self.d.mode == "direct":
            return (before == 0) & (after == 0)
        if self.d.both_sides:
            return (before <= 1) & (after <= 1)
        return before + after <= 1

    # -- the paths and their events -----------------------------------------------------

    def _found(self, paths: EarlyReflections, k: int) -> dict | None:
        """The specular paths of order ``k`` in ``paths`` that take terms."""
        rows = np.flatnonzero((paths.order == k) & (paths.edge < 0) & (paths.crossings == 0))
        rows = np.array(
            [i for i in rows if len(paths.points[i]) == k + 2 and len(paths.faces[i]) == k],
            dtype=np.int64,
        )
        if len(rows) == 0:
            return None
        points = np.stack([paths.points[i] for i in rows])
        faces = np.stack([np.asarray(paths.faces[i], dtype=np.int64) for i in rows])
        faces = faces.reshape(len(rows), k)
        # Not those where a leg has no length, but in the corner of two perpendicular
        # planes, where the two orders of its reflections meet.
        keep = self._lengths_ok(points, self.model.face_plane[faces])
        if not keep.any():
            return None
        rows, points, faces = rows[keep], points[keep], faces[keep]
        return {
            "points": points,
            "planes": self.model.face_plane[faces],
            "faces": faces,
            "row": rows,
            "distance": paths.distance_m[rows],
            "energy": paths.energy[rows],
            "spectrum": None if paths.spectrum is None else paths.spectrum[rows],
            "cosines": _stacked(paths.cosines, rows, k),
            "blocked": np.full((len(rows), k + 1), -1, dtype=np.int64),
            "stop_at": np.zeros((len(rows), k + 1, 3)),
            "fail": np.full(len(rows), -1, dtype=np.int64),
            "fail2": np.full(len(rows), -1, dtype=np.int64),
            "stopped": np.zeros((len(rows), 2 * k + 1), dtype=bool),
        }

    def _lengths_ok(self, points: np.ndarray, planes: np.ndarray) -> np.ndarray:
        """Whether every leg of the paths through ``points`` (n, k + 2, 3), reflecting off
        ``planes``, has a length, but those between reflections off perpendicular planes,
        which may meet in their corner."""
        length = np.linalg.norm(np.diff(points, axis=1), axis=2)  # (n, k + 1)
        ok = length > self.tolerance
        for j in range(1, planes.shape[1]):  # leg j, between reflections j and j + 1
            ok[:, j] |= _perpendicular(self.model, planes[:, j - 1], planes[:, j])
        return np.all(ok, axis=1)

    def _missed(
        self, seqs: np.ndarray, listener, paths, max_delay_s, explained: bool = True
    ) -> dict | None:
        """The candidate plane sequences ``seqs`` (n, k) not found at ``listener`` that
        one event stops: every reflection on a face of its plane and every leg clear but
        one leg (blocked) or one reflection (off its faces, the legs next to it clear or
        blocked); with their reflection points as the image method places them, the
        plane of the first solid face on each blocked leg, and the event that stops
        them. Without ``explained``, whatever stops them, or how many events: every one
        that can be and crosses no surface that lets sound through, but one with a leg
        stopped where no solid face is found."""
        model, source = self.model, self.d.source
        n, k = seqs.shape
        c = self.d.speed_of_sound
        chain = [np.broadcast_to(source, (n, 3)).copy()]
        for j in range(k):
            chain.append(model.mirror(chain[-1], seqs[:, j]))
        distance = np.linalg.norm(chain[-1] - listener, axis=1)
        keep = distance / c <= max_delay_s
        # A sequence found already is no miss: a path with its image off its planes, or
        # with its image alone where the path does not carry its faces (_match).
        found = np.flatnonzero((paths.edge < 0) & (paths.order == k))
        if len(found):
            images = listener + paths.direction[found] * paths.distance_m[found, None]
            hit = _match(
                chain[-1],
                np.full(n, k),
                images,
                paths.order[found],
                found,
                1e-6 * self.d.size,
                (
                    np.sort(model.geometric_plane[seqs], axis=1),
                    *_planes_hit(model, paths, found, k),
                ),
            )
            keep &= hit < 0
        idx = np.flatnonzero(keep)
        if len(idx) == 0:
            return None
        seqs, chain, distance = seqs[idx], [p[idx] for p in chain], distance[idx]
        n = len(idx)

        points, possible = _image_points(model, seqs, chain, source, listener, self.tolerance)
        legs = np.diff(points, axis=1)  # (n, k + 1, 3)
        length = np.linalg.norm(legs, axis=2)
        # Not at a corner, but where two perpendicular planes meet.
        possible &= self._lengths_ok(points, seqs)
        direction = legs / np.maximum(length, 1e-300)[..., None]
        for j in range(1, k + 1):  # a leg of no length goes the way of the one before
            none = length[:, j] <= self.tolerance
            direction[none, j] = direction[none, j - 1]
        # Plane sequences that commute (perpendicular planes) give the same image: the
        # path is the one whose reflections come in its order along the way, one that
        # can be without the corner's tolerance where there is one (_image_points); the
        # corner of two planes admits the other order too, from a point just off it.
        # Others with the same image, off parallel planes (three in the reverse order, or
        # two pairs as far apart), are other paths, each with its own terms.
        rows = np.flatnonzero(possible)
        _, exact = _image_points(model, seqs[rows], [p[rows] for p in chain], source, listener, 0.0)
        rows = rows[np.argsort(~exact, kind="stable")]
        path = _canonical(model, model.geometric_plane[seqs[rows]])
        key = np.hstack([np.round(chain[-1][rows] / self.tolerance), path])
        _, first = np.unique(key, axis=0, return_index=True)
        possible[np.setdiff1d(rows, rows[first])] = False

        # The face each reflection point lies on, or -1.
        faces = np.full((n, k), -1, dtype=np.int64)
        step = self.d.offset
        for j in range(1, k + 1):
            rows = np.flatnonzero(possible)
            arriving = direction[rows, j - 1]
            start = points[rows, j] - step * arriving
            _, hit = model.intersect(
                start, arriving, np.full(len(rows), 2.0 * step), np.full(len(rows), -1)
            )
            plane = seqs[rows, j - 1]
            safe = np.maximum(hit, 0)
            # Openings are holes: a reflection point in one is off its faces. The faces
            # are those in the plane's place that the path meets from the front or that
            # have a room on both sides, whichever of the planes there holds them (two
            # walls facing opposite ways, a panel in line with them in the plane of one
            # of them): of the sequences with one image only one is tried here.
            # The path comes from the side of the source's image in the planes before.
            side = chain[j - 1][rows]
            on = (hit >= 0) & ~model.transparent[safe] & _reflects_off(model, safe, side)
            on &= model.geometric_plane[model.face_plane[safe]] == model.geometric_plane[plane]
            # Another face right there, or one in a place whose faces do not all lie in
            # its planes, which the ray may pass short of.
            again = ~on & ((hit >= 0) | (self._place_spread[plane] > 0.0))
            for i in np.flatnonzero(again):
                hit[i] = self._reflecting_face(plane[i], points[rows[i], j], side[i])
                on[i] = hit[i] >= 0
            faces[rows, j - 1] = np.where(on, hit, -1)

        # Each leg: clear, or the plane of the first solid face on it and where it meets
        # that face.
        blocked = np.full((n, k + 1), -1, dtype=np.int64)
        stop_at = np.zeros((n, k + 1, 3))
        crossed = np.zeros(n, dtype=np.int64)
        for j in range(k + 1):
            rows = np.flatnonzero(possible)
            ignore = faces[rows, j - 1] if j else np.full(len(rows), -1)
            share, crossings = model.passes(
                points[rows, j], direction[rows, j], length[rows, j] * (1.0 - 1e-9), ignore
            )
            passing = np.any(share > 0.0, axis=1)
            crossed[rows] += np.where(passing, crossings, 0)
            stop = np.flatnonzero(~passing)
            if len(stop):
                at = rows[stop]
                where, face = _first_solid(
                    model,
                    points[at, j],
                    direction[at, j],
                    length[at, j] * (1.0 - 1e-9),
                    ignore[stop],
                )
                blocked[at, j] = np.where(face >= 0, model.face_plane[np.maximum(face, 0)], -2)
                stop_at[at, j] = points[at, j] + where[:, None] * direction[at, j]
        # A face crossed right where the path reflects off its faces, which neither leg
        # meets (a barrier standing on the ground where the path reflects off it), stops
        # or passes the path there as find_paths has it, on the leg that crosses its plane.
        counted = (~model.transparent)[:, None]
        arriving = np.zeros(n, dtype=np.int64)  # the leg that arrives at reflection j's point
        for j in range(1, k + 1):
            if j > 1:  # a leg of no length: the next reflection lies in the same corner
                arriving = np.where(length[:, j - 1] > self.tolerance, j - 1, arriving)
            at_point = np.arange(k)
            at_point = (at_point >= arriving[:, None]) & (at_point < j)  # its reflections
            rows = np.flatnonzero(
                possible
                & (length[:, j] > self.tolerance)
                & np.all(~at_point | (faces >= 0), axis=1)
            )
            a = arriving[rows]
            # The legs above meet no face this near to the point: the one arriving is
            # tested to 1e-9 of its length short of it, the one leaving from the
            # intersection test's least distance on.
            near = np.column_stack(
                [1e-9 * length[rows, a], np.full(len(rows), model.bvh.min_distance)]
            )
            share, crossings, face, arrives = _crossed_at(
                model,
                np.where(at_point[rows], seqs[rows], -1),
                points[rows, a],
                points[rows, j],
                points[rows, j + 1],
                _EDGE_TOLERANCE * self.d.size,
                counted,
                near,
            )
            passing = np.any(share > 0.0, axis=1)
            crossed[rows] += np.where(passing, crossings[:, 0], 0)
            stop = ~passing
            leg = np.where(arrives, a, j)
            # The face is the first solid one on the leg leaving the point, the last on
            # the one arriving.
            stop &= ~arrives | (blocked[rows, leg] == -1)
            at, leg = rows[stop], leg[stop]
            blocked[at, leg] = model.face_plane[face[stop]]
            stop_at[at, leg] = points[at, j]
        # The events that stop each path: its blocked legs and its reflections off their
        # faces. One leg alone, or one reflection with no leg blocked: that event. More,
        # in at most two runs (no reflection on its face between the events of a run):
        # for _group_terms to explain, as one edge with its images in the planes it
        # stands on, or as two edges.
        stopped = np.zeros((n, 2 * k + 1), dtype=bool)
        stopped[:, 0::2] = blocked != -1
        stopped[:, 1::2] = faces < 0
        count = stopped.sum(axis=1)
        fail = np.where(count == 1, np.argmax(stopped, axis=1), -1)
        many = possible & (count > 1) & (_runs(stopped) <= 2)
        fail = np.where(many, np.argmax(stopped, axis=1), fail)
        keep = possible & (crossed == 0)
        if explained:
            keep &= fail >= 0
        keep &= ~np.any(blocked == -2, axis=1)
        idx = np.flatnonzero(keep)
        if len(idx) == 0:
            return None
        return {
            "points": points[idx],
            "planes": seqs[idx],
            "faces": faces[idx],
            "row": np.full(len(idx), -1, dtype=np.int64),
            "distance": distance[idx],
            "blocked": blocked[idx],
            "stop_at": stop_at[idx],
            "fail": fail[idx],
            "fail2": np.full(len(idx), -1, dtype=np.int64),
            "stopped": stopped[idx] & many[idx, None],
        }

    def _events(self, go: dict, k: int) -> list[dict]:
        """The events of the paths ``go`` of order ``k``: each leg (passing edges), and
        each reflection (near the edges of its face), with the rows of ``go`` they belong
        to, the source and listener sides of their waves, and whether the edge
        diffraction bends them; and those of the other orders of the path's reflections
        that give the same image (reflections off perpendicular planes commute), which
        the path over an edge may take, once each."""
        commute, orders = self._orders(go["planes"])
        out = []
        for order, rows in orders:
            out += self._ordered(go, k, rows, order, commute[rows])
        return _once(out, self.tolerance)

    def _orders(self, planes: np.ndarray) -> tuple[np.ndarray, list]:
        """(n, k, k) whether each two reflections of the paths off ``planes`` (n, k)
        commute (off perpendicular planes), and the orders of their reflections that give
        the same image, with the paths that may take each: (order, rows), their own
        order first, for all of them."""
        n, k = planes.shape
        commute = np.ones((n, k, k), dtype=bool)
        for a in range(k):
            for b in range(k):
                if a != b:
                    commute[:, a, b] = _perpendicular(self.model, planes[:, a], planes[:, b])
        out = [(tuple(range(k)), np.arange(n))]
        if k > 1:
            orders = itertools.permutations(range(k)) if k <= _ALL_ORDERS else _swaps(k)
            for order in orders:
                if order == tuple(range(k)):
                    continue
                # Only pairs of reflections that commute may change places.
                rows = np.ones(n, dtype=bool)
                where = np.argsort(order)
                for a in range(k):
                    for b in range(a + 1, k):
                        if where[a] > where[b]:
                            rows &= commute[:, a, b]
                rows = np.flatnonzero(rows)
                if len(rows):
                    out.append((order, rows))
        return commute, out

    def _ordered(self, go: dict, k: int, rows: np.ndarray, order: tuple, commute) -> list:
        """The events of the paths ``rows`` of ``go`` with their reflections in ``order``
        (the reflections of the path, in the order taken); each reflection's event keeps
        its place in the path, and each leg its place along the way."""
        model = self.model
        order = list(order)
        points, planes = go["points"][rows], go["planes"][rows][:, order]
        commute = commute[:, order][:, :, order]
        own = order == list(range(k))
        n = len(rows)
        none = np.full(n, -1, dtype=np.int64)
        sources = [points[:, 0]]
        for j in range(k):
            sources.append(model.mirror(sources[-1], planes[:, j]))
        listeners = [points[:, k + 1]]
        for j in range(k, 0, -1):
            listeners.insert(0, model.mirror(listeners[0], planes[:, j - 1]))

        def run(before: int, after: int) -> np.ndarray:
            """(n, 2, k) the planes the path over an edge may reflect off first on either
            side, between the reflections ``before`` (up to) and ``after`` (from): each
            that commutes with those between it and the edge."""
            ends = np.full((n, 2, max(k, 1)), -1, dtype=np.int64)
            for i in range(before, -1, -1):
                ok = np.all(commute[:, i, i + 1 : before + 1], axis=1)
                ends[:, 0, i] = np.where(ok, planes[:, i], -1)
            for i in range(after, k):
                ok = np.all(commute[:, i, after:i], axis=1)
                ends[:, 1, i] = np.where(ok, planes[:, i], -1)
            return ends

        # For the share the size of a face leaves the reflections of a path with one more
        # (see _sizes): the planes before and after each leg in this order, the path's
        # last reflection and listener, and the reflection that a reflection put before
        # it all moves to the order from which the early stage weakens it.
        width = max(k, 1)
        sides = []
        for j in range(k + 1):
            before = np.full((n, width), -1, dtype=np.int64)
            after = np.full((n, width), -1, dtype=np.int64)
            before[:, :j] = planes[:, :j]
            after[:, : k - j] = planes[:, j:]
            sides.append(np.stack([before, after], axis=1))
        # Alike for each reflection, for the path over an edge there (see _beyond).
        faces_sides = [
            np.stack([sides[j - 1][:, 0], sides[j][:, 1]], axis=1) for j in range(1, k + 1)
        ]
        i = model.size_from_order - 1
        moved = go["faces"][rows, i - 1] if 1 <= i <= k else none
        size = {
            "last": points[:, k],
            "hearer": points[:, k + 1],
            "moved": moved,
            "moved_from": points[:, i - 1] if 1 <= i <= k else points[:, 0],
            "moved_at": points[:, i] if 1 <= i <= k else points[:, 0],
        }

        out = []
        for j in range(k + 1):  # leg j, from point j to point j + 1
            blocked = go["blocked"][rows, j] if own else none
            out.append(
                {
                    "row": rows,
                    "kind": np.full(n, _LEG),
                    "at": np.full(n, 2 * j),
                    "own": np.full(n, own),
                    "covered": np.full(n, self.covered(j, k - j)),
                    "source": sources[j],
                    "listener": listeners[j],
                    "start": points[:, j] if own else points[:, 0],
                    "end": points[:, j + 1] if own else points[:, k + 1],
                    # The planes it reflects off at either end: their edges' terms are
                    # those of the reflections.
                    "next_to": np.column_stack(
                        [planes[:, j - 1] if j else none, planes[:, j] if j < k else none]
                    ),
                    "ends": run(j - 1, j),
                    "plane": none,
                    # What blocks the leg and where, as for the legs next to a reflection.
                    "blocked": np.column_stack([blocked, none]),
                    "stop_at": np.stack(
                        [go["stop_at"][rows, j] if own else np.zeros((n, 3)), np.zeros((n, 3))],
                        axis=1,
                    ),
                    "sides": sides[j],
                    **size,
                }
            )
        for j in range(1, k + 1):  # reflection j, at point j
            out.append(
                {
                    "row": rows,
                    "kind": np.full(n, _FACE),
                    "at": np.full(n, 2 * order[j - 1] + 1),
                    "own": np.full(n, own),
                    "covered": np.full(n, self.covered(j - 1, k - j)),
                    "source": sources[j - 1],
                    "listener": listeners[j],
                    "start": points[:, j - 1] if own else points[:, 0],
                    "end": points[:, j + 1] if own else points[:, k + 1],
                    "next_to": np.column_stack([none, none]),
                    "ends": run(j - 2, j),
                    "plane": planes[:, j - 1],
                    "blocked": go["blocked"][rows][:, [j - 1, j]]
                    if own
                    else np.full((n, 2), -1, dtype=np.int64),
                    "stop_at": go["stop_at"][rows][:, [j - 1, j]] if own else np.zeros((n, 2, 3)),
                    "sides": faces_sides[j - 1],
                    **size,
                }
            )
        return out

    def _table(self, groups: list[tuple[int, dict]]) -> tuple[dict, int]:
        """The events of the paths of all ``groups`` (their order and paths), one row
        for each path and event, with the path (counted over the groups), its group and
        its row there; and the number of paths."""
        columns = []
        first = 0
        for g, (k, go) in enumerate(groups):
            for event in self._events(go, k):
                row = event["row"]
                column = dict(event)
                column.update(
                    order=np.full(len(row), k),
                    group=np.full(len(row), g),
                    path=first + row,
                    fail=go["fail"][row],
                    distance=go["distance"][row],
                )
                columns.append(column)
            first += len(go["fail"])
        for key in ("ends", "sides"):
            width = max(c[key].shape[2] for c in columns)
            for c in columns:
                pad = width - c[key].shape[2]
                if pad:
                    c[key] = np.pad(c[key], ((0, 0), (0, 0), (0, pad)), constant_values=-1)
        table = {key: np.concatenate([c[key] for c in columns]) for key in columns[0]}
        # Whether the path over an edge at the event may be blocked towards the source
        # side and towards the listener side (see _group_terms).
        table["free"] = np.zeros((len(table["at"]), 2), dtype=bool)
        return table, first

    def _side_mirrors(self, table: dict, slot: np.ndarray) -> dict:
        """The mirrors of the source and of the listener on either side of the events
        ``slot`` of ``table``, which tell their diffracted waves apart
        (:meth:`~acoustic_spaces.engine.clusters.Clusters.diffracted`): that of the
        planes before the edge, mirroring the source in turn, and that of those after
        it, mirroring the listener in turn from the last
        (:meth:`~acoustic_spaces.engine.diffraction.EdgeDiffraction._mirror`)."""
        sides = table["sides"][slot]
        return {
            "source_mirror": self.d._mirror(sides[:, 0]),
            "listener_mirror": self.d._mirror(sides[:, 1, ::-1]),
        }

    def _in_place(self, plane: int) -> np.ndarray:
        """The planes in the place of ``plane`` (TraceModel.geometric_plane), ``plane``
        first."""
        geometric = self.model.geometric_plane
        others = np.flatnonzero(geometric == geometric[plane])
        return np.concatenate([[plane], others[others != plane]]).astype(np.int64)

    def _reflecting_face(self, plane: int, point: np.ndarray, side: np.ndarray) -> int:
        """The first face in the place of ``plane`` (its own faces first) that ``point``
        lies on and that a path from the side of ``side`` reflects off, or -1
        (:func:`~acoustic_spaces.engine.diffraction._face_in_place`)."""
        return _face_in_place(self.model, plane, point, side, self.tolerance)

    def _geometric(self, planes: np.ndarray) -> np.ndarray:
        """The geometric plane of each of ``planes`` (-1 for -1)."""
        planes = np.asarray(planes, dtype=np.int64)
        return np.where(planes >= 0, self.model.geometric_plane[np.maximum(planes, 0)], -1)

    def _of_planes(self, planes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pairs (index, edge) of each of ``planes`` with the edges with a face in its
        geometric plane."""
        planes = self._geometric(planes)
        valid = planes >= 0
        lo = np.where(valid, self._plane_start[np.maximum(planes, 0)], 0)
        hi = np.where(valid, self._plane_start[np.maximum(planes, 0) + 1], 0)
        count = hi - lo
        index = np.repeat(np.arange(len(planes)), count)
        offset = np.arange(len(index)) - np.repeat(np.cumsum(count) - count, count)
        return index, self._plane_edges[np.repeat(lo, count) + offset]

    def _pairs(self, table: dict, slots: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(event, edge) pairs to test for the events ``slots`` of ``table``: for a leg,
        every edge but those of the planes the path over the edge may reflect off at its
        ends (their terms are those of the reflections); for a reflection, the edges of
        its plane."""
        legs = slots[table["kind"][slots] == _LEG]
        ends = self._geometric(table["ends"].reshape(len(table["ends"]), -1)[legs])
        leg, edge = self._off_ends(ends)
        faces = slots[table["kind"][slots] == _FACE]
        index, face_edge = self._of_planes(table["plane"][faces])
        return (
            np.concatenate([legs[leg], faces[index]]),
            np.concatenate([edge, face_edge]),
        )

    def _off_ends(self, ends: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pairs (index, edge) of each row of ``ends`` (n, w: geometric planes, -1 for
        none) with every edge but those with a face in one of its planes: the edges a
        path may go over on a leg that reflects off those planes at its ends (the terms
        of their edges are those of the reflections)."""
        count = len(self.edges)
        index = np.repeat(np.arange(len(ends)), count)
        edge = np.tile(np.arange(count), len(ends))
        near = np.zeros(len(index), dtype=bool)
        for side in (0, 1):
            for end in ends[index].T:
                near |= self._edge_plane[edge, side] == end
        return index[~near], edge[~near]

    def _explains(self, table: dict, slot: np.ndarray, edge: np.ndarray) -> np.ndarray:
        """Whether ``edge`` belongs to what stops the paths at the events ``slot`` of
        ``table``: a leg is blocked by a face of it; a reflection lies off its face (one
        of its plane's edges), and a face of it blocks each leg next to it that is
        blocked."""
        blocked, stop_at = table["blocked"][slot], table["stop_at"][slot]
        on = [self._on_face(edge, blocked[:, side], stop_at[:, side]) for side in (0, 1)]
        face = ((blocked[:, 0] < 0) | on[0]) & ((blocked[:, 1] < 0) | on[1])
        return np.where(table["kind"][slot] == _LEG, on[0], face)

    def _on_face(self, edge: np.ndarray, plane: np.ndarray, point: np.ndarray) -> np.ndarray:
        """Whether ``point``, in ``plane``, lies on a face of ``edge``: in the plane of
        that face, on the side of the edge where the face goes, and beside the edge
        (another face in the same plane, such as a wall in line with it, does not
        count)."""
        edges = self.edges
        offset = point - edges.start[edge]
        along = np.einsum("ij,ij->i", offset, edges.direction[edge])
        out = (along >= -self.tolerance) & (along <= edges.length[edge] + self.tolerance)
        angle = edges.wedge[edge] * np.pi
        face_n = np.cos(angle)[:, None] * edges.along[edge]
        face_n += np.sin(angle)[:, None] * edges.normal[edge]
        geometric = self._geometric(plane)
        on_0 = (self._edge_plane[edge, 0] == geometric) & (
            np.einsum("ij,ij->i", offset, edges.along[edge]) > -self.tolerance
        )
        on_n = (self._edge_plane[edge, 1] == geometric) & (
            np.einsum("ij,ij->i", offset, face_n) > -self.tolerance
        )
        return out & (plane >= 0) & (on_0 | on_n)

    def _stands(self, edge: np.ndarray, plane: np.ndarray) -> np.ndarray:
        """Whether ``edge`` stands on ``plane``: an end of it lies on a face in the
        plane's place (its sides included) that faces the edge or has a room on both
        sides (:func:`_reflects_off`), not just in the plane (a wall as high as a roof
        elsewhere), the plane goes on round that end on the edge's open side (not a
        building's corner under the corner of its roof), and the edge leaves it."""
        edges, model = self.edges, self.model
        safe = np.maximum(plane, 0)
        normal, offset = model.plane_normal[safe], model.plane_offset[safe]
        ends = [
            np.abs(np.einsum("ij,ij->i", normal, point[edge]) - offset) <= self.tolerance
            for point in (edges.start, edges.end)
        ]
        leaves = np.abs(np.einsum("ij,ij->i", normal, edges.direction[edge])) > 1e-6
        out = (plane >= 0) & (ends[0] | ends[1]) & leaves
        for i in np.flatnonzero(out):
            key = (int(edge[i]), int(model.geometric_plane[plane[i]]))
            if key not in self._standing:
                end, far = (edges.start, edges.end) if ends[0][i] else (edges.end, edges.start)
                end, far = end[edge[i]], far[edge[i]]
                # The faces there that face the edge, which leaves them for its far end.
                faces = np.concatenate(
                    [
                        _faces_at(model, other, end, self.tolerance)
                        for other in self._in_place(int(plane[i])).tolist()
                    ]
                )
                faces = faces[_reflects_off(model, faces, np.broadcast_to(far, (len(faces), 3)))]
                # The plane goes on round the end on the edge's open side.
                way = self._bisector[edge[i]]
                way = way - (normal[i] @ way) * normal[i]
                self._standing[key] = _goes_on(model, faces, end, way, self.tolerance)
            out[i] = self._standing[key]
        return out

    # -- the terms --------------------------------------------------------------------

    def terms(
        self,
        listener: np.ndarray,
        paths: EarlyReflections,
        max_delay_s: float,
        bent: EarlyReflections | None = None,
    ) -> dict:
        """The terms at the edges of ``paths`` (the specular paths at ``listener``) and
        of the paths just missed there, up to ``max_delay_s``: for :meth:`join`. With
        ``bent``, the paths the edge diffraction finds at ``listener``, the terms leave
        out exactly those of its paths over an edge (also those it keeps
        :attr:`~acoustic_spaces.engine.diffraction.EdgeDiffraction.unheard`); without,
        those it adds where it bends an event, as it does where nothing else stops its
        paths. With edge_paths, the paths over edges in their own geometry that the edge
        diffraction leaves to this (:meth:`_chain_terms`), which take no paths of its
        (``bent`` raises ValueError)."""
        hand_back()  # what the last listener's pieces left
        listener = np.asarray(listener, dtype=float)
        if self.edge_paths:
            if bent is not None:
                raise ValueError("with edge_paths the edge fade takes no paths over edges")
            return self._chain_terms(listener, paths, max_delay_s)
        self._bent = None
        self._joint = {}
        if bent is not None:
            # With the edge diffraction's paths that carry too little to be among them.
            unheard = self.d.unheard
            more = [unheard[1]] if unheard is not None and unheard[0] is bent else []
            self._bent = self._bent_index(bent, *more)
        top = self._highest(paths)
        self._top = top
        groups = []
        for k in range(top + 1):
            groups.append((k, self._found(paths, k)))
            if k in self.candidates:
                groups.append((k, self._missed(self.candidates[k], listener, paths, max_delay_s)))
        groups = [(k, go) for k, go in groups if go is not None]
        # The image of the source each path comes from and the mirror its planes make:
        # its geometric wave (a found path's as the edge diffraction tells it apart, by
        # its image where it does not carry its faces).
        anchors = _image_sources(listener, paths)
        for k, go in groups:
            if "energy" in go:
                go["image"] = anchors[go["row"]]
                sequence, go["with_faces"] = _sequences(self.model, paths, go["row"], max(k, 1))
                go["mirror"] = self.d._mirror(sequence)
            else:
                image = np.broadcast_to(self.d.source, (len(go["planes"]), 3))
                for j in range(k):
                    image = self.model.mirror(image, go["planes"][:, j])
                go["image"] = image
                go["mirror"] = self.d._mirror(go["planes"])
                go["with_faces"] = np.ones(len(image), dtype=bool)
        floor = self._floor(listener)
        self._pages = Pages()
        parts = [
            self._combine(listener, go, k, t, floor)
            for (k, go), t in zip(groups, self._group_terms(groups, max_delay_s), strict=True)
            if t is not None
        ]
        self._pages = None
        out = {"listener": listener, "floor": floor, "count": 0, "parts": parts}
        if parts:
            offset = np.cumsum([0] + [len(p["edge"]) for p in parts])
            # The parts keep only what _points needs.
            for key in ("edge", "order", "distance", "energy", "spectrum"):
                values = [p.pop(key) for p in parts]
                if key != "spectrum" or self.d.coherent:
                    out[key] = np.concatenate(values)
                del values
            out["offset"] = offset
            out["pieces"] = [
                dict(piece, rows=piece["rows"] + o)
                for p, o in zip(parts, offset[:-1], strict=True)
                for piece in p.pop("pieces")
            ]
            out["count"] = int(offset[-1])
        return out

    def join(self, paths: EarlyReflections, terms: dict) -> EarlyReflections:
        """``paths`` (the specular paths of :meth:`terms` with the edge diffraction's) with
        the ``terms`` of :meth:`terms`: in the bands where the paths add in energy, the
        terms' pieces join the waves of ``paths`` (those the edge diffraction keeps for
        them in its :attr:`~acoustic_spaces.engine.diffraction.EdgeDiffraction.ledger`,
        or the specular paths' own), which give every path its energy; and the paths
        over the edges that carry at least the edge diffraction's least energy
        (:data:`MIN_RELATIVE_ENERGY` of the direct sound in free field) in some band.
        With edge_paths the pieces are those of the paths over edges in their own
        geometry (:meth:`_chain_terms`), each path's as the edge diffraction makes them
        (:meth:`~acoustic_spaces.engine.diffraction.EdgeDiffraction._chain_pieces`).
        The edge diffraction's paths over edges that it left to this floor
        (:attr:`~acoustic_spaces.engine.diffraction.EdgeDiffraction.unfloored`) are
        kept where they carry that energy too, once all the pieces are in."""
        unfloored = self.d.unfloored
        below = None
        if unfloored is not None and unfloored[0] is paths:
            below = unfloored[1]
            self.d.unfloored = None  # its paths are floored here
        if not terms["count"]:
            return self._floored(paths, below, terms["floor"])
        energy = terms.pop("energy")  # the terms are used once
        late = slice(self.d.coherent, None)
        if self.d.coherent < energy.shape[1]:
            ledger = self.d.ledger
            if ledger is not None and ledger[0] is paths:
                clusters = ledger[1]
                self.d.ledger = None  # its pieces are taken
            else:
                clusters = self.d.clusters(terms["listener"], paths)
            base = len(paths)
            pieces = terms["pieces"]
            for i, piece in enumerate(pieces):
                pieces[i] = None  # the waves keep what they need of it
                rows = base + piece["rows"]
                if self.edge_paths:
                    if "named" in piece:
                        own = piece["named"]
                        waves = clusters.named(own["names"])
                        clusters.add(rows, waves, own["pressure"], own["distance"])
                    else:
                        self.d._chain_pieces(clusters, rows, **piece["chain_pieces"])
                    continue
                if piece["kind"] == "alone":
                    clusters.alone(rows, piece["energy"])
                    continue
                if piece["kind"] == "geometric":
                    keys = clusters.geometric(
                        piece["mirror"], piece["order"], piece["image"], piece["with_faces"]
                    )
                else:
                    keys = clusters.diffracted(piece["source_mirror"], piece["listener_mirror"])
                heard = piece["heard"]
                clusters.add(rows[heard], keys[heard], piece["pressure"], piece["distance"][heard])
            hand_back()  # what the pieces' making left
            resolved, has = clusters.resolve(base + terms["count"])
            paths = self.d.settled(paths, resolved[:base], has[:base])
            energy[:, late] = resolved[base:]
        paths = self._floored(paths, below, terms["floor"])
        if self.edge_paths:
            # The floor is a fade (floor_weights), narrower for the closure's rows.
            weight = floor_weights(energy, terms["floor"], terms["closure"])
            idx = np.flatnonzero(weight > 0.0)
            some = idx[weight[idx] < 1.0]
            energy[some] *= weight[some, None]
        else:
            idx = np.flatnonzero(energy.max(axis=1) >= terms["floor"])
        if len(idx) == 0:
            return paths
        listener = terms["listener"]
        if self.edge_paths:
            points, faces, cosines = (
                [terms[name][i] for i in idx] for name in ("points", "faces", "cosines")
            )
        else:
            points, faces, cosines = _points(terms, idx)
        arrival = np.array([p[-2] for p in points]) - listener
        arrival /= np.maximum(np.linalg.norm(arrival, axis=1), 1e-300)[:, None]
        distance = terms["distance"][idx]
        added = EarlyReflections(
            order=terms["order"][idx],
            delay_s=distance / self.d.speed_of_sound,
            distance_m=distance,
            direction=arrival,
            energy=energy[idx],
            points=points,
            faces=faces,
            edge=terms["edge"][idx],
            spectrum=terms["spectrum"][idx] if self.d.coherent else None,
            cosines=cosines if self.d.coherent else [],
        )
        return EarlyReflections.concatenate([paths, added], paths.energy.shape[1])

    @staticmethod
    def _floored(paths: EarlyReflections, rows, floor: float) -> EarlyReflections:
        """``paths`` with those of their ``rows`` (the edge diffraction's paths over edges
        that it left to the floor, with edge_paths; or None) at ``floor``, which is a
        fade: each keeps the share of its energy :func:`floor_weights` gives, and those
        that keep none are left out."""
        if rows is None:
            return paths
        weight = floor_weights(paths.energy[rows], floor)
        if (weight == 1.0).all():
            return paths
        some = weight < 1.0
        energy = paths.energy.copy()
        energy[rows[some]] *= weight[some, None]
        paths = _replace_energy(paths, energy)
        low = rows[weight == 0.0]
        if not len(low):
            return paths
        return paths[np.setdiff1d(np.arange(len(paths)), low)]

    def _highest(self, paths: EarlyReflections) -> int:
        """The highest order of the candidates and of ``paths`` (the specular paths
        found)."""
        return max([int(paths.order.max()) if len(paths) else 0, *self.candidates])

    def _floor(self, listener) -> float:
        """The least energy of the paths over edges :meth:`join` keeps at ``listener``:
        :data:`MIN_RELATIVE_ENERGY` of the direct sound in free field (as the edge
        diffraction's)."""
        squared = max(
            float(np.sum((listener - self.d.source) ** 2)), (_TOLERANCE * self.d.size) ** 2
        )
        return MIN_RELATIVE_ENERGY / (4.0 * np.pi * squared)

    # -- paths over edges, each in its own geometry (the terms, with edge_paths) --------

    def _bound(self, length, n: int, reach) -> np.ndarray:
        """(C, B) the most pressure a path over ``n`` edges ``length`` (C,) long can carry
        in each band, on either side of any boundary: the free-field wave over that
        length with the source's largest directivity (:func:`_largest_weights`; for an
        array whose sound near it is added up element by element, at the distance
        ``reach`` (C,) its weight is taken at, :func:`_largest_near_weights`) and the
        air, times :data:`_EDGE_BOUND` for each edge (the faces keep at most what comes
        to them)."""
        d = self.d
        length = np.asarray(length, dtype=float)
        near = getattr(d.directivity, "near", None)
        if near is None:
            weights = _largest_weights(d.directivity, len(d.air))
        else:
            weights = _largest_near_weights(near, len(d.air), reach)
        free = np.sqrt(weights * np.exp(-np.outer(length, d.air)) / (4.0 * np.pi))
        return free / length[:, None] * _EDGE_BOUND**n

    def _kept(self, length, n: int, floor: float, reach) -> np.ndarray:
        """(C,) whether the paths over ``n`` edges ``length`` (C,) long, whose source's
        weight is taken ``reach`` (C,) from it, are evaluated: where the energy their
        bound (:meth:`_bound`) allows in some band, times :data:`_BOUND_MARGIN`, reaches
        ``floor``."""
        if not len(length):
            return np.zeros(0, dtype=bool)
        return (_BOUND_MARGIN * self._bound(length, n, reach) ** 2).max(axis=1) >= floor

    def _within_bound(self, waves, chain, length, n: int, reach) -> None:
        """With :data:`_CHECK_BOUND`, raise AssertionError where a path over ``n`` edges
        carries more than its bound (:meth:`_bound`) in some band: the sum of the
        magnitudes of all its waves, ``waves`` (W, ..., B, M) of its ways, each the way
        of the path ``chain`` (W,), at its shortest ``length`` (W,) and the least
        distance ``reach`` (W,) its source's weight is taken at."""
        if not _CHECK_BOUND or not len(chain):
            return
        count, bands = len(chain), waves.shape[-2]
        own, way = np.unique(chain, return_inverse=True)
        carried = np.zeros((len(own), *waves.shape[-2:]))
        np.add.at(carried, way, np.abs(waves.reshape(count, -1, *waves.shape[-2:])).sum(axis=1))
        shortest = np.full(len(own), np.inf)
        np.minimum.at(shortest, way, length)
        nearest = np.full(len(own), np.inf)
        np.minimum.at(nearest, way, reach)
        ratio = carried.max(axis=2) / self._bound(shortest, n, nearest)
        if (ratio > 1.0).any():
            worst = np.unravel_index(np.argmax(ratio), ratio.shape)
            raise AssertionError(
                f"a path over {n} edges (chain {own[worst[0]]}) carries {ratio[worst]:.6g} "
                f"times its bound in band {worst[1]} of {bands}"
            )

    def _bounded(self, bound, chain, count: int, margin, listener) -> np.ndarray:
        """(count,) whether each of ``count`` paths over edges is evaluated: where the
        energy its bound allows, times its ``margin`` (count,), reaches the bottom of the
        floor's fade at ``listener`` (:meth:`_floor` over FLOOR_FADE) in some band. The
        bound of each of its ways is ``bound`` (W, B, M), ``chain`` (W,) the path of each
        way; their pressures add, so the path's is at most the sum, and its energy in a
        band at most the mean of the sum's square over the band's frequencies."""
        carried = np.zeros((count, *bound.shape[1:]))
        np.add.at(carried, chain, bound)
        energy = np.mean(carried**2, axis=-1).max(axis=-1, initial=0.0)
        return energy >= self._floor(listener) / (FLOOR_FADE * margin)

    def _check_bound(self, name, bound, waves, chain, kept, listener, same, scale=None) -> dict:
        """The check :data:`_CHECK_BOUND` asks for: raise AssertionError where a way of the
        paths over edges ``name`` ("single" or "double") carries more than its ``bound``
        (W, B, M), the sum of the magnitudes of its waves ``waves`` (W, ..., B, M), all
        of them evaluated; where a path left out (``kept`` (K,) False; ``chain`` (W,)
        the path of each way) carries, with its ways' pressures times ``scale``
        (K, B, M) where given, the bottom of the floor's fade in some band; or where
        ``same`` is False (the paths kept come out as they do among all of them).
        Returns the counts: the paths evaluated (with ways) and left out, the worst
        ratio of a way's carried to its bound and the most a path left out carries over
        the floor."""
        carried = np.abs(waves.reshape(len(waves), -1, *waves.shape[-2:])).sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(carried > 0.0, carried / bound, 0.0)
        worst = float(ratio.max(initial=0.0))
        assert worst <= 1.0, f"a path over edges ({name}) carries {worst:.6g} times its bound"
        assert same, f"a path over edges ({name}) kept comes out other than among all of them"
        own = np.zeros((len(kept), *carried.shape[1:]))
        np.add.at(own, chain, carried if scale is None else carried * scale[chain])
        energy = np.mean(own**2, axis=-1).max(axis=-1, initial=0.0)
        floor = self._floor(listener)
        some = np.zeros(len(kept), dtype=bool)
        some[chain] = True
        left = some & ~kept
        most = float(energy[left].max(initial=0.0)) / floor
        assert most < 1.0 / FLOOR_FADE, (
            f"a path over edges ({name}) left out by its bound carries {most:.6g} of the floor"
        )
        return {
            "name": name,
            "evaluated": int(some.sum()),
            "left": int(left.sum()),
            "worst": worst,
            "most": most,
        }

    def _candidates_at(self, listener, paths: EarlyReflections, max_delay_s) -> dict:
        """What :meth:`_paths`, :meth:`_all_missed` and :meth:`_missed_images` keep of
        the candidate specular paths at ``listener``, with ``paths`` found there, up to
        ``max_delay_s``: ``paths``, ``listener``, ``max_delay_s``, and ``missed`` and
        ``images`` by order, and ``groups``, ``singles`` (:meth:`_singles_at`) and
        ``double_pairs`` (:meth:`_double_pairs`) once made. Kept for the listener, paths
        and delay last asked about only."""
        kept = self._listener_paths
        if (
            kept is None
            or kept["paths"] is not paths
            or not np.array_equal(kept["listener"], listener)
            or kept["max_delay_s"] != max_delay_s
        ):
            kept = {
                "paths": paths,
                "listener": np.array(listener, dtype=float),
                "max_delay_s": max_delay_s,
                "missed": {},
                "images": {},
            }
            self._listener_paths = kept
        return kept

    def _all_missed(self, listener, paths: EarlyReflections, max_delay_s, k: int) -> dict | None:
        """The candidate specular paths of order ``k`` at ``listener`` not found in
        ``paths`` that can be by ``max_delay_s``, whatever stops them (:meth:`_missed`
        without ``explained``), or None; made once for the listener, paths and delay last
        asked about (:meth:`_candidates_at`)."""
        missed = self._candidates_at(listener, paths, max_delay_s)["missed"]
        if k not in missed:
            missed[k] = None
            if k in self.candidates:
                missed[k] = self._missed(self.candidates[k], listener, paths, max_delay_s, False)
        return missed[k]

    def _paths(self, listener, paths: EarlyReflections, max_delay_s) -> list[tuple[int, dict]]:
        """Every candidate specular path at ``listener``: those found in ``paths``
        (:meth:`_found`) and the others that can be by ``max_delay_s``, whatever stops
        them (:meth:`_all_missed`); as (order, paths) for each order with some, the found
        ones of each order first. Made once for the listener, paths and delay last asked
        about (:meth:`_candidates_at`)."""
        kept = self._candidates_at(listener, paths, max_delay_s)
        if "groups" not in kept:
            top = self._highest(paths)
            groups = []
            for k in range(top + 1):
                groups.append((k, self._found(paths, k)))
                groups.append((k, self._all_missed(listener, paths, max_delay_s, k)))
            kept["groups"] = [(k, go) for k, go in groups if go is not None]
        return kept["groups"]

    def in_class(self, listener, paths: EarlyReflections, max_delay_s, sequences, found):
        """(...) whether the specular paths off ``sequences`` (..., w: the planes each
        reflects off in turn from the source, -1 after them) are in the model class at
        ``listener``: those found (``found`` (...), their rows in ``paths``, or -1), and
        of the others, of an order the early stage follows
        (:meth:`EdgeDiffraction._followed`), those the early stage tests and would follow
        whatever stops them (among those :meth:`_missed` gives without ``explained``:
        they can be, cross no surface that lets sound through and arrive by
        ``max_delay_s``) and those that cannot be (they do not meet each of their planes
        from the front on the way to their images, as
        :func:`~acoustic_spaces.engine.early._image_points` places them: the source side
        or the listener side lies behind a plane), which have no boundary."""
        model, source = self.model, self.d.source
        found = np.asarray(found)
        flat = np.asarray(sequences, dtype=np.int64).reshape(found.size, -1)
        out = found.reshape(-1) >= 0
        order = np.sum(flat >= 0, axis=1)
        followed = ~out & self.d._followed(flat)
        for k in np.unique(order[followed]):
            rows = np.flatnonzero(followed & (order == k))
            seqs = edge_paths._packed(flat[rows])[:, :k]
            chain = [np.broadcast_to(source, (len(rows), 3)).copy()]
            for j in range(k):
                chain.append(model.mirror(chain[-1], seqs[:, j]))
            _, possible = _image_points(model, seqs, chain, source, listener, self.tolerance)
            out[rows[~possible]] = True
            images, planes = self._missed_images(listener, paths, max_delay_s, int(k))
            ask = np.flatnonzero(possible)
            if not (len(ask) and len(images)):
                continue
            asked = np.sort(model.geometric_plane[seqs[ask]], axis=1)
            hit = _match(
                chain[-1][ask],
                np.full(len(ask), k),
                images,
                np.full(len(images), k),
                np.arange(len(images)),
                1e-6 * self.d.size,
                (asked, planes, np.ones(len(images), dtype=bool)),
            )
            out[rows[ask]] = hit >= 0
        return out.reshape(found.shape)

    def _missed_images(self, listener, paths: EarlyReflections, max_delay_s, k: int):
        """The images of the source (n, 3) and the geometric planes, rising (n, k), of the
        candidate specular paths of order ``k`` at ``listener`` not found in ``paths``
        that the early stage would follow by ``max_delay_s`` (:meth:`_all_missed`); made
        once for the listener, paths and delay last asked about (:meth:`_candidates_at`)."""
        known = self._candidates_at(listener, paths, max_delay_s)["images"]
        if k not in known:
            images, planes = np.zeros((0, 3)), np.zeros((0, k), dtype=np.int64)
            missed = self._all_missed(listener, paths, max_delay_s, k)
            if missed is not None:
                images = np.broadcast_to(self.d.source, (len(missed["planes"]), 3))
                for j in range(k):
                    images = self.model.mirror(images, missed["planes"][:, j])
                planes = np.sort(self.model.geometric_plane[missed["planes"]], axis=1)
            known[k] = (images, planes)
        return known[k]

    def _singles(
        self, listener, paths: EarlyReflections, max_delay_s, all: bool = False
    ) -> dict | None:
        """The paths over one edge at the events of every candidate specular path at
        ``listener`` (:meth:`_paths`), each in its own geometry; None where there are
        none.

        At each event of each path (:meth:`_events`: also of the other orders of its
        reflections off perpendicular planes) they go over the edges :meth:`_pairs` gives,
        from the path's image on the source side of the event to its image on the
        listener side: off the path's planes before the event, over the edge, and off
        those after it (at a reflection, the edge's face takes the reflection's place).
        Each touches its edge where it makes equal angles with it, by ``max_delay_s``,
        on the edge or past an end that fades within the fade's reach (:func:`_reach`
        with ``past``), and has its sides in the edge's open side, off its line. Its key
        (:func:`~acoustic_spaces.engine.edge_paths.chain_keys`) names it once for all the
        events that give it. One with a plane of one of the edge's faces next to the edge
        is the wave off that face of the path without the plane, and has its key
        (:func:`~acoustic_spaces.engine.edge_paths.chain_keys`): it is left out, and the
        key comes from the path without the plane.

        Returns, for each pair of an event and an edge with a key: ``path`` (the
        candidate path, numbered as :meth:`_table` numbers them), ``row`` (its row in
        ``paths``, -1 where it is not found), ``at`` (the event), ``edge``, ``column``
        (the wave of the path over the edge whose specular path is the candidate: 0 the
        incident wave at a leg; at a reflection 1 or 2, the reflection off face 0 or face
        n in the reflection's plane that the source side lies in front of, or -1) and
        ``number`` (the key's); and ``chains``, the path over one edge of each key (that
        of the first pair with it, in their order): ``path``, ``at``, ``edge``,
        ``planes`` (K, 2, m: the planes before the edge, from the source on, and those
        after it, padded with -1), ``key`` (its edges, planes and tau from
        :func:`~acoustic_spaces.engine.edge_paths.chain_keys`), ``source_side`` and
        ``listener_side``, where and how it touches its edge by the keys
        :meth:`~acoustic_spaces.engine.diffraction.EdgeDiffraction._combos` gives
        (``t_k``, ``t_line``, ``point``, ``r1``, ``r2``, ``rho_s``, ``phi_s``,
        ``phi_r``), and ``exists``, ``reflected`` (K, 2, m, 3) and ``faces`` (K, 2, m):
        whether it is there, its legs clear and each reflection on a face of its plane,
        and the points and faces it reflects at
        (:meth:`~acoustic_spaces.engine.diffraction.EdgeDiffraction._chain_clear`), and
        ``kept``, whether its bound leaves it in: with edge_paths, where the bound of
        its terms reaches the bottom of the floor's fade (:meth:`_single_terms`, all of
        them with ``all``), and without, where :meth:`_kept`'s reaches the floor. A key
        is there where the first pair's chain is, or else another way of writing it
        (:meth:`_other_ways`: another pair's, or another order of the reflections off
        perpendicular planes, which gives the same images; the path takes one of them);
        the chain is then that one, with its ``planes``, points and faces.
        ``orders`` holds those other ways (``chain``, ``planes``) of the keys that are
        not there in any. Those that are there and kept have their ``terms``
        (:meth:`_single_terms`), with ``chain``, the index of each among ``chains``: but
        for those the edge diffraction evaluates (:meth:`_theirs`), whose terms are its
        own; with ``all`` those too, to compare them with the edge diffraction's."""
        edges = self.edges
        groups = self._paths(listener, paths, max_delay_s)
        if not groups:
            return None
        table, _ = self._table(groups)
        # The pairs of an event and an edge in blocks of about _BLOCK, as _terms_at.
        slots = np.arange(len(table["at"]))
        plane = np.maximum(self._geometric(table["plane"]), 0)
        count = np.where(
            table["kind"] == _LEG,
            len(edges),
            self._plane_start[plane + 1] - self._plane_start[plane],
        )
        block = (np.cumsum(count) - count) // _BLOCK
        parts = []
        for b in np.unique(block):
            slot, edge = self._pairs(table, slots[block == b])
            part = self._reaching_singles(table, slot, edge, max_delay_s)
            if part is not None:
                parts.append(part)
        if not parts:
            return None
        pairs = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
        made = self._single_chains(listener, paths, max_delay_s, pairs, all, prune=not all)
        if made is None:
            return None
        chains, number = made
        rows = np.concatenate([go["row"] for _, go in groups])  # in paths, by path
        keep = number >= 0
        out = {name: pairs[name][keep] for name in ("path", "at", "edge", "column")}
        out["row"] = rows[out["path"]]
        out["number"] = number[keep]
        out["chains"] = chains
        return out

    def _single_chains(
        self,
        listener,
        paths: EarlyReflections,
        max_delay_s,
        pairs: dict,
        all: bool = False,
        prune: bool = True,
    ) -> tuple[dict, np.ndarray] | None:
        """The paths over one edge of ``pairs`` (pairs of an event and an edge, as
        :meth:`_reaching_singles` gives them) at ``listener``, with ``paths`` found there,
        up to ``max_delay_s``, each key once: ``chains`` as :meth:`_singles` gives them
        (there or not, kept or not, and the terms of those there and kept: with ``all``
        also those the edge diffraction evaluates; with edge_paths and ``prune`` False
        all of those there, whatever their bound), and for each pair the number of its
        key among them (-1 for one without a key); None where no pair has a key."""
        d, edges = self.d, self.edges
        keys = edge_paths.chain_keys(self.model, edges, pairs["edge"][:, None], pairs["planes"])
        keys["ok"] &= np.all(keys["face_plane"] < 0, axis=1)
        first, number = edge_paths.once(keys)
        if not len(first):
            return None
        chains = {key: value[first] for key, value in pairs.items()}
        many = len(first)
        points = np.stack(
            [
                np.broadcast_to(d.source, (many, 3)),
                chains["point"],
                np.broadcast_to(listener, (many, 3)),
            ],
            axis=1,
        )
        chains["exists"], chains["reflected"], chains["faces"] = d._chain_clear(
            points, chains["planes"], chains["edge"][:, None], chains["t_k"][:, None]
        )
        # One that is not there in the first pair's order of reflections may be in
        # another: its own path takes one order only.
        key, other = self._other_ways(pairs["planes"], number, first, ~chains["exists"])
        if len(key):
            there = d._chain_clear(
                points[key], other, chains["edge"][key, None], chains["t_k"][key, None]
            )
            pick = _first_there(key, there[0])
            for name, value in zip(("exists", "reflected", "faces"), there, strict=True):
                chains[name][key[pick]] = value[pick]
            chains["planes"][key[pick]] = other[pick]
            key, other = key[~chains["exists"][key]], other[~chains["exists"][key]]
        if d.edge_paths:
            # Each is kept but where its terms' bound leaves it out (_single_terms).
            chains["kept"] = np.ones(len(first), dtype=bool)
        else:
            length = chains["r1"] + chains["r2"]
            chains["kept"] = self._kept(length, 1, self._floor(listener), chains["r1"])
        there = np.flatnonzero(chains["exists"] & chains["kept"])
        if not all:
            own = {name: keys[name][first[there]] for name in ("edges", "planes", "tau")}
            there = there[~self._theirs(chains["planes"][there], own)]
        terms, evaluated = [], []
        for begin in range(0, len(there), _CHUNK):
            rows = there[begin : begin + _CHUNK]
            chunk = _subset(chains, rows)
            if prune and d.edge_paths:
                chunk["margin"] = np.full(len(rows), _TERMS_MARGIN)
            part = self._single_terms(listener, paths, chunk, max_delay_s)
            chains["kept"][rows[chunk.get("pruned", rows[:0])]] = False
            if part is not None:
                evaluated.append(rows[part.pop("rows")])
                terms.append(part)
        chains["terms"] = {
            key: np.concatenate(
                [part[key] for part in terms], axis=1 if key == "leg_cosines" else 0
            )
            for key in (terms[0] if terms else ())
        }
        chain = np.concatenate(evaluated) if evaluated else there[:0]
        chains["terms"]["chain"] = chain
        if len(chain):
            length = chains["r1"] + chains["r2"]
            self._within_bound(
                chains["terms"]["waves"], chain, length[chain], 1, chains["r1"][chain]
            )
        chains["key"] = {name: keys[name][first] for name in ("edges", "planes", "tau")}
        chains["orders"] = {"chain": key, "planes": other}
        return chains, number

    def _singles_at(self, listener, paths: EarlyReflections, max_delay_s) -> dict | None:
        """What :meth:`_singles` gives at ``listener``, with ``paths`` found there, up to
        ``max_delay_s``, and as its ``lower`` the paths over one edge that the paths over
        two edges continue and neither module looks for (:meth:`_lower_singles`); made
        once for the listener, paths and delay last asked about (:meth:`_candidates_at`),
        for the paths over two edges of both modules (EdgeDiffraction._double,
        :meth:`_doubles`)."""
        kept = self._candidates_at(listener, paths, max_delay_s)
        if "singles" not in kept:
            singles = self._singles(listener, paths, max_delay_s)
            if singles is not None:
                singles["lower"] = self._lower_singles(listener, paths, max_delay_s, singles)
            kept["singles"] = singles
        return kept["singles"]

    def _reaching_singles(self, table, slot, edge, max_delay_s) -> dict | None:
        """The pairs of the events ``slot`` of ``table`` and ``edge`` whose path over the
        edge (:meth:`_singles`) touches it by ``max_delay_s``, with both its sides in the
        edge's open side and off its line: ``path``, ``at``, ``edge``, ``column``,
        ``planes``, ``source_side``, ``listener_side``, ``t_k``, ``t_line``, ``point``,
        ``r1``, ``r2``, ``rho_s``, ``phi_s`` and ``phi_r``, as :meth:`_singles` has them;
        None where none is left. At an end of the edge that lies in a plane the path
        may reflect off next to the event (:meth:`_events`' ``ends``), only one of the
        paths that reflect there before the edge and after it touches the end
        (:func:`_reach`)."""
        d, edges = self.d, self.edges
        tolerance = self.tolerance
        source, listener = table["source"][slot], table["listener"][slot]
        t_s, rho_s, phi_s, in_s = edges.frame(edge, source)
        t_r, rho_r, phi_r, in_r = edges.frame(edge, listener)
        planes = table["sides"][slot]
        kind = (planes[:, 0] >= 0).any(axis=1).astype(np.int64)
        kind += 2 * (planes[:, 1] >= 0).any(axis=1)
        held = d._held(edge, *table["ends"][slot].reshape(len(slot), -1).T)
        reach, t_k, r1, r2 = _reach(
            kind,
            edges.length[edge],
            t_s,
            rho_s,
            t_r,
            rho_r,
            d.speed_of_sound,
            max_delay_s,
            (d.fades[edge], d.k_min, held),
        )
        sel = np.flatnonzero(reach & in_s & in_r & (rho_s > tolerance) & (rho_r > tolerance))
        if not len(sel):
            return None
        slot, edge = slot[sel], edge[sel]
        # A path that touches the line of its edge within the tolerance of an end touches
        # the end (EdgeDiffraction._combos).
        length = edges.length[edge]
        t_line = t_k[sel]
        t_k = np.where(np.abs(t_line) <= tolerance, 0.0, t_line)
        t_k = np.where(np.abs(t_k - length) <= tolerance, length, t_k)
        # The candidate path's wave: at a reflection, that off the face of the edge in
        # the reflection's plane that the source side lies in front of.
        plane = self._geometric(table["plane"][slot])
        n = edges.wedge[edge]
        front_0 = (self._edge_plane[edge, 0] == plane) & (phi_s[sel] < np.pi)
        front_n = (self._edge_plane[edge, 1] == plane) & (phi_s[sel] > (n - 1.0) * np.pi)
        leg = table["kind"][slot] == _LEG
        column = np.where(leg, 0, np.where(front_0, 1, np.where(front_n, 2, -1)))
        return {
            "path": table["path"][slot],
            "at": table["at"][slot],
            "edge": edge,
            "column": column,
            "planes": planes[sel],
            "source_side": source[sel],
            "listener_side": listener[sel],
            "t_k": t_k,
            "t_line": t_line,
            "point": edges.start[edge] + t_k[:, None] * edges.direction[edge],
            "r1": r1[sel],
            "r2": r2[sel],
            "rho_s": rho_s[sel],
            "phi_s": phi_s[sel],
            "phi_r": phi_r[sel],
        }

    def _single_terms(
        self, listener, paths: EarlyReflections, chains: dict, max_delay_s=None
    ) -> dict | None:
        """The terms of the paths over one edge ``chains`` (:meth:`_singles`, those that
        are there), as the edge diffraction has them (:meth:`EdgeDiffraction._term_core`)
        in their own geometry: from their source sides to their listener sides, with
        their own reflections, and the early stage's amplitude on their own points (the
        source's directivity along the first leg, the air on the whole way, what each
        face keeps of a reflection and, from TraceModel.size_from_order on, what the
        size of its surface leaves, EdgeDiffraction._own_sizes). Exactly on its
        boundary a wave is lit where its specular path is found (:meth:`_lower_paths`);
        without edge_paths, on the dark side of the incident wave's boundary, a path
        with one reflection, before the edge or after it, first drops that wave's
        specular path where it is not its own (:meth:`EdgeDiffraction._own_paths`, as
        the edge diffraction's paths over one edge do). With edge_paths the terms count
        by whether that path is one the early stage would follow by ``max_delay_s``
        (:meth:`EdgeDiffraction._classed`), but those at a corner, which count by the
        side their paths were found on, and those whose paths cannot be, which count by
        that side where their paths are in the class (:meth:`EdgeDiffraction._count`),
        as the edge diffraction's do. The ways with edges in a row are not looked for
        here: a path on one gets none of the turns :meth:`EdgeDiffraction._in_line`
        gives the edge diffraction's own paths over one edge there.

        Where ``chains`` has a ``margin`` (C,), only the paths whose terms' bound
        (:meth:`EdgeDiffraction._term_bound`, the three waves' added) reaches the bottom
        of the floor's fade with it (:meth:`_bounded`) are evaluated, and ``chains``
        gets ``pruned``, the rows of the others. The bound comes from what the terms take
        before they decide which side of its boundary each wave is on
        (:meth:`EdgeDiffraction._term_head`), and every value after it is each path's
        own: the paths evaluated come out as they do among all of them, bit for bit
        (:data:`_CHECK_BOUND` checks it).

        Returns ``distance``, ``angle``, ``lit``, ``kl``, ``near``, ``cannot``,
        ``cornered``, ``waves`` and ``leg_cosines`` as
        :meth:`EdgeDiffraction._term_core` gives them (the waves with the sizes' shares),
        ``found`` (C, 3), each wave's specular path, ``counted`` (C, 3), which terms
        count (:meth:`EdgeDiffraction._count`), and ``rows``, the rows of ``chains``
        evaluated; None where none is."""
        d = self.d
        planes = chains["planes"]
        count = len(planes)
        before = np.sum(planes[:, 0] >= 0, axis=1)
        # The reflections in turn from the source: those before the edge, then those
        # after it.
        flat = planes.reshape(count, -1)
        order = np.argsort(flat < 0, axis=1, kind="stable")
        faces = np.take_along_axis(chains["faces"].reshape(count, -1), order, axis=1)
        faces = np.where(np.take_along_axis(flat, order, axis=1) >= 0, faces, -1)
        points = np.take_along_axis(
            chains["reflected"].reshape(count, -1, 3), order[..., None], axis=1
        )
        way = {key: chains[key] for key in ("t_line", "r1", "r2", "rho_s", "phi_s", "phi_r")}
        way.update(faces=faces, points=points, before=before)
        none = np.zeros(0, dtype=np.int64)
        head = d._term_head(
            chains["edge"],
            chains["t_k"],
            chains["source_side"],
            chains["listener_side"],
            listener,
            way,
            d._radiated,
            none,
            none,
        )
        rows = np.arange(count)
        if "margin" not in chains:
            out = self._single_rest(listener, paths, chains, head, max_delay_s)
            out["rows"] = rows
            return out
        bound = d._term_bound(head)  # (C, 3, B, M)
        keep = self._bounded(bound.sum(axis=1), rows, count, chains["margin"], listener)
        full = None
        if _CHECK_BOUND:
            full = self._single_rest(listener, paths, chains, head, max_delay_s)
        rows = np.flatnonzero(keep)
        if len(rows) == count:
            out = self._single_rest(listener, paths, chains, head, max_delay_s)
        elif len(rows):
            out = self._single_rest(
                listener,
                paths,
                _subset(chains, rows),
                d._term_subset(head, rows),
                max_delay_s,
            )
        else:
            out = None
        if full is not None:
            waves = full["waves"]
            same = out is None or all(
                _same_rows(full[key], value, rows, axis=1 if key == "leg_cosines" else 0)
                for key, value in out.items()
            )
            self._check_bound(
                "single",
                bound.reshape(-1, *bound.shape[2:]),
                waves.reshape(-1, 1, *waves.shape[2:]),
                np.repeat(np.arange(count), 3),
                keep,
                listener,
                same,
            )
        chains["pruned"] = np.flatnonzero(~keep)
        if out is not None:
            out["rows"] = rows
        return out

    def _single_rest(self, listener, paths: EarlyReflections, chains: dict, head, max_delay_s):
        """What :meth:`_single_terms` gives of the paths over one edge ``chains``, all of
        them, from what their terms take before they decide which side of its boundary
        each wave is on (``head``, :meth:`EdgeDiffraction._term_head`), but ``rows``."""
        d = self.d
        planes, way = chains["planes"], head["way"]
        found = self._lower_paths(listener, paths, chains)
        # The edge diffraction's kinds 1 and 2, one reflection before the edge or after
        # it, with that plane (EdgeDiffraction._own_paths).
        sides = np.sum(planes >= 0, axis=2)
        kind = np.where((sides[:, 0] == 1) & (sides[:, 1] == 0), 1, 0)
        kind[(sides[:, 0] == 0) & (sides[:, 1] == 1)] = 2
        plane = np.where(kind == 1, planes[:, 0, 0], planes[:, 1, 0])
        one = {"edge": chains["edge"], "kind": kind, "plane": plane}

        def tie_break(angle):
            # Exactly on its boundary a wave is lit where its specular path was found;
            # without edge_paths, on the dark side of the incident wave's boundary
            # _own_paths first drops that path where it is not the term's own (as
            # EdgeDiffraction._single).
            if not d.edge_paths:
                d._own_paths(listener, one, found, angle[:, 0] < -_ON_BOUNDARY)
            return found >= 0

        out = d._term_tail(head, tie_break)
        sizes = d._own_sizes(
            chains["edge"], chains["point"], way["faces"], way["points"], way["before"]
        )
        out["waves"] = out["waves"] * sizes[:, :, :, None]
        out["found"] = found
        classed = None
        if d.edge_paths:
            classed = (
                d._classed(
                    listener, paths, chains["edge"], chains["phi_s"], planes, found, max_delay_s
                ),
            )
        out["counted"] = d._count(
            (out["lit"],),
            (found,),
            near=out["near"],
            cannot=(out["cannot"],),
            classed=classed,
            as_found=out["cornered"],
        )
        return out

    def _lower_paths(self, listener, paths: EarlyReflections, chains: dict) -> np.ndarray:
        """(C, 3) the row in ``paths`` of the specular path of each wave of the paths over
        one edge ``chains`` (:meth:`_singles`): of the incident wave, off the planes
        before the edge and those after it, and of the reflections off face 0 and face
        n, off the face between them; -1 where it is not found, or where the wave comes
        from behind its face. As :meth:`EdgeDiffraction._specular` finds them: a path
        with the wave's image and order that reflects off its planes in whatever order,
        or one that does not carry its planes (:func:`_match`)."""
        model, edges = self.model, self.edges
        planes, edge = chains["planes"], chains["edge"]
        count, _, m = planes.shape
        out = np.full((count, 3), -1, dtype=np.int64)
        specular = np.flatnonzero((paths.edge < 0) & (paths.crossings == 0))
        if not (count and len(specular)):
            return out
        own = np.sum(planes >= 0, axis=(1, 2))
        width = max(3, int(own.max()) + 1)
        hit, known = _planes_hit(model, paths, specular, width)
        images = _image_sources(listener, paths)[specular]
        geometric = self._geometric(planes.reshape(count, -1))
        after = planes[:, 1]
        for column in range(3):
            image = np.array(chains["source_side"], dtype=float, copy=True)
            asked = geometric
            if column:
                face_plane = edges.plane[edge, column - 1]
                image = model.mirror(image, face_plane)
                asked = np.column_stack([geometric, model.geometric_plane[face_plane]])
            for j in range(m):
                rows = np.flatnonzero(after[:, j] >= 0)
                image[rows] = model.mirror(image[rows], after[rows, j])
            # Rising, after -1, as _planes_hit gives them.
            asked = np.sort(asked, axis=1)
            if asked.shape[1] < width:
                asked = np.pad(asked, ((0, 0), (width - asked.shape[1], 0)), constant_values=-1)
            out[:, column] = _match(
                image,
                own + (column > 0),
                images,
                paths.order[specular],
                specular,
                1e-6 * self.d.size,
                (asked[:, -width:], hit, known),
            )
        front = _in_front_of_faces(edges.wedge[edge], chains["phi_s"])
        return np.where(front, out, -1)

    def _doubles(
        self,
        listener,
        paths: EarlyReflections,
        max_delay_s,
        singles: dict | None = None,
        all: bool = False,
    ) -> dict | None:
        """The paths over two edges at the events of every candidate specular path at
        ``listener`` (:meth:`_paths`) and on the legs of every path over one edge of
        ``singles``, each in its own geometry; None where there are none.

        Of each path, in its own order of reflections and in each other order that gives
        the same image (:meth:`_orders`), they go over an edge at one event and over
        another at a later one, or over two edges on one leg, either first
        (:meth:`_event_pairs`): from the path's image in its planes before the first
        event, off its planes between the two events, to its image in its planes after
        the second (at a reflection, the edge's face takes the reflection's place). Of
        each path over one edge of ``singles`` (from :meth:`_singles`, or None), there
        or not, they go over its edge and over another on one of its own legs or at one
        of its own reflections (:meth:`_on_own_way`; on the way of each order of its
        reflections tried where it is not there); and so of each path over one edge in
        the model class that the edge diffraction tries and ``singles`` does not have
        (:meth:`_on_tried_ways`). Each one's key
        (:func:`~acoustic_spaces.engine.edge_paths.chain_keys`) names it once for all the
        pairs that give it, those of the candidate paths first; one with a plane of one
        of an edge's faces next to that edge is left out, as over one edge
        (:meth:`_singles`): it has the key of the path without the plane. With edge_paths
        and without ``all``, a key whose bound before it is sought misses the bottom of
        the floor's fade (:meth:`_sought`) is left out, with its pairs. The path over
        the two edges of each key is found with its planes
        (:meth:`~acoustic_spaces.engine.diffraction.EdgeDiffraction._pair_geometry`),
        and those that are there have their terms (:meth:`_double_terms`), with
        ``singles`` for the paths over one edge alone that their geometric waves
        continue: but for those in the edge diffraction's record
        (EdgeDiffraction.chains' "double"), whose terms are its own; with ``all`` those
        too, to compare them with the edge diffraction's. With edge_paths and without
        ``all``, only those whose bound reaches the bottom of the floor's fade
        (:meth:`_double_terms`, with :data:`_TERMS_MARGIN`, times :data:`_FEEDING_MARGIN`
        for those that a path over three edges carrying their cut comes on,
        :meth:`_triples`); without edge_paths, those whose bound over their length
        reaches the floor (:meth:`_kept`).

        Returns, for each pair with a key left in: ``path`` (the candidate path, numbered as
        :meth:`_table` numbers them; for a pair on the way of a path over one edge, the
        candidate path that has that one; -1 on the way of one only the edge diffraction
        tries), ``row`` (its row in ``paths``, -1 where it is not found or there is no
        candidate path), ``at`` (N, 2: the two events, -1 on the way of a path over one
        edge), ``edges`` (N, 2), ``single`` (the path over one edge among ``singles``
        whose way it is on, -1 elsewhere), ``tried`` (the path over one edge of
        :meth:`_on_tried_ways` whose way it is on: a row of the edge diffraction's
        "tried"; -1 elsewhere) and ``number``
        (the key's);
        and ``chains``, the path over two edges of each key (that of the first pair with
        it, in their order): ``path``, ``at``, ``edges``, ``single``, ``tried``,
        ``planes`` (K, 3, m: the planes before the first edge, from the source on, those
        between the edges and those after the second, each padded with -1), ``key`` (its
        edges, planes and tau), ``geometry`` (what _pair_geometry gives, K rows),
        ``exists`` (K,), whether it is there (the geometry's ``ok``: on both edges, by
        ``max_delay_s``, each edge in the open side of the other, its legs clear and each
        reflection on a face of its plane; in the first pair's order of reflections or
        another way of writing it, as over one edge, which ``planes`` and ``geometry``
        then are), ``orders`` (those other ways of the keys not there in any, as over
        one edge), and ``kept`` (K,), whether its bound leaves it in. Those that are
        there and kept have their ``terms`` (:meth:`_double_terms`; none for one the ends
        of its edges leave out there), with ``chain``, the index among ``chains`` of the
        path of each way. With edge_paths and without ``all``, also ``triples``, what
        :meth:`_triples` gives of them, for the closure (:meth:`_closure`)."""
        enumerated = self._double_pairs(listener, paths, max_delay_s, singles)
        if enumerated is None:
            return None
        pairs, keys = enumerated["pairs"], enumerated["keys"]
        chosen, number = enumerated["chosen"], enumerated["number"]
        prune = self.edge_paths and not all
        if prune:
            chosen, number = self._sought(listener, enumerated, max_delay_s)
            if not len(chosen):
                return None
        names = ("path", "at", "edges", "single", "tried", "planes")
        chains = {key: pairs[key][chosen] for key in names}
        chains["key"] = {name: keys[name][chosen] for name in ("edges", "planes", "tau")}
        geometry = self._pair_geometries(chains["edges"], chains["planes"], listener, max_delay_s)
        # One that is not there in the first pair's order of reflections may be in
        # another (as over one edge, _singles).
        key, other = self._other_ways(pairs["planes"], number, chosen, ~geometry["ok"])
        if len(key):
            tried = self._ways_sought(chains, geometry, key, other, listener, max_delay_s)
            there = np.zeros(len(key), dtype=bool)
            if len(tried):
                more = self._pair_geometries(
                    chains["edges"][key[tried]], other[tried], listener, max_delay_s, cull=True
                )
                there[tried] = more["ok"]
            pick = _first_there(key, there)
            if len(pick):
                at = np.searchsorted(tried, pick)
                for name, value in geometry.items():
                    value[key[pick]] = more[name][at]
            chains["planes"][key[pick]] = other[pick]
            key, other = key[~geometry["ok"][key]], other[~geometry["ok"][key]]
        chains["orders"] = {"chain": key, "planes": other}
        chains["geometry"] = geometry
        chains["exists"] = geometry["ok"]
        if self.edge_paths:
            # Each is kept but where its bound leaves it out (_double_terms).
            chains["kept"] = np.ones(len(chosen), dtype=bool)
        else:
            length = geometry["r0"] + geometry["r1"] + geometry["r2"]
            chains["kept"] = self._kept(length, 2, self._floor(listener), geometry["r0"])
        margin = np.full(len(chosen), _TERMS_MARGIN)
        triples = None
        if prune:
            # Those that a path over three edges carrying their cut comes on (the
            # closure's, which it takes from here) keep more of their bound.
            triples = self._triples(listener, {"chains": chains}, max_delay_s)
            if triples is not None:
                margin[triples["double"]] *= _FEEDING_MARGIN
        there = np.flatnonzero(chains["exists"] & chains["kept"])
        if not all:
            own = {name: value[there] for name, value in chains["key"].items()}
            there = there[~self._recorded("double", own)]
        terms = []
        for begin in range(0, len(there), _CHUNK):
            rows = there[begin : begin + _CHUNK]
            chunk = {key: chains[key][rows] for key in ("edges", "planes")}
            chunk["geometry"] = _subset(geometry, rows)
            if prune:
                chunk["margin"] = margin[rows]
            part = self._double_terms(listener, chunk, singles)
            chains["kept"][rows[chunk.get("pruned", rows[:0])]] = False
            if part is not None:
                part["chain"] = rows[part.pop("rows")]
                terms.append(part)
        chains["terms"] = {
            key: np.concatenate([part[key] for part in terms])
            for key in (terms[0] if terms else ())
        }
        if terms:
            way = chains["terms"]
            r0 = geometry["r0"][way["chain"]]
            self._within_bound(way["waves"], way["chain"], way["distance"], 2, r0)
        groups = self._paths(listener, paths, max_delay_s)
        rows = np.concatenate([go["row"] for _, go in groups])  # in paths, by path
        keep = number >= 0
        out = {name: pairs[name][keep] for name in ("path", "at", "edges", "single", "tried")}
        out["row"] = np.where(out["path"] >= 0, rows[np.maximum(out["path"], 0)], -1)
        out["number"] = number[keep]
        out["chains"] = chains
        if prune:
            out["triples"] = triples
        return out

    def _double_pairs(
        self, listener, paths: EarlyReflections, max_delay_s, singles: dict | None
    ) -> dict | None:
        """The pairs of :meth:`_doubles` at ``listener``, with ``paths`` found there, up to
        ``max_delay_s`` and the paths over one edge ``singles``, before any is found:
        ``pairs`` (``path``, ``at``, ``edges``, ``single``, ``tried`` and ``planes`` of
        each, as :meth:`_doubles` has them), their ``keys``
        (:func:`~acoustic_spaces.engine.edge_paths.chain_keys`), ``chosen``, the first
        pair with each key, and ``number``, each pair's key
        (:func:`~acoustic_spaces.engine.edge_paths.once`); None where there are none.
        Made once for the listener, paths and delay last asked about
        (:meth:`_candidates_at`) and these ``singles``."""
        kept = self._candidates_at(listener, paths, max_delay_s)
        made = kept.get("double_pairs")
        if made is None or made[0] is not singles:
            made = (singles, None)
            kept["double_pairs"] = made
            groups = self._paths(listener, paths, max_delay_s)
            if not groups:
                return None
            parts, first = [], 0
            for k, go in groups:
                _, orders = self._orders(go["planes"])
                for order, rows in orders:
                    parts += self._event_pairs(go, k, rows, order, first, max_delay_s)
                first += len(go["fail"])
            for part in parts:
                part["single"] = np.full(len(part["path"]), -1, dtype=np.int64)
                part["tried"] = np.full(len(part["path"]), -1, dtype=np.int64)
            if singles is not None:
                over_one = singles["chains"]
                chain, planes = _own_ways(over_one)
                for part in self._on_own_way(
                    over_one["edge"][chain, None], planes, listener, max_delay_s
                ):
                    single = chain[part.pop("chain")]
                    part.update(
                        path=over_one["path"][single],
                        at=np.full((len(single), 2), -1, dtype=np.int64),
                        single=single,
                        tried=np.full(len(single), -1, dtype=np.int64),
                    )
                    parts.append(part)
            parts += self._on_tried_ways(listener, singles, max_delay_s)
            if not parts:
                return None
            width = max(part["planes"].shape[2] for part in parts)
            for part in parts:
                pad = width - part["planes"].shape[2]
                part["planes"] = np.pad(
                    part["planes"], ((0, 0), (0, 0), (0, pad)), constant_values=-1
                )
            pairs = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
            keys = edge_paths.chain_keys(self.model, self.edges, pairs["edges"], pairs["planes"])
            keys["ok"] &= np.all(keys["face_plane"] < 0, axis=1)
            chosen, number = edge_paths.once(keys)
            if not len(chosen):
                return None
            made = (singles, {"pairs": pairs, "keys": keys, "chosen": chosen, "number": number})
            kept["double_pairs"] = made
        return made[1]

    def _sought(self, listener, enumerated: dict, max_delay_s) -> tuple[np.ndarray, np.ndarray]:
        """``chosen`` and ``number`` of the pairs ``enumerated`` (:meth:`_double_pairs`) at
        ``listener`` up to ``max_delay_s``, less the keys whose cone (:meth:`_pair_cone`)
        misses the bottom of the floor's fade (the floor over FLOOR_FADE) in every band
        with :data:`_TERMS_MARGIN` times :data:`_FEEDING_MARGIN`: the bound
        :meth:`_double_terms` takes of the path of such a key, in whatever way it is
        found, misses it by the margin of one that a path over three edges comes on, so
        it is not evaluated. Such a key is not sought, so no path over three edges comes
        on its path either (:meth:`_triples` takes those found). Returns the first pair
        of each key left in (K',) and each pair's key numbered among those (-1 where it
        is left out or has none). With :data:`_CHECK_CONE`, :meth:`_check_cone` checks
        the cones."""
        pairs, chosen, number = (enumerated[name] for name in ("pairs", "chosen", "number"))
        chain_edges, planes = pairs["edges"][chosen], pairs["planes"][chosen]
        bottom = self._floor(listener) / (FLOOR_FADE * _TERMS_MARGIN * _FEEDING_MARGIN)
        kept = np.zeros(len(chosen), dtype=bool)
        cones = []
        for begin in range(0, len(chosen), _CHUNK):
            part = slice(begin, begin + _CHUNK)
            cone = self._pair_cone(listener, chain_edges[part], planes[part], max_delay_s)
            kept[part] = np.mean(cone**2, axis=-1).max(axis=-1, initial=0.0) >= bottom
            if _CHECK_CONE:
                cones.append(cone)
        if _CHECK_CONE:
            self._check_cone(listener, enumerated, kept, np.concatenate(cones), max_delay_s)
        renumbered = np.cumsum(kept) - 1
        own = np.maximum(number, 0)
        number = np.where((number >= 0) & kept[own], renumbered[own], -1)
        return chosen[kept], number

    def _pair_cone(self, listener, chain_edges, planes, max_delay_s) -> np.ndarray:
        """(K, B, M) the cone of each path over the edges ``chain_edges`` (K, 2) off
        ``planes`` (K, 3, m) at ``listener`` up to ``max_delay_s``: a bound, before it is
        sought, of the bound :meth:`_double_terms` takes of it (its ways' added) where
        :meth:`_pair_geometries` finds it, off these planes or in another way of writing
        it with the same images (:meth:`_other_ways`), its legs clear or not; 0 where it
        is not found, inf where the cone cannot tell.

        Where it is found the path touches the first edge's line and the second's,
        unfolded through the planes between, in the spans EdgeDiffraction._pair_spans
        gives, narrowed by the law of each edge's cone (EdgeDiffraction._pair_narrowed),
        give or take the tolerance its points move by to an end, and
        EdgeDiffraction._pair_open does not rule it out (0 where it does): its points lie
        on two segments, on the first line and on the second. So r0 is at least the
        source side's distance from the first segment, r2 the far point's from the
        second, r1 the segments' (:func:`_segments_distance`) and the tolerance (a path
        found has r1 over it), and R = r0 + r1 + r2 their sum and the source side's
        distance from the far point; each leg at most the largest at its segment's ends
        (a distance from a point is convex along a segment) and L = c ``max_delay_s``
        less the other two's least (0 where R's least is over L). sin1 = rho_s / r0 is at
        least rho_s over r0's most, sin2 = rho_12 / r1 at least the least distance of the
        first segment, mirrored on through the planes between, from the second edge's
        line over r1's most (both clipped to [1e-12, 1], as the head clips them). The
        second edge's point lies round the first in the arcs of the second segment there
        (:func:`_azimuths`), the first's round the second in those of the first segment
        mirrored on, the tolerance and round-off taken in (0 where either has none).

        EdgeDiffraction._pair_bound (with edge_paths) is |amplitude| times the spreading,
        |radiated| / sqrt(r0 r1 r2 R), times each edge's wedge prefactor 1 / (2 n sqrt(2
        pi k) sin) and the sum of its terms' bounds (term_bounds), each by the edge's
        share and a reflection's by its face's factor, times the loss along a face and
        1/2 on one. |radiated| is at most sqrt(w e^(-air R) / 4 pi), w the source's
        largest weight (:func:`_largest_weights`; for an array near it
        :func:`_largest_near_weights` at r0's least, as it falls with the distance), the
        faces keeping at most all of it; the reflection steps multiply it by phases of
        magnitude 1 where no plane on the way (by its geometric plane) holds a face with a
        factor of its own, whose ground factors may exceed 1 (inf where one does). A term's
        bound times the prefactor is at most |cot(e / 2n)| / (2 n sqrt(2 pi k)) over sin's
        least, e the least magnitude of its angle over the arcs
        (:func:`_least_term_angles`; |cot| falls with |e| up to n pi) where that is at
        least _ON_BOUNDARY; and anywhere at most n (sqrt(2 pi kL) + 2 kL _ON_BOUNDARY)
        times it, sqrt(G) / 2 (1 + _ON_BOUNDARY sqrt(2 k G / pi)) with kL = k sin^2 G, G1
        = r0 sqrt(1 + r0 (qa / r1 + (1 - qa) / (r1 + r2))) ((r1 + r2) / R)^(3/2) <= r0
        sqrt(1 + r0 / r1) and G2 = r2 sqrt(1 + r2 / rho_e) ((r0 + r1) / R)^(3/2) <= r2
        sqrt(1 + r2 / r1), as rho_e is at least r1; each times 1 + _BOUND_SLACK. A share
        is 1, but where the edge's point may lie within its fade's reach of a fading end
        (:func:`_fade_reach` of the legs r and r' on either side, at most FADE_REACH
        sqrt(pi min(r, r') / k_min) / max(sin's least, _FADE_MIN_SINE)), where it is at
        most 3/2 at a thin screen's end and at most along_edge_bounds' 1 + (w_a + w_b) /
        2 + (closed_a w_b + closed_b w_a) / 2 near one (its tails at most tail_bounds',
        1/2, its windows 1, its fades w 2 at most at a thin screen's end and 1 elsewhere).
        A face's factor is its reflection's magnitude where it has no factor of its own
        (its phase has magnitude 1); inf where either edge has a face with one. Where
        the path may run along a face of either edge (the arcs reach within the
        tolerance over the least distance of the other edge's segment of the face's
        plane), the head turns the faces' factors and a screen's sides, the path may go
        two ways and the loss along the face may exceed 1: inf. Inf too where a side may
        lie within the rays' reach of the incident wave's boundary, where |a| rho_end
        rho_edge / (rho_end + rho_edge) <= 2 offset needs |a| <= 2 offset (1 / rho_end +
        1 / rho_edge's least), a's least magnitude over the arcs being
        :func:`_least_incident_angle`'s; and where a value is not finite. 1e-4 more
        covers the round-off of the head's values against these, and the images of the
        path's other ways of writing it, which differ from these by round-off."""
        d, model, edges = self.d, self.model, self.edges
        e1, e2 = chain_edges[:, 0], chain_edges[:, 1]
        count = len(e1)
        out = np.zeros((count, *d.wavenumber.shape))
        tolerance = _TOLERANCE * d.size
        hearer = np.broadcast_to(np.asarray(listener, dtype=float), (count, 3))
        source_side = _mirrored(model, np.broadcast_to(d.source, (count, 3)), planes[:, 0])
        listener_side = _mirrored(model, hearer, planes[:, 2], back=True)
        between = planes[:, 1]
        start2 = _mirrored(model, edges.start[e2], between, back=True)
        d21 = _turned(model, edges.direction[e2], between, back=True)
        far = _mirrored(model, listener_side, between, back=True)
        d1 = edges.direction[e1]
        past_ends = d._goes_past(e1, d21), d._goes_past(e2, _turned(model, d1, between))
        spans = d._pair_spans(e1, e2, source_side, far, start2, d21, max_delay_s, past_ends)
        spans = d._pair_narrowed(e1, source_side, far, start2, d21, spans, max_delay_s)
        rows = np.flatnonzero(d._pair_open(e1, e2, start2, d21, between, spans))
        if not len(rows):
            return out
        e1, e2, d1, start2, d21, between = (a[rows] for a in (e1, e2, d1, start2, d21, between))
        source_side, listener_side, far = source_side[rows], listener_side[rows], far[rows]
        low1, high1, low2, high2 = (value[rows] for value in spans)
        ends1 = [edges.start[e1] + t[:, None] * d1 for t in (low1 - tolerance, high1 + tolerance)]
        ends2 = [start2 + t[:, None] * d21 for t in (low2 - tolerance, high2 + tolerance)]
        # The legs' least and most.
        longest = d.speed_of_sound * max_delay_s * (1.0 + 1e-9) + tolerance
        r0 = _segment_distance(source_side, *ends1)
        r2 = _segment_distance(far, *ends2)
        r1 = np.maximum(_segments_distance(*ends1, *ends2), tolerance)
        distance = np.maximum(np.linalg.norm(far - source_side, axis=1), r0 + r1 + r2)
        r0_most = np.maximum(*(np.linalg.norm(p - source_side, axis=1) for p in ends1))
        r2_most = np.maximum(*(np.linalg.norm(far - q, axis=1) for q in ends2))
        r1_most = np.max([np.linalg.norm(q - p, axis=1) for p in ends1 for q in ends2], axis=0)
        r0_most = np.minimum(r0_most, longest - r1 - r2)
        r1_most = np.minimum(r1_most, longest - r0 - r2)
        r2_most = np.minimum(r2_most, longest - r0 - r1)
        # The angles round each edge: the other edge's segment's arcs, and the side's own.
        _, rho_s, phi_s, _ = edges.frame(e1, source_side)
        _, rho_r, phi_r, _ = edges.frame(e2, listener_side)
        arcs1, least1 = _azimuths(edges, e1, *ends2, tolerance)
        arcs2, least2 = _azimuths(
            edges, e2, *(_mirrored(model, p, between) for p in ends1), tolerance
        )
        n1, n2 = edges.wedge[e1], edges.wedge[e2]
        with np.errstate(divide="ignore", invalid="ignore"):
            sin1 = np.clip(rho_s / r0_most, 1e-12, 1.0)
            sin2 = np.clip(least2 / r1_most, 1e-12, 1.0)
        unknown = np.zeros(len(rows), dtype=bool)
        for e, n, arcs, least, phi, rho in (
            (e1, n1, arcs1, least1, phi_s, rho_s),
            (e2, n2, arcs2, least2, phi_r, rho_r),
        ):
            with np.errstate(divide="ignore", invalid="ignore"):
                along = tolerance / least * (1.0 + 1e-9) + 1e-9
                reach = 2.0 * d.offset * (1.0 / rho + 1.0 / least) * (1.0 + 1e-9)
            low = np.where(np.isnan(arcs[:, :, 0]), np.inf, arcs[:, :, 0]).min(axis=1)
            high = np.where(np.isnan(arcs[:, :, 1]), -np.inf, arcs[:, :, 1]).max(axis=1)
            unknown |= (low <= along) | (high >= n * np.pi - along)
            unknown |= _least_incident_angle(arcs, phi) <= reach
            unknown |= model.factor_faces(edges.face[e].ravel()).reshape(-1, 2).any(axis=1)
        faces = np.flatnonzero(model.factor_faces(np.arange(len(model.face_plane))))
        geometric = model.geometric_plane
        holding = np.zeros(geometric.max() + 1, dtype=bool)
        holding[geometric[model.face_plane[faces]]] = True
        on_way = planes[rows].reshape(len(rows), -1)
        unknown |= np.any((on_way >= 0) & holding[geometric[np.maximum(on_way, 0)]], axis=1)
        # Each edge's share and the sum of its terms' bounds by it.
        k = d.wavenumber[None]  # (1, B, M)
        tail = 0.5 * (1.0 + _BOUND_SLACK) + 1e-9
        reflection = np.abs(edges.reflection)
        sums = []
        for e, n, arcs, phi, sin, low, high, legs, most in (
            (
                e1, n1, arcs1, phi_s, sin1, low1, high1,
                np.minimum(r0_most, r1_most + r2_most),
                r0_most * np.sqrt(1.0 + r0_most / r1),
            ),
            (
                e2, n2, arcs2, phi_r, sin2, low2, high2,
                np.minimum(r0_most + r1_most, r2_most),
                r2_most * np.sqrt(1.0 + r2_most / r1),
            ),
        ):  # fmt: skip
            fades, closed = d.fades[e] > 0.0, d.closed[e]
            with np.errstate(invalid="ignore"):
                reach = FADE_REACH * np.sqrt(np.pi * legs / d.k_min) * (1.0 + 1e-9)
                reach /= np.maximum(sin, _FADE_MIN_SINE)
            near = fades[:, 0] & (low - tolerance < reach)
            near |= fades[:, 1] & (edges.length[e] - high - tolerance < reach)
            w = np.where(d.two_fade[e], 2.0, 1.0) * fades
            on = 1.0 + tail * (w[:, 0] + w[:, 1] + closed[:, 0] * w[:, 1] + closed[:, 1] * w[:, 0])
            share = np.where(near, np.maximum(1.5, on), 1.0)
            least = _least_term_angles(n, arcs, phi)  # (K, 4)
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                cot = np.abs(1.0 / np.tan(least / (2.0 * n[:, None])))
                cot = np.where(least >= _ON_BOUNDARY, cot, np.inf)[:, :, None, None]
                terms = cot / (2.0 * n[:, None, None, None] * sin[:, None, None, None])
                terms = terms / np.sqrt(2.0 * np.pi * k)[:, None]
                cap = np.sqrt(most)[:, None, None] / 2.0
                cap = cap * (1.0 + _ON_BOUNDARY * np.sqrt(2.0 * k * most[:, None, None] / np.pi))
                terms = np.minimum(terms, cap[:, None]) * (1.0 + _BOUND_SLACK)
            factor = reflection[e][..., None]  # (K, 2, B, 1)
            reflected = terms[:, 2] * factor[:, 1] + terms[:, 3] * factor[:, 0]
            sums.append(share[:, None, None] * (terms[:, 0] + terms[:, 1] + reflected))
        near_field = getattr(d.directivity, "near", None)
        if near_field is None:
            weights = _largest_weights(d.directivity, len(d.air))[None]
        else:
            weights = _largest_near_weights(near_field, len(d.air), r0)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            radiated = np.sqrt(weights * np.exp(-np.outer(distance, d.air)) / (4.0 * np.pi))
            common = radiated / np.sqrt(r0 * r1 * r2 * distance)[:, None]
            bound = common[:, :, None] * sums[0] * sums[1] * (1.0 + 1e-4)
        unknown |= ~np.isfinite(bound).all(axis=(1, 2))
        bound[unknown] = np.inf
        none = np.isnan(arcs1[:, :, 0]).all(axis=1) | np.isnan(arcs2[:, :, 0]).all(axis=1)
        bound[none | (distance > longest)] = 0.0
        out[rows] = bound
        return out

    def _found_bounds(self, listener, chain_edges, planes, geometry) -> np.ndarray:
        """(K, B, M) the bound :meth:`_double_terms` takes of each of the paths over the
        edges ``chain_edges`` (K, 2) off ``planes`` (K, 3, m) at ``listener`` that its
        ``geometry`` (:meth:`_pair_geometries`) finds, its ways' added, its legs clear or
        not; 0 for the others."""
        d, edges = self.d, self.edges
        out = np.zeros((len(chain_edges), *d.wavenumber.shape))
        found = np.flatnonzero(geometry["found"])
        for begin in range(0, len(found), _CHUNK):
            rows = found[begin : begin + _CHUNK]
            part = _subset(geometry, rows)
            part["ok"] = np.ones(len(rows), dtype=bool)
            source_side, listener_side = part["source_side"], part["listener_side"]
            reflected, faces = part["reflected"], part["faces"]
            before = planes[rows, 0, 0] >= 0
            _, rho_s, phi_s, _ = edges.frame(chain_edges[rows, 0], source_side)
            _, rho_r, phi_r, _ = edges.frame(chain_edges[rows, 1], listener_side)

            def radiated(ways, p1, r0, distance, before=before, reflected=reflected, faces=faces):
                # As _double_terms has it.
                first = np.where(before[ways, None], reflected[ways, 0, 0], p1)
                amplitude = d._radiated(first, r0, distance)
                d._faces_kept(amplitude, faces[ways].reshape(len(ways), -1))
                return amplitude

            head = d._pair_head(
                part, source_side, listener_side, rho_s, phi_s, rho_r, phi_r, radiated
            )
            if head is None:
                continue
            ways = head["rows"]
            _, steps = self._reflection_steps(
                faces[ways],
                reflected[ways],
                part["p1"][ways],
                part["p2"][ways],
                listener,
                head["distance"],
            )
            bound = d._pair_bound(head) * self._steps_size(steps, len(ways))
            np.add.at(out, rows[ways], bound)
        return out

    def _check_cone(self, listener, enumerated: dict, kept, cone, max_delay_s) -> dict:
        """The check :data:`_CHECK_CONE` asks for, of the keys of the pairs ``enumerated``
        (:meth:`_double_pairs`) at ``listener`` up to ``max_delay_s``, ``kept`` (K,) those
        left in, with their cones ``cone`` (K, B, M; :meth:`_pair_cone`): each key's path
        is sought off its first pair's planes and in every other way of writing it
        (:meth:`_other_ways`), and where it is found the bound :meth:`_double_terms` takes
        of it (:meth:`_found_bounds`) may not exceed its cone in any band, nor, for one
        left out, reach the bottom of the floor's fade with :data:`_TERMS_MARGIN` times
        :data:`_FEEDING_MARGIN`; AssertionError where it does. Returns the counts: the
        keys, those left out, those found (in some way) and those left out that are, the
        worst ratio of a bound to its cone and the most energy a bound of one left out
        allows over the floor."""
        pairs, chosen, number = (enumerated[name] for name in ("pairs", "chosen", "number"))
        chain_edges, planes = pairs["edges"][chosen], pairs["planes"][chosen]
        geometry = self._pair_geometries(chain_edges, planes, listener, max_delay_s)
        found = geometry["found"].copy()
        bound = self._found_bounds(listener, chain_edges, planes, geometry)
        every = np.ones(len(chosen), dtype=bool)
        key, other = self._other_ways(pairs["planes"], number, chosen, every)
        if len(key):
            more = self._pair_geometries(chain_edges[key], other, listener, max_delay_s)
            found[key[more["found"]]] = True
            ways = self._found_bounds(listener, chain_edges[key], other, more)
            np.maximum.at(bound, key, ways)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where((bound > 0.0) & (cone < np.inf), bound / cone, 0.0)
        worst = float(np.where(np.isnan(ratio), np.inf, ratio).max(initial=0.0))
        assert worst <= 1.0, f"a path over two edges has {worst:.6g} times its cone"
        energy = np.mean(bound**2, axis=-1).max(axis=-1, initial=0.0) / self._floor(listener)
        most = float(energy[~kept].max(initial=0.0))
        assert most < 1.0 / (FLOOR_FADE * _TERMS_MARGIN * _FEEDING_MARGIN), (
            f"a path over two edges left out by its cone has {most:.6g} of the floor"
        )
        return {
            "keys": len(chosen),
            "left": int((~kept).sum()),
            "found": int(found.sum()),
            "found_left": int((found & ~kept).sum()),
            "worst": worst,
            "most": most,
        }

    def _pair_geometries(
        self, chain_edges, planes, listener, max_delay_s, cull: bool = False
    ) -> dict:
        """What :meth:`~acoustic_spaces.engine.diffraction.EdgeDiffraction._pair_geometry`
        gives for the paths over the edges ``chain_edges`` (K, 2) off ``planes`` (K, 3,
        m), K >= 1, in blocks of :data:`_CHUNK` (with ``cull``, as it culls)."""
        d = self.d
        parts = [
            d._pair_geometry(
                chain_edges[begin : begin + _CHUNK, 0],
                chain_edges[begin : begin + _CHUNK, 1],
                d.source,
                listener,
                max_delay_s,
                planes[begin : begin + _CHUNK],
                cull=cull,
            )
            for begin in range(0, len(chain_edges), _CHUNK)
        ]
        return {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}

    def _other_ways(self, pairs_planes, number, chosen, absent) -> tuple[np.ndarray, np.ndarray]:
        """The other ways of writing the paths over edges whose keys (numbered as
        :func:`~acoustic_spaces.engine.edge_paths.once` numbers them, with the first
        pair of each ``chosen`` (K,)) are ``absent`` (K,): the planes (``pairs_planes``
        (N, n + 1, m)) of the other pairs with each such key (``number`` (N,), each
        pair's), and each other order of the reflections of these and of the first
        pair that gives the same images
        (:func:`~acoustic_spaces.engine.edge_paths.other_orders`), each once, none the
        first pair's own: ``chain`` (V,), the key of each, rising (the other pairs
        first, in their order), and ``planes`` (V, n + 1, m)."""
        keys = np.flatnonzero(absent)
        if not len(keys):
            return keys, pairs_planes[:0]
        rows = np.flatnonzero(number >= 0)
        rows = rows[absent[number[rows]]]
        rows = np.concatenate([chosen[keys], rows[rows != chosen[number[rows]]]])
        chain, base = _once_each(number[rows], pairs_planes[rows])
        index, other = edge_paths.other_orders(self.model, base)
        chain, planes = _once_each(
            np.concatenate([chain, chain[index]]), np.concatenate([base, other])
        )
        # The first of each key is its first pair's.
        chain, planes = chain[len(keys) :], planes[len(keys) :]
        order = np.argsort(chain, kind="stable")
        return chain[order], planes[order]

    def _ways_sought(self, chains, geometry, key, other, listener, max_delay_s) -> np.ndarray:
        """The rows of the other ways ``other`` (V, 3, m) of the paths over two edges
        ``key`` (V,) of ``chains`` (of :meth:`_doubles`, with their ``geometry``) that
        are sought, rising. A way that mirrors every point as the path's first way does,
        bit for bit (:func:`_same_images`), has the same images, lines and points
        (EdgeDiffraction._pair_geometry, each row solved for on its own) and differs only
        in its legs, which reflect in another order: where the first way is not found
        (before its legs are tested) neither is it, and it is not sought. Without
        edge_paths (no ``found``) all are."""
        found = geometry.get("found")
        if found is None:
            return np.arange(len(key))
        skip = ~found[key] & _same_images(self.model, chains["planes"][key], other)
        if diffraction._CHECK_CULLS and skip.any():
            rows = np.flatnonzero(skip)
            every = self._pair_geometries(
                chains["edges"][key[rows]], other[rows], listener, max_delay_s
            )
            assert not every["found"].any(), "a way not sought is found"
        return np.flatnonzero(~skip)

    def _on_tried_ways(self, listener, singles: dict | None, max_delay_s) -> list[dict]:
        """The pairs on the ways of the paths over one edge the edge diffraction tries at
        ``listener`` (its own enumeration: EdgeDiffraction.chains' "tried" from its last
        apply; with edge_paths also those reflecting before the edge and after it, whatever
        both_sides is), there or not, those in the model class (their planes of an order
        the early stage follows, EdgeDiffraction._followed), each key once and none
        ``singles`` has (whose own ways :meth:`_doubles` takes): over its edge and another
        on one of its legs or at its reflection (:meth:`_on_own_way`), as :meth:`_doubles`
        takes them, with ``tried`` (the row of the path among those), ``path``, ``at``
        and ``single`` -1."""
        d = self.d
        chains = d.chains or {}
        tried = chains.get("tried")
        if tried is None or not len(tried["edge"]):
            return []
        edge, planes = tried["edge"][:, None], tried["planes"]
        keys = edge_paths.chain_keys(self.model, self.edges, edge, planes)
        keys["ok"] &= np.all(keys["face_plane"] < 0, axis=1)
        keys["ok"] &= d._followed(planes.reshape(len(planes), -1))
        rows, _ = edge_paths.once(keys)
        if singles is not None and len(rows):
            chains = singles["chains"]
            among = dict(chains["key"], ok=np.ones(len(chains["edge"]), dtype=bool))
            have = edge_paths.find({name: value[rows] for name, value in keys.items()}, among)
            rows = rows[have < 0]
        if not len(rows):
            return []
        out = []
        ways = self._on_own_way(edge[rows], planes[rows], listener, max_delay_s)
        for part in ways:
            which = rows[part.pop("chain")]
            none = np.full(len(which), -1, dtype=np.int64)
            at = np.full((len(which), 2), -1, dtype=np.int64)
            part.update(path=none, at=at, single=none.copy(), tried=which)
            out.append(part)
        return out

    def _event_pairs(self, go: dict, k: int, rows, order: tuple, first: int, max_delay_s):
        """The pairs of edges the paths ``rows`` of ``go`` (of order ``k``), with their
        reflections in ``order``, may go over at two of their events, a later one after
        an earlier one or one leg twice (:meth:`_doubles`): one dict for each two
        events with ``path`` (``first`` + the path's row), ``at`` (N, 2: the events, as
        :meth:`_ordered` numbers them), ``edges`` (N, 2) and ``planes`` (N, 3, m: those
        of the path before the first event, between the two and after the second).

        At a leg the edges are any, at a reflection those of its plane. A pair is kept
        where the source side (the source's image in the planes before the first event)
        lies in the first edge's open side and the listener side (the listener's image in
        those after the second) in the second's, off their lines, and where its path can
        arrive by ``max_delay_s``: it is at least as long as the shortest way over the
        first edge's line from the source side to the listener side mirrored back through
        the planes between, and as that over the second edge's line from the source side
        mirrored on through them to the listener side (:func:`_arrives`). Two edges with
        no plane between them are two different edges, each with part of the other in
        its open side (EdgeDiffraction._edge_pairs)."""
        model, edges, speed = self.model, self.edges, self.d.speed_of_sound
        planes = go["planes"][rows][:, list(order)]
        source, listener = go["points"][rows, 0], go["points"][rows, k + 1]
        n, width = len(rows), max(k, 1)
        # The source's image in the planes before each leg, the listener's in those after.
        sources = [source]
        for j in range(k):
            sources.append(model.mirror(sources[-1], planes[:, j]))
        listeners = [listener]
        for j in range(k, 0, -1):
            listeners.insert(0, model.mirror(listeners[0], planes[:, j - 1]))
        # Along the way leg j is at place 2j and reflection j at 2j - 1; each keeps its
        # number in the path (_ordered).
        number = [
            place if place % 2 == 0 else 2 * order[place // 2] + 1 for place in range(2 * k + 1)
        ]
        mutual = self.d._edge_pairs()
        mutual = mutual[:, 0] * len(edges) + mutual[:, 1]
        out = []
        for a in range(2 * k + 1):
            for b in range(a, 2 * k + 1):
                if a == b and a % 2:
                    continue
                between = planes[:, (a + 1) // 2 : b // 2]
                source_side, listener_side = sources[a // 2], listeners[(b + 1) // 2]
                if b % 2 == 0:
                    far = listeners[(a + 1) // 2]
                else:
                    far = _mirrored(model, listener_side, between, back=True)
                if a % 2 == 0:
                    near = sources[b // 2]
                else:
                    near = _mirrored(model, source_side, between)
                row1, edge1 = self._edges_at(planes, a)
                keep = _in_open_side(edges, edge1, source_side[row1], self.tolerance)
                keep &= _arrives(edges, edge1, source_side[row1], far[row1], speed, max_delay_s)
                row1, edge1 = row1[keep], edge1[keep]
                row2, edge2 = self._edges_at(planes, b)
                keep = _in_open_side(edges, edge2, listener_side[row2], self.tolerance)
                keep &= _arrives(edges, edge2, near[row2], listener_side[row2], speed, max_delay_s)
                row2, edge2 = row2[keep], edge2[keep]
                one, two = _each_with_each(row1, row2, n)
                if not len(one):
                    continue
                row, e1, e2 = row1[one], edge1[one], edge2[two]
                if between.shape[1] == 0:
                    keep = np.isin(e1 * len(edges) + e2, mutual)
                    row, e1, e2 = row[keep], e1[keep], e2[keep]
                if not len(row):
                    continue
                runs = np.full((len(row), 3, width), -1, dtype=np.int64)
                for run, part in enumerate(
                    (planes[:, : a // 2], between, planes[:, (b + 1) // 2 :])
                ):
                    runs[:, run, : part.shape[1]] = part[row]
                out.append(
                    {
                        "path": first + rows[row],
                        "at": np.tile([number[a], number[b]], (len(row), 1)),
                        "edges": np.column_stack([e1, e2]),
                        "planes": runs,
                    }
                )
        return out

    def _edges_at(self, planes: np.ndarray, place: int) -> tuple[np.ndarray, np.ndarray]:
        """(path, edge) pairs of the paths off ``planes`` (n, k) and the edges at their
        event at ``place`` along the way (leg j at 2j, reflection j at 2j - 1): at a leg
        every edge, at a reflection those of its plane."""
        n = len(planes)
        if place % 2 == 0:
            count = len(self.edges)
            return np.repeat(np.arange(n), count), np.tile(np.arange(count), n)
        return self._of_planes(planes[:, place // 2])

    def _on_own_way(
        self, chain_edges, chain_planes, listener, max_delay_s, places: bool = False, select=None
    ) -> list[dict]:
        """The paths over one edge more than the paths over the edges ``chain_edges``
        (K, n) in turn off ``chain_planes`` (K, n + 1, m: each run from the source on,
        padded with -1), whether those are there or not: over a further edge on one of
        their own legs or at one of their own reflections, as a candidate path goes over
        an edge at one of its events (:meth:`_pairs`): on a leg any edge but those of the
        planes the leg reflects off at its ends (:meth:`_off_ends`), at a reflection
        those of its plane (:meth:`_of_planes`), whose face takes the reflection's place.
        A further edge is kept where the source
        mirrored in the planes before it and the listener mirrored back in those after
        it lie in its open side, off its line, where it comes first and where it comes
        last; where a path over it can arrive by ``max_delay_s`` (:func:`_arrives`, the
        shortest way over its line between the two, which the path over all the edges
        is never shorter than); and, where no plane lies between it and the edge before
        or after it, where the two are a pair each with part of the other in its open
        side (EdgeDiffraction._edge_pairs). Returns one dict for each place along the
        way and block of paths: ``chain`` (the path it comes from), ``edges`` (N, n + 1)
        and ``planes`` (N, n + 2, m); with ``places`` also where the further edge stands
        on the path it comes from: ``run`` (N,), the run of that path it is in (its
        place among the edges of the new one), ``own`` (N, m), that run's planes, and
        ``low`` and ``cut`` (N,), how many of them come before it and from which on they
        come after it (``cut`` = ``low`` + 1 where it takes a reflection's place). With
        ``select``, a function of such a dict giving (N,) which of its paths to keep, only
        those are kept, block by block, in their order."""
        model, edges, speed = self.model, self.edges, self.d.speed_of_sound
        chain_edges = np.asarray(chain_edges, dtype=np.int64)
        planes = np.asarray(chain_planes, dtype=np.int64)
        count, n = chain_edges.shape
        m = planes.shape[2]
        sizes = np.sum(planes >= 0, axis=2)  # (K, n + 1)
        geometric = self._geometric(planes)
        # Along the way, place j after the first j entries of the runs one after the
        # other: the source mirrored in the planes before it, the listener mirrored
        # back in those from it on.
        flat = planes.reshape(count, -1)
        sources = [np.array(np.broadcast_to(self.d.source, (count, 3)), dtype=float)]
        for j in range(flat.shape[1]):
            sources.append(_mirrored(model, sources[-1], flat[:, j : j + 1]))
        listeners = [np.array(np.broadcast_to(listener, (count, 3)), dtype=float)]
        for j in reversed(range(flat.shape[1])):
            listeners.insert(0, _mirrored(model, listeners[0], flat[:, j : j + 1]))
        mutual = np.zeros((len(edges), len(edges)), dtype=bool)
        pairs = self.d._edge_pairs()
        mutual[pairs[:, 0], pairs[:, 1]] = True
        block = max(1, _BLOCK // max(len(edges), 1))
        out = []
        for run in range(n + 1):
            # Leg q of the run (after its first q planes), then its reflection q (off its
            # q-th plane): the run's first `low` planes come before the further edge and
            # those after its q-th after it.
            places = [(q, True) for q in range(m + 1)] + [(q, False) for q in range(1, m + 1)]
            for q, leg in places:
                low = q if leg else q - 1
                rows = np.flatnonzero(sizes[:, run] >= q)
                for begin in range(0, len(rows), block):
                    part = rows[begin : begin + block]
                    if leg:
                        # The planes at the leg's ends, as _pairs takes them.
                        ends = np.full((len(part), 2), -1, dtype=np.int64)
                        for i, end in enumerate((q - 1, q)):
                            if 0 <= end < m:
                                ends[:, i] = geometric[part, run, end]
                        index, edge = self._off_ends(ends)
                        row = part[index]
                    else:
                        index, edge = self._of_planes(planes[part, run, q - 1])
                        row = part[index]
                    # Each test of each pair on its own, the cheaper first and each
                    # next one only for the pairs the ones before keep.
                    keep = np.ones(len(row), dtype=bool)
                    if run > 0 and low == 0:
                        keep &= mutual[chain_edges[row, run - 1], edge]
                    if run < n:
                        last = q == sizes[row, run]
                        keep &= ~last | mutual[edge, chain_edges[row, run]]
                    row, edge = row[keep], edge[keep]
                    if run == 0:
                        before = sources[run * m + low][row]
                        keep = _in_open_side(edges, edge, before, self.tolerance)
                        row, edge = row[keep], edge[keep]
                    if run == n:
                        after = listeners[run * m + q][row]
                        keep = _in_open_side(edges, edge, after, self.tolerance)
                        row, edge = row[keep], edge[keep]
                    before, after = sources[run * m + low][row], listeners[run * m + q][row]
                    keep = _arrives(edges, edge, before, after, speed, max_delay_s)
                    row, edge = row[keep], edge[keep]
                    if not len(row):
                        continue
                    runs = np.full((len(row), n + 2, m), -1, dtype=np.int64)
                    runs[:, :run] = planes[row, :run]
                    runs[:, run, :low] = planes[row, run, :low]
                    runs[:, run + 1, : m - q] = planes[row, run, q:]
                    runs[:, run + 2 :] = planes[row, run + 1 :]
                    part = {
                        "chain": row,
                        "edges": np.column_stack(
                            [chain_edges[row, :run], edge, chain_edges[row, run:]]
                        ),
                        "planes": runs,
                    }
                    if places:
                        part["run"] = np.full(len(row), run, dtype=np.int64)
                        part["own"] = planes[row, run]
                        part["low"] = np.full(len(row), low, dtype=np.int64)
                        part["cut"] = np.full(len(row), q, dtype=np.int64)
                    if select is not None:
                        chosen = np.flatnonzero(select(part))
                        if not len(chosen):
                            continue
                        part = {key: value[chosen] for key, value in part.items()}
                    out.append(part)
        return out

    def _triples(self, listener, doubles: dict | None, max_delay_s) -> dict | None:
        """The paths over three edges that carry the cut of a path over two edges of
        ``doubles`` (from :meth:`_doubles`), there or not, by a third edge: over its two
        edges and a third on one of its own legs or at one of its own reflections
        (:meth:`_on_own_way`; of one that is not there, in each order of its reflections
        tried, its ``orders``) that lies across its way near the boundary where it cuts
        it (:meth:`_carries`), each key once
        (:func:`~acoustic_spaces.engine.edge_paths.chain_keys`; none with a plane of an
        edge's faces next to that edge), found but not evaluated; None where there are
        none. Whether a way carries a cut depends on its own geometry alone (its three
        edges, the planes it reflects off, the source and the listener; none of its legs
        is tested), so a key comes or goes only where one of its own edges or planes
        moves.

        Returns, for each such way with a key: ``double`` (the path over two edges among
        the chains of ``doubles`` whose way it is on), ``edges`` (N, 3) and ``number``
        (the key's); and ``chains``, the first such way of each key: ``double``,
        ``edges``, ``planes`` (K, 4, m) and ``key`` (its edges, planes and tau)."""
        if doubles is None:
            return None
        over_two = doubles["chains"]
        chain, planes = _own_ways(over_two)

        def carriers(part):
            # Only the ways that carry a cut, block by block: a key is kept where one of
            # the ways that give it carries one, and the first such way names it.
            return self._carries(listener, over_two, dict(part, chain=chain[part["chain"]]))

        parts = self._on_own_way(
            over_two["edges"][chain], planes, listener, max_delay_s, places=True, select=carriers
        )
        if not parts:
            return None
        # The ways one field at a time, each part's field let go once it is joined.
        pairs = {
            key: np.concatenate([part.pop(key) for part in parts])
            for key in ("chain", "edges", "planes")
        }
        del parts
        pairs["chain"] = chain[pairs["chain"]]
        keys = edge_paths.chain_keys(self.model, self.edges, pairs["edges"], pairs["planes"])
        keys["ok"] &= np.all(keys["face_plane"] < 0, axis=1)
        chosen, number = edge_paths.once(keys)
        if not len(chosen):
            return None
        keep = number >= 0
        chains = {"double": pairs["chain"][chosen]}
        chains.update({key: pairs[key][chosen] for key in ("edges", "planes")})
        chains["key"] = {name: keys[name][chosen] for name in ("edges", "planes", "tau")}
        return {
            "double": pairs["chain"][keep],
            "edges": pairs["edges"][keep],
            "number": number[keep],
            "chains": chains,
        }

    def _carries(self, listener, over_two: dict, pairs: dict) -> np.ndarray:
        """(N,) whether each way of :meth:`_triples` (``pairs``, from :meth:`_on_own_way`
        with ``places``, on the paths over two edges ``over_two``) carries a cut: whether
        its further edge x lies across the way of the path over two edges D it comes on,
        near the boundary where x cuts that way (a leg, at x's incident wave's boundary)
        or ends it (a reflection off a face of x, at that face's reflection's boundary).
        It is a property of D's own geometry and x alone: D found (on its edges, within
        the reach of their fades, by the delay, each edge in the other's open side; its
        legs not tested, so no other edge's boundary changes it), with A, D's point
        before x (the source or D's point on its edge before, mirrored on through D's
        planes in that run before x) and B, D's point after x (mirrored back through
        those after x, after the face's plane for a reflection):

        - A and B in x's open side, off its line, and not both in the plane of one of
          x's faces (x in line with D's way: always on its boundary, never crossing it);
        - Q, where the shortest way from A over x's line to B touches it, on x or past a
          fading end within its fade's reach;
        - x's wave c (the incident wave for a leg; for a reflection the reflection off
          x's face in the reflection's plane, or, where both of x's faces lie in that
          plane (a thin plate), off the face on A's side) within 90 degrees of its
          boundary seen from B (|angle_c| < pi / 2: B across x from A, not behind it);
          and
        - |F(X_c)| < :data:`_CARRIER_NEAR` at the lowest wave number, with X_c from
          kl = k a b / (a + b) sin^2 beta as :meth:`_closure_wave` takes it."""
        d, model, edges = self.d, self.model, self.edges
        tolerance = self.tolerance
        count = len(pairs["chain"])
        out = np.zeros(count, dtype=bool)
        geometry = over_two["geometry"]
        lower = pairs["chain"]
        rows = np.flatnonzero(geometry["found"][lower])
        if not len(rows):
            return out
        x = pairs["edges"][rows, pairs["run"][rows]]
        run, own = pairs["run"][rows], pairs["own"][rows]
        low, cut = pairs["low"][rows], pairs["cut"][rows]
        g = lower[rows]
        source = np.broadcast_to(np.asarray(d.source, dtype=float), (len(rows), 3))
        hearer = np.broadcast_to(np.asarray(listener, dtype=float), (len(rows), 3))
        p1, p2 = geometry["p1"][g], geometry["p2"][g]
        start = np.where((run == 0)[:, None], source, np.where((run == 1)[:, None], p1, p2))
        end = np.where((run == 0)[:, None], p1, np.where((run == 1)[:, None], p2, hearer))
        place = np.arange(own.shape[1])[None, :]
        a_point = _mirrored(model, start, np.where(place < low[:, None], own, -1))
        b_point = _mirrored(model, end, np.where(place >= cut[:, None], own, -1), back=True)
        t_a, rho_a, phi_a, in_a = edges.frame(x, a_point)
        t_b, rho_b, phi_b, in_b = edges.frame(x, b_point)
        keep = in_a & in_b & (rho_a > tolerance) & (rho_b > tolerance)
        keep &= ~_in_line_with(model, edges, x, a_point, b_point, tolerance)
        # The wave whose boundary x carries: the incident wave on a leg, at a reflection
        # the reflection off the face of x in its plane.
        wave = np.zeros(len(rows), dtype=np.int64)
        n = edges.wedge[x]
        at = np.flatnonzero(cut > low)
        if len(at):
            replaced = self._geometric(own[at, low[at]][:, None])[:, 0]
            first = self._geometric(edges.plane[x[at], 0][:, None])[:, 0]
            wave[at] = np.where(first == replaced, 1, 2)
            # Both faces in one plane (a thin plate): the face on A's side reflects.
            second = self._geometric(edges.plane[x[at], 1][:, None])[:, 0]
            side = np.where(phi_a[at] < 0.5 * n[at] * np.pi, 1, 2)
            wave[at] = np.where(first == second, side, wave[at])
        t_q = t_a + (t_b - t_a) * rho_a / np.maximum(rho_a + rho_b, 1e-300)
        q = edges.start[x] + t_q[:, None] * edges.direction[x]
        a = np.linalg.norm(a_point - q, axis=1)
        b = np.linalg.norm(b_point - q, axis=1)
        sin_beta = np.clip(rho_a / np.maximum(a, 1e-300), 1e-12, 1.0)
        length, fades = edges.length[x], d.fades[x]
        reach = _fade_reach(a, b, sin_beta, d.k_min)
        lowest = np.where(fades[:, 0] > 0.0, -reach, -tolerance)
        highest = length + np.where(fades[:, 1] > 0.0, reach, tolerance)
        keep &= (t_q >= lowest) & (t_q <= highest)
        angle = boundary_angles(n, phi_b, phi_a)  # (R, 3)
        own_angle = angle[np.arange(len(rows)), wave]
        keep &= np.abs(own_angle) < 0.5 * np.pi
        kl = d.k_min * (a * b / np.maximum(a + b, 1e-300) * sin_beta**2)
        near = _share(kl[:, None, None], angle)[np.arange(len(rows)), wave, 0, 0]
        keep &= near < _CARRIER_NEAR
        out[rows] = keep
        return out

    def _closure(self, listener, singles: dict | None, doubles: dict | None, max_delay_s):
        """The closure of the paths over two edges: for each path over three edges that
        carries the cut of one of them (:meth:`_triples`), the sum over its edges x of w_x
        D(\\x) T_x, where D(\\x) is the path over the other two (its lower path), T_x the terms
        of x's wedge coefficient for the wave from D(\\x)'s point (or image) before x to
        the one after it, relative to D(\\x)'s straight way between the two, and w_x how
        near the other edges' boundaries the path is: w_x = prod_{y != x} n_y / sum_z
        prod_{y != z} n_y over the edges z that take weight (below), n_y = min |F(X)| over
        y's three waves, at least :data:`_CLOSURE_FLOOR`. An edge that takes no weight has
        w 0, is left out of the sum and counts n = 1 in the others' products, so the
        weights of the edges that take some add to 1: one that alone takes weight has w 1,
        whatever its n. Where x cuts D(\\x), the path over three edges takes its
        place, so that the paths together change smoothly where a path over two edges
        stops at a third.

        Each wave of x multiplies its own lower path: the incident wave D(\\x) itself,
        taken through x (its leg there passes the faces of x's planes, by place), and the
        reflection off each face of x the path over the same edges that reflects off
        that face's plane where x stands, D_c(\\x), taken past the face as well: there it
        reflects where its way meets the face's plane, on a face or past x's line within
        x's ends (:meth:`_beyond_face`). Each is taken in its own geometry
        (:meth:`_closure_column`) with its terms (:meth:`_double_terms`), where it is
        there and its bound reaches the floor (:meth:`_kept`, as over three edges), and
        the bound of its terms, times the most the paths over three edges take of it,
        the bottom of the floor's fade (:meth:`_closure_terms`). An
        edge x takes no weight where its lower path has the same edge twice in a row, or
        a plane of an edge's faces next to that edge, or where none of its waves' lower
        paths is found (on their edges, in their open sides, by ``max_delay_s``; their
        legs not tested) with the points before and after x in x's open side, or where x
        lies in line with its lower path (the points before and after it both in the
        plane of one of x's faces, :func:`_in_line_with`); a wave
        whose own lower path is not found takes n from the incident wave's (or a
        reflection's) lower path, and one whose lower path has such a plane gives
        nothing.

        Returns the rows and pieces of :meth:`_chain_terms` (:meth:`_closure_rows`), or
        None for none."""
        d, model, edges = self.d, self.model, self.edges
        if doubles is not None and "triples" in doubles:
            triples = doubles["triples"]
        else:
            triples = self._triples(listener, doubles, max_delay_s)
        if triples is None:
            return None
        chains = triples["chains"]
        three, planes = chains["edges"], chains["planes"]  # (K, 3), (K, 4, m)
        count = len(three)
        places = _in_places(model, edges.plane)  # (E, k): each edge's planes by place
        floor = self._floor(listener)
        # The paths in blocks of _CLOSURE_BLOCK, their rows in the order one block gives
        # them: by edge and wave, then by path.
        blocks = {}
        for begin in range(0, count, _CLOSURE_BLOCK):
            block = slice(begin, begin + _CLOSURE_BLOCK)
            for place, part in self._closure_block(
                listener,
                singles,
                max_delay_s,
                three[block],
                planes[block],
                {name: value[block] for name, value in chains["key"].items()},
                places,
                floor,
            ):
                blocks.setdefault(place, []).append(part)
        parts = [part for place in sorted(blocks) for part in blocks[place]]
        if not parts:
            return None
        offset = np.cumsum([0] + [len(part["edge"]) for part in parts])
        out = {}
        for key in ("edge", "order", "distance", "energy", "spectrum"):
            if key != "spectrum" or d.coherent:
                out[key] = np.concatenate([part[key] for part in parts])
        for key in ("points", "faces", "cosines"):
            out[key] = [value for part in parts for value in part[key]]
        out["pieces"] = [
            dict(piece, rows=piece["rows"] + start)
            for part, start in zip(parts, offset[:-1], strict=True)
            for piece in part["pieces"]
        ]
        return out

    def _closure_block(self, listener, singles, max_delay_s, three, planes, keys, places, floor):
        """The rows of :meth:`_closure` of the paths over three edges ``three`` (K, 3) off
        ``planes`` (K, 4, m), with the keys ``keys`` (their ``edges``, ``planes`` and
        ``tau``, as :func:`~acoustic_spaces.engine.edge_paths.chain_keys` gives them): a
        list of ((i, c), rows of :meth:`_closure_rows`) for each edge i of the paths and
        wave c of it that gives some."""
        bands = self.d.wavenumber.shape
        count = len(three)
        # Each edge x of each path (i) and each wave of x (c: incident, off face 0, off
        # face n) on its own lower paths, each distinct lower path keyed and its way
        # found once.
        lower, distinct = self._closure_keys(
            [p for i in range(3) for p in self._closure_lower(three, planes, i)]
        )
        ways, which = self._closure_ways(listener, max_delay_s, lower, distinct)
        columns = [
            [
                None
                if lower[3 * i + c] is None
                else self._closure_column(
                    listener,
                    max_delay_s,
                    lower[3 * i + c],
                    places,
                    c,
                    floor,
                    ways,
                    which[3 * i + c],
                )
                for c in range(3)
            ]
            for i in range(3)
        ]
        self._closure_terms(listener, singles, [column for waves in columns for column in waves])
        # The ways of each wave's lower paths that count (:meth:`_closure_counted`), and
        # the paths that some of them carry something of: only those need their weights.
        counted = {}
        wanted = np.zeros(count, dtype=bool)
        for i, waves in enumerate(columns):
            for c, wave in enumerate(waves):
                if wave is not None and wave["terms"] is not None:
                    counted[i, c] = self._closure_counted(wave)
                    wanted[wave["terms"]["chain"][counted[i, c].any(axis=(1, 2))]] = True
        weight = np.zeros((count, 3, *bands))
        some = np.flatnonzero(wanted)
        if len(some):
            weight[some] = self._closure_weights(columns, some)
        out = []
        for (i, c), ways in counted.items():
            part = self._closure_rows(listener, columns[i][c], ways, weight[:, i], c, keys)
            if part is not None:
                out.append(((i, c), part))
        return out

    @staticmethod
    def _closure_names(keys: dict, rows) -> list:
        """The keys ``keys`` (of :meth:`_closure_block`'s paths) of the paths ``rows`` as
        tuples (:func:`~acoustic_spaces.engine.edge_paths.key_tuples`)."""
        taken = {name: value[rows] for name, value in keys.items()}
        return edge_paths.key_tuples(dict(taken, ok=np.ones(len(rows), dtype=bool)))

    def _closure_counted(self, column) -> np.ndarray:
        """(W, 2, 3) which terms of the ways of the lower paths ``column`` (from
        :meth:`_closure_column`, with its ``terms``) count where x's wave counts: those
        that count on the lower path's own (``counted``), where the path off the lower
        path's planes, a reflection's face's among them, is of an order the early stage
        follows (EdgeDiffraction._followed)."""
        terms = column["terms"]
        planes = column["lower"]["planes"][terms["chain"]]
        counts = self.d._followed(planes.reshape(len(planes), -1))
        return terms["counted"] & counts[:, None, None]

    def _closure_weights(self, columns, some) -> np.ndarray:
        """(S, 3, B, M) w_x (:meth:`_closure`) of each edge x of the paths ``some`` (S,)
        of a block, from the columns ``columns`` (3 edges by 3 waves, from
        :meth:`_closure_column`): n of each edge from its waves' own lower paths where
        they are found, else from the incident wave's (else a reflection's), with |F(X)|
        of x's three waves there (:func:`_share`, of each row on its own). An edge that
        takes no weight has w 0, n 1 in the others' products, and no term in the sum."""
        d = self.d
        bands = d.wavenumber.shape
        count = len(some)
        near = np.ones((count, 3, *bands))
        live = np.zeros((count, 3), dtype=bool)
        for i, waves in enumerate(columns):
            if waves[0] is None:
                continue
            found = [np.zeros(count, dtype=bool) if w is None else w["found"][some] for w in waves]
            shares = []
            for wave, there in zip(waves, found, strict=True):
                share = np.full((count, 3, *bands), np.nan)
                if wave is not None and there.any():
                    rows = some[there]
                    kl = d.wavenumber[None] * wave["parameter"][rows][:, None, None]
                    share[there] = _share(kl, wave["angle"][rows])
                shares.append(share)
            reference = np.full((count, 3, *bands), np.nan)
            for share, there in zip(shares[::-1], found[::-1], strict=True):
                reference[there] = share[there]
            least = np.full((count, *bands), np.inf)
            for c, (wave, share, there) in enumerate(zip(waves, shares, found, strict=True)):
                own = reference[:, c]
                if wave is not None:
                    own = np.where(there[:, None, None], share[:, c], own)
                least = np.minimum(least, own)
            # x in line with its lower path's leg (both its ends in the plane of one of
            # x's faces) takes no weight: it is on its boundary there and never crosses it.
            inline = np.any([w["inline"][some] for w in waves if w is not None], axis=0)
            live[:, i] = waves[0]["valid"][some] & np.any(found, axis=0) & ~inline
            at = live[:, i]
            near[at, i] = np.maximum(least[at], _CLOSURE_FLOOR)
        others = np.stack([np.prod(np.delete(near, i, axis=1), axis=1) for i in range(3)], axis=1)
        others = np.where(live[:, :, None, None], others, 0.0)
        total = others.sum(axis=1, keepdims=True)
        return others / np.where(total > 0.0, total, 1.0)

    def _closure_lower(self, three, planes, i: int) -> list:
        """The lower paths of the paths over three edges ``three`` (K, 3) off ``planes``
        (K, 4, m) without their edge i, x (:meth:`_closure`), for each wave of x: the
        incident wave's, off the runs of the path with the two on either side of x as
        one, and the reflections' off face 0 and face n, with the plane of that face of x
        where x stands in that run. Each is a dict: ``edge`` (K,), x; ``edges`` (K, 2);
        ``planes`` (K, 3, 2 m + 1); ``run``, the run x stands in (i); ``at`` (K,), the
        number of that run's planes before x; and ``twice`` (K,), whether it has the same
        edge twice in a row (for :meth:`_closure_keys`)."""
        edges = self.edges
        count, _, m = planes.shape
        x = three[:, i]
        lower_edges = np.delete(three, i, axis=1)
        at = np.sum(planes[:, i] >= 0, axis=1)
        width = 2 * m + 1
        runs = np.full((count, 3, width), -1, dtype=np.int64)
        for r in range(3):
            if r < i:
                runs[:, r, :m] = planes[:, r]
            elif r > i:
                runs[:, r, :m] = planes[:, r + 1]
        runs[:, i, : 2 * m] = _packed(np.hstack([planes[:, i], planes[:, i + 1]]))
        twice = (lower_edges[:, 0] == lower_edges[:, 1]) & ~(runs[:, 1] >= 0).any(axis=1)
        out = []
        for c in range(3):
            lower = runs.copy()
            if c > 0:
                run = runs[:, i]
                shifted = np.concatenate([run[:, :1], run[:, :-1]], axis=1)
                lower[:, i] = np.where(np.arange(width)[None, :] < at[:, None], run, shifted)
                lower[np.arange(count), i, at] = edges.plane[x, c - 1]
            out.append(
                {
                    "edge": x,
                    "edges": lower_edges,
                    "planes": lower,
                    "run": i,
                    "at": at,
                    "twice": twice,
                }
            )
        return out

    def _closure_keys(self, parts) -> tuple[list, dict]:
        """Keys the lower paths of ``parts`` (from :meth:`_closure_lower`, a block's nine),
        each distinct one (its edges and planes) once: a chain's key is its own
        (:func:`~acoustic_spaces.engine.edge_paths.chain_keys`,
        :func:`~acoustic_spaces.engine.edge_paths._distinct`).
        Puts in each part its lower paths' ``key`` (as chain_keys gives them), ``valid``
        (K,), whether each has a key with no plane of an edge's faces next to that edge,
        and not the same edge twice in a row, and ``distinct`` (K,), its number among the
        distinct ones. Returns the parts, None for one none of whose lower paths is
        valid, and the distinct lower paths' ``edges`` and ``planes``."""
        sizes = np.cumsum([0] + [len(part["edge"]) for part in parts])
        over = np.concatenate([part["edges"] for part in parts])
        planes = np.concatenate([part["planes"] for part in parts])
        first, which = _distinct(np.hstack([over, planes.reshape(len(planes), -1)]))
        distinct = {"edges": over[first], "planes": planes[first]}
        keys = edge_paths.chain_keys(self.model, self.edges, distinct["edges"], distinct["planes"])
        has = keys["ok"] & np.all(keys["face_plane"] < 0, axis=1)
        out = []
        for part, start, end in zip(parts, sizes[:-1], sizes[1:], strict=True):
            mine = which[start:end]
            valid = has[mine] & ~part.pop("twice")
            if not valid.any():
                out.append(None)
                continue
            part["key"] = {name: value[mine] for name, value in keys.items()}
            part["valid"] = valid
            part["distinct"] = mine
            out.append(part)
        return out, distinct

    def _closure_ways(self, listener, max_delay_s, parts, distinct) -> tuple[dict | None, list]:
        """The ways of the distinct lower paths ``distinct`` (from :meth:`_closure_keys`)
        that are valid in some part of ``parts`` (from it, None for none), each found
        once, before their legs are tested (EdgeDiffraction._pair_ways; those
        EdgeDiffraction._pair_reachable culls are not found), and for each part the row
        of each of its lower paths among them (-1 where not valid; None for a part that
        is None). Each row's values are its own, whatever rows are taken with it."""
        d = self.d
        taken = [part for part in parts if part is not None]
        if not taken:
            return None, [None] * len(parts)
        wanted = np.zeros(len(distinct["edges"]), dtype=bool)
        for part in taken:
            wanted[part["distinct"][part["valid"]]] = True
        sought = np.flatnonzero(wanted)
        edges, planes = distinct["edges"], distinct["planes"]
        found = []
        for begin in range(0, len(sought), _CHUNK):
            some = sought[begin : begin + _CHUNK]
            found.append(
                d._pair_ways(
                    edges[some, 0],
                    edges[some, 1],
                    d.source,
                    listener,
                    max_delay_s,
                    planes[some],
                    cull=True,
                )
            )
        ways = {
            key: None if value is None else np.concatenate([part[key] for part in found])
            for key, value in found[0].items()
        }
        row = np.full(len(wanted), -1, dtype=np.int64)
        row[sought] = np.arange(len(sought))
        rows = [
            None if part is None else np.where(part["valid"], row[part["distinct"]], -1)
            for part in parts
        ]
        return ways, rows

    def _closure_column(self, listener, max_delay_s, lower, places, c: int, floor, ways, at_way):
        """The wave ``c`` (0 incident, 1 off face 0, 2 off face n) of the edges x of the
        lower paths ``lower`` (from :meth:`_closure_lower`) on those paths: each taken
        through x, its leg there passing the planes ``places`` (E, k) of x's faces by
        place, and for a reflection past x's face (:meth:`_beyond_face`): the way of each
        valid one the row ``at_way`` of ``ways`` (:meth:`_closure_ways`), its legs tested
        here (EdgeDiffraction._pair_legs, EdgeDiffraction._chain_clear). Returns ``lower``,
        its ``valid``; ``found`` (K,), whether each lower path is found (on its edges, by
        ``max_delay_s``, before its legs are tested) with its points before and after x
        in x's open side; ``inline`` (K,), whether x lies in line with it there
        (:func:`_in_line_with`); ``parameter`` (K,) and ``angle`` (K, 3), x's distance
        parameter over k and its three waves' angles from their boundaries there, each
        on its own side, NaN where not found (:meth:`_closure_wave`); ``terms`` None, for
        :meth:`_closure_terms` to put in place; and, where there are any, ``asked``, the
        lower paths that are there and kept and that x's wave c carries something of:
        ``rows``, the rows of ``lower`` taken through x, ``geometry``, theirs, ``pick``,
        the rows among them asked, and ``x``, what :meth:`_closure_wave` gives for each
        row asked."""
        d = self.d
        count = len(lower["edge"])
        x, run, at = lower["edge"], lower["run"], lower["at"]
        valid = lower["valid"]
        found = np.zeros(count, dtype=bool)
        inline = np.zeros(count, dtype=bool)
        parameter = np.full(count, np.nan)
        angle = np.full((count, 3), np.nan)
        out = {
            "lower": lower,
            "valid": valid,
            "found": found,
            "inline": inline,
            "parameter": parameter,
            "angle": angle,
            "terms": None,
        }
        rows = np.flatnonzero(valid)
        if not len(rows):
            return out
        legs = np.full(count, run, dtype=np.int64)
        parts = []
        for begin in range(0, len(rows), _CHUNK):
            some = rows[begin : begin + _CHUNK]
            past = None
            if c > 0:
                past = (legs[some], at[some], functools.partial(self._beyond_face, x[some], c - 1))
            mine = at_way[some]
            geometry = {key: None if value is None else value[mine] for key, value in ways.items()}
            d._pair_legs(
                geometry,
                d.source,
                listener,
                lower["planes"][some],
                through=(places[x[some]], legs[some]),
                past=past,
            )
            parts.append(geometry)
        geometry = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
        local = np.flatnonzero(geometry["found"])  # among rows
        if not len(local):
            return out
        length = geometry["r0"] + geometry["r1"] + geometry["r2"]
        ok = geometry["ok"][local] & self._kept(length[local], 3, floor, geometry["r0"][local])
        found_geometry = _subset(geometry, local)
        wave = self._closure_wave(listener, lower, found_geometry, rows[local], c, ok)
        inline[rows[local]] = wave["inline"]
        there = wave["open"]
        found[rows[local[there]]] = True
        parameter[rows[local[there]]] = wave["parameter"][there]
        angle[rows[local[there]]] = wave["angle"][there]
        # Near the boundary of x's wave, its side is that of the test that stops the lower
        # path where x is not passed (nor its face's reflection taken past the face): the
        # path over two edges that x cuts stops there by that test.
        near_x = np.flatnonzero(ok & wave["open"] & wave["close"])
        if len(near_x):
            some = rows[local[near_x]]
            alone = d._pair_geometry(
                lower["edges"][some, 0],
                lower["edges"][some, 1],
                d.source,
                listener,
                max_delay_s,
                lower["planes"][some],
            )["ok"]
            turn = np.flatnonzero(alone != wave["lit"][near_x, c])
            if len(turn):
                held = near_x[turn]
                again = self._closure_wave(
                    listener,
                    lower,
                    _subset(found_geometry, held),
                    rows[local[held]],
                    c,
                    np.ones(len(held), dtype=bool),
                    held=alone[turn],
                )
                for key in ("value", "angle", "lit"):
                    wave[key][held] = again[key]
        ok &= there & (np.abs(wave["value"]).max(axis=(1, 2)) > 0.0)
        pick = local[ok]
        if len(pick):
            out["asked"] = {
                "rows": rows,
                "pick": pick,
                "geometry": geometry,
                "x": {
                    key: wave[key][ok]
                    for key in ("value", "kl", "angle", "lit", "length", "point", "with_q")
                },
            }
        return out

    def _closure_terms(self, listener, singles, columns) -> None:
        """The terms of the lower paths that the columns ``columns`` (from
        :meth:`_closure_column`, None for none) ask for (``asked``: the rows ``pick`` of
        their ``geometry``, with ``x`` what :meth:`_closure_wave` gives for each), each
        distinct lower path once (:meth:`_double_terms`: its edges, planes and the faces
        it reflects off; the first one asked gives its geometry, as the rows of a block
        give theirs, to round-off). Each row that asks takes its lower path where the
        bound of the lower path's terms times what a path over three edges takes of
        them there (|x|'s ``value``, the weight being at most 1) reaches the bottom of
        the floor's fade with :data:`_TERMS_MARGIN`, whichever rows ask with it; a
        lower path is evaluated where its bound times the most any row takes of it
        does. Takes ``asked`` out of each column and puts its ``terms`` in place: what
        :meth:`_double_terms` gives per way (not the paths' own ``out_`` values) for each
        lower path asked, in the order asked, with ``chain`` the lower path of each way,
        ``geometry`` and ``at_row``, each lower path's row in it, and with x_ before them
        its ``x``."""
        asking = [column for column in columns if column is not None and "asked" in column]
        if not asking:
            return
        asked = [column.pop("asked") for column in asking]
        taken = [one["rows"][one["pick"]] for one in asked]
        edges = np.concatenate(
            [column["lower"]["edges"][rows] for column, rows in zip(asking, taken, strict=True)]
        )
        planes = np.concatenate(
            [column["lower"]["planes"][rows] for column, rows in zip(asking, taken, strict=True)]
        )
        faces = np.concatenate([one["geometry"]["faces"][one["pick"]] for one in asked])
        count = len(edges)
        named = np.hstack([edges, planes.reshape(count, -1), faces.reshape(count, -1)])
        first, which = _distinct(named)
        # The distinct lower paths in the order first asked, with the geometry of the
        # column that asks for each first (the columns' rows follow one another).
        order = np.argsort(first, kind="stable")
        rank = np.empty(len(order), dtype=np.int64)
        rank[order] = np.arange(len(order))
        which, first = rank[which], first[order]
        sizes = np.array([len(one["pick"]) for one in asked])
        starts = np.cumsum(sizes) - sizes
        asker = np.searchsorted(starts, first, side="right") - 1
        geometry = [
            _subset(one["geometry"], one["pick"][first[asker == j] - starts[j]])
            for j, one in enumerate(asked)
            if np.any(asker == j)
        ]
        geometry = {key: np.concatenate([part[key] for part in geometry]) for key in geometry[0]}
        # The most each lower path's pressure is taken by in a path over three edges:
        # |w_x T_x| (_closure_rows), with the weight w_x at most 1.
        scale = np.zeros((len(first), *self.d.wavenumber.shape))
        for start, one in zip(starts, asked, strict=True):
            np.maximum.at(scale, which[start : start + len(one["pick"])], np.abs(one["x"]["value"]))
        found = []
        bound = np.zeros_like(scale)
        for begin in range(0, len(first), _CHUNK):
            some = np.arange(begin, min(begin + _CHUNK, len(first)))
            chunk = {
                "edges": edges[first[some]],
                "planes": planes[first[some]],
                "geometry": _subset(geometry, some),
                "margin": np.full(len(some), _TERMS_MARGIN),
                "scale": scale[some],
            }
            part = self._double_terms(listener, chunk, singles)
            if part is not None:
                part["distinct"] = begin + part.pop("rows")
                found.append(part)
                bound[some] = chunk["bound"]
        del geometry
        if not found:
            return
        # Each row that asks takes a lower path where the bound of what it takes of it
        # reaches the bottom of the floor's fade, whichever rows ask with it.
        taken = np.concatenate([np.abs(one["x"]["value"]) for one in asked]) * bound[which]
        wanted = self._bounded(taken, np.arange(len(which)), len(which), _TERMS_MARGIN, listener)
        # Per way: not the paths' own (``out_``) values of _pair_waves.
        terms = {
            key: np.concatenate([part[key] for part in found])
            for key in found[0]
            if not key.startswith("out_")
        }
        del found
        distinct = terms.pop("distinct")
        ways = np.argsort(distinct, kind="stable")  # each lower path's ways in their order
        number = np.bincount(distinct, minlength=len(first))
        begins = np.cumsum(number) - number
        for column, one, start, size in zip(asking, asked, starts, sizes, strict=True):
            mine = which[start : start + size]
            each = number[mine] * wanted[start : start + size]
            if not each.sum():
                continue
            owner = np.repeat(np.arange(len(mine)), each)
            step = np.arange(each.sum()) - np.repeat(np.cumsum(each) - each, each)
            own = {key: value[ways[begins[mine][owner] + step]] for key, value in terms.items()}
            rows = one["rows"]
            own["chain"] = rows[one["pick"][owner]]
            for key, value in one["x"].items():
                own["x_" + key] = value[owner]
            count = len(column["valid"])
            at_row = np.full(count, -1, dtype=np.int64)
            at_row[rows] = np.arange(len(rows))
            own["geometry"], own["at_row"] = one["geometry"], at_row
            column["terms"] = own

    def _closure_wave(self, listener, lower, geometry, rows, c: int, wanted, held=None) -> dict:
        """What the wave ``c`` of the edge x of the lower paths ``lower`` (from
        :meth:`_closure_lower`; their rows ``rows``, found, ``geometry`` theirs from
        EdgeDiffraction._pair_geometry) makes of each: from A, the lower path's point
        before x (the source, or its point on the edge before) mirrored on through the
        planes of x's run before x, to B, the point after x mirrored back through those
        after it (after the face's plane, for a reflection), over Q, where the shortest
        way from A over x's line to B touches it, a and b from A and from B to Q, and d =
        |A B| (A mirrored in the face's plane, for a reflection), the lower path's way
        between the two.

        Returns, for each of ``rows``: ``inline`` (A and B both in the plane of one of
        x's faces, :func:`_in_line_with`); ``open`` (A and B in x's open side, off its
        line); x's distance parameter over k, a b / (a + b) sin^2 beta, ``parameter``
        (R,); and for the rows ``wanted`` (R,; zero for the others) of its wave c
        ``value`` (R, B, M), the wedge coefficient's term (half of it with A or B in a face's plane,
        where that face's reflection is one wave with the incident wave; without the
        face's reflection factor, which the lower path carries; by x's share of the path
        near its ends, along_edge, and none past an end beyond its fade's reach) times
        sqrt(d R' / (a b R)) e^{-jk (a + b - d)}, R' the lower path's length, R = R' - d +
        a + b the path's (``length``); x's distance parameter ``kl`` (R, B, M), its waves'
        ``angle`` (R, 3) from their boundaries and side ``lit`` (on the lit side exactly
        on one); and Q, ``point``, with ``with_q``, its place among the lower path's
        points (from the source on: after the run's first points, in place of the face's
        reflection for a reflection); ``close`` (R,), whether x lies within
        :data:`_HELD_REACH` ray offsets of wave c's boundary (|angle| rho_a rho_b / (rho_a
        + rho_b), x's distance from the way from A to B, with rho_a and rho_b A's and B's
        distances from x's line). Given
        ``held`` (R,), the side of wave c's boundary to take (lit where true), wave c's
        term nearest its singularity is taken on that side, as far from it as B is on its
        own side (:func:`~acoustic_spaces.engine.diffraction.wedge_terms`' ``turned``),
        and ``angle`` and ``lit`` say so."""
        d, model, edges = self.d, self.model, self.edges
        x = lower["edge"][rows]
        run, at = lower["run"], lower["at"][rows]
        planes = lower["planes"][rows, run]  # (R, w)
        count, width = planes.shape
        tolerance = self.tolerance
        shape = d.wavenumber.shape
        source = np.broadcast_to(np.asarray(d.source, dtype=float), (count, 3))
        hearer = np.broadcast_to(np.asarray(listener, dtype=float), (count, 3))
        if run == 0:
            start, end = source, geometry["p1"]
        elif run == 1:
            start, end = geometry["p1"], geometry["p2"]
        else:
            start, end = geometry["p2"], hearer
        place = np.arange(width)[None, :]
        before = np.where(place < at[:, None], planes, -1)
        after = np.where(place >= (at + (1 if c > 0 else 0))[:, None], planes, -1)
        a_point = _mirrored(model, start, before)
        b_point = _mirrored(model, end, after, back=True)
        unfolded = a_point if c == 0 else model.mirror(a_point, edges.plane[x, c - 1])
        t_a, rho_a, phi_a, in_a = edges.frame(x, a_point)
        t_b, rho_b, phi_b, in_b = edges.frame(x, b_point)
        is_open = in_a & in_b & (rho_a > tolerance) & (rho_b > tolerance)
        sizes = np.sum(lower["planes"][rows] >= 0, axis=2)  # (R, 3)
        out = {
            "inline": _in_line_with(model, edges, x, a_point, b_point, tolerance),
            "open": is_open,
            "parameter": np.zeros(count),
            "value": np.zeros((count, *shape), dtype=complex),
            "kl": np.zeros((count, *shape)),
            "angle": np.zeros((count, 3)),
            "lit": np.ones((count, 3), dtype=bool),
            "length": np.zeros(count),
            "point": np.zeros((count, 3)),
            "with_q": 1 + sizes[:, :run].sum(axis=1) + run + at,
            "close": np.zeros(count, dtype=bool),
        }
        o = np.flatnonzero(is_open)
        if not len(o):
            return out
        x, n = x[o], edges.wedge[x[o]]
        rho_a, phi_a, t_a, rho_b, phi_b, t_b = (
            v[o] for v in (rho_a, phi_a, t_a, rho_b, phi_b, t_b)
        )
        t_q = t_a + (t_b - t_a) * rho_a / (rho_a + rho_b)
        q = edges.start[x] + t_q[:, None] * edges.direction[x]
        a = np.linalg.norm(a_point[o] - q, axis=1)
        b = np.linalg.norm(b_point[o] - q, axis=1)
        across = np.linalg.norm(b_point[o] - unfolded[o], axis=1)
        sin_beta = np.clip(rho_a / a, 1e-12, 1.0)
        parameter = a * b / (a + b) * sin_beta**2
        k = d.wavenumber[None]
        kl = k * parameter[:, None, None]  # (O, B, M)
        angle = boundary_angles(n, phi_b, phi_a)  # (O, 3)
        lit = angle >= -_ON_BOUNDARY
        gap = np.abs(angle[:, c]) * rho_a * rho_b / (rho_a + rho_b)
        out["close"][o] = gap <= _HELD_REACH * d.offset
        turned = np.zeros((len(o), 4), dtype=bool)
        if held is not None:
            # Wave c's term nearest its singularity, on the side held.
            eps = _term_angles(n, phi_b, phi_a)  # (O, 4)
            term = np.full(len(o), 3 if c == 1 else 2)
            if c == 0:
                term = np.where(np.abs(eps[:, 0]) <= np.abs(eps[:, 1]), 0, 1)
            turn = np.flatnonzero(np.asarray(held)[o] != lit[:, c])
            turned[turn, term[turn]] = True
            angle[turn, c] = -angle[turn, c]
            lit[turn, c] = ~lit[turn, c]
        own = geometry["r0"][o] + geometry["r1"][o] + geometry["r2"][o]
        total = own - across + a + b
        out["parameter"][o] = parameter
        out["kl"][o], out["angle"][o], out["lit"][o] = kl, angle, lit
        out["length"][o], out["point"][o] = total, q
        # The value, for the rows wanted.
        w = np.flatnonzero(np.asarray(wanted)[o])
        if not len(w):
            return out
        o, x, n, t_q, q, a, b, across, sin_beta, parameter, turned = (
            v[w] for v in (o, x, n, t_q, q, a, b, across, sin_beta, parameter, turned)
        )
        rho_a, phi_a, rho_b, phi_b = (v[w] for v in (rho_a, phi_a, rho_b, phi_b))
        kl, angle, lit, own, total = kl[w], angle[w], lit[w], own[w], total[w]
        # x's share of the path near its ends that fade (along_edge), none past an end
        # beyond their reach.
        length = edges.length[x]
        fades = d.fades[x]
        close, reach = near_fading_end(fades, t_q, length, a, b, sin_beta, d.k_min)
        fading = np.flatnonzero(close)
        shares = None
        if len(fading):
            scale = sin_beta[fading, None, None] ** 2 * np.sqrt(
                k / (np.pi * parameter[fading, None, None])
            )
            eps = _term_angles(n[fading], phi_b[fading], phi_a[fading])
            shares = along_edge(
                t_q[fading],
                length[fading],
                scale,
                fades[fading],
                reach[fading],
                closed=d.closed[x[fading]],
                alone=np.repeat((fades[fading] > 0.0)[:, None, :], 4, axis=1),
                boundary=term_boundaries(n[fading], eps, kl[fading]),
            )
        reflection = np.ones((len(o), 2, *shape))
        waves = _waves(n, phi_b, phi_a, kl, lit, reflection, fading, shares, turned)
        waves[~(close | ((t_q >= 0.0) & (t_q <= length)))] = 0.0
        on = _on_faces(phi_a, rho_a, n, tolerance) | _on_faces(phi_b, rho_b, n, tolerance)
        _merge(waves, on)
        spreading = np.where(on.any(axis=1), 0.5, 1.0) * np.sqrt(across * own / (a * b * total))
        out["value"][o] = (
            waves[:, c]
            * spreading[:, None, None]
            * wedge_prefactor(n[:, None, None], k, sin_beta[:, None, None])
            * np.exp(-1j * k * (a + b - across)[:, None, None])
        )
        return out

    def _beyond_face(self, edge, face: int, rows, points, sides) -> np.ndarray:
        """(R,) the face the lower paths over the edges ``edge[rows]`` (:meth:`_closure`)
        reflect off at ``points`` (R, 3) in the plane of each edge's face ``face`` (0 or
        1), coming from the side of ``sides`` (R, 3), or -1: one there
        (:func:`_faces_in_place`), or, past the edge's line from that face and within its
        ends, the face itself, where the path comes from its front
        (:func:`_reflects_off`)."""
        model, edges, tolerance = self.model, self.edges, self.tolerance
        e = np.asarray(edge)[rows]
        own = edges.face[e, face]
        t, _, _, _ = edges.frame(e, points)
        foot = edges.start[e] + t[:, None] * edges.direction[e]
        toward = edges.along[e]
        if face == 1:
            turn = (edges.wedge[e] * np.pi)[:, None]
            toward = np.cos(turn) * edges.along[e] + np.sin(turn) * edges.normal[e]
        past = np.einsum("ij,ij->i", points - foot, toward) <= tolerance
        past &= (t >= -tolerance) & (t <= edges.length[e] + tolerance) & (own >= 0)
        past &= _reflects_off(model, np.maximum(own, 0), sides)
        out = np.where(past, own, -1)
        rest = np.flatnonzero(~past)
        if len(rest):
            planes = edges.plane[e[rest], face]
            out[rest] = _faces_in_place(model, planes, points[rest], sides[rest], tolerance)
        return out

    def _closure_rows(self, listener, column, counted, weight, c: int, keys) -> dict | None:
        """The rows of :meth:`_closure` of the wave ``c`` of the edges x on their lower
        paths ``column`` (from :meth:`_closure_column`), weighted by ``weight`` (K, B, M)
        for each path over three edges (with the keys ``keys``): one for each
        path whose lower path carries a term that counts where x's wave c counts
        (``counted`` (W, 2, 3), for each way, :meth:`_closure_counted`), its pressure w_x
        T_x,c (:meth:`_closure_wave`'s value) times the lower path's terms that count,
        over its ways. Its points are the lower path's with x's point Q in x's run (in
        place of the face's reflection, for a reflection), its faces and cosines the
        lower path's (but the face's), its first edge the path's, its order its number
        of reflections, its length R. Its pieces: those of the lower path's terms
        (EdgeDiffraction._chain_pieces, named by the lower path's key) times c w_x T_x,c,
        and a wave of the path's own (named by its key) of s w_x T_x,c times the lower
        path's terms that count, with c and s = sqrt(1 - c^2) of x's wave c
        (EdgeDiffraction._continued)."""
        d = self.d
        terms, lower = column["terms"], column["lower"]
        geometry, at_row = terms["geometry"], terms["at_row"]
        way_lower = terms["chain"]  # (W,) the lower path of each way
        planes = lower["planes"][way_lower]
        factor = weight[way_lower] * terms["x_value"]  # (W, B, M)
        carried = (terms["waves"] * counted[..., None, None]).sum(axis=(1, 2))  # (W, B, M)
        keep = np.flatnonzero(counted.any(axis=(1, 2)) & (np.abs(factor).max(axis=(1, 2)) > 0.0))
        if not len(keep):
            return None
        path, first, row = np.unique(way_lower[keep], return_index=True, return_inverse=True)
        row, first = row.reshape(-1), keep[first]
        pressure = np.zeros((len(path), *d.wavenumber.shape), dtype=complex)
        np.add.at(pressure, row, factor[keep] * carried[keep])
        distance = terms["x_length"][first]
        energy, spectrum = self._rows_of(pressure, distance)
        sizes = np.sum(lower["planes"][path] >= 0, axis=2)  # (R, 3)
        source = np.asarray(d.source, dtype=float)
        g = at_row[path]
        reflected, on_faces = geometry["reflected"][g], geometry["faces"][g]
        p1, p2 = geometry["p1"][g], geometry["p2"][g]
        points, faces, cosines = [], [], []
        for r, w in enumerate(first.tolist()):
            n0, n1, n2 = sizes[r]
            way_points = np.vstack(
                [
                    source,
                    reflected[r, 0, :n0],
                    p1[r],
                    reflected[r, 1, :n1],
                    p2[r],
                    reflected[r, 2, :n2],
                    listener,
                ]
            )
            way_faces = np.concatenate(
                [on_faces[r, 0, :n0], on_faces[r, 1, :n1], on_faces[r, 2, :n2]]
            )
            own = terms["cosines"][w]
            way_cosines = np.concatenate([own[0, :n0], own[1, :n1], own[2, :n2]])
            spot = int(terms["x_with_q"][w])
            if c == 0:
                way_points = np.insert(way_points, spot, terms["x_point"][w], axis=0)
            else:
                way_points[spot] = terms["x_point"][w]
                gone = spot - 1 - lower["run"]  # the face's reflection among the faces
                way_faces = np.delete(way_faces, gone)
                way_cosines = np.delete(way_cosines, gone)
            points.append(way_points)
            faces.append(way_faces)
            cosines.append(way_cosines)
        pieces = []
        if d.coherent < d.wavenumber.shape[0]:
            late = slice(d.coherent, None)
            kept = d._continued(
                terms["x_kl"][keep][:, late], terms["x_angle"][keep], terms["x_lit"][keep], late
            )[:, c]  # (W', B', M)
            rest = np.sqrt(np.maximum(1.0 - kept**2, 0.0))
            geometric, diffracted = d._double_waves(
                terms["e1"][keep],
                terms["e2"][keep],
                terms["phi_s1"][keep],
                terms["phi_12"][keep],
                planes[keep],
            )
            scaled = np.array(terms["waves"][keep])
            scaled[..., late, :] *= (kept * factor[keep][:, late])[:, None, None]
            length = terms["x_length"][keep]
            given = {
                "waves": scaled,
                "counted": counted[keep],
                "kl": (terms["kl1"][keep], terms["kl2"][keep]),
                "angle": (terms["angle1"][keep], terms["angle2"][keep]),
                "lit": (terms["lit1"][keep], terms["lit2"][keep]),
                "distance": length,
                "geometric": geometric,
                "diffracted": diffracted,
                "names": self._way_names(lower["key"], way_lower[keep]),
            }
            pieces.append({"rows": row, "chain_pieces": given})
            own = {
                "names": [("closure", name) for name in self._closure_names(keys, way_lower[keep])],
                "pressure": rest * factor[keep][:, late] * carried[keep][:, late],
                "distance": length,
            }
            pieces.append({"rows": row, "named": own})
        return {
            "edge": lower["edges"][path, 0] if lower["run"] > 0 else lower["edge"][path],
            "order": sizes.sum(axis=1).astype(np.int64) - (1 if c > 0 else 0),
            "distance": distance,
            "energy": energy,
            "spectrum": spectrum,
            "points": points,
            "faces": faces,
            "cosines": cosines,
            "pieces": pieces,
        }

    def _double_terms(self, listener, chains: dict, singles: dict | None) -> dict | None:
        """The terms of the paths over two edges ``chains`` (:meth:`_doubles`, those that
        are there), as the edge diffraction has them
        (:meth:`~acoustic_spaces.engine.diffraction.EdgeDiffraction._pair_waves`) in
        their own geometry: from their source sides to their listener sides, with their
        own reflections before the first edge, between the edges and after the second,
        and the early stage's amplitude on their own points: the source's directivity
        along the first leg (to the first reflection, or to the first edge), the air on
        the whole way, what each face keeps of a reflection (with its phase in the bands
        that add in pressure, and a ground's reflection factor, from the points before
        and after it on the path, over the whole way), and, from
        TraceModel.size_from_order on, what the size of its surface leaves
        (EdgeDiffraction._pair_sizes). Exactly on a boundary a wave is lit where the path
        over the other edge alone that it continues is there among ``singles``, and with
        edge_paths, for one of the edge diffraction's kinds that it tried, in the edge
        diffraction's record (:meth:`_continued_singles`); with edge_paths a term counts where those
        paths have their planes of an order the early stage follows
        (:meth:`EdgeDiffraction._within_top`), but a wave whose path cannot be at an
        edge only on the side of its boundary that path is found on there
        (:meth:`EdgeDiffraction._count`).

        Where ``chains`` has a ``margin`` (C,), only the paths whose bound reaches the
        bottom of the floor's fade with it (:meth:`_bounded`) are evaluated, and
        ``chains`` gets ``pruned``, the rows of the others: the bound of each way is
        :meth:`EdgeDiffraction._pair_bound`'s, before the paths over one edge alone are
        looked for, times the magnitudes of its reflections' phases and ground factors
        (:meth:`_reflection_steps`; the sizes' shares are at most 1) and, where
        ``chains`` has a ``scale`` (C, B, M), its path's (the most a path over three
        edges takes of it, :meth:`_closure_terms`), and then ``chains`` also gets
        ``bound`` (C, B, M), each path's before the scale (its ways' added). Every value
        after the bound is each way's own: the paths evaluated come out as they do among
        all of them, bit for bit (:data:`_CHECK_BOUND` checks it). None where no path is
        left at the ends of the edges, or none is evaluated.

        Returns per way (W) what _pair_waves gives (``rows``: the path of ``chains`` of
        each), with ``common`` taking the reflections' phases and ground factors, and the
        cosine each reflection meets its face at, ``cosines`` (W, 3, m;
        :meth:`_reflection_steps`); the waves of the nine terms (i, j) at the two edges,
        ``waves`` (W, 3, 3, B, M), with the sizes' shares, ``sizes`` (W, 3, 3, B); and
        which terms count, ``counted`` (W, 3, 3) (:meth:`EdgeDiffraction._count`)."""
        d, edges = self.d, self.edges
        geometry, planes = chains["geometry"], chains["planes"]
        e1, e2 = chains["edges"][:, 0], chains["edges"][:, 1]
        source_side, listener_side = geometry["source_side"], geometry["listener_side"]
        reflected, faces = geometry["reflected"], geometry["faces"]
        _, rho_s, phi_s, _ = edges.frame(e1, source_side)
        _, rho_r, phi_r, _ = edges.frame(e2, listener_side)

        def radiated(rows, p1, r0, distance):
            # The source's directivity along the first leg, the air on the whole way and
            # what each face keeps of a reflection, in turn from the source (as
            # EdgeDiffraction._term_core; a reflection factor of their own comes later).
            before = planes[rows, 0, 0] >= 0
            first = np.where(before[:, None], reflected[rows, 0, 0], p1)
            amplitude = d._radiated(first, r0, distance)
            d._faces_kept(amplitude, faces[rows].reshape(len(rows), -1))
            return amplitude

        head = d._pair_head(
            geometry, source_side, listener_side, rho_s, phi_s, rho_r, phi_r, radiated
        )
        if head is None:
            return None
        rows = head["rows"]
        cosines, steps = self._reflection_steps(
            faces[rows],
            reflected[rows],
            geometry["p1"][rows],
            geometry["p2"][rows],
            listener,
            head["distance"],
        )
        if "margin" not in chains:
            return self._double_rest(chains, singles, head, cosines, steps)
        count = len(planes)
        bound = d._pair_bound(head) * self._steps_size(steps, len(rows))  # (W, B, M)
        scale = chains.get("scale")
        taken = bound
        if scale is not None:
            taken = bound * scale[rows]
            chains["bound"] = np.zeros((count, *bound.shape[1:]))
            np.add.at(chains["bound"], rows, bound)
        keep = self._bounded(taken, rows, count, chains["margin"], listener)
        chains["pruned"] = np.flatnonzero(~keep)
        full = None
        if _CHECK_BOUND:
            # The tail turns some of the head's values in place: all of them on a copy.
            every = np.arange(len(rows))
            full = self._double_rest(chains, singles, d._pair_subset(head, every), cosines, steps)
        ways = np.flatnonzero(keep[rows])
        if len(ways) == len(rows):
            out = self._double_rest(chains, singles, head, cosines, steps)
        elif len(ways):
            out = self._double_rest(
                chains,
                singles,
                d._pair_subset(head, ways),
                cosines[ways],
                _subset_steps(steps, ways, len(rows)),
            )
        else:
            out = None
        if full is not None:
            same = out is None or all(
                np.array_equal(full[key], value)
                if key.startswith("out_")
                else _same_rows(full[key], value, ways)
                for key, value in out.items()
            )
            self._check_bound(
                "double",
                bound,
                full["waves"],
                rows,
                keep,
                listener,
                same,
                scale,
            )
        return out

    def _double_rest(self, chains: dict, singles, head: dict, cosines, steps) -> dict:
        """What :meth:`_double_terms` gives of the paths over two edges ``chains``, from
        what their waves take before the paths over one edge alone are looked for
        (``head``, :meth:`EdgeDiffraction._pair_head`, of the ways to evaluate), with the
        cosines and steps of their reflections (:meth:`_reflection_steps`) of those
        ways."""
        d = self.d
        geometry, planes = chains["geometry"], chains["planes"]
        reflected, faces = geometry["reflected"], geometry["faces"]

        def alone(rows, e1, e2, phi_s1, phi_12, leave, graze):
            return self._continued_singles(
                singles, planes[rows], e1, e2, phi_s1, phi_12, leave, graze
            )

        pair = d._pair_tail(head, alone)
        rows = pair["rows"]
        p1, p2 = geometry["p1"][rows], geometry["p2"][rows]
        common = pair["common"]
        _apply_steps(common, steps, d.coherent)
        sizes = d._pair_sizes(pair["e1"], pair["e2"], p1, p2, faces[rows], reflected[rows])
        out = dict(pair)
        out["cosines"] = cosines
        out["sizes"] = sizes
        out["waves"] = (
            pair["first"][:, :, None]
            * pair["second"][:, None, :]
            * common[:, None, None]
            * sizes[:, :, :, :, None]
        )
        classed = None
        if d.edge_paths:
            # The paths over one edge alone that the geometric waves continue: off all
            # the planes of the path, and off the wave's face.
            classed = (
                d._within_top(pair["e1"], planes[rows]),
                d._within_top(pair["e2"], planes[rows]),
            )
        out["counted"] = d._count(
            (pair["lit1"], pair["lit2"]),
            (pair["has1"], pair["has2"]),
            cannot=(pair["cannot1"], pair["cannot2"]),
            exact=pair["exact"],
            classed=classed,
        )
        return out

    def _continued_singles(self, singles, planes, e1, e2, phi_1, phi_2, leave, graze):
        """``has1``, ``has2``, ``seen1`` and ``seen2``, (W, 3) each, for the waves at the
        first edge and at the second of the paths over the edges ``e1`` and ``e2`` off
        ``planes`` (W, 3, m; :meth:`_doubles`), as EdgeDiffraction._pair_waves takes them:
        the path over the other edge alone that the geometric wave continues where that
        path is there, or -1. At the first edge, over the second from the source side
        mirrored in the planes before the first edge, the wave's face and the planes
        between; at the second, over the first to the listener side mirrored in the
        planes between, the wave's face and those after the second. ``seen`` is its chain
        among ``singles`` (from :meth:`_singles`), as the rays find it: its row in
        ``singles["chains"]``, or for one neither module finds (``singles["lower"]``,
        :meth:`_lower_singles`) the number of those rows and its row there. ``has`` is that
        too, but with edge_paths, for a path of the edge diffraction's kinds
        (:meth:`covered`) that it tried (:meth:`_tried`): its row in the edge
        diffraction's record of the paths over one edge it evaluated
        (EdgeDiffraction.chains' "single", those EdgeDiffraction._in_front keeps); and
        ``seen`` for such a path is where the edge diffraction's rays found it, also one
        it left out (:meth:`_tried_rows`). One it never tried is evaluated here, and both
        are its chain among ``singles``. With edge_paths the edge diffraction's own paths
        over two edges take them from here too (EdgeDiffraction._double). As
        EdgeDiffraction._alone: a face's wave only where the source side (``phi_1`` round
        the first edge) or the first edge's point (``phi_2`` round the second) lies in
        front of the face, and the path does not leave the first edge or reach the
        second along it (``leave``, ``graze``); none with a plane of the edge's faces
        next to it (such a wave is the column of a path without that plane). Without
        edge_paths ``has`` is ``seen``."""
        edges, d = self.edges, self.d
        count = len(e1)
        has = [np.full((count, 3), -1, dtype=np.int64) for _ in range(2)]
        ledger = None
        if self.edge_paths and d.chains is not None and "single" in d.chains:
            ledger = d.chains["single"]["key"]
        if singles is None and not self.edge_paths:
            return has[0], has[1], has[0], has[1]
        seen = [np.full((count, 3), -1, dtype=np.int64) for _ in range(2)]
        if not self.edge_paths:
            seen = has
        among = lower = None
        if singles is not None:
            chains = singles["chains"]
            among = dict(chains["key"], ok=chains["exists"].copy())
            more = singles.get("lower")
            if more is not None:
                lower = dict(more["key"], ok=more["exists"].copy())
        for at, column, edge, runs in self._continued_runs(planes, e1, e2):
            # Each distinct path over one edge (its edge and runs) keyed and sought once.
            first, which = _distinct(np.hstack([edge[:, None], runs.reshape(count, -1)]))
            keys = edge_paths.chain_keys(self.model, edges, edge[first][:, None], runs[first])
            keys["ok"] &= np.all(keys["face_plane"] < 0, axis=1)
            own = np.full(len(first), -1, dtype=np.int64)
            if among is not None:
                own = edge_paths.find(keys, among)
            if lower is not None:
                # Those neither module finds (_lower_singles), after the others.
                there = edge_paths.find(keys, lower)
                own = np.where((own < 0) & (there >= 0), len(chains["edge"]) + there, own)
            if not self.edge_paths:
                seen[at][:, column] = own[which]
                continue
            recorded = np.full(len(first), -1, dtype=np.int64)
            if ledger is not None:
                recorded = edge_paths.find(keys, ledger)
            kinds = self.covered(keys["tau"][:, 1], keys["tau"][:, 2])
            kinds &= self._tried(keys)
            has[at][:, column] = np.where(kinds, recorded, own)[which]
            seen[at][:, column] = np.where(kinds, self._tried_rows(keys, there=True), own)[which]
        ends = ((e1, phi_1, leave), (e2, phi_2, graze))
        for both in [has] if seen is has else [has, seen]:
            for found, (edge, phi, along) in zip(both, ends, strict=True):
                found[:] = np.where(_in_front_of_faces(edges.wedge[edge], phi, along), found, -1)
        return has[0], has[1], seen[0], seen[1]

    def _continued_runs(self, planes, e1, e2) -> list[tuple]:
        """The paths over one edge alone that the geometric waves of the paths over the
        edges ``e1`` and ``e2`` (W,) off ``planes`` (W, 3, m; :meth:`_doubles`) continue:
        at the first edge, over the second from the source side mirrored in the planes
        before the first edge, the wave's face and the planes between; at the second,
        over the first to the listener side mirrored in the planes between, the wave's
        face and those after the second. One (at, column, edge, runs) for each edge in
        turn (``at``, 0 the first) and each of its waves (``column``: the incident wave,
        off face 0, off face n): the edge each goes over (W,) and its planes before that
        edge and after it (``runs``, W, 2, 3m + 1, padded with -1)."""
        edges = self.edges
        count = len(e1)
        before, between, after = planes[:, 0], planes[:, 1], planes[:, 2]
        width = 3 * planes.shape[2] + 1
        out = []
        for at, (edge, other) in enumerate(((e2, e1), (e1, e2))):
            for column in range(3):
                face = np.full((count, 1), -1, dtype=np.int64)
                if column:
                    face[:, 0] = edges.plane[other, column - 1]
                runs = np.full((count, 2, width), -1, dtype=np.int64)
                if at == 0:
                    side = np.hstack([before, face, between])
                    runs[:, 0, : side.shape[1]], runs[:, 1, : after.shape[1]] = side, after
                else:
                    side = np.hstack([between, face, after])
                    runs[:, 0, : before.shape[1]], runs[:, 1, : side.shape[1]] = before, side
                out.append((at, column, edge, runs))
        return out

    def _lower_singles(
        self, listener, paths: EarlyReflections, max_delay_s, singles: dict
    ) -> dict | None:
        """The paths over one edge that the paths over two edges of :meth:`_doubles` at
        ``listener`` (with ``paths`` found there, up to ``max_delay_s``; there or not)
        continue at one of their edges (:meth:`_continued_runs`) and that neither module
        looks for: of an order the early stage follows (EdgeDiffraction._followed), not
        among ``singles`` (:meth:`_singles`, there or not), and not of the edge
        diffraction's kinds (:meth:`covered`) where it tried them (:meth:`_tried`). A path
        over two edges jumps on the boundary of a wave at one edge by the path over the
        other edge alone, which is there on one side of it only; each such path is found
        here from its key, as :meth:`_singles` finds one at an event (from the source
        mirrored in its planes before the edge to the listener mirrored back in those
        after it: :meth:`_reaching_singles`, :meth:`_single_chains`), once for the
        listener, whichever module evaluates the paths over two edges. Returns their
        ``chains`` as :meth:`_singles` has them (with the terms of those there and kept),
        or None where there are none."""
        d, model = self.d, self.model
        enumerated = self._double_pairs(listener, paths, max_delay_s, singles)
        if enumerated is None:
            return None
        pairs, chosen = enumerated["pairs"], enumerated["chosen"]
        e1, e2 = pairs["edges"][chosen, 0], pairs["edges"][chosen, 1]
        edge, runs = [], []
        for _, _, over, run in self._continued_runs(pairs["planes"][chosen], e1, e2):
            rows = np.flatnonzero(d._followed(run.reshape(len(run), -1)))
            edge.append(over[rows])
            runs.append(edge_paths._packed(run[rows]))
        edge, runs = np.concatenate(edge), np.concatenate(runs)
        width = max(1, int(np.sum(runs >= 0, axis=2).max(initial=0)))
        # Each once, as written, and then each key once.
        flat = np.column_stack([edge, runs[:, :, :width].reshape(len(edge), -1)])
        flat = np.unique(flat, axis=0)
        edge, runs = flat[:, 0], flat[:, 1:].reshape(len(flat), 2, width)
        keys = edge_paths.chain_keys(model, self.edges, edge[:, None], runs)
        keys["ok"] &= np.all(keys["face_plane"] < 0, axis=1)
        first, _ = edge_paths.once(keys)
        keys = {name: value[first] for name, value in keys.items()}
        chains = singles["chains"]
        known = dict(chains["key"], ok=np.ones(len(chains["edge"]), dtype=bool))
        missing = edge_paths.find(keys, known) < 0
        missing &= ~(self.covered(keys["tau"][:, 1], keys["tau"][:, 2]) & self._tried(keys))
        rows = first[missing]
        # As the edge diffraction's reflections (EdgeDiffraction._facing): none at a point
        # in the plane it reflects off.
        rows = rows[_in_front_of_runs(model, d.source, listener, runs[rows], self.tolerance)]
        if not len(rows):
            return None
        edge, runs = edge[rows], runs[rows]
        count = len(edge)
        # As an event of a path with these planes (_ordered): the source and the
        # listener mirrored in them, and the planes the path may reflect off next to the
        # edge, each that commutes with those between it and the edge (for _reach's ends).
        ends = np.full(runs.shape, -1, dtype=np.int64)
        for side in (0, 1):
            run = runs[:, side]
            size = np.sum(run >= 0, axis=1)
            for i in range(width):
                ok = i < size
                for j in range(i + 1, width) if side == 0 else range(i):
                    other = (j >= size) | _perpendicular(
                        model, np.maximum(run[:, i], 0), np.maximum(run[:, j], 0)
                    )
                    ok &= other
                ends[:, side, i] = np.where(ok, run[:, i], -1)
        none = np.full(count, -1, dtype=np.int64)
        table = {
            "source": _mirrored(model, np.broadcast_to(d.source, (count, 3)), runs[:, 0]),
            "listener": _mirrored(
                model, np.broadcast_to(listener, (count, 3)), runs[:, 1], back=True
            ),
            "sides": runs,
            "ends": ends,
            "kind": np.full(count, _LEG),
            "plane": none,
            "path": none,
            "at": none,
        }
        part = self._reaching_singles(table, np.arange(count), edge, max_delay_s)
        if part is None:
            return None
        made = self._single_chains(listener, paths, max_delay_s, part, all=True)
        return None if made is None else made[0]

    def _reflection_steps(self, faces, points, p1, p2, listener, distance) -> tuple:
        """What the reflections of the paths over two edges off ``faces`` (W, 3, m) at
        ``points`` (W, 3, m, 3) (before the first edge at ``p1``, between the edges, after
        the second at ``p2``) multiply what the terms share by: the phase of each in the
        bands that add in pressure, and a ground's reflection factor over the whole way
        ``distance`` (W,), from the points before and after it on the path
        (coherent.ground_factors). Each meets its face at the cosine of the leg towards
        it before the first edge, of the leg from it after the second, and between the
        edges of the longer of the two (one vanishes where it reflects at an end of an
        edge). Returns that cosine (W, 3, m) where the reflection's phase is its face's
        absorption's in the bands that add in pressure, NaN elsewhere (as
        EarlyReflections.cosines has them), and the steps in turn, each ``(rows, banded,
        factor)``: ``factor`` multiplies the ways ``rows``, in the bands that add in
        pressure only where ``banded`` (:func:`_apply_steps`)."""
        model, d = self.model, self.d
        count, _, m = faces.shape
        cosines = np.full(faces.shape, np.nan)
        steps = []
        ends = [
            (np.broadcast_to(d.source, (count, 3)), p1),
            (p1, p2),
            (p2, np.broadcast_to(listener, (count, 3))),
        ]
        for run in range(3):
            for place in range(m):
                rows = np.flatnonzero(faces[:, run, place] >= 0)
                if not len(rows):
                    continue
                face = faces[rows, run, place]
                grounds = model.factor_faces(face)
                if not (d.coherent or grounds.any()):
                    continue
                at = points[rows, run, place]
                prior = ends[run][0][rows] if place == 0 else points[rows, run, place - 1]
                last = place + 1 >= m
                later = ends[run][1][rows]
                if not last:
                    more = faces[rows, run, place + 1] >= 0
                    later = np.where(more[:, None], points[rows, run, place + 1], later)
                incoming, outgoing = at - prior, later - at
                if run == 0:
                    leg = incoming
                elif run == 2:
                    leg = outgoing
                else:
                    longer = np.linalg.norm(incoming, axis=1) >= np.linalg.norm(outgoing, axis=1)
                    leg = np.where(longer[:, None], incoming, outgoing)
                normal = model.plane_normal[model.face_plane[face]]
                cosine = np.abs(np.einsum("ij,ij->i", normal, leg)) / np.maximum(
                    np.linalg.norm(leg, axis=1), 1e-300
                )
                if d.coherent:
                    steps.append((rows, True, reflection_phases(model, face, cosine, d.coherent)))
                    cosines[rows[~grounds], run, place] = cosine[~grounds]
                if grounds.any():
                    factor = ground_factors(
                        model,
                        face[grounds],
                        cosine[grounds],
                        distance[rows[grounds]],
                        ends=(prior[grounds], at[grounds], later[grounds]),
                    )
                    steps.append((rows[grounds], False, factor))
        return cosines, steps

    def _steps_size(self, steps, count: int) -> np.ndarray:
        """(count, B, M) the magnitude of what the ``steps`` (:meth:`_reflection_steps`)
        multiply each of ``count`` ways by."""
        d = self.d
        size = np.ones((count, *d.wavenumber.shape))
        for rows, banded, factor in steps:
            if banded:
                size[rows, : d.coherent] *= np.abs(factor)
            else:
                size[rows] *= np.abs(factor)
        return size

    def _own_pieces(self, clusters, listener, paths, singles, doubles, start: int = 0) -> None:
        """Add to ``clusters`` the pieces, in the bands where the paths add in energy, of
        the terms that count of the paths over one edge ``singles`` (:meth:`_singles`)
        and over two ``doubles`` (:meth:`_doubles`) that have terms (either may be
        None), each path's as the edge diffraction makes them
        (:meth:`EdgeDiffraction._chain_pieces`) for the waves of what the path is
        (:meth:`EdgeDiffraction._single_waves`, :meth:`EdgeDiffraction._double_waves`):
        as rows from ``start``, the paths over one edge by their place among
        ``singles``' chains and those over two after all those. Each one's terms keep
        the waves their pieces went to (``keys``). ``paths`` are the specular paths at
        ``listener`` the paths over one edge found their waves' specular paths among."""
        d = self.d
        if singles is not None:
            chains = singles["chains"]
            terms = chains["terms"]
            at = terms["chain"]
            if len(at):
                geometric, diffracted = d._single_waves(
                    listener,
                    paths,
                    chains["edge"][at],
                    chains["phi_s"][at],
                    chains["source_side"][at],
                    chains["planes"][at],
                    terms["found"],
                )
                terms["keys"] = d._chain_pieces(
                    clusters,
                    start + at,
                    terms["waves"],
                    terms["counted"],
                    (terms["kl"],),
                    (terms["angle"],),
                    (terms["lit"],),
                    terms["distance"],
                    geometric,
                    (diffracted,),
                )
            start += len(chains["edge"])
        if doubles is not None:
            chains = doubles["chains"]
            terms = chains["terms"]
            if terms:
                at = terms["chain"]
                geometric, diffracted = d._double_waves(
                    terms["e1"], terms["e2"], terms["phi_s1"], terms["phi_12"], chains["planes"][at]
                )
                terms["keys"] = d._chain_pieces(
                    clusters,
                    start + at,
                    terms["waves"],
                    terms["counted"],
                    (terms["kl1"], terms["kl2"]),
                    (terms["angle1"], terms["angle2"]),
                    (terms["lit1"], terms["lit2"]),
                    terms["distance"],
                    geometric,
                    diffracted,
                    names=self._way_names(chains["key"], at) if d.edge_paths else None,
                )

    def _way_names(self, keys: dict, chain: np.ndarray) -> list:
        """The names of the ways of paths over edges (EdgeDiffraction._chain_pieces), each
        the way of the path ``chain`` (W,) whose key ``keys`` (its edges, planes and tau,
        one for each path) holds (:func:`~acoustic_spaces.engine.diffraction.way_names`)."""
        own = {name: keys[name][chain] for name in ("edges", "planes", "tau")}
        own["ok"] = np.ones(len(chain), dtype=bool)
        return way_names(own, chain)

    def _chain_terms(self, listener, paths: EarlyReflections, max_delay_s) -> dict:
        """With edge_paths, the terms of :meth:`terms` at ``listener`` (``paths``, the
        specular paths there, up to ``max_delay_s``): the paths over one edge and over two
        in their own geometry (:meth:`_singles`, :meth:`_doubles`) that the edge
        diffraction leaves to this, those it did not evaluate (its record,
        EdgeDiffraction.chains) and, over one edge, not of its kinds (:meth:`covered`),
        which it alone evaluates; only those are evaluated here. So are the paths over one
        edge that the paths over two edges continue and neither module looks for
        (:meth:`_lower_singles`), and the closure of the paths over two edges by the paths
        over three that carry their cuts (:meth:`_closure`). Each such path with a term
        that counts is one row (:meth:`_single_rows`, :meth:`_rows_over_one_edge`,
        :meth:`_double_rows`, :meth:`_closure_rows`).
        Returns, for :meth:`join`,
        ``listener``, ``floor`` (:meth:`_floor`) and ``count``, and with rows, for each
        whether it is the closure's (``closure``, which floor_weights fades in narrower), its
        first edge ``edge``, its number of reflections ``order``, its own length
        ``distance``, ``energy`` (n, bands: in the bands that add in pressure; the others
        come from its pieces) and, with such bands, ``spectrum``, as EarlyReflections has
        them; its own ``points``, ``faces`` and ``cosines`` (lists); and ``pieces``, each
        the ``rows`` of a block of them and the rest of what EdgeDiffraction._chain_pieces
        takes for them (``chain_pieces``)."""
        floor = self._floor(listener)
        out = {"listener": listener, "floor": floor, "count": 0}
        singles = self._singles_at(listener, paths, max_delay_s)
        doubles = self._doubles(listener, paths, max_delay_s, singles)
        self._listener_paths = None  # the candidate paths here are not asked for again
        lower = None if singles is None else singles.get("lower")
        parts = [
            self._single_rows(listener, paths, singles),
            None if lower is None else self._rows_over_one_edge(listener, paths, lower),
            self._double_rows(listener, doubles),
        ]
        closure = self._closure(listener, singles, doubles, max_delay_s)
        parts = [part for part in parts if part is not None]
        last = len(parts)
        if closure is not None:
            parts.append(closure)
        if not parts:
            return out
        offset = np.cumsum([0] + [len(part["edge"]) for part in parts])
        out["closure"] = np.arange(offset[-1]) >= offset[last]
        for key in ("edge", "order", "distance", "energy", "spectrum"):
            if key != "spectrum" or self.d.coherent:
                out[key] = np.concatenate([part[key] for part in parts])
        for key in ("points", "faces", "cosines"):
            out[key] = [value for part in parts for value in part[key]]
        out["pieces"] = [
            dict(piece, rows=piece["rows"] + start)
            for part, start in zip(parts, offset[:-1], strict=True)
            for piece in part["pieces"]
        ]
        out["count"] = int(offset[-1])
        return out

    def _recorded(self, name: str, keys: dict) -> np.ndarray:
        """(N,) whether each path over edges with ``keys`` (its edges, planes and tau, as
        :func:`~acoustic_spaces.engine.edge_paths.chain_keys` gives them) is among those
        the edge diffraction evaluated last (EdgeDiffraction.chains' ``name``: "single"
        or "double")."""
        chains, count = self.d.chains, len(keys["edges"])
        record = None if chains is None else chains.get(name)
        if record is None:
            return np.zeros(count, dtype=bool)
        asked = dict(keys, ok=np.ones(count, dtype=bool))
        return edge_paths.find(asked, record["key"]) >= 0

    def _tried(self, keys: dict) -> np.ndarray:
        """(N,) whether the edge diffraction tried the path over one edge with each of
        ``keys`` (its edges, planes and tau) last, there or not: one of its own
        enumeration (EdgeDiffraction.chains' "tried", by their keys, which it gives with
        edge_paths)."""
        return self._tried_rows(keys) >= 0

    def _tried_rows(self, keys: dict, there: bool = False) -> np.ndarray:
        """(N,) the row in the edge diffraction's record of the paths over one edge it
        tried last (EdgeDiffraction.chains' "tried") of the path with each of ``keys``
        (its edges, planes and tau), or -1 where it did not try it (:meth:`_tried`);
        with ``there``, of one it found there (whatever became of it then: evaluated,
        left out as behind a face of its edge, or on a way with edges in a row), or -1."""
        chains, count = self.d.chains, len(keys["edges"])
        record = None if chains is None else chains.get("tried")
        if record is None or not len(record["edge"]):
            return np.full(count, -1, dtype=np.int64)
        known = record["key"]
        if there:
            known = dict(known, ok=known["ok"] & (record["fate"] != _NOT_THERE))
        asked = dict(keys, ok=np.ones(count, dtype=bool))
        return edge_paths.find(asked, known)

    def _theirs(self, planes: np.ndarray, keys: dict) -> np.ndarray:
        """(N,) whether the edge diffraction evaluates each path over one edge off
        ``planes`` (N, 2, m: those before the edge and those after it, as
        :meth:`_singles` has them) with ``keys`` (its edges, planes and tau): those of
        its kinds (:meth:`covered`) that it tried (:meth:`_tried`), whatever became of
        them there (one it leaves out as behind a face of its edge,
        EdgeDiffraction._in_front, stays out), and those in its record
        (:meth:`_recorded`). A path of its kinds that it never tried is evaluated here."""
        sides = np.sum(planes >= 0, axis=2)
        theirs = self.covered(sides[:, 0], sides[:, 1]) & self._tried(keys)
        return theirs | self._recorded("single", keys)

    def _rows_of(self, pressure, distance) -> tuple[np.ndarray, np.ndarray | None]:
        """The ``energy`` (n, bands; in the bands that add in pressure) and ``spectrum``
        of paths over edges with the ``pressure`` (n, B, M), ``distance`` (n,) long, as
        the edge diffraction gives its own (EdgeDiffraction._single)."""
        d = self.d
        energy = np.zeros((len(pressure), d.wavenumber.shape[0]))
        energy[:, : d.coherent] = np.mean(np.abs(pressure[:, : d.coherent]) ** 2, axis=2)
        return energy, d._spectrum(pressure, distance)

    def _single_rows(self, listener, paths: EarlyReflections, singles: dict | None) -> dict | None:
        """The rows of :meth:`_chain_terms` of the paths over one edge ``singles`` (from
        :meth:`_singles`; ``paths`` are the specular paths at ``listener`` their waves'
        paths were found among): :meth:`_rows_over_one_edge` of their chains; None where
        there are none."""
        if singles is None:
            return None
        return self._rows_over_one_edge(listener, paths, singles["chains"])

    def _rows_over_one_edge(self, listener, paths: EarlyReflections, chains: dict) -> dict | None:
        """The rows of :meth:`_chain_terms` of the paths over one edge ``chains`` (as
        :meth:`_singles` has them; ``paths`` are the specular paths at ``listener``): those
        with terms that the edge diffraction does not evaluate (:meth:`_theirs`), with a
        term that counts; None where none is left. A row's pressure is the sum of its
        path's terms that count; its points are the source, the points it reflects at
        before the edge, its point on the edge, those after it and the listener; its
        pieces are its terms' (one block)."""
        d = self.d
        terms = chains["terms"]
        at = terms["chain"]
        if not len(at):
            return None
        sides = np.sum(chains["planes"][at] >= 0, axis=2)  # (T, 2)
        keys = {name: value[at] for name, value in chains["key"].items()}
        mine = ~self._theirs(chains["planes"][at], keys)
        sel = np.flatnonzero(mine & terms["counted"].any(axis=1))
        if not len(sel):
            return None
        chain = at[sel]
        waves, counted = terms["waves"][sel], terms["counted"][sel]
        distance = terms["distance"][sel]
        pressure = (waves * counted[:, :, None, None]).sum(axis=1)
        energy, spectrum = self._rows_of(pressure, distance)
        source = np.asarray(d.source, dtype=float)
        reflected, on_faces, point = chains["reflected"], chains["faces"], chains["point"]
        points, faces, cosines = [], [], []
        for i, c in zip(sel.tolist(), chain.tolist(), strict=True):
            before, after = sides[i]
            points.append(
                np.vstack(
                    [source, reflected[c, 0, :before], point[c], reflected[c, 1, :after], listener]
                )
            )
            faces.append(np.concatenate([on_faces[c, 0, :before], on_faces[c, 1, :after]]))
            cosines.append(terms["leg_cosines"][: before + after, i].copy())
        pieces = []
        if d.coherent < d.wavenumber.shape[0]:
            geometric, diffracted = d._single_waves(
                listener,
                paths,
                chains["edge"][chain],
                chains["phi_s"][chain],
                chains["source_side"][chain],
                chains["planes"][chain],
                terms["found"][sel],
            )
            given = {
                "waves": waves,
                "counted": counted,
                "kl": (terms["kl"][sel],),
                "angle": (terms["angle"][sel],),
                "lit": (terms["lit"][sel],),
                "distance": distance,
                "geometric": geometric,
                "diffracted": (diffracted,),
            }
            pieces.append({"rows": np.arange(len(sel)), "chain_pieces": given})
        return {
            "edge": chains["edge"][chain],
            "order": sides[sel].sum(axis=1).astype(np.int64),
            "distance": distance,
            "energy": energy,
            "spectrum": spectrum,
            "points": points,
            "faces": faces,
            "cosines": cosines,
            "pieces": pieces,
        }

    def _double_rows(self, listener, doubles: dict | None) -> dict | None:
        """The rows of :meth:`_chain_terms` of the paths over two edges ``doubles`` (from
        :meth:`_doubles`) at ``listener``: those with terms, not in the edge
        diffraction's record, with a term that counts on one of their ways; None where
        none is left. A row's pressure is the sum over its path's ways of the terms that
        count, its length the path's (each way's); its points are the source, the points
        it reflects at before the first edge, its point on the first edge, those between
        the edges, its point on the second edge, those after it and the listener; its
        pieces are its ways' terms' (one block), with one wave of its own (s1 s2) for the
        row."""
        if doubles is None:
            return None
        d, chains = self.d, doubles["chains"]
        terms = chains["terms"]
        if not terms:
            return None
        way_chain = terms["chain"]
        counts = np.zeros(len(chains["edges"]), dtype=bool)
        np.logical_or.at(counts, way_chain, terms["counted"].any(axis=(1, 2)))
        keys = {name: value[way_chain] for name, value in chains["key"].items()}
        keep = np.flatnonzero(counts[way_chain] & ~self._recorded("double", keys))
        if not len(keep):
            return None
        chain, first, row = np.unique(way_chain[keep], return_index=True, return_inverse=True)
        row, first = row.reshape(-1), keep[first]  # each path's first way
        waves, counted = terms["waves"][keep], terms["counted"][keep]
        pressure = np.zeros((len(chain), *d.wavenumber.shape), dtype=complex)
        np.add.at(pressure, row, (waves * counted[..., None, None]).sum(axis=(1, 2)))
        geometry = chains["geometry"]
        distance = geometry["r0"][chain] + geometry["r1"][chain] + geometry["r2"][chain]
        energy, spectrum = self._rows_of(pressure, distance)
        sizes = np.sum(chains["planes"][chain] >= 0, axis=2)  # (R, 3)
        source = np.asarray(d.source, dtype=float)
        reflected, on_faces = geometry["reflected"], geometry["faces"]
        p1, p2 = geometry["p1"], geometry["p2"]
        points, faces, cosines = [], [], []
        for r, (c, w) in enumerate(zip(chain.tolist(), first.tolist(), strict=True)):
            n0, n1, n2 = sizes[r]
            points.append(
                np.vstack(
                    [
                        source,
                        reflected[c, 0, :n0],
                        p1[c],
                        reflected[c, 1, :n1],
                        p2[c],
                        reflected[c, 2, :n2],
                        listener,
                    ]
                )
            )
            faces.append(
                np.concatenate([on_faces[c, 0, :n0], on_faces[c, 1, :n1], on_faces[c, 2, :n2]])
            )
            own = terms["cosines"][w]
            cosines.append(np.concatenate([own[0, :n0], own[1, :n1], own[2, :n2]]))
        pieces = []
        if d.coherent < d.wavenumber.shape[0]:
            geometric, diffracted = d._double_waves(
                terms["e1"][keep],
                terms["e2"][keep],
                terms["phi_s1"][keep],
                terms["phi_12"][keep],
                chains["planes"][way_chain[keep]],
            )
            given = {
                "waves": waves,
                "counted": counted,
                "kl": (terms["kl1"][keep], terms["kl2"][keep]),
                "angle": (terms["angle1"][keep], terms["angle2"][keep]),
                "lit": (terms["lit1"][keep], terms["lit2"][keep]),
                "distance": terms["distance"][keep],
                "geometric": geometric,
                "diffracted": diffracted,
                "names": self._way_names(chains["key"], way_chain[keep]),
            }
            pieces.append({"rows": row, "chain_pieces": given})
        return {
            "edge": chains["edges"][chain, 0],
            "order": sizes.sum(axis=1).astype(np.int64),
            "distance": distance,
            "energy": energy,
            "spectrum": spectrum,
            "points": points,
            "faces": faces,
            "cosines": cosines,
            "pieces": pieces,
        }

    def _group_terms(self, groups: list[tuple[int, dict]], max_delay_s: float) -> list:
        """The terms of the paths of each of ``groups`` (their order and paths, all found
        or all missed), all evaluated together, as :meth:`terms` gathers them; None for a
        group without any."""
        if not groups:
            return []
        table, count = self._table(groups)
        # The event that stops each missed path: the path is kept only where an edge of
        # what stops it explains that (see _explain_many where several events do).
        fail, path, at = table["fail"], table["path"], table["at"]
        stopped = np.zeros((count, max(go["stopped"].shape[1] for _, go in groups)), dtype=bool)
        first = 0
        for _, go in groups:
            n, width = go["stopped"].shape
            stopped[first : first + n, :width] = go["stopped"]
            first += n
        many = stopped.any(axis=1)
        width = stopped.shape[1]
        # Every event that stops each path, which the paths over edges at its other
        # events go on to and no further (see _beyond).
        stops = stopped.copy()
        single = np.flatnonzero((fail >= 0) & ~many[path])
        stops[path[single], fail[single]] = True
        table["stops"] = stops[path]
        # Where several events stop a path: each of them, and each leg next to a
        # reflection off its faces among them.
        leg = table["kind"] == _LEG
        before = leg & (at >= 1) & stopped[path, np.maximum(at - 1, 0)]
        after = leg & (at + 1 < width) & stopped[path, np.minimum(at + 1, width - 1)]
        look = np.where(many[path], stopped[path, at] | before | after, at == fail)
        # The path over an edge at a reflection of a missed path goes along the legs
        # next to it, and is blocked where one of them stops the path: there it takes
        # that leg's terms.
        face = ~leg
        table["free"] = np.column_stack(
            [
                face & stopped[path, np.maximum(at - 1, 0)],
                face & stopped[path, np.minimum(at + 1, width - 1)],
            ]
        )
        parts = self._terms_at(table, np.flatnonzero(look & ~many[path]), False, max_delay_s)
        stop = np.full(count, -1, dtype=np.int64)
        explained_by = []  # the paths times the number of edges, plus the edge
        for part in parts:
            own = part["explains"] & (part["at"] == fail[part["slot"]])
            stop[part["path"][own]] = part["at"][own]
            explained_by.append(part["path"][own] * len(self.edges) + part["edge"][own])
        stop2 = np.full(count, -1, dtype=np.int64)
        across, handed = self._by_image(
            table,
            stop,
            many,
            np.concatenate(explained_by) if explained_by else np.zeros(0, dtype=np.int64),
            max_delay_s,
        )
        parts += across
        skip = np.zeros((count, width), dtype=bool)
        if many.any():
            # Only an edge that explains one of the events can be chosen, so the terms of
            # those edges come first, and the others' only at the events chosen.
            geometry = self._geometry(groups, count, width)
            slots = np.flatnonzero(look & many[path])
            slot, edge = self._may_explain(table, slots, stopped, geometry)
            first = self._terms_of(table, slot, edge, False, max_delay_s)
            first = self._explain_many(first, stopped, geometry, stop, stop2, skip)
            chosen = slots[(at[slots] == stop[path[slots]]) | (at[slots] == stop2[path[slots]])]
            rest, rest_edge = self._pairs(table, chosen)
            known = np.isin(rest * len(self.edges) + rest_edge, slot * len(self.edges) + edge)
            rest = self._terms_of(table, rest[~known], rest_edge[~known], False, max_delay_s)
            parts += first + [dict(part, explains=np.zeros_like(part["explains"])) for part in rest]
        parts = [
            _subset(part, (part["at"] == stop[part["path"]]) | (part["at"] == stop2[part["path"]]))
            for part in parts
        ]
        # Each product of two terms there takes the share its path over both edges
        # carries (_joint_weights).
        keys, weight = None, None
        if (stop2 >= 0).any():
            keys, weight = self._product_weights(parts, stop, stop2, geometry)
        explained = stop >= 0
        table["fail"] = np.where(explained[path], stop[path], fail)
        first = 0
        square = len(self.edges) ** 2
        for _, go in groups:
            n = len(go["fail"])
            go["fail"] = np.where(explained[first : first + n], stop[first : first + n], go["fail"])
            go["fail2"] = np.where(explained[first : first + n], stop2[first : first + n], -1)
            go["joint"] = None
            if keys is not None:
                mine = (keys >= first * square) & (keys < (first + n) * square)
                go["joint"] = (keys[mine] - first * square, weight[mine])
            first += n
        stops = (at == table["fail"]) | (at == stop2[path])
        going = ~stops & ~skip[path, at] & ((table["fail"] < 0) | explained[path])
        face = explained[path] & (table["kind"] == _FACE)
        table["free"] = np.column_stack(
            [
                face & ((table["fail"] == at - 1) | (stop2[path] == at - 1)),
                face & ((table["fail"] == at + 1) | (stop2[path] == at + 1)),
            ]
        )
        passed = self._terms_at(table, np.flatnonzero(going), True, max_delay_s)
        # The leg whose term at an edge a stopping leg took does not take it again.
        parts += [
            _subset(part, ~np.isin(part["slot"] * len(self.edges) + part["edge"], handed))
            for part in passed
        ]
        parts = [part for part in parts if len(part["go"])]
        if not parts:
            return [None] * len(groups)
        t = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
        t = _subset(t, np.argsort(t["group"], kind="stable"))
        bounds = np.searchsorted(t["group"], np.arange(len(groups) + 1))
        return [
            _subset(t, slice(lo, hi)) if hi > lo else None
            for lo, hi in zip(bounds[:-1], bounds[1:], strict=True)
        ]

    def _by_image(self, table, stop, many, explained, max_delay_s) -> tuple[list, np.ndarray]:
        """The terms of the missed paths that one leg stops (``stop``, the event that an
        edge explains at the leg itself, or -1, set in place; ``many`` marks the paths
        that several events stop), past the end of an edge that stands on a plane the
        path reflects off next to the leg and belongs to the sheet that blocks the leg
        (:func:`~acoustic_spaces.engine.diffraction.sheets`): a face of the edge blocks
        it, and the edge explains the stop (see :meth:`_on_face`), or the face that
        blocks it is joined to the edge's faces by no inside corner (the far part of a
        bent or curved barrier, another wall of a building). Each such edge once, but
        not those that explain the leg there (``explained``, the paths times the number
        of edges, plus the edge). The edge goes on there as its image in the plane: the
        path over the image is the path over the edge on the leg on the other side of
        the reflection, where the term is found, and the term is the stopping leg's, in
        that leg's waves, whether or not another edge explains the leg too (a barrier's
        end, past its foot, where its top stops the leg). Also the pairs (the slot times
        the number of edges, plus the edge) of the legs and edges whose terms are taken
        so, which those legs, getting past the edge, do not take again as one more
        event."""
        fail, path, at = table["fail"], table["path"], table["at"]
        legs = np.flatnonzero(table["own"] & (table["kind"] == _LEG))
        width = int(at.max()) + 1
        slot_of = np.full((len(stop), width), -1, dtype=np.int64)
        slot_of[path[legs], at[legs]] = legs
        stopped = legs[(at[legs] == fail[legs]) & ~many[path[legs]]]
        stopped = stopped[table["blocked"][stopped, 0] >= 0]
        slots, edges, of, blocking = [], [], [], []
        for side, step in ((0, -2), (1, 2)):
            for s in stopped.tolist():
                plane, other = int(table["next_to"][s, side]), int(at[s]) + step
                if plane < 0 or not 0 <= other < width or slot_of[path[s], other] < 0:
                    continue
                standing = self._standing_on(plane)
                blocked, point = int(table["blocked"][s, 0]), table["stop_at"][s, 0]
                blocks = self._on_face(
                    standing,
                    np.full(len(standing), blocked),
                    np.broadcast_to(point, (len(standing), 3)),
                )
                face = _face_at(self.model, blocked, point, self.tolerance)
                if self._sheet is None:
                    self._sheet = sheets(self.model)
                sheet = self._sheet[self.edges.face[standing]]
                of_sheet = blocks | ((face >= 0) & np.any(sheet == self._sheet[face], axis=1))
                slots.append(np.full(int(of_sheet.sum()), slot_of[path[s], other]))
                edges.append(standing[of_sheet])
                of.append(np.full(int(of_sheet.sum()), s))
                blocking.append(blocks[of_sheet])
        if not slots:
            return [], np.zeros(0, dtype=np.int64)
        slot, edge, of = np.concatenate(slots), np.concatenate(edges), np.concatenate(of)
        blocking = np.concatenate(blocking)
        key = slot * len(self.edges) + edge
        order = np.argsort(key)
        out, handed = [], []
        taken = explained
        # The path over the edge's image goes on along the stopping leg, which it gets
        # past round the image: clear on to the leg's end, as the path's other legs are.
        unstopped = dict(table, stops=np.zeros_like(table["stops"]))
        for part in self._terms_of(unstopped, slot, edge, False, max_delay_s):
            keep = np.flatnonzero(~part["lit"])
            # The first term of each path and edge, on the dark side of the edge.
            pair = part["path"][keep] * len(self.edges) + part["edge"][keep]
            keep = keep[np.unique(pair, return_index=True)[1]]
            pair = part["path"][keep] * len(self.edges) + part["edge"][keep]
            keep = keep[~np.isin(pair, taken)]
            if len(keep) == 0:
                continue
            part = _subset(part, keep)
            where = order[
                np.searchsorted(key[order], part["slot"] * len(self.edges) + part["edge"])
            ]
            taken = np.concatenate([taken, part["path"] * len(self.edges) + part["edge"]])
            leg = of[where]
            explains = blocking[where]
            stop[part["path"][explains]] = at[leg[explains]]
            handed.append(part["slot"] * len(self.edges) + part["edge"])
            out.append(
                dict(
                    part,
                    slot=leg,
                    at=at[leg],
                    explains=explains,
                    **self._side_mirrors(table, leg),
                )
            )
        return out, np.concatenate(handed) if handed else np.zeros(0, dtype=np.int64)

    def _geometry(self, groups, count: int, width: int) -> dict:
        """What stops the missed paths of ``groups`` (``count`` paths, ``width`` events
        at most), by path: the planes of the reflections, the planes that block the legs
        and where, and the order."""
        k_max = (width - 1) // 2
        planes = np.full((count, max(k_max, 1)), -1, dtype=np.int64)
        blocked = np.full((count, k_max + 1), -1, dtype=np.int64)
        stop_at = np.zeros((count, k_max + 1, 3))
        order = np.zeros(count, dtype=np.int64)
        # The image of the source on the way to each reflection.
        images = np.zeros((count, max(k_max, 1), 3))
        first = 0
        for k, go in groups:
            n = len(go["fail"])
            planes[first : first + n, :k] = go["planes"]
            blocked[first : first + n, : k + 1] = go["blocked"]
            stop_at[first : first + n, : k + 1] = go["stop_at"]
            order[first : first + n] = k
            image = np.broadcast_to(self.d.source, (n, 3))
            for j in range(k):
                images[first : first + n, j] = image
                image = self.model.mirror(image, go["planes"][:, j])
            first += n
        return {
            "planes": planes,
            "blocked": blocked,
            "stop_at": stop_at,
            "order": order,
            "images": images,
        }

    def _stopping(self, path, edge, event, geometry) -> tuple[np.ndarray, np.ndarray]:
        """Whether each ``edge`` explains the stopping ``event`` of its ``path``: a leg
        blocked by a face of it, a reflection off its faces in the plane of a face of it
        with the source side in front of that face, or in a plane it stands on; and
        whether it is the edge of the reflection's face."""
        blocked, planes = geometry["blocked"], geometry["planes"]
        ok = np.zeros(len(edge), dtype=bool)
        face_edge = np.zeros(len(edge), dtype=bool)
        legs = event % 2 == 0
        j = np.flatnonzero(legs)
        ok[j] = self._on_face(
            edge[j], blocked[path[j], event[j] // 2], geometry["stop_at"][path[j], event[j] // 2]
        )
        j = np.flatnonzero(~legs)
        plane = planes[path[j], (event[j] - 1) // 2]
        # A face of the edge in the plane, with the source side in front of it, as the
        # path over the edge takes it (_pressure): not the back of a roof, which is
        # inside the building.
        _, _, phi, _ = self.edges.frame(edge[j], geometry["images"][path[j], (event[j] - 1) // 2])
        n = self.edges.wedge[edge[j]]
        geometric = self._geometric(plane)
        face_edge[j] = ((self._edge_plane[edge[j], 0] == geometric) & (phi < np.pi)) | (
            (self._edge_plane[edge[j], 1] == geometric) & (phi > (n - 1.0) * np.pi)
        )
        ok[j] = face_edge[j] | self._stands(edge[j], plane)
        return ok, face_edge

    def _may_explain(self, table, slots, stopped, geometry) -> tuple[np.ndarray, np.ndarray]:
        """The pairs (event, edge) of :meth:`_pairs` for the events ``slots`` of
        ``table`` with only the edges that explain one of the events that stop the path
        (``stopped``, by path; see :meth:`_stopping`)."""
        path, event = np.nonzero(stopped)
        # The edges with a face in the plane that blocks the leg or that the reflection
        # is in, and those standing on that plane.
        plane = np.where(
            event % 2 == 0,
            geometry["blocked"][path, event // 2],
            geometry["planes"][path, np.maximum(event - 1, 0) // 2],
        )
        index, edge = self._of_planes(plane)
        found = [(path[index], edge, event[index])]
        reflection = np.flatnonzero(event % 2 == 1)
        for p in np.unique(plane[reflection]):
            standing = self._standing_on(int(p))
            rows = reflection[plane[reflection] == p]
            found.append(
                (
                    np.repeat(path[rows], len(standing)),
                    np.tile(standing, len(rows)),
                    np.repeat(event[rows], len(standing)),
                )
            )
        path, edge, event = (np.concatenate(x) for x in zip(*found, strict=True))
        ok, _ = self._stopping(path, edge, event, geometry)
        pairs = np.unique(np.column_stack([path[ok], edge[ok]]), axis=0)
        # Each event with each of those of its path.
        order = np.argsort(table["path"][slots], kind="stable")
        slots = slots[order]
        lo = np.searchsorted(pairs[:, 0], table["path"][slots], side="left")
        count = np.searchsorted(pairs[:, 0], table["path"][slots], side="right") - lo
        within = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
        slot = np.repeat(slots, count)
        edge = pairs[np.repeat(lo, count) + within, 1]
        # As _pairs takes them: at a leg not the edges of the planes at its ends, at a
        # reflection the edges of its plane.
        leg = table["kind"][slot] == _LEG
        ends = self._geometric(table["ends"].reshape(len(table["ends"]), -1)[slot])
        near = np.zeros(len(slot), dtype=bool)
        for side in (0, 1):
            for end in ends.T:
                near |= self._edge_plane[edge, side] == end
        plane = self._geometric(table["plane"][slot])
        mine = (self._edge_plane[edge, 0] == plane) | (self._edge_plane[edge, 1] == plane)
        keep = np.where(leg, ~near, mine)
        return slot[keep], edge[keep]

    def _standing_on(self, plane: int) -> np.ndarray:
        """The edges that stand on ``plane`` (see :meth:`_stands`)."""
        edges = np.arange(len(self.edges))
        return edges[self._stands(edges, np.full(len(edges), plane))]

    def _terms_of(self, table, slot, edge, passes: bool, max_delay_s) -> list:
        """The terms of the pairs of events ``slot`` of ``table`` and ``edge``, in blocks
        of :data:`_BLOCK` pairs."""
        out = []
        for begin in range(0, len(slot), _BLOCK):
            out += self._evaluate(
                table,
                slot[begin : begin + _BLOCK],
                edge[begin : begin + _BLOCK],
                passes,
                max_delay_s,
            )
        return out

    def _explain_many(self, parts, stopped, geometry, stop, stop2, skip) -> list:
        """For the missed paths that several events stop (``stopped``, by path; what
        stops them in ``geometry``, see :meth:`_geometry`): the event or the two events
        that stop them (``stop`` and ``stop2``, set in place) and the events that take
        no terms (``skip``, set in place), from the terms ``parts`` looked at first;
        ``parts`` back with the terms that explain a path marked.

        An edge explains a run of the events (no reflection on its face between them)
        where it stops each: a leg blocked by a face of it, a reflection off its faces in
        the plane of a face of it or in a plane it stands on, where it has its image (a
        corner of a room standing on the floor and under the ceiling). The run is one
        event, the edge's: at the reflection whose face's edge it is, or at the first leg
        in the run or next to it where the path over the edge reaches it on its dark
        side; the run's other events take no terms. Where no edge explains every event
        that stops the path, two may, each a run of them in turn, and the path carries
        the product of their terms. Of the edges that explain a run, the one whose term
        there is strongest is chosen, and of the pairs, the one whose terms' product is
        (as :meth:`_combine` takes the face of the edge whose term is strongest), not the
        first by number: the scene and its mirror image choose alike."""
        order = geometry["order"]
        many = stopped.any(axis=1)
        if not parts:
            return parts
        flat = {key: np.concatenate([part[key] for part in parts]) for key in ("path", "at")}
        flat["edge"] = np.concatenate([part["edge"] for part in parts])
        flat["point"] = np.concatenate([part["point"] for part in parts])
        dark = np.concatenate([~part["lit"] for part in parts])
        strength = np.concatenate([_strength(part["pressure"]) for part in parts])
        rows = np.flatnonzero(many[flat["path"]] & dark)
        explains = np.zeros(len(dark), dtype=bool)

        # Which of its path's stopping events each edge with a term there explains.
        pairs = np.unique(np.column_stack([flat["path"][rows], flat["edge"][rows]]), axis=0)
        path_of, edge_of = pairs[:, 0], pairs[:, 1]
        which, event = np.nonzero(stopped[path_of])
        p, e, ev = path_of[which], edge_of[which], event
        ok, face_edge = self._stopping(p, e, ev, geometry)
        explained = {
            key: (good, own)
            for key, good, own in zip(
                zip(p.tolist(), e.tolist(), ev.tolist(), strict=True),
                ok.tolist(),
                face_edge.tolist(),
                strict=True,
            )
        }
        # The events at which each edge reaches each path on its dark side, the terms, and
        # the strongest of them.
        reached, terms_of, power, strongest = {}, {}, {}, {}
        for i, path, edge, at, term in zip(
            rows.tolist(),
            flat["path"][rows].tolist(),
            flat["edge"][rows].tolist(),
            flat["at"][rows].tolist(),
            strength[rows].tolist(),
            strict=True,
        ):
            reached.setdefault(path, {}).setdefault(edge, set()).add(at)
            terms_of.setdefault((path, edge, at), []).append(i)
            if term > power.get((path, edge, at), -1.0):
                power[(path, edge, at)] = term
                strongest[(path, edge, at)] = i

        def explain(path: int, run: list, edge: int, events: int) -> int:
            """The event of ``edge`` for the stopping events ``run`` of ``path``, -1 if it
            does not explain them all."""
            got = [explained.get((path, edge, at), (False, False)) for at in run]
            if not all(g[0] for g in got):
                return -1
            there = reached[path][edge]
            for at, (_, own) in zip(run, got, strict=True):
                if at % 2 and own and at in there:
                    return at
            for at in range(run[0] - 1, run[-1] + 2):
                if at % 2 == 0 and 0 <= at < events and at in there:
                    return at
            return -1

        def ranked(path: int, run: list, events: int) -> list:
            """The edges that explain the stopping events ``run`` of ``path``, with their
            events and the strength of their terms there: the strongest first, ties by
            the edges' numbers."""
            found = []
            for edge in reached.get(path, {}):
                at = explain(path, run, edge, events)
                if at >= 0:
                    found.append((-power[(path, edge, at)], edge, at))
            return [(edge, at, -minus) for minus, edge, at in sorted(found)]

        chosen_of, pairs, stops_of = {}, [], {}
        for path in np.flatnonzero(many).tolist():
            events = 2 * int(order[path]) + 1
            run_of = []
            runs = 0
            split = False
            for at in range(events):
                if stopped[path, at]:
                    runs += 1 if not run_of or split else 0
                    run_of.append((at, runs))
                    split = False
                elif at % 2:
                    split = True
            stops = [at for at, _ in run_of]
            if runs == 1:
                best = ranked(path, stops, events)[:1]
                if best:
                    chosen_of[path] = [(at, edge, stops) for edge, at, _ in best]
                    continue
            stops_of[path] = stops
            cuts = range(1, len(stops))
            if runs == 2:
                cuts = [next(i for i, (_, r) in enumerate(run_of) if r == 2)]
            for rank, cut in enumerate(cuts):
                one, two = stops[:cut], stops[cut:]
                pairs += [
                    (path, rank, -power_a * power_b, a, b, at_a, at_b, cut)
                    for a, at_a, power_a in ranked(path, one, events)
                    for b, at_b, power_b in ranked(path, two, events)
                    if at_b > at_a and at_b not in one and at_a not in two
                ]
        if pairs:
            # Of the first cut that has pairs, the pair whose product is strongest with
            # the share its path over both edges carries (_joint_weights).
            ends = np.array(
                [(strongest[(p[0], p[3], p[5])], strongest[(p[0], p[4], p[6])]) for p in pairs]
            )
            weight = self._joint_weights(
                np.array([p[0] for p in pairs]),
                flat["point"][ends],
                flat["edge"][ends],
                np.array([(p[5], p[6]) for p in pairs]),
                geometry,
            )
            carried = np.mean(weight**2, axis=(1, 2))
            best = {}
            for pair, share in zip(pairs, carried.tolist(), strict=True):
                key = (pair[1], share * pair[2], *pair[2:7])
                if pair[0] not in best or key < best[pair[0]][0]:
                    best[pair[0]] = (key, pair)
            for path, (_, (_, _, _, a, b, at_a, at_b, cut)) in best.items():
                stops = stops_of[path]
                chosen_of[path] = [(at_a, a, stops[:cut]), (at_b, b, stops[cut:])]
        for path, chosen in chosen_of.items():
            stop[path] = chosen[0][0]
            if len(chosen) == 2:
                stop2[path] = chosen[1][0]
            for at, edge, run in chosen:
                skip[path, run[0] : run[-1] + 1] = True
                skip[path, at] = False
                explains[terms_of[(path, edge, at)]] = True
        out, offset = [], 0
        for part in parts:
            n = len(part["path"])
            mine = many[part["path"]]
            part = dict(part)
            part["explains"] = np.where(mine, explains[offset : offset + n], part["explains"])
            out.append(part)
            offset += n
        return out

    def _joint_weights(self, path, point, edge, events, geometry) -> np.ndarray:
        """(n, B, M) how much of the product of two edges' terms that stand in for a
        missed path its path over both edges carries: the terms' points and edges
        ``point`` (n, 2, 3) and ``edge`` (n, 2), at the events ``events`` (n, 2) of the
        missed paths ``path`` (n,) (what stops the paths in ``geometry``, see
        :meth:`_geometry`).

        Each term is found with the other event's leg straight, as if the path were not
        stopped there, so the product stands for a path that runs from the first edge to
        the second off the planes of the path's reflections between the two events, as
        the image method places its points, and that path may not be. It carries what
        the faces there give back of each of its reflections, and near either of the two
        edges themselves, in the plane of a face it bounds, less: none where the path
        meets the edge, where it would come back to an edge it bends at (between the
        tops of two screens, off the front of one and the back of the other: the waves
        bent back and forth between the tops come later and weaker than such a path, and
        the second order leaves them out), and none at all where it leaves an edge, or
        comes to one, off the plane of a face of it, as the waves the edge bends hold
        its faces' reflections; and on its way from each edge to the other, what each
        plane it passes through leaves free, past the faces there it enters by. Each is
        the magnitude of a Fresnel integral over what the faces hold or leave free, as a
        share of the whole plane's (:meth:`_zone_share`, :meth:`_leg_shares`); it
        changes smoothly as the path and the faces move, and is a half where the path
        meets an edge. Of the orders of the
        reflections off perpendicular planes, which have one image, the one with the
        most is taken, as its points come in that order along the way."""
        n = len(path)
        wavelength = 2.0 * np.pi / self.d.wavenumber  # (B, M)
        out = np.zeros((n, *wavelength.shape))
        if n == 0:
            return out
        model = self.model
        start = point[:, 0] + self.d.offset * self._bisector[edge[:, 0]]
        end = point[:, 1] + self.d.offset * self._bisector[edge[:, 1]]
        # The reflections between the two events: j (from 1) with at_a < 2 j - 1 < at_b.
        planes = geometry["planes"][path]
        j = 2 * np.arange(1, planes.shape[1] + 1) - 1
        between = (j[None] > events[:, :1]) & (j[None] < events[:, 1:])
        between &= np.arange(planes.shape[1])[None] < geometry["order"][path][:, None]
        count = between.sum(axis=1)
        # What a weight depends on: the points, the edges and the planes between.
        keys = [
            (point[i].tobytes(), *edge[i].tolist(), *planes[i][between[i]].tolist())
            for i in range(n)
        ]
        known, fresh = self._joint, {}
        for i, key in enumerate(keys):
            if key not in known and key not in fresh:
                fresh[key] = i
        new = np.array(sorted(fresh.values()), dtype=np.int64)
        flat = wavelength.reshape(-1)
        for m in np.unique(count[new]).tolist():
            rows = new[count[new] == m]
            seqs = planes[rows][between[rows]].reshape(len(rows), m)
            orders = itertools.permutations(range(m)) if m <= _ALL_ORDERS else _swaps(m)
            for order in [tuple(range(m)), *(o for o in orders if o != tuple(range(m)))]:
                ok = np.ones(len(rows), dtype=bool)
                where = np.argsort(order)
                for a in range(m):
                    for b in range(a + 1, m):
                        if where[a] > where[b]:
                            ok &= _perpendicular(model, seqs[:, a], seqs[:, b])
                sel = rows[ok]
                if len(sel) == 0:
                    continue
                weight = self._joint_path(
                    start[sel], end[sel], seqs[ok][:, list(order)], edge[sel], flat
                )
                out[sel] = np.maximum(out[sel], weight.reshape(len(sel), *wavelength.shape))
        for key, i in fresh.items():
            known[key] = out[i].copy()
        for i, key in enumerate(keys):
            out[i] = known[key]
        return out

    def _joint_path(self, start, end, seqs, edge, wavelength) -> np.ndarray:
        """(n, F) :meth:`_joint_weights` of the paths from ``start`` to ``end`` (n, 3),
        just off the points of the edges ``edge`` (n, 2), off the planes ``seqs`` (n, m)
        in that order, at the ``wavelength`` (F,); 0 where the image method has no such
        path."""
        model = self.model
        n, m = seqs.shape
        out = np.zeros((n, len(wavelength)))
        chain = [start]
        for i in range(m):
            chain.append(model.mirror(chain[-1], seqs[:, i]))
        # The end mirrored in the planes after each reflection, the last first.
        back = [end]
        for i in range(m - 1, -1, -1):
            back.insert(0, model.mirror(back[0], seqs[:, i]))
        if m:
            points, possible = _image_points(model, seqs, chain, start, end, self.tolerance)
        else:
            points, possible = np.stack([start, end], axis=1), np.ones(n, dtype=bool)
        # A path that leaves an edge off the plane of a face of it, or comes to one so,
        # is the edge's own: the waves it bends hold its faces' reflections.
        if m:
            geometric = model.geometric_plane[seqs[:, [0, -1]]]
            own = self._edge_plane[edge[:, 0]] == geometric[:, :1]
            own |= self._edge_plane[edge[:, 1]] == geometric[:, 1:]
            possible &= ~own.any(axis=1)
        for i in np.flatnonzero(possible).tolist():
            weight = np.ones(len(wavelength))
            for r in range(m):
                plane, at = int(seqs[i, r]), points[i, r + 1]
                weight *= self._zone_share(
                    plane, at, chain[r][i], back[r + 1][i], edge[i], wavelength
                )
            if weight.max() > 0.0:
                sources = np.stack([c[i] for c in chain])
                targets = np.stack([b[i] for b in back])
                weight *= self._leg_shares(
                    points[i], sources, targets, seqs[i], edge[i], wavelength
                )
            out[i] = weight
        return out

    def _zone_share(self, plane, at, before, after, own, wavelength) -> np.ndarray:
        """(F,) how much of a reflection off ``plane`` at ``at`` from ``before`` to
        ``after`` (the source's image in the planes before and the listener's in those
        after) the faces in the plane's place that it reflects off give back, and less
        near the edges ``own`` (2,) of a face in it (see :meth:`_joint_weights`), at
        each ``wavelength`` (F,): the magnitude of the
        Fresnel integral over those faces, as a share of the whole plane's. The
        integral runs over the Fresnel zones round the reflection, the ellipses where a
        path by way of the plane is u half wavelengths longer than the reflected one
        (:func:`~acoustic_spaces.geometry.outdoor._fresnel_ellipses`), as
        :func:`_level_integral` has it from the exact area of each ellipse that the faces
        cover, so that it changes smoothly as the reflection moves: a half at a straight
        edge through the reflection point, 0.97 for a strip half the first zone wide
        round it, where the share of the zone's area would be 0.61."""
        from acoustic_spaces.geometry.outdoor import _fresnel_ellipses

        model, edges = self.model, self.edges
        normal = model.plane_normal[plane]
        u = np.cross(normal, [1.0, 0.0, 0.0] if abs(normal[0]) < 0.9 else [0.0, 1.0, 0.0])
        u /= np.linalg.norm(u, axis=-1)
        frame = np.stack([u, np.cross(normal, u), normal])  # (3, 3): rows u, v, normal

        def local(p):
            return np.einsum("...j,ij->...i", np.asarray(p, dtype=float) - at, frame)

        inside = self._reflecting_face(plane, at, before) >= 0
        wavelength = np.asarray(wavelength, dtype=float)
        count = len(wavelength)
        levels = _levels()[1:]  # the ellipse of level 0 is the point itself
        height = np.array([model.plane_offset[plane] - np.einsum("i,i->", normal, at)])
        centre, axes = _fresnel_ellipses(
            local(before)[None],
            np.zeros((1, 3)),
            local(after)[None],
            height,
            (wavelength[:, None] * levels[None]).reshape(-1),
        )
        centre = centre[0].reshape(count, len(levels), 2)
        axes = axes[0].reshape(count, len(levels), 2, 2)
        size = np.abs(np.linalg.det(axes))  # (F, J): each ellipse's area over pi
        usable = np.all(size > 0.0, axis=1)
        if not usable.any():
            return np.full(count, float(inside))
        inverse = np.zeros_like(axes)
        inverse[usable] = np.linalg.inv(axes[usable])
        widest = axes[:, -1][usable]
        reach = (
            np.linalg.norm(widest, axis=-2).max()
            + np.linalg.norm(centre[:, -1][usable], axis=-1).max()
        )

        def area(polygons, rows):
            """(r, J + 1) the area of each ellipse of the frequencies ``rows`` that the
            convex polygons (k, s, 2) cover, 0 at level 0."""
            out = np.zeros((len(rows), len(levels) + 1))
            if len(polygons) == 0 or len(rows) == 0:
                return out
            covered = _ellipses_covered(polygons, centre[rows], axes[rows], inverse[rows])
            out[:, 1:] = covered * size[rows]
            return out

        faces = np.flatnonzero(np.isin(model.face_plane, self._in_place(plane)))
        faces = faces[~model.transparent[faces]]
        faces = faces[_reflects_off(model, faces, np.broadcast_to(before, (len(faces), 3)))]
        triangles, sides = self._held(plane, faces, before)
        held = _visible(
            local(triangles)[..., :2],
            local(sides[:, 0])[..., :2],
            local(sides[:, 1])[..., :2],
            np.einsum("sj,ij->si", sides[:, 2], frame)[:, :2],
            reach,
            max(self.tolerance, 1e-9 * reach),
        )
        rows = np.flatnonzero(usable)
        whole = np.zeros((len(rows), len(levels) + 1))
        whole[:, 1:] = np.pi * size[rows]
        given = np.zeros((len(rows), len(levels) + 1))
        for polygons in held:
            given += area(polygons, rows)
        out = np.full(count, float(inside))
        # Near the edges themselves, the path would come back to an edge it bends at:
        # what the faces give back, less what they give back on the side of each edge's
        # face, past a line along the edge as far from the reflection as the edge is.
        # Past the edge, that is the face the edge bounds, whose zone's tail the faces'
        # share holds there and which so counts for nothing (the reflection off the
        # plane past the top of the first of two screens of unequal heights), while
        # another face of the plane further on counts in full. On the face, it is the
        # mirror image of what lies past the edge, as far past the reflection away from
        # the edge as the edge lies in front of it: what the faces give back of the
        # strip that wide on either side of the reflection, none where the reflection
        # meets the edge for a zone of any shape (those of the long waves near a source
        # lie off centre, where a half-plane through the reflection gives back more or
        # less than half) and a face of any extent (a wall that ends at its foot on a
        # ground, where a half-plane taken off would take off too what no face gives
        # back), and all of it a few zones away. Beside an end of the edge, the line
        # lies as far as the end, so that it moves away smoothly.
        regions = []  # each edge's (polygon, normal n, offset c), where n . x >= c
        own = np.unique(own)
        geometric = model.geometric_plane[plane]
        for e in own[self._bounds(own, plane, before)].tolist():
            sides = np.flatnonzero(self._edge_plane[e] == geometric)
            if len(sides) == 0:
                continue
            angle = sides[0] * edges.wedge[e] * np.pi
            into = np.cos(angle) * edges.along[e] + np.sin(angle) * edges.normal[e]
            across = np.einsum("j,ij->i", into, frame)[:2]  # towards the edge's face
            across /= max(float(np.linalg.norm(across, axis=-1)), 1e-300)
            a, b = local(edges.start[e])[:2], local(edges.end[e])[:2]
            run = b - a
            square = float(np.einsum("i,i->", run, run))
            t = -float(np.einsum("i,i->", a, run)) / square if square > 0.0 else 0.0
            gap = float(np.linalg.norm(a + min(max(t, 0.0), 1.0) * run, axis=-1))
            wide = 4.0 * reach * np.array([-across[1], across[0]])
            line, deep = gap * across, 4.0 * reach * across
            polygon = np.stack([line + wide, line - wide, line - wide + deep, line + wide + deep])
            regions.append((polygon, across, gap))
        removed = np.zeros(len(rows), dtype=complex)
        pieces = [p for group in held for p in group]

        def kept(cuts):
            """The level integral of the faces given back on the face side of each of
            the lines ``cuts`` (n, c)."""
            parts = pieces
            for n, c in cuts:
                parts = [q for q in (_clip(p, n, c) for p in parts) if len(q) >= 3]
            by: dict[int, list] = {}
            for q in parts:
                by.setdefault(len(q), []).append(q)
            total = np.zeros((len(rows), len(levels) + 1))
            for qs in by.values():
                total += area(np.stack(qs), rows)
            return _level_integral(total)

        for _, n, c in regions:
            removed += kept([(n, c)])
        if len(regions) == 2:  # what both take off counts once
            removed -= kept([(n, c) for _, n, c in regions])
        out[rows] = np.abs(_level_integral(given) - removed) / np.abs(_level_integral(whole))
        return out

    def _bounds(self, edge: np.ndarray, plane: int, side: np.ndarray) -> np.ndarray:
        """Whether each of ``edge`` bounds a face of it in the place of ``plane`` that a
        path from the side of ``side`` reflects off: ``side`` lies in front of that face
        (as :meth:`_stopping` takes it) and on the edge's open side, not in the inside
        corner of two faces that meet at it (two walls of a channel), where each face
        goes on as the other's image."""
        edge = np.asarray(edge, dtype=np.int64)
        if len(edge) == 0:
            return np.zeros(0, dtype=bool)
        geometric = self.model.geometric_plane[plane]
        _, _, phi, open_side = self.edges.frame(edge, np.broadcast_to(side, (len(edge), 3)))
        n = self.edges.wedge[edge]
        front = ((self._edge_plane[edge, 0] == geometric) & (phi < np.pi)) | (
            (self._edge_plane[edge, 1] == geometric) & (phi > (n - 1.0) * np.pi)
        )
        return front & open_side

    def _held(self, plane: int, faces: np.ndarray, side: np.ndarray):
        """The triangles (f, 3, 3) of ``faces`` (in the place of ``plane``, that a path
        from the side of ``side`` reflects off) and the sides (s, 3, 3) of them that no
        other shares and no edge bounds (:meth:`_bounds`), each as its two ends and the
        unit vector in the plane out of its triangle across it: an inside corner, where
        the face goes on as the image of the face it meets (a wall's foot on the floor,
        the side of a closing wall), or the seam of faces in the plane whose corners do
        not meet."""
        triangles = self.model.room.mesh.triangles[faces]
        if len(faces) == 0:
            return triangles, np.zeros((0, 3, 3))
        p = np.concatenate([triangles[:, i] for i in (0, 1, 2)])
        q = np.concatenate([triangles[:, j] for j in (1, 2, 0)])
        r = np.concatenate([triangles[:, k] for k in (2, 0, 1)])
        ends = np.round(np.stack([p, q], axis=1) / self.tolerance).astype(np.int64)
        ends = np.sort(ends.view([("x", np.int64), ("y", np.int64), ("z", np.int64)]), axis=1)
        _, which, count = np.unique(
            ends.view(np.int64).reshape(len(p), 6), axis=0, return_inverse=True, return_counts=True
        )
        lone = np.flatnonzero(count[which.ravel()] == 1)
        p, q, r = p[lone], q[lone], r[lone]
        _, edge = self._of_planes(np.array([plane]))
        edge = edge[self._bounds(edge, plane, side)]
        bounded = np.zeros(len(p), dtype=bool)
        edges = self.edges
        for e in edge.tolist():
            on = np.ones(len(p), dtype=bool)
            for end in (p, q):
                t, rho = edges.distances(np.full(len(end), e), end)
                on &= (rho <= self.tolerance) & (t >= -self.tolerance)
                on &= t <= edges.length[e] + self.tolerance
            bounded |= on
        p, q, r = p[~bounded], q[~bounded], r[~bounded]
        along = q - p
        inward = r - p
        inward -= (np.einsum("ij,ij->i", inward, along) / np.einsum("ij,ij->i", along, along))[
            :, None
        ] * along
        out = -inward / np.maximum(np.linalg.norm(inward, axis=1), 1e-300)[:, None]
        return triangles, np.stack([p, q, out], axis=1)

    def _leg_shares(self, points, sources, targets, seqs, edge, wavelength) -> np.ndarray:
        """(F,) how much of the legs of a path over two edges (see :meth:`_joint_weights`)
        the faces they pass through leave free, at each ``wavelength`` (F,): its
        ``points`` (m + 2, 3) from just off the first edge of ``edge`` (2,) to just off
        the second, off the planes ``seqs`` (m,), and the first point's image in the
        planes before each leg and the last one's in those after it, ``sources`` and
        ``targets`` (m + 1, 3), between which the path runs straight through that leg.
        Each plane a leg passes through lets by what Kirchhoff's integral over it does,
        the Fresnel integral over the plane less that over its faces there that the leg
        enters by (from their front, or either way where they have a room on both
        sides), as a share of the whole plane's (:func:`_level_integral`, over the
        Fresnel zones round the point where the leg passes, as :meth:`_zone_share` has
        them): all of it where those faces lie clear of the zones, none through the
        middle of a wide face, a half where the leg grazes a straight edge, and next to
        nothing past a face small beside the zones or one the leg runs along. So it
        changes smoothly as the faces move, and a solid counts once, by the face the
        leg enters it by, the faces it leaves by facing away (in a model whose faces
        enclose no room, which has air on both sides of every face, each face of a
        solid the leg passes through counts). The planes of the
        reflections at a leg's ends do not count, nor those of the first edge's faces
        on the first leg or the second edge's on the last, as the path leaves or meets
        them there."""
        from acoustic_spaces.geometry.outdoor import FRESNEL_PATH_DIFFERENCE

        model = self.model
        wavelength = np.asarray(wavelength, dtype=float)
        count = len(wavelength)
        out = np.ones(count)
        solid, centre, radius, place = self._leg_faces()
        if len(solid) == 0:
            return out
        levels = _levels()[1:]  # the ellipse of level 0 is the point itself
        widest = FRESNEL_PATH_DIFFERENCE * float(wavelength.max()) * float(levels[-1])
        legs = len(points) - 1
        for k in range(legs):
            p, q = points[k], points[k + 1]
            if float(np.linalg.norm(q - p, axis=-1)) <= self.tolerance:
                continue
            source, target = sources[k], targets[k]
            # The faces that may reach the zones: those whose bounding sphere meets the
            # ellipsoid of the widest zone round the path's straight line through the leg
            # (semi-axes a along it and b across, which the sphere widens by its radius).
            axis = target - source
            length = float(np.linalg.norm(axis, axis=-1))
            way = axis / max(length, 1e-300)
            a = 0.5 * (length + widest)
            b = 0.5 * np.sqrt(widest * (2.0 * length + widest))
            off = centre - 0.5 * (source + target)
            along = np.einsum("ij,j->i", off, way)
            across = np.maximum(np.einsum("ij,ij->i", off, off) - along**2, 0.0)
            near = along**2 / (a + radius) ** 2 + across / (b + radius) ** 2 <= 1.0
            mine = []
            if k > 0:
                mine.append(seqs[k - 1])
            if k < legs - 1:
                mine.append(seqs[k])
            mine = np.asarray(mine, dtype=np.int64)
            ends = model.geometric_plane[mine].tolist()
            if k == 0:
                ends += self._edge_plane[edge[0]].tolist()
            if k == legs - 1:
                ends += self._edge_plane[edge[1]].tolist()
            near &= ~np.isin(place, ends)
            if not near.any():
                continue
            # What the leg leaves out: past the mirrors at its ends, and inside the edge
            # it leaves or comes to, each as the half-spaces n . x >= c it lies in.
            middle = 0.5 * (p + q)
            hidden = []
            for mirror in mine.tolist():
                n, c = model.plane_normal[mirror], model.plane_offset[mirror]
                front = float(np.einsum("i,i->", n, middle)) >= c
                hidden.append([(-n, -c) if front else (n, c)])
            for e in ([edge[0]] if k == 0 else []) + ([edge[1]] if k == legs - 1 else []):
                inside = []
                for g in self._edge_plane[e].tolist():
                    n, c = model.plane_normal[g], model.plane_offset[g]
                    out_of = float(np.einsum("i,i->", n, self._bisector[e]))
                    if abs(out_of) <= 1e-9:
                        break  # a screen's edge: nothing lies inside it
                    inside.append((-n, -c) if out_of > 0.0 else (n, c))
                else:
                    hidden.append(inside)
            # Of those, the faces in the planes the leg passes through.
            planes = np.unique(place[near])
            normal, offset = model.plane_normal[planes], model.plane_offset[planes]
            hp = np.einsum("ij,j->i", normal, p) - offset
            hq = np.einsum("ij,j->i", normal, q) - offset
            crossed = (hp * hq < 0.0) & (np.abs(hp) > self.tolerance)
            crossed &= np.abs(hq) > self.tolerance
            for i in np.flatnonzero(crossed).tolist():
                faces = solid[near & (place == planes[i])]
                faces = faces[_reflects_off(model, faces, np.broadcast_to(p, (len(faces), 3)))]
                if len(faces) == 0:
                    continue
                at = p + hp[i] / (hp[i] - hq[i]) * (q - p)
                out *= self._passes(planes[i], at, source, target, faces, hidden, wavelength)
                if not out.any():
                    return out
        return out

    def _passes(self, plane, at, source, target, faces, hidden, wavelength) -> np.ndarray:
        """(F,) what the plane ``plane`` lets by of a path from ``source`` to ``target``
        that passes through it at ``at``, with ``faces`` of it in the way (see
        :meth:`_leg_shares`), but for their parts in the regions ``hidden`` (each a list
        of half-spaces (n, c), n . x >= c, it is where all hold), at each ``wavelength``
        (F,)."""
        from acoustic_spaces.geometry.outdoor import _fresnel_ellipses

        model = self.model
        normal = model.plane_normal[plane]
        u = np.cross(normal, [1.0, 0.0, 0.0] if abs(normal[0]) < 0.9 else [0.0, 1.0, 0.0])
        u /= np.linalg.norm(u, axis=-1)
        frame = np.stack([u, np.cross(normal, u), normal])  # (3, 3): rows u, v, normal

        def local(x):
            return np.einsum("...j,ij->...i", np.asarray(x, dtype=float) - at, frame)

        count = len(wavelength)
        levels = _levels()[1:]
        height = np.array([model.plane_offset[plane] - np.einsum("i,i->", normal, at)])
        # _fresnel_ellipses takes a reflection: the source mirrored in the plane, on the
        # target's side, which it mirrors back.
        before = local(source)
        before[2] = 2.0 * height[0] - before[2]
        centre, axes = _fresnel_ellipses(
            before[None],
            np.zeros((1, 3)),
            local(target)[None],
            height,
            (wavelength[:, None] * levels[None]).reshape(-1),
        )
        centre = centre[0].reshape(count, len(levels), 2)
        axes = axes[0].reshape(count, len(levels), 2, 2)
        size = np.abs(np.linalg.det(axes))  # (F, J): each ellipse's area over pi
        triangles = local(model.room.mesh.triangles[faces])[..., :2]
        # A face drawn twice (a wall drawn once for each room) counts once.
        corners = np.round(triangles / self.tolerance).astype(np.int64)  # (f, 3, 2)
        order = np.lexsort((corners[..., 1], corners[..., 0]), axis=-1)
        corners = np.take_along_axis(corners, order[..., None], axis=1)
        _, first = np.unique(corners.reshape(len(faces), 6), axis=0, return_index=True)
        triangles = triangles[np.sort(first)]
        usable = np.all(size > 0.0, axis=1)
        out = np.ones(count)
        if not usable.all():
            out[~usable] = 0.0 if _in_triangles(np.zeros((1, 2)), triangles, 0.0)[0] else 1.0
        if not usable.any():
            return out
        rows = np.flatnonzero(usable)
        reach = (
            np.linalg.norm(axes[rows, -1], axis=-2).max()
            + np.linalg.norm(centre[rows, -1], axis=-1).max()
        )
        close = np.all(triangles.min(axis=1) <= reach, axis=1)
        close &= np.all(triangles.max(axis=1) >= -reach, axis=1)
        polygons = list(triangles[close])
        for region in hidden:
            # n . (at + y_u u + y_v v) >= c in the plane: n2 . y >= c - n . at.
            shadow = [
                (np.einsum("ij,j->i", frame[:2], n), c - float(np.einsum("i,i->", n, at)))
                for n, c in region
            ]
            polygons = [part for x in polygons for part in _outside(x, shadow, self.tolerance)]
        if not polygons:
            return out
        inverse = np.linalg.inv(axes[rows])
        given = np.zeros((len(rows), len(levels) + 1))
        groups: dict[int, list] = {}
        for polygon in polygons:
            groups.setdefault(len(polygon), []).append(polygon)
        for group in groups.values():
            covered = _ellipses_covered(np.stack(group), centre[rows], axes[rows], inverse)
            given[:, 1:] += covered * size[rows]
        whole = np.zeros((len(rows), len(levels) + 1))
        whole[:, 1:] = np.pi * size[rows]
        free = _level_integral(whole)
        out[rows] = np.abs(free - _level_integral(given)) / np.abs(free)
        return out

    def _leg_faces(self):
        """The faces that may stand in a leg's way (:meth:`_leg_shares`): the solid ones,
        the centres (f, 3) and radii (f,) of spheres round them, and their geometric
        planes, worked out once."""
        if self._legs is None:
            model = self.model
            solid = np.flatnonzero(~model.transparent)
            triangles = model.room.mesh.triangles[solid]
            centre = triangles.mean(axis=1)
            radius = np.linalg.norm(triangles - centre[:, None], axis=-1).max(axis=1, initial=0.0)
            self._legs = (solid, centre, radius, model.geometric_plane[model.face_plane[solid]])
        return self._legs

    def _product_weights(self, parts, stop, stop2, geometry) -> tuple[np.ndarray, np.ndarray]:
        """For the paths that two events stop (``stop`` and ``stop2``, by path), the
        weights (K, B, M) of the products of their terms ``parts`` there, one at each
        (:meth:`_joint_weights`, at the points of the strongest term of each edge at
        each), sorted by their keys (K,): (path * E + the edge at the first) * E + the
        edge at the second, for E edges."""
        shape = self.d.wavenumber.shape
        none = (np.zeros(0, dtype=np.int64), np.zeros((0, *shape)))
        if not parts:
            return none
        count = len(self.edges)
        path = np.concatenate([part["path"] for part in parts])
        at = np.concatenate([part["at"] for part in parts])
        edge = np.concatenate([part["edge"] for part in parts])
        point = np.concatenate([part["point"] for part in parts])
        strength = np.concatenate([_strength(part["pressure"]) for part in parts])
        two = stop2[path] >= 0

        def strongest(rows):
            """Of ``rows``, the strongest of each path and edge, by path."""
            rows = rows[np.lexsort((-strength[rows], edge[rows], path[rows]))]
            key = path[rows] * count + edge[rows]
            return rows[np.r_[True, key[1:] != key[:-1]]] if len(rows) else rows

        first = strongest(np.flatnonzero(two & (at == stop[path])))
        second = strongest(np.flatnonzero(two & (at == stop2[path])))
        if len(first) == 0 or len(second) == 0:
            return none
        lo = np.searchsorted(path[second], path[first], side="left")
        many = np.searchsorted(path[second], path[first], side="right") - lo
        if many.sum() == 0:
            return none
        a = np.repeat(first, many)
        within = np.arange(many.sum()) - np.repeat(np.cumsum(many) - many, many)
        b = second[np.repeat(lo, many) + within]
        weight = self._joint_weights(
            path[a],
            np.stack([point[a], point[b]], axis=1),
            np.column_stack([edge[a], edge[b]]),
            np.column_stack([at[a], at[b]]),
            geometry,
        )
        keys = (path[a] * count + edge[a]) * count + edge[b]
        order = np.argsort(keys, kind="stable")
        return keys[order], weight[order]

    def _product_weight(self, joint, ids, path, first, second, t) -> np.ndarray:
        """(n, B, M) the weights of the products of the terms ``first`` and ``second``
        (n,) of ``t``, at the two events that stop their paths ``path`` (n, into
        ``ids``, the rows of the paths in their group), from ``joint`` (the group's
        :meth:`_product_weights`, by the paths' rows); 1 for any not there."""
        out = np.ones((len(first), *self.d.wavenumber.shape))
        if joint is None or len(joint[0]) == 0 or len(first) == 0:
            return out
        keys, weight = joint
        count = len(self.edges)
        key = (ids[path] * count + t["edge"][first]) * count + t["edge"][second]
        where = np.minimum(np.searchsorted(keys, key), len(keys) - 1)
        found = keys[where] == key
        out[found] = weight[where[found]]
        return out

    def _terms_at(self, table: dict, slots: np.ndarray, passes: bool, max_delay_s) -> list:
        """The terms of the events ``slots`` of ``table`` at every edge they may meet, in
        blocks of about :data:`_BLOCK` pairs; ``passes`` says whether the paths get past
        their events."""
        if len(slots) == 0:
            return []
        plane = np.maximum(self._geometric(table["plane"][slots]), 0)
        count = np.where(
            table["kind"][slots] == _LEG,
            len(self.edges),
            self._plane_start[plane + 1] - self._plane_start[plane],
        )
        block = (np.cumsum(count) - count) // _BLOCK
        out = []
        for b in np.unique(block):
            slot, edge = self._pairs(table, slots[block == b])
            out += self._evaluate(table, slot, edge, passes, max_delay_s)
        return out

    def _evaluate(self, table, slot, edge, passes, max_delay_s) -> list[dict]:
        """The terms of the pairs of events ``slot`` of ``table`` and ``edge``, in chunks
        of :data:`_CHUNK` pairs over edges the path reaches in time."""
        d, edges = self.d, self.edges
        src, rcv = table["source"][slot], table["listener"][slot]
        t_s, rho_s = edges.distances(edge, src)
        t_r, rho_r = edges.distances(edge, rcv)
        reach, t_k, r1, r2 = _reach(
            np.zeros(len(edge), dtype=np.int64),
            edges.length[edge],
            t_s,
            rho_s,
            t_r,
            rho_r,
            d.speed_of_sound,
            max_delay_s,
        )
        # Where the path over the edge reaches the end of it that lies in a plane the
        # path may reflect off next to the event, and a face of the plane closes that
        # end (end_fades), that is where the edge meets its image in the plane: the path
        # over either counts, and _pressure gives it to one leg. A face that meets the
        # end from behind (a box's top at the top of its upright edge) does not close it:
        # the edge's terms fade there, and the face's own edges have its reflection.
        end = ~reach & (np.abs(t_k - edges.length[edge]) <= self.tolerance)
        end &= (r1 + r2) / d.speed_of_sound <= max_delay_s
        end &= d.closed[edge, 1]
        rows = np.flatnonzero(end)
        if len(rows):
            ends = table["ends"][slot[rows]].reshape(len(rows), -1)
            point = (
                edges.start[edge[rows]]
                + edges.length[edge[rows], None] * edges.direction[edge[rows]]
            )
            normal = self.model.plane_normal[np.maximum(ends, 0)]  # (n, E, 3)
            offset = self.model.plane_offset[np.maximum(ends, 0)]
            gap = np.abs(np.einsum("nej,nj->ne", normal, point) - offset)
            reach[rows] = np.any((ends >= 0) & (gap <= self.tolerance), axis=1)
        keep = np.flatnonzero(reach & (rho_s > self.tolerance) & (rho_r > self.tolerance))
        out = []
        for begin in range(0, len(keep), _CHUNK):
            sel = keep[begin : begin + _CHUNK]
            part = self._pressure(
                table, slot[sel], edge[sel], t_k[sel], r1[sel], r2[sel], rho_s[sel], passes
            )
            if part is not None:
                out.append(part)
        return out

    def _pressure(self, table, slot, edge, t_k, r1, r2, rho_s, passes) -> dict | None:
        """The terms of the pairs of events ``slot`` of ``table`` and ``edge``, the point
        ``t_k`` along the edge where the path over it reaches it, ``r1`` and ``r2`` from
        the event's source and listener sides: their pressure (P, B, M) relative to
        each path, with the phase of the longer way over the edge; None where none is
        left."""
        d, edges, model = self.d, self.edges, self.model
        _, _, phi_s, in_s = edges.frame(edge, table["source"][slot])
        _, _, phi_r, in_r = edges.frame(edge, table["listener"][slot])
        ok = in_s & in_r
        point = edges.start[edge] + t_k[:, None] * edges.direction[edge]
        n = edges.wedge[edge]
        start, end = table["start"][slot], table["end"][slot]
        leg = table["kind"][slot] == _LEG
        # A missed leg that runs in the plane of a face of the edge, the listener side in
        # the face's plane seen along the edge and the listener beyond the face: that
        # side lies behind the face, as the edge diffraction has it
        # (EdgeDiffraction._in_front).
        if not passes:
            hearer = table["hearer"][slot]
            ok &= ~(leg & _past_face(model, edges, edge, phi_r, phi_s, hearer, self.tolerance))
        # At a leg, the point on the edge on the leg's side of the planes the path over
        # it may reflect off at either end (the side away from the image there), as the
        # path over the edge must be: of the twins either side of a plane the edge
        # crosses (a wall standing on the ground), the one that is there; on the plane
        # itself, the leg after it, or on an edge that does not run along the plane's
        # normal (a barrier's top level with a roof), the leg it stands beside.
        ends = table["ends"][slot]
        images = (table["source"][slot], table["listener"][slot])
        ok &= _on_leg(model, point, images, ends, leg, edges.direction[edge], self.tolerance)
        # At a reflection, the face of the edge in the plane, with the source side in
        # front of it.
        plane = self._geometric(table["plane"][slot])
        front_0 = ~leg & (self._edge_plane[edge, 0] == plane) & (phi_s < np.pi)
        front_n = ~leg & (self._edge_plane[edge, 1] == plane) & (phi_s > (n - 1.0) * np.pi)
        ok &= leg | front_0 | front_n
        column = np.where(leg, 0, np.where(front_0, 1, 2))
        # Each edge counts on its own side of its boundary; exactly on it, on the side
        # the path is on.
        angle = boundary_angles(n, phi_r, phi_s)  # (P, 3)
        lit = (angle > _ON_BOUNDARY) | ((np.abs(angle) <= _ON_BOUNDARY) & passes)
        mine = lit[np.arange(len(edge)), column]
        # A leg that gets past the edge on its dark side has the edge's face across its
        # line there: on the leg itself, as where a strip lies beside it, and not past a
        # plane it reflects off, in the image of the room beyond (a barrier on the ground
        # across the line from the source to the listener's image, where the leg ends on
        # the ground before it): that edge is the next leg's, where it stops the path.
        # That is where the face crosses the line, not where the line comes nearest to
        # the edge: just beside a barrier's foot the two lie either side of the ground.
        if passes:
            dark = np.flatnonzero(ok & leg & ~mine)
            if len(dark):
                crossing = _across_face(
                    images[0][dark], images[1][dark], edges, edge[dark], self._bisector
                )
                at = (images[0][dark], images[1][dark])
                # An edge along a plane's normal is its own image in it (a corner standing
                # on the ground): there the side its point lies on says it all.
                normal = model.plane_normal[np.maximum(ends[dark], 0)]  # (n, 2, m, 3)
                along = np.abs(np.einsum("nsmj,nj->nsm", normal, edges.direction[edge[dark]]))
                tilted = np.where(along > 1.0 - 1e-9, -1, ends[dark])
                ok[dark] &= _on_leg(model, crossing, at, tilted, leg[dark])
        explains = np.zeros(len(edge), dtype=bool)
        if not passes:
            explains = ~mine & self._explains(table, slot, edge)
        # The path over the edge must be clear of everything, from just off the edge in
        # the middle of its open side and just inside its ends, to where it reflects
        # before and after the edge (not the path's own points, which may lie off their
        # faces where it is missed).
        sel = np.flatnonzero(ok)
        if len(sel):
            offset = d.offset
            e = edge[sel]
            along = np.clip(t_k[sel], offset, edges.length[e] - offset) - t_k[sel]
            off_edge = point[sel] + along[:, None] * edges.direction[e]
            off_edge += offset * self._bisector[e]
            images, planes = (table["source"], table["listener"]), ends[sel]
            reflect = [
                _towards(model, point[sel], images[side][slot[sel]], planes[:, side], own)
                for side, own in enumerate((start[sel], end[sel]))
            ]
            clear = _clear_to(
                model,
                np.vstack([off_edge, off_edge]),
                np.vstack([r[0] for r in reflect]),
                np.concatenate([r[1] for r in reflect]),
            )
            clear = [clear[: len(sel)], clear[len(sel) :]]
            # Where they stand in for a missed path, on from there too (see _beyond).
            if not passes:
                for side in (0, 1):
                    where, plane = reflect[side]
                    clear[side] &= self._beyond(
                        table, slot[sel], side, where, plane, images[side][slot[sel]]
                    )
            # Not towards an event that stops a missed path, which blocks it there.
            free = table["free"][slot[sel]]
            sel = sel[(clear[0] | free[:, 0]) & (clear[1] | free[:, 1])]
        if len(sel) == 0:
            return None
        edge, slot, column, n, point = edge[sel], slot[sel], column[sel], n[sel], point[sel]
        r1, r2, rho_s, lit, t_k = r1[sel], r2[sel], rho_s[sel], lit[sel], t_k[sel]
        phi_s, phi_r, explains, leg = phi_s[sel], phi_r[sel], explains[sel], leg[sel]
        angle = angle[sel]
        index = np.arange(len(edge))

        # The term of the event's own boundary, relative to the path; and at a leg, those
        # of the edge's reflections whose paths cannot be, with the source or the
        # listener side behind the face's plane or on it, on their dark side (where a
        # path is found or just missed, its own event has the reflection's term). Only
        # the leg carries them: a reflection near the edge with the same two sides
        # (another path of the same order) would carry them once more. Only a path of a
        # lower order than the highest takes them, as in front of the face's plane the
        # early stage follows its reflection off the face only then. Where the edge
        # diffraction bends the event it has them all, in front of the plane and behind
        # it, and those it has are left as they are.
        wavenumber = d.wavenumber[None]  # (1, B, M)
        sin_beta = np.clip(rho_s / r1, 1e-12, 1.0)
        length_param = r1 * r2 / (r1 + r2) * sin_beta**2
        # Where the edge diffraction's term fades near an end of the edge, it counts
        # whether the term's path is found or not (join).
        near, _ = near_fading_end(d.fades[edge], t_k, edges.length[edge], r1, r2, sin_beta, d.k_min)
        rho_r = r2 * sin_beta
        tol = self.tolerance
        never = np.zeros(len(edge), dtype=bool)
        listener_behind = np.column_stack(
            [never, rho_r * np.sin(phi_r) <= tol, rho_r * np.sin(n * np.pi - phi_r) <= tol]
        )
        behind = listener_behind | np.column_stack(
            [never, rho_s * np.sin(phi_s) <= tol, rho_s * np.sin(n * np.pi - phi_s) <= tol]
        )
        behind[index, column] = False
        behind &= leg[:, None]
        followed = behind & (table["order"][slot] < self._top)[:, None]
        # A reflection's own term without its face's factor, as the path has that
        # already; the others with theirs, and with the share the size of the face leaves
        # where the early stage weakens the reflection for it (the third and later of a
        # path): the reflection it takes over from has that share where it meets the
        # plane.
        factors = np.ones((len(edge), 2, *d.wavenumber.shape), dtype=complex)
        faced = np.flatnonzero(followed.any(axis=1))
        if len(faced):
            factors[faced] = d._face_factors(edge[faced], sin_beta[faced], phi_s[faced])
        if model.surface_size is not None:
            for side in (0, 1):
                rows = np.flatnonzero(followed[:, side + 1])
                if len(rows):
                    share = self._sizes(
                        table,
                        slot[rows],
                        edges.face[edge[rows], side],
                        listener_behind[rows, side + 1],
                    )
                    factors[rows, side] *= share[:, :, None]
        kl = wavenumber * length_param[:, None, None]
        waves = _waves(n, phi_r, phi_s, kl, lit, factors)
        own = waves[index, column]
        others = np.sum(waves * followed[:, :, None, None], axis=1)
        distance = table["distance"][slot]
        detour = r1 + r2 - distance
        common = wedge_prefactor(n[:, None, None], wavenumber, sin_beta[:, None, None])
        common = common * (distance / np.sqrt(r1 * r2 * (r1 + r2)))[:, None, None]
        common = common * np.exp(-1j * wavenumber * detour[:, None, None])
        own, others = common * own, common * others

        # Terms too weak to matter are left out.
        sel = np.flatnonzero(np.abs(own + others).max(axis=(1, 2)) >= _NEGLIGIBLE)
        if len(sel) == 0:
            return None
        # In the bands where the paths add in energy, how much of each term is part of
        # its event's diffracted wave (:mod:`~acoustic_spaces.engine.clusters`): of its
        # own boundary's term, and of the others, which continue reflections that cannot
        # be (a wave of their own) by the rest (see _continued).
        late = slice(d.coherent, None)
        kept = d._continued(kl[sel][:, late], angle[sel], lit[sel], late)  # (P, 3, B, M)
        share = np.sqrt(np.maximum(1.0 - kept**2, 0.0))
        followed_waves = waves[sel][:, :, late] * followed[sel][:, :, None, None]
        followed_waves *= common[sel][:, None, late]
        index = np.arange(len(sel))
        own_share = share[index, column[sel]]
        others_bent = np.sum(share * followed_waves, axis=1)
        others_on = np.sum(np.sqrt(np.maximum(1.0 - share**2, 0.0)) * followed_waves, axis=1)
        edge, slot, column, point, lit = edge[sel], slot[sel], column[sel], point[sel], lit[sel]
        r1, r2, detour, explains = r1[sel], r2[sel], detour[sel], explains[sel]
        return {
            "slot": slot,
            "path": table["path"][slot],
            "group": table["group"][slot],
            "go": table["row"][slot],
            "at": table["at"][slot],
            "covered": table["covered"][slot],
            "edge": edge.astype(np.int64),
            "lit": lit[index, column],
            "near": near[sel],
            "explains": explains,
            "column": column,
            "pressure": own[sel],
            "others": others[sel],
            "share": own_share,
            "others_bent": others_bent,
            "others_on": others_on,
            **self._side_mirrors(table, slot),
            "detour": detour,
            "length": r1 + r2,
            "point": point,
        }

    def _beyond(self, table, slot, side, point, plane, image) -> np.ndarray:
        """Whether the paths over edges at the events ``slot`` of ``table`` (events
        where they stand in for missed paths: that stop them, or legs next to a stopped
        reflection where several events stop them) are clear on their ``side`` (0 the
        source's, 1 the listener's) beyond ``point``, where they first reflect, off
        ``plane`` (-1 where they do not), on the way to ``image`` (their image on that
        side): leg after leg, off the planes the path reflects off there, to the source
        or the listener. A leg of the path over an edge meets other points than the
        path's own, which may lie past the foot of a barrier on the ground they reflect
        off, or behind another obstacle. They go on only up to another event that stops
        the path (``table["stops"]``), whose terms continue them there (a product of
        terms)."""
        model = self.model
        n = len(slot)
        ok = np.ones(n, dtype=bool)
        if n == 0:
            return ok
        stops, own, at = table["stops"][slot], table["own"][slot], table["at"][slot]
        width = stops.shape[1]
        remaining = table["sides"][slot, side].copy()  # (n, K)
        image = np.array(image, dtype=float, copy=True)
        point = np.array(point, dtype=float, copy=True)
        plane = np.array(plane, dtype=np.int64, copy=True)
        # The leg each path over an edge goes along first on this side, then the next.
        leg = at // 2 if side == 0 else (at + 1) // 2
        any_reflection = stops[:, 1::2].any(axis=1)
        step = self.d.offset
        rows_all = np.arange(n)

        def stopping(event: np.ndarray) -> np.ndarray:
            inside = (event >= 0) & (event < width)
            return inside & stops[rows_all, np.clip(event, 0, width - 1)]

        alive = plane >= 0
        while alive.any():
            leg = leg - 1 if side == 0 else leg + 1
            # The reflection it leaves the plane at (other orders of the reflections keep
            # the legs in place, not the reflections: any that stops halts them) and the
            # leg it then goes along.
            reflection = 2 * leg + 1 if side == 0 else 2 * leg - 1
            halt = stopping(2 * leg) | np.where(own, stopping(reflection), any_reflection)
            alive &= ~halt
            rows = np.flatnonzero(alive)
            if len(rows) == 0:
                break
            hit = remaining[rows] == plane[rows, None]
            first = np.argmax(hit, axis=1)
            mark = hit[np.arange(len(rows)), first]
            remaining[rows[mark], first[mark]] = -1
            image[rows] = model.mirror(image[rows], plane[rows])
            ahead = (remaining[rows] >= 0).any(axis=1)
            nxt, nxt_plane = _towards(model, point[rows], image[rows], remaining[rows], image[rows])
            # A path over an edge that meets none of the planes left (there are some):
            # its way on is not this path's, and is left as it is.
            go = ~ahead | (nxt_plane >= 0)
            rows, nxt, nxt_plane = rows[go], nxt[go], nxt_plane[go]
            alive[np.flatnonzero(alive)[~go]] = False
            toward = nxt - point[rows]
            length = np.linalg.norm(toward, axis=1)
            # The ray starts just off the plane the leg leaves: no further along the leg
            # than its middle, where the leg is shorter than twice that (between two
            # planes next to where they meet).
            off = np.minimum(step, 0.5 * length)[:, None]
            start = point[rows] + off * toward / np.maximum(length, 1e-300)[:, None]
            ok[rows] &= _clear(model, start, nxt)
            point[rows], plane[rows] = nxt, nxt_plane
            alive[rows] &= ok[rows] & (nxt_plane >= 0)
        return ok

    def _sizes(self, table, slot, face, listener_side) -> np.ndarray:
        """(n, B) the share of the pressure that the sizes of the faces leave the path
        with one more reflection, off ``face`` (n,), that the wave of ``face`` at the
        leg events ``slot`` of ``table`` takes over from behind the face's plane (on the
        listener's side of the edge where ``listener_side``, else on the source's),
        relative to the path's own: what the early stage weakens that path by (the
        reflections from :attr:`TraceModel.size_from_order` on) where it meets the plane.

        Where the planes of the path between the leg and the listener all stand
        perpendicular to the face's, the path meets the plane last, at the listener, from
        its last reflection; where those between the source and the leg do, first, at
        the source, and its reflection that moves to the first weakened takes that
        weakening. Otherwise it reflects off the face on the leg."""
        model = self.model
        first = model.size_from_order
        n = len(slot)
        k = table["order"][slot]
        j = table["at"][slot] // 2
        plane = model.face_plane[face]
        sides = table["sides"][slot]  # (n, 2, K)
        upright = []
        for s in (0, 1):
            across = _perpendicular(
                model, np.maximum(sides[:, s], 0).reshape(-1), np.repeat(plane, sides.shape[2])
            ).reshape(n, -1)
            upright.append(np.all((sides[:, s] < 0) | across, axis=1))
        out = np.ones((n, len(model.band_hz)))
        last = listener_side & upright[1]
        rows = np.flatnonzero(last & (k + 1 >= first))
        if len(rows):
            out[rows] = self.d._size_share(
                face[rows], table["last"][slot[rows]], table["hearer"][slot[rows]]
            )
        moved = table["moved"][slot]
        rows = np.flatnonzero(~listener_side & upright[0] & (moved >= 0))
        if len(rows):
            out[rows] = self.d._size_share(
                moved[rows], table["moved_from"][slot[rows]], table["moved_at"][slot[rows]]
            )
        rows = np.flatnonzero(~np.where(listener_side, upright[1], upright[0]) & (j + 1 >= first))
        if len(rows):
            far = np.where(
                listener_side[rows, None],
                table["listener"][slot[rows]],
                table["source"][slot[rows]],
            )
            out[rows] = self.d._size_share(face[rows], table["start"][slot[rows]], far)
        return out

    def _combine(self, listener, go: dict, k: int, t: dict, floor: float) -> dict:
        """The paths over the edges for the terms ``t`` of the paths ``go``: each term
        with its share of its path's product over the events (see the module notes),
        less what the edge diffraction adds for it; without those that :meth:`join`
        would leave out, under ``floor`` in every band and with no cross terms."""
        d, edges = self.d, self.edges
        wavenumber = d.wavenumber  # (B, M)
        ids, path = np.unique(t["go"], return_inverse=True)
        path = path.reshape(-1)
        fail, fail2 = go["fail"][ids], go["fail2"][ids]
        missed, two = fail >= 0, fail2 >= 0
        events = 2 * k + 1
        # The edge diffraction adds a term where it bends the event: on the lit side where
        # the path is found, on the dark side where it is not (and near an end that fades,
        # either way); and the terms of
        # reflections that cannot be that the fade takes. It does so wherever it has the
        # path over the edge: without its paths, at the event that stops a missed path
        # (at the others its paths over the edge are stopped there too, and where two
        # events stop the path, at neither).
        first = t["at"] == fail[path]
        second = t["at"] == fail2[path]
        stops = first | second
        if self._bent is None:
            bent = t["covered"] & (~missed[path] | (stops & ~two[path]))
            bent_row = np.full(len(path), -1, dtype=np.int64)
        else:
            bent_row = self._has_bent(go["planes"][ids][path], t)
            bent = t["covered"] & (bent_row >= 0)
        added = bent & ((t["lit"] != missed[path]) | t["near"])
        term = t["pressure"] + t["others"]
        less = added.astype(float)[:, None, None] * t["pressure"]
        less += bent.astype(float)[:, None, None] * t["others"]
        # The paths' own energy, and the faces they reflect off: a path that reflects off
        # its faces takes the face of the edge whose term explains that most.
        faces = go["faces"][ids].copy()
        if "energy" in go:
            energy = go["energy"][ids]
            spectrum = None if go["spectrum"] is None else go["spectrum"][ids]
            cosines = None if go["cosines"] is None else go["cosines"][ids]
        else:
            stopping = t["explains"] & stops & (t["at"] % 2 == 1)
            strength = _strength(t["pressure"])
            order = np.lexsort((strength, path))
            order = order[stopping[order]]
            if len(order):
                last = np.r_[path[order][1:] != path[order][:-1], True]
                best = order[last]
                face = edges.face[t["edge"][best], np.where(t["column"][best] == 1, 0, 1)]
                faces[path[best], (t["at"][best] - 1) // 2] = face
            # A reflection off its faces next to the leg that stops the path: the face in
            # its plane's place nearest to it that it reflects off, coming from the side
            # of the source's image in the planes before.
            for i, j in zip(*np.nonzero(faces < 0), strict=True):
                planes = go["planes"][ids[i]]
                side = np.array(self.d.source, dtype=float)[None]
                for before in planes[:j]:
                    side = self.model.mirror(side, np.array([before]))
                faces[i, j] = _nearest_face(
                    self.model, self._in_place(int(planes[j])), go["points"][ids[i], j + 1], side[0]
                )
            energy, spectrum, cosines = self._energy(listener, go, k, ids, faces)
        # Each event's terms take the product of the events before it, the one that
        # stops a missed path first; where two events stop it, the first takes the
        # second's terms, and the second's terms take none. Each product of terms is a
        # path of its own, which arrives later by the detours of all its terms; in the
        # bands where paths add in energy, a term takes the events it passes as one.
        coherent = d.coherent
        heads = [np.flatnonzero(t["at"] == event) for event in range(events)]
        passing = ~missed[path] | ~stops
        # The most that the events after each can make of a term's pressure in the
        # coherent bands. A product with nothing in the bands where paths add in energy
        # (where it would take cross terms) that stays under the floor with that is one
        # that :meth:`join` would leave out, and so are the products made from it.
        size = np.abs(term[:, :coherent]).max(axis=2)  # (T, coherent)
        most = np.ones((len(ids), events, coherent))
        np.maximum.at(most, (path, t["at"]), size)
        later = np.ones_like(most)
        for event in range(events - 2, -1, -1):
            later[:, event] = later[:, event + 1] * most[:, event + 1]
        loudest = energy[:, :coherent]
        if spectrum is not None:
            loudest = loudest * np.abs(spectrum).max(axis=2) ** 2
        all_coherent = coherent == wavenumber.shape[0]

        def heard(which, q, event, only_coherent):
            """Which products of the rows ``which`` with the terms ``q`` at ``event`` may
            reach the floor: first by the largest of each, then as they are."""
            if not (only_coherent or all_coherent):
                return np.ones(len(which), dtype=bool)
            r = row[which]
            mine = path[r]
            bound = size[r] * top[which] * size[q] * later[mine, event]
            sel = np.flatnonzero((bound**2 * loudest[mine]).max(axis=1, initial=0.0) >= floor)
            r, mine = r[sel], mine[sel]
            p = term[r, :coherent] * factor[which[sel], :coherent] * term[q[sel], :coherent]
            if spectrum is not None:
                p = p * spectrum[mine]
            level = np.mean(np.abs(p) ** 2, axis=2) * energy[mine, :coherent]
            out = np.zeros(len(which), dtype=bool)
            out[sel] = (level * later[mine, event] ** 2).max(axis=1, initial=0.0) >= floor
            return out

        # In the bands where the paths add in energy the products of terms are not
        # followed one by one: each term takes the events it passes as one, and the stop
        # terms it takes (``stop``) are kept for its pieces (_pieces).
        late = slice(coherent, None)
        row = np.flatnonzero(~second)
        factor, detour = np.ones_like(term[row, :coherent]), t["detour"][row]
        top = np.ones((len(row), coherent))  # the largest of each factor
        plain = np.ones(len(row), dtype=bool)
        stop = np.full((len(row), 2), -1, dtype=np.int64)
        alone = np.zeros(len(row), dtype=bool)  # products of terms in the coherent bands
        for event in range(events):
            need = (event == fail[path]) & ~stops | (event == fail2[path]) & ~second
            pairs = _pairs(path, row, need[row], heads[event])
            if pairs is not None:
                which, q = pairs
                kept = heard(which, q, event, False)
                which, q = which[kept], q[kept]
                keep = np.flatnonzero(~need[row])
                taken = stop[which]
                at_first = event == fail[path[row[which]]]
                taken[:, 0] = np.where(at_first, q, taken[:, 0])
                taken[:, 1] = np.where(at_first, taken[:, 1], q)
                # A term at the second stop takes the share of its product with the
                # term at the first (the row's own, or the one it took there).
                taken_term = term[q, :coherent]
                then = np.flatnonzero(~at_first)
                if len(then) and go.get("joint") is not None:
                    own = t["at"][row[which[then]]] == fail[path[row[which[then]]]]
                    one = np.where(own, row[which[then]], taken[then, 0])
                    share = self._product_weight(go["joint"], ids, path[q[then]], one, q[then], t)
                    taken_term = taken_term.copy()
                    taken_term[then] *= share[:, :coherent]
                row = np.concatenate([row[keep], row[which]])
                factor = np.concatenate([factor[keep], factor[which] * taken_term])
                top = np.concatenate([top[keep], top[which] * size[q]])
                detour = np.concatenate([detour[keep], detour[which] + t["detour"][q]])
                plain = np.concatenate([plain[keep], np.zeros(len(which), dtype=bool)])
                stop = np.concatenate([stop[keep], taken])
                alone = np.concatenate([alone[keep], alone[which]])
            may = passing & (t["at"] > event) & (event != fail[path]) & (event != fail2[path])
            sel = np.flatnonzero(may[row])
            if len(sel) == 0 or not coherent:
                continue
            pairs = _pairs(path, row, may[row], heads[event])
            if pairs is not None:
                which, q = pairs
                kept = heard(which, q, event, True)
                which, q = which[kept], q[kept]
                more = factor[which] * term[q, :coherent]
                big = np.abs(term[row[which], :coherent] * more).max(axis=(1, 2)) >= _NEGLIGIBLE
                which, q, more = which[big], q[big], more[big]
                row = np.concatenate([row, row[which]])
                factor = np.concatenate([factor, more])
                top = np.concatenate([top, top[which] * size[q]])
                detour = np.concatenate([detour, detour[which] + t["detour"][q]])
                plain = np.concatenate([plain, np.zeros(len(which), dtype=bool)])
                stop = np.concatenate([stop, stop[which]])
                alone = np.concatenate([alone, np.ones(len(which), dtype=bool)])
        pressure = term[row, :coherent] * factor
        factor = top = None  # heard() is done with them
        # What the edge diffraction adds comes off each term once, at its own detour.
        pressure[plain] -= less[row[plain], :coherent]
        own_row = np.zeros(len(path), dtype=bool)
        own_row[row[plain]] = True
        rows = np.flatnonzero(bent & ~own_row)
        less_only = np.concatenate([np.zeros(len(row), dtype=bool), np.ones(len(rows), dtype=bool)])
        plain = np.concatenate([plain, np.zeros(len(rows), dtype=bool)])
        stop = np.concatenate([stop, np.full((len(rows), 2), -1, dtype=np.int64)])
        alone = np.concatenate([alone, np.zeros(len(rows), dtype=bool)])
        row = np.concatenate([row, rows])
        detour = np.concatenate([detour, t["detour"][rows]])
        pressure = np.concatenate([pressure, -less[rows, :coherent]])
        mine, at = path[row], t["at"][row]

        bands = wavenumber.shape[0]
        out_energy = np.zeros((len(row), bands))
        out_spectrum = None
        if coherent:
            p = pressure if spectrum is None else spectrum[mine] * pressure
            out_energy[:, :coherent] = energy[mine, :coherent] * np.mean(np.abs(p) ** 2, axis=2)
            # Relative to the path over the edge, which arrives detour metres later.
            p = p * np.exp(1j * wavenumber[None, :coherent] * detour[:, None, None])
            level = np.sqrt(np.mean(np.abs(p) ** 2, axis=2, keepdims=True))
            out_spectrum = np.where(level > 0.0, p / np.where(level > 0.0, level, 1.0), 1.0)
            del p, level
        del pressure
        # Each row's pieces in the waves of the bands where the paths add in energy; a
        # row with any is kept for them, the others only where they reach the floor.
        heard_late = ~alone & (energy[mine, late].max(axis=1, initial=0.0) > 0.0)
        keep = np.flatnonzero((out_energy.max(axis=1) >= floor) | heard_late)
        row, at, mine, detour = row[keep], at[keep], mine[keep], detour[keep]
        plain, stop, less_only, heard_late = (
            plain[keep],
            stop[keep],
            less_only[keep],
            heard_late[keep],
        )
        distance = t["length"][row] + detour - t["detour"][row]
        out = {
            "edge": t["edge"][row],
            "order": np.where(at % 2 == 0, k, k - 1).astype(np.int64),
            "distance": distance,
            "energy": out_energy[keep],
            "spectrum": None if out_spectrum is None else out_spectrum[keep],
            "pieces": [],
            # For the points of the paths over the edges that join keeps (_points): each
            # row's path, and the points, faces and cosines of the paths.
            "k": k,
            "at": at,
            "point": t["point"][row],
            "path": mine,
            "path_points": go["points"][ids],
            "path_faces": faces,
            "path_cosines": cosines,
        }
        # The pieces of a room of many facets take gigabytes: what made the rest goes first.
        del out_energy, out_spectrum
        if coherent < bands:
            out["pieces"] = self._pieces(
                go,
                ids,
                k,
                t,
                (row, mine, stop, plain, less_only, heard_late),
                (added, bent, passing),
                distance,
                energy,
            )
        return out

    def _pieces(self, go, ids, k, t, rows, terms, distance, energy) -> list[dict]:
        """The pieces of the ``rows`` (terms ``row`` of the paths ``mine`` of ``go``
        (``ids``, of order ``k``), with the stop terms ``stop``) that are ``heard`` in the
        waves of the bands where the paths add in energy
        (:mod:`~acoustic_spaces.engine.clusters`): a term continues its path's geometric
        wave by c and is part of its event's diffracted wave by s, and a product of terms
        continues the path where all its terms do, is part of the diffracted wave of an
        event where that event's term is and the others continue the path, and is a wave
        of its own otherwise; the events the term's path gets past before it count as
        terms of the product alike. The others (the reflections that cannot be) continue
        waves of their own. ``plain`` rows are the term alone, from which what the edge diffraction
        adds comes off, which is all that ``less_only`` rows are. In :meth:`join` the
        pieces join the waves of the paths and of the edge diffraction's."""
        row, mine, stop, plain, less_only, heard = rows
        added, bent, passing = terms
        d = self.d
        events = 2 * k + 1
        late = slice(d.coherent, None)
        wavenumber = d.wavenumber[late]
        fail, fail2 = go["fail"][ids], go["fail2"][ids]
        image, mirror, with_faces = go["image"][ids], go["mirror"][ids], go["with_faces"][ids]
        # Each event's terms together, parted as each term is (see parts below): what
        # continues the path, what is part of the event's diffracted wave, the rest; and
        # the mirrors of the diffracted wave.
        on_path = np.unique(t["go"], return_inverse=True)[1].reshape(-1)
        term = t["pressure"][:, late]
        # One row for each event of a path that has terms there (``at_cell``), and a last
        # row for those that have none.
        cells, cell = np.unique(on_path * events + t["at"], return_inverse=True)
        cell = cell.reshape(-1)
        at_cell = np.full((len(ids), events), len(cells), dtype=np.int64)
        at_cell[cells // events, cells % events] = np.arange(len(cells))
        shape = (len(cells) + 1, *term.shape[1:])
        event_parts = [np.zeros(shape, dtype=complex) for _ in range(3)]
        for total, value in zip(
            event_parts,
            (
                np.sqrt(np.maximum(1.0 - t["share"] ** 2, 0.0)) * term,
                t["share"] * term + t["others_bent"],
                t["others_on"],
            ),
            strict=True,
        ):
            np.add.at(total, cell, value)
        event_cont, event_bent, event_on = event_parts
        sides = []
        for name in ("source_mirror", "listener_mirror"):
            side = np.zeros((len(cells) + 1, t[name].shape[1]), dtype=np.int64)
            side[cell] = t[name]
            sides.append(side)
        out = []
        sel = np.flatnonzero(heard)
        for begin in range(0, len(sel), _CHUNK * 4):
            r = sel[begin : begin + _CHUNK * 4]
            q0, path = row[r], mine[r]

            def parts(q):
                """The continuation, the diffracted part and the sum of the parts of the
                terms ``q`` (-1: none, a factor of 1 that continues the path)."""
                has, q = q >= 0, np.maximum(q, 0)
                own = t["pressure"][q][:, late]
                share = t["share"][q]
                cont = np.sqrt(np.maximum(1.0 - share**2, 0.0)) * own
                bent_part = share * own + t["others_bent"][q]
                whole = cont + bent_part + t["others_on"][q]
                cont[~has], bent_part[~has], whole[~has] = 1.0, 0.0, 1.0
                return cont, bent_part, whole

            g0, d0, w0 = parts(q0)
            g1, d1, w1 = parts(stop[r, 0])
            g2, d2, w2 = parts(stop[r, 1])
            # The term at the second stop takes the share of its product with the term
            # at the first (see _combine).
            second = np.flatnonzero(stop[r, 1] >= 0)
            if len(second) and go.get("joint") is not None:
                own = t["at"][q0[second]] == fail[path[second]]
                one = np.where(own, q0[second], stop[r[second], 0])
                share = self._product_weight(
                    go["joint"], ids, path[second], one, stop[r[second], 1], t
                )[:, late]
                g2[second] *= share
                d2[second] *= share
                w2[second] *= share
            # The events each term passes: what of them continues the path (keep), and
            # all of them (whole); what of each is part of its diffracted wave, which the
            # others continue, is a piece of that wave (bent_at).
            passed = []
            keep, whole = np.ones_like(g0), np.ones_like(g0)
            for event in range(events):
                on = passing[q0] & (t["at"][q0] > event)
                on &= (event != fail[path]) & (event != fail2[path])
                if on.any():
                    passed.append((event, on))
                    there = at_cell[path[on], event]
                    keep[on] *= 1.0 + event_cont[there]
                    whole[on] *= 1.0 + event_cont[there] + event_bent[there] + event_on[there]
            mid = g1 * g2
            geometric = g0 * mid * keep
            diffracted = [d0 * mid * keep, g0 * d1 * g2 * keep, g0 * g1 * d2 * keep]
            bent_at = []
            for event, on in passed:
                others = np.ones_like(g0)
                for other, there in passed:
                    if other != event:
                        others[there] *= 1.0 + event_cont[at_cell[path[there], other]]
                part = np.zeros_like(g0)
                part[on] = (g0 * mid * others)[on] * event_bent[at_cell[path[on], event]]
                bent_at.append((event, on, part))
            rest = w0 * w1 * w2 * whole - geometric - sum(diffracted)
            for _, _, part in bent_at:
                rest = rest - part
            # What the edge diffraction adds, off the term's own pieces.
            off = plain[r] | less_only[r]
            if off.any():
                q = q0[off]
                own = t["pressure"][q][:, late]
                share = t["share"][q]
                a = added[q].astype(float)[:, None, None]
                b = bent[q].astype(float)[:, None, None]
                cont = np.sqrt(np.maximum(1.0 - share**2, 0.0)) * own
                only = less_only[r][off][:, None, None]
                geometric[off] = np.where(only, 0.0, geometric[off]) - a * cont
                diffracted[0][off] = np.where(only, 0.0, diffracted[0][off]) - (
                    a * share * own + b * t["others_bent"][q]
                )
                rest[off] = np.where(only, 0.0, rest[off]) - b * t["others_on"][q]
            # In pressure, relative to the paths' own.
            scale = np.sqrt(energy[path, late])[:, :, None] * np.exp(
                -1j * wavenumber[None] * go["distance"][ids][path, None, None]
            )
            rows = r
            out.append(
                {
                    "rows": rows,
                    "kind": "geometric",
                    "image": image[path],
                    "order": k,
                    "mirror": mirror[path],
                    "with_faces": with_faces[path],
                    "distance": distance[r],
                    **self._heard(scale * geometric),
                }
            )
            for which, q in enumerate((q0, stop[r, 0], stop[r, 1])):
                has = q >= 0
                if has.any():
                    qq = q[has]
                    out.append(
                        {
                            "rows": rows[has],
                            "kind": "diffracted",
                            "source_mirror": t["source_mirror"][qq],
                            "listener_mirror": t["listener_mirror"][qq],
                            "distance": distance[r][has],
                            **self._heard((scale * diffracted[which])[has]),
                        }
                    )
            for event, on, part in bent_at:
                out.append(
                    {
                        "rows": rows[on],
                        "kind": "diffracted",
                        "source_mirror": sides[0][at_cell[path[on], event]],
                        "listener_mirror": sides[1][at_cell[path[on], event]],
                        "distance": distance[r][on],
                        **self._heard((scale * part)[on]),
                    }
                )
            alone = np.mean(np.abs(scale * rest) ** 2, axis=2)
            out.append({"rows": rows, "kind": "alone", "energy": alone})
        return out

    def _heard(self, pressure: np.ndarray) -> dict:
        """The ``pressure`` (n, bands, M) of pieces in single precision, in the pages, of
        those of them that are ``heard`` (n,), that have something in them: the others
        change nothing in their waves, which leave them out (as
        :meth:`~acoustic_spaces.engine.clusters.Clusters.add` does), and kept they held
        the pages the waves copied the rest out of. A piece's other values stay whole,
        for its waves to be found in the same order."""
        single = np.asarray(pressure, dtype=np.complex64)
        heard = np.mean(np.abs(single) ** 2, axis=2).max(axis=1, initial=0.0) > 0.0
        kept = single if heard.all() else single[heard]
        return {"heard": heard, "pressure": self._pages.keep(kept) if len(kept) else kept}

    def _bent_index(self, *bent: EarlyReflections) -> dict:
        """The lengths of the paths over each edge in ``bent``, their rows there and
        their points, by the edge and the geometric planes the path reflects off (a
        missed path takes the planes it is tried with, which may be others in their
        places than those of the faces the path over the edge reflects off)."""
        geometric = self.model.geometric_plane
        index: dict[tuple, list] = {}
        for part in bent:
            for i in np.flatnonzero(part.edge >= 0):
                faces = np.asarray(part.faces[i], dtype=np.int64)
                planes = tuple(geometric[self.model.face_plane[faces]].tolist())
                index.setdefault((int(part.edge[i]), planes), []).append((part, i))
        return {
            key: (
                np.array([part.distance_m[i] for part, i in rows]),
                np.array([i for _, i in rows]),
                [part.points[i] for part, i in rows],
            )
            for key, rows in index.items()
        }

    def _has_bent(self, planes: np.ndarray, t: dict) -> np.ndarray:
        """The row in the edge diffraction's paths of the path over the edge of each term
        of ``t`` (with the planes of its path, ``planes``), -1 where it has none: over the
        same edge, off the same geometric planes but the reflection the term replaces, as
        long, and over the same point of the edge (where the edge is perpendicular to a
        plane the path reflects off, the path over the edge's image in the plane is as
        long)."""
        out = np.full(len(t["edge"]), -1, dtype=np.int64)
        planes = self._geometric(planes)
        for i in np.flatnonzero(t["covered"]):
            mine = planes[i].tolist()
            if t["at"][i] % 2:
                del mine[(t["at"][i] - 1) // 2]
            found = self._bent.get((int(t["edge"][i]), tuple(mine)))
            if found is not None:
                lengths, rows, points = found
                # The point over the edge is one of the path's corners (after the
                # reflection or before it: the term may be of another order of the path's
                # reflections, as perpendicular planes commute).
                for j in np.flatnonzero(np.abs(lengths - t["length"][i]) <= self.tolerance):
                    apart = np.linalg.norm(points[j][1:-1] - t["point"][i], axis=1)
                    if apart.min() <= self.tolerance:
                        out[i] = int(rows[j])
                        break
        return out

    def _energy(self, listener, go, k, ids, faces):
        """The energy (n, bands) and, in the coherent bands, the spectrum and the
        cosines of the reflections (n, k; :attr:`EarlyReflections.cosines`) of the missed
        paths ``ids`` of ``go`` as if found, reflecting off ``faces``."""
        points = go["points"][ids]
        n = len(ids)
        bands = self.model.absorption.shape[1]
        found = assemble_paths(
            self.model,
            self.d.source,
            listener,
            [points[:, j] for j in range(1, k + 2)],
            faces,
            go["distance"][ids],
            np.ones((n, bands)),
            np.zeros(n, dtype=np.int64),
            speed_of_sound=self.d.speed_of_sound,
            air=self.d.air,
            directivity=self.d.directivity,
            orientation=self.d.orientation,
            coherent=self.d.coherent,
        )
        return found.energy, found.spectrum, _stacked(found.cosines, np.arange(n), k)


#: Pairs of a point and a face tried at once (:func:`_first_faces_at`).
_FACE_PAIRS = 1 << 16


def _faces_in_place(model, planes, points, sides, tolerance: float) -> np.ndarray:
    """(R,) :func:`~acoustic_spaces.engine.diffraction._face_in_place` of each row: the
    first face in the place of its plane ``planes`` (R,) (TraceModel.geometric_plane;
    the plane's own faces first) that its point ``points`` (R, 3) lies on and that a
    path from the side of ``sides`` (R, 3) reflects off, or -1; the rows of each plane
    at once (:func:`_first_faces_at`)."""
    out = np.full(len(planes), -1, dtype=np.int64)
    geometric = model.geometric_plane
    for plane in np.unique(planes).tolist():
        left = np.flatnonzero(planes == plane)
        others = np.flatnonzero(geometric == geometric[plane])
        for other in [plane, *others[others != plane].tolist()]:
            if not len(left):
                break
            first = _first_faces_at(model, other, points[left], sides[left], tolerance)
            out[left] = first
            left = left[first < 0]
    return out


def _first_faces_at(model, plane: int, points, sides, tolerance: float) -> np.ndarray:
    """(R,) for each of ``points`` (R, 3) the first of the faces of ``plane`` that it
    lies on (:func:`~acoustic_spaces.engine.early._faces_at`, the face's own plane
    allowed) and that a path from the side of its ``sides`` (R, 3) reflects off
    (:func:`_reflects_off`), or -1. Each point is taken as _faces_at takes it, bit for
    bit: its height over the plane (and over the faces' own planes, off the plane) as a
    product of its own, and :func:`~acoustic_spaces.engine.early._over` row by row, in
    pairs of a point and a face, at most :data:`_FACE_PAIRS` at once."""
    out = np.full(len(points), -1, dtype=np.int64)
    normal, offset = model.plane_normal[plane], model.plane_offset[plane]
    height = np.abs(np.array([normal @ point for point in points]) - offset)
    rows = np.flatnonzero(~(height > tolerance + 2.0 * model.plane_spread[plane]))
    candidates = np.flatnonzero((model.face_plane == plane) & ~model.transparent)
    if not len(rows) or not len(candidates):
        return out
    # Off the plane, but maybe on a face that is not in it: each such point's faces.
    face_normal, face_offset = model.face_planes
    faces = []
    for i in rows.tolist():
        if height[i] > tolerance:
            near = np.abs(face_normal[candidates] @ points[i] - face_offset[candidates])
            faces.append(candidates[near <= tolerance])
        else:
            faces.append(candidates)
    sizes = np.array([len(some) for some in faces])
    total = np.cumsum(sizes)
    first = 0
    while first < len(rows):
        limit = total[first] - sizes[first] + _FACE_PAIRS
        last = max(int(np.searchsorted(total, limit, "right")), first + 1)
        row = np.repeat(rows[first:last], sizes[first:last])
        face = np.concatenate(faces[first:last])
        if len(face):
            hit = _over(model, face, points[row]) & _reflects_off(model, face, sides[row])
            taken, at = np.unique(row[hit], return_index=True)
            out[taken] = face[hit][at]
        first = last
    return out


def _in_line_with(model, edges, x, a_point, b_point, tolerance: float) -> np.ndarray:
    """(R,) whether the edges ``x`` (R,) lie in line with the ways from ``a_point`` to
    ``b_point`` (R, 3): both in the plane of one of the edge's faces, within
    ``tolerance`` (diffraction._lying_in, as the junctions of _reflect_all take it)."""
    rows = np.arange(len(x))
    on_a = _lying_in(model, a_point, tolerance)
    on_b = _lying_in(model, b_point, tolerance)
    out = np.zeros(len(x), dtype=bool)
    for face in (0, 1):
        plane = edges.plane[x, face]
        some = np.maximum(plane, 0)
        out |= (plane >= 0) & on_a[rows, some] & on_b[rows, some]
    return out


def _own_ways(chains: dict) -> tuple[np.ndarray, np.ndarray]:
    """The ways of the paths over edges ``chains`` (from :meth:`EdgeFade._singles` or
    :meth:`EdgeFade._doubles`): each in its order of reflections (that which is there,
    where one is), then the other orders of those that are not there (``orders``):
    the path of each (V,) and its planes (V, n + 1, m)."""
    count = len(chains["planes"])
    orders = chains["orders"]
    chain = np.concatenate([np.arange(count), orders["chain"]])
    return chain, np.concatenate([chains["planes"], orders["planes"]])


def _once_each(key: np.ndarray, planes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``key`` (N,) and ``planes`` (N, ...) without the rows that repeat an earlier one
    (the same key and planes), in their order."""
    rows = np.column_stack([key, planes.reshape(len(planes), -1)])
    first = np.sort(_distinct(rows)[0])
    return key[first], planes[first]


def _same_images(model, planes: np.ndarray, other: np.ndarray) -> np.ndarray:
    """(V,) whether the planes ``other`` (V, 3, m) mirror every point as ``planes`` (V,
    3, m) do, bit for bit, run by run (_mirrored, _turned): each run the same, or the
    same planes, none twice, in an order that differs only between planes whose normals
    have no nonzero component in common. A mirror in one of two such planes reads and
    changes only the components the other's leaves as they are (TraceModel.mirror:
    each zero component of a normal adds nothing to the distance and takes nothing off
    the point), so the two give the same bits in either order."""
    count, runs, width = planes.shape
    same = np.ones(count, dtype=bool)
    nonzero = model.plane_normal != 0.0
    for r in range(runs):
        a, b = planes[:, r], other[:, r]
        rows = np.flatnonzero(np.any(a != b, axis=1))
        if not len(rows):
            continue
        a, b = a[rows], b[rows]
        ordered = np.sort(a, axis=1)
        alike = np.all(ordered == np.sort(b, axis=1), axis=1)
        alike &= ~np.any((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0), axis=1)
        place = [np.argmax(b == a[:, [i]], axis=1) for i in range(width)]
        for i, j in itertools.combinations(range(width), 2):
            turned = (a[:, i] >= 0) & (a[:, j] >= 0) & (place[i] > place[j])
            apart = ~np.any(nonzero[a[:, i]] & nonzero[a[:, j]], axis=1)
            alike &= ~turned | apart
        same[rows] = alike
    return same


def _first_there(key: np.ndarray, there: np.ndarray) -> np.ndarray:
    """The index of the first of the rows with each ``key`` (V,; rising) that is
    ``there`` (V,), for each key with one."""
    rows = np.flatnonzero(there)
    _, first = np.unique(key[rows], return_index=True)
    return rows[first]


def _apply_steps(common: np.ndarray, steps: list, coherent: int) -> None:
    """Multiply into ``common`` (W, B, M), in place, the ``steps`` of
    :meth:`EdgeFade._reflection_steps` in turn: each its ``factor`` on its ``rows``, in
    the ``coherent`` bands that add in pressure only where ``banded``."""
    for rows, banded, factor in steps:
        if banded:
            common[rows, :coherent] *= factor
        else:
            common[rows] *= factor


def _subset_steps(steps: list, ways: np.ndarray, count: int) -> list:
    """The ``steps`` of :meth:`EdgeFade._reflection_steps` of ``count`` ways, of the ways
    ``ways`` only, numbered among them."""
    index = np.full(count, -1, dtype=np.int64)
    index[ways] = np.arange(len(ways))
    out = []
    for rows, banded, factor in steps:
        taken = index[rows]
        mine = taken >= 0
        out.append((taken[mine], banded, factor[mine]))
    return out


def _same_rows(full: np.ndarray, part: np.ndarray, rows, axis: int = 0) -> bool:
    """Whether ``part`` holds the rows ``rows`` of ``full`` along ``axis``, bit for bit
    (NaN where ``full`` has NaN)."""
    return np.array_equal(np.take(full, rows, axis=axis), part, equal_nan=True)


def _strength(pressure: np.ndarray) -> np.ndarray:
    """How strong each of the terms ``pressure`` (terms, bands, frequencies in each) is:
    the mean of its squared magnitude."""
    return np.mean(np.abs(pressure) ** 2, axis=(1, 2))


def _stacked(cosines: list[np.ndarray], rows: np.ndarray, k: int) -> np.ndarray | None:
    """(len(rows), k) the :attr:`~acoustic_spaces.engine.early.EarlyReflections.cosines`
    of the paths ``rows`` of order ``k``; None without them."""
    if not cosines:
        return None
    return np.array([cosines[i] for i in rows], dtype=float).reshape(len(rows), k)


def _in_front_of_runs(model, source, listener, runs: np.ndarray, tolerance: float) -> np.ndarray:
    """(n,) whether ``source`` lies in front of each plane before an edge of ``runs`` (n,
    2, m: the planes before the edge and after it, padded with -1), mirrored in turn in
    those before that plane, and ``listener`` in front of each after it, mirrored in
    turn in those after that plane; on either side of a two-sided plane, farther than
    ``tolerance`` (TraceModel.in_front)."""
    count, _, width = runs.shape
    ok = np.ones(count, dtype=bool)
    for side, point in ((0, source), (1, listener)):
        at = np.array(np.broadcast_to(point, (count, 3)), dtype=float)
        for j in range(width) if side == 0 else reversed(range(width)):
            rows = np.flatnonzero(runs[:, side, j] >= 0)
            if not len(rows):
                continue
            plane = runs[rows, side, j]
            distance = np.einsum("ij,ij->i", model.plane_normal[plane], at[rows])
            distance -= model.plane_offset[plane]
            distance = np.where(model.plane_two_sided[plane], np.abs(distance), distance)
            ok[rows] &= distance > tolerance
            at[rows] = model.mirror(at[rows], plane)
    return ok


def _in_open_side(edges, edge: np.ndarray, point: np.ndarray, tolerance: float) -> np.ndarray:
    """Whether each ``point`` lies in the open side of the wedge of each ``edge``, off its
    line."""
    _, rho, _, inside = edges.frame(edge, point)
    return inside & (rho > tolerance)


def _arrives(edges, edge, near, far, speed_of_sound: float, max_delay_s: float) -> np.ndarray:
    """Whether the shortest way from each ``near`` over the line of each ``edge`` to
    ``far`` (the two unfolded round the line into one plane) ends by ``max_delay_s``."""
    t_s, rho_s = edges.distances(edge, near)
    t_r, rho_r = edges.distances(edge, far)
    return np.hypot(rho_s + rho_r, t_r - t_s) / speed_of_sound <= max_delay_s


def _each_with_each(first: np.ndarray, second: np.ndarray, n: int):
    """Every pair of an entry of ``first`` and one of ``second`` (rising values below
    ``n``) with the same value: the indices (i, j) in them, by i and then j."""
    count = np.bincount(second, minlength=n)
    start = np.cumsum(count) - count
    times = count[first]
    one = np.repeat(np.arange(len(first)), times)
    offset = np.arange(len(one)) - np.repeat(np.cumsum(times) - times, times)
    return one, start[first[one]] + offset


def _largest_weights(directivity, bands: int) -> np.ndarray:
    """(B,) the largest energy weight of ``directivity`` in each band, over every
    direction (ones for none): a first-order pattern's on its axis, a balloon's largest
    on its grid (read bilinearly between its points, as the weights are, nothing is
    larger; an array's sound near it, Balloon.near, is not bounded by it: see
    :func:`_largest_near_weights`)."""
    if directivity is None:
        return np.ones(bands)
    if isinstance(directivity, FirstOrder):
        a = np.asarray(directivity.a, dtype=float)
        return 1.0 / (a**2 + (1.0 - a) ** 2 / 3.0)
    if isinstance(directivity, Balloon):
        table = directivity.table
        return table.reshape(-1, table.shape[-1]).max(axis=0)
    raise TypeError(f"no largest weight for {type(directivity).__name__}")


def _largest_near_weights(near, bands: int, reach) -> np.ndarray:
    """(C, B) the largest energy weight, in each of ``bands`` bands (octaves, or the
    third-octave bands of ``near``), of a coherent array whose sound near it is added
    up element by element (``near``, a NearField), at the distances ``reach`` (C,) from
    the source in any direction (NearField.weights): no more than the elements'
    pressures added in phase, each from its element's largest amplitude (one for a
    first-order pattern, a + (1 - a) cos with a between 0 and 1) at its least distance
    from the point, ``reach`` less the farthest element's from the source; without
    bound (inf) where the point may lie among the elements. Times the square of
    ``reach`` and the band's scale, as the weights are; 1 in a silent band."""
    reach = np.asarray(reach, dtype=float)
    element = near.element
    thirds = len(near.edges) - 1
    if isinstance(element, FirstOrder):
        largest = np.ones(thirds)
    elif isinstance(element, Balloon):
        table = element.table
        largest = np.sqrt(table.reshape(-1, table.shape[-1]).max(axis=0))
    else:
        raise TypeError(f"no largest amplitude for {type(element).__name__}")
    peak = near.scale * (largest * np.sum(np.abs(near.gains))) ** 2
    apart = float(np.max(np.linalg.norm(near.positions, axis=1)))
    beyond = reach > apart
    out = np.full((len(reach), thirds), np.inf)
    ratio = reach[beyond] / (reach[beyond] - apart)
    out[beyond] = peak[None, :] * (ratio**2)[:, None]
    out[:, near.scale <= 0.0] = 1.0
    if bands == thirds:
        return out
    return out.reshape(len(reach), bands, -1).mean(axis=2)


def _commuted(model, seqs: np.ndarray) -> np.ndarray:
    """The plane sequences ``seqs`` (n, k) with every other order of their reflections
    that gives the same image (see _ALL_ORDERS), once each: the early stage may have
    only one order of a path, and which one reaches the listener depends on where it
    is."""
    n, k = seqs.shape
    if k < 2:
        return seqs
    commute = np.zeros((n, k, k), dtype=bool)
    for a in range(k):
        for b in range(a + 1, k):
            commute[:, a, b] = _perpendicular(model, seqs[:, a], seqs[:, b])
    out = [seqs]
    orders = itertools.permutations(range(k)) if k <= _ALL_ORDERS else _swaps(k)
    for order in orders:
        if order == tuple(range(k)):
            continue
        rows = np.ones(n, dtype=bool)
        where = np.argsort(order)
        for a in range(k):
            for b in range(a + 1, k):
                if where[a] > where[b]:
                    rows &= commute[:, a, b]
        if rows.any():
            out.append(seqs[rows][:, list(order)])
    if len(out) == 1:
        return seqs
    return np.unique(np.concatenate(out), axis=0)


def _pairs(path, row, chosen, heads):
    """Each of the rows ``row`` (of terms of the paths ``path``) where ``chosen`` is set
    with each of the terms ``heads`` of its path: (where in ``row``, which head), or None
    for none."""
    sel = np.flatnonzero(chosen)
    if len(sel) == 0 or len(heads) == 0:
        return None
    heads = heads[np.argsort(path[heads], kind="stable")]
    lo = np.searchsorted(path[heads], path[row[sel]], side="left")
    count = np.searchsorted(path[heads], path[row[sel]], side="right") - lo
    within = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
    return np.repeat(sel, count), heads[np.repeat(lo, count) + within]


def _levels() -> np.ndarray:
    """(J,) the levels of a Fresnel integral (:func:`_level_integral`): the path
    differences 0, :data:`_LEVEL_STEP`, ... up to :data:`_LEVELS` half wavelengths and
    one step past, for the slope there."""
    count = int(round(_LEVELS / _LEVEL_STEP))
    return np.arange(count + 2) * _LEVEL_STEP


def _level_integral(area: np.ndarray) -> np.ndarray:
    """(...,) the Fresnel integral of a region over a plane, the integral of exp(i pi u)
    over it where a path by way of the point is u half wavelengths longer than the
    reflected one, from ``area`` (..., J): the region's area inside each level of
    :func:`_levels`, as the integral over u of exp(i pi u) times the area's growth. Past
    the last level the region goes on growing as it does there (an Abel limit), which
    leaves out only what edges further than that add; over the whole plane, with areas
    pi u of a disk, it is i within 2e-3."""
    u = _levels()
    top = u[-2]
    count = len(u) - 2
    weights = np.ones(count + 1)
    weights[1:-1:2] = 4.0
    weights[2:-1:2] = 2.0
    alpha = -1j * np.pi
    kernel = np.exp(-alpha * u[: count + 1]) * weights * (_LEVEL_STEP / 3.0)
    integral = np.einsum("...k,k->...", area[..., : count + 1], kernel)
    slope = (area[..., -1] - area[..., -3]) / (2.0 * _LEVEL_STEP)
    return np.exp(-alpha * top) * (area[..., -2] + slope / alpha) + alpha * integral


def _visible(triangles, start, end, out, reach, tolerance) -> list[np.ndarray]:
    """The parts of a plane that hold a reflection's Fresnel zone, in the plane's frame
    with the reflection at the origin, as polygons (k, n, 2) in groups of one number of
    corners, that do not overlap: of its faces' ``triangles`` (f, 3, 2), those within
    ``reach`` of the reflection, and past the faces' sides from ``start`` to ``end``
    (s, 2) that no other shares and no edge bounds, on their side ``out`` (s, 2), the
    faces' image in the face that rises there.

    A side that another face in the plane goes on across (a seam, found twice
    ``tolerance`` past a quarter, a half or three quarters of the way along it) adds no
    image: that face holds the zone there (a side that is a seam on part of its length
    is taken as one). Each other side is an inside corner, where a face rises from the
    plane: it hides the wedge past it as seen from the reflection, the faces of the
    plane there (those of another room on the far side of a wall) and the images in
    the corners there; where the reflection lies in front of it, the mirror image in it
    of the faces seen from the reflection fills that wedge, as far as they reach (as a
    mirror as wide as the side shows them), and what the corners past it hide does not
    hide that image, which lies in front of them."""
    if len(start):
        seam = np.zeros(len(start), dtype=bool)
        for share in (0.25, 0.5, 0.75):
            probe = start + share * (end - start) + 2.0 * tolerance * out
            seam |= _in_triangles(probe, triangles, tolerance)
        start, end, out = start[~seam], end[~seam], out[~seam]
        # A corner farther than ``reach`` hides and shows nothing within it.
        run = end - start
        square = np.maximum(np.einsum("sa,sa->s", run, run), 1e-300)
        t = np.clip(-np.einsum("sa,sa->s", start, run) / square, 0.0, 1.0)
        near = np.linalg.norm(start + t[:, None] * run, axis=-1) <= reach
        start, end, out = start[near], end[near], out[near]
    # Each corner hides the wedge past it from the origin: n . x >= c for each (n, c).
    shadows = []
    front = np.zeros(len(start), dtype=bool)
    for k in range(len(start)):
        p, q = start[k], end[k]
        height = -float(np.einsum("i,i->", p, out[k]))  # the origin's, out of the face
        turn = p[0] * q[1] - p[1] * q[0]
        if abs(height) <= tolerance:
            # On the corner's line: past it, the half-plane where the side runs by the
            # origin.
            front[k] = True
            through = float(np.einsum("i,i->", p, q)) < 0.0
            shadows.append([(out[k], float(np.einsum("i,i->", out[k], p)))] if through else None)
            continue
        front[k] = height < 0.0
        towards = out[k] if front[k] else -out[k]
        sign = 1.0 if turn > 0.0 else -1.0
        shadows.append(
            [
                (towards, float(np.einsum("i,i->", towards, p))),
                (sign * np.array([-p[1], p[0]]), 0.0),
                (sign * np.array([q[1], -q[0]]), 0.0),
            ]
        )

    def past(a, k) -> bool:
        """Whether a part of corner k lies in the wedge that corner a hides."""
        run = np.stack([start[k], end[k]])
        for n, c in shadows[a]:
            run = _clip(run, n, c)
            if len(run) < 2:
                return False
        return float(np.linalg.norm(run - run[0], axis=-1).max()) > tolerance

    def seen(polygon, own) -> list[np.ndarray]:
        """The parts of ``polygon`` that the corners do not hide from the origin, but for
        corner ``own`` (whose image it is, -1 for none) and those past it."""
        parts = [polygon]
        for k, shadow in enumerate(shadows):
            if shadow is None or k == own or (own >= 0 and past(own, k)):
                continue
            parts = [rest for part in parts for rest in _outside(part, shadow, tolerance)]
            if not parts:
                break
        return parts

    near = np.all(triangles.min(axis=1) <= reach, axis=1)
    near &= np.all(triangles.max(axis=1) >= -reach, axis=1)
    held = [part for t in triangles[near] for part in seen(t, -1)]
    images = []
    for k in np.flatnonzero(front).tolist():
        if shadows[k] is None:
            continue  # on the side's line, past its end: it hides nothing
        # The faces seen from the origin in front of the side, mirrored in its line,
        # where they lie in the wedge it hides and within reach.
        for polygon in held:
            depth = np.einsum("va,a->v", polygon - start[k], out[k])  # < 0 in front
            if not (depth < 0.0).any():
                continue
            image = polygon - 2.0 * depth[:, None] * out[k]
            if (image.min(axis=0) > reach).any() or (image.max(axis=0) < -reach).any():
                continue
            for n, c in shadows[k]:
                image = _clip(image, n, c)
                if len(image) < 3:
                    break
            if len(image) >= 3 and _polygon_area(image) > tolerance * tolerance:
                images.extend(seen(image, k))
    held.extend(images)
    groups = {}
    for polygon in held:
        groups.setdefault(len(polygon), []).append(polygon)
    return [np.stack(group) for _, group in sorted(groups.items())]


def _ellipses_covered(polygons, centre, axes, inverse) -> np.ndarray:
    """(r, J) the share of the unit disk, times pi, that the convex ``polygons`` (k, s, 2)
    cover of each ellipse x = ``centre`` + ``axes`` v, |v| <= 1 (centres (r, J, 2), axes
    and their ``inverse`` (r, J, 2, 2)), added over the polygons: pi for an ellipse inside
    a polygon and none for one clear of it, by the polygon's sides; the exact area
    (:func:`~acoustic_spaces.geometry.outdoor._disk_area`) for the others."""
    from acoustic_spaces.geometry.outdoor import _disk_area

    out = np.zeros(centre.shape[:2])
    # |axes^T n|^2 = n^T Q n with Q = axes axes^T, for the ellipse's reach along n.
    q00 = axes[..., 0, 0] ** 2 + axes[..., 0, 1] ** 2
    q01 = axes[..., 0, 0] * axes[..., 1, 0] + axes[..., 0, 1] * axes[..., 1, 1]
    q11 = axes[..., 1, 0] ** 2 + axes[..., 1, 1] ** 2
    cx, cy = centre[..., 0, None, None], centre[..., 1, None, None]
    q00, q01, q11 = q00[..., None, None], q01[..., None, None], q11[..., None, None]
    for first in range(0, len(polygons), _POLYGONS_AT_ONCE):
        part = polygons[first : first + _POLYGONS_AT_ONCE]
        side = np.roll(part, -1, axis=1) - part  # (k, s, 2)
        turn = np.sum(part[..., 0] * side[..., 1] - part[..., 1] * side[..., 0], axis=1)
        outward = np.stack([side[..., 1], -side[..., 0]], axis=-1)
        outward *= np.where(turn >= 0.0, 1.0, -1.0)[:, None, None]
        length = np.linalg.norm(outward, axis=-1)
        # A side of no length bounds nothing: n . x = 0 <= 1 everywhere; nor does one a
        # rounding long, whose way is the rounding's.
        real = length > 1e-9 * length.max(axis=1, keepdims=True)
        outward = np.where(real[..., None], outward / np.where(real, length, 1.0)[..., None], 0.0)
        offset = np.where(real, np.einsum("ksa,ksa->ks", outward, part), 1.0)
        nx, ny = outward[..., 0], outward[..., 1]  # (k, s)
        middle = cx * nx + cy * ny  # (r, J, k, s)
        spread = np.sqrt(np.maximum(q00 * nx**2 + 2.0 * q01 * nx * ny + q11 * ny**2, 0.0))
        inside = np.all(middle + spread <= offset, axis=-1)  # (r, J, k)
        clear = np.any(middle - spread >= offset, axis=-1)
        out += np.pi * inside.sum(axis=-1)
        f, j, k = np.nonzero(~inside & ~clear)
        if len(f):
            mapped = np.einsum("nab,nsb->nsa", inverse[f, j], part[k] - centre[f, j][:, None])
            np.add.at(out, (f, j), _disk_area(mapped))
    return out


def _in_triangles(points, triangles, tolerance) -> np.ndarray:
    """(s,) whether each of ``points`` (s, 2) lies inside one of ``triangles`` (f, 3, 2),
    more than ``tolerance`` from its sides."""
    if len(points) == 0 or len(triangles) == 0:
        return np.zeros(len(points), dtype=bool)
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]

    def cross(u, v):
        return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]

    turn = cross(b - a, c - a)  # (f,)
    sign = np.where(turn >= 0.0, 1.0, -1.0)
    inside = np.ones((len(points), len(triangles)), dtype=bool)
    for u, v in ((a, b), (b, c), (c, a)):
        side = v - u
        length = np.maximum(np.linalg.norm(side, axis=-1), 1e-300)
        offset = cross(side[None], points[:, None] - u[None]) * sign / length
        inside &= offset > tolerance
    return inside.any(axis=1)


def _clip(polygon, normal, offset) -> np.ndarray:
    """The part (k, 2) of the convex ``polygon`` (n, 2) where ``normal`` . x >= ``offset``."""
    if len(polygon) == 0:
        return polygon
    height = np.einsum("ij,j->i", polygon, normal) - offset
    inside = height >= 0.0
    if inside.all():
        return polygon
    if not inside.any():
        return polygon[:0]
    out = []
    for i in range(len(polygon)):
        j = (i + 1) % len(polygon)
        if inside[i]:
            out.append(polygon[i])
        # A corner on the line is where the side crosses it (a point worked out from it
        # would lie a rounding off it, and make a side of no length that turns back).
        if inside[i] != inside[j] and height[i] != 0.0 and height[j] != 0.0:
            t = height[i] / (height[i] - height[j])
            out.append(polygon[i] + t * (polygon[j] - polygon[i]))
    return np.array(out)


def _outside(polygon, shadow, tolerance) -> list[np.ndarray]:
    """The convex parts of ``polygon`` (n, 2) outside the convex ``shadow``, where
    n . x >= c for each of its (n, c): none where the polygon lies in it, the polygon
    itself where it lies clear of it, none that are thinner than ``tolerance``."""
    heights = [np.einsum("ij,j->i", polygon, n) - c for n, c in shadow]
    if any((h < 0.0).all() for h in heights):
        return [polygon]
    if all((h >= 0.0).all() for h in heights):
        return []
    parts, rest = [], polygon
    for n, c in shadow:
        part = _clip(rest, -n, -c)
        if len(part) >= 3 and _polygon_area(part) > tolerance * tolerance:
            parts.append(part)
        rest = _clip(rest, n, c)
        if len(rest) < 3:
            break
    return parts


def _polygon_area(polygon) -> float:
    """The area of the simple ``polygon`` (n, 2)."""
    x, y = polygon[:, 0], polygon[:, 1]
    return 0.5 * abs(float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))


def _swaps(k: int):
    """The orders of k reflections that swap two next to each other."""
    for j in range(k - 1):
        order = list(range(k))
        order[j], order[j + 1] = order[j + 1], order[j]
        yield tuple(order)


def _once(events: list[dict], tolerance: float) -> list[dict]:
    """``events`` without those that repeat an earlier one: of the same path and kind,
    off the same plane, with the same source and listener sides."""
    keys = np.concatenate(
        [
            np.column_stack(
                [
                    e["row"],
                    e["kind"],
                    e["plane"],
                    np.sort(e["sides"][:, 0], axis=1),
                    np.sort(e["sides"][:, 1], axis=1),
                ]
            )
            for e in events
        ]
    )
    _, first = np.unique(keys, axis=0, return_index=True)
    keep = np.zeros(len(keys), dtype=bool)
    keep[first] = True
    out, at = [], 0
    for e in events:
        mine = keep[at : at + len(e["row"])]
        at += len(e["row"])
        if mine.all():
            out.append(e)
        elif mine.any():
            out.append({key: value[mine] for key, value in e.items()})
    return out


def _on_leg(model, point, images, ends, leg, direction=None, tolerance=0.0) -> np.ndarray:
    """(n,) whether each ``point`` lies on the leg's side of the planes ``ends`` (n, 2,
    m) the leg may reflect off before and after (the side away from ``images``, its
    images on the source and the listener side); on the plane itself, the leg after it.
    With ``direction`` (n, 3), that of the edge each point lies on: a point within
    ``tolerance`` of a plane, on an edge that does not run along the plane's normal,
    belongs to the leg it stands beside, before or after where the line between the
    images crosses the plane, the point of reflection (the top of a barrier level with
    the roof a path reflects off; an edge along the normal is its own image there, and
    either leg has the same term). True where ``leg`` is False."""
    ok = np.ones(len(point), dtype=bool)
    line = images[1] - images[0]
    for side, image in enumerate(images):
        for plane in ends[:, side].T:
            there = leg & (plane >= 0)
            if not there.any():
                continue
            normal = model.plane_normal[np.maximum(plane, 0)]
            offset = model.plane_offset[np.maximum(plane, 0)]
            away = offset - np.einsum("ij,ij->i", normal, image)
            height = np.einsum("ij,ij->i", normal, point) - offset
            at = height * np.sign(away)
            mine = (at >= 0.0) if side == 0 else (at > 0.0)
            if direction is not None:
                across = np.einsum("ij,ij->i", normal, line)
                lying = np.abs(np.einsum("ij,ij->i", normal, direction)) <= 1.0 - 1e-9
                lying &= (np.abs(height) <= tolerance) & (np.abs(across) > 1e-12)
                t = (offset - np.einsum("ij,ij->i", normal, images[0])) / np.where(
                    lying, across, 1.0
                )
                crossing = images[0] + t[:, None] * line
                foot = point - height[:, None] * normal  # the point, in the plane
                ahead = np.einsum("ij,ij->i", foot - crossing, line)
                mine = np.where(lying, (ahead >= 0.0) if side == 0 else (ahead < 0.0), mine)
            ok &= ~there | mine
    return ok


def _across_face(start, end, edges, edge, bisector) -> np.ndarray:
    """(n, 3) where the lines from ``start`` to ``end`` (n, 3) cross the plane through
    each edge of ``edges`` ``edge`` (n,) and the middle of its open side (``bisector``,
    :meth:`~acoustic_spaces.engine.diffraction.Edges.bisector`), which holds the middle
    of its solid side (a thin screen's face); ``start`` where they run along it. A line
    on the dark side of an edge's shadow boundary passes through the solid side, and
    crosses it there."""
    normal = np.cross(edges.direction[edge], bisector[edge])
    line = end - start
    across = np.einsum("ij,ij->i", normal, line)
    usable = np.abs(across) > 1e-12 * np.linalg.norm(line, axis=1)
    t = np.einsum("ij,ij->i", normal, edges.start[edge] - start) / np.where(usable, across, 1.0)
    return start + np.where(usable, t, 0.0)[:, None] * line


def _clear_to(model, start, end, plane) -> np.ndarray:
    """Whether nothing but openings lies between each start and end point, the end in
    ``plane`` (-1 for none): a face of that plane met first lies there, off the plane
    by no more than its faces stray from it (TraceModel.plane_spread), as the line
    crosses the plane only at the end."""
    delta = end - start
    length = np.linalg.norm(delta, axis=1)
    direction = delta / np.maximum(length, 1e-300)[:, None]
    _, face = _first_solid(model, start, direction, length * (1.0 - 1e-9), -1)
    geometric = model.geometric_plane
    met = geometric[model.face_plane[np.maximum(face, 0)]] == geometric[np.maximum(plane, 0)]
    return (face < 0) | ((plane >= 0) & met)


def _towards(model, point, image, planes, fallback) -> tuple[np.ndarray, np.ndarray]:
    """Where the lines from ``point`` to ``image`` (its side of a path over an edge, the
    mirror image of what lies beyond the planes) first meet one of ``planes`` (n, m), -1
    for none; ``fallback`` where they meet none. Also the plane each meets there, or
    -1."""
    toward = image - point
    first = np.full(len(point), np.inf)
    met_plane = np.full(len(point), -1, dtype=np.int64)
    for plane in planes.T:
        safe = np.maximum(plane, 0)
        normal, offset = model.plane_normal[safe], model.plane_offset[safe]
        across = np.einsum("ij,ij->i", normal, toward)
        usable = (plane >= 0) & (np.abs(across) > 1e-12)
        t = (offset - np.einsum("ij,ij->i", normal, point)) / np.where(usable, across, 1.0)
        nearer = usable & (t > 0.0) & (t <= 1.0) & (t < first)
        first = np.where(nearer, t, first)
        met_plane = np.where(nearer, plane, met_plane)
    met = np.isfinite(first)
    where = np.where(met[:, None], point + np.where(met, first, 0.0)[:, None] * toward, fallback)
    return where, met_plane


def _nearest_face(model, planes: np.ndarray, point: np.ndarray, side: np.ndarray) -> int:
    """The face of ``planes`` (the planes in one place) nearest to ``point`` there that a
    path from the side of ``side`` reflects off (:func:`_reflects_off`): the one ``point``
    lies least far outside of (by its distance beyond the triangle's sides). Openings
    are holes: one is taken only where the place has no other such face, and a face
    the path meets from behind only where it has none it meets from the front."""
    there = np.flatnonzero(np.isin(model.face_plane, planes))
    facing = _reflects_off(model, there, np.broadcast_to(side, (len(there), 3)))
    solid = ~model.transparent[there]
    for keep in (facing & solid, facing, solid, np.ones(len(there), dtype=bool)):
        candidates = there[keep]
        if len(candidates):
            break
    tri = model.room.mesh.triangles[candidates]
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    n = np.cross(b - a, c - a)
    area2 = np.einsum("ij,ij->i", n, n)
    # Each barycentric coordinate times its height is the distance inside the side
    # opposite (negative outside).
    inside = []
    for q, r in ((b, c), (c, a), (a, b)):
        w = np.einsum("ij,ij->i", np.cross(r - q, point - q), n) / area2
        inside.append(w * np.sqrt(area2) / np.maximum(np.linalg.norm(r - q, axis=1), 1e-300))
    return int(candidates[np.argmax(np.min(inside, axis=0))])


def _runs(stopped: np.ndarray) -> np.ndarray:
    """(n,) how many runs the events that stop each path (``stopped``, (n, 2k + 1), its
    legs and reflections in turn) make: a reflection on its face between two of them
    ends a run."""
    n, events = stopped.shape
    runs = np.zeros(n, dtype=np.int64)
    seen = np.zeros(n, dtype=bool)
    split = np.zeros(n, dtype=bool)  # a reflection on its face since the last stop
    for at in range(events):
        stop = stopped[:, at]
        runs += stop & (~seen | split)
        on_face = ~stop if at % 2 else np.zeros(n, dtype=bool)
        split = np.where(stop, False, split | on_face)
        seen |= stop
    return runs


def _points(terms: dict, idx: np.ndarray) -> tuple[list, list, list]:
    """The points, faces and cosines of the reflections off them
    (:attr:`~acoustic_spaces.engine.early.EarlyReflections.cosines`, NaN where the
    paths have none) of the paths over the edges ``idx`` of :meth:`EdgeFade.terms`: each
    path's own, with the point on the edge on the leg it passes or instead of the
    reflection it bends."""
    points, faces, cosines = [None] * len(idx), [None] * len(idx), [None] * len(idx)
    offset = terms["offset"]
    part_of = np.searchsorted(offset, idx, side="right") - 1
    for p in np.unique(part_of):
        part = terms["parts"][p]
        where = np.flatnonzero(part_of == p)
        local = idx[where] - offset[p]
        at = part["at"][local]
        for event in np.unique(at):
            sel = np.flatnonzero(at == event)
            rows = local[sel]
            j = (event + 1) // 2
            paths = part["path"][rows]
            base, base_faces = part["path_points"][paths], part["path_faces"][paths]
            base_cosines = part["path_cosines"]
            if base_cosines is None:
                base_cosines = np.full(base_faces.shape, np.nan)
            else:
                base_cosines = base_cosines[paths]
            point = part["point"][rows][:, None]
            if event % 2 == 0:  # leg j: over the edge on the way
                new = np.concatenate([base[:, : j + 1], point, base[:, j + 1 :]], axis=1)
                new_faces, new_cosines = base_faces, base_cosines
            else:  # reflection j: at the edge instead
                new = np.concatenate([base[:, :j], point, base[:, j + 1 :]], axis=1)
                new_faces = np.delete(base_faces, j - 1, axis=1)
                new_cosines = np.delete(base_cosines, j - 1, axis=1)
            for i, a, b, c in zip(where[sel], new, new_faces, new_cosines, strict=True):
                points[i], faces[i], cosines[i] = a, b, c
    return points, faces, cosines
