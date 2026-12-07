"""Edge diffraction: sound that bends around the edges of the room, after the uniform
theory of diffraction (UTD) for a rigid wedge (Kouyoumjian and Pathak, 1974).

The edges that diffract are those where two faces meet at an angle that opens more than
180 degrees towards the room (the corner of a pillar, a balcony front, the end of a
wall) and the free edges of open surfaces (panels and screens). Corners of the room
itself open less than 180 degrees towards the room, cast no shadow and are left out, as
are the slight bends between the facets of a curved surface.

Sound from a source reaches a listener over an edge along the shortest path that touches
it, at the point where the path makes equal angles with the edge on both sides. The
diffracted wave splits into terms that each belong to one geometric wave: the direct
sound, or its reflection off either face of the edge. Where that wave arrives, its terms
are added to it coherently, frequency by frequency, which changes its energy per band; on
the far side of its boundary, where the edge cuts the wave off, the terms make a new path.
At the boundary itself both sides carry a quarter of the wave's energy, so levels stay
continuous where the direct sound or a reflection disappears behind an edge. Where the
wave is missed on the lit side or found on the dark side, the edge diffraction leaves
the term out (near an end of the edge that fades it counts it either way,
:func:`near_fading_end`): the terms that make specular paths fade at edges, which a simulation
adds, count it for the paths they follow (:mod:`~acoustic_spaces.engine.edge_fade`), as
past the lower edge of a free-standing screen, where the direct sound is found over its
top.

In the bands where the paths add in energy, each specular path interferes with the
terms of its own wave only, as it adds to the other paths in energy: each term counts in
two waves (:mod:`~acoustic_spaces.engine.clusters`), the geometric wave it continues, by
c, and the edge's diffracted wave, by sqrt(1 - c^2). On the lit side of its boundary c
is the term's coherence with the geometric wave over the band; on the dark side, where
the term stands in for the wave, c = ``sqrt(1 - |F|^2)`` with F its transition
function, 0 well off the boundary. So in the diffracted path the terms of all the waves add up
coherently, as they must deep in the shadow, except near each wave's boundary, where
they add in energy too. Coherent all the way, levels would step by up to 4 dB where one
wave's boundary is crossed while another's terms are there; in energy all the way, the
shadow of a screen would be 3 dB deeper than Maekawa's chart. As it is, deep behind the
corner of an L-shaped room the 63 Hz band is 0.7 dB below the coherent sum, the 125 Hz
band 0.4 dB, and from 500 Hz up the two agree within 0.1 dB.

With ``first_order`` diffraction the same is done for the first-order reflections: sound
that reflects off a plane and then bends over an edge, and sound that bends over an edge
and then reflects. Where the path touches the edge closer to that plane than the rays
that test it start from the edge, it counts by where the path itself reflects: at that
very point where it lies in the plane, off a face that lies there (the ground an upright
edge stands on), not off a face of the plane elsewhere (a roof level with a barrier's
top).

With ``second_order`` the direct sound also bends over two edges in turn: over a thick
wall or a pillar, round both of its corners. Its shortest path touches each edge where
the path makes equal angles with it on both sides. The wave from the first edge reaches
the second as a wave of its own, which the second bends again: where the path runs along
a face between them (the top of a thick wall), that wave already holds the face's
reflection, so the second edge's coefficient is halved; as it is where the path only
leaves the first edge along a face, which ends before the second (a roof's corner,
then a barrier level with the roof), or only reaches the second along one, so that
the path is the same both ways round. Along a face that absorbs, it is
a point source's wave along a locally reacting surface at grazing incidence (Weyl-van der
Pol): both edges take the face as rigid, and the path the ground wave's loss F(w) over
the way along it. Near the first edge's boundaries its wave still curves like the
source's, not like a wave from the edge, and the second edge's distance parameter takes
that curvature where the wave reaches it; seen from the listener, the same holds for the
second edge's wave at the first. Each edge takes the other's curvature by how much
nearer the other's boundary is, so the path is the same both ways round. In the bands
where the paths add in energy, each term splits at each edge as at one: near the first
edge's boundary it is part of the wave of the path over the second edge alone, near the
second's of the path over the first alone, and well off both the waves of the two
edges add coherently. Where the source's wave reaches the listener past both edges, the
paths over each edge alone both take their terms off it, and the path over both gives
back what they take twice: over a block's top that the source and the listener both
just clear, the direct sound and its reflection off the top less the two corners' terms
come to nothing, and the path over both is all there is, half the direct sound. Only
with the source or the listener exactly in the plane of a face that the path runs along
at the edge next to them (the first edge's, or the second's) is it left out, where the
paths over one edge count once already (:meth:`_in_front`).

Openings are not there for diffraction: the edges of a doorway are the free edges of the
wall round it, and diffracted paths pass through openings as through air. Outdoors, the
open sky is an opening too, but the edges it meets diffract nothing (the ground goes on
past them), nor do edges that lie on the ground, which closes the corner of a wall or a
barrier standing on it (see :mod:`acoustic_spaces.geometry.outdoor`). Any other
surface stops them, even one that lets some sound through: the sound diffracted
through a wall is left out, as it is far weaker than the sound that passes it straight.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from acoustic_spaces import products
from acoustic_spaces.directivity import Directivity
from acoustic_spaces.engine.clusters import Clusters
from acoustic_spaces.engine.coherent import ground_factors, ground_wave_factors, reflection_phases
from acoustic_spaces.engine.early import (
    _EDGE_TOLERANCE,
    EarlyReflections,
    _canonical,
    _face_at,
    _faces_at,
    _mirrors,
    _over,
    held,
)
from acoustic_spaces.engine.edge_paths import (
    _backwards,
    _next_to,
    _packed,
    chain_keys,
    key_tuples,
)
from acoustic_spaces.engine.model import (
    MAX_CROSSINGS,
    TraceModel,
    plane_kinds,
    size_scattering,
    source_weights,
)
from acoustic_spaces.geometry.cells import _components
from acoustic_spaces.geometry.outdoor import ON_GROUND_M, on_ground
from acoustic_spaces.materials.bands import BANDS_PER_OCTAVE, Resolution, band_centres

#: Faces that bend away from each other by less than this (degrees) make no
#: diffracting edge: the facets of a curved surface, for example.
MIN_BEND_DEG = 15.0
#: Frequencies per octave band at which the diffracted waves are evaluated, one in the
#: middle of each equal slice of the band; energies are averaged over the band. A
#: third-octave band has a third as many, rounded up.
FREQUENCIES_PER_BAND = 8
#: A diffracted path is dropped when its energy is this far below that of the direct
#: sound in free field, in every band.
MIN_RELATIVE_ENERGY = 1e-4
#: With edge_paths that floor is a fade (:func:`floor_weights`): a path over edges is
#: kept whole from the floor up, left out under the floor over this, and in between it
#: keeps part of its energy.
FLOOR_FADE = 2.0
#: The closure's paths over three edges fade in from the floor over this instead. Under
#: the floor they add near in phase, and kept over the wider fade they take the levels
#: further from those of a wave solution behind screens and roofs in line.
CLOSURE_FLOOR_FADE = 2.0 ** (1.0 / 3.0)
#: Diffraction settings: none, of the direct sound only, of the direct sound and
#: first-order reflections, or also of the direct sound over two edges in turn.
DIFFRACTION_MODES = ("none", "direct", "first_order", "second_order")

#: Below this argument the Fresnel integrals use their power series, above it their
#: asymptotic expansion.
_SERIES_LIMIT = 3.5
#: Distances (relative to the model size) for points on an edge or a plane.
_TOLERANCE = 1e-9
#: Rays start this far (relative to the model size) off the edge, into the open side,
#: but no farther than :data:`_OFFSET_CAP` metres and no nearer than
#: :data:`_OFFSET_FLOOR` of the size (see :func:`ray_offset`).
_OFFSET = 1e-6
#: The farthest (m) a ray starts off an edge: in a model 100 m wide and more, a tenth of a
#: millimetre, whatever its size.
_OFFSET_CAP = 1e-4
#: The nearest (relative to the model size) a ray starts off an edge: six to ten times the
#: least distance at which a ray meets a face (a billionth of the diagonal of the model's
#: box, the BVH's ``min_distance``).
_OFFSET_FLOOR = 1e-8
#: Angles (radians) this close to a shadow or reflection boundary count as on it; which
#: side is then decided by whether the specular path was found.
_ON_BOUNDARY = 1e-9
#: What became of each path over one edge EdgeDiffraction._combos tries (the "fate" of
#: EdgeDiffraction.chains' "tried"): not there (a leg obstructed, or a reflection off no
#: face of its plane), evaluated, left out as behind a face of its edge
#: (EdgeDiffraction._in_front), or evaluated on a way with edges in a row
#: (EdgeDiffraction._in_line).
_NOT_THERE, _EVALUATED, _LEFT_OUT, _IN_LINE = range(4)
#: At most this many (point, plane) distances at once (:func:`_lying_in`).
_LYING = 1 << 22
#: Below this cosine to a plane's normal (0.6 degrees from grazing) a path is never
#: culled for missing that plane's faces (see :func:`_reflecting_pairs`).
_CULL_GRAZING = 0.01
#: How far past a free end of an edge (:func:`end_fades`) the paths over the edge's
#: line are followed, as the argument of the Fresnel integral along the edge at the
#: lowest frequency (:func:`along_edge`); their share tapers to nothing from
#: FADE_TAPER on.
FADE_REACH = 3.0
FADE_TAPER = 2.0
#: Paths nearer the edge's line in angle than this sine reach no further past its ends
#: than at this angle.
_FADE_MIN_SINE = 0.25
#: The least angle (radians) from a wedge's faces at which the span of the other edge's
#: line that a path over two edges can touch lies in the wedge's solid where
#: EdgeDiffraction._pair_reachable rules the path out: far above the round-off of the
#: angle of a point the tolerance from the edge's line.
_CULL_ANGLE = 1e-3
#: How many times EdgeDiffraction._pair_narrowed narrows the spans of a path over two
#: edges by the law of each edge's cone: each round solves the two laws over the spans
#: the round before left, which near the path makes them tighter still.
_NARROWING_ROUNDS = 6
#: Set by the tests: where paths over two edges are culled before they are sought
#: (EdgeDiffraction._pair_ways with ``cull``, EdgeFade._ways_sought), they are all
#: sought as well, and none culled may be found (nor, in _pair_ways, the others come
#: out other than they do sought with them, bit for bit; their legs are each row's own).
_CHECK_CULLS = False
#: An edge goes on in another one at an end within this angle (degrees) of its line; a
#: face whose normal lies within _CLOSING_DEG of the edge's line closes the end it holds.
_COLLINEAR_DEG = 1.0
_CLOSING_DEG = 5.0
#: Two edges that meet at a corner rise alike where the sines of their slopes differ
#: by no more than this (the pieces of a level top that bends).
_LEVEL = 1e-6
#: Two edges that meet at a corner cross a third edge alike where the sines of the
#: angles they make with it differ by no more than this.
_CROSSING = 1e-6
#: Two planes are parallel where the cosine of the angle between their normals is
#: within this of 1.
_PARALLEL = 1e-6
#: The four terms of the wedge coefficient (:func:`wedge_terms`) belong to these waves:
#: the incident wave (0), the reflection off face 0 (1) and that off face n (2).
_TERM_WAVE = np.array([0, 0, 2, 1])
#: The wave a term's piece goes to where it has none: a term over one edge that does not
#: count (:meth:`EdgeDiffraction._chain_pieces`).
_NO_WAVE = np.iinfo(np.int64).min
#: :func:`_weighted_tail` integrates by Gauss-Legendre quadrature (these nodes and
#: weights, on 0 to 1) where the smaller of its arguments, times sqrt(pi / 2), is at
#: most _TAIL_SWITCH, and by Gauss-Laguerre quadrature beyond.
_TAIL_SWITCH = 2.5
_LEGENDRE = (
    0.5 * (np.polynomial.legendre.leggauss(12)[0] + 1.0),
    0.5 * np.polynomial.legendre.leggauss(12)[1],
)
_LAGUERRE = np.polynomial.laguerre.laggauss(12)
#: Values of :func:`_weighted_tail` taken at once: its quadratures' (n, 12) arrays then
#: stay in the processor's cache.
_TAIL_BLOCK = 1 << 15
#: Values of :func:`fresnel_tail`, :func:`transition` and the wedge coefficient's terms
#: (:func:`_cot_transition`) taken at once, so that their working arrays stay in the
#: processor's cache.
_VALUE_BLOCK = 1 << 15
#: The bounds of the paths over edges (:func:`term_bounds`, :func:`tail_bounds`) take
#: this much more than the values they bound, for round-off and for the transition
#: function's and the Fresnel integrals' own error (about 1e-8).
_BOUND_SLACK = 1e-6


# -- the transition function --------------------------------------------------------


def fresnel_tail(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``1/2 - C(z)`` and ``1/2 - S(z)`` for z >= 0, where C and S are the Fresnel
    integrals of cos(pi t^2 / 2) and sin(pi t^2 / 2) from 0 to z.

    Power series below z = 3.5 and the asymptotic expansion above, good to about 1e-8
    where they meet and better elsewhere; computing the tails directly keeps their
    accuracy for large z.

    Each value is its own, whatever values are taken with it, and they are taken
    :data:`_VALUE_BLOCK` at a time: the series takes the terms its largest value needs,
    and each term past those a value needs (t^m / m! under 1e-18 t / (m + 1), times
    1 / (2m + 1)) is below a quarter of the last place of that value's sums, which it
    leaves as they are.
    """
    z = np.asarray(z, dtype=float)
    if z.size > _VALUE_BLOCK:
        flat = z.ravel()
        c, s = np.empty(flat.shape), np.empty(flat.shape)
        for a in range(0, flat.size, _VALUE_BLOCK):
            c[a : a + _VALUE_BLOCK], s[a : a + _VALUE_BLOCK] = fresnel_tail(
                flat[a : a + _VALUE_BLOCK]
            )
        return c.reshape(z.shape), s.reshape(z.shape)
    c = np.empty_like(z)
    s = np.empty_like(z)
    small = z < _SERIES_LIMIT
    if np.any(small):
        x = z[small]
        t = 0.5 * np.pi * x**2
        # C = x sum over even m, S = x sum over odd m, of (-1)^(m // 2) t^m / (m! (2m + 1)).
        terms = int(np.ceil(_series_terms(float(t.max()))))
        term = np.ones_like(x)
        sum_c = np.ones_like(x)
        sum_s = np.zeros_like(x)
        for m in range(1, terms):
            term *= t * (1.0 / m)
            coefficient = (-1.0 if (m // 2) % 2 else 1.0) / (2 * m + 1)
            if m % 2:
                sum_s += coefficient * term
            else:
                sum_c += coefficient * term
        c[small] = 0.5 - x * sum_c
        s[small] = 0.5 - x * sum_s
    large = ~small
    if np.any(large):
        f, g = _auxiliary(z[large])
        angle = 0.5 * np.pi * z[large] ** 2
        c[large] = g * np.cos(angle) - f * np.sin(angle)
        s[large] = f * np.cos(angle) + g * np.sin(angle)
    return c, s


def _series_terms(t: float) -> int:
    """Terms of the power series until t^m / m! falls below 1e-18 (at least 5)."""
    m, term = 0, 1.0
    while m < 5 or term >= 1e-18:
        m += 1
        term *= t / m
    return m + 1


def _auxiliary(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The auxiliary functions f(z) and g(z) of the Fresnel integrals (Abramowitz and
    Stegun 7.3.27-28), from their asymptotic series, for z >= 3.5."""
    y = np.pi * z**2
    inv = 1.0 / y**2
    f_sum, g_sum = np.ones_like(z), 1.0 / y
    f_term, g_term = np.ones_like(z), 1.0 / y
    for m in range(1, 7):
        f_term = -f_term * (4 * m - 3) * (4 * m - 1) * inv
        g_term = -g_term * (4 * m - 1) * (4 * m + 1) * inv
        f_sum += f_term
        g_sum += g_term
    return f_sum / (np.pi * z), g_sum / (np.pi * z)


def transition(x: np.ndarray) -> np.ndarray:
    """The UTD transition function F(X) = 2j sqrt(X) e^(jX) times the integral of
    e^(-j t^2) from sqrt(X) to infinity, for X >= 0. It rises from 0 at X = 0 to 1 for
    large X, where the diffracted wave no longer depends on the shadow boundary. Each
    value is its own (:func:`fresnel_tail`); they are taken :data:`_VALUE_BLOCK` at a
    time."""
    x = np.asarray(x, dtype=float)
    if x.size > _VALUE_BLOCK:
        flat, out = x.ravel(), np.empty(x.size, dtype=complex)
        for a in range(0, flat.size, _VALUE_BLOCK):
            out[a : a + _VALUE_BLOCK] = transition(flat[a : a + _VALUE_BLOCK])
        return out.reshape(x.shape)
    z = np.sqrt(2.0 * x / np.pi)
    out = np.empty(x.shape, dtype=complex)
    small = z < _SERIES_LIMIT
    if np.any(small):
        c, s = fresnel_tail(z[small])
        root = np.sqrt(x[small])
        tail = math.sqrt(0.5 * np.pi) * (c - 1j * s)
        out[small] = 2j * root * np.exp(1j * x[small]) * tail
    large = ~small
    if np.any(large):
        f, g = _auxiliary(z[large])
        out[large] = np.sqrt(2.0 * np.pi * x[large]) * (f + 1j * g)
    return out


# -- the wedge coefficient ----------------------------------------------------------


def wedge_terms(
    n: np.ndarray,
    phi: np.ndarray,
    phi_source: np.ndarray,
    kl: np.ndarray,
    lit: np.ndarray | None = None,
    turned: np.ndarray | None = None,
) -> np.ndarray:
    """The four cotangent terms of the UTD wedge coefficient, without its prefactor.

    ``n`` is the open angle of the wedge over pi; ``phi`` and ``phi_source`` are the
    angles of the listener and source around the edge, from face 0; ``kl`` is the wave
    number times the distance parameter L. Arrays broadcast; the result has a last axis
    of 4: the two terms of the incident wave, then those of the reflections off face n
    and off face 0. Each term is singular on its shadow or reflection boundary, where
    it is replaced by its limit; exactly on a boundary, ``lit`` (a last axis of 3: the
    incident wave, the reflections off face 0 and off face n) says which side's limit
    to take (default: the lit side). The terms ``turned`` marks (a last axis of 4) are
    taken as far from their singularity on its other side: the term on the other side
    of its boundary, as the side ``lit`` gives it there.
    """
    eps = _term_angles(n, phi, phi_source)
    if turned is not None:
        eps = np.where(turned, -eps, eps)
    if lit is None:
        side = 1.0
    else:
        side = np.where(np.asarray(lit)[..., _TERM_WAVE], 1.0, -1.0)
    return _cot_transition(np.asarray(n)[..., None], eps, np.asarray(kl)[..., None], side)


def _term_angles(n: np.ndarray, phi: np.ndarray, phi_source: np.ndarray) -> np.ndarray:
    """(..., 4) the angle of each of the four terms of :func:`wedge_terms` from its
    nearest singularity (:func:`_boundary_distance`)."""
    difference, total = phi - phi_source, phi + phi_source
    return np.stack(
        [
            _boundary_distance(n, difference, 1.0),
            _boundary_distance(n, difference, -1.0),
            _boundary_distance(n, total, 1.0),
            _boundary_distance(n, total, -1.0),
        ],
        axis=-1,
    )


def boundary_angles(n: np.ndarray, phi: np.ndarray, phi_source: np.ndarray) -> np.ndarray:
    """(..., 3) angles from the listener to the boundaries of the incident wave and of
    the reflections off face 0 and face n, positive on their lit sides."""
    total = phi + phi_source
    return np.stack(
        [np.pi - np.abs(phi - phi_source), np.pi - total, total - (2.0 * n - 1.0) * np.pi],
        axis=-1,
    )


def _boundary_distance(n: np.ndarray, beta: np.ndarray, sigma: float) -> np.ndarray:
    """The angle epsilon between a term's argument and its nearest singularity: the
    term is cot(eps / 2n) F(2 kL sin^2(eps / 2)), positive on the lit side."""
    N = np.round((beta + sigma * np.pi) / (2.0 * np.pi * n))
    return np.pi + sigma * (beta - 2.0 * np.pi * n * N)


def _cot_transition(n, eps, kl, side) -> np.ndarray:
    """The terms of :func:`wedge_terms`, each its own, :data:`_VALUE_BLOCK` at a time."""
    n, eps, kl, side = np.broadcast_arrays(n, eps, kl, side)
    if n.size > _VALUE_BLOCK:
        flat = [value.ravel() for value in (n, eps, kl, side)]
        out = np.empty(n.size, dtype=complex)
        for a in range(0, n.size, _VALUE_BLOCK):
            out[a : a + _VALUE_BLOCK] = _cot_transition(
                *(value[a : a + _VALUE_BLOCK] for value in flat)
            )
        return out.reshape(n.shape)
    x = 2.0 * kl * np.sin(0.5 * eps) ** 2
    near = np.abs(eps) < _ON_BOUNDARY
    with np.errstate(divide="ignore", invalid="ignore"):
        value = transition(x) / np.tan(eps / (2.0 * n))
    # Near the boundary: n (sqrt(2 pi kL) sgn(eps) - 2 kL eps e^(j pi/4)) e^(j pi/4).
    root = np.sqrt(2.0 * np.pi * kl) * side
    limit = n * (root - 2.0 * kl * eps * np.exp(0.25j * np.pi)) * np.exp(0.25j * np.pi)
    return np.where(near, limit, value)


def wedge_prefactor(n: np.ndarray, k: np.ndarray, sin_beta: np.ndarray) -> np.ndarray:
    """-e^(-j pi/4) / (2n sqrt(2 pi k) sin beta0), the factor in front of the terms."""
    return -np.exp(-0.25j * np.pi) / (2.0 * n * np.sqrt(2.0 * np.pi * k) * sin_beta)


def floor_weights(
    energy: np.ndarray, floor: float, closure: np.ndarray | None = None
) -> np.ndarray:
    """(n,) the share of their energy that paths over edges with ``energy`` (n, bands)
    keep at the ``floor`` of the paths kept (with edge_paths): all of it where they carry
    at least the floor in some band, none where they carry less than the floor over
    :data:`FLOOR_FADE` in every band, and in between x^2 of it, with x = log(E / floor) /
    log(FLOOR_FADE) + 1 rising from 0 to 1 with the largest energy E of the path's bands.
    So the path's pressure rises with x, and it fades in as it nears the floor rather
    than stepping there. The paths ``closure`` ((n,) bool, the closure's paths over three
    edges; None for none) fade so over :data:`CLOSURE_FLOOR_FADE` in its place."""
    top = energy.max(axis=1, initial=0.0)
    out = np.ones(len(top))
    under = np.flatnonzero(~(top >= floor))
    if len(under):
        width = np.full(len(under), math.log(FLOOR_FADE))
        if closure is not None:
            width[closure[under]] = math.log(CLOSURE_FLOOR_FADE)
        with np.errstate(divide="ignore", invalid="ignore"):
            x = np.log(top[under] / floor) / width + 1.0
        out[under] = np.clip(np.nan_to_num(x, nan=0.0, neginf=0.0), 0.0, 1.0) ** 2
    return out


def energy_floor(listener: np.ndarray, source: np.ndarray, size: float) -> float:
    """The floor of the paths over edges at ``listener``: :data:`MIN_RELATIVE_ENERGY` of
    the direct sound in free field from ``source``, a listener nearer the source than the
    tolerance of a model ``size`` across counting as that far off it."""
    squared = max(float(np.sum((listener - source) ** 2)), (_TOLERANCE * size) ** 2)
    return MIN_RELATIVE_ENERGY / (4.0 * np.pi * squared)


def band_frequencies(
    per_band: int | None = None, bands: Resolution = "octave"
) -> tuple[np.ndarray, np.ndarray]:
    """(bands, per_band) frequencies at the middle of equal slices of each octave band
    (from its centre over the square root of 2 to its centre times it) or third-octave
    band (over and times the sixth root of 2), and the width of the slices per band
    (bands,). ``per_band`` defaults to :data:`FREQUENCIES_PER_BAND` per octave."""
    per_octave = BANDS_PER_OCTAVE[bands]
    if per_band is None:
        per_band = math.ceil(FREQUENCIES_PER_BAND / per_octave)
    half = 2.0 ** (0.5 / per_octave)
    centre = np.asarray(band_centres(bands), dtype=float)
    low = centre / half
    width = low * (1.0 if per_octave == 1 else half**2 - 1.0) / per_band
    return low[:, None] + width[:, None] * (np.arange(per_band) + 0.5), width


# -- edges --------------------------------------------------------------------------


@dataclass
class Edges:
    """The diffracting edges of a model, as straight segments.

    Each edge is a wedge between face 0 and face n that is open over ``wedge`` times
    pi radians (between 1 and 2; exactly 2 for the free edge of a surface, where face 0
    and face n are the two sides of the same face). Angles around an edge are measured
    from face 0 towards its ``normal``, through the open side.
    """

    start: np.ndarray  # (E, 3)
    direction: np.ndarray  # (E, 3) unit vectors along the edge
    length: np.ndarray  # (E,)
    along: np.ndarray  # (E, 3) unit vectors in face 0, across the edge, away from it
    normal: np.ndarray  # (E, 3) unit normals of face 0 on the open side
    wedge: np.ndarray  # (E,) open angle over pi
    face: np.ndarray  # (E, 2) face 0 and face n
    plane: np.ndarray  # (E, 2) their planes
    reflection: np.ndarray  # (E, 2, bands) specular pressure reflection factors
    #: (E, 2) whether the paths over each edge fade at its start and at its end (1) or
    #: stop there (0), (E, 2) the one other edge it meets at a corner there, or -1, and
    #: (E, 2) whether a face across it closes the end (end_fades)
    fade: np.ndarray | None = None
    corner: np.ndarray | None = None
    closed: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.length)

    @property
    def end(self) -> np.ndarray:
        return self.start + self.direction * self.length[:, None]

    def bisector(self) -> np.ndarray:
        """(E, 3) unit vectors from each edge into the middle of its open side."""
        half = 0.5 * np.pi * self.wedge[:, None]
        return np.cos(half) * self.along + np.sin(half) * self.normal

    def _across(self, index: np.ndarray, points: np.ndarray):
        v = points - self.start[index]
        t = np.einsum("ij,ij->i", v, self.direction[index])
        return t, v - t[:, None] * self.direction[index]

    def distances(self, index: np.ndarray, points: np.ndarray):
        """Position along edge ``index`` of each point and distance from it, as
        :meth:`frame` has them."""
        t, w = self._across(index, points)
        return t, np.linalg.norm(w, axis=1)

    def frame(self, index: np.ndarray, points: np.ndarray):
        """Position along edge ``index`` of each point, distance from it and angle around
        it from face 0, and whether the point lies in the open side of the wedge."""
        t, w = self._across(index, points)
        rho = np.linalg.norm(w, axis=1)
        phi = np.arctan2(
            np.einsum("ij,ij->i", w, self.normal[index]),
            np.einsum("ij,ij->i", w, self.along[index]),
        )
        phi = np.where(phi < -1e-9, phi + 2.0 * np.pi, np.maximum(phi, 0.0))
        inside = phi <= np.pi * self.wedge[index] + 1e-9
        return t, rho, phi, inside


def find_edges(model: TraceModel, min_bend_deg: float = MIN_BEND_DEG) -> Edges:
    """The edges of ``model`` that diffract (see the module notes); collinear pieces of
    one edge between the same two planes are joined."""
    geometry, owner, h0, h1, single, theta, side, keep = _wedges(model, min_bend_deg)
    normals = model.plane_normal[model.face_plane]  # into the room when oriented
    parts = []
    # Two faces: a wedge, if it opens far enough beyond flat towards the room.
    p0, p1, e, a0 = geometry(h0)
    face0, face1 = owner[h0], owner[h1]
    normal = np.where((side > 0.0)[:, None], -normals[face0], normals[face0])
    parts.append((p0, p1, e, a0, normal, (2.0 * np.pi - theta) / np.pi, face0, face1, keep))
    # One face: the free edge of a surface, a wedge open all round.
    p0, p1, e, a0 = geometry(single)
    face0 = owner[single]
    parts.append(
        (
            p0,
            p1,
            e,
            a0,
            normals[face0],
            np.full(len(single), 2.0),
            face0,
            face0,
            np.ones(len(single), dtype=bool),
        )
    )
    if model.sky is not None:
        parts = [(*part[:8], part[8] & _outdoors(model, part)) for part in parts]
    p0, p1, e, along, normal, wedge, face0, face1 = (
        np.concatenate([part[i][part[8]] for part in parts]) for i in range(8)
    )
    edges = _join(model, p0, p1, e, along, normal, wedge, face0, face1)
    edges.fade, edges.corner, edges.closed = end_fades(model, edges)
    return edges


#: A face narrower than this (m) between two corners of a solid that bend sound is a thin
#: slab's (:func:`thin_slabs`).
THIN_SLAB_M = 0.1


def thin_slabs(edges: Edges, width: float = THIN_SLAB_M) -> tuple[np.ndarray, np.ndarray]:
    """The faces narrower than ``width`` m between two corners of a solid that bend sound,
    parallel and side by side: the top or the end of a thin slab, such as a desk screen,
    a door leaf or a pane drawn with its thickness. Over such a face the path over both
    corners (``second_order``) is too low, the more so the narrower the face is against
    the wavelength, and ``first_order`` and ``direct`` have no path over it (see the
    validation report's known issues). Returns (P, 2) the face of each corner in the
    narrow face's plane and (P,) the face's width."""
    none = np.zeros((0, 2), dtype=np.int64), np.zeros(0)
    solid = np.flatnonzero(edges.wedge < 2.0 - 1e-9)
    if len(solid) < 2:
        return none
    # Each corner once for each of its two faces: the plane, and the unit vector across
    # the corner into that face (face n lies wedge * pi round from face 0).
    edge = np.concatenate([solid, solid])
    side = np.repeat([0, 1], len(solid))
    turn = np.pi * edges.wedge[edge]
    into = np.where(
        (side == 0)[:, None],
        edges.along[edge],
        np.cos(turn)[:, None] * edges.along[edge] + np.sin(turn)[:, None] * edges.normal[edge],
    )
    direction = edges.direction[edge]
    biggest = np.abs(direction).argmax(axis=1)
    sign = np.sign(direction[np.arange(len(edge)), biggest])
    keys = np.column_stack(
        [edges.plane[edge, side], np.round(direction * sign[:, None] / 1e-6)]
    ).astype(np.int64)
    group = np.unique(keys, axis=0, return_inverse=True)[1].reshape(-1)
    found = []
    for g in np.flatnonzero(np.bincount(group) > 1):
        rows = np.flatnonzero(group == g)
        a, b = (rows[i] for i in np.triu_indices(len(rows), k=1))
        line = direction[a]
        gap = edges.start[edge[b]] - edges.start[edge[a]]
        t0 = (gap * line).sum(axis=1)
        across = gap - t0[:, None] * line
        apart = np.linalg.norm(across, axis=1)
        # Each corner's face runs towards the other, and the two overlap along their line.
        towards = ((across * into[a]).sum(axis=1) > 0.0) & ((across * into[b]).sum(axis=1) < 0.0)
        t1 = t0 + edges.length[edge[b]] * (edges.direction[edge[b]] * line).sum(axis=1)
        overlap = np.minimum(np.maximum(t0, t1), edges.length[edge[a]])
        overlap -= np.maximum(np.minimum(t0, t1), 0.0)
        hit = (apart > 0.0) & (apart < width) & towards & (overlap > apart)
        pair = np.column_stack(
            [edges.face[edge[a[hit]], side[a[hit]]], edges.face[edge[b[hit]], side[b[hit]]]]
        )
        found.append((pair, apart[hit]))
    if not found:
        return none
    return (
        np.concatenate([pair for pair, _ in found]).astype(np.int64),
        np.concatenate([width for _, width in found]),
    )


def sheets(model: TraceModel, min_bend_deg: float = MIN_BEND_DEG) -> np.ndarray:
    """(F,) the sheet each face of ``model`` belongs to, a label: the faces that
    :func:`find_edges` looks at, joined where two of them share an edge of the mesh that
    is no inside corner, one that bends by less than ``min_bend_deg`` (a curved barrier's
    facets, a flat wall's triangles) or that diffracts (a barrier's bend, a building's
    corners and the edges of its roof): one barrier, one building, one pillar each. An
    inside corner (a pillar's foot on the floor, where two walls of a room meet) parts
    them. In a model that is not oriented, which says not which side of a face is solid,
    no bend can be told from an inside corner, and only those of less than
    ``min_bend_deg`` join."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    _, owner, h0, h1, _, theta, _, keep = _wedges(model, min_bend_deg)
    join = theta > np.pi - math.radians(min_bend_deg)
    if model.oriented:
        join |= keep
    count = len(model.face_plane)
    graph = coo_matrix(
        (np.ones(int(join.sum())), (owner[h0][join], owner[h1][join])), shape=(count, count)
    )
    return connected_components(graph, directed=False)[1]


def _wedges(
    model: TraceModel, min_bend_deg: float
) -> tuple[
    Callable, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """The edges of the mesh that two of ``model``'s solid faces share, as
    :func:`_halves` gives them, with the half on the face of the lower plane first; the
    angle between the two faces, which side of the first face's normal the second lies
    on, and whether the edge diffracts: it opens far enough beyond flat towards the room.
    Also :func:`_halves`' geometry, the faces of the halves and the halves of the edges
    of one face."""
    geometry, owner, h0, h1, single = _halves(model)
    normals = model.plane_normal[model.face_plane]  # into the room when oriented
    swap = model.face_plane[owner[h0]] > model.face_plane[owner[h1]]
    h0, h1 = np.where(swap, h1, h0), np.where(swap, h0, h1)
    a0, a1 = geometry(h0)[3], geometry(h1)[3]
    theta = np.arccos(np.clip(np.einsum("ij,ij->i", a0, a1), -1.0, 1.0))
    side = np.einsum("ij,ij->i", normals[owner[h0]], a1)
    keep = theta <= np.pi - math.radians(min_bend_deg)
    if model.oriented:
        # Face n lies behind face 0: the solid is inside the angle. Between faces with a
        # room on both sides (a bent panel), the side that opens wider diffracts, and
        # between two faces back to back (a panel drawn as two), the edge is a free one.
        folded = np.einsum("ij,ij->i", a0, a1) >= 1.0 - 1e-12
        keep &= (side < 0.0) | model.face_two_sided[owner[h0]] | folded
    return geometry, owner, h0, h1, single, theta, side, keep


def _halves(model: TraceModel) -> tuple[Callable, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The edges of the mesh of ``model``'s solid faces (with an outdoor scene's sky, which
    is an opening but no hole: the ground goes on past it), as halves, one for each
    corner of a face: a function of halves that gives the ends of each, its direction and
    the unit vector across it in its face, away from it; the face of each half; the two
    halves of each edge that two faces share, and the halves of the edges of one face."""
    mesh = model.room.mesh
    vertices = np.asarray(mesh.vertices, dtype=float)
    solid = ~model.transparent  # openings are holes here
    if model.sky is not None:
        solid |= model.sky
    solid = np.flatnonzero(solid)
    faces = mesh.faces[solid]
    first = faces.reshape(-1)
    second = faces[:, [1, 2, 0]].reshape(-1)
    opposite = faces[:, [2, 0, 1]].reshape(-1)
    owner = np.repeat(solid, 3)
    lo, hi = np.minimum(first, second), np.maximum(first, second)
    order = np.argsort(lo * len(vertices) + hi, kind="stable")
    _, starts, uses = np.unique(
        (lo * len(vertices) + hi)[order], return_index=True, return_counts=True
    )

    def geometry(half: np.ndarray):
        p0, p1 = vertices[lo[half]], vertices[hi[half]]
        length = np.linalg.norm(p1 - p0, axis=1)
        e = (p1 - p0) / np.maximum(length, 1e-300)[:, None]
        v = vertices[opposite[half]] - p0
        a = v - np.einsum("ij,ij->i", v, e)[:, None] * e
        a /= np.maximum(np.linalg.norm(a, axis=1), 1e-300)[:, None]
        return p0, p1, e, a

    pair = starts[uses == 2]
    return geometry, owner, order[pair], order[pair + 1], order[starts[uses == 1]]


def _outdoors(model: TraceModel, part) -> np.ndarray:
    """Which edges of an outdoor scene diffract: not those the sky meets, where the
    ground goes on and the air is open, nor those on the ground, where it closes the
    corner of a wall or barrier that stands on it, nor the inside corners of buildings.

    A building is open underneath, so there is air on both sides of its walls and the
    model cannot tell its outside corners from its inside ones; but its faces point out
    of it, and an edge between two of them is an outside corner when the side ``part``
    takes as open (``normal``) is the side a face points to."""
    p0, p1, normal, face0, face1 = part[0], part[1], part[4], part[6], part[7]
    layout = model.room.outdoor
    if layout.terrain is None:
        grounded = on_ground(p0, model.ground) & on_ground(p1, model.ground)
    else:
        # Edges at or below the terrain are buried in it, its own ridges included: the
        # sound over the terrain's crests is :mod:`acoustic_spaces.engine.crests`'s.
        grounded = (p0[:, 2] <= layout.ground_at(p0) + ON_GROUND_M) & (
            p1[:, 2] <= layout.ground_at(p1) + ON_GROUND_M
        )
    building = model.room.building_faces()
    out = model.room.mesh.face_normals()[face0]
    inside = building[face0] & building[face1] & (np.einsum("ij,ij->i", out, normal) < 0.0)
    return ~(model.sky[face0] | model.sky[face1] | grounded | inside)


def _join(model, p0, p1, e, along, normal, wedge, face0, face1) -> Edges:
    """Join collinear pieces between the same faces' planes and materials."""
    bands = model.absorption.shape[1]
    if len(p0) == 0:
        return Edges(
            start=np.zeros((0, 3)),
            direction=np.zeros((0, 3)),
            length=np.zeros(0),
            along=np.zeros((0, 3)),
            normal=np.zeros((0, 3)),
            wedge=np.zeros(0),
            face=np.zeros((0, 2), dtype=np.int64),
            plane=np.zeros((0, 2), dtype=np.int64),
            reflection=np.zeros((0, 2, bands)),
        )
    from scipy.spatial import cKDTree

    size = float(np.ptp(model.room.mesh.vertices, axis=0).max()) or 1.0
    tol = 1e-6 * size
    # One direction per line: its largest component positive.
    flip = np.take_along_axis(e, np.abs(e).argmax(axis=1)[:, None], 1)[:, 0] < 0
    e = np.where(flip[:, None], -e, e)
    p0, p1 = np.where(flip[:, None], p1, p0), np.where(flip[:, None], p0, p1)
    t0 = np.einsum("ij,ij->i", p0, e)
    t1 = np.einsum("ij,ij->i", p1, e)
    foot = p0 - t0[:, None] * e  # the point of the line nearest the origin
    materials = model.room.face_materials
    key = np.column_stack(
        [
            model.face_plane[face0],
            model.face_plane[face1],
            materials[face0],
            materials[face1],
            np.round(np.column_stack([e, along, normal, wedge]) / 1e-6),
            np.round(foot / tol),
        ]
    ).astype(np.int64)
    unique, inverse = np.unique(key, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    # One line for the pieces whose keys are at most one apart in every number, on
    # either side of a rounding step, with their directions either way: which component
    # of a line at 45 degrees to two axes is the largest depends on how its ends were
    # rounded. Their planes and materials are the same (whole numbers, made three apart
    # where they differ).
    count = len(unique)
    either = np.concatenate([unique, unique]).astype(float)
    either[:, :4] *= 3.0
    either[count:, 4:7] *= -1.0
    pairs = cKDTree(either).query_pairs(1.5, p=np.inf, output_type="ndarray") % count
    line = _components(count, pairs[:, 0], pairs[:, 1])
    group = line[inverse]
    # Each piece in the direction of its line's first key.
    first = np.full(count, count, dtype=np.int64)
    np.minimum.at(first, line, np.arange(count))
    turn = np.einsum("ij,ij->i", unique[inverse, 4:7], unique[first[group], 4:7]) < 0
    if turn.any():
        e = np.where(turn[:, None], -e, e)
        p0, p1 = np.where(turn[:, None], p1, p0), np.where(turn[:, None], p0, p1)
        t0 = np.einsum("ij,ij->i", p0, e)
        t1 = np.einsum("ij,ij->i", p1, e)
        foot = p0 - t0[:, None] * e
    chosen, begin, finish = [], [], []
    for i in np.lexsort((t0, group)):
        if chosen and group[chosen[-1]] == group[i] and t0[i] <= finish[-1] + tol:
            finish[-1] = max(finish[-1], t1[i])
        else:
            chosen.append(i)
            begin.append(t0[i])
            finish.append(t1[i])
    chosen = np.array(chosen, dtype=np.int64)
    begin, finish = np.array(begin), np.array(finish)
    faces = np.column_stack([face0[chosen], face1[chosen]]).astype(np.int64)
    kept = 1.0 - model.absorption[faces]
    if model.face_impedance is not None or model.ground_part is not None:
        kept[model.factor_faces(faces)] = 1.0  # their reflection factor comes in on the way
    return Edges(
        start=foot[chosen] + begin[:, None] * e[chosen],
        direction=e[chosen],
        length=finish - begin,
        along=along[chosen],
        normal=normal[chosen],
        wedge=wedge[chosen],
        face=faces,
        plane=model.face_plane[faces].astype(np.int64),
        reflection=np.sqrt(kept * (1.0 - model.scattering[faces])),
    )


def _meeting(edges: Edges, tol: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each end of ``edges`` (the starts, then the ends, (2E,) each): whether an edge
    goes on from it in line (within ``_COLLINEAR_DEG``), whether every edge that meets
    it there at an angle is a thin screen's (an end no edge meets counts as so met),
    and the one edge that meets it there, or -1 (none, or several)."""
    from scipy.spatial import cKDTree

    count = len(edges)
    points = np.concatenate([edges.start, edges.end])
    outward = np.concatenate([-edges.direction, edges.direction])
    which = np.concatenate([np.arange(count), np.arange(count)])
    thin = np.isclose(edges.wedge, 2.0)
    collinear = np.zeros(2 * count, dtype=bool)
    met = np.ones(2 * count, dtype=bool)
    neighbour = np.full(2 * count, -1, dtype=np.int64)
    pairs = cKDTree(points).query_pairs(tol, output_type="ndarray")
    if len(pairs):
        a, b = pairs[:, 0], pairs[:, 1]
        other = which[a] != which[b]
        a, b = a[other], b[other]
        # The cosine of the turn from one edge into the other at their common end: none
        # (it goes on) or some (they meet; edges doubling back do not).
        turn = -np.einsum("ij,ij->i", outward[a], outward[b])
        aligned = math.cos(math.radians(_COLLINEAR_DEG))
        straight = turn >= aligned
        np.logical_or.at(collinear, a, straight)
        np.logical_or.at(collinear, b, straight)
        meet = ~straight & (turn > -aligned)
        np.logical_and.at(met, a[meet], thin[which[b[meet]]])
        np.logical_and.at(met, b[meet], thin[which[a[meet]]])
        # The one edge met at a corner: where several meet, none.
        met_by = np.zeros(2 * count, dtype=np.int64)
        np.add.at(met_by, a[meet], 1)
        np.add.at(met_by, b[meet], 1)
        neighbour[a[meet]], neighbour[b[meet]] = which[b[meet]], which[a[meet]]
        neighbour[met_by != 1] = -1
    return collinear, met, neighbour


def thin_ends(model: TraceModel, edges: Edges) -> np.ndarray:
    """(E, 2) whether each end of ``edges`` is a thin screen's end where every edge that
    meets it at an angle is a thin screen's too (a free end, a corner of thin screens, a
    bend of a screen's top): the ends where paths over two edges in turn
    (:meth:`EdgeDiffraction._double`) count by half on the end itself, as a path over
    one edge fades there (and, with the edge diffraction's ``edge_paths``, fade out past
    it as that path does). At a solid's end (a box's corner, where three edges meet) the
    paths over one edge fade too (:func:`end_fades`), but those over two stop at the
    end: as on an endless edge, on the end itself whole, or with ``edge_paths`` fading
    near it as the paths over one edge do, to half on the end itself."""
    count = len(edges)
    if count == 0:
        return np.zeros((0, 2), dtype=bool)
    size = float(np.ptp(model.room.mesh.vertices, axis=0).max()) or 1.0
    met = _meeting(edges, 1e-6 * size)[1]
    thin = np.isclose(edges.wedge, 2.0)
    return (np.concatenate([thin, thin]) & met).reshape(2, count).T.copy()


def end_fades(model: TraceModel, edges: Edges) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(E, 2) whether the paths over each edge fade at its start and at its end (1.0) or
    stop there (0.0, :func:`along_edge`), (E, 2) the one other edge that meets it there
    at a corner of thin screens where both fade (:func:`corners`), or -1, and (E, 2)
    whether a face across the edge closes the end, where the edge goes on as its image.

    A path over an edge comes from the stretch of it round the point it touches, about a
    Fresnel zone long; near an end only part of that stretch is there. An end the edge
    goes on from, in a collinear edge or as its own image in a face across it (the
    ground under a barrier's end or a building's corner, the wall a balcony front ends
    at), cuts nothing off: 0, the paths stop there as on an endless edge. At any other
    end (a free end, a corner where other edges meet it at any angle, a solid block's
    corner, a bend of a screen's top) they fade: 1, each term of the edge the edge's own
    part of it, as the
    Biot-Tolstoy-Medwin integral over the finite edge has it near the path's point
    (:func:`_cumulative`). On its shadow or reflection boundary a term then comes from
    that point alone, so the edge carries all of the boundary's step while the point
    lies on it, whatever the edges it meets do, and none past its end; away from the
    boundary it fades through its end over the Fresnel zone, as do the terms of the
    edges that meet it there.
    """
    count = len(edges)
    if count == 0:
        empty = np.full((0, 2), -1, dtype=np.int64)
        return np.ones((0, 2)), empty, np.zeros((0, 2), dtype=bool)
    size = float(np.ptp(model.room.mesh.vertices, axis=0).max()) or 1.0
    tol = 1e-6 * size
    points = np.concatenate([edges.start, edges.end])  # the starts, then the ends
    outward = np.concatenate([-edges.direction, edges.direction])
    which = np.concatenate([np.arange(count), np.arange(count)])
    # Every edge fades where it does not go on, a solid wedge's as a thin screen's: each
    # term its own part, by its boundary (_cumulative), as the BTM integral over the
    # finite edge has it, which at a solid block's corner is within 0.15 dB of that
    # integral (an end that stopped there stepped by up to 6.7 dB). A corner shares a
    # term on a boundary through it (corners) where two thin screens' edges meet, and
    # only there (thin_ends): where three edges meet (a box's corner), or a solid's,
    # each edge gives its own part, half of a term on its boundary.
    thin = np.isclose(edges.wedge, 2.0)
    collinear, met, neighbour = _meeting(edges, tol)
    sides = edges.bisector()
    closed = _closed_ends(model, points, outward, np.concatenate([sides, sides]), tol)
    fade = np.where(~collinear & ~closed, 1.0, 0.0)
    # A corner is one of two thin screens' edges where both fade.
    neighbour[(fade == 0.0) | ~(thin[which] & met)] = -1
    back = neighbour.reshape(2, count).T
    both = np.zeros(2 * count, dtype=bool)
    for end in (0, 1):
        rows = np.flatnonzero(back[:, end] >= 0)
        point = edges.start[rows] if end == 0 else edges.end[rows]
        other = back[rows, end]
        far = np.linalg.norm(edges.start[other] - point, axis=1) > tol
        both[end * count + rows] = fade.reshape(2, count)[far.astype(int), other] > 0.0
    neighbour[~both] = -1
    return (
        fade.reshape(2, count).T.copy(),
        neighbour.reshape(2, count).T.copy(),
        (closed & ~collinear).reshape(2, count).T.copy(),
    )


def corners(edges: Edges) -> tuple[np.ndarray, np.ndarray]:
    """For the ends of the edges at a corner of a thin screen (``edges.corner``,
    :func:`end_fades`): (E, 2) the share of the wave the screen hides there seen across
    its face (:func:`corner_shares`, along the normal of the edge's face 0), and (E, 2, 3)
    the point just off the corner on the open side of both edges, as a multiple of the
    rays' offset from the corner; 1/2 and 0 at the other ends."""
    count = len(edges)
    share = np.full((count, 2), 0.5)
    off = np.zeros((count, 2, 3))
    if edges.corner is None or count == 0:
        return share, off
    bisector = edges.bisector()
    for end in (0, 1):
        rows = np.flatnonzero(edges.corner[:, end] >= 0)
        if not len(rows):
            continue
        other = edges.corner[rows, end]
        ends = np.full(len(rows), end)
        share[rows, end] = corner_shares(edges, rows, ends, edges.normal[rows])
        # One offset into each edge's open side.
        apart = np.einsum("ij,ij->i", bisector[rows], bisector[other])
        off[rows, end] = (bisector[rows] + bisector[other]) / np.maximum(1.0 + apart, 0.25)[:, None]
    return share, off


def corner_shares(edges: Edges, edge: np.ndarray, end: np.ndarray, toward: np.ndarray):
    """(n,) the share of a wave that a thin screen hides at the corner at end ``end`` (n,)
    of each ``edge`` (n,) (``edges.corner``, :func:`end_fades`), for a way through the
    corner along ``toward`` (n, 3); 1/2 where the edge meets no other there.

    A straight way through the corner passes a plane across it, of which the screen
    covers the angle alpha round the corner as the way sees it (the paths near the way
    differ in length by the square of their distance from it across the way, as in the
    Kirchhoff approximation): alpha / (2 pi) of the wave is hidden (1/4 at a square
    corner seen face on, 1/2 where a screen's top only bends). The angle is the one
    between the two edges, as seen along the way, on the side the screen lies: towards
    each edge's face (``Edges.along``), which a screen that bends at the corner has on
    both of its pieces."""
    edge, end = np.asarray(edge, dtype=np.int64), np.asarray(end, dtype=np.int64)
    share = np.full(len(edge), 0.5)
    if edges.corner is None or not len(edge):
        return share
    other = edges.corner[edge, end]
    rows = np.flatnonzero(other >= 0)
    if not len(rows):
        return share
    e, o = edge[rows], other[rows]
    into, onward = _leaving(edges, e, end[rows], o)
    inward = edges.along[e] + edges.along[o]
    seen, flat = _seen_angle(into, onward, inward, np.asarray(toward, dtype=float)[rows])
    # A way along the screen's face sees no angle there: the share is the one seen
    # across the face, along the normal of the edge's face 0.
    if flat.any():
        seen[flat] = _seen_angle(into[flat], onward[flat], inward[flat], edges.normal[e[flat]])[0]
    share[rows] = seen / (2.0 * np.pi)
    return share


def _leaving(edges: Edges, edge, end, other) -> tuple[np.ndarray, np.ndarray]:
    """(n, 3) the directions in which each ``edge`` (n,) and ``other`` (n,), the edge it
    meets at its end ``end`` (n,), leave that corner."""
    start = (np.asarray(end) == 0)[:, None]
    point = np.where(start, edges.start[edge], edges.end[edge])
    into = np.where(start, edges.direction[edge], -edges.direction[edge])
    first = np.linalg.norm(edges.start[other] - point, axis=1) <= np.linalg.norm(
        edges.end[other] - point, axis=1
    )
    return into, np.where(first[:, None], edges.direction[other], -edges.direction[other])


def _crosses_more(edges: Edges, edge, other, along) -> np.ndarray:
    """(n,) whether each ``edge`` (n,) crosses a line along ``along`` (n, 3, unit) more
    than ``other`` (n,), the edge it meets at a corner: the sine of the angle it makes
    with the line is larger than that of ``other`` by more than :data:`_CROSSING`."""

    def sine(e):
        cosine = np.einsum("ij,ij->i", edges.direction[e], along)
        return np.sqrt(np.maximum(1.0 - cosine**2, 0.0))

    return sine(np.asarray(edge)) > sine(np.asarray(other)) + _CROSSING


def vertices(edges: Edges, tol: float):
    """The corners of solids that edges fade at: points where two or more edges of solid
    wedges (not thin screens, whose corners :func:`corners` has) end, each fading there
    (:func:`end_fades`), such as a box's corner, where three meet, or a roof's corner
    over a building's inside corner, where two do. Returns (E, 2) the vertex that each
    end of each edge lies at, or -1, (V, K) the edges that end at each vertex, padded
    with -1, (V, K) which end of each, and (V, 3) the point just off each vertex on the
    open side of all its edges, as a multiple of the rays' offset from it."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    count = len(edges)
    vertex = np.full(2 * count, -1, dtype=np.int64)
    which = np.concatenate([np.arange(count), np.arange(count)])
    ends = np.repeat(np.array([0, 1]), count)
    corner = edges.corner if edges.corner is not None else np.full((count, 2), -1)
    fading = edges.fade if edges.fade is not None else np.zeros((count, 2))
    rows = np.flatnonzero(
        (fading.T.ravel() > 0.0) & ~np.isclose(edges.wedge, 2.0)[which] & (corner.T.ravel() < 0)
    )
    pairs = np.zeros((0, 2), dtype=np.int64)
    if len(rows) > 1:
        points = np.concatenate([edges.start, edges.end])[rows]
        pairs = cKDTree(points).query_pairs(tol, output_type="ndarray")
        pairs = pairs[which[rows[pairs[:, 0]]] != which[rows[pairs[:, 1]]]]
    if not len(pairs):
        none = np.zeros((0, 0), dtype=np.int64)
        return vertex.reshape(2, count).T.copy(), none, none.copy(), np.zeros((0, 3))
    size = len(rows)
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(size, size))
    label = connected_components(graph, directed=False)[1]
    kept = np.bincount(label)[label] >= 2
    rows, label = rows[kept], np.unique(label[kept], return_inverse=True)[1].ravel()
    order = np.argsort(label, kind="stable")
    rows, label = rows[order], label[order]
    place = np.arange(len(rows)) - np.searchsorted(label, label)
    total = int(label.max()) + 1
    members = np.full((total, int(place.max()) + 1), -1, dtype=np.int64)
    member_ends = np.full(members.shape, -1, dtype=np.int64)
    members[label, place], member_ends[label, place] = which[rows], ends[rows]
    vertex[rows] = label
    # One point off each vertex on the open side of all its edges, as off a thin
    # screen's corner (corners): as far along each edge's bisector as the ray offset at
    # least.
    bisector = edges.bisector()[which[rows]]
    middle = np.zeros((total, 3))
    np.add.at(middle, label, bisector)
    least = np.full(total, np.inf)
    np.minimum.at(least, label, np.einsum("ij,ij->i", bisector, middle[label]))
    off = middle / np.maximum(least, 0.25)[:, None]
    return vertex.reshape(2, count).T.copy(), members, member_ends, off


def _in_face(edges: Edges, edge: np.ndarray, side: np.ndarray) -> np.ndarray:
    """(n, 3) the unit vectors in face 0 (``side`` 0) or face n (1) of each ``edge``,
    across the edge and away from it."""
    turn = np.where(np.asarray(side) == 0, 0.0, np.pi * edges.wedge[edge])[:, None]
    return np.cos(turn) * edges.along[edge] + np.sin(turn) * edges.normal[edge]


def _face_normal(edges: Edges, edge: np.ndarray, side: np.ndarray) -> np.ndarray:
    """(n, 3) the unit normals of face 0 (``side`` 0) or face n (1) of each ``edge`` on
    the edge's open side."""
    turn = np.where(np.asarray(side) == 0, 0.0, np.pi * edges.wedge[edge])[:, None]
    return np.cos(turn) * edges.normal[edge] - np.sin(turn) * edges.along[edge]


def vertex_shares(edges: Edges, table, edge: np.ndarray, end: np.ndarray, way: np.ndarray):
    """(n, 4) the share of each of the four terms' waves that the corner of a solid at
    end ``end`` (n,) of each ``edge`` (n,) hides from a way through it along ``way`` (n,
    3), as :func:`corner_shares` has it for a thin screen's corner: the incident wave's
    (terms 0 and 1) alpha / (2 pi), alpha being the angle the solid covers round the
    corner as the way sees it; and of the reflection off each face of the edge (term 3
    off face 0, term 2 off face n) the share the face does not reflect, beta / (2 pi)
    off the lit side, beta being the angle between the face's two edges at the corner
    as the way sees it (1/2 where the face has no other edge there). ``table`` is
    :func:`vertices`' result."""
    vertex, members, member_ends = table[0], table[1], table[2]
    edge, end = np.asarray(edge, dtype=np.int64), np.asarray(end, dtype=np.int64)
    out = np.full((len(edge), 4), 0.5)
    if not len(edge):
        return out
    v = vertex[edge, end]
    mine, mine_ends = members[v], member_ends[v]
    valid = mine >= 0
    e_all = np.maximum(mine, 0)
    leave = (
        np.where((mine_ends == 0)[..., None], edges.direction[e_all], -edges.direction[e_all])
        * valid[..., None]
    )
    way = way / np.maximum(np.linalg.norm(way, axis=1), 1e-300)[:, None]

    def across(x):
        return x - np.sum(x * way[:, None, :], axis=-1, keepdims=True) * way[:, None, :]

    # The solid lies round the corner towards the inside of every edge there (against
    # their bisectors), and covers, seen along the way, the angle between the outermost
    # of its edges.
    inward = -np.sum(edges.bisector()[e_all] * valid[..., None], axis=1)
    w = across(inward[:, None, :])
    u = across(leave)
    turn = np.arctan2(np.sum(np.cross(w, u) * way[:, None, :], axis=-1), np.sum(w * u, axis=-1))
    seen = valid & (np.linalg.norm(u, axis=-1) > 1e-6) & (np.linalg.norm(w, axis=-1) > 1e-6)
    hi = np.where(seen, turn, -np.inf).max(axis=1)
    lo = np.where(seen, turn, np.inf).min(axis=1)
    enough = seen.sum(axis=1) >= 2
    out[enough, :2] = ((hi - lo)[enough] / (2.0 * np.pi))[:, None]
    into = np.where((end == 0)[:, None], edges.direction[edge], -edges.direction[edge])
    for side, term in ((0, 3), (1, 2)):
        plane = edges.plane[edge, side]
        planes = edges.plane[e_all]
        shared = (planes[..., 0] == plane[:, None]) | (planes[..., 1] == plane[:, None])
        other = valid & (mine != edge[:, None]) & shared
        rows = np.flatnonzero(other.any(axis=1))
        if not len(rows):
            continue
        pick = np.argmax(other[rows], axis=1)
        o = e_all[rows, pick]
        onward = leave[rows, pick]
        o_side = np.where(edges.plane[o, 0] == plane[rows], 0, 1)
        sides = np.full(len(rows), side)
        inside = _in_face(edges, edge[rows], sides) + _in_face(edges, o, o_side)
        beta, flat = _seen_angle(into[rows], onward, inside, way[rows])
        if flat.any():
            normal = _face_normal(edges, edge[rows], sides)
            beta[flat] = _seen_angle(into[rows][flat], onward[flat], inside[flat], normal[flat])[0]
        out[rows, term] = beta / (2.0 * np.pi)
    return out


def _through(model: TraceModel, edges: Edges, edge, before, point, after, tolerance):
    """(n, 3) whether the way from ``before`` (n, 3) to ``after`` passes through ``point``
    (n, 3) on ``edge`` (n,), within ``tolerance`` (m) of it: straight (the incident
    wave's way), and reflected off the plane of the edge's face 0 and off that of its
    face n (the ways of its faces' reflections, which on a thin screen lie in one plane
    both)."""
    out = []
    for start in (
        before,
        model.mirror(before, edges.plane[edge, 0]),
        model.mirror(before, edges.plane[edge, 1]),
    ):
        line = after - start
        square = np.maximum(np.einsum("ij,ij->i", line, line), 1e-300)
        part = np.einsum("ij,ij->i", point - start, line) / square
        miss = np.linalg.norm(np.cross(point - start, line), axis=1) / np.sqrt(square)
        out.append((miss <= tolerance) & (part > 0.0) & (part < 1.0))
    return np.column_stack(out)


def _on_boundary_terms(n, eps, through) -> np.ndarray:
    """(n, 4) the terms on their boundaries of the waves whose ways pass through the
    point the path touches (``through``, (n, 3), :func:`_through`): of the incident
    wave's two terms (for edges open over ``n`` (n,) pi, at the terms' angles ``eps``
    (n, 4), :func:`_term_angles`) the one nearer its boundary, and of the two of the
    faces' reflections likewise, where the way reflected off that face's plane passes
    (term 3 is face 0's reflection, term 2 face n's)."""
    on = 2.0 * n[:, None] * np.abs(np.sin(eps / (2.0 * n[:, None])))
    out = np.zeros(on.shape, dtype=bool)
    rows = np.arange(len(on))
    out[rows, np.argmin(on[:, :2], axis=1)] = through[:, 0]
    nearer = 2 + np.argmin(on[:, 2:], axis=1)
    out[rows, nearer] = np.where(nearer == 3, through[:, 1], through[:, 2])
    return out


def _seen_angle(into, onward, inward, way) -> tuple[np.ndarray, np.ndarray]:
    """(n,) the angle round a corner, seen along ``way`` (n, 3), from the edge leaving it
    along ``into`` (n, 3) to the one leaving along ``onward`` through the side ``inward``
    (towards the screen) lies on, and (n,) where the way runs along one of the three, so
    that it sees no angle."""
    way = way / np.maximum(np.linalg.norm(way, axis=1), 1e-300)[:, None]

    def across(x):
        return x - np.einsum("ij,ij->i", x, way)[:, None] * way

    u, v, w = across(into), across(onward), across(inward)

    def turn(x):
        """The angle round the way from ``w`` to ``x``."""
        return np.arctan2(np.einsum("ij,ij->i", np.cross(w, x), way), np.einsum("ij,ij->i", w, x))

    a, b = turn(u), turn(v)
    # Past w where the two edges lie on either side of it, the long way round where
    # they lie on one side.
    seen = np.where(a * b <= 0.0, np.abs(a) + np.abs(b), 2.0 * np.pi - np.abs(a - b))
    norms = np.column_stack([np.linalg.norm(x, axis=1) for x in (u, v, w)])
    return seen, norms.min(axis=1) < 1e-6


def _standing_planes(model: TraceModel, edges: Edges, tol: float) -> np.ndarray:
    """(P,) whether some edge of ``edges`` stands on each plane of ``model``: the plane
    closes an end of the edge (``edges.closed``, where the edge goes on as its image), lies
    across the edge's line (within _CLOSING_DEG of it) and holds that end within ``tol``
    (as :func:`end_fades` takes the ends)."""
    out = np.zeros(len(model.plane_normal), dtype=bool)
    if edges.closed is None:
        return out
    closing = math.cos(math.radians(_CLOSING_DEG))
    normal, offset = model.plane_normal, model.plane_offset
    for end, point in enumerate((edges.start, edges.end)):
        rows = np.flatnonzero(edges.closed[:, end])
        for begin in range(0, len(rows), 512):
            part = rows[begin : begin + 512]
            holds = np.abs(products.product(point[part], normal.T) - offset[None, :]) <= tol
            across = np.abs(products.product(edges.direction[part], normal.T)) >= closing
            out |= np.any(holds & across, axis=0)
    return out


def _closed_ends(model: TraceModel, points, outward, sides, tol) -> np.ndarray:
    """Whether each end (``points``, the edge leaving it against ``outward``, its open
    side towards ``sides``) lies on a face across the edge's line that reflects towards
    the edge, where the edge goes on as its image: the ground or a solid face that goes
    on from the end into the edge's open side. At a convex corner (of a box) the faces
    across the edge lie behind it, and the end does not close."""
    closing = math.cos(math.radians(_CLOSING_DEG))
    into = -outward  # along the edge, away from its end
    closed = np.zeros(len(points), dtype=bool)
    if model.ground is not None:
        layout = model.room.outdoor
        if layout is not None and layout.terrain is not None:
            grounded = points[:, 2] <= layout.ground_at(points) + ON_GROUND_M
        else:
            grounded = on_ground(points, model.ground)
        closed |= grounded & (into[:, 2] >= closing)
    mesh = model.room.mesh
    vertices = np.asarray(mesh.vertices, dtype=float)
    solid = np.flatnonzero(~model.transparent)
    planes = model.face_plane[solid]
    order = np.argsort(planes, kind="stable")
    ranked = planes[order]
    normal, offset = model.plane_normal, model.plane_offset
    for begin in range(0, len(points), 512):
        rows = np.arange(begin, min(begin + 512, len(points)))
        along = products.product(points[rows], normal.T) - offset[None, :]
        across = np.abs(products.product(into[rows], normal.T)) >= closing
        hit_rows, hit_planes = np.nonzero(across & (np.abs(along) <= tol))
        for row, plane in zip(rows[hit_rows], hit_planes, strict=True):
            if closed[row]:
                continue
            # The face must reflect towards the edge (its front, or either side).
            if model.oriented and not model.plane_two_sided[plane]:
                if float(normal[plane] @ into[row]) <= 0.0:
                    continue
            lo, hi = np.searchsorted(ranked, [plane, plane + 1])
            faces = solid[order[lo:hi]]
            if not len(faces):
                continue
            side = sides[row] - float(sides[row] @ normal[plane]) * normal[plane]
            side /= max(float(np.linalg.norm(side)), 1e-300)
            beside = points[row] + 100.0 * tol * side
            if _on_triangles(beside, vertices[mesh.faces[faces]], tol):
                closed[row] = True
    return closed


def _on_triangles(point: np.ndarray, triangles: np.ndarray, tol: float) -> bool:
    """Whether ``point``, in the triangles' plane, lies on any of ``triangles`` (T, 3,
    3), their edges included."""
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    v0, v1, v2 = b - a, c - a, point[None, :] - a
    d00 = np.einsum("ij,ij->i", v0, v0)
    d01 = np.einsum("ij,ij->i", v0, v1)
    d11 = np.einsum("ij,ij->i", v1, v1)
    d20 = np.einsum("ij,ij->i", v2, v0)
    d21 = np.einsum("ij,ij->i", v2, v1)
    denominator = d00 * d11 - d01**2
    ok = denominator > 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        v = (d11 * d20 - d01 * d21) / denominator
        w = (d00 * d21 - d01 * d20) / denominator
    scale = np.sqrt(np.maximum(d00, d11))
    eps = tol / np.maximum(scale, 1e-300)
    return bool(np.any(ok & (v >= -eps) & (w >= -eps) & (v + w <= 1.0 + eps)))


def _fade_reach(r1, r2, sin_beta, k_min: float | np.ndarray) -> np.ndarray:
    """How far (m) past a fading end of an edge a path touching its line at distances
    ``r1`` and ``r2`` from the source and listener sides, at ``sin_beta`` to it, is
    followed: FADE_REACH over the Fresnel integral's argument per metre at ``k_min``."""
    spread = np.sqrt(np.pi * r1 * r2 / ((r1 + r2) * k_min))
    return FADE_REACH * spread / np.maximum(sin_beta, _FADE_MIN_SINE)


def fade_window(distance, reach) -> np.ndarray:
    """How much of what an end of an edge does to a path counts where the path touches
    the edge's line ``distance`` (m) from that end: all of it up to FADE_TAPER /
    FADE_REACH of ``reach`` (m, :func:`_fade_reach`), then less, down to none at
    ``reach`` (shaped like the two together)."""
    start = FADE_TAPER / FADE_REACH * reach
    x = np.clip((distance - start) / np.maximum(reach - start, 1e-300), 0.0, 1.0)
    return 0.5 * (1.0 + np.cos(np.pi * x))


def near_fading_end(fades, t_k, length, r1, r2, sin_beta, k_min: float):
    """(C,) whether each path over an edge touches its line within reach of an end that
    fades (``fades`` (C, 2), :func:`end_fades`), and (C,) that reach
    (:func:`_fade_reach`). There its terms count whether their paths are found or not."""
    reach = _fade_reach(r1, r2, sin_beta, k_min)
    near = (fades[:, 0] > 0.0) & (t_k < reach)
    near |= (fades[:, 1] > 0.0) & (length - t_k < reach)
    return near, reach


def _fresnel_tail_share(u: np.ndarray) -> np.ndarray:
    """The integral of exp(-j pi t^2 / 2) from ``u`` >= 0 to infinity over that along the
    whole line: erfc(u sqrt(pi / 2) e^(j pi / 4)) / 2."""
    tail_c, tail_s = fresnel_tail(u)
    return (tail_c - 1j * tail_s) / (1.0 - 1j)


def _weighted_tail(u: np.ndarray, v: np.ndarray, at: np.ndarray | None = None) -> np.ndarray:
    """The integral of exp(-j pi t^2 / 2) / (t^2 + v^2) from ``u`` >= 0 to infinity over
    that along the whole line, for ``v`` >= 0 (shaped like ``u``): 1/2 at u = 0, the
    Fresnel integral's share (:func:`_fresnel_tail_share`) for large v, and for v = 0
    nothing beyond any u > 0.

    With q = u sqrt(pi / 2), p = v sqrt(pi / 2) and f the Fresnel integral's share:
    where the smaller of p and q is at most _TAIL_SWITCH, from W(x, y), the integral of
    exp(-j x^2 (1 + s^2)) / (1 + s^2) over s from 0 to y / x <= 1 (Owen's T function at
    a complex argument, by Gauss-Legendre quadrature: its phase turns by y^2 at most),
    1/2 - W(p, q) / (2 pi f(p)) for q <= p and, as W(p, q) + W(q, p) =
    pi (f(p) + f(q) - 2 f(p) f(q)), (W(q, p) / pi - f(q) (1 - 2 f(p))) / (2 f(p)) for
    q > p. Elsewhere along the path of steepest descent from q, t^2 = q^2 - j s, by
    Gauss-Laguerre quadrature. Good to about 1e-8, as the Fresnel integrals are.

    Each value is its own, whatever values are taken with it: each quadrature is a sum
    over its value's row, and :func:`fresnel_tail` gives each value its own. The values
    are taken :data:`_TAIL_BLOCK` at a time. With ``at`` (integers shaped like ``v``),
    value i is that for u.flat[at[i]]: the steepest descent's square roots, which depend
    on u alone, are then taken once for each u that a block's values ask for.
    """
    u, v = np.asarray(u, dtype=float), np.asarray(v, dtype=float)
    if at is None:
        u, v = np.broadcast_arrays(u, v)
        values = u.ravel()
    else:
        every, at = u.ravel(), np.asarray(at).ravel()
    shape, v = v.shape, v.ravel()
    out = np.empty(v.size, dtype=complex)
    for a in range(0, v.size, _TAIL_BLOCK):
        b = slice(a, a + _TAIL_BLOCK)
        if at is None:
            out[b] = _tail_block(values[b], v[b], None, None)
        else:
            out[b] = _tail_block(every[at[b]], v[b], at[b], every)
    return out.reshape(shape)


def _tail_block(u: np.ndarray, v: np.ndarray, at, every) -> np.ndarray:
    """:func:`_weighted_tail` of the values ``u`` and ``v`` (n,), ``u`` being
    ``every[at]`` where ``at`` is given."""
    q, p = math.sqrt(0.5 * np.pi) * u, math.sqrt(0.5 * np.pi) * v
    out = np.empty(u.shape, dtype=complex)

    def owen(x, y):
        ratio = y / np.maximum(x, 1e-300)
        s2 = (ratio[:, None] * _LEGENDRE[0]) ** 2
        return ratio * products.product(
            np.exp(-1j * (x**2)[:, None] * (1.0 + s2)) / (1.0 + s2), _LEGENDRE[1]
        )

    far = np.minimum(p, q) > _TAIL_SWITCH
    low = ~far & (q <= p)
    if low.any():
        out[low] = 0.5 - owen(p[low], q[low]) / (2.0 * np.pi * _fresnel_tail_share(v[low]))
    high = ~far & (q > p)
    if high.any():
        whole = _fresnel_tail_share(v[high])
        rest = _fresnel_tail_share(u[high]) * (1.0 - 2.0 * whole)
        out[high] = (owen(q[high], p[high]) / np.pi - rest) / (2.0 * whole)
    if far.any():
        nodes = 1j * _LAGUERRE[0]  # t^2 = q^2 - j s at these s
        if at is None:
            root = np.sqrt((q[far] ** 2)[:, None] - nodes)
        else:
            # Once for each u asked for: a block's values ask for few, close together.
            ask = at[far]
            first = ask.min()
            asked = np.zeros(ask.max() - first + 1, dtype=bool)
            asked[ask - first] = True
            which = np.flatnonzero(asked)
            roots = np.empty((len(asked), len(nodes)), dtype=complex)
            mine = math.sqrt(0.5 * np.pi) * every[which + first]
            roots[which] = np.sqrt((mine**2)[:, None] - nodes)
            root = roots[ask - first]
        # t^2 + p^2 = (q^2 + p^2) - j s. Named, as the roots are, so that the product
        # takes them in this order (numpy may reuse a temporary operand, and then swaps
        # the operands of a product, whose fused multiply-adds round in their order).
        plus = (q[far] ** 2 + p[far] ** 2)[:, None] - nodes
        along = products.product(-0.5j / (root * plus), _LAGUERRE[1])
        phase = np.exp(-1j * (q[far] ** 2 + p[far] ** 2))
        out[far] = phase * p[far] * along / (2.0 * np.pi * _fresnel_tail_share(v[far]))
    return out


def _cumulative(
    u: np.ndarray, boundary: np.ndarray | None = None, at: np.ndarray | None = None
) -> np.ndarray:
    """The integral of exp(-j pi t^2 / 2) from minus infinity to ``u`` over its total: how
    much of a path over an endless edge the edge gives up to ``u`` past the point the
    path touches, in the argument of the Fresnel integral along it.

    With ``boundary`` (v >= 0, shaped like ``u``), the same of exp(-j pi t^2 / 2) /
    (t^2 + v^2): the integrand of the Biot-Tolstoy-Medwin solution along the edge near
    that point, for one of its four terms, the term's shadow or reflection boundary
    being v away in the same argument (:func:`term_boundaries`). Near its boundary a term
    comes from the edge within about v of the point only: on the boundary from the point
    itself (0 before it, 1 past it), so that a finite edge's term keeps all of its step
    there while the point lies on the edge and has none once it lies past an end. Far
    from the boundary the weight is flat, which leaves the Fresnel integral. With ``at``
    (integers shaped like ``boundary``), value i is that for u.flat[at[i]]
    (:func:`_weighted_tail`)."""
    u = np.asarray(u, dtype=float)
    if boundary is None:
        tail = _fresnel_tail_share(np.abs(u))
    else:
        tail = _weighted_tail(np.abs(u), boundary, at)
        if at is not None:
            u = u.ravel()[at]
    return np.where(u >= 0.0, 1.0 - tail, tail)


def term_boundaries(n: np.ndarray, eps: np.ndarray, kl: np.ndarray) -> np.ndarray:
    """(C, 4, B, M) how far each of the four terms of the wedge coefficient is from its
    boundary, as an argument of the Fresnel integral along the edge (:func:`_cumulative`),
    for edges open over ``n`` (C,) pi, the terms' angles ``eps`` (C, 4,
    :func:`_term_angles`) and wave numbers times distance parameters ``kl`` (C, B, M).

    A term of the Biot-Tolstoy-Medwin integrand is sin(nu phi) / (cosh(nu eta) - cos(nu
    phi)) with nu = 1 / n, phi = eps and eta = d sin^2(beta) / L at d along the edge from
    the path's point: to second order in eta, 1 / (eta^2 + w^2) with
    w = 2 n |sin(eps / 2n)|. The Fresnel integral's argument is eta sqrt(kL / pi) there."""
    width = 2.0 * n[:, None] * np.abs(np.sin(eps / (2.0 * n[:, None])))
    return width[:, :, None, None] * np.sqrt(kl / np.pi)[:, None]


def along_edge(
    t_k,
    length,
    scale,
    fade,
    reach,
    inside=None,
    closed=None,
    alone=None,
    boundary=None,
    at_end=None,
) -> np.ndarray:
    """(C, W, B, M) the share of each path over an edge that the edge, from 0 to
    ``length`` (C,) along its line, gives the path touching the line at ``t_k`` (C,):
    the Fresnel integral of the path's phase along the edge over that along the whole
    line, ``scale`` (C, B, M) being the integral's argument per metre along it
    (sin^2 beta sqrt(k / (pi L))). Each end counts by its ``fade`` (C, 2 or C, W, 2,
    :func:`end_fades`) as that integral, and by the rest as a hard stop where ``inside``
    (C, W, 2, for each of W waves and each end) turns false: by default where the point
    leaves the edge. A free end gives 1/2, the share 1 well inside and 0 well past it.
    Within ``reach`` (C, :func:`_fade_reach`) of an end it tapers, from FADE_TAPER on,
    to 1 inside the edge and to 0 past it. Where a face closes one end (``closed``,
    C, 2) the edge goes on as its image in the face, as far as the image of its other
    end, which fades as that end does. Without ``inside`` and ``alone`` there is one
    wave, and the result is (C, B, M).

    At the ends that ``alone`` (C, W, 2) marks, the integral is weighted for each wave's
    ``boundary`` (C, W, B, M; the W waves are then the four terms of
    :func:`term_boundaries`), as :func:`_cumulative` has it: the edge's own part of each
    term, which the paths over an edge take at every end that fades
    (:func:`end_fades`). Where ``at_end`` (C, W, 2) is a number (not NaN), the path
    touches that end itself and the end leaves the term that share of it: at a corner,
    the share :func:`corner_shares` gives a term on its boundary there (on it, the
    integral has no one value)."""
    t_k, length = np.asarray(t_k, float), np.asarray(length, float)

    def window(distance):
        return fade_window(distance, reach)[:, None, None, None]

    before, after = t_k < 0.0, t_k > length
    squeeze = inside is None and alone is None
    if inside is None:
        inside = np.stack([~before, ~after], axis=-1)[:, None, :]
    if fade.ndim == 2:
        fade = fade[:, None, :]
    # Paths with a value that is not finite take every end (a window of 0 keeps it).
    odd = ~np.isfinite(scale).reshape(len(t_k), -1).all(axis=1)
    if boundary is not None:
        odd |= ~np.isfinite(boundary).reshape(len(t_k), -1).all(axis=1)

    def beyond(distance, end, rows):
        """(C, W or 1, B, M) what the line gives further than ``distance`` (C,) from the
        point the path touches, as the end ``end`` of the edge counts it, for the paths
        ``rows`` (C,) and the odd ones: 0 for the rest, whose window there is 0."""
        rows = rows | odd
        u = distance[:, None, None] * scale
        if alone is None or not alone[..., end].any():
            out = np.zeros((len(u), 1, *u.shape[1:]), dtype=complex)
            out[rows, 0] = _cumulative(-u[rows])
            return out
        own = alone[..., end] & rows[:, None]
        out = np.zeros(boundary.shape, dtype=complex)
        plain = rows & ~own.all(axis=1)
        out[plain] = _cumulative(-u[plain])[:, None]
        # Each path's u for each of its waves: its four terms share it.
        at = np.broadcast_to(np.arange(u.size).reshape(u.shape)[:, None], boundary.shape)
        out[own] = _cumulative(-u, boundary[own], at[own])
        if at_end is not None:
            there = own & ~np.isnan(at_end[..., end])
            out[there] = (1.0 - at_end[..., end])[there][:, None, None]
        return out

    w_a, w_b = fade[..., 0, None, None], fade[..., 1, None, None]  # (C, W, 1, 1)
    on = ~(before | after)
    window_a, window_b = fade_window(t_k, reach), fade_window(length - t_k, reach)
    # What each end takes off a whole line's 1: its integral's part and its hard stop's.
    # A path on the edge whose window at an end is 0 takes nothing off there.
    beyond_a = beyond(t_k, 0, ~on | (window_a != 0.0))
    beyond_b = beyond(length - t_k, 1, ~on | (window_b != 0.0))
    off_a = w_a * beyond_a + (1.0 - w_a) * ~inside[..., 0, None, None]
    off_b = w_b * beyond_b + (1.0 - w_b) * ~inside[..., 1, None, None]
    out = 1.0 - off_a * np.where(on[:, None, None, None], window_a[:, None, None, None], 1.0)
    out = out - off_b * np.where(on[:, None, None, None], window_b[:, None, None, None], 1.0)
    if closed is not None:
        # The image of the far end, beyond the end a face closes.
        for end, image, far in ((0, -length, w_b), (1, 2.0 * length, w_a)):
            mirrored = closed[:, end] & on
            if not mirrored.any():
                continue
            gap = np.abs(image - t_k)
            window_gap = fade_window(gap, reach)
            mine = beyond(gap, 1 - end, mirrored & (window_gap != 0.0))
            off = far * mine * mirrored[:, None, None, None]
            out = out - off * window_gap[:, None, None, None]
    past = np.where(before, -t_k, np.where(after, t_k - length, 0.0))
    out = out * np.where(on[:, None, None, None], 1.0, window(past))
    return out[:, 0] if squeeze else out


def term_bounds(n: np.ndarray, eps: np.ndarray, kl: np.ndarray) -> np.ndarray:
    """(C, 4, B, M) a bound of the magnitude of each of the four terms of the wedge
    coefficient (:func:`wedge_terms`) of edges open over ``n`` (C,) pi whose angles from
    the terms' singularities are at least ``eps`` (C, 4, :func:`_term_angles`) in
    magnitude, on either side of each boundary, for wave numbers times distance
    parameters up to ``kl`` (C, B, M).

    A term is cot(e / 2n) F(X), X = 2 kL sin^2(e / 2), with |e| <= n pi
    (:func:`_boundary_distance`). F(X) = 2j sqrt(X) e^(jX) times the integral of
    e^(-j t^2) from sqrt(X) on, whose magnitude never rises with sqrt(X) and is at most
    1 / (2 sqrt(X)) (:func:`tail_bounds`' argument, with phi = t^2 - X and h = 1 /
    (2 sqrt(X + phi))): so |F| <= min(1, sqrt(pi X)), sqrt(pi) / 2 being its value from
    0. Then |term| <= b(e) = min(|cot(e / 2n)|, sqrt(2 pi kL) |sin(e / 2) cot(e / 2n)|),
    which never rises with |e| up to n pi: cot falls there, and so does sin(e / 2)
    cot(e / 2n), its derivative having the sign of n sin(e / n) cos(e / 2) / 2 -
    sin(e / 2) <= (e / 2) cos(e / 2) - sin(e / 2) <= 0 up to e = pi, past which both
    factors fall; and sin(e / 2) cot(e / 2n) <= n, so b <= n sqrt(2 pi kL). Within
    _ON_BOUNDARY of its boundary a term is its limit there, n (sqrt(2 pi kL) sgn -
    2 kL e e^(j pi/4)) e^(j pi/4) (:func:`_cot_transition`), at most n (sqrt(2 pi kL) +
    2 kL _ON_BOUNDARY), which is no less than b anywhere: so the bound never rises with
    |e|, and holds at any angle farther from the singularity than ``eps``. It rises with
    kL, so it holds for every kL up to ``kl``. :data:`_BOUND_SLACK` more covers the
    round-off and the transition function's own error."""
    e = np.abs(np.asarray(eps, dtype=float))[:, :, None, None]
    n = np.asarray(n, dtype=float)[:, None, None, None]
    kl = np.asarray(kl, dtype=float)[:, None]
    root = np.sqrt(2.0 * np.pi * kl)
    with np.errstate(divide="ignore", invalid="ignore"):
        cot = 1.0 / np.tan(e / (2.0 * n))
        far = np.minimum(cot, root * np.sin(0.5 * e) * cot)
    near = n * (root + 2.0 * kl * _ON_BOUNDARY)
    return np.where(e < _ON_BOUNDARY, near, far) * (1.0 + _BOUND_SLACK)


def tail_bounds(u: np.ndarray) -> np.ndarray:
    """A bound of the magnitude of the share of a whole line's integral of e^(-j pi t^2 /
    2) w(t) beyond ``u`` >= 0, for w = 1 (:func:`_fresnel_tail_share`) and for w = 1 /
    (t^2 + v^2) at every v >= 0 (:func:`_weighted_tail`): min(1/2, (1 + 1 / (2 sqrt(pi)
    u)) / (pi u)).

    With phi = pi (t^2 - u^2) / 2 the integral beyond u is e^(-j pi u^2 / 2) times the
    integral over phi >= 0 of e^(-j phi) h(phi), h = w(t) / (pi t), a completely monotone
    function of u^2 + 2 phi / pi; by Bernstein's theorem h = the integral of e^(-s phi)
    rho_u(s) ds with rho_u = rho(s) e^(-s' u^2) >= 0, and the integral over phi is that
    of rho_u(s) / (s + j). Its magnitude is at most h(0) = w(u) / (pi u), as |s + j| >= 1,
    and never rises with u: d|.|^2 / du pairs s and s' into -u (s + s') (s s' + 1) / |(s +
    j)(s' - j)|^2 < 0. So a share beyond u is at most the one beyond 0, 1/2. The plain
    integral over the whole line has magnitude sqrt(2): its share is at most 1 /
    (sqrt(2) pi u). The weighted one over the whole line is twice that beyond 0, of
    magnitude at least the integral of rho(s) (s + 1) / (s^2 + 1) / sqrt(2) >= that of
    rho(s) / (s + 1) / sqrt(2), the integral of e^(-pi t^2 / 2) / (t^2 + v^2) from 0 on
    over sqrt(2), pi erfcx(y) / (2 sqrt(2) v) with y = v sqrt(pi / 2), and erfcx(y) >
    (2 / sqrt(pi)) / (y + sqrt(y^2 + 2)): its share is at most v (y + sqrt(y^2 + 2)) /
    (sqrt(2) pi^(3/2) u (u^2 + v^2)), and with sqrt(y^2 + 2) <= y + sqrt(2) and v / (u^2
    + v^2) <= 1 / (2u), at most the bound, which is above the plain one's.
    :data:`_BOUND_SLACK` more, and 1e-9, cover the round-off and the integrals' own
    error."""
    u = np.asarray(u, dtype=float)
    with np.errstate(divide="ignore"):
        far = (1.0 + 1.0 / (2.0 * math.sqrt(np.pi) * u)) / (np.pi * u)
    return np.minimum(0.5, far) * (1.0 + _BOUND_SLACK) + 1e-9


def along_edge_bounds(t_k, length, scale, fade, reach, closed=None, corner=None) -> np.ndarray:
    """(C, B, M) a bound of the magnitude of every wave's share of :func:`along_edge`
    with these arguments (``fade`` C, 2; without ``inside``, ``alone`` or not, at every
    ``boundary``), for an integral's argument per metre along the edge of at least
    ``scale`` (C, B, M); with ``corner`` (C, 2), the ends where ``at_end`` may give a
    term's share (at most 1 of the end's integral there); inf for a path whose ``scale``
    is not finite.

    On the edge each end takes off w beyond, its window times its fade w (0 where the
    window is 0) times what the line gives beyond the end, a tail at most
    :func:`tail_bounds` at the end's distance times ``scale`` (which falls with the
    argument), or 1 - at_end in [0, 1] at a corner's end; with a face closing an end, the
    image of the other end takes off its window times its fade times the tail at the
    image's distance (or 1 - at_end): the share is at most 1 plus these, more than 1
    where a tail's phase turns (the along-edge overshoot). Past an end it is the window
    there times w_a T_a - w_b T_b, the near end's tail at its distance less the far
    end's: at most the window times w_a |T_a| + w_b |T_b|."""
    t_k, length = np.asarray(t_k, dtype=float), np.asarray(length, dtype=float)
    before, after = t_k < 0.0, t_k > length
    on = ~(before | after)
    w_a, w_b = fade[:, 0, None, None], fade[:, 1, None, None]
    tail_a = tail_bounds(np.abs(t_k)[:, None, None] * scale)
    tail_b = tail_bounds(np.abs(length - t_k)[:, None, None] * scale)
    if corner is not None:
        tail_a = np.where(corner[:, 0, None, None], np.maximum(tail_a, 1.0), tail_a)
        tail_b = np.where(corner[:, 1, None, None], np.maximum(tail_b, 1.0), tail_b)
    window_a = fade_window(t_k, reach)[:, None, None]
    window_b = fade_window(length - t_k, reach)[:, None, None]
    inside = 1.0 + w_a * window_a * tail_a + w_b * window_b * tail_b
    if closed is not None:
        for end, image, far in ((0, -length, w_b), (1, 2.0 * length, w_a)):
            mirrored = (closed[:, end] & on)[:, None, None]
            gap = np.abs(image - t_k)
            window_gap = fade_window(gap, reach)[:, None, None]
            beyond = tail_bounds(gap[:, None, None] * scale)
            if corner is not None:
                at = corner[:, 1 - end, None, None]
                beyond = np.where(at, np.maximum(beyond, 1.0), beyond)
            inside = inside + np.where(mirrored, far * window_gap * beyond, 0.0)
    past = np.where(before, -t_k, np.where(after, t_k - length, 0.0))
    outside = fade_window(past, reach)[:, None, None] * (w_a * tail_a + w_b * tail_b)
    out = np.where(on[:, None, None], inside, outside)
    odd = ~np.isfinite(scale).reshape(len(t_k), -1).all(axis=1)
    out[odd] = np.inf
    return out


# -- diffracted paths ---------------------------------------------------------------


class EdgeDiffraction:
    """Diffraction of one source's sound at the edges of a model, for any number of
    listeners: :meth:`apply` adds it to the specular paths of one listener.

    ``mode`` is ``"direct"`` (the direct sound only), ``"first_order"`` (also the
    first-order reflections, before or after the edge) or ``"second_order"`` (also the
    direct sound over two edges in turn); with ``both_sides`` the paths over one edge
    may also reflect both before and after it (the four paths over a barrier on the
    ground), and with ``edge_paths`` they always may (the edge fade's model has them
    either way, and a path's value does not depend on which module evaluates it).
    ``air`` is the energy
    attenuation per metre per band; ``directivity`` and ``orientation`` are the source's,
    as for :func:`~acoustic_spaces.engine.early.find_paths`. In the lowest ``coherent``
    bands the terms of every wave add coherently, the faces of the edges and the planes
    on the way reflect with the phase of their reflection factors, and the diffracted
    paths carry their pressure (``EarlyReflections.spectrum``) to add to the specular
    paths in pressure (:mod:`~acoustic_spaces.engine.coherent`) instead of through cross
    terms. Only the pairs of an edge and a plane that a reflection between them can take
    are tested (:func:`_reflecting_pairs`, on ``threads`` threads, 0 for every core).

    ``top`` is the early stage's ``max_order`` (None where it is not given): the most
    reflections of the specular paths it follows, outdoors with any off the ground
    besides, however the air bends the sound (:meth:`_followed`). With ``edge_paths`` the
    paths over edges count by their own boundaries, each in its own geometry (a switch
    while they are built): so far, the paths over two edges in turn fade out past the
    ends of their edges where those fade, as the paths over one edge do, except past
    the end of the edge that crosses the path's other edge more at a corner, where
    they fade out up to that end (:meth:`_goes_past`, :meth:`_pair_geometry`,
    :meth:`_pair_waves`), and their geometric waves continue
    the paths over one edge past the ends of theirs too (:meth:`_alone`); and a wave's
    term counts on both sides of its boundary where the path without the edge is one
    the early stage would follow, on neither where it is not (:meth:`_count`), which the
    edge fade made for this edge diffraction tells for the specular paths
    (:attr:`edge_fade`).
    """

    def __init__(
        self,
        model: TraceModel,
        source: np.ndarray,
        *,
        speed_of_sound: float,
        air: np.ndarray,
        directivity: Directivity | None = None,
        orientation: np.ndarray | None = None,
        mode: str = "first_order",
        edges: Edges | None = None,
        coherent: int = 0,
        both_sides: bool = False,
        threads: int = 0,
        top: int | None = None,
        edge_paths: bool = False,
    ) -> None:
        if mode not in DIFFRACTION_MODES[1:]:
            raise ValueError(f"unknown diffraction mode {mode!r}")
        self.model = model
        self.edges = find_edges(model) if edges is None else edges
        if edge_paths:
            self.edges = _screen_frames(self.edges)
        self.source = np.asarray(source, dtype=float)
        self.speed_of_sound = float(speed_of_sound)
        self.air = np.asarray(air, dtype=float)
        self.directivity, self.orientation = directivity, orientation
        self.mode = mode
        self.coherent = int(coherent)
        self.reflections = mode != "direct"
        self.edge_paths = bool(edge_paths)
        self.both_sides = (bool(both_sides) or self.edge_paths) and self.reflections
        self.two_edges = mode == "second_order"
        self.threads = int(threads)
        self.top = None if top is None else int(top)
        #: With edge_paths, how the reflections off each plane count towards top
        #: (:func:`~acoustic_spaces.engine.model.plane_kinds`; None indoors).
        self.kinds = plane_kinds(model) if self.edge_paths else None
        #: With edge_paths, the edge fade made for this edge diffraction
        #: (:class:`~acoustic_spaces.engine.edge_fade.EdgeFade` sets it), which tells
        #: which specular paths the early stage would follow (EdgeFade.in_class): the
        #: waves of the paths over one edge count by them (:meth:`_count`).
        self.edge_fade = None
        self._edge_pair_cache: np.ndarray | None = None
        #: The paths :meth:`apply` returned last and the waves of their pieces.
        self.ledger: tuple[EarlyReflections, Clusters] | None = None
        #: The paths :meth:`apply` returned last and its paths over edges in a row
        #: (:meth:`_in_line`) that carry too little to be among them, or None.
        self.unheard: tuple[EarlyReflections, EarlyReflections] | None = None
        #: The paths :meth:`apply` returned last without the floor (``floored`` False)
        #: and the rows of its paths over edges among them, which the edge fade's join
        #: leaves out where they carry too little (EdgeFade.join), or None.
        self.unfloored: tuple[EarlyReflections, np.ndarray] | None = None
        #: The paths over edges :meth:`apply` evaluated last, also those that carry too
        #: little to be among the paths it returned: "single" (over one edge) and
        #: "double" (over two) where it has some, each as :meth:`_chain_record` gives
        #: them, with ``path``, the row of each among the paths returned (-1 where it is
        #: not); "tried", the paths over one edge it tried, there or not, and what
        #: became of each (its own enumeration, :meth:`_combos`); None where the model
        #: has no edges.
        self.chains: dict | None = None
        self.size = float(np.ptp(model.room.mesh.vertices, axis=0).max()) or 1.0
        self.offset = ray_offset(self.size)
        frequencies, self.slice_hz = band_frequencies(bands=model.bands)
        self.wavenumber = 2.0 * np.pi * frequencies / self.speed_of_sound  # (B, M)
        self.k_min = float(self.wavenumber.min())
        if self.edges.fade is None or self.edges.corner is None or self.edges.closed is None:
            self.edges.fade, self.edges.corner, self.edges.closed = end_fades(model, self.edges)
        self.fades, self.closed = self.edges.fade, self.edges.closed
        #: (E, 2) the ends that fade where paths over two edges count by half on the end
        #: itself, and with edge_paths go on past it (thin_ends): a thin screen's, not a
        #: solid's. With edge_paths those paths fade near every end in fades.
        self.two_fade = (self.fades > 0.0) & thin_ends(model, self.edges)
        #: (P,) with edge_paths, whether some edge stands on each plane
        #: (:func:`_standing_planes`, :meth:`_standing_after`); None without.
        self.standing = None
        if self.edge_paths:
            self.standing = _standing_planes(model, self.edges, 1e-6 * self.size)
        self.corner_off = corners(self.edges)[1]
        #: The corners of solids the edges fade at (vertices): (E, 2) each end's vertex
        #: or -1, its edges, their ends, and the ray start off it.
        self.vertices = vertices(self.edges, 1e-6 * self.size)
        #: (E, k) the planes that hold the whole of each edge and have no face at it
        #: (_planes_holding), padded with -1. The rays that test a path over an edge
        #: start off it and can cross such a plane (the wall a doorway's lintel lies in,
        #: past the doorway's side) where the path, which meets the plane at its point on
        #: the edge only, does not: they pass the faces of those planes. With edge_paths
        #: also those of the other planes in their places (TraceModel.geometric_plane)
        #: that do not close the edge, and of its own faces' planes there all faces but
        #: those at the edge (_places_holding).
        self.holding = _planes_holding(model, self.edges, _TOLERANCE * self.size)
        if self.edge_paths:
            self.holding = _places_holding(model, self.edges, self.holding, _TOLERANCE * self.size)

        # The source and its images in the planes it faces; the source side of a
        # diffracted path is one of them, the listener side the listener or its image.
        planes = self._facing(self.source) if self.reflections else np.zeros(0, np.int64)
        self.source_planes = np.concatenate([[-1], planes]).astype(np.int64)
        self.source_points = np.vstack(
            [self.source, model.mirror(np.broadcast_to(self.source, (len(planes), 3)), planes)]
        )
        # Only the source's images that a path from each edge can reflect towards.
        self._bounds = _plane_bounds(model) if self.reflections else None
        rows, cols = self._reflecting(self.source, planes, np.arange(len(self.edges)))
        edge = np.concatenate([np.arange(len(self.edges)), rows])
        side = np.concatenate([np.zeros(len(self.edges), np.int64), cols + 1])
        order = np.lexsort((side, edge))
        edge, side = edge[order], side[order]
        t, rho, phi, inside = self.edges.frame(edge, self.source_points[side])
        keep = inside & (rho > _TOLERANCE * self.size)
        keep &= self.source_planes[side] != self.edges.plane[edge, 0]
        keep &= self.source_planes[side] != self.edges.plane[edge, 1]
        self._source_side = (edge[keep], side[keep], t[keep], rho[keep], phi[keep])

    def _face_factors(
        self, edge: np.ndarray, sin_beta: np.ndarray, phi_source: np.ndarray
    ) -> np.ndarray:
        """(C, 2, B, M) what the reflections off face 0 and face n of ``edge`` take: their
        specular share and, in the coherent bands, the phase of their reflection factor
        at the angle the wave from ``phi_source`` (at ``sin_beta`` to the edge) meets
        them at the edge, which a reflection on its boundary has."""
        reflection = self.edges.reflection[edge][..., None]
        out = np.broadcast_to(reflection, (*reflection.shape[:3], self.wavenumber.shape[1]))
        out = out.astype(complex)
        ground = self.model.factor_faces(self.edges.face[edge])  # (C, 2)
        if self.coherent or ground.any():
            n = self.edges.wedge[edge]
            sines = np.column_stack([np.sin(phi_source), np.sin(n * np.pi - phi_source)])
            cosines = np.asarray(sin_beta)[:, None] * np.abs(sines)
            for side in (0, 1):
                if self.coherent:
                    out[:, side, : self.coherent] *= reflection_phases(
                        self.model, self.edges.face[edge, side], cosines[:, side], self.coherent
                    )
                rows = np.flatnonzero(ground[:, side])
                if len(rows):  # a surface with an impedance: its plane wave's factor
                    out[rows, side] *= ground_factors(
                        self.model,
                        self.edges.face[edge[rows], side],
                        cosines[rows, side],
                        None,
                        spherical=False,
                    )
        return out

    def _continued(self, kl, angle, lit, bands: slice) -> np.ndarray:
        """:func:`_continued` in ``bands``, for ``kl`` there."""
        return _continued(
            kl, angle, lit, self.wavenumber[bands], self.slice_hz[bands], self.speed_of_sound
        )

    def _spectrum(self, pressure: np.ndarray, distance: np.ndarray) -> np.ndarray | None:
        """(C, coherent, M) the paths' pressure (C, B, M) in the coherent bands relative
        to their delay, over its level in each band; None without coherent bands."""
        if not self.coherent:
            return None
        k = self.wavenumber[: self.coherent]
        if self.edge_paths:
            # A product of complex arrays rounds differently with its operands swapped
            # (fused multiply-adds), and numpy swaps them to reuse a large temporary: the
            # phase is kept by name, so that a path's spectrum is the same however many
            # paths are taken with it (those over edges of either module).
            phase = np.exp(1j * k[None] * distance[:, None, None])
            out = pressure[:, : self.coherent] * phase
        else:
            out = pressure[:, : self.coherent] * np.exp(1j * k[None] * distance[:, None, None])
        level = np.sqrt(np.mean(np.abs(out) ** 2, axis=2, keepdims=True))
        return np.where(level > 0.0, out / np.where(level > 0.0, level, 1.0), 1.0)

    def _facing(self, point: np.ndarray) -> np.ndarray:
        """Planes that ``point`` lies in front of (on either side of two-sided ones)."""
        distance = products.product(self.model.plane_normal, point) - self.model.plane_offset
        return np.flatnonzero(self.model.in_front(distance, _TOLERANCE * self.size))

    def _reaching(self, listener, planes, row_edge, t_s, rho_s, max_delay_s):
        """For source sides on edges ``row_edge`` at ``t_s``, ``rho_s``, the images of
        ``listener`` in ``planes`` that a path from the edge can reflect towards and whose
        path over the edge may touch it within ``max_delay_s`` (:func:`_reaching_pairs`):
        rows and columns, by row and then plane."""
        if len(planes) == 0 or len(row_edge) == 0:
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        used = np.unique(row_edge)
        edges = self.edges
        if np.any(self.fades > 0.0):
            # Past the ends that fade, as far as any path's fade reaches.
            half = 0.5 * self.speed_of_sound * max_delay_s
            reach = _fade_reach(half, half, 0.0, self.k_min)
            before, after = (np.where(self.fades[:, i] > 0.0, reach, 0.0) for i in (0, 1))
            edges = dataclasses.replace(
                edges,
                start=edges.start - before[:, None] * edges.direction,
                length=edges.length + before + after,
            )
            t_s = t_s + before[row_edge]
        return _reaching_pairs(
            self.model,
            edges,
            self._bounds,
            listener,
            planes,
            used,
            (np.searchsorted(used, row_edge), t_s, rho_s),
            self.speed_of_sound * max_delay_s,
            _TOLERANCE * self.size,
            self.offset,
            self.threads,
        )

    def _reflecting(self, end: np.ndarray, planes: np.ndarray, among: np.ndarray):
        """The pairs of an edge of ``among`` and a plane of ``planes`` that a path from
        the edge to ``end`` can reflect off, as rows into both (:func:`_reflecting_pairs`)."""
        if len(planes) == 0:
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        offset = self.offset
        return _reflecting_pairs(
            self.model, self.edges, self._bounds, end, planes, among, offset, self.threads
        )

    def apply(
        self,
        listener: np.ndarray,
        paths: EarlyReflections,
        max_delay_s: float,
        floored: bool = True,
    ) -> EarlyReflections:
        """``paths`` (the specular paths from the source to ``listener``) with the
        diffracted sound up to ``max_delay_s``: specular paths near the edges' shadow
        and reflection boundaries change their energy, and paths over the edges into the
        shadows are added. In the bands where the paths add in energy, the waves of
        their terms (:mod:`~acoustic_spaces.engine.clusters`) are kept in
        :attr:`ledger` with the paths returned, for the edge fade to add to; and every
        path over edges evaluated, with its key and waves, and the paths over one edge
        tried, in :attr:`chains`. Paths over edges that carry less than the floor
        (:data:`MIN_RELATIVE_ENERGY` of the direct sound in free field) in every band
        are left out; with ``floored`` False (edge_paths, the edge fade's pieces still to
        join theirs), where some bands add in energy they stay, with their pieces, and
        :attr:`unfloored` names them, for the fade's join to leave out once all the
        pieces of their waves are in (EdgeFade.join)."""
        listener = np.asarray(listener, dtype=float)
        self.ledger = self.unheard = self.chains = self.unfloored = None
        if len(self.edges) == 0:
            return paths
        self.chains = {}
        combos = self._combos(listener, max_delay_s, self.chains)
        left_out = None
        if combos is not None:
            combos, left_out = self._in_front(listener, paths, combos, self.chains["tried"])
        clusters = self.clusters(listener, paths)
        first = len(paths)
        single = None
        if combos is not None:
            single = self._single(
                listener, paths, combos, clusters, first, left_out, self.chains, max_delay_s
            )
        if single is not None:
            first += len(single["distance"])
        double = None
        if self.two_edges:
            double = self._double(
                listener, max_delay_s, single, clusters, first, left_out, self.chains, paths
            )
        if single is None and double is None:
            if clusters is not None:
                self.ledger = (paths, clusters)
            return paths
        count = first + (0 if double is None else len(double["distance"]))
        starts = (len(paths), first)
        if clusters is not None:
            energy, has = clusters.resolve(count)
            paths = self.settled(paths, energy[: len(paths)], has[: len(paths)])
            for found, start in zip((single, double), starts, strict=True):
                if found is not None:
                    rows = slice(start, start + len(found["distance"]))
                    found["energy"][:, self.coherent :] = energy[rows]
        floor = energy_floor(listener, self.source, self.size)
        # Where the edge fade's pieces still join the waves, the floor waits for them.
        later = not floored and clusters is not None
        parts, ids = [paths], [np.arange(len(paths))]
        quiet = np.zeros(0, dtype=np.int64)
        for found, start in zip((single, double), starts, strict=True):
            if found is not None:
                emitted, idx = self._emit(listener, found, None if later else floor, max_delay_s)
                parts.append(emitted)
                ids.append(start + idx)
                if found is single:
                    quiet = np.setdiff1d(single["in_line"], idx)
        out = EarlyReflections.concatenate(parts, self.model.absorption.shape[1])
        if len(quiet):
            # Paths over edges in a row whose terms cancel in the bands that add in
            # energy are still there for the edge fade.
            self.unheard = (out, self._emit(listener, single, floor, max_delay_s, quiet)[0])
        # Where each path is among those returned (sorted by arrival), or -1.
        ids = np.concatenate(ids)
        delay = np.concatenate([p.delay_s for p in parts])
        mapping = np.full(count, -1, dtype=np.int64)
        arrived = ids[np.argsort(delay, kind="stable")]
        mapping[arrived] = np.arange(len(ids))
        if later:
            self.unfloored = (out, np.flatnonzero(arrived >= starts[0]))
        for name, start in zip(("single", "double"), starts, strict=True):
            if name in self.chains:
                self.chains[name]["path"] = mapping[start + self.chains[name]["chain"]]
        if clusters is not None:
            # The pieces' rows become their paths' rows there.
            clusters.renumber(mapping)
            self.ledger = (out, clusters)
        return out

    def _mirror(self, sequences: np.ndarray) -> np.ndarray:
        """(n, 12) the mirror the planes of each of ``sequences`` (n, k; -1 for no plane
        there) make in turn, for the waves of
        :class:`~acoustic_spaces.engine.clusters.Clusters`: as the early stage tells
        them apart (:func:`~acoustic_spaces.engine.early._mirrors`, with its
        tolerance). Sequences that differ only in the order of perpendicular planes
        make one mirror, and are taken in one order
        (:func:`~acoustic_spaces.engine.early._canonical`): in a model
        turned and written to six decimals their mirrors part by a few of those steps."""
        sequences = np.asarray(sequences, dtype=np.int64).reshape(len(sequences), -1)
        return _mirrors(self.model, _canonical(self.model, sequences), _EDGE_TOLERANCE * self.size)

    def clusters(self, listener: np.ndarray, paths: EarlyReflections) -> Clusters | None:
        """The waves of the specular paths ``paths`` at ``listener`` in the bands where
        the paths add in energy, each path its own; None without such bands."""
        late = slice(self.coherent, None)
        if self.coherent >= self.model.absorption.shape[1]:
            return None
        out = Clusters(self.slice_hz[late], self.speed_of_sound, self.size)
        rows = np.flatnonzero((paths.edge < 0) & (paths.crossings == 0))
        if len(rows):
            energy = paths.energy[rows][:, late]
            distance = paths.distance_m[rows]
            phase = np.exp(-1j * self.wavenumber[None, late] * distance[:, None, None])
            order = max(int(paths.order.max()), 1)
            sequence, with_faces = _sequences(self.model, paths, rows, order)
            out.add(
                rows,
                out.geometric(
                    self._mirror(sequence),
                    paths.order[rows],
                    _image_sources(listener, paths)[rows],
                    with_faces,
                ),
                np.sqrt(energy)[:, :, None] * phase,
                distance,
                anchor=True,
                own=energy,
            )
        return out

    def settled(self, paths: EarlyReflections, energy: np.ndarray, has: np.ndarray):
        """``paths`` with the ``energy`` (n, bands where the paths add in energy) the
        waves give the paths that ``has`` says are in them."""
        if not has.any():
            return paths
        total = paths.energy.copy()
        total[np.ix_(np.flatnonzero(has), np.arange(self.coherent, total.shape[1]))] = energy[has]
        return _replace_energy(paths, total)

    def _held(self, edge: np.ndarray, *planes: np.ndarray) -> np.ndarray:
        """(n, 2) whether the start and the end of each of ``edge`` (n,) lie in one of the
        ``planes`` (each (n,), -1 for none) its path reflects off."""
        ends = np.stack([self.edges.start[edge], self.edges.end[edge]], axis=1)  # (n, 2, 3)
        out = np.zeros((len(edge), 2), dtype=bool)
        for plane in planes:
            normal = self.model.plane_normal[np.maximum(plane, 0)]
            off = np.einsum("nei,ni->ne", ends, normal)
            off -= self.model.plane_offset[np.maximum(plane, 0), None]
            out |= (plane >= 0)[:, None] & (np.abs(off) <= _TOLERANCE * self.size)
        return out

    def _in_front(
        self, listener: np.ndarray, paths: EarlyReflections, c: dict, tried: dict | None = None
    ) -> tuple[dict | None, dict | None]:
        """``c`` (:meth:`_combos`) without the paths whose listener side lies behind a
        face of their edge, or None where none is left, and those paths (with ``image``
        and ``order``, their incident wave's image of the source and its order, as
        :meth:`_specular` has them), or None. With ``tried`` (:attr:`chains`' "tried",
        whose paths still to be evaluated are the rows of ``c`` in turn), those left out
        are marked there (:data:`_LEFT_OUT`). A listener side exactly in the
        plane of face 0 or face n, seen along the edge, beyond the face's end, with the
        source side in that plane too (:func:`_past_face`: a building's wall or a thick
        barrier's top in line with the source and the listener) lies behind the face
        where the straight way between them, the incident wave's path, is not found, as
        just off the plane on that side, inside the wedge, where the edge has no path.
        That is the side the way runs on in the wind
        (:meth:`~acoustic_spaces.engine.refracted.Refraction._edge_side`). The wave along
        the face is then the path over the edge at its other end, which the listener side
        lies in front of: the paths over the two edges are one ray there, and both
        together doubled its pressure. A listener on the face itself (on the wall, or at
        its far corner) has only the side in front of it, and its paths stay. The way
        still passes the edge of a path left out here, and the rays find the path:
        :meth:`_in_line` counts its place among those of the way, and :meth:`_double`
        takes it as found for the side of a boundary within the rays' reach (with the
        source and the listener swapped, the path left out is the one at the way's
        other end)."""
        hearer = np.broadcast_to(listener, (len(c["edge"]), 3))
        tolerance = _TOLERANCE * self.size
        past = _past_face(
            self.model, self.edges, c["edge"], c["phi_r"], c["phi_s"], hearer, tolerance
        )
        rows = np.flatnonzero(past)
        if not len(rows):
            return c, None
        found, images, orders = self._specular(listener, paths, _subset(c, rows))
        left = found[:, 0] < 0
        if not left.any():
            return c, None
        keep = np.ones(len(c["edge"]), dtype=bool)
        keep[rows[left]] = False
        if tried is not None:
            fate = tried["fate"]
            fate[np.flatnonzero(fate == _EVALUATED)[rows[left]]] = _LEFT_OUT
        left_out = _subset(c, rows[left])
        left_out["image"], left_out["order"] = images[left, 0], orders[left, 0]
        return (_subset(c, keep) if keep.any() else None), left_out

    def _in_line(self, c: dict, missing, angle, image, order, left_out=None):
        """Edges in a row on a straight way whose path is ``missing`` (C,) although the
        paths over them are found, among the paths ``c`` over one edge
        (:meth:`_combos`): the rows that count on the lit side of their incident wave's
        boundary, the one row of each such way that carries the wave itself, and all
        the rows on those ways. ``angle`` (C,) is the listener side's from the boundary, ``image``
        (C, 3) and ``order`` (C,) the wave's image of the source and its order; two rows
        have one wave where those and the planes it reflects off (:func:`_wave_planes`)
        are the same. ``left_out`` (:meth:`_in_front`) are the paths left out as behind a
        face the way runs along: they are places of their ways, never rows.

        The rays that look for a path over an edge start just off the edge, and pass
        what the straight way between the source and the listener sides does not: two
        screens, with the source and the listener exactly level with both tops (or
        within the rays' reach below that line), have a path over each top and over
        both, but no direct sound. Each path over one edge then stood for all the
        direct sound on the dark side of its boundary, and the two together gave it
        twice. The paths that the rays find are those of a straight way that is clear,
        and the level is the one just above the line: the wave is there, and every
        edge on the way takes its term off it, on the lit side of its boundary, by the
        share its edge gives (a path near an end of its edge that fades, or past it).
        One row carries the wave, as its term on the dark side, where the term and the
        wave are one, and the rest of the wave where its share is not all of it
        (:meth:`_term_core`). It is one that touches its edge; which of several such
        rows it is changes nothing, and it is the one with the lowest index. A way
        that touches none of the edges it passes (it passes beside the ends of all of
        them) is left as it is: something else hides its path, whose edges stand for
        the wave. Edges that meet where the way passes (a corner) are one place, and a
        way with one place only is left as it is too: there the edges' terms on the
        dark side add up to the wave less their lit terms. Without edge_paths, so is a
        reflected way with the reflection between two of its edges (a wall beside two
        screens): the terms that make reflections fade at edges take the product of
        the two edges' terms on the dark side there, the level just below the line
        (:mod:`~acoustic_spaces.engine.edge_fade`). With edge_paths those terms are
        paths over edges in their own geometry, with no such products, and that way is
        one like the others: one of its rows carries the wave.

        The places of a way are those of all the edges it passes, also of the paths
        left out as behind a face the way runs along (``left_out``): with the source and
        the listener in the plane of a block's top, the path over the top's edge at one
        end of the way is left out (:meth:`_in_front`), and with the two swapped the one
        at the other end. The upright edge at a corner of the top, whose path touches its
        end there, is then on a way with the top's other edge both ways round, not at one
        place with it in one direction and in a row in the other."""
        reach = 2.0 * self.offset
        keys = ("edge", "kind", "point", "t_k", "rho_s", "r1", "r2")
        rows_of = {key: c[key] for key in keys}
        planes = _wave_planes(self.model, c)
        aside = np.zeros(len(c["edge"]), dtype=bool)
        if left_out is not None:
            n = self.edges.wedge[left_out["edge"]]
            others = np.ones(len(left_out["edge"]), dtype=bool)
            rows_of = {key: np.concatenate([rows_of[key], left_out[key]]) for key in keys}
            missing = np.concatenate([missing, others])
            angle = np.concatenate(
                [angle, boundary_angles(n, left_out["phi_r"], left_out["phi_s"])[:, 0]]
            )
            image = np.concatenate([image, left_out["image"]])
            order = np.concatenate([order, left_out["order"]])
            planes = np.concatenate([planes, _wave_planes(self.model, left_out)])
            aside = np.concatenate([aside, others])
        edge, t_k = rows_of["edge"], rows_of["t_k"]
        length = self.edges.length[edge]
        across = np.abs(angle) * rows_of["rho_s"] * rows_of["r2"] / (rows_of["r1"] + rows_of["r2"])
        rows = np.flatnonzero(missing & (angle <= _ON_BOUNDARY) & (across <= reach))
        if np.count_nonzero(~aside[rows]) < 2:
            return rows[:0], rows[:0], rows[:0]
        wave = np.column_stack([np.round(image / (1e-6 * self.size)), order, planes])
        groups = np.unique(wave, axis=0, return_inverse=True)[1].ravel()
        group = groups[rows]
        past = (t_k[rows] < 0.0) | (t_k[rows] > length[rows])
        left = aside[rows]
        by = np.lexsort((edge[rows], past, left, group))
        rows, group, past, left = rows[by], group[by], past[by], left[by]
        first = np.concatenate([[True], group[1:] != group[:-1]])
        lead = np.flatnonzero(first)[np.cumsum(first) - 1]
        point = rows_of["point"]
        apart = np.linalg.norm(point[rows] - point[rows[lead]], axis=1) > reach
        # The ways with edges in a row, one of which touches its edge: their rows, two
        # at least (a path left out is a place of its way, not a row).
        several = np.zeros(int(groups.max()) + 1, dtype=bool)
        several[group[apart & ~past[lead] & ~left[lead]]] = True
        several &= np.bincount(group[~left], minlength=len(several)) >= 2
        if not self.edge_paths:
            # Not with a reflection between two of the way's edges (the paths over them
            # reflect on different sides of their edges): the edge fade's products of
            # their terms take that way.
            kind = rows_of["kind"][rows]
            several[group[kind != kind[lead]]] = False
        clear = several[group] & ~left
        return np.sort(rows[clear & ~first]), np.sort(rows[clear & first]), np.sort(rows[clear])

    def _ray_starts(self, edge: np.ndarray, t: np.ndarray, point: np.ndarray, at_corners=True):
        """(n, 3) where the rays start that test a path touching ``edge`` (n,) at ``t``
        (n,) along its line, at ``point`` (n, 3), (n,) how far along the edge that is
        from the point, and (n,) the end of the edge whose corner they start at, or -1.
        Rays start just off the edge, in the middle of its open side, and just inside its
        ends (where a plane they may be meant to reflect off begins). With
        ``at_corners``, at a corner of a thin screen (:func:`corners`) or of a solid
        (:func:`vertices`), for a point within the rays' reach of the corner or past it,
        they start just off the corner on the open side of all its edges: they are one
        place there, and a path through it is there for all of them or for none, also
        where one edge's own side lies behind something level with another (the upright
        end of a screen behind another screen of the same height)."""
        edges, offset = self.edges, self.offset
        length = edges.length[edge]
        along = np.clip(t, offset, length - offset) - t
        start = point + along[:, None] * edges.direction[edge] + offset * edges.bisector()[edge]
        cornered = np.full(len(edge), -1, dtype=np.int64)
        vertex, vertex_off = self.vertices[0], self.vertices[3]
        for end, gap in ((0, t), (1, length - t)):
            if not at_corners:
                break
            solid = vertex[edge, end]
            rows = np.flatnonzero(
                ((edges.corner[edge, end] >= 0) | (solid >= 0)) & (gap < 2.0 * offset)
            )
            if not len(rows):
                continue
            e = edge[rows]
            corner = edges.start[e] if end == 0 else edges.end[e]
            off = self.corner_off[e, end]
            at_vertex = solid[rows] >= 0
            off[at_vertex] = vertex_off[solid[rows][at_vertex]]
            start[rows] = corner + offset * off
            along[rows] = (0.0 if end == 0 else length[rows]) - t[rows]
            cornered[rows] = end
        return start, along, cornered

    def _combos(self, listener: np.ndarray, max_delay_s: float, chains: dict | None = None):
        """Source and listener sides of every edge whose shortest path over the edge
        touches it and is unobstructed. With ``chains`` (a dict), the paths over one edge
        it tries, unobstructed or not, go there as "tried": ``edge`` (C,), ``planes`` (C,
        2, 1), the plane each reflects off before the edge and after it, or -1, and
        ``fate`` (C,), what became of each (:data:`_NOT_THERE`, or :data:`_EVALUATED` for
        those it returns, which :meth:`_in_front` and :meth:`_single` mark further); with
        edge_paths also ``key``, the key of each
        (:func:`~acoustic_spaces.engine.edge_paths.chain_keys`), none for one that
        reflects off the plane of a face of its edge next to it (the column of the path
        without that plane)."""
        edges = self.edges
        edge, side, t_s, rho_s, phi_s = self._source_side
        tolerance = _TOLERANCE * self.size

        # Listener sides: the listener, for every source side; its images, for the
        # source itself; and, with both_sides, its images for the source's images too.
        # ``kind`` says which: 0 nothing reflected, 1 before the edge (``plane``), 2
        # after it (``plane``), 3 both (``plane`` before, ``plane2`` after).
        planes = self._facing(listener) if self.reflections else np.zeros(0, np.int64)
        all_edges = np.arange(len(edges))
        c = self.speed_of_sound
        t_l, rho_l, phi_l, in_l = edges.frame(all_edges, np.broadcast_to(listener, (len(edges), 3)))
        # Each part keeps the rows whose path touches the edge within max_delay_s:
        # (edge, source side, listener side, plane, kind, plane2, phi_s, phi_r, rho_s,
        # t_k, r1, r2).
        rows = np.flatnonzero(in_l[edge] & (rho_l[edge] > tolerance))
        e = edge[rows]
        kind = np.where(self.source_planes[side[rows]] >= 0, 1, 0)
        past = (self.fades[e], self.k_min, self._held(e, self.source_planes[side[rows]]))
        ok, t_k, r1, r2 = _reach(
            kind, edges.length[e], t_s[rows], rho_s[rows], t_l[e], rho_l[e], c, max_delay_s, past
        )
        rows, e = rows[ok], e[ok]
        parts = [
            (
                e,
                self.source_points[side[rows]],
                np.broadcast_to(listener, (len(rows), 3)),
                self.source_planes[side[rows]],
                kind[ok],
                np.full(len(rows), -1, dtype=np.int64),
                phi_s[rows],
                phi_l[e],
                rho_s[rows],
                t_k[ok],
                r1[ok],
                r2[ok],
            )
        ]
        if len(planes):
            images = self.model.mirror(np.broadcast_to(listener, (len(planes), 3)), planes)
            # Images of the listener for the source itself (kind 2) and, with both_sides,
            # for the source's images too (kind 3, a reflection on each side): those that
            # a path from the edge can reflect towards and that may touch the edge in time.
            groups = [(2, np.flatnonzero(self.source_planes[side] < 0))]
            if self.both_sides:
                groups.append((3, np.flatnonzero(self.source_planes[side] >= 0)))
            at = np.concatenate([g[1] for g in groups])
            found, cols = self._reaching(
                listener, planes, edge[at], t_s[at], rho_s[at], max_delay_s
            )
            split = np.searchsorted(found, np.cumsum([len(g[1]) for g in groups]))
            for (image_kind, _), reps, pp in zip(
                groups, np.split(found, split[:-1]), np.split(cols, split[:-1]), strict=True
            ):
                rows = at[reps]
                pe = edge[rows]
                plane = planes[pp]
                t_i, rho_i = edges.distances(pe, images[pp])
                ok = (rho_i > tolerance) & (plane != edges.plane[pe, 0])
                ok &= plane != edges.plane[pe, 1]
                held = self._held(pe, plane, self.source_planes[side[rows]])
                reach, t_k, r1, r2 = _reach(
                    image_kind,
                    edges.length[pe],
                    t_s[rows],
                    rho_s[rows],
                    t_i,
                    rho_i,
                    c,
                    max_delay_s,
                    (self.fades[pe], self.k_min, held),
                )
                sel = np.flatnonzero(ok & reach)
                _, _, phi_i, in_i = edges.frame(pe[sel], images[pp[sel]])
                sel, phi_i = sel[in_i], phi_i[in_i]
                rows = rows[sel]
                n = len(sel)
                if image_kind == 2:
                    src = np.broadcast_to(self.source, (n, 3))
                    before, after = plane[sel], np.full(n, -1, dtype=np.int64)
                else:
                    src = self.source_points[side[rows]]
                    before, after = self.source_planes[side[rows]], plane[sel]
                parts.append(
                    (
                        pe[sel],
                        src,
                        images[pp[sel]],
                        before,
                        np.full(n, image_kind),
                        after,
                        phi_s[rows],
                        phi_i,
                        rho_s[rows],
                        t_k[sel],
                        r1[sel],
                        r2[sel],
                    )
                )
        (edge, src, rcv, plane, kind, plane2, phi_s, phi_r, rho_s, t_k, r1, r2) = (
            np.concatenate([p[i] for p in parts]) for i in range(12)
        )
        if chains is not None:
            # Kind 1 reflects before the edge, 2 after it, 3 both (plane, then plane2).
            tried = np.full((len(edge), 2, 1), -1, dtype=np.int64)
            tried[:, 0, 0] = np.where((kind == 1) | (kind == 3), plane, -1)
            tried[:, 1, 0] = np.where(kind == 2, plane, np.where(kind == 3, plane2, -1))
            record = {"edge": edge, "planes": tried, "fate": np.full(len(edge), _NOT_THERE)}
            if self.edge_paths:
                key = chain_keys(self.model, edges, edge[:, None], tried)
                key["ok"] &= np.all(key["face_plane"] < 0, axis=1)
                record["key"] = key
            chains["tried"] = record
        if len(edge) == 0:
            return None
        # A path that touches the line of its edge within the tolerance of an end
        # touches the end: which side of it the rounding leaves it on decides nothing.
        # The share of the path its edge gives there takes where it touches the line
        # (_term_core).
        length = edges.length[edge]
        t_line = t_k
        t_k = np.where(np.abs(t_k) <= tolerance, 0.0, t_k)
        t_k = np.where(np.abs(t_k - length) <= tolerance, length, t_k)
        point = edges.start[edge] + t_k[:, None] * edges.direction[edge]

        # Unobstructed, with the reflection on the expected plane before or after the
        # edge.
        offset = self.offset
        start, along, cornered = self._ray_starts(edge, t_k, point)
        reflected = np.full(len(edge), -1, dtype=np.int64)
        bounce = np.zeros((len(edge), 3))
        reflected2 = np.full(len(edge), -1, dtype=np.int64)  # after the edge, kind 3
        bounce2 = np.zeros((len(edge), 3))
        ok = np.ones(len(edge), dtype=bool)
        beside = self.holding[edge]
        for end, image_kind in ((self.source, 1), (listener, 2)):
            ends = np.broadcast_to(end, (len(edge), 3))
            via = (kind == image_kind) | (kind == 3)
            plain = ~via
            if plain.any():
                ok[plain] &= _clear(self.model, start[plain], ends[plain], beside=beside[plain])
            if via.any():
                target = src[via] if image_kind == 1 else rcv[via]
                through = plane[via]
                if image_kind == 2:
                    through = np.where(kind[via] == 3, plane2[via], through)
                begin, ahead = start[via], along[via]
                # A plane within the rays' reach of the corner a ray starts beside (a roof
                # level with a screen's top) has that start on one side of it or the other
                # by the start's offset alone: the ray that tests a reflection off it starts
                # just inside the end, as for a point farther past the corner (from beside
                # the corner, a reflection off a roof level with the top was found round the
                # upright end, above its top, for sources and listeners 0.1 to 0.3 mm above
                # the roof only: 3.7 dB more).
                level = np.flatnonzero(cornered[via] >= 0)
                if len(level):
                    rows = np.flatnonzero(via)[level]
                    corner = np.where(
                        (cornered[rows] == 0)[:, None],
                        edges.start[edge[rows]],
                        edges.end[edge[rows]],
                    )
                    gap = np.abs(
                        np.einsum("ij,ij->i", self.model.plane_normal[through[level]], corner)
                        - self.model.plane_offset[through[level]]
                    )
                    level, rows = level[gap <= 2.0 * offset], rows[gap <= 2.0 * offset]
                    if len(level):
                        begin[level], ahead[level], _ = self._ray_starts(
                            edge[rows], t_k[rows], point[rows], at_corners=False
                        )
                hit, where, face = _reflect(
                    self.model, begin, target, through, ends[via], beside[via]
                )
                hit = self._face_from_point(
                    hit,
                    face,
                    where,
                    through,
                    edge[via],
                    t_k[via],
                    point[via],
                    target,
                    ahead,
                    tolerance,
                )
                ok[via] &= hit
                rows = np.flatnonzero(via)
                second = (kind[via] == 3) & (image_kind == 2)
                bounce[rows[~second]], reflected[rows[~second]] = where[~second], face[~second]
                bounce2[rows[second]], reflected2[rows[second]] = where[second], face[second]
        if chains is not None:
            chains["tried"]["fate"][ok] = _EVALUATED
        if not ok.any():
            return None
        sel = np.flatnonzero(ok)
        return {
            "edge": edge[sel],
            "source_side": src[sel],
            "listener_side": rcv[sel],
            "plane": plane[sel],
            "plane2": plane2[sel],
            "kind": kind[sel],
            "point": point[sel],
            "bounce": bounce[sel],
            "face": reflected[sel],
            "bounce2": bounce2[sel],
            "face2": reflected2[sel],
            "r1": r1[sel],
            "r2": r2[sel],
            "rho_s": rho_s[sel],
            "phi_s": phi_s[sel],
            "phi_r": phi_r[sel],
            "t_k": t_k[sel],
            "t_line": t_line[sel],
        }

    def _face_from_point(
        self, hit, face, met, plane, edge, t, at_edge, target, ahead, tolerance, in_place=False
    ):
        """``hit`` (n,), whether each ray found its path off a face of ``plane`` (n,) (at
        ``met`` (n, 3), on ``face`` (n,)), with the paths whose ray's start does not stand
        for the point ``at_edge`` (n, 3) on ``edge`` (n,), ``t`` (n,) along its line,
        looked at again from the point, the path going on to ``target`` (n, 3: the image
        it reflects towards), its ray starting ``ahead`` (n,) along the edge from the
        point (0 inside the edge's ends). With ``in_place``, the face looked for there is
        one of any plane in the place of ``plane`` that the path meets from the front or
        that has a room on both sides (:func:`_face_in_place`), as :func:`_reflect_all`
        takes it.

        Where the point lies no farther from the plane than the ray starts from it, the
        ray's start does not stand for the point: the ray can meet a face of the plane (a
        roof level with a barrier's top) where the path does not reflect. The path
        reflects where the line from the point to the image crosses the plane, at the
        point itself where that lies in the plane (the ground an upright edge stands on),
        and counts if a face of the plane lies there. From a point beyond the plane no
        line crosses it: the point, off every face, is tried.

        Farther off, a ray that starts beside the point stands for it unless the line from
        its start meets the plane off the face that the line from the point crosses it on:
        near grazing incidence the two cross the plane far apart (6.6 mm inside a roof's
        end and 17.5 cm past it, from a screen's top 0.43 mm above the roof's plane with
        the source 1 cm above it and the ray 0.1 mm above the top). A ray from inside an
        end of the edge, for a point near or past that end, still decides; with
        edge_paths, unless the line from the point meets the plane off its faces and on
        the way there from the ray's face crosses an edge that bounds a face of the plane
        (:func:`_crossed_edge`), and paths over that edge and this one go on past this
        edge's end nearer the point (:meth:`_goes_past`): the path over the two takes the
        reflection on there. Where the faces end at a corner of the room, which is no
        edge, or no path over the two goes on past the end, the ray decides."""
        model = self.model
        normal = model.plane_normal[plane]
        height = np.einsum("ij,ij->i", normal, at_edge) - model.plane_offset[plane]
        beyond = np.einsum("ij,ij->i", normal, target) - model.plane_offset[plane]
        across = (height * beyond < 0.0) & (np.abs(height) > tolerance)
        share = np.where(across, height / np.where(across, height - beyond, 1.0), 0.0)
        crossing = at_edge + share[:, None] * (target - at_edge)
        recheck = hit & (np.abs(height) <= self.offset)
        far = hit & across & ~recheck
        past = far & (ahead != 0.0) & self.edge_paths
        far = np.flatnonzero(far & ((ahead == 0.0) | self.edge_paths))
        if len(far):
            recheck[far[~_over(model, face[far], crossing[far])]] = True
        side = model.mirror(target, plane) if in_place else None
        for i in np.flatnonzero(recheck):
            if in_place:
                there = _face_in_place(model, int(plane[i]), crossing[i], side[i], tolerance)
            else:
                there = _face_at(model, int(plane[i]), crossing[i], tolerance)
            hit[i] = there >= 0
        left = np.flatnonzero(past & ~hit)
        if len(left):
            crossed = _crossed_edge(
                model, self.edges, plane[left], met[left], crossing[left], tolerance
            )
            hit[left] = crossed < 0
            on = np.flatnonzero(crossed >= 0)
            if len(on):
                rows, other = left[on], self.edges.direction[crossed[on]]
                end = (t[rows] > 0.5 * self.edges.length[edge[rows]]).astype(np.int64)
                goes = self._goes_past(edge[rows], other)[np.arange(len(on)), end]
                hit[rows] = ~goes
        return hit

    def _chain_clear(self, points, planes, edges, t, through=None, past=None):
        """Whether each path over edges in turn is unobstructed, with each reflection on
        a face of its plane, by the tests :meth:`_combos` makes of a path over one edge,
        for any number of edges and of reflections on each leg. ``points`` (n, k + 2, 3):
        the source, the points on the k >= 1 ``edges`` (n, k), ``t`` (n, k) along them,
        and the listener; ``planes`` (n, k + 1, m): the planes each leg reflects off in
        turn, from the source on, padded with -1.

        The rays start just off each edge (:meth:`_ray_starts`). A leg that reflects off
        nothing is clear from the ray start to the source or the listener
        (:func:`_clear`), or from one edge's ray start to the next one's
        (:func:`_clear_along`). A leg that reflects is unfolded from the edge it touches
        (from the first of two): the ray heads for the image of the leg's other end, hits
        a face of the plane next to the edge first, then one of each plane in turn, and
        sees that end from the last (:func:`_reflect_all`; with edge_paths, a face of any
        plane in each plane's place that the ray reflects off); at the plane next to the
        edge the edge's point itself is tried where the ray's start does not stand for
        it, as :meth:`_combos` does. Also (n, k + 1, m, 3) the points the rays hit the planes at
        and (n, k + 1, m) the faces they hit, in the order of ``planes``, -1 where none.

        ``through``, for paths taken through something on one leg: ``planes`` (n, w),
        whose faces that leg passes everywhere (but at a reflection off a plane in their
        place), padded with -1, and ``leg`` (n,), which leg (-1 for none). ``past``, for
        paths with a reflection taken where its plane's faces may not be: ``leg`` (n,) and
        ``at`` (n,), the leg and the reflection's index among its planes (-1 for none),
        and ``keep``, as :func:`_reflect_all` takes it for the rows of ``points``; that
        reflection is taken at the point the leg's line meets its plane, also where it
        comes next to the edge."""
        model, holding = self.model, self.holding
        tolerance, offset = _TOLERANCE * self.size, self.offset
        count, k = edges.shape
        width = planes.shape[2]
        ok = np.ones(count, dtype=bool)
        where = np.zeros((count, k + 1, width, 3))
        faces = np.full((count, k + 1, width), -1, dtype=np.int64)
        starts = [self._ray_starts(edges[:, j], t[:, j], points[:, j + 1]) for j in range(k)]
        for leg in range(k + 1):
            # The edge the leg is tested from (the one it leads to from the source, else
            # the one it leaves) and the end it heads for (the source, the listener, or
            # the next edge's ray start).
            j = max(leg - 1, 0)
            edge = edges[:, j]
            start, along, cornered = starts[j]
            if leg == 0:
                end = points[:, 0]
            elif leg == k:
                end = points[:, k + 1]
            else:
                end = starts[leg][0]
            # The leg's planes in the order the ray meets them: back to the source on the
            # first leg.
            sequence = planes[:, leg]
            order = np.broadcast_to(np.arange(width), sequence.shape)
            if leg == 0:
                held = (sequence >= 0).sum(axis=1)[:, None]
                order = np.where(order < held, held - 1 - order, order)
                sequence = np.take_along_axis(sequence, order, axis=1)
            via = (sequence >= 0).any(axis=1)
            # The planes passed on this leg of the paths taken through something on it.
            passing = None
            if through is not None:
                passing = np.where((through[1] == leg)[:, None], through[0], -1)
            rows = np.flatnonzero(ok & ~via)
            if len(rows) and 0 < leg < k:
                beside = np.hstack([holding[edge[rows]], holding[edges[rows, leg]]])
                if passing is not None:
                    beside = np.hstack([beside, passing[rows]])
                ok[rows] = _clear_along(model, start[rows], end[rows], tolerance, beside)
            elif len(rows):
                beside = holding[edge[rows]]
                if passing is not None:
                    beside = np.hstack([beside, passing[rows]])
                ok[rows] = _clear(model, start[rows], end[rows], beside=beside)
            rows = np.flatnonzero(ok & via)
            if not len(rows):
                continue
            reflecting, target = sequence[rows], end[rows]
            images = np.zeros((len(rows), width, 3))
            image = target.copy()
            for i in reversed(range(width)):
                mirrored = np.flatnonzero(reflecting[:, i] >= 0)
                image[mirrored] = model.mirror(image[mirrored], reflecting[mirrored, i])
                images[:, i] = image
            # A ray start beside a corner within the rays' reach of the plane next to the
            # edge moves just inside the end (_combos).
            begin, ahead = start[rows], along[rows]
            plane = reflecting[:, 0]
            level = np.flatnonzero(cornered[rows] >= 0)
            if len(level):
                at = rows[level]
                corner = np.where(
                    (cornered[at] == 0)[:, None],
                    self.edges.start[edge[at]],
                    self.edges.end[edge[at]],
                )
                gap = np.abs(
                    np.einsum("ij,ij->i", model.plane_normal[plane[level]], corner)
                    - model.plane_offset[plane[level]]
                )
                level, at = level[gap <= 2.0 * offset], at[gap <= 2.0 * offset]
                if len(level):
                    begin[level], ahead[level], _ = self._ray_starts(
                        edge[at], t[at, j], points[at, j + 1], at_corners=False
                    )
            # With edge_paths the planes go by place (_reflect_all), and the way on to
            # the next edge's ray start passes the planes that hold that edge, as the
            # way from this edge's passes those that hold this one.
            by_place = after = None
            if self.edge_paths:
                by_place = tolerance
                if 0 < leg < k:
                    after = holding[edges[rows, leg]]
            beyond = first_beyond = None
            if past is not None:
                # The reflection taken past its faces, by its index in the ray's order.
                at = np.where(past[0][rows] == leg, past[1][rows], -1)
                if leg == 0:
                    at = np.where(at >= 0, held[rows, 0] - 1 - at, -1)
                beyond = (at, functools.partial(_kept_from, past[2], rows))
                first_beyond = at == 0
            hit, met, face = _reflect_all(
                model,
                begin,
                images,
                reflecting,
                target,
                holding[edge[rows]],
                by_place,
                after,
                None if passing is None else passing[rows],
                beyond,
            )
            checked = self._face_from_point(
                hit.copy() if beyond is not None else hit,
                face[:, 0],
                met[:, 0],
                plane,
                edge[rows],
                t[rows, j],
                points[rows, j + 1],
                images[:, 0],
                ahead,
                tolerance,
                in_place=self.edge_paths,
            )
            hit = checked if beyond is None else np.where(first_beyond, hit, checked)
            ok[rows] = hit
            where[rows[:, None], leg, order[rows]] = met
            faces[rows[:, None], leg, order[rows]] = face
        return ok, where, faces

    def _single(
        self,
        listener,
        paths: EarlyReflections,
        c: dict,
        clusters,
        start: int,
        left_out=None,
        chains: dict | None = None,
        max_delay_s: float | None = None,
    ) -> dict:
        """The paths over one edge: each wave's terms and their energy in the bands where
        the terms add in pressure; in the others, their pieces go to ``clusters`` (if
        any), as rows from ``start``. ``left_out`` are the paths :meth:`_in_front` left
        out, for :meth:`_in_line`. Here: each wave's specular path, the ways with edges
        in a row (:meth:`_in_line`) and the side of a boundary exactly on it
        (:meth:`_own_paths`); :meth:`_term_core` gives the terms, given those and the
        source's directivity and the air; then which terms count (:meth:`_count`), and
        their pieces (:meth:`_chain_pieces`, to the waves :meth:`_single_waves` gives).
        With ``chains`` (a dict), the paths' record (:meth:`_chain_record`) goes there
        as "single", and those on ways with edges in a row are marked in its "tried"
        (:data:`_IN_LINE`; the paths tried there still to be evaluated are the rows of
        ``c`` in turn). With edge_paths, whether each wave's specular path is one the early
        stage would follow by ``max_delay_s`` (:attr:`edge_fade`) decides which terms
        count, the side exactly on a boundary is where that path was found, and each
        wave carries what the sizes of the surfaces it reflects off leave of it
        (:meth:`_own_sizes`)."""
        edges = self.edges
        edge, kind = c["edge"], c["kind"]
        n = edges.wedge[edge]

        # Which side of each wave's boundary the listener is on, and that wave's
        # specular path, if it was found. A term counts on the lit side of its boundary
        # when the path is there, and on the dark side when it is not; where the two
        # disagree (the path is blocked by something else, lies beyond the highest
        # order, or passes round the end of the edge) the term is not counted here. The
        # terms that make specular paths fade at edges, which a simulation adds
        # (:mod:`~acoustic_spaces.engine.edge_fade`), have it where the path is found or
        # an edge just cuts it off: past the lower edge of a free-standing screen, with
        # the direct sound found over its top, the incident wave's term at that edge.
        found, images, orders = self._specular(listener, paths, c)
        angle = boundary_angles(n, c["phi_r"], c["phi_s"])
        # Edges in a row on one straight way that is not found: all but one count on the
        # lit side of its boundary (_in_line), the incident wave's way mirrored in it
        # there (_term_core), and that one carries the wave.
        in_line, carrier, on_ways = self._in_line(
            c, found[:, 0] < 0, angle[:, 0], images[:, 0], orders[:, 0], left_out
        )
        was_lit = angle[in_line] > _ON_BOUNDARY

        def tie_break(angle):
            # Exactly on its boundary a wave is lit where its specular path was found. On
            # the dark side of the incident wave's boundary (as the turns in _term_core
            # leave it), _own_paths first drops that path where it is not the term's own:
            # without edge_paths, where the terms count by the side the path was found
            # on. With it they count by whether the path is one the early stage would
            # follow, found or not, and a path found is.
            if not self.edge_paths:
                self._own_paths(listener, c, found, angle[:, 0] < -_ON_BOUNDARY)
            return found >= 0

        # The rest of each path: its reflections in turn from the source (the one before
        # or after the edge, then, of kind 3, the one after it), and how many of them
        # come before the edge.
        way = {key: c[key] for key in ("t_line", "r1", "r2", "rho_s", "phi_s", "phi_r")}
        way["faces"] = np.column_stack([c["face"], c["face2"]])
        way["points"] = np.stack([c["bounce"], c["bounce2"]], axis=1)
        way["before"] = ((kind == 1) | (kind == 3)).astype(np.int64)
        term = self._term_core(
            edge,
            c["t_k"],
            c["source_side"],
            c["listener_side"],
            listener,
            way,
            self._radiated,
            tie_break,
            in_line,
            carrier,
        )
        distance, angle, lit, kl = term["distance"], term["angle"], term["lit"], term["kl"]
        near, cannot, waves = term["near"], term["cannot"], term["waves"]
        moved = lit[in_line] & ~was_lit
        reflections = _reflections_of(c)
        classed = as_found = None
        if self.edge_paths:
            # Whether each wave's specular path is one the early stage would follow; the
            # rows on ways with edges in a row and those at a corner count by the side
            # their paths were found on, and the reflections that cannot be by that side
            # where their paths are in the class (_count).
            planes = reflections["planes"]
            classed = (
                self._classed(listener, paths, edge, c["phi_s"], planes, found, max_delay_s),
            )
            as_found = np.isin(np.arange(len(edge)), on_ways) | term["cornered"]
            # What the sizes of the surfaces each wave reflects off leave of it, where the
            # early stage weakens a path's reflections (off a face of the edge, the third
            # reflection of a path that reflects before the edge and after it).
            sizes = self._own_sizes(edge, c["point"], way["faces"], way["points"], way["before"])
            waves = waves * sizes[:, :, :, None]

        # The waves' terms add up coherently, as one diffracted wave, except in the
        # transition zone round each wave's boundary: there its terms stand in for the
        # geometric wave they continue. In the bands where the paths add in energy a
        # term continues its geometric wave by c and is part of the diffracted wave by
        # s = sqrt(1 - c^2) (_continued, :mod:`~acoustic_spaces.engine.clusters`); in
        # the others all of it adds in pressure.
        counted = self._count(
            (lit,),
            (found,),
            near=near,
            cannot=(cannot,),
            in_line=in_line,
            moved=moved,
            classed=classed,
            as_found=as_found,
        )
        energy = np.zeros((len(edge), self.wavenumber.shape[0]))
        pressure = (waves * counted[:, :, None, None]).sum(axis=1)
        energy[:, : self.coherent] = np.mean(np.abs(pressure[:, : self.coherent]) ** 2, axis=2)
        keys = None
        if clusters is not None:
            # On a way with edges in a row (_in_line), a face along the way has its
            # reflection on its boundary too: one wave with the incident wave.
            along = np.zeros_like(counted)
            along[on_ways, 1:] = np.abs(angle[on_ways, 1:]) <= _ON_BOUNDARY
            geometric, diffracted = self._single_waves(
                listener,
                paths,
                edge,
                c["phi_s"],
                c["source_side"],
                reflections["planes"],
                found,
                along,
            )
            keys = self._chain_pieces(
                clusters,
                start + np.arange(len(edge)),
                waves,
                counted,
                (kl,),
                (angle,),
                (lit,),
                distance,
                geometric,
                (diffracted,),
            )
        if chains is not None:
            chains["single"] = self._chain_record(
                edge[:, None],
                reflections["planes"],
                c["point"][:, None],
                reflections["points"],
                reflections["faces"],
                distance,
                waves,
                counted,
                keys,
            )
            if "tried" in chains:
                fate = chains["tried"]["fate"]
                fate[np.flatnonzero(fate == _EVALUATED)[on_ways]] = _IN_LINE
        leg_cosines = term["leg_cosines"]

        def corners(i: int) -> list[np.ndarray]:
            if kind[i] == 1:
                return [c["bounce"][i], c["point"][i]]
            if kind[i] == 2:
                return [c["point"][i], c["bounce"][i]]
            if kind[i] == 3:
                return [c["bounce"][i], c["point"][i], c["bounce2"][i]]
            return [c["point"][i]]

        def faces(i: int) -> np.ndarray:
            if kind[i] == 3:
                return np.array([c["face"][i], c["face2"][i]], dtype=np.int64)
            return np.array([c["face"][i]] if kind[i] else [], dtype=np.int64)

        def cosines(i: int) -> np.ndarray:
            return leg_cosines[: 2 if kind[i] == 3 else 1 if kind[i] else 0, i].copy()

        last = np.where((kind == 2)[:, None], c["bounce"], c["point"])
        last = np.where((kind == 3)[:, None], c["bounce2"], last)

        return {
            "c": c,
            "waves": waves,
            "counted": counted,
            "energy": energy,
            "spectrum": self._spectrum(pressure, distance),
            "distance": distance,
            "order": np.where(kind == 3, 2, np.where(kind > 0, 1, 0)).astype(np.int64),
            "edge": edge,
            "last": last,
            "corners": corners,
            "faces": faces,
            "cosines": cosines,
            "in_line": on_ways,
        }

    def _radiated(self, first, r1, distance):
        """(C, B) the source's pressure towards each path's first point ``first`` (C, 3:
        its first reflection, or its point on its first edge), at 1 m and with the air's
        attenuation on the whole way ``distance`` (C,): the square root of the
        directivity's energy that way (a coherent array near the edge: its sound where
        it meets the edge, ``r1`` (C,) from the source side) times the air's, over 4 pi."""
        departure = first - self.source
        departure /= np.maximum(np.linalg.norm(departure, axis=1), 1e-300)[:, None]
        weight = source_weights(
            self.directivity, self.orientation, departure, len(self.air), distances=r1
        )  # (C, B)
        return np.sqrt(weight * np.exp(-np.outer(distance, self.air)) / (4.0 * np.pi))

    def _faces_kept(self, amplitude, faces) -> None:
        """Multiply into ``amplitude`` (C, B), in place, what each reflection off
        ``faces`` (C, m; -1 for none), in turn, keeps of the pressure: what its face
        neither absorbs nor scatters; all of it where the face has a reflection factor of
        its own (a ground or a face impedance), which the path takes on its way."""
        model = self.model
        for place in range(faces.shape[1]):
            on_plane = faces[:, place] >= 0
            if on_plane.any():
                face = faces[on_plane, place]
                kept = 1.0 - model.absorption[face]
                if model.face_impedance is not None or model.ground_part is not None:
                    kept[model.factor_faces(face)] = 1.0
                amplitude[on_plane] *= np.sqrt(kept * (1.0 - model.scattering[face]))

    def _size_share(self, face: np.ndarray, near: np.ndarray, far: np.ndarray) -> np.ndarray:
        """(n, B) the share of the pressure of a reflection off ``face`` (n,) that its
        surface's size leaves (:func:`~acoustic_spaces.engine.model.size_scattering`),
        for sound from ``near`` (n, 3) meeting the face's plane where ``far`` (n, 3) lies
        on it, or across from it."""
        model = self.model
        plane = model.face_plane[face]
        normal, offset = model.plane_normal[plane], model.plane_offset[plane]
        at = far - (np.einsum("ij,ij->i", normal, far) - offset)[:, None] * normal
        incoming = at - near
        distance = np.linalg.norm(incoming, axis=1)
        cosine = np.abs(np.einsum("ij,ij->i", normal, incoming)) / np.maximum(distance, 1e-300)
        width, length = model.surface_size[face].T
        bands = np.zeros((len(face), len(model.band_hz)))
        scattering = size_scattering(
            width, length, distance, cosine, self.speed_of_sound, bands, model.band_hz
        )
        return np.sqrt(1.0 - scattering)

    def _own_sizes(self, edge, point, faces, points, before) -> np.ndarray:
        """(C, 3, B) the share of the pressure of each wave of the paths over one edge
        ``edge`` (C,), touching it at ``point`` (C, 3), that the sizes of the surfaces it
        reflects off leave, where the early stage weakens a path's reflection for it (the
        TraceModel.size_from_order-th and later, :meth:`_size_share`): its reflections off
        ``faces`` (C, m) at ``points`` (C, m, 3) in turn from the source, ``before`` (C,)
        of them before the edge, and for the reflections off face 0 and face n, the face
        at the edge's point, after those before the edge. Each meets its surface from the
        point before it on the wave's way: the source, another reflection, or, for a
        wave off a face, the edge's point."""
        model, edges = self.model, self.edges
        count, m = faces.shape
        out = np.ones((count, 3, len(model.band_hz)))
        if model.surface_size is None:
            return out
        first = model.size_from_order
        source = np.broadcast_to(self.source, point.shape)
        for place in range(m):
            rows = np.flatnonzero(faces[:, place] >= 0)
            prior = source[rows] if place == 0 else points[rows, place - 1]
            after = place >= before[rows]  # a reflection after the edge
            for column in range(3):
                # Off a face, the wave reflects once more at the edge, before those after.
                off = column > 0
                sized = np.flatnonzero(place + 1 + (off & after) >= first)
                if not len(sized):
                    continue
                at = rows[sized]
                start = np.where((off & (place == before[at]))[:, None], point[at], prior[sized])
                out[at, column] *= self._size_share(faces[at, place], start, points[at, place])
        sized = np.flatnonzero(before + 1 >= first)
        if len(sized):
            last = points[sized, np.maximum(before[sized] - 1, 0)]
            start = np.where((before[sized] > 0)[:, None], last, source[sized])
            for side in (0, 1):
                face = edges.face[edge[sized], side]
                out[sized, side + 1] *= self._size_share(face, start, point[sized])
        return out

    def _pair_sizes(self, e1, e2, p1, p2, faces, points) -> np.ndarray:
        """(W, 3, 3, B) the share of the pressure of each term (i, j) of the paths over
        the edges ``e1`` and ``e2`` that the sizes of the surfaces it reflects off leave,
        where the early stage weakens a path's reflection for it (the
        TraceModel.size_from_order-th and later, :meth:`_size_share`): its reflections off
        ``faces`` (W, 3, m) at ``points`` (W, 3, m, 3) before the first edge, between the
        edges and after the second, and for a wave off a face of an edge, the face at the
        edge's point (``p1``, ``p2``), in turn from the source. Each meets its surface
        from the point before it on the wave's way: the source, another reflection, or,
        after a wave off a face, the edge's point (as over one edge, :meth:`_own_sizes`)."""
        model, edges = self.model, self.edges
        count, _, m = faces.shape
        out = np.ones((count, 3, 3, len(model.band_hz)))
        if model.surface_size is None:
            return out
        source = np.broadcast_to(self.source, (count, 3))
        none = np.full((count, 1), -1, dtype=np.int64)
        for i in range(3):
            for j in range(3):
                at1 = none if i == 0 else edges.face[e1, i - 1][:, None]
                at2 = none if j == 0 else edges.face[e2, j - 1][:, None]
                way = np.hstack([faces[:, 0], at1, faces[:, 1], at2, faces[:, 2]])
                where = np.concatenate(
                    [points[:, 0], p1[:, None], points[:, 1], p2[:, None], points[:, 2]], axis=1
                )
                order = np.argsort(way < 0, axis=1, kind="stable")
                way = np.take_along_axis(way, order, axis=1)
                where = np.take_along_axis(where, order[..., None], axis=1)
                start = source.copy()
                for place in range(way.shape[1]):
                    rows = np.flatnonzero(way[:, place] >= 0)
                    if not len(rows):
                        break
                    if place + 1 >= model.size_from_order:
                        out[rows, i, j] *= self._size_share(
                            way[rows, place], start[rows], where[rows, place]
                        )
                    start[rows] = where[rows, place]
        return out

    def _term_core(
        self,
        edge,
        t_k,
        source_side,
        listener_side,
        listener,
        way: dict,
        radiated,
        tie_break,
        in_line,
        carrier,
    ) -> dict:
        """The terms of the paths over one edge from ``source_side`` to ``listener_side``
        (C, 3: the source, or its image in the planes a path reflects off before the
        edge; the listener, or its image in those after it) that touch ``edge`` (C,)
        ``t_k`` along it. ``way`` has the rest of each path: where it touches the edge's
        line (``t_line``, before the snap to an end that gives ``t_k``); its legs from
        the two sides, ``r1`` and ``r2``; where the source side lies round the edge,
        ``rho_s`` and ``phi_s``, and the listener side's angle, ``phi_r`` (by the keys
        :meth:`_combos` gives); and its reflections on the way from the source to
        ``listener``, in turn: the faces ``faces`` (C, m; -1 after a path's last), the
        points ``points`` (C, m, 3) it reflects at, and how many of them come before the
        edge, ``before`` (C,). ``radiated(first, r1, distance)`` gives the source's
        amplitude (C, B) towards each path's first point ``first`` (its first reflection
        before the edge, or the edge's point), ``r1`` from the source side to the edge,
        with the air on the whole way ``distance`` (:meth:`_radiated`).
        ``tie_break(angle)`` gives, for the listener side's angles from the three waves'
        boundaries (C, 3), whether each wave is lit exactly on its boundary. ``in_line``
        are the rows on ways with edges in a row that count on the lit side of their
        incident wave's boundary, and ``carrier`` the row of each such way that carries
        its wave (:meth:`_in_line`).

        Returns the paths' lengths ``distance`` (C,); the listener side's angles from the
        waves' boundaries ``angle`` (C, 3: the incident wave, off face 0, off face n),
        after the turns along ways with edges in a row and through corners, and whether
        each wave is lit, ``lit``; the distance parameters ``kl`` (C, B, M); whether each
        path touches its edge's line within reach of an end that fades, ``near`` (C,),
        and the reflections whose terms do not count there whether their paths are found
        or not, ``cannot`` (C, 3); whether each path touches a corner of a screen or of a
        solid, ``cornered`` (C,); the waves' terms ``waves`` (C, 3, B, M); and the
        cosine each reflection on the way meets its face at where its phase is that
        face's absorption's, ``leg_cosines`` (m, C, in the order of ``faces``; NaN
        elsewhere, EarlyReflections.cosines)."""
        head = self._term_head(
            edge, t_k, source_side, listener_side, listener, way, radiated, in_line, carrier
        )
        return self._term_tail(head, tie_break)

    def _term_head(
        self, edge, t_k, source_side, listener_side, listener, way, radiated, in_line, carrier
    ) -> dict:
        """What :meth:`_term_core` takes before it decides which side of its boundary each
        wave is on exactly there (the head; :meth:`_term_tail` takes the rest), with the
        same arguments: per path the frames, the turns, the ends, the distance
        parameters, what all the terms share (``common``, with the reflections' phases on
        the way), each wave's factor off a ground on the way (``on_ground``) and the
        faces' factors. Enough for :meth:`_term_bound`."""
        model, edges = self.model, self.edges
        faces, bounces, before = way["faces"], way["points"], way["before"]
        count, m = faces.shape
        r1, r2 = way["r1"], way["r2"]
        n = edges.wedge[edge]
        k = self.wavenumber[None, :, :]  # (1, B, M)
        distance = r1 + r2
        point = edges.start[edge] + t_k[:, None] * edges.direction[edge]

        # The pressure of each term: the wedge coefficient, spreading, air, the
        # source's directivity and the reflections on the way.
        sin_beta = np.clip(way["rho_s"] / r1, 1e-12, 1.0)
        length_param = r1 * r2 / distance * sin_beta**2
        phi_r = way["phi_r"]
        angle = boundary_angles(n, phi_r, way["phi_s"])
        # The paths near an end of their edge that fades (their shares are below).
        length = edges.length[edge]
        fades = self.fades[edge]
        near, reach = near_fading_end(fades, t_k, length, r1, r2, sin_beta, self.k_min)
        # The rows on a way with edges in a row (in_line) count on the lit side of their
        # incident wave's boundary, the way mirrored in it there. The way turns by half
        # the mirror at each end, the listener side one way and the source side the
        # other: the incident wave's terms take the angle between the two sides only,
        # and the reflections' terms, which take the sum of their angles, stay where they
        # are, as they do with the source and the listener swapped (moving the listener
        # side alone also turned a face's reflection across its boundary where the
        # source side lies in that face's plane, and not where the listener side does).
        phi_s = way["phi_s"]
        if len(in_line):
            phi_r, phi_s = phi_r.copy(), phi_s.copy()
            mirror = angle[in_line, 0] * np.sign(phi_r[in_line] - phi_s[in_line])
            phi_r[in_line] += mirror
            phi_s[in_line] -= mirror
            angle = boundary_angles(n, phi_r, phi_s)
        # The paths that touch a corner of a screen or of a solid (_combos), and whether
        # the way of their incident wave, and those of the reflections off the edge's
        # faces, pass through the corner (_through): within the tolerance, as through the
        # corner itself.
        at = np.where(t_k == 0.0, 0, 1)
        vertex = self.vertices[0][edge, at]
        cornered = np.flatnonzero(
            ((t_k == 0.0) | (t_k == length)) & ((edges.corner[edge, at] >= 0) | (vertex >= 0))
        )
        through = _through(
            model,
            edges,
            edge[cornered],
            source_side[cornered],
            point[cornered],
            listener_side[cornered],
            _TOLERANCE * self.size,
        )
        if through.any():
            # The listener side on the boundary of such a wave, which the path found
            # puts on its lit side or its dark one (as exactly on a boundary), for both
            # edges alike.
            phi_r = phi_r.copy()
            ahead = angle[cornered]
            onto = ahead[:, 0] * np.sign(phi_r[cornered] - phi_s[cornered])
            nearer_n = np.abs(ahead[:, 2]) < np.abs(ahead[:, 1])
            off = np.where(nearer_n, -ahead[:, 2], ahead[:, 1])
            reflected = np.where(nearer_n, through[:, 2], through[:, 1])
            phi_r[cornered] += np.where(through[:, 0], onto, np.where(reflected, off, 0.0))
            angle = boundary_angles(n, phi_r, phi_s)
        kl = k * length_param[:, None, None]
        first = np.where((before > 0)[:, None], bounces[:, 0], point)
        amplitude = radiated(first, r1, distance)  # (C, B)
        amplitude /= np.sqrt(r1 * r2 * distance)[:, None]
        # The reflections on the way, in turn from the source; a reflection factor of
        # their own comes below.
        self._faces_kept(amplitude, faces)
        common = (
            amplitude[:, :, None]
            * wedge_prefactor(n[:, None, None], k, sin_beta[:, None, None])
            * np.exp(-1j * k * distance[:, None, None])
        )  # (C, B, M)
        # The cosine each reflection on the way meets its face at, where its phase is
        # that face's absorption's (EarlyReflections.cosines).
        leg_cosines = np.full((m, count), np.nan)
        # The rows that reflect off a ground on the way and each term's factor (below).
        on_ground = []
        sources = np.broadcast_to(self.source, point.shape)
        hearers = np.broadcast_to(listener, point.shape)
        reflections = (faces >= 0).sum(axis=1)
        for place in range(m):
            on_plane = faces[:, place] >= 0
            grounds = on_plane.any() and model.factor_faces(faces[on_plane, place]).any()
            if not ((self.coherent or grounds) and on_plane.any()):
                continue
            # The phase of the reflection off a plane before or after the edge.
            rows = np.flatnonzero(on_plane)
            face = faces[rows, place]
            bounce = bounces[rows, place]
            via_source = place < before[rows]  # before the edge
            # The points next to the reflection along the path without its edge (the
            # source, another reflection or the listener), and along the path itself,
            # where the edge's point is next to it on one side.
            prior = sources[rows] if place == 0 else bounces[rows, place - 1]
            later = np.where(
                (place + 1 >= reflections[rows])[:, None],
                hearers[rows],
                bounces[rows, min(place + 1, m - 1)],
            )
            previous = np.where((place == before[rows])[:, None], point[rows], prior)
            following = np.where((place + 1 == before[rows])[:, None], point[rows], later)
            # The leg between the plane and the point before it (before the edge) or the
            # one after it (after the edge): the one between it and the edge vanishes
            # where the path reflects at an end of the edge.
            incoming = np.where(via_source[:, None], bounce - previous, following - bounce)
            normal = model.plane_normal[model.face_plane[face]]
            cosine = np.abs(np.einsum("ij,ij->i", normal, incoming)) / np.maximum(
                np.linalg.norm(incoming, axis=1), 1e-300
            )
            if self.coherent:
                common[rows, : self.coherent] *= reflection_phases(
                    model, face, cosine, self.coherent
                )
            ground = model.factor_faces(face)
            leg_cosines[place, rows[~ground]] = cosine[~ground]
            if ground.any():
                # A ground's spherical wave, from the image of the source or the listener
                # to the edge. Near its boundary, though, a term continues its geometric
                # wave, which reflects off the ground as the whole path's wave does (its
                # length, and the grounds round the reflection between the points before
                # and after it): for the incident wave those on either side of the edge,
                # for a face's reflection, which reflects at the edge on its boundary,
                # the edge itself. Each term takes that factor by 1 - |F(X)| of its
                # boundary, all of it on the boundary, where the wave and the term then
                # join, and the edge's farther off.
                g = rows[ground]
                leg = np.where(via_source, r1[rows], r2[rows])[ground]
                bounced = bounce[ground]
                own = (previous[ground], bounced, following[ground])
                whole = (prior[ground], bounced, later[ground])
                args = (model, face[ground], cosine[ground])
                from_edge = ground_factors(*args, leg, ends=own)
                faces_whole = ground_factors(*args, distance[g], ends=own)
                incident_whole = ground_factors(*args, distance[g], ends=whole)
                geometric = np.stack([incident_whole, faces_whole, faces_whole], axis=1)
                kept_near = 1.0 - _share(kl[g], angle[g])
                on_ground.append(
                    (g, kept_near * geometric + (1.0 - kept_near) * from_edge[:, None])
                )
        factors = self._face_factors(edge, sin_beta, way["phi_s"])
        return {
            "edge": edge,
            "listener_side": listener_side,
            "way": way,
            "in_line": in_line,
            "carrier": carrier,
            "count": count,
            "n": n,
            "distance": distance,
            "point": point,
            "sin_beta": sin_beta,
            "length_param": length_param,
            "phi_r": phi_r,
            "phi_s": phi_s,
            "angle": angle,
            "length": length,
            "fades": fades,
            "near": near,
            "reach": reach,
            "at": at,
            "vertex": vertex,
            "cornered": cornered,
            "through": through,
            "kl": kl,
            "common": common,
            "leg_cosines": leg_cosines,
            "on_ground": on_ground,
            "factors": factors,
        }

    @staticmethod
    def _term_subset(head: dict, rows) -> dict:
        """:meth:`_term_head`'s ``head`` of the paths ``rows`` only."""
        index = np.full(head["count"], -1, dtype=np.int64)
        index[rows] = np.arange(len(rows))
        out = {"count": len(rows)}
        for key, value in head.items():
            if key in ("count", "cornered", "through", "in_line", "carrier", "on_ground"):
                continue
            if key == "way":
                out[key] = {name: part[rows] for name, part in value.items()}
            elif key == "leg_cosines":
                out[key] = value[:, rows]
            else:
                out[key] = value[rows]
        mine = index[head["cornered"]] >= 0
        out["cornered"] = index[head["cornered"][mine]]
        out["through"] = head["through"][mine]
        for key in ("in_line", "carrier"):
            taken = index[head[key]]
            out[key] = taken[taken >= 0]
        out["on_ground"] = []
        for g, factor in head["on_ground"]:
            mine = index[g] >= 0
            out["on_ground"].append((index[g[mine]], factor[mine]))
        return out

    def _term_tail(self, head: dict, tie_break) -> dict:
        """What :meth:`_term_core` gives from its head (:meth:`_term_head`): with
        ``tie_break`` as there, the sides of the boundaries, the ends' shares and the
        waves."""
        edges = self.edges
        edge, listener_side, way = head["edge"], head["listener_side"], head["way"]
        in_line, carrier, count = head["in_line"], head["carrier"], head["count"]
        n, distance, point, sin_beta = (head[key] for key in ("n", "distance", "point", "sin_beta"))
        length_param, phi_r, phi_s, angle = (
            head[key] for key in ("length_param", "phi_r", "phi_s", "angle")
        )
        length, fades, near, reach = (head[key] for key in ("length", "fades", "near", "reach"))
        at, vertex, cornered, through = (
            head[key] for key in ("at", "vertex", "cornered", "through")
        )
        kl, common, leg_cosines = head["kl"], head["common"], head["leg_cosines"]
        on_ground, factors = head["on_ground"], head["factors"]
        r2 = way["r2"]
        k = self.wavenumber[None, :, :]  # (1, B, M)
        lit = (angle > _ON_BOUNDARY) | ((np.abs(angle) <= _ON_BOUNDARY) & tie_break(angle))
        # The incident wave's term only: a face along the way has its reflection on
        # its boundary too, on the side it has in the row that carries the wave.
        lit[in_line, 0] |= np.abs(angle[in_line, 0]) <= _ON_BOUNDARY
        # Near an end that fades, the share of the path the edge gives (along_edge).
        fading, shares = np.flatnonzero(near), None
        if near.any():
            spread = np.sqrt(k / (np.pi * length_param[fading, None, None]))
            scale = sin_beta[fading, None, None] ** 2 * spread
            # Each of the coefficient's four terms: at an end that fades (end_fades), the
            # edge's own part of the term, by its boundary.
            eps = _term_angles(n[fading], phi_r[fading], phi_s[fading])
            # The share comes from where the path touches the edge's line, also within
            # the tolerance of an end, where the path counts as touching the end
            # (_combos): beside a corner each edge gives its own part of its terms, as
            # BTM has it, and the two add up to the corner's share round it.
            at_corner = np.full((len(fading), 4, 2), np.nan)
            rows = np.searchsorted(fading, cornered)  # every path at a corner is near it
            if len(rows):
                # A wave whose way passes through the corner: on its boundary, the term
                # (of each of the two edges) takes the share of the wave that the corner
                # hides from the way (corner_shares), or, for the reflection off a face,
                # the share the corner does not reflect, as the lit side of the boundary
                # has the wave and the term takes that off it, and the dark side has the
                # term only. The row that carries the incident wave of a way with edges in
                # a row (_in_line) stands for its lit side. There, the integral has no one
                # value. At a corner of a solid (vertex_shares) the shares are the solid's
                # for the incident wave and each face's own for its reflection.
                end = at[cornered]
                after = listener_side[cornered] - point[cornered]
                hidden = np.repeat(corner_shares(edges, edge[cornered], end, after)[:, None], 4, 1)
                solid = vertex[cornered] >= 0
                if solid.any():
                    hidden[solid] = vertex_shares(
                        edges, self.vertices, edge[cornered][solid], end[solid], after[solid]
                    )
                lit_side = lit[cornered][:, _TERM_WAVE]
                lit_side[:, :2] |= np.isin(cornered, carrier)[:, None]
                incident = (_TERM_WAVE == 0)[None, :]
                takes = np.where(incident == lit_side, 0.0, 1.0)  # 0: hidden, 1: the rest
                share = np.abs(takes - hidden)
                on = _on_boundary_terms(n[cornered], eps[rows], through)
                at_corner[rows, :, end] = np.where(on, share, np.nan)
            shares = along_edge(
                way["t_line"][fading],
                length[fading],
                scale,
                fades[fading],
                reach[fading],
                closed=self.closed[edge[fading]],
                alone=np.repeat((fades[fading] > 0.0)[:, None, :], 4, axis=1),
                boundary=term_boundaries(n[fading], eps, kl[fading]),
                at_end=at_corner,
            )
        waves = _waves(n, phi_r, phi_s, kl, lit, factors, fading, shares)
        # The row that carries the wave of a way with edges in a row (_in_line): its
        # term on the dark side is half the wave, by the share its edge gives; the other
        # edges take theirs off all of the wave, so it carries the rest of it too:
        # 1 - share of the wave, which is twice the whole term on the boundary.
        held = np.flatnonzero(np.isin(fading, carrier))
        if len(held):
            row = fading[held]
            term = np.argmin(np.abs(eps[held, :2]), axis=1)
            rest = 1.0 - shares[held, term]  # (R, B, M)
            wave = -2.0 * n[row, None, None] * np.sqrt(2.0 * np.pi * kl[row])
            waves[row, 0] += rest * wave * np.exp(0.25j * np.pi)
        waves *= common[:, None]  # (C, 3, B, M): incident, off face 0, off face n
        for g, factor in on_ground:
            waves[g] *= factor
        # The reflections off a face of a solid whose plane the source side or the
        # listener side lies in or behind, within the tolerance: their paths cannot be,
        # and near an end that fades their terms do not count whether their paths are
        # found or not, as the others' do (_count).
        tol = _TOLERANCE * self.size
        cannot = _in_or_behind_faces(n, way["rho_s"], way["phi_s"], tol) | _in_or_behind_faces(
            n, r2 * sin_beta, way["phi_r"], tol
        )
        corner_rows = np.zeros(count, dtype=bool)
        corner_rows[cornered] = True
        return {
            "distance": distance,
            "angle": angle,
            "lit": lit,
            "kl": kl,
            "near": near,
            "cannot": cannot,
            "cornered": corner_rows,
            "waves": waves,
            "leg_cosines": leg_cosines,
        }

    def _term_bound(self, head: dict) -> np.ndarray:
        """(C, 3, B, M) a bound of the magnitude of each wave of :meth:`_term_tail` of
        ``head`` (:meth:`_term_head`), whichever side of its boundary it is on; inf for a
        value that is not finite. Its terms are at most :func:`term_bounds`, each by the
        edge's share near an end that fades (:func:`along_edge_bounds`, with the corners'
        ends where at_end gives a term's share, 1 - |takes - hidden| in [0, 1]) or 1;
        the reflections' by their faces' factors. The row that carries the wave of a way
        with edges in a row adds (1 - share) 2n sqrt(2 pi kL) to its incident wave, at
        most (1 + its share's bound) times that. Each wave takes |common| and its
        factors off a ground on the way."""
        k = self.wavenumber[None, :, :]
        n, kl, way, edge = head["n"], head["kl"], head["way"], head["edge"]
        terms = term_bounds(n, _term_angles(n, head["phi_r"], head["phi_s"]), kl)
        share = np.ones(kl.shape)
        fading = np.flatnonzero(head["near"])
        if len(fading):
            corner = np.zeros((len(fading), 2), dtype=bool)
            cornered = head["cornered"]
            corner[np.searchsorted(fading, cornered), head["at"][cornered]] = True
            spread = np.sqrt(k / (np.pi * head["length_param"][fading, None, None]))
            share[fading] = along_edge_bounds(
                way["t_line"][fading],
                head["length"][fading],
                head["sin_beta"][fading, None, None] ** 2 * spread,
                head["fades"][fading],
                head["reach"][fading],
                closed=self.closed[edge[fading]],
                corner=corner,
            )
        kept = np.abs(head["factors"])
        out = (
            np.stack(
                [terms[:, 0] + terms[:, 1], terms[:, 3] * kept[:, 0], terms[:, 2] * kept[:, 1]],
                axis=1,
            )
            * share[:, None]
        )
        row = fading[np.isin(fading, head["carrier"])]
        if len(row):
            out[row, 0] += (
                (1.0 + share[row]) * 2.0 * n[row, None, None] * np.sqrt(2.0 * np.pi * kl[row])
            )
        out *= np.abs(head["common"])[:, None]
        for g, factor in head["on_ground"]:
            out[g] *= np.abs(factor)
        out *= 1.0 + _BOUND_SLACK
        return np.where(np.isnan(out), np.inf, out)

    def _classed(self, listener, paths, edge, phi_s, planes, found, max_delay_s) -> np.ndarray:
        """(C, 3) whether the specular path of each wave of the paths over one edge
        ``edge`` (C,) off ``planes`` (C, 2, m: those before the edge from the source on
        and those after it, padded with -1) is in the model class at ``listener``: found
        (``found`` (C, 3), its row in ``paths``, :meth:`_specular`), or one the early
        stage would follow by ``max_delay_s`` that is not found, or one that cannot be
        and is of an order the early stage follows (:meth:`_followed`), as the edge fade
        made for this edge diffraction tells (:attr:`edge_fade`, EdgeFade.in_class). A
        reflection off a face that its wave, from ``phi_s`` (C,) round the edge, comes to
        from behind cannot be either, and is in the class by its order alone
        (:meth:`_within_top`): the face's plane is there the other face's (on a free edge
        both faces lie in one plane), whose path the early stage may have."""
        if self.edge_fade is None:
            raise ValueError(
                "with edge_paths the paths over one edge count by the edge fade's candidate "
                "paths: make an EdgeFade for this edge diffraction"
            )
        sequences = _wave_sequences(self.edges, edge, planes)
        out = self.edge_fade.in_class(listener, paths, max_delay_s, sequences, found)
        front = _in_front_of_faces(self.edges.wedge[edge], phi_s)
        return np.where(front, out, self._within_top(edge, planes))

    def _within_top(self, edge, planes) -> np.ndarray:
        """(C, 3) whether the paths of the three waves at ``edge`` (C,) of paths off
        ``planes`` (C, ...: padded with -1), the wave's face more for the reflections off
        face 0 and face n, are of an order the early stage follows (:meth:`_followed`):
        the model class of a wave's path that cannot be (:meth:`_classed`), and of the
        path over one edge alone that a geometric wave of a path over two edges continues
        (:meth:`_alone`)."""
        edge = np.asarray(edge, dtype=np.int64)
        planes = np.asarray(planes, dtype=np.int64)
        planes = planes.reshape(len(edge), int(np.prod(planes.shape[1:])))
        faces = np.column_stack([np.full(len(edge), -1), self.edges.plane[edge]])
        sequences = np.concatenate(
            [np.repeat(planes[:, None], 3, axis=1), faces[:, :, None]], axis=2
        )
        return self._followed(sequences)

    def _followed(self, sequences) -> np.ndarray:
        """(...) whether the early stage follows the specular paths off ``sequences``
        (..., w: their planes, -1 for none) by their orders, as it counts them in still
        air whatever the atmosphere: those with up to :attr:`top` reflections, and
        outdoors those off nothing but the ground and vertical walls with up to top off
        the walls and any off the ground (:func:`~acoustic_spaces.engine.early.held` with
        :attr:`kinds`); all where top is not given."""
        sequences = np.asarray(sequences, dtype=np.int64)
        flat = sequences.reshape(-1, sequences.shape[-1])
        if self.top is None:
            return np.ones(len(flat), dtype=bool).reshape(sequences.shape[:-1])
        order = np.sum(flat >= 0, axis=1)
        out = order <= self.top
        if self.kinds is not None:
            for k in np.unique(order[~out]):
                rows = np.flatnonzero(order == k)
                out[rows] = held(self.kinds, _packed(flat[rows])[:, :k], self.top)
        return out.reshape(sequences.shape[:-1])

    def _count(
        self,
        lit,
        found,
        near=None,
        cannot=None,
        in_line=None,
        moved=None,
        exact=None,
        classed=None,
        as_found=None,
    ):
        """Which waves' terms count, on paths over one edge or over two. ``lit`` and
        ``found`` hold one array (C, 3) for each edge in turn, for its waves (the incident
        wave, off face 0, off face n): whether each wave is lit, and the row of the wave's
        path, or -1 where it was not found (over one edge its specular path,
        :meth:`_specular`; over two the path over the other edge alone that its geometric
        wave continues, :meth:`_alone`). At each edge a wave counts on the lit side of its
        boundary where its path is there, and on the dark side where it is not.
        ``cannot`` holds one array (C, 3) for each edge too: the reflections whose paths
        cannot be, at a solid's face whose plane the side before the edge or the one after
        it lies in or behind (over one edge :meth:`_term_core`'s, over two
        :meth:`_pair_waves`').

        Over one edge, returns (C, 3). Near an end that fades (``near``, C) every wave
        counts, but for the reflections ``cannot``, which count by the rule above only;
        and on the rows ``in_line`` of ways with edges in a row (:meth:`_in_line`) the
        waves ``moved`` count too: those lit after the turns in :meth:`_term_core` that
        were not on the lit side of their boundaries before. Without ``near`` (and
        ``cannot``) no path is near an end that fades, and without ``in_line`` (and
        ``moved``) none is on such a way.

        Over two edges, returns (C, 3, 3): the term of wave i at the first edge and wave
        j at the second counts where both waves do, but not where both are lit on the
        paths ``exact`` (C,) (:meth:`_pair_waves`).

        With edge_paths, ``classed`` holds one array (C, 3) for each edge, whether the
        path of each wave there (as ``found`` names them) is in the model class: one the
        early stage would follow, found or not (:meth:`_classed`), or over one edge with
        its planes of an order the early stage follows (:meth:`_within_top`). A wave
        counts where it is, on both sides of its boundary, and on neither where it is
        not: the path over the edges and the path without the edge are there on the same
        sides, and the term's jump on its boundary is the path's. Only the side exactly
        on the boundary follows whether the path is there (``lit``). The reflections
        ``cannot``, at each edge, count by the rule above where their paths are in the
        class, which has a path that cannot be by its order alone, and on neither side
        where they are not: as the reflections off the same face count just in front of
        its plane, where a path with more reflections than the early stage follows is
        not in the class either. Over one edge the rows ``as_found`` (C,: on ways with
        edges in a row, and at a corner, where the side comes from the path found through
        it) count by the rules above."""
        if self.edge_paths and classed is None:
            raise ValueError("with edge_paths the terms count by their paths' class (classed)")
        each = [wave == (row >= 0) for wave, row in zip(lit, found, strict=True)]
        if len(each) == 1:
            # Near an end that fades, each wave's term counts whether its path is found or
            # not: it fades out past the end, and the end's own edge takes the path round it
            # (end_fades), on the dark side where the path round the end is found and on the
            # lit side where its reflection point leaves the face past the end, or lies on
            # another face in the face's plane, or past another edge of the face: there the
            # edge fade has the path, found or just missed, and leaves this edge's term of
            # it to this one, which fades. Not a reflection off a face of a solid whose
            # plane the source side or the listener side lies in or behind, within the
            # tolerance, which has no path of its own in the early stage (it follows
            # reflections off the planes an end lies in front of only) nor in the edge fade:
            # in the plane the end is its own image, and the reflection runs along the
            # incident wave's way (on a rigid wall's face the wave has twice the pressure,
            # which the early stage leaves out). Counted, its term at the wall's end would
            # take the incident wave off the paths a second time (with the listener on a
            # wall 3 m past its end and the source 7 m before it, 10 um off its plane: 14 to
            # 23 dB). Both sides alike, as the paths are the same either way, whichever end
            # is in the plane (``cannot``, _term_core). (A screen's faces along a way
            # through edges in a row are the incident wave's, _in_line.)
            counted = each[0] if near is None else each[0] | (near[:, None] & ~cannot[0])
            if in_line is not None:
                counted[in_line] |= moved
            if classed is None:
                return counted
            # With edge_paths, by the path's class; the reflections that cannot be by the
            # side their paths were found on where the class has them, and the rows that
            # count by that side by it alone.
            out = classed[0]
            if cannot is not None:
                out = np.where(cannot[0], counted & out, out)
            if as_found is not None:
                out = np.where(as_found[:, None], counted, out)
            return out
        if classed is None:
            counted = each[0][:, :, None] & each[1][:, None, :]
        else:
            # By the paths' class at each edge, the reflections that cannot be by the side
            # their paths were found on where the class has them.
            sides = classed
            if cannot is not None:
                sides = [
                    np.where(no, side & klass, klass)
                    for side, klass, no in zip(each, classed, cannot, strict=True)
                ]
            counted = sides[0][:, :, None] & sides[1][:, None, :]
        # Where the first edge's wave is lit, the path continues the path over the second
        # edge alone, and its waves at the second edge are one with that path's; and
        # likewise where the second edge's wave is lit. Where both are, both paths over
        # one edge take their terms off the wave they pass on (the source's, also where
        # something else hides the source from the listener), and this path gives back
        # what they take twice. Not with the source exactly in the plane of a face of
        # the first edge that the path leaves along, or the listener in that of a face
        # of the second that it arrives along (whether or not the face reaches the other
        # edge), the incident wave on its boundary there: the paths over one edge count
        # once then (_in_front), and this one is left out.
        return counted & ~(lit[0][:, :, None] & lit[1][:, None, :] & exact[:, None, None])

    def _chain_pieces(
        self,
        clusters,
        rows,
        waves,
        counted,
        kl,
        angle,
        lit,
        distance,
        geometric,
        diffracted,
        keys: dict | None = None,
        names: list | None = None,
    ) -> dict:
        """The pieces, in the bands where the paths add in energy, of the terms ``waves``
        of paths over one edge (C, 3, B, M) or over two (C, 3, 3, B, M) that count,
        ``counted`` (C, 3) or (C, 3, 3) (:meth:`_count`), added to ``clusters``
        (:mod:`~acoustic_spaces.engine.clusters`) as the rows of their paths ``rows``
        (C,), on ways ``distance`` (C,) long. ``kl``, ``angle`` and ``lit`` hold one
        array for each edge in turn: the distance parameters (C, B, M), and the waves'
        angles from their boundaries and whether they are lit (C, 3). At each edge a term
        continues the geometric wave of its wave's boundary by c (:meth:`_continued`) and
        is part of the edge's diffracted wave by s = sqrt(1 - c^2).

        ``geometric`` is the geometric wave each term continues at every edge, per term
        (C, 3) or (C, 3, 3): the planes its path reflects off in turn from the source on
        (..., k; -1 for no plane there), its order, the source's image (..., 3) and
        whether the path carries its faces, as
        :meth:`~acoustic_spaces.engine.clusters.Clusters.geometric` tells the waves
        apart, and whether the wave comes from in front of the faces it reflects off.
        ``diffracted`` holds, for each edge in turn, the diffracted wave of the path over
        that edge alone that a term bent there is part of: the planes on its source side,
        mirroring the source in turn, and those on its listener side, mirroring the
        listener in turn (C, k; -1 for none), as
        :meth:`~acoustic_spaces.engine.clusters.Clusters.diffracted` tells the waves
        apart; over two edges one for each wave at the other edge (C, 3, k), and whether
        that wave comes from in front of its face (C, 3). :meth:`_single_waves` and
        :meth:`_double_waves` give both from what each path is.

        Over one edge a term gives c to its geometric wave and s to the path's diffracted
        wave. Over two edges the term (i, j) gives c1 c2 to its geometric wave, s1 c2 to
        the diffracted wave of the path over the first edge alone on to wave j at the
        second, c1 s2 to that of the path over the second edge alone from wave i at the
        first, and s1 s2 to a wave of the path's own, one for each row.

        Returns the waves the pieces went to: over one edge, ``geometric`` (C, 3), that
        of each term that counts (:data:`_NO_WAVE` for the others), and ``diffracted``
        (C,); over two edges, ``geometric`` (C, 3, 3), ``bent1`` (C, 3), the diffracted
        wave of the path over the first edge alone on to each wave j at the second,
        ``bent2`` (C, 3), that of the path over the second edge alone from each wave i at
        the first, and ``own`` (C,). Given ``keys`` (what this returned for the same
        rows, terms that count and ``clusters``) the pieces go to those waves, and
        ``clusters`` makes no new one. Given ``names`` (C,: the name of each row's path,
        hashable, and the number of its way), the waves of their own are named
        (:meth:`~acoustic_spaces.engine.clusters.Clusters.named`): a path's own wave by
        its path's name, and each piece that is a wave of its own by the piece, its
        path's name and its way's, so that pieces of the same path given elsewhere go to
        the same waves."""
        late = slice(self.coherent, None)
        carried = (waves * counted[..., None, None])[..., late, :]
        kept = [
            self._continued(edge_kl[:, late], edge_angle, edge_lit, late)
            for edge_kl, edge_angle, edge_lit in zip(kl, angle, lit, strict=True)
        ]
        share = [np.sqrt(np.maximum(1.0 - c**2, 0.0)) for c in kept]
        planes, order, image, with_faces, front = geometric

        def keyed(waves_of, ok, piece):
            # A face the wave comes from behind has no geometric wave of its own, nor a
            # path over one edge that reflects off it a diffracted wave: where not
            # ``ok``, each piece is a wave of its own.
            if names is None:
                waves_of[~ok] = clusters.private(int((~ok).sum()))
            else:
                waves_of[~ok] = clusters.named(
                    [(piece, *names[row]) for row in np.flatnonzero(~ok).tolist()]
                )
            return waves_of

        if len(kept) == 1:
            term, wave = np.nonzero(counted)
            if keys is None:
                keys = {"geometric": np.full(counted.shape, _NO_WAVE, dtype=np.int64)}
                keys["geometric"][term, wave] = keyed(
                    clusters.geometric(
                        self._mirror(planes[term, wave]),
                        order[term, wave],
                        image[term, wave],
                        with_faces[term, wave],
                    ),
                    front[term, wave],
                    "geometric",
                )
                source_side, listener_side = diffracted[0]
                keys["diffracted"] = clusters.diffracted(
                    self._mirror(source_side), self._mirror(listener_side)
                )
            clusters.add(
                rows[term],
                keys["geometric"][term, wave],
                kept[0][term, wave] * carried[term, wave],
                distance[term],
            )
            clusters.add(rows, keys["diffracted"], np.sum(share[0] * carried, axis=1), distance)
            return keys
        (c1, c2), (s1, s2) = kept, share
        if keys is None:
            keys = {"geometric": np.empty(counted.shape, dtype=np.int64)}
            for i in range(3):
                for j in range(3):
                    keys["geometric"][:, i, j] = keyed(
                        clusters.geometric(
                            self._mirror(planes[:, i, j]),
                            order[:, i, j],
                            image[:, i, j],
                            with_faces[:, i, j],
                        ),
                        front[:, i, j],
                        ("geometric", i, j),
                    )
            # Bent at the first edge and on past the second (j), or on past the first and
            # bent at the second (i).
            keys["bent1"], keys["bent2"] = (
                np.stack(
                    [
                        keyed(
                            clusters.diffracted(
                                self._mirror(source_side[:, k]), self._mirror(listener_side[:, k])
                            ),
                            from_front[:, k],
                            (bent, k),
                        )
                        for k in range(3)
                    ],
                    axis=1,
                )
                for bent, (source_side, listener_side, from_front) in zip(
                    ("bent1", "bent2"), diffracted, strict=True
                )
            )
            if names is None:
                distinct, path = np.unique(rows, return_inverse=True)
                keys["own"] = clusters.private(len(distinct))[path]
            else:
                keys["own"] = clusters.named([("own", name) for name, _ in names])
        for i in range(3):
            for j in range(3):
                clusters.add(
                    rows,
                    keys["geometric"][:, i, j],
                    c1[:, i] * c2[:, j] * carried[:, i, j],
                    distance,
                )
        # Where the two bent waves are one wave (both from the source to the listener),
        # a term is in it once, by the energy of both its pieces.
        bent1, bent2 = keys["bent1"], keys["bent2"]
        first_part = s1[:, :, None] * c2[:, None, :]  # (C, 3, 3, B, M)
        second_part = c1[:, :, None] * s2[:, None, :]
        for i in range(3):
            for j in range(3):
                same = np.flatnonzero(bent1[:, j] == bent2[:, i])
                if len(same):
                    both = first_part[same, i, j] ** 2 + second_part[same, i, j] ** 2
                    first_part[same, i, j] = np.sqrt(both)
                    second_part[same, i, j] = 0.0
        for j in range(3):
            clusters.add(
                rows, bent1[:, j], np.sum(first_part[:, :, j] * carried[:, :, j], axis=1), distance
            )
        for i in range(3):
            clusters.add(
                rows, bent2[:, i], np.sum(second_part[:, i] * carried[:, i], axis=1), distance
            )
        clusters.add(
            rows,
            keys["own"],
            np.einsum("cibm,cjbm,cijbm->cbm", s1, s2, carried),
            distance,
        )
        return keys

    def _single_waves(self, listener, paths, edge, phi_s, source_side, planes, found, along=None):
        """The waves the terms of paths over one edge continue and are part of
        (``geometric`` and ``diffracted`` for one edge, as :meth:`_chain_pieces` takes
        them), from what each path is: over ``edge`` (C,) from its source side
        ``source_side`` (C, 3), at ``phi_s`` (C,) round the edge, off the planes
        ``planes`` (C, 2, m: those before the edge from the source on and those after it,
        padded with -1), the specular path of each of its waves the row ``found`` (C, 3)
        in ``paths`` at ``listener``, or -1 (:meth:`_specular`).

        A term's geometric wave is that of its wave's specular path: off the planes
        before the edge, the wave's face (none for the incident wave) and the planes
        after it, from the source side's image in the face and those planes; where the
        path was found, the found path's own planes and image, which tell it apart only
        where it carries its faces (:func:`_sequences`). A wave comes from in front of
        its face where the source side lies in front of it. ``along`` (C, 3): the terms
        whose geometric wave is the incident wave's (a face along a way with edges in a
        row, :meth:`_in_line`). The path's diffracted wave is that of the planes before
        the edge, mirroring the source in turn, and those after it, mirroring the
        listener in turn, the last first; with edge_paths a plane the edge stands on is
        written after it (:meth:`_standing_after`)."""
        model, edges = self.model, self.edges
        count, _, m = planes.shape
        before, after = planes[:, 0], planes[:, 1]
        source_planes, listener_planes = before, after
        if self.edge_paths:
            source_planes, listener_planes = self._standing_after(edge, before, after)
        width = max(3, 2 * m + 1)
        sequences = np.full((count, 3, width), -1, dtype=np.int64)
        sequences[:, :, : 2 * m + 1] = _wave_sequences(edges, edge, planes)
        image = np.empty((count, 3, 3))
        for column in range(3):
            face = np.full((count, 1), -1, dtype=np.int64)
            if column:
                face[:, 0] = edges.plane[edge, column - 1]
            image[:, column] = _mirrored(model, source_side, np.hstack([face, after]))
        order = np.sum(sequences >= 0, axis=2)
        with_faces = np.ones((count, 3), dtype=bool)
        hit = found >= 0
        image[hit] = _image_sources(listener, paths)[found[hit]]
        rows_found, at = np.unique(found[hit], return_inverse=True)
        sequence, carries = _sequences(model, paths, rows_found, width)
        sequences[hit], with_faces[hit] = sequence[at.reshape(-1)], carries[at.reshape(-1)]
        front = _in_front_of_faces(edges.wedge[edge], phi_s)
        if along is not None:
            wave = (np.arange(count)[:, None], np.where(along, 0, np.arange(3)))
            sequences, order, image, with_faces = (
                values[wave] for values in (sequences, order, image, with_faces)
            )
        diffracted = (_packed(source_planes), _backwards(listener_planes))
        return (sequences, order, image, with_faces, front), diffracted

    def _standing_after(self, edge, before, after) -> tuple[np.ndarray, np.ndarray]:
        """The planes of paths over ``edge`` (C,) before it, ``before`` (C, m: from the
        source on, -1 for none), and after it, ``after`` (C, k: from the edge on), with
        each plane some edge stands on (:attr:`standing`) that comes next to the edge
        before it (past planes perpendicular to it, as the early stage swaps them)
        written next to it after it, for the path's diffracted wave. Returns the planes
        before (C, m) and after (C, m + k), each run first and -1 after it.

        A plane an edge stands on closes an end of it, where the edge goes on as its
        image (Edges.closed). Past that end the path over the edge's image, off that
        plane just before it, is the path over the edge off the plane just after it,
        mirrored in the plane: the two touch the end at one point, and are one wave from
        one image of the source to one image of the listener (the source's image without
        the plane, the listener's with it). The paths over every other edge off that
        plane are written alike: the waves whose paths over an edge run from the same
        images are one wave whatever the edge (Clusters.diffracted), and with the plane
        after the edge whichever way round the path is taken, the paths in each wave are
        the same both ways round. Leaving a plane out may bring another such plane next
        to the edge (the one at its other end): that one is written before it.

        Its reach: whether a plane's paths are written so depends on whether any edge of
        the model stands on it, not on how far that edge is from the path."""
        model = self.model
        before = _packed(np.asarray(before, dtype=np.int64))
        after = np.asarray(after, dtype=np.int64)
        moved = []
        while True:
            stands = (before >= 0) & self.standing[np.maximum(before, 0)]
            rows = np.flatnonzero(stands.any(axis=1))
            if len(rows):
                stands[rows] &= _next_to(model, before[rows], True)
                rows = rows[stands[rows].any(axis=1)]
            if not len(rows):
                break
            # The one nearest the edge.
            last = stands.shape[1] - 1 - np.argmax(stands[rows, ::-1], axis=1)
            taken = np.full(len(before), -1, dtype=np.int64)
            taken[rows] = before[rows, last]
            before[rows, last] = -1
            before = _packed(before)
            moved.append(taken)
        # The last one written after the edge comes first; m columns, -1 where none.
        written = np.full((len(before), before.shape[1]), -1, dtype=np.int64)
        for column, planes in enumerate(moved[::-1]):
            written[:, column] = planes
        return before, _packed(np.hstack([written, after]))

    def _double_waves(self, e1, e2, phi_s1, phi_12, planes=None):
        """The waves the terms of paths over two edges continue and are part of
        (``geometric`` and ``diffracted`` for two edges, as :meth:`_chain_pieces` takes
        them), from what each path is: over ``e1`` and then ``e2`` (C,), with the source
        side at ``phi_s1`` (C,) round the first edge and the first edge's point at
        ``phi_12`` (C,) round the second, off the planes ``planes`` (C, 3, m: those
        before the first edge from the source on, those between the edges and those
        after the second, padded with -1; None for none).

        The geometric wave of the term (i, j) is the specular path off the planes before
        the first edge, the first edge's face of wave i, the planes between, the second
        edge's face of wave j and the planes after it (no face for an incident wave), from
        the source's image in them; its waves come from in front of their faces where the
        source side lies in front of the face at the first edge and the first edge's
        point in front of the face at the second. Bent at the first edge, a term is part
        of the diffracted wave of the path over that edge alone from the source side on
        to the second edge's wave j (off the planes between, that wave's face and the
        planes after, mirroring the listener the last first); bent at the second, of the
        path over the second edge alone from the first edge's wave i (off the planes
        before, that wave's face and the planes between, mirroring the source in turn)
        to the listener side. With edge_paths a plane the edge a term is bent at stands
        on is written after that edge (:meth:`_standing_after`)."""
        model, edges = self.model, self.edges
        count = len(e1)
        if planes is None:
            planes = np.full((count, 3, 1), -1, dtype=np.int64)
        before, between, after = planes[:, 0], planes[:, 1], planes[:, 2]
        none = np.full((count, 1), -1, dtype=np.int64)
        face1 = (none, edges.plane[e1, :1], edges.plane[e1, 1:])
        face2 = (none, edges.plane[e2, :1], edges.plane[e2, 1:])
        source = np.broadcast_to(self.source, (count, 3))
        sequences = np.empty((count, 3, 3, 3 * planes.shape[2] + 2), dtype=np.int64)
        image = np.empty((count, 3, 3, 3))
        for i in range(3):
            for j in range(3):
                sequence = _packed(np.hstack([before, face1[i], between, face2[j], after]))
                sequences[:, i, j], image[:, i, j] = sequence, _mirrored(model, source, sequence)
        front1 = _in_front_of_faces(edges.wedge[e1], phi_s1)
        front2 = _in_front_of_faces(edges.wedge[e2], phi_12)
        geometric = (
            sequences,
            np.sum(sequences >= 0, axis=3),
            image,
            np.ones((count, 3, 3), dtype=bool),
            front1[:, :, None] & front2[:, None, :],
        )
        source_planes, between_planes = before, between
        if self.edge_paths:
            source_planes, between_planes = self._standing_after(e1, before, between)
        bent1 = (
            np.repeat(_packed(source_planes)[:, None], 3, axis=1),
            np.stack(
                [_backwards(np.hstack([between_planes, face, after])) for face in face2], axis=1
            ),
            front2,
        )
        sides = [(np.hstack([before, face, between]), after) for face in face1]
        if self.edge_paths:
            sides = [self._standing_after(e2, *planes_of) for planes_of in sides]
        bent2 = (
            np.stack([_packed(source_side) for source_side, _ in sides], axis=1),
            np.stack([_backwards(listener_side) for _, listener_side in sides], axis=1),
            front1,
        )
        return geometric, (bent1, bent2)

    def _chain_record(
        self,
        chain_edges,
        planes,
        points,
        reflected,
        faces,
        length,
        waves,
        counted,
        keys: dict | None,
        chain=None,
    ) -> dict:
        """What :attr:`chains` keeps of the paths over edges this evaluated (C, or their
        ways): each over the edges ``chain_edges`` (C, n) in turn, touching them at
        ``points`` (C, n, 3), off the planes ``planes`` (C, n + 1, m: before the first
        edge from the source on, between each two, after the last; padded with -1), at
        ``reflected`` (C, n + 1, m, 3) on ``faces`` (C, n + 1, m; -1 for none), ``length``
        (C,) long, with its terms ``waves`` (C, 3, B, M or C, 3, 3, B, M) and which of
        them count, ``counted``, and the waves their pieces went to, ``keys``
        (:meth:`_chain_pieces`; None without bands where the paths add in energy). The
        record has these, the path's ``key`` (:func:`~acoustic_spaces.engine.edge_paths.chain_keys`:
        its edges, planes, face_plane, type tau and ok), ``exists`` (C,), whether it is
        there (every path this evaluates is), and ``chain`` (C,), the path of each way
        (none but its own, without ``chain``)."""
        count = len(length)
        return {
            "key": chain_keys(self.model, self.edges, chain_edges, planes),
            "planes": planes,
            "points": points,
            "reflected": reflected,
            "faces": faces,
            "exists": np.ones(count, dtype=bool),
            "length": length,
            "waves": waves,
            "counted": counted,
            "keys": keys,
            "chain": np.arange(count) if chain is None else chain,
        }

    def _double(
        self,
        listener,
        max_delay_s: float,
        single: dict | None,
        clusters,
        start: int,
        left_out=None,
        chains: dict | None = None,
        specular: EarlyReflections | None = None,
    ):
        """The direct sound over two edges in turn (see the module notes), as
        :meth:`_single` gives the paths over one edge, with its pieces as rows from
        ``start``. ``left_out`` are the paths over one edge :meth:`_in_front` left out.
        Here: the pairs of edges, the first seen from the source and the second from the
        listener; :meth:`_pair_geometry` finds the paths over them and :meth:`_pair_waves`
        their waves, given the paths over one edge that each geometric wave continues
        (:meth:`_alone`) and the source's directivity and the air; then which terms
        count (:meth:`_count`), and their pieces (:meth:`_chain_pieces`, to the waves
        :meth:`_double_waves` gives). With ``chains`` (a dict), the record of the paths'
        ways (:meth:`_chain_record`) goes there as "double".

        With edge_paths, as the edge fade's paths over two edges are (EdgeFade._doubles):
        the paths over one edge alone that the geometric waves continue are the edge
        fade's (EdgeFade._continued_singles, with its paths over one edge at
        ``listener``, ``specular`` the specular paths there, EdgeFade._singles_at); the
        source's amplitude is :meth:`_radiated`'s; and each term carries what the sizes
        of the faces it reflects off leave of it (:meth:`_pair_sizes`)."""
        edges = self.edges
        tolerance = _TOLERANCE * self.size
        edge_s, side_s, _, rho_s, phi_s = self._source_side
        direct = self.source_planes[side_s] < 0
        seen = np.zeros(len(edges), dtype=bool)
        seen[edge_s[direct]] = True
        rho_from, phi_from = np.zeros(len(edges)), np.zeros(len(edges))
        rho_from[edge_s[direct]] = rho_s[direct]
        phi_from[edge_s[direct]] = phi_s[direct]
        _, rho_to, phi_to, inside = edges.frame(
            np.arange(len(edges)), np.broadcast_to(listener, (len(edges), 3))
        )
        heard = inside & (rho_to > tolerance)
        pairs = self._edge_pairs()
        pairs = pairs[seen[pairs[:, 0]] & heard[pairs[:, 1]]]
        if len(pairs) == 0:
            return None
        geometry = self._pair_geometry(pairs[:, 0], pairs[:, 1], self.source, listener, max_delay_s)
        if geometry is None:
            return None

        fade = self.edge_fade
        if self.edge_paths and fade is None:
            raise ValueError(
                "with edge_paths the paths over two edges continue the edge fade's paths "
                "over one edge: make an EdgeFade for this edge diffraction"
            )

        def alone(rows, e1, e2, phi_s1, phi_12, leave, graze):
            if self.edge_paths:
                # Those of the edge diffraction's kinds that it tried from its record,
                # the others from the edge fade's own paths over one edge.
                over_one = fade._singles_at(listener, specular, max_delay_s)
                none = np.full((len(rows), 3, 1), -1, dtype=np.int64)
                return fade._continued_singles(over_one, none, e1, e2, phi_s1, phi_12, leave, graze)
            # The path over the other edge alone that each geometric wave continues, and
            # the paths over one edge the rays found, also those left out as behind a face
            # (_in_front): with the source and the listener swapped, the path left out is
            # the one over the edge at the face's other end, and the rays find the same.
            has1, has2 = self._alone(single, e1, e2, phi_s1, phi_12, leave, graze)
            seen1, seen2 = has1, has2
            if left_out is not None:
                keys = ("edge", "kind", "plane", "t_k")
                over_one = left_out
                if single is not None:
                    over_one = {
                        key: np.concatenate([single["c"][key], left_out[key]]) for key in keys
                    }
                seen1, seen2 = self._alone({"c": over_one}, e1, e2, phi_s1, phi_12, leave, graze)
            return has1, has2, seen1, seen2

        def radiated(rows, p1, r0, distance):
            if self.edge_paths:
                return self._radiated(p1, r0, distance)
            # The source's directivity towards the first edge, and the air on the whole way.
            departure = (p1 - self.source) / r0[:, None]
            weight = source_weights(
                self.directivity, self.orientation, departure, len(self.air), distances=r0
            )
            return np.sqrt(weight * np.exp(-np.outer(distance, self.air)) / (4.0 * np.pi))

        e1, e2 = geometry["e1"], geometry["e2"]
        pair = self._pair_waves(
            geometry,
            self.source,
            listener,
            rho_from[e1],
            phi_from[e1],
            rho_to[e2],
            phi_to[e2],
            alone,
            radiated,
        )
        if pair is None:
            return None
        e1, e2, ways, distance = pair["e1"], pair["e2"], pair["ways"], pair["distance"]
        has1, has2, lit1, lit2 = pair["has1"], pair["has2"], pair["lit1"], pair["lit2"]
        first, second, common, exact = pair["first"], pair["second"], pair["common"], pair["exact"]
        out_e1, out_p1, out_p2, out_distance = (
            pair[key] for key in ("out_e1", "out_p1", "out_p2", "out_distance")
        )
        paths = len(out_e1)
        waves = first[:, :, None] * second[:, None, :] * common[:, None, None]  # (C, 3, 3, B, M)
        classed = None
        if self.edge_paths:
            # What the sizes of the faces of the edges each term reflects off leave of it.
            rows = pair["rows"]
            p1, p2 = geometry["p1"][rows], geometry["p2"][rows]
            no_faces = np.full((len(e1), 3, 1), -1, dtype=np.int64)
            sizes = self._pair_sizes(e1, e2, p1, p2, no_faces, np.zeros((len(e1), 3, 1, 3)))
            waves = waves * sizes[:, :, :, :, None]
            # The paths over one edge alone that the geometric waves continue: without
            # planes, or off the wave's face; those that cannot be count by the side they
            # are found on too (_count).
            none = np.full((len(e1), 0), -1, dtype=np.int64)
            classed = (self._within_top(e1, none), self._within_top(e2, none))
        cannot = (pair["cannot1"], pair["cannot2"])
        carried = self._count(
            (lit1, lit2), (has1, has2), cannot=cannot, exact=exact, classed=classed
        )
        # In the coherent bands all the waves the path carries add in pressure, and add
        # to the paths over one edge in the impulse response.
        pressure = np.zeros((paths, *self.wavenumber.shape), dtype=complex)
        np.add.at(pressure, ways, (waves * carried[..., None, None]).sum(axis=(1, 2)))
        energy = np.zeros((paths, self.wavenumber.shape[0]))
        energy[:, : self.coherent] = np.mean(np.abs(pressure[:, : self.coherent]) ** 2, axis=2)
        keys = None
        if clusters is not None:
            # In the others each term (i, j) continues the geometric wave i at the first
            # edge or is part of its diffracted wave, and likewise at the second: four
            # pieces, as one edge's two (_chain_pieces).
            geometric, diffracted = self._double_waves(e1, e2, pair["phi_s1"], pair["phi_12"])
            names = None
            if self.edge_paths:
                # Named by the path's key, as the edge fade's closure takes them.
                no_planes = np.full((len(e1), 3, 1), -1, dtype=np.int64)
                names = way_names(
                    chain_keys(self.model, edges, np.column_stack([e1, e2]), no_planes), ways
                )
            keys = self._chain_pieces(
                clusters,
                start + ways,  # a path's two ways along a screen in its row
                waves,
                carried,
                (pair["kl1"], pair["kl2"]),
                (pair["angle1"], pair["angle2"]),
                (lit1, lit2),
                distance,
                geometric,
                diffracted,
                names=names,
            )
        if chains is not None:
            count = len(e1)
            rows = pair["rows"]
            chains["double"] = self._chain_record(
                np.column_stack([e1, e2]),
                np.full((count, 3, 1), -1, dtype=np.int64),
                np.stack([geometry["p1"][rows], geometry["p2"][rows]], axis=1),
                np.zeros((count, 3, 1, 3)),
                np.full((count, 3, 1), -1, dtype=np.int64),
                distance,
                waves,
                carried,
                keys,
                ways,
            )
        return {
            "energy": energy,
            "spectrum": self._spectrum(pressure, out_distance),
            "distance": out_distance,
            "order": np.zeros(paths, dtype=np.int64),
            "edge": out_e1,
            "last": out_p2,
            "corners": lambda i: [out_p1[i], out_p2[i]],
            "faces": lambda i: np.zeros(0, dtype=np.int64),
            "cosines": lambda i: np.zeros(0),
        }

    def _pair_geometry(
        self,
        e1,
        e2,
        source,
        listener,
        max_delay_s: float,
        planes=None,
        through=None,
        past=None,
        cull: bool = False,
    ) -> dict | None:
        """The shortest paths from ``source`` over the edges ``e1`` and then ``e2`` (C,) to
        ``listener`` (:func:`_shortest`; with ``edge_paths`` each row solved for
        separately, so that it does not depend on the other rows, and also by
        :func:`_shortest_by_bisection` where that finds none): the edges' directions ``d1``
        and ``d2``, where the paths touch their lines (``t1`` and ``t2`` along them, at
        ``p1`` and ``p2``; within the tolerance of an end, at the end; ``t_line1`` and
        ``t_line2`` before that), their legs ``r0``, ``r1`` and ``r2``, the second edge's
        point round the first (``rho_21``,
        ``phi_21``) and the first's round the second (``rho_12``, ``phi_12``), and ``ok``,
        whether each path is there by ``max_delay_s``: on each edge (with ``edge_paths``,
        or on its line past an end where paths over two edges go on, ``past1`` and
        ``past2`` (C, 2, :meth:`_goes_past`), within the reach of their fade, ``reach1``
        and ``reach2``, all four given only then), each edge in
        the open side of the other, not along a screen's plane on to an edge whose faces
        are not in it, and unobstructed. Without ``planes``, None where no path is left
        before a test of its legs.

        ``planes`` (C, 3, m), or None for none, are the planes each path reflects off
        before the first edge, between the edges and after the second, each run in the
        order the path meets them, padded with -1 (as :meth:`_chain_clear` takes them).
        A path then goes from the source's image in the planes before the first edge,
        ``source_side``, to the listener's image in those after the second,
        ``listener_side`` (C, 3), and is found unfolded: the second edge's line and the
        listener side mirrored back through the planes between, from the last, and the
        shortest path over the first edge and that line; where it touches that line, at
        ``t2``, it touches the second edge at ``t2`` too. Its legs are the unfolded ones.
        Each edge's angles are taken in its own frame: the second edge's point as the
        first sees it, mirrored back through the planes between (``p21``, on the line
        along ``d21`` there), and the first's as the second sees it, mirrored on through
        them (``p12``). Its legs, and each reflection on a face of its plane, are tested
        by :meth:`_chain_clear`, which gives the points the path reflects at,
        ``reflected`` (C, 3, m, 3), and their faces, ``faces`` (C, 3, m), -1 where none;
        ``between`` are the planes between the edges (C, m). Without planes the source
        side and the listener side are ``source`` and ``listener``, ``p21`` is ``p2``,
        ``p12`` is ``p1``, ``d21`` is ``d2``, and ``reflected``, ``faces`` and ``between``
        are None.

        With ``planes``, ``through`` and ``past`` (C rows each) are as
        :meth:`_chain_clear` takes them. With ``edge_paths``, ``found`` is ``ok`` before
        the legs are tested; with ``cull`` too, the paths :meth:`_pair_reachable` rules
        out are not sought: they are not found, and their other values are those of a
        path touching both lines at their starts.

        :meth:`_pair_ways` finds the paths, and :meth:`_pair_legs` tests their legs."""
        geometry = self._pair_ways(e1, e2, source, listener, max_delay_s, planes, cull)
        if not self._pair_legs(geometry, source, listener, planes, through, past):
            return None
        return geometry

    def _pair_ways(
        self, e1, e2, source, listener, max_delay_s: float, planes=None, cull: bool = False
    ) -> dict:
        """The paths of :meth:`_pair_geometry` before their legs are tested: ``ok`` before
        that (``found`` the same, with ``edge_paths``), ``reflected`` and ``faces`` None.
        With ``edge_paths`` each row's values are its own, whatever rows are taken with
        it, and its legs' too (:meth:`_pair_legs`)."""
        model, edges = self.model, self.edges
        tolerance = _TOLERANCE * self.size
        d1, d2 = edges.direction[e1], edges.direction[e2]
        start2, d21, between = edges.start[e2], d2, None
        source_side, listener_side, far = source, listener, listener
        if planes is not None:
            planes = np.asarray(planes, dtype=np.int64)
            count = len(e1)
            source_side = _mirrored(model, np.broadcast_to(source, (count, 3)), planes[:, 0])
            listener_side = _mirrored(
                model, np.broadcast_to(listener, (count, 3)), planes[:, 2], back=True
            )
            between = planes[:, 1]
            start2 = _mirrored(model, start2, between, back=True)
            d21 = _turned(model, d2, between, back=True)
            far = _mirrored(model, listener_side, between, back=True)
        lengths = edges.length[e1], edges.length[e2]
        sought = None  # the rows sought, None for all
        past_ends = None  # (past1, past2) where worked out before the paths are sought
        if cull and self.edge_paths:
            d12 = d1 if planes is None else _turned(model, d1, between)
            past_ends = self._goes_past(e1, d21), self._goes_past(e2, d12)
            sought = np.flatnonzero(
                self._pair_reachable(
                    e1, e2, source_side, far, start2, d21, between, max_delay_s, past_ends
                )
            )
        if sought is None or len(sought) == len(e1):
            sought = None
            t_line1, t_line2, ok = _shortest(
                edges.start[e1],
                d1,
                start2,
                d21,
                source_side,
                far,
                tolerance=tolerance,
                lengths=lengths,
                separately=self.edge_paths,
            )
        else:
            # Each row is solved for on its own (separately): those sought come out as
            # they would with the others.
            count = len(e1)
            t_line1, t_line2 = np.zeros(count), np.zeros(count)
            ok = np.zeros(count, dtype=bool)
            if len(sought):
                t_line1[sought], t_line2[sought], ok[sought] = _shortest(
                    *(
                        np.broadcast_to(value, (count, 3))[sought]
                        for value in (edges.start[e1], d1, start2, d21, source_side, far)
                    ),
                    tolerance=tolerance,
                    lengths=tuple(length[sought] for length in lengths),
                    separately=True,
                )
        if self.edge_paths:
            # Newton's method can stop where the two lines meet, short of the shortest
            # path, whose length has a kink there: the paths it does not find are sought
            # again by bisection (_shortest_by_bisection).
            again = np.flatnonzero(~ok) if sought is None else sought[~ok[sought]]
            if len(again):
                count = len(e1)
                t_a, t_b, found = _shortest_by_bisection(
                    *(
                        np.broadcast_to(value, (count, 3))[again]
                        for value in (edges.start[e1], d1, start2, d21, source_side, far)
                    ),
                    tolerance=tolerance,
                    lengths=tuple(length[again] for length in lengths),
                )
                rows = again[found]
                t_line1[rows], t_line2[rows], ok[rows] = t_a[found], t_b[found], True
        # A path that touches the line of an edge within the tolerance of an end touches
        # the end, as a path over one edge does (_combos).
        t1 = np.where(np.abs(t_line1) <= tolerance, 0.0, t_line1)
        t1 = np.where(np.abs(t1 - edges.length[e1]) <= tolerance, edges.length[e1], t1)
        t2 = np.where(np.abs(t_line2) <= tolerance, 0.0, t_line2)
        t2 = np.where(np.abs(t2 - edges.length[e2]) <= tolerance, edges.length[e2], t2)
        if not self.edge_paths:
            ok &= (t1 >= 0.0) & (t1 <= edges.length[e1]) & (t2 >= 0.0) & (t2 <= edges.length[e2])
        p1 = edges.start[e1] + t1[:, None] * d1
        p2 = edges.start[e2] + t2[:, None] * d2
        p21, p12 = p2, p1
        if planes is not None:
            p21 = start2 + t2[:, None] * d21
            p12 = _mirrored(model, p1, between)
        r0 = np.linalg.norm(p1 - source_side, axis=1)
        r1 = np.linalg.norm(p21 - p1, axis=1)
        r2 = np.linalg.norm(listener_side - p2, axis=1)
        ok &= (r1 > tolerance) & ((r0 + r1 + r2) / self.speed_of_sound <= max_delay_s)
        # Each edge lies in the open side of the other, where the path touches it.
        _, rho_21, phi_21, in_21 = edges.frame(e1, p21)
        _, rho_12, phi_12, in_12 = edges.frame(e2, p12)
        ok &= in_21 & (rho_21 > tolerance) & in_12 & (rho_12 > tolerance)
        if self.edge_paths:
            # The path touches each edge, or its line past an end where paths over two
            # edges go on (_goes_past) within the reach of their fade (_fade_reach), as a
            # path over one edge does (_reach); its share of the path fades out there
            # (_pair_waves). The reach at each edge is that of the path over the edge
            # alone that the path over both continues where the other edge's wave is on
            # its boundary: from the source side to the second edge's point, or from the
            # first edge's point to the listener side, straight on.
            _, rho_s1 = edges.distances(e1, np.broadcast_to(source_side, p1.shape))
            sin1 = rho_s1 / np.maximum(r0, 1e-300)
            sin2 = rho_12 / np.maximum(r1, 1e-300)
            reach1 = _fade_reach(r0, r1 + r2, sin1, self.k_min)
            reach2 = _fade_reach(r0 + r1, r2, sin2, self.k_min)
            if past_ends is None:
                d12 = d1 if planes is None else _turned(model, d1, between)
                past_ends = self._goes_past(e1, d21), self._goes_past(e2, d12)
            past1, past2 = past_ends
            # (Not ``past``: that is the argument passed on to _chain_clear.)
            for t, e, reach, goes_on in ((t1, e1, reach1, past1), (t2, e2, reach2, past2)):
                length = edges.length[e]
                ok &= (
                    ((t >= 0.0) & (t <= length))
                    | (goes_on[:, 0] & (t < 0.0) & (t >= -reach))
                    | (goes_on[:, 1] & (t > length) & (t <= length + reach))
                )
        # Along the plane of a screen (an edge open over 2 pi, its two faces in one plane)
        # the edge's wave on one face is the negative of that on the other. Where the path
        # runs in that plane on to an edge whose faces are not in it (past the screen's
        # far end), or comes along it to a screen from such an edge, the waves along the
        # two faces reach the other edge alike and cancel: no such path.
        on_1 = _on_faces(phi_21, rho_21, edges.wedge[e1], tolerance).any(axis=1)
        on_2 = _on_faces(phi_12, rho_12, edges.wedge[e2], tolerance).any(axis=1)
        screen_1 = np.isclose(edges.wedge[e1], 2.0) & on_1
        screen_2 = np.isclose(edges.wedge[e2], 2.0) & on_2
        ok &= ~(screen_1 & ~on_2) & ~(screen_2 & ~on_1)
        geometry = {
            "e1": e1,
            "e2": e2,
            "d1": d1,
            "d2": d2,
            "t1": t1,
            "t2": t2,
            "t_line1": t_line1,
            "t_line2": t_line2,
            "p1": p1,
            "p2": p2,
            "r0": r0,
            "r1": r1,
            "r2": r2,
            "rho_21": rho_21,
            "phi_21": phi_21,
            "rho_12": rho_12,
            "phi_12": phi_12,
            "ok": ok,
            "source_side": source_side,
            "listener_side": listener_side,
            "p21": p21,
            "p12": p12,
            "d21": d21,
            "between": between,
            "reflected": None,
            "faces": None,
        }
        if self.edge_paths:
            found = ok.copy()
            geometry.update(reach1=reach1, reach2=reach2, past1=past1, past2=past2, found=found)
        if _CHECK_CULLS and sought is not None:
            every = self._pair_ways(e1, e2, source, listener, max_delay_s, planes)
            culled = np.ones(len(e1), dtype=bool)
            culled[sought] = False
            assert not every["found"][culled].any(), "a path culled is found"
            for name, value in geometry.items():
                if value is not None and np.ndim(value) and len(value) == len(e1):
                    assert np.array_equal(
                        np.asarray(value)[sought], np.asarray(every[name])[sought], equal_nan=True
                    ), f"{name} of a path sought changes with the paths culled"
        return geometry

    def _pair_legs(self, geometry, source, listener, planes=None, through=None, past=None) -> bool:
        """Tests the legs of the paths ``geometry`` (from :meth:`_pair_ways`, off
        ``planes``; ``through`` and ``past`` as :meth:`_pair_geometry` takes them): its
        ``ok`` in place, and with planes its ``reflected`` and ``faces``. False where,
        without planes, no path is left before a leg is tested."""
        model, tolerance = self.model, _TOLERANCE * self.size
        e1, e2, t1, t2, p1, p2 = (geometry[key] for key in ("e1", "e2", "t1", "t2", "p1", "p2"))
        ok = geometry["ok"]
        if planes is None:
            # Unobstructed, with rays from just off each edge, as for one edge.
            starts = [self._ray_starts(e, t, p)[0] for p, t, e in ((p1, t1, e1), (p2, t2, e2))]
            ends = np.broadcast_to(source, p1.shape), np.broadcast_to(listener, p2.shape)
            beside = self.holding[e1], self.holding[e2]
            for leg, (a, b, holding) in enumerate(
                (
                    (starts[0], ends[0], beside[0]),
                    (starts[0], starts[1], np.hstack(beside)),
                    (starts[1], ends[1], beside[1]),
                )
            ):
                rows = np.flatnonzero(ok)
                if len(rows) == 0:
                    return False
                if leg == 1:
                    ok[rows] = _clear_along(model, a[rows], b[rows], tolerance, holding[rows])
                else:
                    ok[rows] = _clear(model, a[rows], b[rows], beside=holding[rows])
        else:
            # Unobstructed and reflecting off a face of each plane in turn, by the tests
            # of a path over one edge (_chain_clear).
            rows = np.flatnonzero(ok)
            count, width = len(e1), planes.shape[2]
            points = np.stack(
                [
                    np.broadcast_to(source, (count, 3))[rows],
                    p1[rows],
                    p2[rows],
                    np.broadcast_to(listener, (count, 3))[rows],
                ],
                axis=1,
            )
            reflected = np.zeros((count, 3, width, 3))
            faces = np.full((count, 3, width), -1, dtype=np.int64)
            if len(rows):
                ok[rows], reflected[rows], faces[rows] = self._chain_clear(
                    points,
                    planes[rows],
                    np.column_stack([e1, e2])[rows],
                    np.column_stack([t1, t2])[rows],
                    None if through is None else tuple(part[rows] for part in through),
                    None
                    if past is None
                    else (
                        past[0][rows],
                        past[1][rows],
                        functools.partial(_kept_from, past[2], rows),
                    ),
                )
            geometry["reflected"], geometry["faces"] = reflected, faces
        return True

    def _pair_reachable(
        self, e1, e2, source_side, far, start2, d21, between, max_delay_s: float, past_ends
    ) -> np.ndarray:
        """(C,) whether :meth:`_pair_geometry` (with ``edge_paths``) may find the path over
        the edges ``e1`` and then ``e2`` (C,) as it seeks it: from ``source_side`` over
        the first edge's line and the second's, unfolded to ``start2`` + t ``d21``
        (through the planes ``between`` (C, m), or None for none), to ``far`` (C, 3
        each), by ``max_delay_s``, the paths going on past the ends of each edge where
        ``past_ends`` (two (C, 2), :meth:`_goes_past`) has it: where neither its spans
        (:meth:`_pair_spans`) nor the open sides (:meth:`_pair_open`) rule it out. None
        of those it rules out is found."""
        spans = self._pair_spans(e1, e2, source_side, far, start2, d21, max_delay_s, past_ends)
        return self._pair_open(e1, e2, start2, d21, between, spans)

    def _pair_spans(
        self, e1, e2, source_side, far, start2, d21, max_delay_s: float, past_ends
    ) -> tuple:
        """(low1, high1, low2, high2) (C,): the spans of the first edge's line and of the
        second's (as t along them) that hold where every path over the edges ``e1`` and
        then ``e2`` (C,) that :meth:`_pair_geometry` (with ``edge_paths``) finds touches
        them, before its points are moved to an end within the tolerance of it (the
        lines, ``source_side``, ``far``, ``max_delay_s`` and ``past_ends`` as
        :meth:`_pair_reachable` takes them); a span with low over high where none is:

        A path found is no longer than L = c ``max_delay_s`` (to round-off) and stops
        where both slopes of its length are under 1e-8 (:func:`_shortest`,
        :func:`_shortest_by_bisection`). On the first line, at t1, the slope is (t1 -
        tS) / r0 + (t1 - tQ) / r1, tS and tQ where the source side and the path's point
        Q on the second line stand along the first line; were t1 more than delta past
        both, the slope would be over 2 delta / L in size, so t1 lies between tS and
        tQ to within delta = 1e-8 L. Alike, t2 lies between where the path's point on
        the first line and the far point stand along the second line. And t1 lies on its
        edge, within the tolerance of its ends, or past an end where paths over two
        edges go on (:meth:`_goes_past`) within the reach of their fade, which is at
        most FADE_REACH sqrt(pi L / (4 k_min)) / _FADE_MIN_SINE (:func:`_fade_reach`, r
        r' / (r + r') <= (r + r') / 4 <= L / 4); alike t2.

        From those spans of the two lines, each is narrowed in turn to where its point
        can stand: between the source side's (the far point's, on the second line) and
        the other span's points, to within delta, twice over."""
        edges = self.edges
        count = len(e1)
        tolerance = _TOLERANCE * self.size
        start1, d1 = edges.start[e1], edges.direction[e1]
        source_side, far, start2, d21 = (
            np.broadcast_to(value, (count, 3)) for value in (source_side, far, start2, d21)
        )
        longest = self.speed_of_sound * max_delay_s * (1.0 + 1e-9) + tolerance
        slack = 1e-8 * longest
        reach = 1.000001 * FADE_REACH * np.sqrt(np.pi * longest / (4.0 * self.k_min))
        reach /= _FADE_MIN_SINE
        spans = []
        for e, ends_past in zip((e1, e2), past_ends, strict=True):
            length = edges.length[e]
            low = np.where(ends_past[:, 0], -reach, 0.0) - tolerance
            high = length + np.where(ends_past[:, 1], reach, 0.0) + tolerance
            spans.append((low, high))
        (low1, high1), (low2, high2) = spans
        across = start2 - start1
        t_source = np.einsum("ij,ij->i", source_side - start1, d1)
        t_far = np.einsum("ij,ij->i", far - start2, d21)
        for _ in range(2):
            on1 = [np.einsum("ij,ij->i", across + t[:, None] * d21, d1) for t in (low2, high2)]
            low1 = np.maximum(low1, np.minimum(t_source, np.minimum(*on1)) - slack)
            high1 = np.minimum(high1, np.maximum(t_source, np.maximum(*on1)) + slack)
            on2 = [np.einsum("ij,ij->i", t[:, None] * d1 - across, d21) for t in (low1, high1)]
            low2 = np.maximum(low2, np.minimum(t_far, np.minimum(*on2)) - slack)
            high2 = np.minimum(high2, np.maximum(t_far, np.maximum(*on2)) + slack)
        return low1, high1, low2, high2

    def _pair_narrowed(self, e1, source_side, far, start2, d21, spans, max_delay_s: float):
        """The spans ``spans`` (:meth:`_pair_spans`, or narrower ones that hold every path
        found) of the paths over the edges ``e1`` (C,) and then the line ``start2`` + t
        ``d21``, from ``source_side`` to ``far``, narrowed by the law of each edge's cone,
        :data:`_NARROWING_ROUNDS` times; they too hold every path :meth:`_pair_geometry`
        finds, before its points are moved to an end within the tolerance of it:

        A path found stops where both slopes of its length are under 1e-8
        (:func:`_shortest`, :func:`_shortest_by_bisection`): on the first line the slope
        is cos a - cos b, a and b the angles the legs from the source side and on to the
        path's point Q on the second line make with it, cos a = (t1 - tS) / r0, cos b =
        (tQ - t1) / r1, sin a = rho_s / r0 and sin b = rho_q / r1, with tS and tQ where
        the source side and Q stand along the line and rho_s and rho_q their distances
        from it. Taken to within eps = 2e-8 (the round-off of the slopes is far less),
        cot a and cot b differ by at most eps / s^3, s the lesser of the two sines (cot's
        derivative in cos is 1 / sin^3, and between the two cosines sin is least at one
        of them): t1 = tS + w1 (tQ - tS) + e1 with w1 = rho_s / (rho_s + rho_q) and |e1|
        <= eps / s^3 rho_s rho_q / (rho_s + rho_q). Alike t2 = tF + w2 (tP - tF) + e2
        on the second line, with the first line's point P and the far point. Along the
        lines tQ = c1 + c t2 and tP = c2 + c t1 (c the cosine between them), so for given
        weights and errors (t1, t2) solves two linear equations whose determinant is 1 -
        w1 w2 c^2 > 0 where w1 w2 c^2 < 1. Each of t1 and t2 is then a ratio of two linear
        functions of either weight, whose denominator keeps its sign, so it moves one
        way with it, and linear in the errors: over the weights' ranges it lies between
        its values at their four corners, give or take its errors' most. The spans give
        those ranges: rho_q between the least and the most distance of the second span
        from the first line, rho_p alike, each sine at least its numerator's least over
        the most r0, r1 or r2 the spans allow (at most L = c ``max_delay_s``, as the path
        is no longer). Each round narrows the spans to what that leaves, with 1e-8 L
        more for round-off; where w1 w2 c^2 may reach 1 - 1e-9 or a sine 1e-6, or a span
        is empty, a row stays as it is."""
        edges = self.edges
        count = len(e1)
        tolerance = _TOLERANCE * self.size
        start1, d1 = edges.start[e1], edges.direction[e1]
        source_side, far, start2, d21 = (
            np.broadcast_to(value, (count, 3)) for value in (source_side, far, start2, d21)
        )
        low1, high1, low2, high2 = (np.array(value, dtype=float) for value in spans)
        longest = self.speed_of_sound * max_delay_s * (1.0 + 1e-9) + tolerance
        slack = 1e-8 * longest
        eps = 2e-8
        t_source = np.einsum("ij,ij->i", source_side - start1, d1)
        rho_source = np.linalg.norm(source_side - start1 - t_source[:, None] * d1, axis=1)
        t_far = np.einsum("ij,ij->i", far - start2, d21)
        rho_far = np.linalg.norm(far - start2 - t_far[:, None] * d21, axis=1)
        cross = np.einsum("ij,ij->i", d1, d21)
        c1 = np.einsum("ij,ij->i", start2 - start1, d1)
        c2 = np.einsum("ij,ij->i", start1 - start2, d21)
        for _ in range(_NARROWING_ROUNDS):
            ends1 = [start1 + t[:, None] * d1 for t in (low1, high1)]
            ends2 = [start2 + t[:, None] * d21 for t in (low2, high2)]
            near2, far2 = _segment_from_line(start1, d1, *ends2)
            near1, far1 = _segment_from_line(start2, d21, *ends1)
            r0 = np.maximum(*(np.linalg.norm(p - source_side, axis=1) for p in ends1))
            r2 = np.maximum(*(np.linalg.norm(far - q, axis=1) for q in ends2))
            r1 = np.max([np.linalg.norm(q - p, axis=1) for p in ends1 for q in ends2], axis=0)
            r0, r1, r2 = (np.minimum(r, longest) for r in (r0, r1, r2))
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                least1 = np.minimum(rho_source / r0, near2 / r1)
                least2 = np.minimum(near1 / r1, rho_far / r2)
                most1 = eps / least1**3 * rho_source * far2 / (rho_source + far2)
                most2 = eps / least2**3 * rho_far * far1 / (rho_far + far1)
                weights1 = (rho_source / (rho_source + far2), rho_source / (rho_source + near2))
                weights2 = (rho_far / (rho_far + far1), rho_far / (rho_far + near1))
                t1, t2, off1, off2 = [], [], [], []
                for w1 in weights1:
                    for w2 in weights2:
                        b1, b2 = w1 * cross, w2 * cross
                        a1 = t_source + w1 * (c1 - t_source)
                        a2 = t_far + w2 * (c2 - t_far)
                        det = 1.0 - b1 * b2
                        t1.append((a1 + b1 * a2) / det)
                        t2.append((a2 + b2 * a1) / det)
                        off1.append((most1 + np.abs(b1) * most2) / det)
                        off2.append((most2 + np.abs(b2) * most1) / det)
                t1, t2 = np.array(t1), np.array(t2)
                off1, off2 = np.max(off1, axis=0) + slack, np.max(off2, axis=0) + slack
                new = (t1.min(axis=0) - off1, t1.max(axis=0) + off1)
                new += (t2.min(axis=0) - off2, t2.max(axis=0) + off2)
            solved = (1.0 - np.abs(weights1[1] * weights2[1]) * cross**2 > 1e-9) & (
                np.minimum(least1, least2) > 1e-6
            )
            solved &= (low1 <= high1) & (low2 <= high2)
            solved &= np.isfinite(new[0]) & np.isfinite(new[1])
            solved &= np.isfinite(new[2]) & np.isfinite(new[3])
            low1 = np.where(solved, np.maximum(low1, new[0]), low1)
            high1 = np.where(solved, np.minimum(high1, new[1]), high1)
            low2 = np.where(solved, np.maximum(low2, new[2]), low2)
            high2 = np.where(solved, np.minimum(high2, new[3]), high2)
        return low1, high1, low2, high2

    def _pair_open(self, e1, e2, start2, d21, between, spans) -> np.ndarray:
        """(C,) whether the paths over the edges ``e1`` and then ``e2`` (C,), unfolded to
        ``start2`` + t ``d21`` through the planes ``between`` (C, m, or None for none),
        whose points lie in ``spans`` (:meth:`_pair_spans`, or narrower ones that hold
        every path found) may have each edge in the open side of the other; False also
        where a span is empty. None of those it rules out is found:

        A path found has the second edge's point in the first edge's open side and the
        first edge's point (mirrored on through ``between``) in the second's
        (EdgeDiffraction.frame), each more than the tolerance from the other edge's line.
        Where a wedge's solid is no wider than pi (its n at least 1), the part of it at
        least _CULL_ANGLE from its faces is convex: where the two ends of the other
        edge's span (widened by the tolerance, as its point snaps to an end) both lie in
        that part, at least 1e-6 of the model's size from the line, so does each point of
        the span, the path's among them, and the round-off of the angle of a point at
        least the tolerance from the line is far under _CULL_ANGLE: the path is not
        found."""
        model, edges = self.model, self.edges
        count = len(e1)
        tolerance = _TOLERANCE * self.size
        start1, d1 = edges.start[e1], edges.direction[e1]
        start2, d21 = (np.broadcast_to(value, (count, 3)) for value in (start2, d21))
        low1, high1, low2, high2 = spans
        out = (low1 <= high1) & (low2 <= high2)
        rows = np.flatnonzero(out)
        if not len(rows):
            return out

        def solid(edge, ends) -> np.ndarray:
            """Whether both ``ends`` lie in ``edge``'s solid, as for its open side above."""
            n = edges.wedge[edge]
            inside = n >= 1.0
            for point in ends:
                _, rho, phi, _ = edges.frame(edge, point)
                inside &= (rho >= 1e-6 * self.size) & (phi >= np.pi * n + _CULL_ANGLE)
                inside &= phi <= 2.0 * np.pi - _CULL_ANGLE
            return inside

        ends1 = [
            start1[rows] + (t[rows] + side)[:, None] * d1[rows]
            for t, side in ((low1, -tolerance), (high1, tolerance))
        ]
        if between is not None:
            ends1 = [_mirrored(model, point, between[rows]) for point in ends1]
        ends2 = [
            start2[rows] + (t[rows] + side)[:, None] * d21[rows]
            for t, side in ((low2, -tolerance), (high2, tolerance))
        ]
        out[rows] = ~solid(e1[rows], ends2) & ~solid(e2[rows], ends1)
        return out

    def _goes_past(self, edge, other) -> np.ndarray:
        """(C, 2) whether, with edge_paths, paths over two edges go on past each end of
        ``edge`` (C,) and fade out there (:meth:`_pair_geometry`, :meth:`_pair_waves`),
        the path's other edge running along ``other`` (C, 3) as ``edge`` sees it (through
        the planes between): at a thin screen's end that fades (two_fade; at a solid's end
        they fade but stop, :meth:`_pair_waves`), but not at a corner where ``edge``
        crosses the other edge of the path more than the edge it meets there does
        (:func:`_crosses_more`), as an upright screen end does for a path over a top and
        then that end: no such path is past that end, and on the end itself none is there.
        The edge that crosses the path's other edge less (the screen's top) keeps them;
        where the two cross it alike, both do.

        The rule depends on the corner and the path's two edges only, so it is the same
        however the scene is turned. Its reach: it changes over where the two edges at
        the corner cross the path's other edge alike (a top at 45 degrees to a screen's
        corner); a path over two crossed edges is left out past the corner, where its
        value would not be that of the edges' integrals (validation.md, Corners of
        edges)."""
        edges = self.edges
        meets = edges.corner[edge]
        out = self.two_fade[edge].copy()
        for end in (0, 1):
            rows = np.flatnonzero(out[:, end] & (meets[:, end] >= 0))
            if len(rows):
                more = _crosses_more(edges, edge[rows], meets[rows, end], other[rows])
                out[rows[more], end] = False
        return out

    def _pair_waves(
        self, pair: dict, source, listener, rho_from, phi_from, rho_to, phi_to, alone, radiated
    ) -> dict | None:
        """The waves of the paths over two edges in turn that ``pair`` finds
        (:meth:`_pair_geometry`), from ``source`` to ``listener`` (C, 3, or one point
        for all: each path's source side and listener side), or None where none is left
        at the ends of the edges: :meth:`_pair_tail` of :meth:`_pair_head`. ``rho_from``
        and ``phi_from`` (C,) are where the source side lies round each path's first
        edge, ``rho_to`` and ``phi_to`` (C,) where the listener side lies round its
        second. ``alone(rows, e1, e2, phi_s1, phi_12, leave, graze)`` gives, for the three
        waves at the first edge and at the second (W, 3 each) of the paths ``rows`` (W,:
        the path of ``pair`` of each way), the path over the other edge alone that each
        continues (:meth:`_alone`, for the side of a boundary) and the one the rays found
        (for the side within their reach of it); ``radiated(rows, p1, r0, distance)`` the
        source's amplitude (W, B) towards the first edge's points ``p1``, ``r0`` from the
        source side, with the air on the whole way ``distance``. Where ``pair`` has planes
        between the edges, each edge's angles are taken in its own frame (``p21`` and
        ``p12``), the second edge's distance parameter on the unfolded path (along
        ``d21``).

        Per way (W: along a screen from one of its ends to another a path runs two ways,
        in rows of their own; ``ways`` the path of each): the edges ``e1`` and ``e2``,
        their wedges ``n1`` and ``n2``, the source's angle round the first ``phi_s1`` and
        the first edge's point's round the second ``phi_12``, the length ``distance``; for
        the three waves at each edge (W, 3), the path over the other edge alone that each
        continues, ``has1`` and ``has2`` (or -1), their angles from their boundaries,
        ``angle1`` and ``angle2``, whether they are lit, ``lit1`` and ``lit2``, and whether
        their paths cannot be, ``cannot1`` and ``cannot2`` (as :meth:`_term_core`'s cannot);
        the distance parameters ``kl1`` and ``kl2`` (W, B, M); the edges' waves ``first``
        and ``second`` (W, 3, B, M) and what all their terms share, ``common`` (W, B, M);
        and ``exact`` (W,), the incident wave on its boundary where the path runs along a
        face; ``rows`` (W,), the path of ``pair`` of each way. Per path (C): its first edge
        ``out_e1``, its points ``out_p1`` and ``out_p2`` and its length ``out_distance``."""
        head = self._pair_head(pair, source, listener, rho_from, phi_from, rho_to, phi_to, radiated)
        if head is None:
            return None
        return self._pair_tail(head, alone)

    def _pair_head(
        self, pair: dict, source, listener, rho_from, phi_from, rho_to, phi_to, radiated
    ) -> dict | None:
        """What :meth:`_pair_waves` takes before it looks for the paths over one edge
        alone that the geometric waves continue (the head; :meth:`_pair_tail` takes the
        rest), with the same arguments, or None where no path is left at the ends of the
        edges: per way (W) the frames, the ways (``rows``, the path of ``pair`` of each),
        the ends, the sines, the faces the path leaves and meets the edges along, the
        distance parameters before the hand-off between the two edges' curvatures, the
        faces' factors at the angles the sides lie at, the loss along a face between the
        edges, and the source's amplitude over the spreading of the source's wave
        (``amplitude``, W, B). Enough for :meth:`_pair_bound`."""
        model, edges = self.model, self.edges
        tolerance = _TOLERANCE * self.size
        e1, e2, d1, d2 = pair["e1"], pair["e2"], pair["d1"], pair["d2"]
        t1, t2, p1, p2 = pair["t1"], pair["t2"], pair["p1"], pair["p2"]
        r0, r1, r2 = pair["r0"], pair["r1"], pair["r2"]
        rho_21, phi_21, rho_12, phi_12 = (
            pair[key] for key in ("rho_21", "phi_21", "rho_12", "phi_12")
        )
        p21, p12, d21, between = pair["p21"], pair["p12"], pair["d21"], pair["between"]
        ok = pair["ok"].copy()
        # Whether the path touches each edge at an end of it where paths over two edges
        # count by half (a thin screen's end that fades, thin_ends), and the share of the
        # wave on a term's boundary that the corner there hides (corner_shares). Where
        # the two edges of a corner rise unequally and the one that rises more leaves
        # the corner on the other's face side (a screen's top and its end edge, upright
        # or not, a hanging screen's foot), the path over that one passes level with its
        # end as just past it, where a path over two edges is gone: it is left out (the
        # path over that edge alone is there, by the share of its end). The other edge's
        # path is then as just past that end too: its term on its boundary takes half
        # the wave the path over the next edge alone carries off it (half, on the lit
        # side), or gives the rest of it (3/2, on the dark side, where that path is
        # missing), as at a square corner, whatever the corner's angle. A piece of a top
        # that rises from the corner on the open side of the other goes on past the way,
        # and each edge gives the corner's share. With edge_paths the edge whose path is
        # left out there is the one past whose end no path over two edges goes on
        # (_goes_past: the one that crosses the path's other edge more, whichever side
        # it leaves the corner on), and the other is the one that crosses it less.
        at_end = []
        sources = np.broadcast_to(source, p1.shape)
        listeners = np.broadcast_to(listener, p2.shape)
        crossing = [(None, None), (None, None)]
        if self.edge_paths:
            d12 = d1 if between is None else _turned(model, d1, between)
            crossing = [(d21, pair["past1"]), (d12, pair["past2"])]
        for (before, point, after, t, e), (across, past) in zip(
            ((sources, p1, p21, t1, e1), (p12, p2, listeners, t2, e2)), crossing, strict=True
        ):
            ends = np.column_stack([t == 0.0, t == edges.length[e]]) & self.two_fade[e]
            at = ends.any(axis=1)
            end = np.where(ends[:, 0], 0, 1)
            other = np.where(at, edges.corner[e, end], -1)
            o = np.maximum(other, 0)
            into, onward = _leaving(edges, e, end, o)
            behind = np.einsum("ij,ij->i", into, edges.along[o]) > 0.0
            behind_other = np.einsum("ij,ij->i", onward, edges.along[e]) > 0.0
            if self.edge_paths:
                goes_on = np.take_along_axis(past, end[:, None], axis=1)[:, 0]
                ok &= ~((other >= 0) & ~goes_on)
                kept = (other >= 0) & _crosses_more(edges, o, e, across) & behind_other
            else:
                rise, rise_other = np.abs(into[:, 2]), np.abs(onward[:, 2])
                ok &= ~((other >= 0) & (rise > rise_other + _LEVEL) & behind)
                kept = (other >= 0) & (rise_other > rise + _LEVEL) & behind_other
            hidden = np.where(other >= 0, corner_shares(edges, e, end, after - point), 0.5)
            hidden = np.where(kept, 0.25, hidden)
            through = _through(model, edges, e, before, point, after, tolerance)
            through &= (other >= 0)[:, None]
            at_end.append((at, hidden, np.where(kept, 2.0, 1.0), through))
        sel = np.flatnonzero(ok)
        if len(sel) == 0:
            return None
        e1, e2, d1, d2, p1, p2 = e1[sel], e2[sel], d1[sel], d2[sel], p1[sel], p2[sel]
        p21, p12, d21 = p21[sel], p12[sel], d21[sel]
        sources, listeners = sources[sel], listeners[sel]
        at_end = [tuple(a[sel] for a in parts) for parts in at_end]
        lines = None
        if self.edge_paths:
            # Where the path touches each edge's line (at an end within the tolerance of
            # it, and before that) and how far past an end the edge's fade reaches.
            lines = [
                tuple(pair[key][sel] for key in keys)
                for keys in (
                    ("t1", "t_line1", "reach1", "past1"),
                    ("t2", "t_line2", "reach2", "past2"),
                )
            ]
        r0, r1, r2 = r0[sel], r1[sel], r2[sel]
        phi_21, rho_21, phi_12, rho_12 = phi_21[sel], rho_21[sel], phi_12[sel], rho_12[sel]
        n1, n2 = edges.wedge[e1], edges.wedge[e2]
        rho_s1, rho_r2 = rho_from[sel], rho_to[sel]
        phi_s1, phi_r2 = phi_from[sel].copy(), phi_to[sel].copy()
        sin1 = np.clip(rho_s1 / r0, 1e-12, 1.0)
        sin2 = np.clip(rho_12 / r1, 1e-12, 1.0)
        distance = r0 + r1 + r2
        k = self.wavenumber[None, :, :]  # (1, B, M)
        # Where the path lies in the plane of faces at both edges, it runs along the faces
        # on one side of that plane, the same at both (_ways): a wave along one face of a
        # screen does not reach the other edge on its other face. Along a screen from one
        # of its ends to another the path runs along either face, two ways (rows of their
        # own here, added into the path's below) whose waves are alike, as BTM's along
        # each face of a thin plate are (each with half the coefficient at grazing
        # incidence): together they make good the step of the first edge's wave where
        # the listener crosses the plane past the second edge. On a screen the side of
        # each way is face 0 of the edge's frame or face n, which a mirror image of the
        # scene turns over, whichever it is.
        ways, side = _ways(edges, e1, e2, phi_21, rho_21, phi_12, rho_12, n1, n2, tolerance)
        paths = len(e1)
        out_e1, out_p1, out_p2, out_distance = e1, p1, p2, distance
        if len(ways) > paths:
            e1, e2, d1, d2, p1, p2, r0, r1, r2 = (
                a[ways] for a in (e1, e2, d1, d2, p1, p2, r0, r1, r2)
            )
            p21, p12, d21, sources, listeners = (
                a[ways] for a in (p21, p12, d21, sources, listeners)
            )
            phi_21, rho_21, phi_12, rho_12 = (a[ways] for a in (phi_21, rho_21, phi_12, rho_12))
            n1, n2, phi_s1, phi_r2 = (a[ways] for a in (n1, n2, phi_s1, phi_r2))
            rho_s1, rho_r2 = rho_s1[ways], rho_r2[ways]
            sin1, sin2, distance = sin1[ways], sin2[ways], distance[ways]
            at_end = [tuple(a[ways] for a in parts) for parts in at_end]
            if lines is not None:
                lines = [tuple(a[ways] for a in parts) for parts in lines]
        inputs = sel[ways]
        planar = np.any(side != 0.0, axis=1)
        # The side in each edge's own frame: with planes between the edges, the side
        # _ways takes in one edge's frame mirrored through them into the other's.
        side1 = side2 = side
        if between is not None:
            from_second = np.isclose(n1, 2.0) & ~np.isclose(n2, 2.0)  # as _ways
            planes = between[inputs]
            side1 = np.where(from_second[:, None], _turned(model, side, planes, back=True), side)
            side2 = np.where(from_second[:, None], side, _turned(model, side, planes))
        for phi, n, e, across in ((phi_21, n1, e1, side1), (phi_12, n2, e2, side2)):
            on = planar & np.isclose(n, 2.0)
            facing = np.einsum("ij,ij->i", across[on], edges.normal[e[on]]) > 0.0
            phi[on] = np.where(facing, 0.0, 2.0 * np.pi)
        # The path from the first edge to the second runs along face 0 or face n of the
        # first (it leaves along it) and of the second (grazing incidence there).
        leave = _on_faces(phi_21, rho_21, n1, tolerance)
        graze = _on_faces(phi_12, rho_12, n2, tolerance)

        # The distance parameters: the source's wave at the first edge, and at the second
        # the first edge's wave, whose radii of curvature are r1 across the path and
        # r0 + r1 along it, seen in the plane through the path and the second edge (on
        # the unfolded path, with planes between the edges).
        v = (p21 - p1) / r1[:, None]
        t_across = np.cross(d1, v)
        t_across /= np.linalg.norm(t_across, axis=1)[:, None]
        q = d21 - np.einsum("ij,ij->i", d21, v)[:, None] * v
        q /= np.maximum(np.linalg.norm(q, axis=1), 1e-300)[:, None]
        qa = np.einsum("ij,ij->i", q, t_across) ** 2
        along = r0 + r1
        rho_e = 1.0 / (qa / r1 + (1.0 - qa) / along)
        length1 = r0 * r1 / (r0 + r1) * sin1**2
        length2 = r2 * (rho_e + r2) * r1 * along * sin2**2 / (rho_e * (r1 + r2) * (along + r2))
        kl1, kl2 = k * length1[:, None, None], k * length2[:, None, None]
        factors1 = self._face_factors(e1, sin1, phi_s1)
        # The faces of the first edge reflect at the angle of the wave from the source
        # side. Without edge_paths those of the second reflect at the angle of the wave
        # from the first edge; with edge_paths at the angle of the wave on to the listener
        # side, as the path the other way round takes them at its first edge: the same
        # both ways round, and the same on a face's reflection boundary, where the two
        # angles are one. Where the first edge's point lies in the plane of a face of the
        # second (two edges in one plane) the wave from it meets that face at grazing
        # incidence, where a plane wave's reflection factor turns over to -1; the angle
        # on to the listener side does not, so the value there is that just off the
        # plane on either side.
        factors2 = self._face_factors(e2, sin2, phi_r2 if self.edge_paths else phi_12)
        # The wave along a face between the two edges (see _along_faces).
        loss = self._along_faces(factors1, factors2, e1, e2, leave, graze, r1)
        amplitude = radiated(inputs, p1, r0, distance)
        amplitude /= np.sqrt(r0 * r1 * (r0 + r1))[:, None]
        return {
            "e1": e1,
            "e2": e2,
            "n1": n1,
            "n2": n2,
            "p1": p1,
            "p2": p2,
            "sources": sources,
            "listeners": listeners,
            "at_end": at_end,
            "lines": lines,
            "r0": r0,
            "r1": r1,
            "r2": r2,
            "phi_21": phi_21,
            "rho_21": rho_21,
            "phi_12": phi_12,
            "rho_12": rho_12,
            "phi_s1": phi_s1,
            "rho_s1": rho_s1,
            "phi_r2": phi_r2,
            "rho_r2": rho_r2,
            "sin1": sin1,
            "sin2": sin2,
            "distance": distance,
            "planar": planar,
            "side1": side1,
            "side2": side2,
            "leave": leave,
            "graze": graze,
            "qa": qa,
            "rho_e": rho_e,
            "kl1": kl1,
            "kl2": kl2,
            "factors1": factors1,
            "factors2": factors2,
            "loss": loss,
            "amplitude": amplitude,
            "ways": ways,
            "rows": inputs,
            "out_e1": out_e1,
            "out_p1": out_p1,
            "out_p2": out_p2,
            "out_distance": out_distance,
        }

    @staticmethod
    def _pair_subset(head: dict, rows) -> dict:
        """:meth:`_pair_head`'s ``head`` of the ways ``rows`` only (its paths' own
        ``out_`` values are left as they are)."""
        out = {}
        for key, value in head.items():
            if key.startswith("out_"):
                out[key] = value
            elif key == "at_end":
                out[key] = [tuple(a[rows] for a in parts) for parts in value]
            elif key == "lines":
                out[key] = None if value is None else [tuple(a[rows] for a in p) for p in value]
            else:
                out[key] = value[rows]
        return out

    def _pair_tail(self, head: dict, alone) -> dict:
        """What :meth:`_pair_waves` gives from its head (:meth:`_pair_head`): with
        ``alone`` as there, the sides of the boundaries, the hand-off between the two
        edges' curvatures, the ends' shares and the waves."""
        edges = self.edges
        tolerance = _TOLERANCE * self.size
        e1, e2, n1, n2, p1, p2 = (head[key] for key in ("e1", "e2", "n1", "n2", "p1", "p2"))
        sources, listeners, at_end, lines = (
            head[key] for key in ("sources", "listeners", "at_end", "lines")
        )
        r0, r1, r2, distance = head["r0"], head["r1"], head["r2"], head["distance"]
        phi_21, rho_21, phi_12, rho_12 = (
            head[key] for key in ("phi_21", "rho_21", "phi_12", "rho_12")
        )
        phi_s1, rho_s1, phi_r2, rho_r2 = (
            head[key] for key in ("phi_s1", "rho_s1", "phi_r2", "rho_r2")
        )
        sin1, sin2, planar, side1, side2 = (
            head[key] for key in ("sin1", "sin2", "planar", "side1", "side2")
        )
        leave, graze, qa, rho_e = head["leave"], head["graze"], head["qa"], head["rho_e"]
        kl1, kl2, loss, amplitude = head["kl1"], head["kl2"], head["loss"], head["amplitude"]
        factors1, factors2, inputs = head["factors1"], head["factors2"], head["rows"]
        ways, out_e1, out_p1, out_p2, out_distance = (
            head[key] for key in ("ways", "out_e1", "out_p1", "out_p2", "out_distance")
        )
        k = self.wavenumber[None, :, :]  # (1, B, M)
        along = r0 + r1
        # Which side of each edge's boundaries the path is on, and the path over the
        # other edge alone that each geometric wave continues there.
        has1, has2, seen1, seen2 = alone(inputs, e1, e2, phi_s1, phi_12, leave, graze)
        # The path over the other edge alone, which the source (or the listener) sees
        # round a screen's end, continues the wave along the screen's face on its side,
        # not along the other face: that one carries no geometric wave of theirs.
        for has, n, point, end, across in (
            (has1, n1, p1, sources, side1),
            (has2, n2, p2, listeners, side2),
            (seen1, n1, p1, sources, side1),
            (seen2, n2, p2, listeners, side2),
        ):
            beyond = np.einsum("ij,ij->i", end - point, across) < -tolerance
            has[planar & np.isclose(n, 2.0) & beyond] = -1
        angle1 = boundary_angles(n1, phi_21, phi_s1)
        angle2 = boundary_angles(n2, phi_r2, phi_12)
        # The rays that look for the path over one edge start just off it, so within
        # their reach of the incident wave's boundary at the other edge (two screens,
        # the source a fraction of a millimetre below the line of their tops) that path
        # can be there on the dark side, or missing on the lit one. The side is then the
        # one that agrees with it: the source (at the first edge) or the listener (at
        # the second) counts as mirrored in the boundary, that little way across. The
        # path counts as found where the rays find it, also where it is left out as
        # behind a face (seen1, seen2), so that the side is the same both ways round.
        reach = 2.0 * self.offset
        turned = []
        for angle, rho_end, rho_edge, seen, moved, fixed in (
            (angle1, rho_s1, rho_21, seen1, phi_s1, phi_21),
            (angle2, rho_r2, rho_12, seen2, phi_r2, phi_12),
        ):
            a = angle[:, 0]
            across = np.abs(a) * rho_end * rho_edge / (rho_end + rho_edge)
            wrong = (np.abs(a) > _ON_BOUNDARY) & (across <= reach)
            wrong &= (a > 0.0) != (seen[:, 0] >= 0)
            moved[wrong] += 2.0 * a[wrong] * np.sign(moved[wrong] - fixed[wrong])
            turned.append(np.flatnonzero(wrong))
        angle1 = boundary_angles(n1, phi_21, phi_s1)
        angle2 = boundary_angles(n2, phi_r2, phi_12)
        lit1 = (angle1 > _ON_BOUNDARY) | ((np.abs(angle1) <= _ON_BOUNDARY) & (has1 >= 0))
        lit2 = (angle2 > _ON_BOUNDARY) | ((np.abs(angle2) <= _ON_BOUNDARY) & (has2 >= 0))
        # A face's reflection that is one wave with the incident wave shares its side,
        # also exactly on their common boundary.
        for lit, faces in ((lit1, leave), (lit2, graze)):
            lit[:, 1:] = np.where(faces, lit[:, :1], lit[:, 1:])
        # The reflections whose paths over the other edge alone cannot be, as over one
        # edge (_term_core): at a solid's face whose plane the side before the edge or the
        # one after it lies in or behind, within the tolerance; at the first edge the
        # source side and the second edge's point, at the second the first edge's point
        # and the listener side.
        cannot1 = _in_or_behind_faces(n1, rho_s1, phi_s1, tolerance) | _in_or_behind_faces(
            n1, rho_21, phi_21, tolerance
        )
        cannot2 = _in_or_behind_faces(n2, rho_12, phi_12, tolerance) | _in_or_behind_faces(
            n2, rho_r2, phi_r2, tolerance
        )

        # The faces' factors at the angles the sides lie at after those turns (the head
        # took them before them, which the other rows keep).
        for factors, e, sin, phi, faces, rows in (
            (factors1, e1, sin1, phi_s1, leave, turned[0]),
            (factors2, e2, sin2, phi_r2, graze, turned[1] if self.edge_paths else turned[1][:0]),
        ):
            if len(rows):
                factors[rows] = self._face_factors(e[rows], sin[rows], phi[rows])
                self._specular_along(factors, e, faces, rows)
        # Near the first edge's boundaries its wave is still curved like the source's
        # where it reaches the second edge, not like a wave from the edge: from the
        # phase of the edge's coefficient across the path, 1/R = 1/r1 - psi'' / (k (r1
        # sin b1)^2), between 1/r1 and 1/(r0 + r1). Seen from the listener the same holds
        # for the second edge's wave at the first. The second edge's distance parameter
        # takes the first curvature and the first edge's the second, each by its share of
        # the two, so that the path is the same both ways round.
        forward = _phase_curvature(n1, phi_21, phi_s1, kl1, factors1, angle1)
        back_angle = boundary_angles(n2, phi_12, phi_r2)
        back_kl = k * (r2 * r1 / (r2 + r1) * sin2**2)[:, None, None]
        backward = _phase_curvature(n2, phi_12, phi_r2, back_kl, factors2, back_angle)
        flat = 1.0 / r1[:, None, None]
        bend1 = flat - np.clip(
            flat - forward / (k * ((r1 * sin1) ** 2)[:, None, None]),
            1.0 / along[:, None, None],
            flat,
        )
        bend2 = flat - np.clip(
            flat - backward / (k * ((r1 * sin2) ** 2)[:, None, None]),
            1.0 / (r1 + r2)[:, None, None],
            flat,
        )
        # In an edge's transition zone its wave is curved like the one it continues, at
        # least by 1 - |F(X)| of the nearest boundary; all of it on the boundary, where
        # the phase alone does not show it. Each edge's distance parameter takes the
        # other's bend by how much nearer the other's boundary is: all of it on that
        # boundary, where the path continues the path over one edge, and none on its own.
        # On a boundary of each (the source, both edges and the listener in the plane of
        # the face they share) it is as just off the second's, the listener side moved
        # off it, as _in_front decides the side there.
        if self.edge_paths:
            # Taken the other way round, the path has the second edge's distance parameter
            # for the listener's wave (back_kl) and the first edge's (back1) for the
            # second edge's wave, whose radii are r1 across the path and r1 + r2 along it,
            # seen in the plane through the path and the first edge. Unless the edges are
            # parallel these differ from the parameters above, so how near each boundary
            # is, is taken with the geometric mean of the two: the same both ways round.
            rho_1 = 1.0 / (qa / r1 + (1.0 - qa) / (r1 + r2))
            back1 = (
                r0 * (rho_1 + r0) * r1 * (r1 + r2) * sin1**2 / (rho_1 * (r0 + r1) * (r0 + r1 + r2))
            )
            near1 = _share(np.sqrt(kl1 * k * back1[:, None, None]), angle1).min(axis=1)
            near2 = _share(np.sqrt(kl2 * back_kl), angle2).min(axis=1)
        else:
            near1 = _share(kl1, angle1).min(axis=1)
            near2 = _share(kl2, angle2).min(axis=1)
        bend1 = np.maximum(bend1, (1.0 - near1) * (flat - 1.0 / along[:, None, None]))
        bend2 = np.maximum(bend2, (1.0 - near2) * (flat - 1.0 / (r1 + r2)[:, None, None]))
        part = np.where(near1 + near2 > 0.0, near2 / np.maximum(near1 + near2, 1e-300), 1.0)
        radius2 = 1.0 / (flat - part * bend1)
        radius1 = 1.0 / (flat - (1.0 - part) * bend2)
        kl2 = (
            kl2
            * radius2
            * (r1 + r2)[:, None, None]
            / (r1[:, None, None] * (radius2 + r2[:, None, None]))
        )
        # How the first edge's wave spreads after the second edge: by its radius in the
        # plane through the path and the second edge. With edge_paths that radius takes
        # the hand-off too, from radius2 across the path in place of r1, in the second
        # edge's distance parameter and in the spreading: on the first edge's boundary
        # (radius2 = r0 + r1) both are then those of the path over the second edge alone,
        # whatever the angle between the edges.
        spreading = np.sqrt(rho_e / (r2 * (rho_e + r2)))[:, None, None]
        if self.edge_paths:
            rho_h = 1.0 / (
                qa[:, None, None] / radius2 + (1.0 - qa)[:, None, None] / along[:, None, None]
            )
            kl2 = kl2 * (1.0 + r2[:, None, None] / rho_h) / (1.0 + (r2 / rho_e)[:, None, None])
            spreading = np.sqrt(rho_h / (r2[:, None, None] * (rho_h + r2[:, None, None])))
        kl1 = (
            kl1
            * radius1
            * (r1 + r0)[:, None, None]
            / (r1[:, None, None] * (radius1 + r0[:, None, None]))
        )
        if self.edge_paths:
            # The parameters taken the other way round, with the same hand-off: the first
            # edge's for the second edge's wave curved by radius1 across the path, the
            # second edge's for the listener's wave curved by radius2, and the spreading
            # of the second edge's wave after the first edge by its radius in the plane
            # through the path and the first edge. Each edge's distance parameter and the
            # path's spreading are the geometric means of the two ways round: the same
            # both ways round for edges at any angle (for parallel edges the two ways
            # agree). On each edge's boundaries the two ways have the same distance
            # parameters and the same jump, that of the path over the other edge alone,
            # and so has the mean.
            s0, s1, s2 = r0[:, None, None], r1[:, None, None], r2[:, None, None]
            rho_b = 1.0 / (qa[:, None, None] / radius1 + (1.0 - qa)[:, None, None] / (s1 + s2))
            kl1_back = (
                k
                * s0
                * (rho_b + s0)
                * radius1
                * (s1 + s2)
                * (sin1**2)[:, None, None]
                / (rho_b * (radius1 + s0) * (s0 + s1 + s2))
            )
            kl2_back = k * s2 * radius2 * (sin2**2)[:, None, None] / (radius2 + s2)
            spreading_back = np.sqrt(rho_b / (s0 * (rho_b + s0)))
            kl1, kl2 = np.sqrt(kl1 * kl1_back), np.sqrt(kl2 * kl2_back)
            spreading = np.sqrt(spreading * spreading_back) * np.sqrt(
                np.sqrt(s0 * (s0 + s1) / (s2 * (s2 + s1)))
            )
        # Without edge_paths a path over two edges stops at the ends of its edges: it is
        # there on the edge and gone past its end. At a thin screen's end that fades
        # (thin_ends) it counts by half, midway between the two, as a path over one edge
        # does there, and a term on its boundary by the share of its wave the corner
        # hides from the way on to the next point, or the rest of it, as for a path over
        # one edge (_term_core): so the paths over the two pieces of a bent edge, at their
        # joint, are one path, not two. At a solid's end it counts whole, as on an
        # endless edge.
        shares = []
        for (half, hidden, times, through), n, phi, phi_before, lit in (
            (at_end[0], n1, phi_21, phi_s1, lit1),
            (at_end[1], n2, phi_r2, phi_12, lit2),
        ):
            rows = np.flatnonzero(half)
            eps = _term_angles(n[rows], phi[rows], phi_before[rows])
            on = _on_boundary_terms(n[rows], eps, through[rows])
            incident = (_TERM_WAVE == 0)[None, :]
            takes = np.where(incident == lit[rows][:, _TERM_WAVE], 0.0, 1.0)
            share = times[rows, None] * np.abs(takes - hidden[rows, None])
            shares.append((rows, np.where(on, share, 0.5)[:, :, None, None]))
        if lines is not None:
            # With edge_paths it fades at every end where a path over one edge fades
            # (end_fades), as that path does: near the end, and past a thin screen's end
            # within the reach of its fade (_pair_geometry), the edge gives the share of
            # the path that it covers (along_edge), each of its four terms its own part,
            # by its boundary, with the edge's distance parameter, which on the other
            # edge's boundary is that of the path over this edge alone, so that the two
            # fade alike: where a reflection next to the other edge leaves its face, the
            # path over both takes over the path over this edge alone with its share. On
            # a thin screen's end itself the half above stays. At a corner's end past
            # which no such path goes on (_goes_past) the end takes twice its part off:
            # the share falls from the whole, well inside the edge, to nothing on the end
            # itself, where the path is left out, as it is past it. At a solid's end the
            # share falls to half on the end itself, and past it the path is not there.
            edges_of_way = (
                (at_end[0][0], lines[0], e1, n1, phi_21, phi_s1, kl1, sin1),
                (at_end[1][0], lines[1], e2, n2, phi_r2, phi_12, kl2, sin2),
            )
            for at, (half, (t, t_line, reach, past), e, n, phi, phi_before, kl, sin) in enumerate(
                edges_of_way
            ):
                fades, length = self.fades[e] > 0.0, edges.length[e]
                near = (fades[:, 0] & (t < reach)) | (fades[:, 1] & (length - t < reach))
                fading = np.flatnonzero(near & ~half)
                if not len(fading):
                    continue
                scale = sin[fading, None, None] ** 2 * k / np.sqrt(np.pi * kl[fading])
                eps = _term_angles(n[fading], phi[fading], phi_before[fading])
                # The thin screens' ends past which no path over two edges goes on.
                twice = self.two_fade[e[fading]] & ~past[fading]
                along = along_edge(
                    t_line[fading],
                    length[fading],
                    scale,
                    np.where(twice, 2.0, 1.0) * fades[fading],
                    reach[fading],
                    closed=self.closed[e[fading]],
                    alone=np.repeat(fades[fading][:, None, :], 4, axis=1),
                    boundary=term_boundaries(n[fading], eps, kl[fading]),
                )
                rows, share = shares[at]
                shares[at] = (
                    np.concatenate([rows, fading]),
                    np.concatenate([np.broadcast_to(share, (len(rows), *along.shape[1:])), along]),
                )
        first = _waves(n1, phi_21, phi_s1, kl1, lit1, factors1, *shares[0])
        second = _waves(n2, phi_r2, phi_12, kl2, lit2, factors2, *shares[1])
        # Along a face, the incident wave and its reflection off the face are one wave.
        _merge(first, leave)
        # At grazing incidence they are one wave too, which already holds the face's
        # reflection: half the coefficient.
        _merge(second, graze)
        # With the other edge in the plane of a face on the far side of this edge from
        # the face (two flat roofs of one height, a slot in a top), the term of the
        # face's reflection takes off the incident wave's what it would add, at every
        # angle: one wave too, so that the two cancel in the bands that add in energy as
        # they do in pressure.
        _merge(first, _beyond_faces(phi_21, rho_21, n1, tolerance))
        _merge(second, _beyond_faces(phi_12, rho_12, n2, tolerance))
        # Half the coefficient once, the same both ways round: also where the path
        # leaves the first edge along a face that ends before the second (a roof's
        # corner, then a screen level with the roof), and the face's reflection stays
        # behind where the face ends.
        on_face = leave.any(axis=1) | graze.any(axis=1)
        second *= np.where(on_face, 0.5, 1.0)[:, None, None, None]

        common = (
            amplitude[:, :, None]
            * spreading
            * wedge_prefactor(n1[:, None, None], k, sin1[:, None, None])
            * wedge_prefactor(n2[:, None, None], k, sin2[:, None, None])
            * np.exp(-1j * k * distance[:, None, None])
            * loss
        )  # (C, B, M)
        # The incident wave on its boundary at the first edge with the path leaving it
        # along a face (the source exactly in that face's plane), or at the second with
        # the path arriving along one (the listener in its plane), whether or not the face
        # reaches the other edge.
        exact = ((np.abs(angle1[:, 0]) <= _ON_BOUNDARY) & leave.any(axis=1)) | (
            (np.abs(angle2[:, 0]) <= _ON_BOUNDARY) & graze.any(axis=1)
        )
        return {
            "e1": e1,
            "e2": e2,
            "n1": n1,
            "n2": n2,
            "phi_s1": phi_s1,
            "phi_12": phi_12,
            "distance": distance,
            "ways": ways,
            "has1": has1,
            "has2": has2,
            "angle1": angle1,
            "angle2": angle2,
            "lit1": lit1,
            "lit2": lit2,
            "cannot1": cannot1,
            "cannot2": cannot2,
            "kl1": kl1,
            "kl2": kl2,
            "first": first,
            "second": second,
            "common": common,
            "exact": exact,
            "rows": inputs,
            "out_e1": out_e1,
            "out_p1": out_p1,
            "out_p2": out_p2,
            "out_distance": out_distance,
        }

    def _pair_bound(self, head: dict) -> np.ndarray:
        """(W, B, M) a bound of |common| (sum_i |first_i|) (sum_j |second_j|) of each way
        of :meth:`_pair_tail` of ``head`` (:meth:`_pair_head`), and so of the pressure of
        each of its terms that count together: inf where the head cannot tell (a side
        within the rays' reach of an incident wave's boundary, which the tail may turn,
        with the faces' factors; a value that is not finite).

        The tail's distance parameters and spreading come from radii of curvature it
        takes between the head's: radius2 from r1 to r0 + r1 and radius1 from r1 to r1 +
        r2 (bend1 and bend2 are clipped to 1/r1 - 1/(r0 + r1) and 1/r1 - 1/(r1 + r2) at
        most, the part between 0 and 1). Each factor of theirs is largest at one end of
        its radius's span, taken on its own: kl2 = kl2' R2 (r1 + r2) / (r1 (R2 + r2)) and
        kl1 = kl1' R1 (r1 + r0) / (r1 (R1 + r0)) rise with R2 and R1, to kl' (r0 + r1)
        (r1 + r2) / (r1 R) with R = r0 + r1 + r2 at most; with edge_paths, kl2's
        (1 + r2 / rho_h) / (1 + r2 / rho_e) is at most 1 (rho_h >= rho_e, as R2 >= r1),
        kl2_back = k r2 R2 sin2^2 / (R2 + r2) at most that at R2 = r0 + r1, kl1_back at
        most that with rho_b at its least, R1 = r1 (1 + r0 / rho_b), and R1 / (R1 + r0)
        at R1 = r1 + r2; each spreading, sqrt(rho / (r (rho + r))), rises with its rho, at
        most r0 + r1 (rho_h) and r1 + r2 (rho_b). The waves' terms are at most
        :func:`term_bounds` at these distance parameters, each by its share: 1 off the
        ends, at a thin screen's end that fades (counted by half) at most 3/2 (the half,
        or on a term's boundary times |takes - hidden| with hidden in [0, 1], times 2
        with hidden 1/4 where the corner's other edge crosses the path's other edge more:
        2 x 3/4), and near or past a fading end at most :func:`along_edge_bounds` with the
        tail's own fades (twice the fade at a thin screen's end that the path does not
        pass), its integrals' argument per metre sin^2 sqrt(k / (pi kL)) at least that
        at the largest kL. A reflection's term takes its face's factor (the head's: the tail
        takes it again only where it turns a side). The tail's merges of a face's
        reflection into the incident wave (_merge, also with _beyond_faces) never raise
        the sum of the waves' magnitudes, and the second edge's waves are halved where
        the path runs along a face. |common| is |amplitude| times the spreading, the two
        wedge prefactors and the loss along a face; the phase has magnitude 1."""
        k = self.wavenumber[None, :, :]
        r0, r1, r2, distance = head["r0"], head["r1"], head["r2"], head["distance"]
        n1, n2, sin1, sin2, qa = head["n1"], head["n2"], head["sin1"], head["sin2"], head["qa"]
        along = r0 + r1
        grow = (along * (r1 + r2) / (r1 * distance))[:, None, None]
        kl1, kl2 = head["kl1"] * grow, head["kl2"] * grow
        rho_e = head["rho_e"]
        spreading = np.sqrt(rho_e / (r2 * (rho_e + r2)))
        if self.edge_paths:
            curved = 1.0 + r0 * (qa / r1 + (1.0 - qa) / (r1 + r2))
            back1 = r0 * curved * (r1 + r2) ** 2 * sin1**2 / distance**2
            back2 = r2 * along * sin2**2 / (along + r2)
            kl1 = np.sqrt(kl1 * k * back1[:, None, None])
            kl2 = np.sqrt(kl2 * k * back2[:, None, None])
            spreading = np.sqrt(
                np.sqrt(along / (r2 * (along + r2))) * np.sqrt((r1 + r2) / (r0 * (r1 + r2 + r0)))
            ) * np.sqrt(np.sqrt(r0 * (r0 + r1) / (r2 * (r2 + r1))))
        sums = []
        for at, (n, phi, phi_before, kl, sin, factors, e) in enumerate(
            (
                (n1, head["phi_21"], head["phi_s1"], kl1, sin1, head["factors1"], head["e1"]),
                (n2, head["phi_r2"], head["phi_12"], kl2, sin2, head["factors2"], head["e2"]),
            )
        ):
            terms = term_bounds(n, _term_angles(n, phi, phi_before), kl)
            share = np.ones(kl.shape)
            share[head["at_end"][at][0]] = 1.5
            if head["lines"] is not None:
                t, t_line, reach, past = head["lines"][at]
                fades, length = self.fades[e] > 0.0, self.edges.length[e]
                near = (fades[:, 0] & (t < reach)) | (fades[:, 1] & (length - t < reach))
                fading = np.flatnonzero(near & ~head["at_end"][at][0])
                if len(fading):
                    twice = self.two_fade[e[fading]] & ~past[fading]
                    share[fading] = along_edge_bounds(
                        t_line[fading],
                        length[fading],
                        sin[fading, None, None] ** 2 * k / np.sqrt(np.pi * kl[fading]),
                        np.where(twice, 2.0, 1.0) * fades[fading],
                        reach[fading],
                        closed=self.closed[e[fading]],
                    )
            kept = np.abs(factors)
            sums.append(
                share
                * (terms[:, 0] + terms[:, 1] + terms[:, 3] * kept[:, 0] + terms[:, 2] * kept[:, 1])
            )
        on_face = head["leave"].any(axis=1) | head["graze"].any(axis=1)
        common = (
            np.abs(head["amplitude"])[:, :, None]
            * spreading[:, None, None]
            * np.abs(wedge_prefactor(n1[:, None, None], k, sin1[:, None, None]))
            * np.abs(wedge_prefactor(n2[:, None, None], k, sin2[:, None, None]))
            * np.abs(head["loss"])
        )
        out = common * sums[0] * sums[1] * np.where(on_face, 0.5, 1.0)[:, None, None]
        out *= 1.0 + _BOUND_SLACK
        # A side within the rays' reach of an incident wave's boundary may turn there.
        reach = 2.0 * self.offset
        for n, phi, phi_before, rho_end, rho_edge in (
            (n1, head["phi_21"], head["phi_s1"], head["rho_s1"], head["rho_21"]),
            (n2, head["phi_r2"], head["phi_12"], head["rho_r2"], head["rho_12"]),
        ):
            a = boundary_angles(n, phi, phi_before)[:, 0]
            across = np.abs(a) * rho_end * rho_edge / (rho_end + rho_edge)
            out[(np.abs(a) > _ON_BOUNDARY) & (across <= reach)] = np.inf
        return np.where(np.isnan(out), np.inf, out)

    def _along_faces(self, factors1, factors2, e1, e2, leave, graze, distance) -> np.ndarray:
        """(C, B, M) the boundary loss F(w) of the paths over two edges that run along a
        face between them (``leave`` at the first edge ``e1``, ``graze`` at the second
        ``e2``, (C, 2)), 1 for the others; and the factors ``factors1`` and ``factors2``
        (C, 2, B, M) of the reflections off those faces set in place to the specular
        share of their scattering alone, as on a rigid face. The first edge's wave runs
        to the second along the face at grazing incidence, where over a locally reacting
        face it is the spherical wave's (Weyl-van der Pol), 2 F(w) = 1 + Q times the
        free one over the way ``distance`` (C,) along it
        (:func:`~acoustic_spaces.engine.coherent.ground_wave_factors`), and over a rigid one
        twice the free one; not the plane wave's, whose R = -1 at grazing incidence
        would cancel it. So the edges' coefficients take the face as rigid, and the
        whole path F(w), once for a plane both edges' faces lie in, in every band. The
        way is the whole way from one edge to the other, also where the face covers
        only part of it (it ends before the other edge, which merely lies in its plane)."""
        edges, model = self.edges, self.model
        loss = np.ones((len(e1), *self.wavenumber.shape), dtype=complex)

        def plane_normal(edge, faces):
            plane = np.where(faces[:, 0], edges.plane[edge, 0], edges.plane[edge, 1])
            return np.where(faces.any(axis=1)[:, None], model.plane_normal[plane], 0.0)

        same = np.abs(np.einsum("ij,ij->i", plane_normal(e1, leave), plane_normal(e2, graze)))
        once = graze & (same < 1.0 - 1e-9)[:, None]  # not the plane the first edge leaves on
        for factors, edge, faces, lose in (
            (factors1, e1, leave, leave),
            (factors2, e2, graze, once),
        ):
            self._specular_along(factors, edge, faces)
            rows, side = np.nonzero(lose)
            if len(rows):
                face = edges.face[edge[rows], side]
                loss[rows] *= 0.5 * (1.0 + ground_wave_factors(model, face, distance[rows]))
        return loss

    def _specular_along(self, factors, edge, faces, rows=None) -> None:
        """Set the factors ``factors`` (C, 2, B, M) of the reflections off the faces of
        ``edge`` (C,) that the paths run along (``faces``, C, 2; :meth:`_along_faces`) to
        the specular share of their scattering alone, in place; of the paths ``rows``
        only, where given."""
        if rows is not None:
            mine = np.zeros(len(edge), dtype=bool)
            mine[rows] = True
            faces = faces & mine[:, None]
        rows, side = np.nonzero(faces)
        face = self.edges.face[edge[rows], side]
        factors[rows, side] = np.sqrt(1.0 - self.model.scattering[face])[..., None]

    def _alone(self, single, e1, e2, phi_1, phi_2, leave, graze):
        """(C, 3) each for the waves at the first edge and at the second (the incident
        wave and the reflections off face 0 and face n): the index in ``single`` of the
        path over the other edge alone that the geometric wave continues, or -1."""
        count = len(e1)
        has1 = np.full((count, 3), -1, dtype=np.int64)
        has2 = np.full((count, 3), -1, dtype=np.int64)
        if single is None:
            return has1, has2
        c, plane, n = single["c"], self.edges.plane, self.edges.wedge
        planes = len(self.model.plane_normal) + 1

        def key(edge, kind, through):
            return (np.asarray(edge) * 4 + kind) * planes + np.asarray(through) + 1

        known = key(c["edge"], c["kind"], c["plane"])
        # Without edge_paths not the paths past the ends of their edges, which only fade
        # out there; with it those too, as the paths over two edges that continue them
        # fade out there alike (_pair_waves).
        if not self.edge_paths:
            past = (c["t_k"] < 0.0) | (c["t_k"] > self.edges.length[c["edge"]])
            known = np.where(past, -1, known)
        order = np.argsort(known)
        ranked = known[order]

        def find(edge, kind, through):
            wanted = key(edge, kind, through)
            at = np.minimum(np.searchsorted(ranked, wanted), len(ranked) - 1)
            return np.where(ranked[at] == wanted, order[at], -1)

        # The source's wave reaches the second edge, or its reflection off a face of the
        # first does (the source in front of that face).
        front = _in_front_of_faces(n[e1], phi_1, leave)
        has1[:, 0] = find(e2, 0, -1)
        has1[:, 1] = np.where(front[:, 1], find(e2, 1, plane[e1, 0]), -1)
        has1[:, 2] = np.where(front[:, 2], find(e2, 1, plane[e1, 1]), -1)
        # The first edge's wave reaches the listener, or off a face of the second.
        front = _in_front_of_faces(n[e2], phi_2, graze)
        has2[:, 0] = find(e1, 0, -1)
        has2[:, 1] = np.where(front[:, 1], find(e1, 2, plane[e2, 0]), -1)
        has2[:, 2] = np.where(front[:, 2], find(e1, 2, plane[e2, 1]), -1)
        return has1, has2

    def _edge_pairs(self) -> np.ndarray:
        """(P, 2) ordered pairs of edges each with part of the other in its open side,
        not on one line."""
        if self._edge_pair_cache is None:
            edges = self.edges
            count = len(edges)
            tolerance = _TOLERANCE * self.size
            found = []
            for i in range(count):
                others = np.delete(np.arange(count), i)
                index = np.full(len(others), i)
                parts = [edges.frame(index, end[others]) for end in (edges.start, edges.end)]
                seen = np.zeros(len(others), dtype=bool)
                line = np.ones(len(others), dtype=bool)
                for _, rho, _, inside in parts:
                    seen |= inside & (rho > tolerance)
                    line &= rho <= tolerance
                found.append(np.column_stack([index, others])[seen & ~line])
            pairs = np.concatenate(found) if found else np.zeros((0, 2), dtype=np.int64)
            # Both ways round.
            mark = np.zeros((count, count), dtype=bool)
            mark[pairs[:, 0], pairs[:, 1]] = True
            self._edge_pair_cache = pairs[mark[pairs[:, 1], pairs[:, 0]]].astype(np.int64)
        return self._edge_pair_cache

    def _emit(self, listener, found: dict, floor: float | None, max_delay_s: float, rows=None):
        """The paths in ``found`` (from :meth:`_single` or :meth:`_double`) that carry
        at least ``floor`` in some band (all of them with None; or those of ``rows``,
        whatever they carry) and arrive by ``max_delay_s``, and their rows there. With
        edge_paths the floor is a fade: the paths keep the share of their energy
        :func:`floor_weights` gives, those that keep some."""
        energy, distance = found["energy"], found["distance"]
        bands = self.model.absorption.shape[1]
        keep = distance / self.speed_of_sound <= max_delay_s
        weight = None
        if rows is not None:
            keep &= np.isin(np.arange(len(distance)), rows)
        elif floor is not None and self.edge_paths:
            weight = floor_weights(energy, floor)
            keep &= weight > 0.0
        elif floor is not None:
            keep &= energy.max(axis=1) >= floor
        idx = np.flatnonzero(keep)
        if len(idx) == 0:
            return EarlyReflections.empty(bands), idx
        arrival = found["last"][idx] - listener
        arrival /= np.maximum(np.linalg.norm(arrival, axis=1), 1e-300)[:, None]
        spectrum = found["spectrum"]
        return EarlyReflections(
            order=found["order"][idx],
            delay_s=distance[idx] / self.speed_of_sound,
            distance_m=distance[idx],
            direction=arrival,
            energy=(energy[idx] if weight is None else energy[idx] * weight[idx, None]).reshape(
                len(idx), bands
            ),
            points=[np.vstack([self.source, *found["corners"](i), listener]) for i in idx],
            faces=[found["faces"](i) for i in idx],
            edge=found["edge"][idx].astype(np.int64),
            spectrum=None if spectrum is None else spectrum[idx],
            cosines=[] if spectrum is None else [found["cosines"](i) for i in idx],
        ), idx

    def _specular(self, listener: np.ndarray, paths: EarlyReflections, c: dict):
        """(C, 3) index in ``paths`` of the specular path of each term's wave (the
        incident wave and the reflections off face 0 and face n), or -1 (also where the
        wave comes from behind its face: a reflection off a face needs the wave to come
        from in front of it); (C, 3, 3) the image of the source each wave comes from and
        (C, 3) its order. A wave's path is the one with its image that reflects off its
        planes, or one with its image that does not carry its faces (:func:`_match`)."""
        model, edges = self.model, self.edges
        count = len(c["edge"])
        out = np.full((count, 3), -1, dtype=np.int64)
        points = np.zeros((count, 3, 3))
        reflections = np.zeros((count, 3), dtype=np.int64)
        # A path through a wall is not the geometric wave a term continues.
        specular = np.flatnonzero((paths.edge < 0) & (paths.crossings == 0))
        images = _image_sources(listener, paths)[specular]
        orders = paths.order[specular]
        hit, known = _planes_hit(model, paths, specular, 3)
        kind, plane, plane2 = c["kind"], c["plane"], c["plane2"]
        base = np.broadcast_to(self.source, (count, 3)).copy()
        has_plane = kind > 0
        base[has_plane] = model.mirror(base[has_plane], plane[has_plane])
        both = kind == 3  # and off the listener's plane last
        tolerance = 1e-6 * self.size
        for column, wedge_face in ((0, None), (1, 0), (2, 1)):
            if wedge_face is None:
                image, order = base.copy(), has_plane.astype(np.int64)
                off = _wave_planes(model, c)
            else:
                face_plane = edges.plane[c["edge"], wedge_face]
                off = _wave_planes(model, c, face_plane)
                image = base.copy()
                # Reflection off the wedge face after the plane (source side image),
                # or before it (listener side image).
                after = kind != 2
                image[after] = model.mirror(base[after], face_plane[after])
                before = kind == 2
                if before.any():
                    first = model.mirror(
                        np.broadcast_to(self.source, (int(before.sum()), 3)), face_plane[before]
                    )
                    image[before] = model.mirror(first, plane[before])
                order = has_plane.astype(np.int64) + 1
            if both.any():
                image[both] = model.mirror(image[both], plane2[both])
                order = order + both.astype(np.int64)
            points[:, column], reflections[:, column] = image, order
            if len(specular):
                out[:, column] = _match(
                    image, order, images, orders, specular, tolerance, (off, hit, known)
                )
        # A reflection off a face needs the wave to come from in front of it: on a free
        # edge both faces' images are the same point, and only one side is in front.
        front = _in_front_of_faces(edges.wedge[c["edge"]], c["phi_s"])
        return np.where(front, out, -1), points, reflections

    def _own_paths(self, listener, c: dict, found, dark) -> None:
        """Set to -1, in ``found`` (C, 3, from :meth:`_specular`), the specular path of
        the incident wave of each term on the ``dark`` side of its boundary (C,) where it
        is not the term's geometric wave, as the edge fade decides it. A reflection off a
        plane before the edge (kind 1) and one after it (kind 2) come from the same image
        of the source, but the path is the dark term's only where the line through it
        (from that image to the listener, or from the source to the listener's image)
        comes nearest to the edge on the term's side of the plane: past it (kind 1) or
        before it (kind 2). Behind a barrier on a rigid ground the term of the path over
        the top with the reflection off the ground after it was left out where the
        reflection before it was found."""
        model, edges, kind = self.model, self.edges, c["kind"]
        rows = np.flatnonzero(dark & ((kind == 1) | (kind == 2)) & (found[:, 0] >= 0))
        # An edge along the plane's normal is its own image in it: there the term's point
        # lies on the edge, on its side of the plane.
        normal = model.plane_normal[c["plane"][rows]]
        tilted = np.abs(np.einsum("ij,ij->i", normal, edges.direction[c["edge"][rows]]))
        rows = rows[tilted <= 1.0 - 1e-9]
        if not len(rows):
            return
        edge, plane = c["edge"][rows], c["plane"][rows]
        normal, offset = model.plane_normal[plane], model.plane_offset[plane]
        before = kind[rows] == 2
        start = np.broadcast_to(self.source, (len(rows), 3)).copy()
        end = np.broadcast_to(listener, (len(rows), 3)).copy()
        start[~before] = model.mirror(start[~before], plane[~before])
        end[before] = model.mirror(end[before], plane[before])
        closest = _closest(start, end, edges, edge)
        # The side of the plane away from the image across it; on the plane itself, the
        # leg after it.
        image = np.where(before[:, None], end, start)
        away = np.sign(offset - np.einsum("ij,ij->i", normal, image))
        at = (np.einsum("ij,ij->i", normal, closest) - offset) * away
        mine = np.where(before, at > 0.0, at >= 0.0)
        found[rows[~mine], 0] = -1


def _past_face(model: TraceModel, edges: Edges, edge, phi, phi_source, hearer, tolerance):
    """(C,) whether the listener side of each path over ``edge`` (C,), at ``phi`` (C,)
    round it from face 0, lies exactly in the plane of face 0 or face n seen along the
    edge (phi 0 or n pi) with the source side, at ``phi_source``, in the plane of that
    face too, and the path's listener ``hearer`` (C, 3) is not on that face of the edge
    (:func:`_on_own_face`, within ``tolerance``) but beyond it. The straight way between
    the source and the listener sides then runs in the face's plane past the face;
    where its path is not found the listener side lies behind the face
    (:meth:`EdgeDiffraction._in_front`). A listener on the face (its edges included)
    has only the side in front of it. Another face in that plane, such as the wall of
    a second building in line with the first, lies beyond the edge's face as the open
    ground does. The listener itself is tested, not its image where a reflection
    follows the edge: mirrored with the face in a plane across it (the ground under a
    wall), it lies on the face's image exactly where it lies on the face."""
    pi, on, n = np.pi, _ON_BOUNDARY, edges.wedge[edge]
    first = (phi <= on) & ((phi_source <= on) | (np.abs(phi_source - pi) <= on))
    last = (phi >= n * pi - on) & (
        (phi_source >= n * pi - on) | (np.abs(phi_source - (n - 1.0) * pi) <= on)
    )
    out = first | last
    for row in np.flatnonzero(out):
        side = 0 if first[row] else 1
        out[row] = not _on_own_face(model, edges, int(edge[row]), side, hearer[row], tolerance)
    return out


def _on_own_face(
    model: TraceModel, edges: Edges, edge: int, side: int, point: np.ndarray, tolerance: float
) -> bool:
    """Whether ``point`` lies on face 0 (``side`` 0) or face n (1) of ``edge``, its edges
    included, within ``tolerance``: in the face's plane, on the solid faces there that
    the face is joined to through shared corners (the triangles of a wall or a roof),
    not on another face in that plane (the wall of another building in line with it)."""
    face = int(edges.face[edge, side])
    if face < 0:
        face = int(edges.face[edge, 0])
    plane = int(model.face_plane[face])
    gap = float(model.plane_normal[plane] @ point) - float(model.plane_offset[plane])
    if abs(gap) > tolerance:
        return False
    faces = np.asarray(model.room.mesh.faces)
    candidates = np.flatnonzero((model.face_plane == plane) & ~model.transparent)
    if face not in candidates:
        candidates = np.append(candidates, face)
    corners = faces[candidates].reshape(-1)
    triangle = np.repeat(np.arange(len(candidates)), faces.shape[1])
    order = np.argsort(corners, kind="stable")
    shared = corners[order][1:] == corners[order][:-1]
    joined = _components(len(candidates), triangle[order][:-1][shared], triangle[order][1:][shared])
    own = candidates[joined == joined[np.flatnonzero(candidates == face)[0]]]
    vertices = np.asarray(model.room.mesh.vertices, dtype=float)
    return _on_triangles(np.asarray(point, dtype=float), vertices[faces[own]], tolerance)


def _subset(part: dict, keep: np.ndarray) -> dict:
    """The rows ``keep`` of each array in ``part``."""
    return {key: value[keep] for key, value in part.items()}


def _closest(start, end, edges, edge) -> np.ndarray:
    """(n, 3) the points of the lines from ``start`` to ``end`` (n, 3) nearest to the
    lines of ``edges`` ``edge`` (n,); ``start`` where they are parallel."""
    line = end - start
    u = edges.direction[edge]
    w = start - edges.start[edge]
    along = np.einsum("ij,ij->i", line, u)
    square = np.einsum("ij,ij->i", line, line)
    across = square - along**2  # |line|^2 sin^2 of the angle between them
    usable = across > 1e-12 * np.maximum(square, 1e-300)
    s = (along * np.einsum("ij,ij->i", u, w) - np.einsum("ij,ij->i", line, w)) / np.where(
        usable, across, 1.0
    )
    return start + np.where(usable, s, 0.0)[:, None] * line


def _waves(
    n, phi, phi_source, kl, lit, reflection, rows=None, shares=None, turned=None
) -> np.ndarray:
    """(C, 3, B, M) the terms of the incident wave and of the reflections off face 0 and
    face n of C edges, for wave numbers times distance parameters ``kl`` (C, B, M); their
    faces reflect by ``reflection`` (C, 2, B, M). The edges ``rows`` give each of their
    four terms by ``shares`` (R, 4, B, M, :func:`along_edge`). The terms ``turned`` (C,
    4) marks are taken on the other side of their boundaries (:func:`wedge_terms`)."""
    terms = wedge_terms(
        n[:, None, None],
        phi[:, None, None],
        phi_source[:, None, None],
        kl,
        lit[:, None, None, :],
        None if turned is None else turned[:, None, None, :],
    )
    if shares is not None:
        terms[rows] *= np.moveaxis(shares, 1, -1)
    return np.stack(
        [
            terms[..., 0] + terms[..., 1],
            terms[..., 3] * reflection[:, 0],
            terms[..., 2] * reflection[:, 1],
        ],
        axis=1,
    )


def _ways(edges: Edges, e1, e2, phi_21, rho_21, phi_12, rho_12, n1, n2, tolerance):
    """For paths over the edges ``e1`` and then ``e2`` (C,): the path each way along the
    faces between them belongs to (W,), and the side of the plane that way runs along
    (W, 3), a unit vector across it, or 0 where the path does not lie in the plane of
    faces of both edges. Along that plane a path runs on the side of the faces it leaves
    along and meets: on the open side of a face of an edge that is not a screen, and on
    either side of a screen, both faces of which lie in the plane. A path along a screen
    from one of its ends to another (two screens) runs along each of its faces, two
    ways: the first along face 0 of the first edge, the second (rows from C on) along
    the other face."""
    leave = _on_faces(phi_21, rho_21, n1, tolerance)
    graze = _on_faces(phi_12, rho_12, n2, tolerance)
    along = leave.any(axis=1) & graze.any(axis=1)
    screen1, screen2 = np.isclose(n1, 2.0), np.isclose(n2, 2.0)

    def open_side(edge, n, faces):
        # Face 0's open side is its normal; face n's is at n pi - pi / 2 round the edge.
        turn = (n * np.pi - 0.5 * np.pi)[:, None]
        other = np.cos(turn) * edges.along[edge] + np.sin(turn) * edges.normal[edge]
        return np.where(faces[:, 1:], other, edges.normal[edge])

    side = np.where(
        (screen1 & ~screen2)[:, None], open_side(e2, n2, graze), open_side(e1, n1, leave)
    )
    side[~along] = 0.0
    two = np.flatnonzero(along & screen1 & screen2)
    return np.concatenate([np.arange(len(e1)), two]), np.concatenate([side, -side[two]])


def _on_faces(phi, rho, n, tolerance) -> np.ndarray:
    """(C, 2) whether points ``phi`` round edges open over ``n`` pi, ``rho`` from them,
    lie on the plane of face 0 or of face n (only face 0 for both)."""
    out = np.column_stack([phi * rho <= tolerance, (np.pi * n - phi) * rho <= tolerance])
    out[:, 1] &= ~out[:, 0]
    return out


def _beyond_faces(phi, rho, n, tolerance) -> np.ndarray:
    """(C, 2) whether points ``phi`` round edges open over ``n`` pi, ``rho`` from them,
    lie in the plane of face 0 or of face n on the far side of the edge from the face."""
    return np.column_stack(
        [
            np.abs(phi - np.pi) * rho <= tolerance,
            np.abs(phi - (n - 1.0) * np.pi) * rho <= tolerance,
        ]
    )


def _merge(waves: np.ndarray, faces: np.ndarray) -> None:
    """Add the reflection off face 0 or face n into the incident wave where ``faces``
    (C, 2) says the two are one wave, in place."""
    for face in (0, 1):
        rows = np.flatnonzero(faces[:, face])
        waves[rows, 0] += waves[rows, face + 1]
        waves[rows, face + 1] = 0.0


def _share(kl: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """(C, 3, B, M) |F(X)| of each wave's boundary, ``angle`` (C, 3) away."""
    x = 2.0 * kl[:, None] * np.sin(0.5 * angle)[..., None, None] ** 2
    return np.abs(transition(x))


def _continued(kl, angle, lit, wavenumber, slice_hz, speed_of_sound) -> np.ndarray:
    """(C, 3, B, M) how much of each wave's term continues the geometric wave of its
    boundary, ``angle`` (C, 3) away, on its ``lit`` side or not, in bands of wave
    numbers ``wavenumber`` (B, M) that stand for slices ``slice_hz`` (B,) wide, for those
    times the distance parameter ``kl`` (C, B, M); the rest of it, s = sqrt(1 - c^2), is
    part of the edge's diffracted wave. On the lit side, where the term adds to the wave,
    c is its coherence with it over the band: the magnitude of the band's mean of
    exp(-jkd) sinc(w d / speed_of_sound), with d = X / k how much farther the term goes
    than the wave (X the argument of its transition function, k d near the boundary) and
    w the slice. On the dark side, where it stands in for the wave, which is gone,
    s = |F(X)|, 0 on the boundary and 1 well off it. The same at each of the band's
    frequencies on the lit side."""
    x = 2.0 * kl[:, None] * np.sin(0.5 * angle)[..., None, None] ** 2
    fade = np.sinc(slice_hz[:, None] * (x / wavenumber) / speed_of_sound)
    coherence = np.abs(np.mean(np.exp(-1j * x) * fade, axis=-1, keepdims=True))
    dark = np.sqrt(np.maximum(1.0 - np.abs(transition(x)) ** 2, 0.0))
    return np.where(np.asarray(lit)[..., None, None], np.minimum(coherence, 1.0), dark)


def _phase_curvature(n, phi, phi_source, kl, reflection, angle) -> np.ndarray:
    """(C, B, M) the second derivative of the phase of an edge's diffracted wave (all its
    terms) with respect to the angle round the edge, at ``phi``: by finite differences
    on the side of the nearest boundary (``angle`` (C, 3) away) that ``phi`` is on,
    where the diffracted wave alone jumps; closer to it than two steps, as it is two
    steps away, so that it changes smoothly up to the boundary."""
    rows = np.arange(len(phi))
    nearest = np.argmin(np.abs(angle), axis=1)
    near = angle[rows, nearest]
    clear = np.abs(near)[:, None, None]
    step = 0.05 / np.sqrt(1.0 + kl)
    # How each boundary's angle changes with phi: the incident wave's, then the
    # reflections' off face 0 and face n.
    slope = np.column_stack([-np.sign(phi - phi_source), -np.ones(len(phi)), np.ones(len(phi))])
    away = np.where(near >= 0.0, 1.0, -1.0) * slope[rows, nearest]
    away = np.where(away == 0.0, 1.0, away)[:, None, None]
    centre = phi[:, None, None] + away * (np.maximum(clear, 2.0 * step) - clear)
    values = []
    for offset in (-1.0, 0.0, 1.0):
        at = centre + offset * away * step
        terms = wedge_terms(n[:, None, None], at, phi_source[:, None, None], kl)
        values.append(
            terms[..., 0]
            + terms[..., 1]
            + terms[..., 3] * reflection[:, 0]
            + terms[..., 2] * reflection[:, 1]
        )
    with np.errstate(divide="ignore", invalid="ignore"):
        bend = (np.angle(values[2] / values[1]) - np.angle(values[1] / values[0])) / step**2
    return np.nan_to_num(bend, nan=0.0, posinf=0.0, neginf=0.0)


def _shortest(
    a,
    d1,
    b,
    d2,
    source,
    listener,
    iterations: int = 50,
    tolerance: float = 0.0,
    lengths=None,
    separately: bool = False,
):
    """Where along the lines a + t1 d1 and b + t2 d2 the shortest path from ``source``
    over the first line and the second to ``listener`` touches them, and whether that
    was found: the length is convex in (t1, t2), and Newton's method with a step halved
    until the length does not grow finds its minimum.

    The rows start from the points nearest the middle of ``source`` and ``listener`` and
    take their steps together, one each time round: ``iterations`` of them, or fewer, the
    last being the one before which every row's slopes were below 1e-12. A step that
    makes the path longer is halved until it does not, at most 30 times; the halvings
    are tried all at once. A row that a step leaves where it was, bit for bit, takes no
    more steps (each would leave it there). The rows whose shortest path runs through, or
    within ``tolerance`` of, the point where the lines meet, such that the caller turns
    it down found or not (:func:`_at_meeting`; ``lengths``, the lines' ends, as there),
    are not solved for: they keep their starting points and are not found, and while
    there are any, every step is taken, as when they are solved for: their slopes do not
    fall below 1e-12 there (at a kink they cannot; with a leg between the lines no
    longer than ``tolerance``, its rounding keeps them above, unless the lines' points
    are within about 1e4 ``tolerance`` of the origin). A row given more than once, bit
    for bit, is solved for once: each time it would take the same steps.

    So a row takes steps until the slopes of every row solved with it are below 1e-12,
    and its last bits depend on which rows those are. With ``separately`` the slopes stop
    no row: each row takes steps until one leaves it where it was, bit for bit, or
    ``iterations`` of them, as every row does without ``separately`` while there are rows
    not solved for. Each step of a row is worked out from its own lines, source and
    listener only, so a row then comes out bit for bit the same whichever rows are solved
    with it, alone too."""
    shape = np.broadcast(a, d1, b, d2, source, listener).shape
    a, d1, b, d2, source, listener = (
        np.ascontiguousarray(np.broadcast_to(value, shape), dtype=float)
        for value in (a, d1, b, d2, source, listener)
    )
    count = len(a)
    ends = None
    if lengths is not None:
        ends = tuple(np.broadcast_to(np.asarray(v, dtype=float), (count,)) for v in lengths)
    given = np.column_stack([a, d1, b, d2, source, listener, *(ends or ())])
    _, first, inverse = np.unique(
        given.view(np.int64), axis=0, return_index=True, return_inverse=True
    )
    if len(first) < count:
        inverse = inverse.reshape(-1)
        some = (a, d1, b, d2, source, listener)
        t1, t2, found = _shortest(
            *(value[first] for value in some),
            iterations=iterations,
            tolerance=tolerance,
            lengths=None if ends is None else tuple(v[first] for v in ends),
            separately=separately,
        )
        return t1[inverse], t2[inverse], found[inverse]

    def legs(t1, t2, rows):
        p1 = a[rows] + t1[:, None] * d1[rows]
        p2 = b[rows] + t2[:, None] * d2[rows]
        return p1 - source[rows], p2 - p1, listener[rows] - p2

    def length(t1, t2, rows):
        return sum(np.linalg.norm(x, axis=1) for x in legs(t1, t2, rows))

    middle = 0.5 * (source + listener)
    t1 = np.einsum("ij,ij->i", middle - a, d1)
    t2 = np.einsum("ij,ij->i", middle - b, d2)
    cross = np.einsum("ij,ij->i", d1, d2)
    left_out = _at_meeting(a, d1, b, d2, source, listener, tolerance, lengths)
    slopes = np.full(len(t1), np.inf)
    halvings = np.ldexp(1.0, -np.arange(1, 30))
    moving = np.flatnonzero(~left_out)
    for _ in range(iterations):
        if not len(moving):
            break
        rows = moving
        start1, start2 = t1[rows], t2[rows]
        u, v, w = legs(start1, start2, rows)
        r0, r1, r2 = (np.maximum(np.linalg.norm(x, axis=1), 1e-300) for x in (u, v, w))
        u1, v1 = np.einsum("ij,ij->i", d1[rows], u) / r0, np.einsum("ij,ij->i", d1[rows], v) / r1
        v2, w2 = np.einsum("ij,ij->i", d2[rows], v) / r1, np.einsum("ij,ij->i", d2[rows], w) / r2
        g1, g2 = u1 - v1, v2 - w2
        # Lines that meet draw the path to where they meet, and the curvature there
        # grows without bound (beyond the largest number: no step is solved for, and the
        # path, with no length between the lines, is turned down).
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            h11 = (1.0 - u1**2) / r0 + (1.0 - v1**2) / r1
            h22 = (1.0 - v2**2) / r1 + (1.0 - w2**2) / r2
            h12 = -(cross[rows] - v1 * v2) / r1
            det = h11 * h22 - h12**2
            solve = det > 1e-12 * np.maximum(h11 * h22, 1e-300)
            s1 = np.where(solve, -(h22 * g1 - h12 * g2) / det, -g1 / np.maximum(h11, 1e-12))
            s2 = np.where(solve, -(h11 * g2 - h12 * g1) / det, -g2 / np.maximum(h22, 1e-12))
        limit = (r0 + r1 + r2) * (1.0 + 1e-15)
        scale = np.ones(len(rows))
        longer = np.flatnonzero(length(start1 + s1, start2 + s2, rows) > limit)
        if len(longer):
            # The step halved once, twice, ... 29 times: the first that does not make the
            # path longer, else the step halved 30 times.
            half1 = (start1[longer, None] + halvings * s1[longer, None]).ravel()
            half2 = (start2[longer, None] + halvings * s2[longer, None]).ravel()
            halved = length(half1, half2, np.repeat(rows[longer], len(halvings)))
            still_longer = halved.reshape(len(longer), len(halvings)) > limit[longer, None]
            scale[longer] = np.where(
                still_longer.all(axis=1),
                0.5 * halvings[-1],
                halvings[still_longer.argmin(axis=1)],
            )
        t1[rows], t2[rows] = start1 + scale * s1, start2 + scale * s2
        slopes[rows] = np.maximum(np.abs(g1), np.abs(g2))
        moving = rows[(t1[rows] != start1) | (t2[rows] != start2)]
        if not separately and np.all(slopes < 1e-12):
            break
    found = np.zeros(len(t1), dtype=bool)
    rows = np.flatnonzero(~left_out)
    u, v, w = legs(t1[rows], t2[rows], rows)
    r0, r1, r2 = (np.maximum(np.linalg.norm(x, axis=1), 1e-300) for x in (u, v, w))
    g1 = np.einsum("ij,ij->i", d1[rows], u) / r0 - np.einsum("ij,ij->i", d1[rows], v) / r1
    g2 = np.einsum("ij,ij->i", d2[rows], v) / r1 - np.einsum("ij,ij->i", d2[rows], w) / r2
    found[rows] = np.maximum(np.abs(g1), np.abs(g2)) < 1e-8
    return t1, t2, found


def _at_meeting(a, d1, b, d2, source, listener, tolerance: float, lengths=None) -> np.ndarray:
    """Whether the shortest path from ``source`` over the lines a + t1 d1 and b + t2 d2
    (d1 and d2 of unit length) to ``listener`` runs through, or within ``tolerance`` of,
    the point where they meet, such that EdgeDiffraction._pair_geometry turns it down
    whether it is found or not. ``lengths`` (two arrays, or None for lines without
    ends) are where the lines end: at t = 0 and t = length.

    Where the lines meet, at X, a step dt1 along the first line and dt2 along the second
    changes the length by g1 dt1 + g2 dt2 + |dt2 d2 - dt1 d1|: the legs to ``source``
    and ``listener`` by the first two, with g1 = d1.(X - source) / |X - source| and
    g2 = -d2.(listener - X) / |listener - X|, and the leg between by the last. With
    c = alpha d1 + beta d2 such that c.d1 = g1 and c.d2 = -g2, the first two are
    c.(dt1 d1 - dt2 d2): where c is shorter than 1 every step makes the path longer, and
    the length is least at X. It has a kink there, which Newton's method
    (:func:`_shortest`) does not find, and its slopes never get below 1e-12. Where the
    lines pass a distance ``delta`` apart, the length is least where the leg between
    them is delta / sqrt(1 - |c|^2) long (to first order in delta; the legs to
    ``source`` and ``listener`` curving make it shorter), and it is found there. Where
    that is no longer than ``tolerance`` the path is turned down: its leg between the
    lines, and each line's distance from the other's point, are no longer than
    ``tolerance``. Unless both its points are moved to an end of their line (within
    ``tolerance`` of it, as _pair_geometry does): Newton's point on each line is within
    ``tolerance`` / sin of X along it (sin of the angle between the lines), so an end
    within ``tolerance`` (1 + 1 / sin) of X is one it may be moved to, and the path
    between two such ends is turned down where they are within ``tolerance`` of each
    other or one is within ``tolerance`` of the other's line.

    A row is taken to be such where: the lines pass within ``tolerance``
    sqrt(1 - |c|^2) of each other; c is shorter than 1 by 1e-6 (for the rounding of
    X); g1 and g2 are not both below 1e-9 (at X itself, with no leg between, they are
    the slopes Newton's method takes, and it could stop there); ``source`` and
    ``listener`` are farther than ``tolerance`` from X; and the path between every two
    ends that Newton's points may be moved to is turned down."""
    cross = np.einsum("ij,ij->i", d1, d2)
    apart = a - b
    along1, along2 = np.einsum("ij,ij->i", d1, apart), np.einsum("ij,ij->i", d2, apart)
    square = 1.0 - cross**2
    crossing = square > 1e-12
    square = np.where(crossing, square, 1.0)
    at1, at2 = (cross * along2 - along1) / square, (along2 - cross * along1) / square
    p1, p2 = a + at1[:, None] * d1, b + at2[:, None] * d2
    meet = 0.5 * (p1 + p2)
    out, back = meet - source, listener - meet
    out_length, back_length = np.linalg.norm(out, axis=1), np.linalg.norm(back, axis=1)
    g1 = np.einsum("ij,ij->i", d1, out) / np.maximum(out_length, 1e-300)
    g2 = -np.einsum("ij,ij->i", d2, back) / np.maximum(back_length, 1e-300)
    alpha = (g1 + cross * g2) / square
    beta = -(g2 + cross * g1) / square
    c = np.linalg.norm(alpha[:, None] * d1 + beta[:, None] * d2, axis=1)
    left_out = (
        crossing
        & (np.linalg.norm(p1 - p2, axis=1) <= tolerance * np.sqrt(np.maximum(1.0 - c**2, 0.0)))
        & (out_length > tolerance)
        & (back_length > tolerance)
        & (c < 1.0 - 1e-6)
        & (np.maximum(np.abs(g1), np.abs(g2)) >= 1e-9)
    )
    if lengths is None:
        return left_out
    reach = tolerance * (1.0 + 1.0 / np.sqrt(square))

    def distance(points, start, direction):
        v = points - start
        return np.linalg.norm(v - np.einsum("ij,ij->i", v, direction)[:, None] * direction, axis=1)

    length1, length2 = (np.broadcast_to(length, at1.shape) for length in lengths)
    for end1 in (np.zeros_like(at1), length1):
        for end2 in (np.zeros_like(at2), length2):
            moved = (np.abs(at1 - end1) <= reach) & (np.abs(at2 - end2) <= reach)
            q1, q2 = a + end1[:, None] * d1, b + end2[:, None] * d2
            turned_down = (
                (np.linalg.norm(q2 - q1, axis=1) <= tolerance)
                | (distance(q2, a, d1) <= tolerance)
                | (distance(q1, b, d2) <= tolerance)
            )
            left_out &= ~moved | turned_down
    return left_out


def _shortest_by_bisection(a, d1, b, d2, source, listener, tolerance: float = 0.0, lengths=None):
    """:func:`_shortest` by bisection, for where Newton's method stops at the point
    where the lines meet (the length has a kink there): from each point of the first
    line the shortest path over the second line to ``listener`` is straight once
    unfolded about that line, and the whole length is convex along the first line, so
    the point where its slope there changes sign is bisected for (from an interval
    round the point nearest the middle of ``source`` and ``listener``, widened until
    the slope changes sign in it), and the second line is touched where the unfolded
    path crosses it. Whether each was found is judged as there. The rows that
    :func:`_shortest` leaves out (:func:`_at_meeting`, with ``tolerance`` and
    ``lengths``) are not sought: t1 and t2 are 0 there, and they are not found."""
    shape = np.broadcast(a, d1, b, d2, source, listener).shape
    lines = [
        np.ascontiguousarray(np.broadcast_to(value, shape), dtype=float)
        for value in (a, d1, b, d2, source, listener)
    ]
    rows = np.flatnonzero(~_at_meeting(*lines, tolerance, lengths))
    a, d1, b, d2, source, listener = (value[rows] for value in lines)

    def over_second(t1):
        p1 = a + t1[:, None] * d1
        along = np.einsum("ij,ij->i", p1 - b, d2)
        out = p1 - b - along[:, None] * d2
        off = np.linalg.norm(out, axis=1)
        out /= np.maximum(off, 1e-300)[:, None]
        rest = np.maximum(np.hypot(far_along - along, off + far_off), 1e-300)
        u = p1 - source
        slope = np.einsum("ij,ij->i", d1, u) / np.maximum(np.linalg.norm(u, axis=1), 1e-300)
        slope += (
            (off + far_off) * np.einsum("ij,ij->i", d1, out) - (far_along - along) * cross
        ) / rest
        t2 = along + (far_along - along) * off / np.maximum(off + far_off, 1e-300)
        return slope, t2

    far_along = np.einsum("ij,ij->i", listener - b, d2)
    far_off = np.linalg.norm(listener - b - far_along[:, None] * d2, axis=1)
    cross = np.einsum("ij,ij->i", d1, d2)
    middle = np.einsum("ij,ij->i", 0.5 * (source + listener) - a, d1)
    low, high = middle - 1.0, middle + 1.0
    for _ in range(100):
        down, up = over_second(low)[0] >= 0.0, over_second(high)[0] <= 0.0
        if not (down.any() or up.any()):
            break
        width = high - low
        low, high = np.where(down, low - width, low), np.where(up, high + width, high)
    for _ in range(200):
        mid = 0.5 * (low + high)
        if np.all((mid == low) | (mid == high)):
            break
        rising = over_second(mid)[0] >= 0.0
        low, high = np.where(rising, low, mid), np.where(rising, mid, high)
    t1 = 0.5 * (low + high)
    t2 = over_second(t1)[1]
    u = a + t1[:, None] * d1 - source
    v = b + t2[:, None] * d2 - (a + t1[:, None] * d1)
    w = listener - (b + t2[:, None] * d2)
    r0, r1, r2 = (np.maximum(np.linalg.norm(x, axis=1), 1e-300) for x in (u, v, w))
    g1 = np.einsum("ij,ij->i", d1, u) / r0 - np.einsum("ij,ij->i", d1, v) / r1
    g2 = np.einsum("ij,ij->i", d2, v) / r1 - np.einsum("ij,ij->i", d2, w) / r2
    out1, out2, found = np.zeros(shape[0]), np.zeros(shape[0]), np.zeros(shape[0], dtype=bool)
    out1[rows], out2[rows] = t1, t2
    found[rows] = np.maximum(np.abs(g1), np.abs(g2)) < 1e-8
    return out1, out2, found


def ray_offset(size: float) -> float:
    """How far (m) off an edge, in a model ``size`` metres wide, the rays that test the
    paths over it start: a millionth of the size, but a tenth of a millimetre at most
    and a hundred-millionth of the size at least (six to ten times the least distance
    at which a ray meets a face)."""
    return max(min(_OFFSET * size, _OFFSET_CAP), _OFFSET_FLOOR * size)


def _wave_planes(model: TraceModel, c: dict, face_plane: np.ndarray | None = None) -> np.ndarray:
    """(C, 3) the planes the wave of each of the terms ``c`` (:meth:`EdgeDiffraction._combos`)
    reflects off, as ``model``'s :attr:`~acoustic_spaces.engine.model.TraceModel.geometric_plane`
    has them (one for the planes that lie in one place, whichever way they face), in
    rising order after -1 where they are fewer than three: the term's own (one before or
    after its edge, or one before and one after) and, with ``face_plane`` (C,), that
    plane of its wedge's face too."""
    kind = c["kind"]
    out = np.full((len(kind), 3), -1, dtype=np.int64)
    out[kind > 0, 0] = model.geometric_plane[c["plane"][kind > 0]]
    out[kind == 3, 1] = model.geometric_plane[c["plane2"][kind == 3]]
    if face_plane is not None:
        out[:, 2] = model.geometric_plane[face_plane]
    return np.sort(out, axis=1)


def _wave_sequences(edges: Edges, edge: np.ndarray, planes: np.ndarray) -> np.ndarray:
    """(C, 3, 2m + 1) the planes the specular path of each wave (the incident wave, off
    face 0, off face n) of the paths over one edge ``edge`` (C,) reflects off in turn from
    the source, -1 after: those before the edge, the wave's face (none for the incident
    wave) and those after the edge, of ``planes`` (C, 2, m: before the edge from the
    source on and after it, padded with -1)."""
    count, _, m = planes.shape
    out = np.full((count, 3, 2 * m + 1), -1, dtype=np.int64)
    for column in range(3):
        face = np.full((count, 1), -1, dtype=np.int64)
        if column:
            face[:, 0] = edges.plane[edge, column - 1]
        out[:, column] = _packed(np.hstack([planes[:, 0], face, planes[:, 1]]))
    return out


def _in_front_of_faces(n, phi, along=None) -> np.ndarray:
    """(C, 3) whether each wave of the paths over edges with wedges ``n`` (C,), for the
    wave that comes to the edge from ``phi`` (C,) round it from face 0, can be there:
    the incident wave always, the reflection off face 0 where that wave comes from in
    front of face 0 and the one off face n where it comes from in front of face n (on a
    free edge both faces' images are one point, and only one side is in front); with
    ``along`` (C, 2), not off a face the path runs along."""
    phi = np.asarray(phi, dtype=float)
    out = np.column_stack([np.ones(len(phi), dtype=bool), phi < np.pi, phi > (n - 1.0) * np.pi])
    if along is not None:
        out[:, 1:] &= ~along
    return out


def _in_or_behind_faces(n, rho, phi, tolerance) -> np.ndarray:
    """(C, 3) for each wave of the paths over edges with wedges ``n`` (C,), whether the
    point ``phi`` (C,) round the edge from face 0, ``rho`` (C,) from the edge's line, lies
    in or behind the plane of the wave's face, within ``tolerance``, where the edge is a
    solid's: never for the incident wave, nor at a free edge."""
    solid = n < 2.0 - 1e-9
    return np.column_stack(
        [
            np.zeros(len(n), dtype=bool),
            solid & (rho * np.sin(phi) <= tolerance),
            solid & (rho * np.sin(n * np.pi - phi) <= tolerance),
        ]
    )


def _reflections_of(c: dict) -> dict:
    """The reflections of each of the paths over one edge ``c``
    (:meth:`EdgeDiffraction._combos`) before its edge and after it, as the edge fade's
    paths over one edge have them: ``planes`` (C, 2, 1), ``faces`` (C, 2, 1; -1 for none)
    and ``points`` (C, 2, 1, 3)."""
    kind = c["kind"]
    count = len(kind)
    planes = np.full((count, 2, 1), -1, dtype=np.int64)
    faces = np.full((count, 2, 1), -1, dtype=np.int64)
    points = np.zeros((count, 2, 1, 3))
    # Kind 1 reflects before the edge, 2 after it, 3 both (plane, then plane2).
    for side, rows, plane, face, point in (
        (0, (kind == 1) | (kind == 3), "plane", "face", "bounce"),
        (1, kind == 2, "plane", "face", "bounce"),
        (1, kind == 3, "plane2", "face2", "bounce2"),
    ):
        planes[rows, side, 0] = c[plane][rows]
        faces[rows, side, 0] = c[face][rows]
        points[rows, side, 0] = c[point][rows]
    return {"planes": planes, "faces": faces, "points": points}


def _sequences(
    model: TraceModel, paths: EarlyReflections, rows: np.ndarray, width: int
) -> tuple[np.ndarray, np.ndarray]:
    """(len(rows), width) the planes each of the specular paths ``rows`` of ``paths``
    reflects off in turn, from the source on, -1 after; and (len(rows),) whether the
    path carries them: a face for each of its reflections, ``width`` at most."""
    out = np.full((len(rows), width), -1, dtype=np.int64)
    known = np.zeros(len(rows), dtype=bool)
    for at, row in enumerate(rows):
        if row >= len(paths.faces):
            continue
        faces = np.asarray(paths.faces[row], dtype=np.int64)
        if len(faces) == paths.order[row] <= width:
            out[at, : len(faces)] = model.face_plane[faces]
            known[at] = True
    return out, known


def _planes_hit(
    model: TraceModel, paths: EarlyReflections, rows: np.ndarray, width: int
) -> tuple[np.ndarray, np.ndarray]:
    """(len(rows), width) the planes each of the specular paths ``rows`` of ``paths``
    reflects off, as ``model``'s
    :attr:`~acoustic_spaces.engine.model.TraceModel.geometric_plane` has them, in rising
    order after -1 where they are fewer than ``width``, and (len(rows),) whether the
    path carries them: a face for each of its reflections, ``width`` at most."""
    out = np.full((len(rows), width), -1, dtype=np.int64)
    known = np.zeros(len(rows), dtype=bool)
    for at, row in enumerate(rows):
        if row >= len(paths.faces):
            continue
        faces = np.asarray(paths.faces[row], dtype=np.int64)
        if len(faces) == paths.order[row] <= width:
            planes = model.geometric_plane[model.face_plane[faces]]
            out[at, width - len(faces) :] = np.sort(planes)
            known[at] = True
    return out, known


def _match(queries, query_order, images, orders, index, tolerance, planes=None, chunk: int = 4096):
    """For each query point, the index of the image of the same order within
    ``tolerance`` of it, or -1. With ``planes`` (the planes that the queries' waves
    reflect off, as :func:`_wave_planes` gives them, then those of the images' paths
    and whether each carries them, as :func:`_planes_hit` does), the image is one of a
    path off the query's planes, in whatever order, or of a path that does not carry
    its planes: the images of a source right by two surfaces in the one and in the
    other lie within the tolerance of each other."""
    out = np.full(len(queries), -1, dtype=np.int64)
    for begin in range(0, len(queries), chunk):
        q = queries[begin : begin + chunk]
        d = np.linalg.norm(q[:, None, :] - images[None, :, :], axis=2)
        d = np.where(query_order[begin : begin + chunk, None] == orders[None, :], d, np.inf)
        if planes is not None:
            asked, off, known = planes
            same = (asked[begin : begin + chunk, None, :] == off[None, :, :]).all(axis=2)
            d = np.where(same | ~known[None, :], d, np.inf)
        best = np.argmin(d, axis=1)
        hit = d[np.arange(len(q)), best] <= tolerance
        out[begin : begin + chunk] = np.where(hit, index[best], -1)
    return out


def _plane_bounds(model: TraceModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(P, 3) the lowest and highest corner of the box round each plane's faces that are
    not openings, where a reflection off the plane can be (empty boxes, lowest above
    highest, for planes of openings only), and (P,) how far those faces' corners stray
    from the plane at most (faces join a plane within a tolerance)."""
    count = model.plane_count
    low = np.full((count, 3), np.inf)
    high = np.full((count, 3), -np.inf)
    spread = np.zeros(count)
    solid = np.flatnonzero(~model.transparent)
    corners = np.asarray(model.room.mesh.vertices, dtype=float)[model.room.mesh.faces[solid]]
    corners = corners.reshape(-1, 3)
    plane = np.repeat(model.face_plane[solid], 3)
    np.minimum.at(low, plane, corners)
    np.maximum.at(high, plane, corners)
    along = np.einsum("ij,ij->i", corners, model.plane_normal[plane])
    np.maximum.at(spread, plane, np.abs(along - model.plane_offset[plane]))
    return low, high, spread


def _reflecting_pairs(
    model: TraceModel,
    edges: Edges,
    bounds: tuple[np.ndarray, np.ndarray, np.ndarray],
    end: np.ndarray,
    planes: np.ndarray,
    among: np.ndarray,
    offset: float,
    threads: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """The pairs of an edge of ``among`` and a plane of ``planes`` (which ``end`` lies in
    front of) for which a path from the edge to ``end`` can reflect off one of the
    plane's faces, as rows into ``among`` and ``planes``, by edge and then plane: the
    others cannot, and the ray tests of :func:`_reflect` would turn them down.

    The rays start within ``offset`` of a point of the edge (twice that by a very short
    edge), as :meth:`EdgeDiffraction._combos` starts them, and head for ``end``'s image.
    One that starts behind the plane (on the far side from ``end``, beyond where its
    faces stray from it) does not reach it. One from the rest of the edge meets the plane
    at the shadow of its starting point cast from the image, which lies between the
    shadows of the ends of that part of the edge, to within ``4 offset`` plus twice the
    faces' stray, times one plus one over the smaller of the cosines of the rays from
    the image to those ends to the plane's normal: the reflection can only be on a face
    whose box takes in some of that stretch. Pairs whose rays graze the plane, or whose
    image lies too near it for those bounds, are all kept (the native
    ``reflecting_pairs`` does the work)."""
    from acoustic_spaces import _native

    if len(among) == 0 or len(planes) == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    low, high, spread = (np.ascontiguousarray(b[planes]) for b in bounds)
    rows, cols = _native.reflecting_pairs(
        np.ascontiguousarray(edges.start[among]),
        np.ascontiguousarray(edges.end[among]),
        np.ascontiguousarray(model.plane_normal[planes], dtype=float),
        np.ascontiguousarray(model.plane_offset[planes], dtype=float),
        low,
        high,
        spread,
        np.asarray(end, dtype=float),
        float(offset),
        _CULL_GRAZING,
        int(threads),
    )
    return np.asarray(rows, np.int64), np.asarray(cols, np.int64)


def _reaching_pairs(
    model: TraceModel,
    edges: Edges,
    bounds: tuple[np.ndarray, np.ndarray, np.ndarray],
    end: np.ndarray,
    planes: np.ndarray,
    among: np.ndarray,
    sides: tuple[np.ndarray, np.ndarray, np.ndarray],
    max_distance: float,
    tolerance: float,
    offset: float,
    threads: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """For source sides ``sides`` (rows of an edge of ``among``, the position along it and
    the distance from it), the planes of ``planes`` that :func:`_reflecting_pairs` keeps
    for the edge and whose image of ``end`` makes a path over the edge that touches it
    (:func:`_reach`) no further than ``max_distance``, by a little more than the
    exact tests, with the image more than half ``tolerance`` off the edge's line: rows
    into ``sides`` and into ``planes``, by row and then plane."""
    from acoustic_spaces import _native

    low, high, spread = (np.ascontiguousarray(b[planes]) for b in bounds)
    row_edge, t_s, rho_s = sides
    rows, cols = _native.reaching_pairs(
        np.ascontiguousarray(edges.start[among]),
        np.ascontiguousarray(edges.end[among]),
        np.ascontiguousarray(model.plane_normal[planes], dtype=float),
        np.ascontiguousarray(model.plane_offset[planes], dtype=float),
        low,
        high,
        spread,
        np.asarray(end, dtype=float),
        float(offset),
        _CULL_GRAZING,
        np.ascontiguousarray(row_edge, dtype=np.int64),
        np.ascontiguousarray(t_s, dtype=float),
        np.ascontiguousarray(rho_s, dtype=float),
        float(max_distance),
        float(tolerance),
        float(offset),
        int(threads),
    )
    return np.asarray(rows, np.int64), np.asarray(cols, np.int64)


def _reach(kind, length, t_s, rho_s, t_r, rho_r, speed_of_sound, max_delay_s, past=None):
    """Where along the edge a path from a source side at ``t_s``, ``rho_s`` to a listener
    side at ``t_r``, ``rho_r`` makes equal angles with it on both sides, the lengths on
    either side, and whether that point lies on the edge and the path ends by
    ``max_delay_s``. With ``past`` (the fades of the edges' ends, (n, 2), the lowest
    wave number, and (n, 2) whether each end lies in a plane the path reflects off), the
    point may also lie on an end that fades or past it, within the reach of its fade
    (:func:`_fade_reach`)."""
    t_k = t_s + (t_r - t_s) * rho_s / (rho_s + rho_r)
    r1 = np.hypot(rho_s, t_k - t_s)
    r2 = np.hypot(rho_r, t_r - t_k)
    # At an end of the edge that lies in the plane, the path reflecting there before the
    # edge and the one reflecting after it are the same path: only the first counts at
    # the start of the edge, only the second at its end.
    ok = np.where(kind == 2, (t_k > 0.0) & (t_k <= length), (t_k >= 0.0) & (t_k < length))
    ok &= (kind != 3) | ((t_k > 0.0) & (t_k < length))  # at an end, one of those two
    if past is not None:
        # An end that fades and lies in no such plane is part of its fade, like the
        # line on either side of it.
        fade, k_min, held = past
        reach = _fade_reach(r1, r2, rho_s / np.maximum(r1, 1e-300), k_min)
        at_start = (t_k < 0.0) | ((t_k == 0.0) & ~held[:, 0])
        at_end = (t_k > length) | ((t_k == length) & ~held[:, 1])
        ok |= (fade[:, 0] > 0.0) & at_start & (t_k >= -reach)
        ok |= (fade[:, 1] > 0.0) & at_end & (t_k <= length + reach)
    ok &= (r1 + r2) / speed_of_sound <= max_delay_s
    return ok, t_k, r1, r2


def _planes_holding(model: TraceModel, edges: Edges, tolerance: float) -> np.ndarray:
    """(E, k) the planes that hold the whole of each edge (both its ends within
    ``tolerance`` of them) and have no face at it, padded with -1: the wall a doorway's
    threshold or lintel lies in, where the doorway is an opening. A straight way from a
    point on an edge's line meets such a plane at that point only, or runs in it. Not
    its own faces' planes, nor a plane with a face that is not an opening at the edge's
    middle (a ceiling a partition's top meets, a wall a screen's end meets), which
    closes the edge's open side there."""
    normal, offset = model.plane_normal, model.plane_offset
    rows, cols = [np.zeros(0, np.int64)], [np.zeros(0, np.int64)]
    step = max(1, (1 << 22) // max(len(offset), 1))
    for first in range(0, len(edges), step):
        part = slice(first, first + step)
        near = np.abs(products.product(edges.start[part], normal.T) - offset) <= tolerance
        near &= np.abs(products.product(edges.end[part], normal.T) - offset) <= tolerance
        row, col = np.nonzero(near)
        rows.append(row + first)
        cols.append(col)
    row, col = np.concatenate(rows), np.concatenate(cols)
    other = (col != edges.plane[row, 0]) & (col != edges.plane[row, 1])
    row, col = row[other], col[other]
    middle = 0.5 * (edges.start[row] + edges.end[row])
    open_ = [_face_at(model, int(p), m, tolerance) < 0 for p, m in zip(col, middle, strict=True)]
    row, col = row[np.array(open_, dtype=bool)], col[np.array(open_, dtype=bool)]
    count = np.bincount(row, minlength=len(edges))
    out = np.full((len(edges), max(int(count.max(initial=0)), 1)), -1, dtype=np.int64)
    out[row, np.arange(len(row)) - np.repeat(np.cumsum(count) - count, count)] = col
    return out


def _screen_frames(edges: Edges) -> Edges:
    """``edges``, with the frame of each edge open all round (``wedge`` 2: the free edge
    of a face, or of two faces drawn back to back) turned over where its normal's first
    component of at least 1e-6 is negative: its normal the other way, and face 0 and
    face n swapped with their planes and reflection factors. The angles round such an
    edge then do not depend on which way its face was drawn, nor on whether it was
    drawn once or as two faces back to back (a frame and its mirror image give the same
    paths only to rounding). Other edges are as they are."""
    normal = edges.normal
    first = np.argmax(np.abs(normal) >= 1e-6, axis=1)
    turn = np.isclose(edges.wedge, 2.0, rtol=0.0, atol=1e-9)
    turn &= normal[np.arange(len(normal)), first] < 0.0
    if not turn.any():
        return edges
    return dataclasses.replace(
        edges,
        normal=np.where(turn[:, None], -normal, normal),
        face=np.where(turn[:, None], edges.face[:, ::-1], edges.face),
        plane=np.where(turn[:, None], edges.plane[:, ::-1], edges.plane),
        reflection=np.where(turn[:, None, None], edges.reflection[:, ::-1], edges.reflection),
    )


def _reflects_off(model, faces: np.ndarray, side: np.ndarray) -> np.ndarray:
    """(n,) whether a path from the side of each face's plane where ``side`` (n, 3) lies
    (the image of the source it comes from) reflects off each of ``faces`` (n,): that
    is the face's front (or ``side`` lies on its plane), or the face has a room on both
    sides (:attr:`~acoustic_spaces.engine.model.TraceModel.face_two_sided`)."""
    plane = model.face_plane[faces]
    height = np.einsum("ij,ij->i", model.plane_normal[plane], side) - model.plane_offset[plane]
    return model.face_two_sided[faces] | (height >= 0.0)


def _face_in_place(model: TraceModel, plane: int, point: np.ndarray, side: np.ndarray, tolerance):
    """The first face in the place of ``plane`` (TraceModel.geometric_plane; its own
    faces first) that ``point`` lies on (:func:`~acoustic_spaces.engine.early._faces_at`)
    and that a path from the side of ``side`` reflects off (:func:`_reflects_off`), or -1."""
    geometric = model.geometric_plane
    others = np.flatnonzero(geometric == geometric[plane])
    for other in [plane, *others[others != plane].tolist()]:
        faces = _faces_at(model, other, point, tolerance)
        faces = faces[_reflects_off(model, faces, np.broadcast_to(side, (len(faces), 3)))]
        if len(faces):
            return int(faces[0])
    return -1


def _in_places(model: TraceModel, planes: np.ndarray) -> np.ndarray:
    """(n, k') the planes in the places (TraceModel.geometric_plane) of each row of
    ``planes`` (n, k), padded with -1: each plane there once, in rising order."""
    geometric = model.geometric_plane
    rows = []
    for row in np.asarray(planes, dtype=np.int64):
        places = geometric[row[row >= 0]]
        rows.append(np.flatnonzero(np.isin(geometric, places)))
    out = np.full((len(rows), max([len(row) for row in rows] + [1])), -1, dtype=np.int64)
    for i, row in enumerate(rows):
        out[i, : len(row)] = row
    return out


def _places_holding(
    model: TraceModel, edges: Edges, holding: np.ndarray, tolerance: float
) -> np.ndarray:
    """(E, k') ``holding`` (:func:`_planes_holding`, (E, k)) by place: for each edge the
    planes in the places (TraceModel.geometric_plane) of its planes, padded with -1.
    Each of them holds the edge. Left out, as :func:`_planes_holding` leaves them out,
    are the planes other than the edge's own faces' that have a face that is not an
    opening at the edge's middle: they close it (a wall a screen's end meets, where a
    wall facing the other way lies elsewhere in its plane). Where one of the edge's own
    faces' planes is among them (a panel in line with two walls that face opposite ways
    lies in the plane of one of them), the edge's own faces in that plane and the faces
    of that plane that the edge's ends or its middle lie on
    (:func:`~acoustic_spaces.engine.early._faces_at`) follow as -2 - face: a ray from the
    edge passes the other faces of that plane, but not those (:func:`_first_solid`)."""
    placed = _in_places(model, holding)
    middle = 0.5 * (edges.start + edges.end)
    rows = []
    for edge, row in enumerate(placed):
        row = row[row >= 0]
        added = row[~np.isin(row, holding[edge])]
        if not len(added):
            rows.append(row)
            continue
        kept = set()
        for plane in added.tolist():
            if plane not in edges.plane[edge]:
                if len(_faces_at(model, plane, middle[edge], tolerance)):
                    row = row[row != plane]
                continue
            for point in (edges.start[edge], middle[edge], edges.end[edge]):
                kept.update(_faces_at(model, plane, point, tolerance).tolist())
            kept.update(
                f for f in edges.face[edge].tolist() if f >= 0 and model.face_plane[f] == plane
            )
        rows.append(np.concatenate([row, -2 - np.array(sorted(kept), dtype=np.int64)]))
    out = np.full((len(rows), max([len(row) for row in rows] + [1])), -1, dtype=np.int64)
    for i, row in enumerate(rows):
        out[i, : len(row)] = row
    return out


def _first_solid(model: TraceModel, start, direction, length, ignore, through=None, beside=None):
    """How far along each ray from ``start`` the first face within ``length`` that is not
    an opening (nor one of ``through``, a mask over the faces, nor a face of one of the
    planes ``beside`` (n, k) lists for the ray, padded with -1, unless ``beside`` also
    lists that face f as -2 - f) lies, and that face, or -1."""
    n = len(start)
    face = np.full(n, -1, dtype=np.int64)
    at = np.zeros(n)
    travelled = np.zeros(n)
    skip = np.broadcast_to(np.asarray(ignore, dtype=np.int64), (n,)).copy()
    transparent = model.transparent if through is None else model.transparent | through
    alive = np.arange(n)
    for _ in range(MAX_CROSSINGS + 1):
        if len(alive) == 0:
            break
        t, hit = model.intersect(
            start[alive] + direction[alive] * travelled[alive, None],
            direction[alive],
            length[alive] - travelled[alive],
            skip[alive],
        )
        found = hit >= 0
        rows, hit = alive[found], hit[found]
        travelled[rows] += t[found]
        solid = ~transparent[hit]
        if beside is not None:
            passed = np.any(beside[rows] == model.face_plane[hit][:, None], axis=1)
            passed &= ~np.any(beside[rows] == -2 - hit[:, None], axis=1)
            solid &= ~passed
        face[rows[solid]] = hit[solid]
        at[rows[solid]] = travelled[rows[solid]]
        alive = rows[~solid]
        skip[alive] = hit[~solid]
    return at, face


def _clear(
    model: TraceModel, start: np.ndarray, end: np.ndarray, through=None, beside=None, ignore=-1
) -> np.ndarray:
    """Whether nothing but openings (and the faces of ``through``, a mask over the
    faces, and of the planes ``beside`` (n, k) lists for each ray) lies between each
    start and end point; the ray from each start passes ``ignore`` (the face it leaves
    from, or -1)."""
    delta = end - start
    length = np.linalg.norm(delta, axis=1)
    direction = delta / np.maximum(length, 1e-300)[:, None]
    _, face = _first_solid(model, start, direction, length * (1.0 - 1e-9), ignore, through, beside)
    return face < 0


def _clear_along(
    model: TraceModel,
    start: np.ndarray,
    end: np.ndarray,
    tolerance: float,
    beside=None,
    ignore=-1,
):
    """:func:`_clear`, where a way that lies in the plane of faces (both its ends within
    ``tolerance`` of it) runs along them and is not stopped by them: from one end of a
    screen to the other along it, or on to an edge in its plane. Exactly in their
    plane a ray meets no face of it; in a turned scene it would meet one or not by how
    the coordinates round."""
    normal, offset = model.plane_normal, model.plane_offset
    along = np.abs(products.product(start, normal.T) - offset) <= tolerance
    along &= np.abs(products.product(end, normal.T) - offset) <= tolerance
    ignore = np.broadcast_to(np.asarray(ignore, dtype=np.int64), (len(start),))
    out = np.empty(len(start), dtype=bool)
    planes, which = np.unique(along, axis=0, return_inverse=True)
    for i, plane in enumerate(planes):
        rows = np.flatnonzero(which.ravel() == i)
        through = plane[model.face_plane] if plane.any() else None
        out[rows] = _clear(
            model,
            start[rows],
            end[rows],
            through,
            None if beside is None else beside[rows],
            ignore[rows],
        )
    return out


def _reflect(model: TraceModel, start, image, plane, end, beside=None):
    """Rays from ``start`` towards ``image`` (the mirror image of ``end`` in ``plane``):
    whether they first hit a face of that plane and see ``end`` from there; the points
    and faces they hit. On the way to ``plane`` they pass the faces of the other planes
    ``beside`` (n, k) lists for each ray."""
    delta = image - start
    length = np.linalg.norm(delta, axis=1)
    direction = delta / np.maximum(length, 1e-300)[:, None]
    if beside is not None:
        beside = np.where(beside == np.asarray(plane)[:, None], -1, beside)
    t, face = _first_solid(model, start, direction, length, -1, beside=beside)
    hit = (face >= 0) & (model.face_plane[np.maximum(face, 0)] == plane)
    where = start + direction * np.where(hit, t, 0.0)[:, None]
    delta = end - where
    length = np.linalg.norm(delta, axis=1)
    direction = delta / np.maximum(length, 1e-300)[:, None]
    _, blocked = _first_solid(
        model, where, direction, length * (1.0 - 1e-9), np.where(hit, face, -1)
    )
    return hit & (blocked < 0), where, np.where(hit, face, -1)


def _reflect_all(
    model: TraceModel,
    start,
    images,
    planes,
    end,
    beside=None,
    tolerance=None,
    after=None,
    through=None,
    past=None,
):
    """:func:`_reflect` off several planes in turn: rays from ``start`` towards
    ``images[:, 0]`` that first hit a face of ``planes[:, 0]``, from there head for
    ``images[:, 1]`` and first hit a face of ``planes[:, 1]``, and so on (``planes``
    (n, m), padded with -1; ``images`` (n, m, 3): ``end`` mirrored in the ray's planes
    from its last back to that one), and see ``end`` from the last. On the way to the
    first plane they pass the faces of the other planes ``beside`` (n, k) lists for each
    ray. Given ``tolerance``, the planes go by place (TraceModel.geometric_plane): on the
    way to the first plane the rays pass none of the faces in its place, and a face hit
    is one of a plane's where it is in the plane's place, whichever of the planes there
    holds it, and the ray meets it from the front or it has a room on both sides; where
    the face hit is one the ray meets from behind, the face at that point it meets from
    the front, drawn back to back with it, is the one hit (:func:`_face_in_place`). The
    way from the last plane on to ``end`` is then clear as :func:`_clear_along` has it
    (where it lies in the plane of faces it runs along them), passing the faces of the
    planes ``after`` (n, k) lists for each ray (those that hold the edge ``end`` starts
    off, as on the way to the first plane for the edge ``start`` starts off). Whether
    each ray does; the points (n, m, 3) it hits (at the plane it misses, the point it
    left from; zero after that) and the faces (n, m) of those planes, -1 where none.
    With one plane and no ``tolerance``, the operations of :func:`_reflect`.

    Also given ``tolerance`` and ``through`` (the lower paths of the closure, taken
    through an edge, EdgeFade._closure_column), a ray whose line meets the plane it heads
    for (from farther than the tolerance) at a point within the tolerance of a plane in
    another place (where a wall meets the ground, or along a plane both the ray's start
    and that point lie in) reflects at that point, on the face there that
    :func:`_face_in_place` takes, if the way to it is clear, passing the faces of the
    planes both its ends lie in: there the face the ray hits first is decided by how the
    coordinates round. Other rays reflect only where they hit a face: by that rule a ray
    at a block's corner would meet the plane of its top where the plane of its end is,
    and take both reflections there, which no way round the block does.

    ``through`` (n, k), the planes whose faces every ray passes on its whole way (but
    for the faces in the place of the plane it heads for), padded with -1. ``past``,
    for the rays that reflect off a plane where its faces may not be: ``at`` (n,), the
    index of that plane among each ray's (-1 for none), where the ray reflects at the
    point its line meets the plane, if the way to it is clear, and ``keep(rows, points,
    sides)``, the face (or -1) each of the rays ``rows`` reflects off at ``points``
    there, coming from the side of ``sides`` (their images mirrored in the plane)."""
    n, width = planes.shape
    geometric = model.geometric_plane
    points = np.zeros((n, width, 3))
    faces = np.full((n, width), -1, dtype=np.int64)
    hit = np.ones(n, dtype=bool)
    point = np.array(start, dtype=float)
    left = np.full(n, -1, dtype=np.int64)  # the face each ray leaves from
    for j in range(width):
        rows = np.flatnonzero(hit & (planes[:, j] >= 0))
        if not len(rows):
            break
        plane = planes[rows, j]
        delta = images[rows, j] - point[rows]
        length = np.linalg.norm(delta, axis=1)
        direction = delta / np.maximum(length, 1e-300)[:, None]
        passed = None
        if beside is not None and j == 0:
            near = beside[rows]
            if tolerance is None:
                place = near == plane[:, None]
            else:
                place = near >= 0
                place &= geometric[np.maximum(near, 0)] == geometric[plane][:, None]
            passed = np.where(place, -1, near)
        if through is not None:
            near = through[rows]
            place = near >= 0
            place &= geometric[np.maximum(near, 0)] == geometric[plane][:, None]
            near = np.where(place, -1, near)
            passed = near if passed is None else np.hstack([passed, near])
        if tolerance is None:
            t, face = _first_solid(model, point[rows], direction, length, left[rows], beside=passed)
            safe = np.maximum(face, 0)
            met = (face >= 0) & (model.face_plane[safe] == plane)
        else:
            side = model.mirror(images[rows, j], plane)
            crosses, meeting = _plane_crossing(
                model, point[rows], images[rows, j], plane, tolerance
            )
            kept = np.zeros(len(rows), dtype=bool) if past is None else past[0][rows] == j
            taken = kept & crosses
            # On the closure's lower paths (``through``), where the line meets the plane
            # within the tolerance of a plane in another place, the ray reflects there by
            # that point.
            junction = np.flatnonzero(crosses & ~kept)
            if len(junction) and through is not None:
                lying = _lying_in(model, meeting[junction], tolerance)
                lying &= geometric[None, :] != geometric[plane[junction]][:, None]
                taken[junction] = lying.any(axis=1)
            t = np.zeros(len(rows))
            face = np.full(len(rows), -1, dtype=np.int64)
            met = np.zeros(len(rows), dtype=bool)
            ray = np.flatnonzero(~taken & ~kept)
            if len(ray):
                t[ray], face[ray] = _first_solid(
                    model,
                    point[rows[ray]],
                    direction[ray],
                    length[ray],
                    left[rows[ray]],
                    beside=None if passed is None else passed[ray],
                )
                safe = np.maximum(face[ray], 0)
                # A face in the plane's place, whichever of the planes there holds it,
                # that the ray meets from the front (it comes from the side its image
                # lies behind) or that has a room on both sides.
                there = face[ray] >= 0
                there &= geometric[model.face_plane[safe]] == geometric[plane[ray]]
                met[ray] = there & _reflects_off(model, safe, side[ray])
                # Of two faces drawn back to back the ray may hit the one it meets from
                # behind first: the other one reflects it.
                at = point[rows[ray]] + direction[ray] * t[ray, None]
                for i in np.flatnonzero(there & ~met[ray]):
                    r = ray[i]
                    face[r] = _face_in_place(model, int(plane[r]), at[i], side[r], tolerance)
                    met[r] = face[r] >= 0
            by_point = np.flatnonzero(taken)
            if len(by_point):
                start_at, end_at = point[rows[by_point]], meeting[by_point]
                both = _lying_in(model, start_at, tolerance) & _lying_in(model, end_at, tolerance)
                along = _listed(both)
                if passed is not None:
                    along = np.hstack([passed[by_point], along])
                gap = np.linalg.norm(end_at - start_at, axis=1)
                _, blocked = _first_solid(
                    model,
                    start_at,
                    direction[by_point],
                    gap * (1.0 - 1e-9),
                    left[rows[by_point]],
                    beside=along,
                )
                own = kept[by_point]
                for i in np.flatnonzero(~own):
                    r = by_point[i]
                    face[r] = _face_in_place(model, int(plane[r]), end_at[i], side[r], tolerance)
                if own.any():
                    r = by_point[own]
                    face[r] = past[1](rows[r], end_at[own], side[r])
                met[by_point] = (blocked < 0) & (face[by_point] >= 0)
                t[by_point] = gap
        point[rows] = point[rows] + direction * np.where(met, t, 0.0)[:, None]
        points[rows, j] = point[rows]
        faces[rows, j] = np.where(met, face, -1)
        hit[rows], left[rows] = met, face
    rows = np.flatnonzero(hit)
    if tolerance is not None:
        passing = None if after is None else after[rows]
        if through is not None:
            passing = through[rows] if passing is None else np.hstack([passing, through[rows]])
        hit[rows] = _clear_along(
            model,
            point[rows],
            end[rows],
            tolerance,
            passing,
            left[rows],
        )
        return hit, points, faces
    delta = end[rows] - point[rows]
    length = np.linalg.norm(delta, axis=1)
    direction = delta / np.maximum(length, 1e-300)[:, None]
    _, blocked = _first_solid(model, point[rows], direction, length * (1.0 - 1e-9), left[rows])
    hit[rows] = blocked < 0
    return hit, points, faces


def way_names(keys: dict, ways: np.ndarray) -> list:
    """The names :meth:`EdgeDiffraction._chain_pieces` takes for the ways of paths over
    edges: for each, its path's key (``keys``, from
    :func:`~acoustic_spaces.engine.edge_paths.chain_keys`, one for each way, as
    :func:`~acoustic_spaces.engine.edge_paths.key_tuples` gives it) and the number of the
    way among those of its path (``ways`` (W,), the path of each, in the order
    :meth:`EdgeDiffraction._pair_waves` gives them)."""
    number = np.zeros(len(ways), dtype=np.int64)
    seen: dict[int, int] = {}
    for i, path in enumerate(np.asarray(ways).tolist()):
        number[i] = seen.get(path, 0)
        seen[path] = number[i] + 1
    return list(zip(key_tuples(keys), number.tolist(), strict=True))


def _kept_from(keep, rows, some, points, sides):
    """``keep`` (as :func:`_reflect_all`'s ``past`` takes it) for the rays ``some`` of a
    block that are the rays ``rows`` of the whole."""
    return keep(rows[some], points, sides)


def _plane_crossing(model: TraceModel, start, image, plane, tolerance):
    """Whether the line from each of ``start`` (n, 3) towards ``image`` (n, 3) crosses
    ``plane`` (n,) from farther than ``tolerance`` on the start's side, and the point it
    meets the plane at (the start where it does not)."""
    normal = model.plane_normal[plane]
    near = np.einsum("ij,ij->i", normal, start) - model.plane_offset[plane]
    far = np.einsum("ij,ij->i", normal, image) - model.plane_offset[plane]
    crosses = (near * far < 0.0) & (np.abs(near) > tolerance)
    share = np.where(crosses, near / np.where(crosses, near - far, 1.0), 0.0)
    return crosses, start + share[:, None] * (image - start)


def _lying_in(model: TraceModel, points, tolerance) -> np.ndarray:
    """(n, planes) whether each of ``points`` (n, 3) lies within ``tolerance`` of each
    plane of ``model``, in blocks of at most :data:`_LYING` values."""
    count = len(model.plane_offset)
    out = np.empty((len(points), count), dtype=bool)
    block = max(1, _LYING // max(count, 1))
    for begin in range(0, len(points), block):
        part = points[begin : begin + block]
        gap = products.product(part, model.plane_normal.T) - model.plane_offset
        out[begin : begin + block] = np.abs(gap) <= tolerance
    return out


def _listed(mask: np.ndarray) -> np.ndarray:
    """(n, k) the indices where each row of ``mask`` (n, w) is true, padded with -1
    (k at least 1)."""
    width = max(int(mask.sum(axis=1).max(initial=0)), 1)
    out = np.full((len(mask), width), -1, dtype=np.int64)
    row, column = np.nonzero(mask)
    place = np.arange(len(row)) - np.searchsorted(row, row)
    out[row, place] = column
    return out


def _crossed_edge(model: TraceModel, edges: Edges, plane, inside, outside, tolerance):
    """(n,) the first of ``edges`` that the way in ``plane`` (n,) from each point of
    ``inside`` (n, 3) to the one of ``outside`` (n, 3) crosses among those that bound a
    face of that plane, or -1: the edge lies in the plane within ``tolerance``, and one
    of its two faces lies in a plane parallel to it (:data:`_PARALLEL`). Where the faces
    of the plane end at a corner of the room, in the faces of another plane, no edge
    bounds them."""
    out = np.full(len(plane), -1, dtype=np.int64)
    start, end = edges.start, edges.end
    for one in np.unique(plane):
        normal, level = model.plane_normal[one], model.plane_offset[one]
        lying = np.abs(np.einsum("ij,j->i", start, normal) - level) <= tolerance
        lying &= np.abs(np.einsum("ij,j->i", end, normal) - level) <= tolerance
        facing = np.abs(np.einsum("eij,j->ei", model.plane_normal[edges.plane], normal))
        near = np.flatnonzero(lying & np.any(facing >= 1.0 - _PARALLEL, axis=1))
        if not len(near):
            continue
        rows = np.flatnonzero(plane == one)
        a, b = inside[rows][:, None], outside[rows][:, None]  # (r, 1, 3)
        c, d = start[near][None], end[near][None]  # (1, k, 3)
        # In the plane: how far each edge's ends lie to one side of each way's line,
        # and each way's ends to one side of each edge's line.
        way = np.cross(normal, b - a)
        way /= np.maximum(np.linalg.norm(way, axis=2), 1e-300)[..., None]
        line = np.cross(normal, d - c)
        line /= np.maximum(np.linalg.norm(line, axis=2), 1e-300)[..., None]
        to_c, to_d = np.sum((c - a) * way, axis=2), np.sum((d - a) * way, axis=2)
        to_a, to_b = np.sum((a - c) * line, axis=2), np.sum((b - c) * line, axis=2)
        meets = (np.minimum(to_c, to_d) <= tolerance) & (np.maximum(to_c, to_d) >= -tolerance)
        meets &= (np.minimum(to_a, to_b) <= tolerance) & (np.maximum(to_a, to_b) >= -tolerance)
        # The share of the way at which it crosses each edge's line: the first one met.
        gap = to_a - to_b
        share = np.where(np.abs(gap) > 0.0, to_a / np.where(np.abs(gap) > 0.0, gap, 1.0), 0.0)
        first = np.argmin(np.where(meets, share, np.inf), axis=1)
        out[rows] = np.where(meets.any(axis=1), near[first], -1)
    return out


def _mirrored(model: TraceModel, points, planes, back: bool = False) -> np.ndarray:
    """``points`` (n, 3) mirrored in each one's planes ``planes`` (n, m) in turn, padded
    with -1, or from the last back to the first with ``back``."""
    out = np.array(points, dtype=float)
    for j in reversed(range(planes.shape[1])) if back else range(planes.shape[1]):
        rows = np.flatnonzero(planes[:, j] >= 0)
        if len(rows):
            out[rows] = model.mirror(out[rows], planes[rows, j])
    return out


def _turned(model: TraceModel, directions, planes, back: bool = False) -> np.ndarray:
    """``directions`` (n, 3) mirrored as :func:`_mirrored` mirrors points."""
    out = np.array(directions, dtype=float)
    for j in reversed(range(planes.shape[1])) if back else range(planes.shape[1]):
        rows = np.flatnonzero(planes[:, j] >= 0)
        if len(rows):
            normal = model.plane_normal[planes[rows, j]]
            out[rows] -= 2.0 * np.einsum("ij,ij->i", normal, out[rows])[:, None] * normal
    return out


def _segment_distance(points, a, b) -> np.ndarray:
    """(n,) the distance of each of ``points`` (n, 3) from the segment from ``a`` to ``b``
    (n, 3 each)."""
    ab = b - a
    square = np.einsum("ij,ij->i", ab, ab)
    t = np.einsum("ij,ij->i", points - a, ab) / np.where(square > 0.0, square, 1.0)
    t = np.clip(np.where(square > 0.0, t, 0.0), 0.0, 1.0)
    return np.linalg.norm(points - a - t[:, None] * ab, axis=1)


def _segments_distance(a, b, c, d) -> np.ndarray:
    """(n,) at most the least distance between the segments from ``a`` to ``b`` and from
    ``c`` to ``d`` (n, 3 each). The squared distance between their points is convex in
    the two positions along them, so it is least at its one stationary point, where the
    two lines come nearest, or on the edge of their ranges, where an end of one segment
    is nearest the other: the least of the ends' distances, and of the lines' distance
    where their nearest points may lie inside both segments (to well within the
    round-off of finding them). Where the lines are within 1e-3 rad of parallel the
    distance of a point of the first segment from the second line changes by at most
    1e-3 per metre along it: at most the distance of its start from that line less
    1.001e-3 times its length."""
    u, v, w = b - a, d - c, a - c
    uu, uv, vv = (np.einsum("ij,ij->i", x, y) for x, y in ((u, u), (u, v), (v, v)))
    uw, vw = np.einsum("ij,ij->i", u, w), np.einsum("ij,ij->i", v, w)
    ends = np.minimum.reduce(
        [
            _segment_distance(a, c, d),
            _segment_distance(b, c, d),
            _segment_distance(c, a, b),
            _segment_distance(d, a, b),
        ]
    )
    det = uu * vv - uv**2
    steady = det > 1e-6 * uu * vv
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (uv * vw - vv * uw) / det
        t = (uu * vw - uv * uw) / det
        normal = np.cross(u, v)
        lines = np.abs(np.einsum("ij,ij->i", w, normal)) / np.linalg.norm(normal, axis=1)
    inside = steady & (s >= -0.01) & (s <= 1.01) & (t >= -0.01) & (t <= 1.01)
    along = np.einsum("ij,ij->i", w, v) / np.where(vv > 0.0, vv, 1.0)
    off = np.linalg.norm(w - along[:, None] * v, axis=1) - 1.001e-3 * np.sqrt(uu)
    out = np.where(inside, np.minimum(ends, lines), ends)
    return np.where(steady, out, np.maximum(np.minimum(ends, off), 0.0))


def _segment_from_line(start, direction, a, b) -> tuple:
    """The least and the most distance (n,) of the points of the segments from ``a`` to
    ``b`` (n, 3) from the lines through ``start`` along ``direction`` (n, 3, unit): the
    distance from the line is convex along the segment, so its most is at an end."""
    across = []
    for point in (a, b):
        offset = point - start
        across.append(offset - np.einsum("ij,ij->i", offset, direction)[:, None] * direction)
    least = _segment_distance(np.zeros_like(across[0]), *across)
    most = np.maximum(*(np.linalg.norm(value, axis=1) for value in across))
    return least, most


def _azimuths(edges: Edges, edge, a, b, tolerance: float) -> tuple:
    """The angles round ``edge`` (n,) from face 0, as Edges.frame has them, of the points
    of the segments from ``a`` to ``b`` (n, 3 each) that lie in its open side: ``arcs``
    (n, 2, 2), the low and high ends of up to two arcs in [0, n pi + 1e-9] (NaN for none),
    widened by far more than their round-off and by what the tolerance moves a point
    at the segment's least distance from the line round it; all of the open side where
    the segment runs within 1e-6 of its own length of the line (whose angles turn by
    pi there); and that least distance (n,).

    A segment off the line sweeps, seen from the line, the angle between its ends'
    directions across it (less than pi), one way round."""
    n = edges.wedge[edge]
    ends = []
    for point in (a, b):
        across = point - edges.start[edge]
        along = np.einsum("ij,ij->i", across, edges.direction[edge])
        ends.append(across - along[:, None] * edges.direction[edge])
    least = _segment_distance(np.zeros_like(ends[0]), *ends)
    most = np.maximum(*(np.linalg.norm(value, axis=1) for value in ends))
    (xa, ya), (xb, yb) = (
        (
            np.einsum("ij,ij->i", value, edges.along[edge]),
            np.einsum("ij,ij->i", value, edges.normal[edge]),
        )
        for value in ends
    )
    start = np.arctan2(ya, xa)
    turn = np.arctan2(xa * yb - ya * xb, xa * xb + ya * yb)
    with np.errstate(divide="ignore", invalid="ignore"):
        widen = 1e-9 + (1e-12 * most + tolerance) / least
    whole = ~(least > 1e-6 * np.maximum(np.linalg.norm(b - a, axis=1), most)) | ~np.isfinite(widen)
    widen = np.where(whole, 0.0, widen)
    low = np.minimum(start, start + turn) - widen
    high = np.maximum(start, start + turn) + widen
    shift = np.floor(low / (2.0 * np.pi)) * 2.0 * np.pi
    low, high = low - shift, high - shift  # low in [0, 2 pi)
    top = n * np.pi + 1e-9  # as Edges.frame takes the open side
    arcs = np.full((len(edge), 2, 2), np.nan)
    for j, (lo, hi) in enumerate(
        (
            (np.maximum(low, 0.0), np.minimum(high, top)),
            (np.maximum(low - 2.0 * np.pi, 0.0), np.minimum(high - 2.0 * np.pi, top)),
        )
    ):
        there = lo <= hi
        arcs[there, j, 0], arcs[there, j, 1] = lo[there], hi[there]
    arcs[whole, 0, 0], arcs[whole, 0, 1] = 0.0, top[whole]
    arcs[whole, 1] = np.nan
    return arcs, least


def _least_term_angles(n, arcs, phi) -> np.ndarray:
    """(m, 4) the least magnitude of each term's angle from its nearest singularity
    (:func:`_term_angles` of n, ``phi`` round the edge and ``phi``'s partner) where the
    partner's angle ranges over ``arcs`` (m, 2, 2; :func:`_azimuths`), and ``phi`` (m,)
    is fixed; inf where there is no arc. A term's argument (the difference or the sum
    of the two angles, the difference turned for the second edge, which swaps two
    terms that add alike) moves over each arc's interval, its distance from the
    singularities 2 pi n N - sigma pi is 0 where the interval holds one and otherwise
    least at an end (it rises and then falls between two of them)."""
    out = np.full((len(n), 4), np.inf)
    period = 2.0 * np.pi * n
    for j in range(arcs.shape[1]):
        low, high = arcs[:, j, 0], arcs[:, j, 1]
        there = ~np.isnan(low)
        for term, (sign, sigma) in enumerate(((-1.0, 1.0), (-1.0, -1.0), (1.0, 1.0), (1.0, -1.0))):
            a, b = low + sign * phi, high + sign * phi
            holds = np.floor((b + sigma * np.pi) / period) >= np.ceil((a + sigma * np.pi) / period)
            ends = np.minimum(
                np.abs(_boundary_distance(n, a, sigma)), np.abs(_boundary_distance(n, b, sigma))
            )
            least = np.where(holds, 0.0, ends)
            out[:, term] = np.where(there, np.minimum(out[:, term], least), out[:, term])
    return out


def _least_incident_angle(arcs, phi) -> np.ndarray:
    """(m,) the least magnitude of the angle from the incident wave's boundary,
    pi - |angle - ``phi``| (:func:`boundary_angles`), where the angle ranges over
    ``arcs`` (m, 2, 2); inf where there is no arc."""
    out = np.full(len(phi), np.inf)
    for j in range(arcs.shape[1]):
        low, high = arcs[:, j, 0] - phi, arcs[:, j, 1] - phi
        there = ~np.isnan(low)
        small = np.where((low <= 0.0) & (high >= 0.0), 0.0, np.minimum(np.abs(low), np.abs(high)))
        large = np.maximum(np.abs(low), np.abs(high))
        least = np.where(
            (small <= np.pi) & (large >= np.pi),
            0.0,
            np.minimum(np.abs(np.pi - small), np.abs(np.pi - large)),
        )
        out = np.where(there, np.minimum(out, least), out)
    return out


def _image_sources(listener: np.ndarray, paths: EarlyReflections) -> np.ndarray:
    """(n, 3) the image of the source of each of the specular ``paths`` at ``listener``."""
    return listener + paths.direction * paths.distance_m[:, None]


def _replace_energy(paths: EarlyReflections, energy: np.ndarray) -> EarlyReflections:
    return dataclasses.replace(paths, energy=energy)


def diffract(
    model: TraceModel,
    source: np.ndarray,
    listener: np.ndarray,
    paths: EarlyReflections,
    *,
    speed_of_sound: float,
    air: np.ndarray,
    max_delay_s: float,
    directivity: Directivity | None = None,
    orientation: np.ndarray | None = None,
    mode: str = "first_order",
    edges: Edges | None = None,
    coherent: int = 0,
    candidates: list[np.ndarray] | None = None,
) -> EarlyReflections:
    """``paths`` from one source to one listener with the sound diffracted at the
    model's edges added; see :class:`EdgeDiffraction`. With ``candidates``, the plane
    sequences the early stage tested for ``paths`` (as
    :func:`~acoustic_spaces.engine.early.find_paths` takes them), also the terms at the
    edges of every specular path, found or just missed, as a simulation adds them
    (:class:`~acoustic_spaces.engine.edge_fade.EdgeFade`). Without them this is the
    edge diffraction alone, which leaves to those terms the ones of waves found on the
    dark side of their boundary or missed on its lit side: past the lower edge of a
    free-standing screen, with the direct sound found over its top, the incident wave's
    term at that edge, so that the level steps by a few dB at low frequencies where the
    listener crosses the line of sight over the top."""
    diffraction = EdgeDiffraction(
        model,
        source,
        speed_of_sound=speed_of_sound,
        air=air,
        directivity=directivity,
        orientation=orientation,
        mode=mode,
        edges=edges,
        coherent=coherent,
    )
    bent = diffraction.apply(listener, paths, max_delay_s)
    if candidates is None:
        return bent
    from acoustic_spaces.engine.edge_fade import EdgeFade  # it builds on this module

    fade = EdgeFade(diffraction, candidates)
    return fade.join(bent, fade.terms(listener, paths, max_delay_s, bent))


__all__ = [
    "DIFFRACTION_MODES",
    "FREQUENCIES_PER_BAND",
    "MIN_BEND_DEG",
    "MIN_RELATIVE_ENERGY",
    "EdgeDiffraction",
    "Edges",
    "band_frequencies",
    "diffract",
    "find_edges",
    "fresnel_tail",
    "transition",
    "wedge_prefactor",
    "wedge_terms",
]
