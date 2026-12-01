"""The uncertainty of the results from the materials' uncertain absorption and the rays'
random error.

A Monte Carlo propagation of distributions (GUM Supplement 1, JCGM 101:2008): each draw
takes every material's absorption from its distribution
(:class:`~acoustic_spaces.scene.model.AbsorptionUncertainty`), one deviate per material
that its bands share, and re-weights the traced responses for it
(:mod:`~acoustic_spaces.engine.reweight`), without tracing again. To each draw's
parameters it adds the rays' random error, as an input of its own: the standard error
of the late rays' batches (:meth:`~acoustic_spaces.engine.response.Response.standard_errors`,
a jackknife of n batches) times a deviate of Student's t with n - 1 degrees of freedom,
as JCGM 101 6.4.9 takes a quantity known from n observations, whose standard uncertainty
is the standard error times sqrt((n - 1) / (n - 3)). The two are independent, each
parameter's spread in a band being taken on its own. The parameters of the draws give
each one's mean, the standard uncertainty that the absorption leads to (their standard
deviation, JCGM 101 7.6) and, with the rays' deviates added, its probabilistically
symmetric coverage interval (JCGM 101 7.7). The combined standard uncertainty is the
root of the sum of the squares of the absorption's and the rays': the rays' term is
added to each draw on its own, so its variance adds exactly, and the standard deviation
of draws that hold its deviates would give the same less steadily (with 4 or 5 batches
far less: Student's t of 3 or 4 degrees of freedom has no fourth moment, which a sample
variance needs to settle). The budget is these two. An end of the interval, or a
one-sided bound, past what the parameter can be (a decay time below 0, a D50 above 1:
:data:`~acoustic_spaces.parameters.LIMITS`) is held there, as the Analytical Methods
Committee recommends for an interval near a natural limit (AMC Technical Brief 26A,
2008; Cowen and Ellison, Analyst 131 (2006) 710): the rays' error of a value near its
limit would else take it past it. They also give its one-sided bounds, for a
limit on one side (JCGM 106:2012's conformance probability): the value it is at least
with probability ``one_sided``, and the one it is at most with that probability, the
draws' quantiles of 1 - ``one_sided`` and of ``one_sided`` (for a normal spread at 95 %,
the mean less and plus 1.645 standard uncertainties).

The same draws give the spread of each response's levels and speech results
(:class:`LevelSpread`): the sound pressure level per octave band and A-weighted, the
STI, the STIPA, U50 and, outdoors, the level relative to free field, each found from
the draw's response for the source's sound power, its talker and the scene's background
noise, with the rays' error of its own from the same batches
(:meth:`~acoustic_spaces.engine.response.Response.level_errors`). They are results as
the parameters are: where the text below says parameter, it holds for them too.

The draws are a number given beforehand (JCGM 101 7.2.1), or, with ``draws`` adaptive, as
many as JCGM 101 7.9's adaptive procedure takes: batch after batch until, for every
parameter in every band of every response, twice the standard deviation of the batches'
mean, standard uncertainty and interval's ends, each over the root of the number of
batches, is no more than the numerical tolerance of the standard uncertainty at
``ADAPTIVE_DIGITS`` significant digits (7.9.2), and so for the one-sided bounds, which
the Supplement's test does not name. A batch is ``ADAPTIVE_BATCH`` draws, not
the 10 000 the Supplement names (a choice it calls arbitrary), as each draw re-weights
the whole run. The test is first made after ``ADAPTIVE_MIN_BATCHES`` batches, not 2: the
Supplement's first test comes after 20 000 draws, which settle one digit of a normal
spread whatever it is, while two batches of 100 pass by chance about one time in six
for a result that needs some 460 draws, and one time in twenty for one that needs a
thousand. The draws stop at ``ADAPTIVE_MAX_DRAWS`` if
the results are not stable by then (:attr:`Spread.stable`).

A material that gives no uncertainty of its own takes none, unless its absorption is a
built-in database entry's, whose source that database does not name
(:attr:`~acoustic_spaces.scene.model.Material.builtin`): then it takes the scene's
``simulation.uncertainty.presets`` (:func:`uncertainty_of`). By default that is a
tolerance of plus or minus ``PRESET_TOLERANCE`` in every band; ``iso_12999_2`` takes
twice the reproducibility standard deviation ISO 12999-2:2020 gives for absorption
measured to ISO 354 (:func:`octave_reproducibility`), doubled as such a table's values
are not a measurement of the material in the room.

Not counted: the scattering's uncertainty, nor the method's (docs/validation.md), nor
the results that are not a response's own (coverage maps, insertion losses and
long-term levels have no spread), nor
the rays' error with fewer than ``MIN_BATCHES`` batches (Student's t has no variance
then) or in the parameters it is not found for (those from the late sound's directions).
Nor a band in which a material absorbs everything: no energy is left there to
re-weight, so that band is not drawn, and the spread names it (:func:`held`). Nor an
absorption uncertainty given beside a ground's impedance (:func:`grounds_left_out`):
the impedance gives that ground's reflection, which re-weighting by 1 - a does not
follow. A draw stays at or above what its material lets through, which is absorbed
whatever the rest of the surface does.
Of the method's errors, those of the paths over edges are listed where a response has
such paths (:data:`EDGE_ERRORS_DB`), each with the largest difference of the early level
from the exact solution that the validation finds in each band, but not drawn: they are
measured for whole levels in a few geometries, not for each path. Where the solver for
whole rows carries a row's sound (:mod:`~acoustic_spaces.engine.row_paths`), its own
largest difference from the wave calculation is listed in the bands its path has energy
in, and the edges' in the bands where a path over an edge has. That path stays as it was
traced in every draw: it reflects off no face, though its sound depends on the
absorption of a ground without an impedance.
A draw of the absorption below 0 is taken as 0 and one above ``MAX_ABSORPTION`` as that,
so near those ends the spread is a little less than the uncertainty gives. The
re-weighting is exact for the early paths; the late part's follows Eyring's decay with
the counts' covariance to second order (:mod:`~acoustic_spaces.engine.reweight`), an
estimate that stays near tracing again also for a draw far from the traced absorption.
"""

from __future__ import annotations

import dataclasses
import math
import numbers
import os
import sys
from collections.abc import Sequence
from typing import Any

import numpy as np

from acoustic_spaces.engine.reweight import (
    Redraws,
    cannot_reweight,
    groups_of,
    log_ratio,
    reweighted_materials,
)
from acoustic_spaces.engine.section import ROW
from acoustic_spaces.materials.bands import OCTAVE_BANDS_HZ, THIRD_OCTAVE_BANDS_HZ, Resolution
from acoustic_spaces.parameters import LIMITS, Levels, RoomParameters
from acoustic_spaces.scene.model import ONE_SIDED, SPREAD_DRAWS, AbsorptionUncertainty

#: The highest absorption a draw takes: re-weighting needs some sound reflected.
MAX_ABSORPTION = 0.99
#: The draws :func:`material_spread` takes unless told otherwise.
DEFAULT_DRAWS = SPREAD_DRAWS
#: The probability of the one-sided bounds :func:`material_spread` gives unless told
#: otherwise.
DEFAULT_ONE_SIDED = ONE_SIDED
#: ``draws`` for as many as the adaptive procedure of JCGM 101 7.9 takes.
ADAPTIVE = "adaptive"
#: The draws of each batch of the adaptive procedure.
ADAPTIVE_BATCH = 100
#: The batches the adaptive procedure takes before its first test.
ADAPTIVE_MIN_BATCHES = 10
#: The most draws the adaptive procedure takes.
ADAPTIVE_MAX_DRAWS = 20_000
#: The significant digits of a standard uncertainty that the adaptive procedure takes as
#: meaningful (n_dig of JCGM 101 7.9.2).
ADAPTIVE_DIGITS = 1
#: A standard uncertainty no larger than this is rounding, and stable as it is.
_NO_SPREAD = 1e-12
#: How far apart the absorptions lie that the adaptive procedure fits the admittance at,
#: in deviates of a material's distribution (a normal one's standard deviations, a
#: tolerance's half-widths): about what ``ADMITTANCE_NODES`` over the range of
#: ``DEFAULT_DRAWS`` draws gives.
ADMITTANCE_STEPS = {"normal": 0.75, "uniform": 0.25}
#: The absorptions of each material, over its draws' range, that the admittance is
#: fitted at for the phases of the paths that add in pressure (the draws take it between
#: the two nearest).
ADMITTANCE_NODES = 9
#: The fewest batches of late rays whose error counts: Student's t with n - 1 degrees of
#: freedom has a variance from 3 up.
MIN_BATCHES = 4
#: How many draws :func:`material_spread` takes between two calls of its ``progress``.
PROGRESS_DRAWS = 25
#: The fewest draws, of all the responses together, for each worker process of
#: :func:`material_spread`: starting a process and importing the package takes as long
#: as some tens of a small room's draws.
WORKER_DRAWS = 100
#: The share of the computer's memory the worker processes of :func:`material_spread`
#: take at most together.
WORKERS_MEMORY_SHARE = 0.5
#: Bytes a worker process of :func:`material_spread` holds besides what its draws share
#: and the copies of its response: the interpreter with the package imported (some 80
#: MiB) and a draw's own.
WORKER_PROCESS_BYTES = 1 << 28
#: How many times its response as sent (pickled, :class:`_Sent`) a worker process of
#: :func:`material_spread` holds at most besides: the response as traced, as a draw
#: re-weights it and what a draw makes of its paths. The peaks measured: 130 MiB for the
#: concert hall example (2.4 MiB a response), 350 MiB for the street (1.8 MiB) and 560
#: MiB for the street in wind and turbulence (13.5 MiB), under the 420, 410 and 600 MiB
#: these give.
WORKER_RESPONSE_COPIES = 16
#: The most worker processes :func:`material_spread` starts on Windows, where
#: :class:`concurrent.futures.ProcessPoolExecutor` takes no more (it waits on the
#: processes' handles together, at most 63 of them with two of its own).
WINDOWS_MAX_WORKERS = 61
#: Seconds between two looks at the worker processes' draws.
_POLL_S = 0.05
#: The parts of a :class:`Spread`.
PARTS = ("mean", "standard", "low", "high", "at_least", "at_most", "absorption", "rays")
#: The results that take another's deviates of the rays' error, so that their intervals
#: agree with its: a band's level is its G and the source's power (where G is defined),
#: the level relative to free field moves with the band's energy as G does, U50 is C50
#: with the background noise added to what comes late, and the A-weighted level
#: relative to free field is the A-weighted level less that of the source in free field.
_DEVIATES_OF = {"spl": "g", "re_free_field": "g", "u50": "c50", "re_free_field_a": "spl_a"}
#: The half-width of the tolerance a built-in material of unknown source takes in every
#: band (``simulation.uncertainty.presets: tolerance``, the default).
PRESET_TOLERANCE = 0.1
#: ISO 12999-2:2020 Table 1: the reproducibility standard deviation of an absorption
#: coefficient measured to ISO 354 in a third-octave band, sigma_R = m alpha_s + n, as
#: {band (Hz): (m, n)}. An octave band the standard gives no value for
#: (:data:`ISO_12999_2_OCTAVES`) takes the mean of the sigma_R of its third octaves the
#: table has (the 63 Hz octave those at 63 and 80 Hz, as the table has no 50 Hz row),
#: the 8 kHz octave, past the table's last band, that at 5 kHz. Below 100 Hz the rows
#: lie outside ISO 354's range, and the table comes from absorbers (suspended ceilings,
#: mineral wool, foams), so for hard surfaces it is taken beyond its data.
ISO_12999_2_THIRDS = {
    63: (0.450, 0.015),
    80: (0.330, 0.015),
    100: (0.240, 0.015),
    125: (0.180, 0.015),
    160: (0.140, 0.015),
    200: (0.110, 0.015),
    250: (0.090, 0.015),
    315: (0.075, 0.015),
    400: (0.060, 0.015),
    500: (0.050, 0.015),
    630: (0.045, 0.015),
    800: (0.040, 0.015),
    1000: (0.040, 0.015),
    1250: (0.040, 0.016),
    1600: (0.037, 0.018),
    2000: (0.035, 0.021),
    2500: (0.030, 0.026),
    3150: (0.030, 0.032),
    4000: (0.030, 0.040),
    5000: (0.026, 0.060),
}
#: ISO 12999-2:2020 Table 2: the reproducibility standard deviation of the practical
#: absorption coefficient (ISO 11654: the octave band's mean of its third octaves,
#: rounded to 0.05), sigma_R = m alpha_p + n, as {octave band (Hz): (m, n)}, which an
#: octave band's absorption takes where the standard gives it. That rounding is in it,
#: so for unrounded values it is a little more than the measurement's alone.
ISO_12999_2_OCTAVES = {
    250: (0.059, 0.016),
    500: (0.000, 0.040),
    1000: (0.000, 0.040),
    2000: (0.000, 0.040),
    4000: (0.000, 0.050),
}
#: How many times ISO 12999-2's reproducibility a built-in material takes with
#: ``iso_12999_2``.
ISO_12999_2_FACTOR = 2.0
#: What each choice of ``simulation.uncertainty.presets`` gives a built-in material.
PRESET_UNCERTAINTIES = {
    "tolerance": f"plus or minus {PRESET_TOLERANCE:g}",
    "iso_12999_2": "twice the reproducibility ISO 12999-2 gives for ISO 354",
}
_NOT = math.nan
#: The method's errors where a response has paths over edges, which the spread lists but
#: does not draw: for each, the largest difference (dB) of the level from the exact
#: solution (BTM) that docs/validation.md finds in each octave band from 63 Hz, where the
#: band adds the paths in pressure and where in energy (NaN: not measured).
EDGE_ERRORS_DB = {
    # Over one edge: over a thin screen, at the shadow boundaries of a thin screen, a
    # right-angled corner and a wedge open over 225 degrees, and the paths that fade at
    # the edges of a screen's end, a building's corner, a strip and a gap, and over a
    # barrier with both_sides ("Edge diffraction against the exact solution",
    # "Reflections that fade at edges against the exact solution"; at 8 kHz not the
    # strip's 0.19 dB, which is the exact level's own error).
    "one edge": {
        "pressure": (0.08, 0.05, 0.03, 0.01, 0.03, 0.05, 0.04, 0.05),
        "energy": (3.02, 2.65, 2.22, 1.79, 1.38, 1.04, 0.77, 0.56),
    },
    # With one_side, behind a barrier on a reflecting ground: the path reflected off the
    # ground before the top and after it is left out.
    "one side": {
        "pressure": (2.20, 2.98, 2.60, 0.89, 0.80, 0.67, 0.76, 0.73),
        "energy": (_NOT,) * 8,
    },
    # Over two edges (second_order, and first_order and direct over thin slabs): rigid
    # blocks 0.3 to 3 m wide and two thin screens; against a wave calculation, rigid slabs
    # 1 to 30 cm thick, blocks 15 cm to 1 m wide with absorbing faces and openings 10 to
    # 40 cm deep seen through ("Edge diffraction against the exact solution"; at 250 and
    # 500 Hz in energy those of the opening 40 cm deep); and in pressure a barrier 1 m
    # thick on a reflecting ground, whose paths over both edges take no reflection off
    # the ground.
    "two edges": {
        "pressure": (9.77, 7.06, 3.89, 5.93, 5.74, 5.29, 5.13, 5.42),
        "energy": (1.86, 1.23, 1.01, 0.52, 0.30, 0.18, 0.11, 0.06),
    },
    # Where a path's point on an edge reaches the edge's end: every edge fades out past
    # its free ends, at the corners of thin screens of 45 to 170 degrees (direct) and of
    # solid prisms, a block's, corners of 135 and 45 degrees, a thick barrier's end
    # (direct) and buildings on a hard ground (first_order). Measured as a simulation has
    # it, with the terms that make paths fade at edges; at 8 kHz not the thick end's
    # 2.00 dB, which is the exact level's own error.
    "corners of edges": {
        "pressure": (0.34, 0.28, 0.10, 0.19, 0.07, 0.12, 0.10, 0.19),
        "energy": (_NOT,) * 8,
    },
    # The solver for whole rows, where a response has its path: against a wave
    # calculation, rows of roofs and screens in free space and on a rigid ground, across
    # the way and at slants of 30, 60 and 75 degrees ("Rows of roofs and barriers against
    # a wave calculation"); the largest are those of three rigid screens on a rigid
    # ground at a slant. It takes the bands up to 500 Hz that add their paths in
    # pressure.
    "whole rows": {
        "pressure": (8.18, 3.36, 7.84, 3.73, _NOT, _NOT, _NOT, _NOT),
        "energy": (_NOT,) * 8,
    },
}


@dataclasses.dataclass(frozen=True)
class LevelSpread:
    """The parts of a :class:`Spread` for a response's levels and speech results
    (:class:`~acoustic_spaces.parameters.Levels`: the level per octave band and
    A-weighted, STI, STIPA, U50 and, outdoors, the level relative to free field), found
    in each draw for the source's sound power, its talker and the scene's background
    noise (:meth:`~acoustic_spaces.scene.model.Scene.level_inputs`)."""

    mean: Levels
    standard: Levels
    low: Levels
    high: Levels
    at_least: Levels
    at_most: Levels
    absorption: Levels
    rays: Levels

    def as_dict(self) -> dict:
        """Plain values, with None for undefined ones (JSON friendly)."""
        return {part: getattr(self, part).as_dict() for part in PARTS}


@dataclasses.dataclass(frozen=True)
class Spread:
    """The spread of one response's ISO 3382-1 parameters over the draws, each a
    (bands,) array: ``mean``, ``standard`` (the combined standard uncertainty), and
    ``low`` and ``high``, the ends of the coverage interval of probability ``coverage``;
    ``at_least`` and ``at_most``, the one-sided bounds of probability ``one_sided`` (the
    value the parameter is at least with that probability, and the one it is at most);
    and the budget, ``absorption`` and ``rays``, the standard uncertainty from the
    materials' absorption alone and from the rays' random error alone (NaN where it is
    not counted; from ``batches`` batches, 0 for none). NaN where a parameter is
    undefined in some draw. ``not_counted``: the method's errors over edges that the
    response has (:data:`EDGE_ERRORS_DB`), each the largest difference of the level
    from the exact solution in each band (dB; NaN where not measured, or where the
    response has no such path's sound). ``assumed``: the
    built-in materials of unknown source that took ``simulation.uncertainty.presets``,
    with that choice (:func:`assumed`). ``held``: the bands (Hz) in which a material
    with an uncertainty absorbs everything and is not drawn (:func:`held`). ``stable``:
    with the draws chosen adaptively,
    whether every result of every response met JCGM 101 7.9's test before the draws
    reached their limit; None with a number of draws given beforehand, which is not
    tested. ``levels``: the same parts for the response's levels and speech results
    (:class:`LevelSpread`), from the same draws."""

    mean: RoomParameters
    standard: RoomParameters
    low: RoomParameters
    high: RoomParameters
    at_least: RoomParameters
    at_most: RoomParameters
    absorption: RoomParameters
    rays: RoomParameters
    coverage: float
    one_sided: float
    draws: int
    batches: int
    not_counted: dict[str, np.ndarray] = dataclasses.field(default_factory=dict)
    assumed: dict[str, str] = dataclasses.field(default_factory=dict)
    held: dict[str, list[int]] = dataclasses.field(default_factory=dict)
    stable: bool | None = None
    levels: LevelSpread | None = None

    def as_dict(self) -> dict:
        """Plain values, with None for undefined ones (JSON friendly)."""
        levels = {} if self.levels is None else {"levels": self.levels.as_dict()}
        return {
            "draws": self.draws,
            "stable": self.stable,
            "coverage": self.coverage,
            "one_sided": self.one_sided,
            "batches": self.batches,
            **{part: getattr(self, part).as_dict() for part in PARTS},
            "not_counted": {
                name: [float(v) if math.isfinite(v) else None for v in bound]
                for name, bound in self.not_counted.items()
            },
            "assumed": dict(self.assumed),
            "held": {name: list(bands) for name, bands in self.held.items()},
            **levels,
        }


def octave_reproducibility(absorption) -> np.ndarray:
    """(octave bands,) ISO 12999-2's reproducibility standard deviation of the octave
    band ``absorption``: its octave bands' (:data:`ISO_12999_2_OCTAVES`) where it gives
    them, else the mean of its third octaves' (:data:`ISO_12999_2_THIRDS`)."""
    alpha = np.asarray(absorption, dtype=float)
    out = np.empty(len(OCTAVE_BANDS_HZ))
    rows = sorted(ISO_12999_2_THIRDS)
    for b in range(len(OCTAVE_BANDS_HZ)):
        if OCTAVE_BANDS_HZ[b] in ISO_12999_2_OCTAVES:
            m, n = ISO_12999_2_OCTAVES[OCTAVE_BANDS_HZ[b]]
            out[b] = m * alpha[b] + n
            continue
        thirds = [f for f in THIRD_OCTAVE_BANDS_HZ[3 * b : 3 * b + 3] if f in ISO_12999_2_THIRDS]
        if not thirds:  # past the table: its nearest band
            centre = OCTAVE_BANDS_HZ[b]
            thirds = [min(rows, key=lambda f: abs(math.log(f / centre)))]
        out[b] = np.mean([m * alpha[b] + n for m, n in (ISO_12999_2_THIRDS[f] for f in thirds)])
    return out


def uncertainty_of(scene, name: str) -> AbsorptionUncertainty | None:
    """The uncertainty of material ``name``'s absorption that a spread takes: its own;
    for a built-in one of unknown source without one, the scene's
    ``simulation.uncertainty.presets``; else None. None for a ground with an impedance
    too (:func:`grounds_left_out`)."""
    material = scene.materials[name]
    if material.impedance is not None:
        return None
    if material.uncertainty is not None or not material.builtin:
        return material.uncertainty
    choice = scene.simulation.uncertainty.presets
    if choice == "none":
        return None
    source = f"{PRESET_UNCERTAINTIES[choice]}, for a built-in material of unknown source"
    if choice == "tolerance":
        return AbsorptionUncertainty(
            absorption=PRESET_TOLERANCE, distribution="uniform", source=source
        )
    own = material.coefficients("octave")[0]
    sigma = np.minimum(ISO_12999_2_FACTOR * octave_reproducibility(own), 1.0)
    return AbsorptionUncertainty(absorption=[float(v) for v in sigma], source=source)


def assumed(scene, materials: Sequence[str]) -> dict[str, str]:
    """{material: the choice of ``simulation.uncertainty.presets`` it takes} those of
    ``materials`` that take the default uncertainty of a built-in material
    (:func:`uncertainty_of`)."""
    choice = scene.simulation.uncertainty.presets
    return {
        name: choice
        for name in materials
        if scene.materials[name].uncertainty is None and uncertainty_of(scene, name) is not None
    }


def held(scene, materials: Sequence[str]) -> dict[str, list[int]]:
    """{material: octave bands (Hz)} where those of ``materials`` that have an
    uncertainty (:func:`uncertainty_of`) absorb everything: no draw moves such a band,
    as no energy is left in it to re-weight."""
    out = {}
    for name in materials:
        if uncertainty_of(scene, name) is None:
            continue
        own = scene.materials[name].coefficients("octave")[0]
        bands = [hz for hz, a in zip(OCTAVE_BANDS_HZ, own, strict=True) if a >= 1.0]
        if bands:
            out[name] = bands
    return out


def grounds_left_out(room) -> list[str]:
    """The materials on ``room``'s surfaces that give an absorption uncertainty beside
    a ground impedance. A spread leaves them out: the impedance gives the ground's
    reflection, which does not change with the absorption as 1 - a, the factor that
    re-weighting applies."""
    materials = room.scene.materials
    return [
        name
        for name in reweighted_materials(room)
        if materials[name].impedance is not None and materials[name].uncertainty is not None
    ]


def has_uncertainty(scene, materials: Sequence[str] | None = None) -> bool:
    """Whether some material of ``materials`` (default all of ``scene``'s) has an
    absorption uncertainty a spread takes (:func:`uncertainty_of`)."""
    names = scene.materials if materials is None else materials
    return any(uncertainty_of(scene, name) is not None for name in names)


def spread_groups(
    room, settings=None
) -> tuple[tuple[np.ndarray, list[str]] | None, str | None, bool]:
    """(groups, why, own) for the spread of a run of ``room`` with ``settings`` (default
    the scene's): the face groups and materials to trace it with
    (:func:`~acoustic_spaces.engine.reweight.groups_of`), or None. None with ``why``
    None: no material on its surfaces has an uncertainty a spread takes. Otherwise
    ``why`` is what the run would need to re-weight
    (:func:`~acoustic_spaces.engine.reweight.cannot_reweight`), and ``own`` whether some
    material's uncertainty is one of its own, not a built-in material's default."""
    uncertain = [n for n in reweighted_materials(room) if uncertainty_of(room.scene, n) is not None]
    if not uncertain:
        return None, None, False
    own = any(room.scene.materials[n].uncertainty is not None for n in uncertain)
    why = cannot_reweight(room, settings)
    return (None if why else groups_of(room, settings)), why, own


def absorption_draws(scene, materials: Sequence[str], draws: int, seed: int) -> np.ndarray:
    """(draws, materials, bands) the absorption of ``materials`` in each draw: each
    material's own, plus its uncertainty times one deviate per draw that its bands share
    (standard normal, or uniform on -1 to 1 for a tolerance); those without an
    uncertainty (:func:`uncertainty_of`) keep their own. Held to 0 to
    ``MAX_ABSORPTION``, or to the material's own absorption where that is more, and from
    below to what the material lets through, which counts as absorbed; a band that
    absorbs everything is not drawn (:func:`held`)."""
    return _draws(scene, materials, draws, seed)[0]


def _limits(
    material, own: np.ndarray, bands: Resolution = "octave"
) -> tuple[np.ndarray, np.ndarray]:
    """The least and the most absorption per band that a draw of ``material`` takes,
    ``own`` its absorption in ``bands``: from what it lets through, which is absorbed
    whatever the rest of the surface does (0 for a surface that lets nothing through),
    to ``MAX_ABSORPTION``, or to ``own`` where that is more."""
    passing = material.transmission_coefficients(bands)
    bottom = np.zeros(own.size) if passing is None else np.minimum(passing, own)
    return bottom, np.maximum(own, MAX_ABSORPTION)


def _draws(scene, materials, draws, seed):
    """:func:`absorption_draws`, with the (draws, materials) deviates and the
    (materials, bands) widths they scale (0 for a material without an uncertainty)."""
    if draws < 2:
        raise ValueError("the spread needs 2 draws or more")
    rng = np.random.default_rng(seed)
    out, deviates, widths = [], [], []
    for name in materials:
        own = np.asarray(scene.materials[name].coefficients("octave")[0], dtype=float)
        spec = uncertainty_of(scene, name)
        if spec is None:
            out.append(np.broadcast_to(own, (draws, own.size)))
            deviates.append(np.zeros(draws))
            widths.append(np.zeros(own.size))
            continue
        if spec.distribution == "uniform":
            deviate = rng.uniform(-1.0, 1.0, draws)
        else:
            deviate = rng.standard_normal(draws)
        moved, width = _moved(scene.materials[name], spec, deviate)
        out.append(moved)
        deviates.append(deviate)
        widths.append(width)
    return np.stack(out, axis=1), np.stack(deviates, axis=1), np.stack(widths)


def _moved(
    material, spec: AbsorptionUncertainty, deviate: np.ndarray, bands: Resolution = "octave"
) -> tuple[np.ndarray, np.ndarray]:
    """((deviates, bands), (bands,)) the absorption of ``material`` in ``bands``, whose
    uncertainty is ``spec`` (:func:`uncertainty_of`), for these values of its deviate,
    and the width they scale: its own plus the width times the deviate, held to
    :func:`_limits`. An octave's uncertainty holds for its three third octaves."""
    own = np.asarray(material.coefficients(bands)[0], dtype=float)
    # A band that absorbs everything stays: no energy is left there to re-weight.
    each = np.asarray(spec.absorption, dtype=float)
    width = np.where(own >= 1.0, 0.0, np.repeat(each, own.size // each.size))
    moved = np.clip(own + deviate[:, None] * width, *_limits(material, own, bands))
    return moved, width


def absorption_nodes(
    scene, name: str, bands: Resolution = "octave"
) -> tuple[np.ndarray, np.ndarray]:
    """(plus, minus) the absorption per octave band of material ``name``, which has an
    uncertainty (:func:`uncertainty_of`), with its deviate one standard deviation above
    and below 0: what a draw takes (:func:`absorption_draws`) for a deviate of plus and
    minus 1, or, for a tolerance, of plus and minus 1 over the root of 3 (the standard
    deviation of a deviate uniform on -1 to 1). So its own plus and minus its standard
    uncertainty, held to a draw's limits. With ``bands`` in third octaves, each third
    octave is moved so, by its octave's uncertainty, and held to its own limits: what a
    run in third octaves sees of a material given in them."""
    spec = uncertainty_of(scene, name)
    if spec is None:
        raise ValueError(f"material {name!r} has no absorption uncertainty a spread takes")
    step = 1.0 / math.sqrt(3.0) if spec.distribution == "uniform" else 1.0
    plus, minus = _moved(scene.materials[name], spec, np.array([step, -step]), bands)[0]
    return plus, minus


class _Admittances:
    """The admittance of each draw's absorption for the phases of the paths that add in
    pressure (:func:`~acoustic_spaces.engine.coherent.absorption_phases`): for a
    material's draws, fitted when first asked for at nodes among their deviates
    (:func:`~acoustic_spaces.engine.impedance.fit_admittance`, a few hundredths of a
    second to a few seconds each) and
    taken between the two nearest, as fitting each draw's would take that for every
    draw. The nodes are ``ADMITTANCE_NODES`` over the range of the draws given at once
    (:meth:`over`), or, for draws that come batch by batch, every ``steps`` (one per
    material) from 0 (:meth:`along`), so that a later batch moves no earlier draw's.
    ``limits`` holds each material's draws (:func:`_limits`), and so the nodes. Other
    rows (as traced) are fitted as the trace fits them."""

    def __init__(self, traced, widths, limits) -> None:
        self._traced, self._widths, self._limits = traced, widths, limits
        self._fits: dict[tuple[int, float], object] = {}
        self._found: dict[bytes, tuple[int, float, float, float]] = {}
        # The fits of other rows made ahead of the draws (:meth:`fit`), by their bytes.
        self._rows: dict[bytes, object] = {}

    def over(self, taken, deviates) -> None:
        """Take the draws ``taken`` (draws, materials, bands) of ``deviates`` (draws,
        materials), with each material's nodes over its deviates' range."""
        for k in range(self._traced.shape[0]):
            if not np.any(self._widths[k]):
                continue
            nodes = np.linspace(deviates[:, k].min(), deviates[:, k].max(), ADMITTANCE_NODES)
            for drawn, deviate in zip(taken[:, k], deviates[:, k], strict=True):
                j = int(np.clip(np.searchsorted(nodes, deviate) - 1, 0, len(nodes) - 2))
                t = float((deviate - nodes[j]) / (nodes[j + 1] - nodes[j]))
                self._found[np.ascontiguousarray(drawn).tobytes()] = (
                    k,
                    float(nodes[j]),
                    float(nodes[j + 1]),
                    t,
                )

    def along(self, taken, deviates, steps) -> None:
        """Take the draws ``taken`` of ``deviates``, with material k's nodes every
        ``steps[k]`` from 0."""
        for k in range(self._traced.shape[0]):
            if not np.any(self._widths[k]):
                continue
            for drawn, deviate in zip(taken[:, k], deviates[:, k], strict=True):
                j = math.floor(deviate / steps[k])
                t = float(deviate / steps[k] - j)
                self._found[np.ascontiguousarray(drawn).tobytes()] = (
                    k,
                    j * steps[k],
                    (j + 1) * steps[k],
                    t,
                )

    def _row(self, k: int, node: float):
        """Material k's absorption at ``node``."""
        return np.clip(self._traced[k] + node * self._widths[k], *self._limits[k])

    def _fit(self, k: int, node: float):
        from acoustic_spaces.engine.impedance import fit_admittance

        if (k, node) not in self._fits:
            self._fits[k, node] = fit_admittance(self._row(k, node), self._traced.shape[1])
        return self._fits[k, node]

    def __call__(self, row: np.ndarray):
        from acoustic_spaces.engine.impedance import fit_admittance

        key = np.ascontiguousarray(row, dtype=float).tobytes()
        found = self._found.get(key)
        if found is None:
            if key in self._rows:
                return self._rows[key]
            return fit_admittance(row.tolist(), self._traced.shape[1])
        k, below, above, t = found
        low, high = self._fit(k, below), self._fit(k, above)
        return lambda f: (1.0 - t) * low(f) + t * high(f)

    def asked(
        self, taken: np.ndarray, reflected: np.ndarray
    ) -> tuple[list[tuple[int, float]], dict[bytes, np.ndarray]]:
        """(nodes, rows) what the draws ``taken`` (draws, materials, bands) ask for when
        the coherent bands' reflections off the materials ``reflected`` (materials,) turn
        (:func:`~acoustic_spaces.engine.reweight.turned_paths`): in each draw, those of
        the materials it moves, as drawn and as traced. The nodes are those of the rows
        taken between two nodes, the rows ({bytes: row}) the others, fitted as the trace
        fits them."""
        nodes: set[tuple[int, float]] = set()
        rows: dict[bytes, np.ndarray] = {}

        def ask(row: np.ndarray) -> None:
            row = np.ascontiguousarray(row, dtype=float)
            found = self._found.get(row.tobytes())
            if found is None:
                rows[row.tobytes()] = row
            else:
                nodes.update(((found[0], found[1]), (found[0], found[2])))

        moved = np.any(taken != self._traced, axis=2) & reflected
        for draw, k in zip(*np.nonzero(moved), strict=True):
            ask(taken[draw, k])
        for k in np.flatnonzero(moved.any(axis=0)):
            ask(self._traced[k])
        return sorted(nodes), rows

    def fit(self, nodes, rows: dict[bytes, np.ndarray], each) -> None:
        """Fit ``nodes`` and ``rows`` (:meth:`asked`) ahead of the draws: the rows here,
        each as the trace fits it (from its fits where it has the row's); a node whose
        absorption is one of those rows takes its fit, the others not fitted yet are
        fitted by ``each(absorptions)``, the fits of a list of absorption rows in their
        order, each distinct row once."""
        from acoustic_spaces.engine.impedance import fit_admittance

        total = self._traced.shape[1]
        for key, row in rows.items():
            if key not in self._rows:
                self._rows[key] = fit_admittance(row.tolist(), total)
        todo: dict[bytes, list[tuple[int, float]]] = {}
        absorptions: dict[bytes, np.ndarray] = {}
        for node in nodes:
            if node in self._fits:
                continue
            row = self._row(*node)
            key = row.tobytes()
            if key in self._rows:
                self._fits[node] = self._rows[key]
                continue
            todo.setdefault(key, []).append(node)
            absorptions[key] = row
        for key, fitted in zip(todo, each(list(absorptions.values())), strict=True):
            for node in todo[key]:
                self._fits[node] = fitted

    def part(self, taken: np.ndarray) -> _Admittances:
        """These admittances for the draws ``taken`` alone: what they look up of the
        draws' rows, the nodes those take that are fitted, and the other rows' fits."""
        out = _Admittances(self._traced, self._widths, self._limits)
        for row in (*taken.reshape(-1, taken.shape[-1]), *self._traced):
            key = np.ascontiguousarray(row, dtype=float).tobytes()
            found = self._found.get(key)
            if found is None:
                continue
            out._found[key] = found
            for node in ((found[0], found[1]), (found[0], found[2])):
                if node in self._fits:
                    out._fits[node] = self._fits[node]
        out._rows = dict(self._rows)
        return out


def numerical_tolerance(standard, digits: int = 1) -> np.ndarray:
    """The numerical tolerance of each standard uncertainty ``standard`` with ``digits``
    significant digits taken as meaningful (JCGM 101 7.9.2): written as c 10^l with c a
    whole number of ``digits`` digits, half of 10^l. Infinite where there is no spread
    (``standard`` at most ``_NO_SPREAD``, rounding)."""
    standard = np.asarray(standard, dtype=float)
    out = np.full(standard.shape, math.inf)
    some = standard > _NO_SPREAD
    power = np.floor(np.log10(standard[some])) - (digits - 1)
    # 0.096 at one digit is 10 10^-2, which is 1 10^-1.
    power += np.round(standard[some] / 10.0**power) >= 10.0**digits
    out[some] = 0.5 * 10.0**power
    return out


def _flat(parameters: RoomParameters, levels: Levels | None) -> dict[str, np.ndarray]:
    """{name: (bands,) or (1,)} the room parameters, then the levels and speech results
    if given, a value in all bands together as an array of one."""
    out = {
        f.name: np.asarray(getattr(parameters, f.name), dtype=float)
        for f in dataclasses.fields(RoomParameters)
    }
    if levels is not None:
        for f in dataclasses.fields(Levels):
            out[f.name] = np.atleast_1d(np.asarray(getattr(levels, f.name), dtype=float))
    return out


class _Tally:
    """One response's results in the draws, batch by batch: the room parameters, and
    the levels and speech results, that each draw of the absorption gives, and the
    rays' error to add to each (their standard errors ``errors`` and ``level_errors``,
    from ``batches`` batches of rays, times a deviate of Student's t of ``batches`` - 1
    degrees of freedom; None for none). The mean and the absorption's standard
    uncertainty are those of the draws' results, the combined standard uncertainty has
    the rays' in closed form, and the interval's ends and the one-sided bounds are
    quantiles of the draws with the rays' deviates."""

    def __init__(
        self,
        errors: RoomParameters | None,
        batches: int,
        coverage: float,
        one_sided: float,
        level_errors: Levels | None = None,
    ) -> None:
        self._errors = None if errors is None else _flat(errors, level_errors)
        self._batches, self._coverage = batches, coverage
        # The draws' quantiles: the interval's ends, then the one-sided bounds.
        tail = 0.5 * (1.0 - coverage)
        self._quantiles = (tail, 1.0 - tail, 1.0 - one_sided, one_sided)
        self._one_sided = one_sided
        # The results' names, the room parameters first, and which of the levels and
        # speech results are one value: both from the first batch.
        self._names: list[str] = []
        self._in_all: set[str] = set()
        self._values: dict[str, list[np.ndarray]] = {}
        self._noise: dict[str, list[np.ndarray]] = {}
        # Of each batch, each result's (6, bands) mean and standard deviation over
        # the absorption's draws, and with the rays' deviates its interval's ends and
        # one-sided bounds; and whether it is defined in every draw of it.
        self._estimates: dict[str, list[np.ndarray]] = {}
        self._defined: dict[str, np.ndarray] = {}
        self.draws = 0

    def add(
        self,
        found: list[RoomParameters],
        rng: np.random.Generator,
        heard: list[Levels] | None = None,
    ) -> None:
        """Take a batch: the parameters ``found`` in its draws of the absorption, the
        levels and speech results ``heard`` in them if given, the rays' deviates from
        ``rng``."""
        drawn = [
            _flat(parameters, None if heard is None else heard[k])
            for k, parameters in enumerate(found)
        ]
        if not self._names:
            self._names = list(drawn[0])
            if heard is not None:
                self._in_all = {
                    f.name
                    for f in dataclasses.fields(Levels)
                    if not np.ndim(getattr(heard[0], f.name))
                }
            for store in (self._values, self._noise, self._estimates):
                store.update((name, []) for name in self._names)
        self.draws += len(found)
        deviates: dict[str, np.ndarray] = {}
        for name in self._names:
            values = np.stack([results[name] for results in drawn])
            defined = np.all(np.isfinite(values), axis=0)
            safe = np.where(defined, values, 0.0)
            self._values[name].append(values)
            mean, deviation = safe.mean(axis=0), safe.std(axis=0, ddof=1)
            if self._errors is not None:
                error = self._error(name)
                nu = self._batches - 1
                like = deviates.get(_DEVIATES_OF.get(name, ""))
                if like is None or like.shape != values.shape:
                    like = rng.standard_t(nu, size=values.shape)
                deviates[name] = like
                noise = like * np.where(np.isfinite(error), error, 0.0)
                self._noise[name].append(noise)
                safe = safe + noise
            self._defined[name] = self._defined.get(name, True) & defined
            self._estimates[name].append(np.vstack([mean, deviation, self._ends(name, safe)]))

    def _ends(self, name: str, drawn: np.ndarray) -> np.ndarray:
        """(4, bands) the interval's ends and the one-sided bounds of parameter ``name``
        from ``drawn`` (draws, bands), the draws with the rays' deviates: their
        quantiles, held to what the parameter can be."""
        ends = np.quantile(drawn, self._quantiles, axis=0)
        return np.clip(ends, *LIMITS[name]) if name in LIMITS else ends

    def _rays(self, name: str) -> np.ndarray:
        """(bands,) the rays' standard uncertainty of parameter ``name``: its standard
        error times sqrt(nu / (nu - 2)), Student's t of nu degrees of freedom being
        that much wider than the normal; NaN where the rays' error is not counted."""
        error = self._error(name)
        if self._errors is None:
            return error
        nu = self._batches - 1
        return np.where(np.isfinite(error), error * math.sqrt(nu / (nu - 2)), np.nan)

    def _error(self, name: str) -> np.ndarray:
        """(bands,) the rays' standard error of result ``name``, NaN where there is
        none: without batches, or for a level whose errors were not given."""
        if self._errors is not None and name in self._errors:
            return self._errors[name]
        return np.full(self._values[name][0].shape[1], np.nan)

    def unstable(self) -> tuple[float, str, int] | None:
        """None when every result in every band meets the test of JCGM 101 7.9.4 over
        the batches taken: twice the standard deviation of the batches'
        mean, combined standard uncertainty and interval's ends, each over the root of
        the number of batches, is at most the numerical tolerance of the combined
        standard uncertainty of all the draws; and so for the one-sided bounds, which
        are results as the interval's ends are. Else the one furthest from it: how many
        times the tolerance, its name and its band."""
        worst: tuple[float, str, int] | None = None
        for name in self._names:
            estimates = np.stack(self._estimates[name])  # (batches, 6, bands)
            count, size = estimates.shape[0], self.draws // estimates.shape[0]
            means, deviations = estimates[:, 0], estimates[:, 1]
            rays = np.nan_to_num(self._rays(name))
            # All the draws' standard deviation, from the batches' means and deviations,
            # and with the rays' the combined standard uncertainty: of all the draws,
            # and of each batch.
            squares = (size - 1) * deviations**2 + size * (means - means.mean(axis=0)) ** 2
            standard = np.hypot(np.sqrt(squares.sum(axis=0) / (self.draws - 1)), rays)
            estimates[:, 1] = np.hypot(deviations, rays)
            twice = 2.0 * estimates.std(axis=0, ddof=1) / math.sqrt(count)
            over = np.where(
                self._defined[name],
                (twice / numerical_tolerance(standard, ADAPTIVE_DIGITS)).max(axis=0),
                0.0,
            )
            band = int(np.argmax(over))
            if over[band] > 1.0 and (worst is None or over[band] > worst[0]):
                worst = (float(over[band]), name, band)
        return worst

    def _levels(self, values: dict[str, np.ndarray]) -> Levels:
        """The levels and speech results among ``values``, one number for those in all
        bands together."""
        found: dict[str, Any] = {
            f.name: float(values[f.name][0]) if f.name in self._in_all else values[f.name]
            for f in dataclasses.fields(Levels)
        }
        return Levels(**found)

    def spread(self, stable: bool | None) -> Spread:
        """The :class:`Spread` of all the draws taken."""
        parts: dict[str, dict[str, np.ndarray]] = {part: {} for part in PARTS}
        for name in self._names:
            values = np.concatenate(self._values[name])
            defined = np.all(np.isfinite(values), axis=0)
            safe = np.where(defined, values, 0.0)
            mean, absorption = safe.mean(axis=0), safe.std(axis=0, ddof=1)
            rays = self._rays(name)
            if self._errors is not None:
                safe = safe + np.concatenate(self._noise[name])
            low, high, at_least, at_most = self._ends(name, safe)
            for part, value in (
                ("mean", mean),
                ("standard", np.hypot(absorption, np.nan_to_num(rays))),
                ("low", low),
                ("high", high),
                ("at_least", at_least),
                ("at_most", at_most),
                ("absorption", absorption),
                ("rays", rays),
            ):
                parts[part][name] = np.where(defined, value, np.nan)
        room = [f.name for f in dataclasses.fields(RoomParameters)]
        each = {
            part: RoomParameters(**{name: values[name] for name in room})
            for part, values in parts.items()
        }
        levels = None
        if len(self._names) > len(room):
            levels = LevelSpread(**{part: self._levels(values) for part, values in parts.items()})
        return Spread(
            mean=each["mean"],
            standard=each["standard"],
            low=each["low"],
            high=each["high"],
            at_least=each["at_least"],
            at_most=each["at_most"],
            absorption=each["absorption"],
            rays=each["rays"],
            coverage=self._coverage,
            one_sided=self._one_sided,
            draws=self.draws,
            batches=self._batches,
            stable=stable,
            levels=levels,
        )


def _redrawn(
    response, face_group, traced, taken, ratios, admittance_of, inputs, told
) -> tuple[list[RoomParameters], list[Levels]]:
    """The parameters, and the levels and speech results for ``inputs`` (the sound power,
    background noise and talker), of ``response`` re-weighted for each draw ``taken``
    (draws, groups, bands) of the absorption ``traced`` of its face groups, ``ratios``
    their :func:`log_ratio`, with ``admittance_of``. ``told(k)`` comes before each
    draw k. Each draw is worked out alone; what they share
    (:class:`~acoustic_spaces.engine.reweight.Redraws`) is made for them and goes with
    them."""
    redraws = Redraws(response.early, face_group, len(traced), traced, admittance_of)
    found, heard = [], []
    for k, (ratio, drawn) in enumerate(zip(ratios, taken, strict=True)):
        told(k)
        moved = response.reweighted(
            face_group,
            ratio,
            absorption=(traced, drawn),
            admittance_of=admittance_of,
            redraws=redraws,
        )
        # One echogram in octave bands for both.
        energy = moved.octave_energy()
        energy.flags.writeable = False
        found.append(moved.parameters(energy))
        heard.append(moved.levels_and_speech(*inputs, found[-1], energy=energy))
    return found, heard


def _reflected(responses, face_group, groups: int) -> np.ndarray:
    """(groups,) whether a reflection off each group of faces turns a coherent band's
    phase in some of ``responses`` (:func:`~acoustic_spaces.engine.reweight.turned_paths`:
    a reflection at a known angle on an early path that adds in pressure)."""
    from acoustic_spaces.engine.reweight import _turned_reflections

    out = np.zeros(groups, dtype=bool)
    every = np.ones(groups, dtype=bool)
    for response in responses:
        early = response.early
        if early.spectrum is None or len(early) == 0 or not early.cosines:
            continue
        out[_turned_reflections(early, np.asarray(face_group), every)[1]] = True
    return out


class _Sent:
    """A response as a worker process of :func:`material_spread` gets it (pickled):
    without the fields the response makes for itself (``init=False``: what its
    echograms keep for the next reading), which a draw's re-weighted response makes
    anew (:meth:`~acoustic_spaces.engine.response.Response.reweighted`)."""

    def __init__(self, response) -> None:
        self.response = response

    def __reduce__(self):
        response = self.response
        own = {f.name: f.default for f in dataclasses.fields(response) if not f.init}
        return _unsent, (type(response),), {**response.__getstate__(), **own}


def _unsent(kind):
    """A new ``kind`` for pickle to give the state of a :class:`_Sent` response to, as
    it gives one its own."""
    return kind.__new__(kind)


def _worker_bytes(response) -> float:
    """Bytes a worker process of :func:`material_spread` holds for the draws of
    ``response``: ``WORKER_PROCESS_BYTES``, what the draws share at most
    (:class:`~acoustic_spaces.engine.coherent.SameDelays`) and ``WORKER_RESPONSE_COPIES``
    times the response as it is sent to the process (:class:`_Sent`, pickled)."""
    import pickle

    from acoustic_spaces.engine.coherent import SameDelays

    sent = len(pickle.dumps(_Sent(response), protocol=pickle.HIGHEST_PROTOCOL))
    return WORKER_PROCESS_BYTES + SameDelays().limit + WORKER_RESPONSE_COPIES * sent


def _usable_cores() -> int:
    """The cores this process may run on: those of its CPU affinity where the system
    tells them (``os.process_cpu_count``, ``os.sched_getaffinity``), else all the
    computer's."""
    usable = getattr(os, "process_cpu_count", None)
    if usable is not None:
        return usable() or 1
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0)) or 1
    return os.cpu_count() or 1


def _worker_count(workers: int, responses, draws: int) -> int:
    """The worker processes :func:`material_spread` takes for ``draws`` draws of each of
    ``responses`` on at most ``workers`` (0 for every core,
    :func:`~acoustic_spaces.engine.run_size.worker_threads`): no more than the cores this
    process may run on (:func:`_usable_cores`), one each ``WORKER_DRAWS`` of all the
    draws at most, ``WINDOWS_MAX_WORKERS`` at most on Windows, and as many as hold the
    largest response's draws (:func:`_worker_bytes`) in ``WORKERS_MEMORY_SHARE`` of the
    computer's memory (:func:`~acoustic_spaces.engine.run_size.machine_memory`). 1 for
    none, and in a daemonic process (a :class:`multiprocessing.pool.Pool`'s), which may
    start none."""
    if workers == 1:
        return 1
    from acoustic_spaces.engine.run_size import machine_memory, worker_threads

    count = min(worker_threads(workers), _usable_cores(), draws * len(responses) // WORKER_DRAWS)
    if sys.platform == "win32":
        count = min(count, WINDOWS_MAX_WORKERS)
    if count < 2:
        return 1
    import multiprocessing

    if multiprocessing.current_process().daemon:
        return 1
    memory = machine_memory()
    if memory is not None:
        each = max(_worker_bytes(response) for response in responses)
        count = min(count, int(WORKERS_MEMORY_SHARE * memory // each))
    return max(1, count)


#: A worker process's own: the flag that stops its draws and the count of the draws
#: done, shared with the process that made it (:class:`_Workers`).
_WORKER: dict[str, Any] = {}


class _Stopped(Exception):
    """Raised in a worker process at a draw once the draws are stopped."""


def _worker_start(stop, done) -> None:
    """Start a worker process: keep ``stop`` and ``done``, leave Ctrl-C to the process
    that made it (which stops the draws by ``stop``), and end with that process."""
    import multiprocessing
    import signal
    import threading

    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _WORKER.update(stop=stop, done=done)
    parent = multiprocessing.parent_process()
    if parent is not None:
        threading.Thread(target=_end_with, args=(parent,), daemon=True).start()


def _end_with(parent) -> None:
    """End this process once the process ``parent`` has ended: a worker process whose
    maker was ended from outside would else wait for its next draws for ever."""
    parent.join()
    os._exit(1)


def _worker_draws(response, face_group, traced, taken, ratios, admittance_of, inputs):
    """:func:`_redrawn` in a worker process: each draw counted in the shared count when
    done, and none begun once the draws are stopped."""
    stop, done = _WORKER["stop"], _WORKER["done"]

    def told(k: int) -> None:
        if stop.value:
            raise _Stopped
        if k:
            with done.get_lock():
                done.value += 1

    out = _redrawn(response, face_group, traced, taken, ratios, admittance_of, inputs, told)
    with done.get_lock():
        done.value += 1
    return out


def _broken():
    """The error a worker process of :func:`material_spread` that ended early gives."""
    from concurrent.futures.process import BrokenProcessPool

    return BrokenProcessPool(
        "a worker process of the spread ended before its draws did (its own output, "
        "above, says why): it was killed or ran out of memory, say, or could not import "
        "the main module again, as spawning a process does: a script that gives workers "
        'must call the spread under if __name__ == "__main__":'
    )


class _Workers:
    """``count`` worker processes for the draws of :func:`material_spread`, started by
    spawning (on every platform: a forked copy of a process with the tracer's and the
    linear algebra's threads is not safe), each when a call finds no process idle. Each
    inherits the environment and the CPU affinity of this process and sets nothing of
    its linear algebra's threads, so that it runs the library's solvers (the
    admittances' fits) as this process does. ``close`` ends them.

    This process takes no lock that a worker process takes: it sets the flag that stops
    the draws, which has none, and reads the count of the draws done without the lock
    the processes add to it under. A process that ended while it held a lock (killed,
    out of memory) would leave it taken for ever, and this one waiting for it."""

    def __init__(self, count: int) -> None:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        context = multiprocessing.get_context("spawn")
        self.count = count
        self._stop = context.RawValue("b", 0)
        self._done = context.Value("q", 0)
        self._told: list[tuple[int, str]] = []
        self._pool = ProcessPoolExecutor(
            count,
            mp_context=context,
            initializer=_worker_start,
            initargs=(self._stop, self._done),
        )

    def close(self) -> None:
        """Stop the draws in progress at their next draw and end the processes."""
        self._stop.value = 1
        self._pool.shutdown(wait=True, cancel_futures=True)

    def _say(self, say) -> None:
        """``say`` the messages due: those of the draws done (``_told``, (draws, message)
        in their order)."""
        done = self._done.get_obj().value
        while self._told and self._told[0][0] <= done:
            say(self._told.pop(0)[1])

    def _run(self, function, calls: list[tuple], say) -> list:
        """``function`` of each of ``calls`` in the processes, at most one more in hand
        than there are processes, the results in their order; the messages due said
        meanwhile. What a call or ``say`` raises stops the others at their next draw,
        and is raised here."""
        from concurrent.futures import FIRST_COMPLETED, wait
        from concurrent.futures.process import BrokenProcessPool

        results: list = [None] * len(calls)
        running: dict = {}
        left = iter(enumerate(calls))
        try:
            while True:
                while len(running) <= self.count and (call := next(left, None)) is not None:
                    running[self._pool.submit(function, *call[1])] = call[0]
                self._say(say)
                if not running:
                    return results
                finished, _ = wait(running, timeout=_POLL_S, return_when=FIRST_COMPLETED)
                for future in finished:
                    results[running.pop(future)] = future.result()
        except BrokenProcessPool as exc:
            self._stop.value = 1
            raise _broken() from exc
        except BaseException:
            self._stop.value = 1
            for future in running:
                future.cancel()
            raise

    def redrawn(
        self,
        responses: list,
        face_group,
        traced,
        taken: np.ndarray,
        ratios,
        admittance_of: _Admittances,
        inputs: list,
        told: list[tuple[int, str]],
        say,
    ) -> list[tuple[list[RoomParameters], list[Levels]]]:
        """:func:`_redrawn` of each of ``responses`` (with its ``inputs``) for the draws
        ``taken``, as :func:`material_spread` takes them one after the other: each
        response's draws in ``count`` runs (fewer for fewer draws), each with its own
        :class:`~acoustic_spaces.engine.reweight.Redraws`, their results put back in
        order. The admittances the draws ask for are fitted first
        (:meth:`_Admittances.asked`), the nodes in the processes, so that none is fitted
        twice, and go with them. ``told`` holds (draw, message): each message is said
        once that many draws of all the responses, counted one after the other, are
        done, in its order."""
        from acoustic_spaces.engine.impedance import fit_admittance

        self._done.get_obj().value = 0
        self._told = list(told)
        self._say(say)
        total = traced.shape[1]
        nodes, rows = admittance_of.asked(taken, _reflected(responses, face_group, len(traced)))
        admittance_of.fit(
            nodes,
            rows,
            lambda absorptions: self._run(
                fit_admittance, [(row, total) for row in absorptions], say
            ),
        )
        runs = [part for part in np.array_split(np.arange(len(taken)), self.count) if part.size]
        calls = [
            (
                _Sent(response),
                face_group,
                traced,
                taken[run[0] : run[-1] + 1],
                ratios[run[0] : run[-1] + 1],
                admittance_of.part(taken[run[0] : run[-1] + 1]),
                inputs[n],
            )
            for n, response in enumerate(responses)
            for run in runs
        ]
        each = self._run(_worker_draws, calls, say)
        out = []
        for n in range(len(responses)):
            found, heard = [], []
            for done, said in each[n * len(runs) : (n + 1) * len(runs)]:
                found += done
                heard += said
            out.append((found, heard))
        return out


def material_spread(
    result,
    scene,
    face_group: np.ndarray,
    materials: Sequence[str],
    draws: int | str = DEFAULT_DRAWS,
    seed: int = 0,
    coverage: float = 0.95,
    rays: bool = True,
    progress=None,
    max_draws: int | None = None,
    one_sided: float = DEFAULT_ONE_SIDED,
    workers: int = 1,
) -> dict:
    """{(source, listener): :class:`Spread`} the spread of ``result``'s parameters, and
    of its levels and speech results (:attr:`Spread.levels`), that
    the uncertainty of its materials' absorption leads to, with the rays' random error
    (unless ``rays`` is False). ``result`` is ``scene`` simulated with ``face_group`` for
    ``materials`` (:func:`~acoustic_spaces.engine.reweight.groups_of` and
    ``simulate(groups=...)``). ``draws`` is their number, or ``ADAPTIVE``: batches of
    ``ADAPTIVE_BATCH``, ``ADAPTIVE_MIN_BATCHES`` or more, until every result of every
    response is stable by the test of JCGM 101 7.9 (:attr:`Spread.stable`),
    ``max_draws`` at most (default ``ADAPTIVE_MAX_DRAWS``). ``one_sided`` is the
    probability of the one-sided bounds, between 0.5 and 1. ``progress(message)``,
    if given, is called before each response's draws and every ``PROGRESS_DRAWS`` draws;
    an exception it raises (a cancel) stops the spread.

    With ``workers`` other than 1 (0 for every core) the draws are worked out in up to
    that many processes besides this one (:func:`_worker_count`): no more than the cores
    this process may run on, one each ``WORKER_DRAWS`` of all the draws at most and as
    many as ``WORKERS_MEMORY_SHARE`` of the computer's memory holds
    (:func:`_worker_bytes`). For fewer than two, and in a daemonic process (a
    :class:`multiprocessing.pool.Pool`'s), the draws are worked out here. The processes
    inherit this process's environment and CPU affinity and set nothing of the linear
    algebra's threads; a draw's products are added in a fixed order
    (:mod:`acoustic_spaces.products`), and the library's solvers (the admittances' fits)
    run there as here. The processes give the results worked out here, to the last bit
    where the linear algebra rounds the same numbers alike wherever they lie in memory:
    not Apple's Accelerate on an Intel Mac, where the admittances' fits may differ in
    their last digits as even one process's repeated fits may there. Each process takes
    a run of one response's draws at a time and holds that response, as traced and as a
    draw re-weights it, with what the run's draws share (up to 128 MiB of the coherent
    bands' delay phases and band grids) and a process's own, some 80 MiB. The
    admittances the draws ask for are fitted first, each once
    (:meth:`_Admittances.fit`): in the processes those of the nodes the draws take
    theirs between, here the others, as a material's as traced. ``progress`` is called
    here with the same messages in the same order, each once as many draws in all are
    done as before it one after the other; an exception it raises stops the processes
    within a draw, as does one raised in a process, which is raised here. A warning in a
    process follows the interpreter's ``-W`` options and ``PYTHONWARNINGS``, which the
    processes inherit, not filters set while this one runs. As with
    :mod:`multiprocessing`'s spawn start method, a process started so imports the main
    module again: a script that calls this with ``workers`` other than 1 must do so
    under ``if __name__ == "__main__":``, or each process runs the script again and the
    call ends with an error."""
    if not 0.0 < coverage < 1.0:
        raise ValueError("the coverage probability lies between 0 and 1")
    if not 0.5 < one_sided < 1.0:
        raise ValueError("the one-sided bounds' probability lies between 0.5 and 1")
    if not has_uncertainty(scene, materials):
        raise ValueError("no material on the surfaces has an absorption uncertainty")
    if isinstance(workers, bool) or not isinstance(workers, numbers.Integral) or workers < 0:
        raise ValueError("give the spread's worker processes as a whole number, 0 for every core")
    adaptive = draws == ADAPTIVE
    limit = ADAPTIVE_MAX_DRAWS if max_draws is None else max_draws
    first = ADAPTIVE_MIN_BATCHES * ADAPTIVE_BATCH
    if adaptive and limit < first:
        raise ValueError(f"the adaptive spread needs {first} draws or more")
    if not adaptive and (isinstance(draws, str) or draws < 2):
        raise ValueError(f"the spread needs 2 draws or more, or {ADAPTIVE}")
    traced = np.array([scene.materials[n].coefficients("octave")[0] for n in materials])
    say = progress or (lambda _: None)
    tallies = {}
    # The sound power, background noise and talker each response's levels are found with.
    inputs = {key: scene.level_inputs(key[0]) for key in result.responses}
    for key, response in result.responses.items():
        batches = len(response.late_batches) if rays else 0
        errors = response.standard_errors() if batches >= MIN_BATCHES else None
        level_errors = None if errors is None else response.level_errors(*inputs[key])
        tallies[key] = _Tally(
            errors, 0 if errors is None else batches, coverage, one_sided, level_errors
        )
    admittance_of: _Admittances | None = None
    steps = [
        ADMITTANCE_STEPS[getattr(uncertainty_of(scene, n), "distribution", "normal")]
        for n in materials
    ]
    limits = [_limits(scene.materials[n], own) for n, own in zip(materials, traced, strict=True)]
    stable: bool | None = None
    taken_so_far = 0
    count = _worker_count(
        workers, list(result.responses.values()), first if adaptive else int(draws)
    )
    pool = None
    try:
        if count > 1:
            pool = _Workers(count)
        while True:
            if adaptive:
                batch = taken_so_far // ADAPTIVE_BATCH
                # Each batch from streams of its own, so that the first ones are the same
                # however many follow.
                taken, deviates, widths = _draws(scene, materials, ADAPTIVE_BATCH, [seed, 2, batch])
                stream = [seed, 3, batch]
                if admittance_of is None:
                    admittance_of = _Admittances(traced, widths, limits)
                admittance_of.along(taken, deviates, steps)
            else:
                taken, deviates, widths = _draws(scene, materials, draws, seed)
                # The rays' deviates from a stream of their own, so that the absorption's
                # draws stay those of ``seed``.
                stream = [seed, 1]
                admittance_of = _Admittances(traced, widths, limits)
                admittance_of.over(taken, deviates)
            ratios = [log_ratio(traced, drawn) for drawn in taken]
            of = "" if adaptive else f" of {draws}"
            told = [
                f"the spread: {key[0]} -> {key[1]} ({n} of {len(result.responses)}), draw "
                for n, key in enumerate(result.responses, start=1)
            ]
            if pool is None:
                each = []
                for n, (key, response) in enumerate(result.responses.items()):
                    each.append(
                        _redrawn(
                            response,
                            face_group,
                            traced,
                            taken,
                            ratios,
                            admittance_of,
                            inputs[key],
                            lambda k, told=told[n], first=taken_so_far, of=of: (
                                k % PROGRESS_DRAWS == 0 and say(f"{told}{first + k + 1}{of}")
                            ),
                        )
                    )
            else:
                each = pool.redrawn(
                    list(result.responses.values()),
                    face_group,
                    traced,
                    taken,
                    ratios,
                    admittance_of,
                    [inputs[key] for key in result.responses],
                    [
                        (n * len(taken) + k, f"{told[n]}{taken_so_far + k + 1}{of}")
                        for n in range(len(told))
                        for k in range(0, len(taken), PROGRESS_DRAWS)
                    ],
                    say,
                )
            for key, (found, heard) in zip(result.responses, each, strict=True):
                # Each response from the start of the stream: its spread is the same
                # whichever other responses the run has.
                tallies[key].add(found, np.random.default_rng(stream), heard)
            taken_so_far += len(taken)
            if not adaptive:
                break
            if taken_so_far >= first:
                stable = all(tally.unstable() is None for tally in tallies.values())
                if stable or taken_so_far + ADAPTIVE_BATCH > limit:
                    break
    finally:
        if pool is not None:
            pool.close()
    defaults, full = assumed(scene, materials), held(scene, materials)
    return {
        key: dataclasses.replace(
            tally.spread(stable),
            not_counted=edge_errors(result.responses[key], result.settings),
            assumed=defaults,
            held=full,
        )
        for key, tally in tallies.items()
    }


def _over_two_edges(early) -> bool:
    """Whether any of the ``early`` paths bends over two edges: a path over edges with
    four corners more than its reflections (the source, the points on the two edges and
    the listener)."""
    points = getattr(early, "points", None)
    if not points:
        return False
    return any(len(points[i]) == early.order[i] + 4 for i in np.flatnonzero(early.edge >= 0))


def edge_errors(response, settings) -> dict[str, np.ndarray]:
    """{name: (bands,) dB} the method's errors over edges (:data:`EDGE_ERRORS_DB`) that
    ``response`` has, simulated with ``settings`` (the run's, not the scene's where they
    differ), in each band as the band adds its early paths: none without paths over an
    edge; over two edges where ``response`` has a path over two edges (with
    ``second_order``, and over thin slabs with ``first_order`` and ``direct``), and with
    a path reflected on both sides of an edge left out with ``one_side``. Each in the
    bands where a path over an edge has energy (NaN in the others), and ``whole rows``,
    the error of the solver for whole rows, in the bands where its path has: where that
    solver took a row's sound whole, the paths over the row's edges have none."""
    early = response.early
    if early.edge is None:
        return {}
    bands = early.energy.shape[1]
    if bands != len(EDGE_ERRORS_DB["one edge"]["pressure"]):
        return {}  # measured in octave bands only
    over = np.any(early.energy[early.edge >= 0] > 0.0, axis=0)
    whole = np.any(early.energy[early.edge == ROW] > 0.0, axis=0)
    coherent = 0 if early.spectrum is None else early.spectrum.shape[1]
    settings = settings.early
    names: dict[str, np.ndarray] = {}
    if over.any():
        names["one edge"] = over
        if settings.diffraction != "direct" and settings.diffraction_reflections == "one_side":
            names["one side"] = over
        if settings.diffraction == "second_order" or _over_two_edges(early):
            names["two edges"] = over
        names["corners of edges"] = over
    if whole.any():
        names["whole rows"] = whole
    out = {}
    for name, there in names.items():
        bound = EDGE_ERRORS_DB[name]
        listed = [
            bound["pressure"][b] if b < coherent else bound["energy"][b] for b in range(bands)
        ]
        out[name] = np.where(there, listed, math.nan)
    return out


def with_spread(
    result,
    scene,
    face_group,
    materials,
    draws: int | str = DEFAULT_DRAWS,
    seed: int = 0,
    progress=None,
    one_sided: float = DEFAULT_ONE_SIDED,
    workers: int = 1,
):
    """``result`` with its ``spreads`` (:func:`material_spread`, which ``progress``,
    ``one_sided`` and ``workers`` go to), or as it is when no material on the surfaces
    has an absorption uncertainty (:func:`has_uncertainty`)."""
    if not has_uncertainty(scene, materials):
        return result
    spreads = material_spread(
        result,
        scene,
        face_group,
        materials,
        draws=draws,
        seed=seed,
        progress=progress,
        one_sided=one_sided,
        workers=workers,
    )
    return dataclasses.replace(result, spreads=spreads)


__all__ = [
    "ADAPTIVE",
    "ADAPTIVE_BATCH",
    "ADAPTIVE_MAX_DRAWS",
    "ADAPTIVE_MIN_BATCHES",
    "DEFAULT_DRAWS",
    "DEFAULT_ONE_SIDED",
    "EDGE_ERRORS_DB",
    "MAX_ABSORPTION",
    "MIN_BATCHES",
    "WINDOWS_MAX_WORKERS",
    "WORKERS_MEMORY_SHARE",
    "WORKER_DRAWS",
    "WORKER_PROCESS_BYTES",
    "WORKER_RESPONSE_COPIES",
    "LevelSpread",
    "Spread",
    "absorption_draws",
    "absorption_nodes",
    "edge_errors",
    "grounds_left_out",
    "held",
    "material_spread",
    "numerical_tolerance",
    "spread_groups",
    "with_spread",
]
