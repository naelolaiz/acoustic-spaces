"""Pydantic models for the scene file.

A scene file is YAML with this shape::

    name: Small lecture room
    geometry:
      file: room.obj          # relative to the scene file
      units: m
    materials:
      plaster:
        absorption: [0.01, 0.02, 0.02, 0.03, 0.04, 0.05, 0.05, 0.05]
        scattering: 0.1
      audience:
        preset: audience_upholstered_chairs_1   # built-in database entry
        scattering: theatre_audience
      panels:
        file: panels.csv                        # BRAS-style coefficient table
    assignments:
      walls: plaster           # geometry group, material or layer name -> material
      seats: audience
    default_material: plaster  # for surfaces no assignment matches
    sources:
      - name: speaker
        position: [2.0, 1.5, 1.2]
        directivity: cardioid  # or {pattern: [...per band]} or {file: speaker.sofa}
    listeners:
      - name: row-3
        position: [6.0, 1.5, 1.2]
        orientation: {yaw: 180, pitch: 0, roll: 0}
    simulation:
      early: {method: ray_tracing, max_order: 3, diffraction: first_order}
      late: {method: stochastic_ray_tracing}
    outputs:                   # formats for the simulate command (default: mono)
      - mono
      - binaural               # spherical head model; or {format: binaural, hrtf: x.sofa}
      - {format: ambisonics, order: 3}
      - {format: loudspeakers, layout: "5.0"}

Coordinates are in metres after unit conversion, with +z up. Coefficient lists have
one value per octave band in ``OCTAVE_BANDS_HZ`` or per third-octave band in
``THIRD_OCTAVE_BANDS_HZ``; ``simulation.bands`` sets which bands a simulation runs in,
and each list converts to them. Relative paths are resolved against the scene file's
folder.
"""

from __future__ import annotations

import contextvars
import difflib
import functools
import math
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal, get_args

import numpy as np
import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveFloat,
    PrivateAttr,
    SerializerFunctionWrapHandler,
    ValidationInfo,
    field_validator,
    model_serializer,
    model_validator,
)
from pydantic_core import PydanticCustomError

from acoustic_spaces.air import SOUND_SPEED_0C
from acoustic_spaces.materials import (
    OCTAVE_BANDS_HZ,
    THIRD_OCTAVE_BANDS_HZ,
    builtin_database,
    read_coefficients_csv,
)
from acoustic_spaces.materials.bands import (
    Resolution,
    convert,
    finer_than_octaves,
    gain_levels,
    power_levels,
    to_bands,
)
from acoustic_spaces.materials.ground import PRESETS as GROUND_PRESETS
from acoustic_spaces.materials.ground import band_absorption, surface_impedance
from acoustic_spaces.materials.libraries import find_material, read_library
from acoustic_spaces.parameters import SPEECH_SPECTRUM_DB, VOCAL_EFFORT_DB_A, VocalEffort
from acoustic_spaces.recordings import ALIASES as RECORDING_ALIASES
from acoustic_spaces.recordings import ALL_STEMS, STEM_NAMES
from acoustic_spaces.recordings import NAMES as RECORDING_NAMES

Vector3 = tuple[float, float, float]
Coefficient = Annotated[float, Field(ge=0.0, le=1.0)]


class _UniqueKeyLoader(yaml.SafeLoader):
    """PyYAML's safe loader, refusing a key written twice in one mapping, of which
    PyYAML keeps the last: a second ``materials:`` or a source's ``position`` given twice
    would drop the first without a word."""

    def construct_mapping(self, node, deep=False):
        if isinstance(node, yaml.MappingNode):
            seen = set()
            for key_node, _value in node.value:
                if key_node.tag == "tag:yaml.org,2002:merge":
                    continue  # ``<<: *defaults``, whose keys the mapping's own override
                key = self.construct_object(key_node, deep=deep)
                try:
                    repeated = key in seen
                except TypeError:
                    continue  # unhashable, which PyYAML refuses below
                if repeated:
                    raise yaml.constructor.ConstructorError(
                        "while reading a mapping",
                        node.start_mark,
                        f"found the key {key!r} twice",
                        key_node.start_mark,
                    )
                seen.add(key)
        return super().construct_mapping(node, deep=deep)


def load_yaml(stream):
    """YAML text or an open file as data, as ``yaml.safe_load`` reads it, but refusing
    a key written twice in one mapping (``yaml.YAMLError``)."""
    return yaml.load(stream, Loader=_UniqueKeyLoader)


class _ReadableDumper(yaml.SafeDumper):
    """PyYAML's safe dumper, writing each list of plain values (numbers, names, true or
    false) on one line in brackets, as the example scenes do, instead of an item a
    line."""


def _represent_list(dumper: yaml.SafeDumper, data: list) -> yaml.SequenceNode:
    plain = bool(data) and all(
        item is None or isinstance(item, (str, int, float, bool)) for item in data
    )
    return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=plain)


_ReadableDumper.add_representer(list, _represent_list)


class _Model(BaseModel):
    # Unknown keys are typing mistakes; NaN and infinity (YAML's .nan and .inf) are
    # no positions, angles or coefficients.
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


def _group_path(value: str | None) -> str | None:
    """A group's names from the outermost in, joined with "/" and without spaces around
    them."""
    if value is None:
        return None
    parts = [part.strip() for part in value.split("/")]
    if not all(parts):
        raise ValueError(f"group {value!r} has an empty name between its '/'")
    return "/".join(parts)


def _group_field():
    return Field(
        default=None,
        description=(
            "the group it belongs to in the editor's scene tree; groups nest with '/' "
            "(PA/Delays is the group Delays in the group PA)"
        ),
    )


def _enabled_field():
    return Field(
        default=None,
        description=(
            "false leaves it out of simulations, maps and checks; it stays in the scene, "
            "and the editor draws it faded"
        ),
    )


def _per_band(name: str, value: list[float]) -> list[float]:
    if len(value) != len(OCTAVE_BANDS_HZ):
        raise ValueError(f"expected {len(OCTAVE_BANDS_HZ)} {name} values, got {len(value)}")
    return value


def _per_band_or_third(name: str, value: list) -> list:
    if len(value) not in (len(OCTAVE_BANDS_HZ), len(THIRD_OCTAVE_BANDS_HZ)):
        raise ValueError(
            f"expected {len(OCTAVE_BANDS_HZ)} {name} values (octave bands) or "
            f"{len(THIRD_OCTAVE_BANDS_HZ)} (third-octave bands), got {len(value)}"
        )
    return value


def _from_data(frequencies, values) -> tuple[list[float], list[int]]:
    """Coefficients at arbitrary frequencies on third-octave bands when the data has
    that detail, else on octave bands, and the bands copied from the nearest one."""
    resolution = "third_octave" if finer_than_octaves(frequencies) else "octave"
    return to_bands(frequencies, values, resolution)


def _resolve_path(value: Path, info: ValidationInfo) -> Path:
    base_dir = (info.context or {}).get("base_dir")
    if base_dir is not None and not value.is_absolute():
        return (Path(base_dir) / value).resolve()
    return value


def _describe(origin: str, extrapolated: list[int]) -> str:
    if not extrapolated:
        return origin
    bands = ", ".join(str(f) for f in extrapolated)
    return f"{origin} ({bands} Hz copied from the nearest band)"


class Orientation(_Model):
    """Yaw, pitch and roll in degrees; all zero looks down +x with +z up.

    Yaw turns left (from +x towards +y), pitch looks up, and roll tilts the head to the
    right (the left ear goes up), applied in the order roll, pitch, yaw.
    """

    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0

    def forward(self) -> tuple[float, float, float]:
        """Unit vector of the look direction: yaw turns from +x towards +y, pitch up."""
        yaw, pitch = math.radians(self.yaw), math.radians(self.pitch)
        return (
            math.cos(pitch) * math.cos(yaw),
            math.cos(pitch) * math.sin(yaw),
            math.sin(pitch),
        )

    def rotation(self) -> list[list[float]]:
        """3 x 3 matrix whose columns are the forward, left and up axes in room
        coordinates; it turns head coordinates (x forward, y left, z up) into room ones."""
        cy, sy = math.cos(math.radians(self.yaw)), math.sin(math.radians(self.yaw))
        cp, sp = math.cos(math.radians(self.pitch)), math.sin(math.radians(self.pitch))
        cr, sr = math.cos(math.radians(self.roll)), math.sin(math.radians(self.roll))
        forward = (cp * cy, cp * sy, sp)
        left = (-cy * sp * sr - sy * cr, -sy * sp * sr + cy * cr, cp * sr)
        up = (
            forward[1] * left[2] - forward[2] * left[1],
            forward[2] * left[0] - forward[0] * left[2],
            forward[0] * left[1] - forward[1] * left[0],
        )
        return [[forward[i], left[i], up[i]] for i in range(3)]


#: Names an outdoor scene gives its surfaces by kind; buildings and barriers take others.
OUTDOOR_NAMES = ("ground", "sky", "walls", "roofs", "buildings", "barriers", "zones")
#: The material of the sky of an outdoor scene unless the scene names its own: an
#: opening, which lets all sound out of the scene.
SKY = "sky"


def sky_material() -> Material:
    """The open sky: a surface that lets all sound through and reflects none."""
    return Material(transmission=1.0, scattering=0.0, source="the open sky")


class GroundZone(_Model):
    """A part of the ground with a material of its own (a road through a field, a lawn,
    a pond): a polygon on the ground, its surfaces ``<name>``, ``zones`` and ``ground``
    (an assignment to the zone's name wins over one to ``ground``). The part of it past
    the ground's edge is left out."""

    name: str | None = Field(default=None, description="None: zone_1, zone_2...")
    polygon: list[tuple[float, float]] = Field(
        min_length=3, description="(x, y) corners of the zone, in order"
    )


class Terrain(_Model):
    """Uneven ground: its heights on a square grid, from a file or given here (see
    :mod:`acoustic_spaces.geometry.terrain`). Between the grid's nodes the ground is
    bilinear, past its edge it goes on at the height of the edge, and the scene's ground
    is the grid sampled over the ground's extent, so the extent must lie inside the
    grid. Lengths are in the geometry's units."""

    file: Path | None = Field(
        default=None,
        description=(
            "an Esri ASCII grid (.asc) or x y z points on a regular grid (.xyz, .txt, .csv); "
            "ground.map_origin is subtracted from its coordinates"
        ),
    )
    heights: list[list[float]] | None = Field(
        default=None,
        description=(
            "the heights row by row: each row along x from origin's x, the rows along y "
            "from origin's y, spacing apart"
        ),
    )
    origin: tuple[float, float] = Field(
        default=(0.0, 0.0), description="heights: (x, y) of the first height of the first row"
    )
    spacing: PositiveFloat | None = Field(
        default=None, description="heights: the distance between neighbouring heights"
    )

    @field_validator("file")
    @classmethod
    def _resolve_file(cls, value: Path | None, info: ValidationInfo) -> Path | None:
        return None if value is None else _resolve_path(value, info)

    @model_validator(mode="after")
    def _one_source(self) -> Terrain:
        if (self.file is None) == (self.heights is None):
            raise ValueError("terrain takes a file or heights, one of them")
        if self.heights is not None:
            if self.spacing is None:
                raise ValueError("terrain heights need their spacing")
            rows = self.heights
            if len(rows) < 2 or any(len(row) != len(rows[0]) for row in rows) or len(rows[0]) < 2:
                raise ValueError(
                    "terrain heights are at least two rows of at least two values, all the "
                    "rows as long as the first"
                )
        elif self.spacing is not None or tuple(self.origin) != (0.0, 0.0):
            raise ValueError("a terrain file has its own spacing and origin; leave them out")
        return self


class BuildingFile(_Model):
    """Buildings from a map: a GeoJSON file whose ``Polygon`` and ``MultiPolygon``
    features are footprints (see :mod:`acoustic_spaces.geometry.terrain`), each raised
    to the height a property gives. Its coordinates are in the geometry's units on a
    plane (not longitude and latitude), and ``ground.map_origin`` is subtracted from
    them."""

    file: Path = Field(description="a GeoJSON file of building footprints")
    height: str | PositiveFloat = Field(
        default="height",
        description="the property that holds each building's height, or one height for all",
    )
    default_height: PositiveFloat | None = Field(
        default=None, description="the height of buildings whose property is missing"
    )
    name: str = Field(
        default="name",
        description="the property that holds each building's name; without it, building_<n>",
    )
    without: list[str] | None = Field(
        default=None, description="buildings of the file left out, by name"
    )

    @field_validator("file")
    @classmethod
    def _resolve_file(cls, value: Path, info: ValidationInfo) -> Path:
        return _resolve_path(value, info)

    @model_validator(mode="after")
    def _consistent(self) -> BuildingFile:
        if not isinstance(self.height, str) and self.default_height is not None:
            raise ValueError("default_height goes with a height property; one height is given")
        if isinstance(self.height, str) and not self.height:
            raise ValueError("height names the property that holds the height, or is a number")
        if not self.name:
            raise ValueError("name names the property that holds the name")
        return self


class Ground(_Model):
    """Flat ground under an open sky, or a terrain, which makes the scene an outdoor one
    (see :mod:`acoustic_spaces.geometry.outdoor`). Lengths are in the geometry's
    units."""

    height: float = Field(
        default=0.0,
        description="height (z) of the flat ground; with a terrain, added to its heights",
    )
    terrain: Terrain | None = Field(
        default=None, description="uneven ground: heights on a grid, from a file or given"
    )
    map_origin: tuple[float, float] | None = Field(
        default=None,
        description=(
            "the point of the map files' coordinates (the terrain's and the buildings "
            "file's) that becomes the scene's (0, 0): subtracted from them"
        ),
    )
    extent: tuple[tuple[float, float], tuple[float, float]] | None = Field(
        default=None,
        description=(
            "[[x_min, y_min], [x_max, y_max]] of the ground; None: the buildings, barriers "
            "and model file, with margin round them, or the whole terrain"
        ),
    )
    margin: PositiveFloat = Field(
        default=30.0,
        description=(
            "ground round the buildings, barriers and model file when extent is left out "
            "(a terrain sets the ground's size itself), and sky above the highest of them "
            "when sky is"
        ),
    )
    sky: PositiveFloat | None = Field(
        default=None,
        description=(
            "height of the open sky above the ground; None: margin above the highest "
            "building, barrier or model"
        ),
    )
    zones: list[GroundZone] | None = Field(
        default=None,
        description="parts of the ground with materials of their own; they may not overlap",
    )

    def zone_names(self) -> list[str]:
        """The zones' names, ``zone_<n>`` for those without one."""
        return [z.name or f"zone_{k + 1}" for k, z in enumerate(self.zones or [])]

    @model_validator(mode="after")
    def _extent_has_area(self) -> Ground:
        if self.extent is not None:
            (x0, y0), (x1, y1) = self.extent
            if not (x0 < x1 and y0 < y1):
                raise ValueError(
                    "ground extent is [[x_min, y_min], [x_max, y_max]], each min < max"
                )
        return self

    def height_grid(self):
        """The terrain as a :class:`~acoustic_spaces.geometry.terrain.HeightGrid` in the
        geometry's units, ``map_origin`` subtracted and ``height`` not yet added; None
        for flat ground."""
        from acoustic_spaces.geometry.terrain import HeightGrid

        if self.terrain is None:
            return None
        if self.terrain.file is not None:
            grid = _height_grid_file(self.terrain.file)
        else:
            try:
                grid = HeightGrid(self.terrain.origin, self.terrain.spacing, self.terrain.heights)
            except ValueError as exc:
                raise ValueError(f"terrain: {exc}") from None
            return grid
        if self.map_origin is not None:
            grid = grid.shifted(-self.map_origin[0], -self.map_origin[1])
        return grid


def _height_grid_file(path: Path):
    """The grid in a terrain file, read once per version of the file."""
    try:
        stat = path.stat()
    except OSError:
        raise ValueError(f"terrain file {path} cannot be read") from None
    return _cached_height_grid(str(path), stat.st_mtime_ns, stat.st_size)


@functools.lru_cache(maxsize=8)
def _cached_height_grid(path: str, mtime_ns: int, size: int):
    from acoustic_spaces.geometry.terrain import read_height_grid

    return read_height_grid(path)


@functools.lru_cache(maxsize=8)
def _cached_footprints(
    path: str, mtime_ns: int, size: int, height: str | float, name: str, default: float | None
) -> tuple:
    from acoustic_spaces.geometry.terrain import read_footprints

    return tuple(read_footprints(path, height, name, default))


class Building(_Model):
    """A building standing on the ground: its footprint raised to a height (surfaces
    ``<name>_wall_1``..., ``<name>_walls``, ``<name>_roof``, and ``walls``, ``roofs``
    and ``buildings`` for all of them)."""

    name: str | None = Field(default=None, description="None: building_1, building_2...")
    footprint: list[tuple[float, float]] = Field(
        min_length=3, description="(x, y) corners of the footprint, in order"
    )
    height: PositiveFloat = Field(description="height of the roof above the ground")


class Barrier(_Model):
    """A thin screen standing on the ground along a path (surfaces ``<name>`` and
    ``barriers``)."""

    name: str | None = Field(default=None, description="None: barrier_1, barrier_2...")
    path: list[tuple[float, float]] = Field(
        min_length=2, description="(x, y) points along the barrier, in order"
    )
    height: PositiveFloat = Field(description="height of its top above the ground")


#: The foliage presets: ``dense``, ISO 9613-2's dense foliage, and ``none``, bare stems.
FOLIAGE_PRESETS = ("dense", "none")
#: ISO 9613-2 (1996), Annex A, Table A.1: what dense foliage takes from sound passing 20
#: to 200 m through it, dB per metre in the octave bands of ``OCTAVE_BANDS_HZ``.
DENSE_FOLIAGE_DB_PER_M = (0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.09, 0.12)


class Foliage(_Model):
    """What the leaves and twigs of a vegetation volume take from sound passing through
    it, per metre: a preset, an attenuation per band, or the leaves themselves, their
    area per cubic metre and their width, from which the engine works out what they
    scatter and absorb in each band. ``albedo`` is the share of an attenuation that
    they scatter on, the rest they absorb; ``asymmetry`` how far forward they scatter
    it (the mean cosine of the angle, as in a Henyey-Greenstein phase function); leaves
    given by their size and density work both out for themselves."""

    preset: Literal["dense", "none"] | None = Field(
        default=None,
        description=(
            "dense: ISO 9613-2's dense foliage (Annex A), its attenuation from 20 to 200 m "
            "of foliage per metre; none: no foliage (bare stems, winter)"
        ),
    )
    attenuation: list[Annotated[float, Field(ge=0.0, le=10.0)]] | None = Field(
        default=None,
        description="dB per metre per octave or third-octave band, when no preset says it",
    )
    leaf_area_per_m3: PositiveFloat | None = Field(
        default=None,
        le=50.0,
        description=(
            "the leaves' area (one side's), square metres per cubic metre of the volume, "
            "with leaf_width: the engine works out what they scatter and absorb in each "
            "band from thin rigid discs of that size, turned every way alike"
        ),
    )
    leaf_width: PositiveFloat | None = Field(
        default=None,
        le=1.0,
        description="a leaf's width (m): the diameter of a disc of a leaf's area",
    )
    albedo: Coefficient = Field(
        default=0.0,
        description="share of what the foliage takes that it scatters on rather than absorbs",
    )
    asymmetry: float = Field(
        default=0.0,
        ge=-0.9,
        le=0.9,
        description=(
            "mean cosine of the angle the foliage scatters sound through: 0 every way "
            "alike, towards 1 onwards"
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _from_preset(cls, data):
        if isinstance(data, str):
            data = {"preset": data}
        if isinstance(data, dict) and data.get("preset") is not None:
            preset = data["preset"]
            if preset not in FOLIAGE_PRESETS:
                close = difflib.get_close_matches(str(preset), list(FOLIAGE_PRESETS), n=1)
                hint = f"; did you mean {close[0]}?" if close else ""
                raise ValueError(
                    f"no foliage preset named {preset!r}{hint} (the presets are "
                    f"{', '.join(FOLIAGE_PRESETS)})"
                )
        return data

    @field_validator("attenuation")
    @classmethod
    def _bands(cls, value: list[float] | None) -> list[float] | None:
        return None if value is None else _per_band_or_third("attenuation", value)

    @model_validator(mode="after")
    def _one_way(self) -> Foliage:
        if (self.leaf_area_per_m3 is None) != (self.leaf_width is None):
            raise ValueError("leaf_area_per_m3 and leaf_width go together")
        ways = [
            w
            for w, given in (
                ("a preset", self.preset is not None),
                ("an attenuation per band", self.attenuation is not None),
                ("leaves by their area and width", self.leaf_area_per_m3 is not None),
            )
            if given
        ]
        if len(ways) != 1:
            raise ValueError(
                "foliage takes a preset, an attenuation per band or leaves by their area and "
                "width, one of them"
            )
        if self.preset == "none" and (self.albedo or self.asymmetry):
            raise ValueError("foliage none has nothing to scatter: leave out albedo and asymmetry")
        if self.leaf_area_per_m3 is not None and (self.albedo or self.asymmetry):
            raise ValueError(
                "leaves given by their area and width work out what they scatter: leave out "
                "albedo and asymmetry"
            )
        return self

    @property
    def bare(self) -> bool:
        """Whether there is no foliage."""
        if self.preset is not None:
            return self.preset == "none"
        if self.leaf_area_per_m3 is not None:
            return False
        return not any(self.attenuation)

    def attenuation_db(
        self, resolution: Resolution = "octave", speed_of_sound: float = 343.0
    ) -> np.ndarray:
        """dB per metre in each band at ``resolution``: what the foliage takes in all,
        scattered on or absorbed; leaves given by their area and width take it for sound
        at ``speed_of_sound`` (m/s)."""
        if self.leaf_area_per_m3 is not None:
            from acoustic_spaces.engine.vegetation import DB_PER_NEPER, leaves_medium

            medium = leaves_medium(
                self.leaf_area_per_m3, self.leaf_width, resolution, speed_of_sound
            )
            return medium.extinction * DB_PER_NEPER
        if self.preset == "none":
            values = [0.0] * len(OCTAVE_BANDS_HZ)
        elif self.preset == "dense":
            values = list(DENSE_FOLIAGE_DB_PER_M)
        else:
            values = self.attenuation
        return np.asarray(convert(values, resolution), dtype=float)

    def describe(self) -> str:
        if self.preset is not None:
            return f"{self.preset} foliage" if self.preset == "dense" else "no foliage"
        if self.leaf_area_per_m3 is not None:
            return f"leaves of {self.leaf_area_per_m3:g} m²/m³, {self.leaf_width:g} m wide"
        return "foliage of " + "/".join(f"{v:g}" for v in self.attenuation) + " dB/m"


class Stems(_Model):
    """The trunks and stems of a vegetation volume: upright rigid cylinders, which
    scatter sound sideways, all of it (Bullen and Fricke 1982)."""

    per_m2: PositiveFloat = Field(le=100.0, description="stems per square metre of ground")
    diameter: PositiveFloat = Field(le=5.0, description="their mean diameter (m)")


class Vegetation(_Model):
    """Plants standing on the ground outdoors: a volume through which sound loses some of
    itself, scattered on or absorbed. Its shape is one of a ``footprint`` raised from
    ``base`` to ``height`` (a tree belt, a wood), a ``path`` of a ``width`` (a hedge),
    or a lone tree's crown over ``tree``: a spheroid ``crown_diameter`` across from
    ``base`` to ``height``. Lengths and heights are in the geometry's units, over the
    ground; ``foliage`` and ``stems`` say what fills it."""

    name: str | None = Field(default=None, description="None: vegetation_1, vegetation_2...")
    footprint: list[tuple[float, float]] | None = Field(
        default=None, min_length=3, description="(x, y) corners of a belt or wood, in order"
    )
    path: list[tuple[float, float]] | None = Field(
        default=None, min_length=2, description="(x, y) points along a hedge, in order"
    )
    width: PositiveFloat | None = Field(default=None, description="a hedge's width")
    tree: tuple[float, float] | None = Field(default=None, description="(x, y) of a lone tree")
    crown_diameter: PositiveFloat | None = Field(
        default=None, description="how wide a lone tree's crown is"
    )
    height: PositiveFloat = Field(description="height of the top over the ground")
    base: float = Field(
        default=0.0,
        ge=0.0,
        description="height of the bottom over the ground; a tree's, where its crown starts",
    )
    foliage: Foliage = Field(
        default_factory=lambda: Foliage(preset="dense"),
        description=(
            "what the leaves and twigs take: a preset (dense, none), values, or the leaves "
            "by their area and width"
        ),
    )
    stems: Stems | None = Field(default=None, description="trunks and stems in it, if any")

    @model_validator(mode="after")
    def _one_shape(self) -> Vegetation:
        given = [k for k in ("footprint", "path", "tree") if getattr(self, k) is not None]
        if len(given) != 1:
            raise ValueError("vegetation needs exactly one of footprint, path or tree")
        if (self.width is not None) != (self.path is not None):
            raise ValueError("width goes with path, and a path needs it")
        if (self.crown_diameter is not None) != (self.tree is not None):
            raise ValueError("crown_diameter goes with tree, and a tree needs it")
        if self.base >= self.height:
            raise ValueError(f"base ({self.base:g}) must be below height ({self.height:g})")
        if self.foliage.bare and self.stems is None:
            raise ValueError("vegetation with no foliage and no stems does nothing")
        return self

    @property
    def kind(self) -> Literal["belt", "hedge", "tree"]:
        """belt (a footprint), hedge (a path) or tree."""
        if self.footprint is not None:
            return "belt"
        return "hedge" if self.path is not None else "tree"

    def describe(self) -> str:
        """What fills it, as text: its foliage and stems."""
        parts = [] if self.foliage.bare else [self.foliage.describe()]
        if self.stems is not None:
            parts.append(f"{self.stems.per_m2:g} stems/m², {self.stems.diameter:g} m across")
        return ", ".join(parts) or "nothing"


class Geometry(_Model):
    """The room's surfaces: a CAD file, or a box or extruded floor plan built from
    dimensions (surfaces ``floor``, ``ceiling``, ``walls`` and ``wall_1``, ``wall_2``...).

    Outdoors, ``ground`` lays flat ground under an open sky, with ``buildings`` and
    ``barriers`` built on it and, from ``file``, any other objects standing on it.
    ``vegetation`` adds trees, hedges and belts of them, which are no surfaces: sound
    passes through them, losing some of itself."""

    file: Path | None = Field(
        default=None,
        description=(
            "mesh file: OBJ, STL, PLY, OFF, glTF/GLB, DXF, Collada, IFC (ifc extra) or "
            "SketchUp (sketchup extra)"
        ),
    )
    box: tuple[PositiveFloat, PositiveFloat, PositiveFloat] | None = Field(
        default=None, description="length (x), width (y) and height (z) of a rectangular room"
    )
    floor_plan: list[tuple[float, float]] | None = Field(
        default=None, min_length=3, description="(x, y) corners of the floor, in order"
    )
    height: PositiveFloat | None = Field(default=None, description="floor_plan: room height")
    units: Literal["m", "cm", "mm", "in", "ft"] | None = Field(
        default=None,
        description=(
            "unit of the coordinates and dimensions; None takes the units a DXF "
            "($INSUNITS), IFC or Collada file records, and metres otherwise"
        ),
    )
    up_axis: Literal["y", "z"] | None = Field(
        default=None, description="vertical axis of the file; None uses the format's convention"
    )
    space: str | None = Field(
        default=None,
        description=(
            "IFC file: the room (IfcSpace, by name, long name or GlobalId) to take on its "
            "own, from its space boundaries; None reads every building element"
        ),
    )

    ground: Ground | None = Field(
        default=None, description="ground (flat, or a terrain) under an open sky: an outdoor scene"
    )
    buildings: list[Building] | None = Field(
        default=None, description="outdoors: buildings standing on the ground"
    )
    buildings_file: BuildingFile | None = Field(
        default=None, description="outdoors: buildings from a map (GeoJSON footprints)"
    )
    barriers: list[Barrier] | None = Field(
        default=None, description="outdoors: thin screens standing on the ground"
    )
    vegetation: list[Vegetation] | None = Field(
        default=None, description="outdoors: trees, hedges and belts of them"
    )

    @field_validator("file")
    @classmethod
    def _resolve_file(cls, value: Path | None, info: ValidationInfo) -> Path | None:
        return None if value is None else _resolve_path(value, info)

    @model_validator(mode="after")
    def _one_kind(self) -> Geometry:
        if self.ground is not None:
            return self._outdoor()
        if self.buildings is not None or self.barriers is not None or self.buildings_file:
            raise ValueError("buildings and barriers stand on the ground: add geometry.ground")
        if self.vegetation is not None:
            raise ValueError("vegetation stands on the ground: add geometry.ground")
        given = [k for k in ("file", "box", "floor_plan") if getattr(self, k) is not None]
        if len(given) != 1:
            raise ValueError("geometry needs exactly one of file, box or floor_plan")
        if (self.floor_plan is None) != (self.height is None):
            raise ValueError("height goes with floor_plan, and floor_plan needs it")
        if self.space is not None and (self.file is None or self.file.suffix.lower() != ".ifc"):
            raise ValueError("space names a room of an IFC file: give one as file")
        return self

    def _outdoor(self) -> Geometry:
        if self.box is not None or self.floor_plan is not None or self.height is not None:
            raise ValueError(
                "an outdoor scene (geometry.ground) takes buildings, barriers and a model "
                "file, not a box or floor_plan"
            )
        if self.space is not None:
            raise ValueError("space picks a room of an IFC file; outdoors, leave it out")
        if (
            self.ground.extent is None
            and self.ground.terrain is None
            and not (
                self.file
                or self.buildings
                or self.buildings_file
                or self.barriers
                or self.vegetation
            )
        ):
            raise ValueError(
                "with no buildings, barriers, vegetation or model file, the ground needs an "
                "extent: [[x_min, y_min], [x_max, y_max]]"
            )
        plants = self.vegetation_names()
        repeated = sorted({n for n in plants if plants.count(n) > 1})
        if repeated:
            raise ValueError(f"vegetation names must be unique: {', '.join(repeated)}")
        if self.buildings_file is not None:
            # Read now, so that a file that cannot be read is reported with the scene.
            found = {b.name for b in self.file_buildings(len(self.buildings or []), all=True)}
            missing = [n for n in self.buildings_file.without or [] if n not in found]
            if missing:
                raise ValueError(
                    f"buildings_file.without names {missing[0]!r}, which the file has no "
                    "building of"
                )
        names = self.building_names() + self.barrier_names() + self.ground.zone_names()
        reserved = sorted(set(names) & set(OUTDOOR_NAMES))
        if reserved:
            raise ValueError(f"{reserved[0]!r} names every surface of its kind; pick another name")
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ValueError(
                f"building, barrier and zone names must be unique: {', '.join(duplicates)}"
            )
        return self

    def building_names(self) -> list[str]:
        """The buildings' names, ``building_<n>`` for those without one: the scene's own
        buildings, then the buildings file's."""
        return [b.name for b in self.all_buildings()]

    def all_buildings(self) -> list[Building]:
        """The scene's own ``buildings``, then those of ``buildings_file``, every one
        named (``building_<n>`` for those without a name)."""
        own = [
            b if b.name else b.model_copy(update={"name": f"building_{k + 1}"})
            for k, b in enumerate(self.buildings or [])
        ]
        return own + self.file_buildings(len(own))

    def _footprints(self) -> tuple:
        """The buildings file's footprints, in the file's units and coordinates."""
        spec = self.buildings_file
        try:
            stat = spec.file.stat()
        except OSError:
            raise ValueError(f"buildings file {spec.file} cannot be read") from None
        try:
            return _cached_footprints(
                str(spec.file),
                stat.st_mtime_ns,
                stat.st_size,
                spec.height,
                spec.name,
                spec.default_height,
            )
        except ValueError as exc:
            raise ValueError(f"buildings file: {exc}") from None

    def file_buildings(self, first: int = 0, all: bool = False) -> list[Building]:
        """The buildings of ``buildings_file`` as :class:`Building` objects, in the
        geometry's units with ``ground.map_origin`` subtracted, named ``building_<n>``
        from ``first + 1`` where the file gives no name, and those in ``without`` left
        out (kept with ``all``)."""
        spec = self.buildings_file
        if spec is None:
            return []
        dx, dy = (0.0, 0.0) if self.ground.map_origin is None else self.ground.map_origin
        left_out = set() if all else set(spec.without or [])
        out = []
        unnamed = first
        for footprint in self._footprints():
            name = footprint.name
            if not name:
                unnamed += 1
                name = f"building_{unnamed}"
            if name in left_out:
                continue
            corners = [(float(x - dx), float(y - dy)) for x, y in footprint.footprint]
            out.append(Building(name=name, footprint=corners, height=footprint.height))
        return out

    def footprint_notes(self) -> list[str]:
        """What is worth knowing about the buildings file: footprints with holes, which
        are built over."""
        if self.buildings_file is None:
            return []
        holed = [f.name or "an unnamed building" for f in self._footprints() if f.holes]
        if not holed:
            return []
        listed = ", ".join(holed[:5]) + (", ..." if len(holed) > 5 else "")
        return [
            f"{len(holed)} footprints of the buildings file have holes (courtyards), which "
            f"are built over: {listed}"
        ]

    def barrier_names(self) -> list[str]:
        """The barriers' names, ``barrier_<n>`` for those without one."""
        return [b.name or f"barrier_{k + 1}" for k, b in enumerate(self.barriers or [])]

    def vegetation_names(self) -> list[str]:
        """The vegetation's names, ``vegetation_<n>`` for those without one."""
        return [v.name or f"vegetation_{k + 1}" for k, v in enumerate(self.vegetation or [])]

    def part_names(self) -> list[str]:
        """The names of an outdoor scene's buildings, barriers and vegetation, in turn:
        what an insertion loss can be given for (``simulation.insertion_loss_of``)."""
        return [*self.building_names(), *self.barrier_names(), *self.vegetation_names()]

    def describe(self) -> str:
        if self.ground is not None:
            parts = ["outdoors"]
            if self.ground.terrain is not None:
                parts.append("terrain")
            for count, one, many in (
                (len(self.buildings or []) + len(self.file_buildings()), "building", "buildings"),
                (len(self.barriers or []), "barrier", "barriers"),
                *(
                    (sum(v.kind == kind for v in self.vegetation or []), kind, f"{kind}s")
                    for kind in ("tree", "hedge", "belt")
                ),
            ):
                if count:
                    parts.append(f"{count} {one if count == 1 else many}")
            if self.file is not None:
                parts.append(self.file.name)
            return ", ".join(parts)
        if self.file is not None:
            return self.file.name + (f" (space {self.space})" if self.space else "")
        units = self.units or "m"
        if self.box is not None:
            return "box " + " x ".join(f"{v:g}" for v in self.box) + f" {units}"
        corners = len(self.floor_plan or [])
        return f"floor plan with {corners} corners, {self.height:g} {units} high"


DEFAULT_SCATTERING = 0.1
#: What a material with an ``impedance`` scatters unless it gives a ``scattering``:
#: nothing. An outdoor ground is smooth to sound that grazes it, as the fast field
#: program, the parabolic equation and the engineering methods (ISO 9613-2, CNOSSOS-EU,
#: Nord2000's roughness class N) have it: by Kirchhoff's approximation, heights of 2 cm
#: rms take 0.4 % out of a reflection 5 degrees off the ground at 1 kHz.
GROUND_SCATTERING = 0.0


class Impedance(_Model):
    """The acoustic impedance of a porous ground (grass, soil, snow, gravel, asphalt),
    from its flow resistivity by an empirical model (see
    :mod:`acoustic_spaces.materials.ground`): a ``preset``, one of the ground classes of
    Nord2000, or a ``flow_resistivity``; with a ``thickness``, a layer of it on a hard
    backing.

    A material with an impedance takes its absorption from it, and reflects sound as a
    ground does: the spherical wave's reflection (Weyl-van der Pol), with its phase and
    the ground wave near grazing incidence, in place of the absorption."""

    preset: str | None = Field(
        default=None,
        description="a ground class of Nord2000: " + ", ".join(GROUND_PRESETS),
    )
    model: Literal["miki", "delany_bazley", "two_parameter"] = Field(
        default="miki",
        description=(
            "miki (passive at every frequency), delany_bazley, or two_parameter (a "
            "porosity that falls with depth)"
        ),
    )
    flow_resistivity: PositiveFloat | None = Field(
        default=None,
        description="kPa s/m²; with two_parameter, the effective flow resistivity",
    )
    porosity_rate: float | None = Field(
        default=None,
        ge=0.0,
        description="two_parameter: how fast the porosity falls with depth (1/m)",
    )
    thickness: PositiveFloat | None = Field(
        default=None, description="m: a layer of the ground on a hard backing"
    )
    reaction: Literal["local", "extended"] | None = Field(
        default=None,
        description=(
            "local (the default): the impedance is the same at every angle; extended: "
            "sound also travels sideways in the ground, so the impedance a reflection "
            "meets changes with its angle (soft snow, moss, thin layers; not "
            "two_parameter)"
        ),
    )

    @model_validator(mode="after")
    def _complete(self) -> Impedance:
        if self.preset is not None and self.preset not in GROUND_PRESETS:
            close = difflib.get_close_matches(self.preset, list(GROUND_PRESETS), n=1)
            hint = f"; did you mean {close[0]}?" if close else ""
            raise ValueError(
                f"no ground preset named {self.preset!r}{hint} (the presets are "
                f"{', '.join(GROUND_PRESETS)})"
            )
        if (self.preset is None) == (self.flow_resistivity is None):
            raise ValueError(
                "give the ground a preset or a flow_resistivity (kPa s/m²), one of them"
            )
        if self.model == "two_parameter":
            if self.porosity_rate is None:
                raise ValueError("the two_parameter model needs a porosity_rate (1/m)")
            if self.thickness is not None:
                raise ValueError(
                    "the two_parameter model takes no thickness: its porosity falls with depth"
                )
        elif self.porosity_rate is not None:
            raise ValueError("porosity_rate is for the two_parameter model")
        if self.model == "two_parameter" and self.reaction == "extended":
            raise ValueError(
                "the two_parameter model reacts locally: it has no index for the extended reaction"
            )
        return self

    @property
    def resistivity(self) -> float:
        """The flow resistivity (kPa s/m²), the preset's when a preset is given."""
        if self.flow_resistivity is not None:
            return float(self.flow_resistivity)
        return GROUND_PRESETS[self.preset][0]

    @property
    def extended(self) -> bool:
        """Whether the impedance changes with the angle of incidence."""
        return self.reaction == "extended"

    def admittance(self, f, speed_of_sound: float = 343.0, cosine=None) -> np.ndarray:
        """The normalised admittance (1 / impedance) at frequencies ``f`` (Hz), in the
        engine's sign convention, e^(jωt): with the extended reaction, the one met at
        the incidence ``cosine`` (broadcasting with ``f``; 1 by default, normal
        incidence); with the local, the same at every angle."""
        return 1.0 / surface_impedance(
            f,
            self.resistivity,
            self.model,
            porosity_rate=self.porosity_rate or 0.0,
            thickness=self.thickness,
            speed_of_sound=speed_of_sound,
            cosine=cosine if self.extended else None,
        )

    def describe(self) -> str:
        """In a few words: the preset or the flow resistivity, and the rest."""
        model = {"miki": "Miki", "delany_bazley": "Delany-Bazley", "two_parameter": "two-parameter"}
        words = [self.preset] if self.preset else []
        words.append(f"{self.resistivity:g} kPa s/m²")
        if self.porosity_rate is not None:
            words.append(f"{self.porosity_rate:g}/m")
        if self.thickness is not None:
            words.append(f"{self.thickness:g} m thick")
        if self.extended:
            words.append("extended reaction")
        return f"{model[self.model]}: " + ", ".join(words)


class AbsorptionUncertainty(_Model):
    """How far a material's absorption coefficients may be off, for the spread of the
    results that follows (:func:`acoustic_spaces.engine.uncertainty.material_spread`).

    With ``distribution`` normal, ``absorption`` is the standard uncertainty u(alpha), one
    standard deviation (GUM, JCGM 100:2008, 4.2 and 4.3); with uniform, the half-width a
    of a tolerance of plus or minus a, whose standard uncertainty is a / sqrt(3) (GUM
    4.3.7). It is in units of the absorption coefficient (0.05 is plus or minus 0.05, not
    5 per cent), per octave band or one value for every band. The bands of one material
    are taken as fully correlated (a material measured high in one band is high in all),
    the materials as independent of one another."""

    absorption: list[float] | float = Field(
        description="standard uncertainty (normal) or half-width (uniform), per octave band"
    )
    distribution: Literal["normal", "uniform"] = Field(
        default="normal", description="normal: a standard uncertainty; uniform: a tolerance"
    )
    source: str | None = Field(default=None, description="where the uncertainty comes from")

    @field_validator("absorption")
    @classmethod
    def _per_octave_band(cls, value: list[float] | float) -> list[float]:
        values = [float(value)] * len(OCTAVE_BANDS_HZ) if isinstance(value, float | int) else value
        if len(values) != len(OCTAVE_BANDS_HZ):
            raise ValueError(
                f"expected {len(OCTAVE_BANDS_HZ)} absorption uncertainties (octave bands) "
                "or one for all"
            )
        if min(values) < 0.0 or max(values) > 1.0:
            raise ValueError("an absorption uncertainty lies between 0 and 1")
        return [float(v) for v in values]

    def standard(self) -> np.ndarray:
        """(octave bands,) the standard uncertainty u(alpha) of each band."""
        values = np.asarray(self.absorption, dtype=float)
        return values / math.sqrt(3.0) if self.distribution == "uniform" else values


class Material(_Model):
    """Random-incidence absorption and scattering per octave or third-octave band, and
    the share of sound that passes through.

    Coefficients come from, in order of precedence: values given here (8 per octave
    band or 24 per third-octave band), a coefficient file (``file``), or a built-in
    database entry (``preset``). The file may also be a material library of
    CATT-Acoustic or ODEON, with ``entry`` naming the material in it (see
    :mod:`acoustic_spaces.materials.libraries`). ``scattering`` may also name a
    scattering entry of the built-in database; a material that gives none scatters
    :data:`DEFAULT_SCATTERING` in every band, and :data:`GROUND_SCATTERING`, nothing,
    where it has an ``impedance``. Data at other frequencies is mapped onto
    third-octave bands when it has more than one value in some octave band, else onto
    octave bands; bands without data take the nearest band's value, and ``source`` says
    which ones.
    :meth:`coefficients` gives both lists in the bands a simulation runs in.

    ``transmission`` (a share from 0 to 1) or ``transmission_loss`` (the sound reduction
    index R in dB, the transmission being 10^(-R/10)) makes a surface let sound through:
    a partition between two rooms, a door, or with a transmission of 1 an opening. What
    passes through counts as absorbed on the side it comes from, so the absorption must
    be at least the transmission in every band; without absorption values, a preset or a
    file, the absorption is the transmission (an opening absorbs 1, a heavy wall no more
    than it lets through). :meth:`transmission_coefficients` gives it in the bands a
    simulation runs in.
    """

    preset: str | None = Field(default=None, description="built-in database entry")
    file: Path | None = Field(
        default=None,
        description="CSV of frequencies, absorption and scattering, or a CATT or ODEON library",
    )
    entry: str | int | None = Field(
        default=None, description="the material in a CATT or ODEON library file: name or number"
    )
    absorption: list[Coefficient] | None = None
    scattering: list[Coefficient] | Coefficient | str | None = None
    transmission: list[Coefficient] | Coefficient | None = Field(
        default=None, description="share of the sound that passes through (1: an opening)"
    )
    transmission_loss: list[float] | float | None = Field(
        default=None, description="sound reduction index R (dB): transmission 10^(-R/10)"
    )
    audience: bool = Field(
        default=False,
        description=(
            "audience seating: sound that reaches a listener low over it loses more, "
            "as it passes heads and seats (grazing incidence)"
        ),
    )
    impedance: Impedance | None = Field(
        default=None,
        description=(
            "a porous ground's impedance (a preset such as grass, or its flow "
            "resistivity), which gives the absorption and the ground's reflection"
        ),
    )
    source: str | None = Field(default=None, description="where the coefficients come from")
    uncertainty: AbsorptionUncertainty | None = Field(
        default=None,
        description=(
            "how far the absorption may be off (a standard uncertainty or a tolerance), "
            "for the spread of the results"
        ),
    )
    # Notes on the coefficients of a preset or file outside 0 to 1, held to that range.
    _clipped: list[str] = PrivateAttr(default_factory=list)
    # The absorption of the built-in database entry ``preset`` names, as read.
    _preset_absorption: list[float] | None = PrivateAttr(default=None)
    # The scattering entry ``scattering`` named, which validation replaces by its values.
    _scattering_name: str | None = PrivateAttr(default=None)

    @property
    def clipped(self) -> list[str]:
        """What of the coefficients taken from a preset or file lay outside 0 to 1 and
        was taken as 0 or 1: one note each for the absorption and the scattering."""
        return list(self._clipped)

    @property
    def builtin(self) -> bool:
        """Whether the absorption is a built-in database entry's (``preset``, with no
        other absorption values given): the database does not name where its values
        come from, so a spread takes ``simulation.uncertainty.presets`` for it. By
        value: a copy with other absorption is not."""
        given = self._preset_absorption
        return self.preset is not None and given is not None and self.absorption == given

    @field_validator("impedance", mode="before")
    @classmethod
    def _impedance_preset(cls, value):
        return {"preset": value} if isinstance(value, str) else value

    @field_validator("absorption")
    @classmethod
    def _absorption_per_band(cls, value: list[float] | None) -> list[float] | None:
        return None if value is None else _per_band_or_third("absorption", value)

    @field_validator("scattering")
    @classmethod
    def _scattering_per_band(cls, value: list[float] | float | str | None):
        if isinstance(value, float | int):
            return [float(value)] * len(OCTAVE_BANDS_HZ)
        if isinstance(value, list):
            return _per_band_or_third("scattering", value)
        return value

    @field_validator("transmission")
    @classmethod
    def _transmission_per_band(cls, value: list[float] | float | None):
        if isinstance(value, float | int):
            return [float(value)] * len(OCTAVE_BANDS_HZ)
        return None if value is None else _per_band_or_third("transmission", value)

    @field_validator("transmission_loss")
    @classmethod
    def _loss_per_band(cls, value: list[float] | float | None):
        if value is None:
            return None
        values = [float(value)] * len(OCTAVE_BANDS_HZ) if isinstance(value, float | int) else value
        values = _per_band_or_third("transmission_loss", values)
        if min(values) < 0.0:
            raise ValueError("transmission_loss is in dB and cannot be negative")
        return values

    @field_validator("file")
    @classmethod
    def _resolve_file(cls, value: Path | None, info: ValidationInfo) -> Path | None:
        return None if value is None else _resolve_path(value, info)

    @model_validator(mode="after")
    def _resolve_coefficients(self) -> Material:
        if self.preset is not None and self.file is not None:
            raise ValueError("give either a preset or a file, not both")
        absorption = scattering = preset_absorption = None
        origin = scattering_origin = None
        # Where coefficients read from data come from, for the note when they are clipped.
        absorption_from = scattering_from = None
        # Whether the entry gives absorption, scattering values or a source of its own,
        # which the rest of it may not give (to_data); if not, the file's version, taken
        # before the file is read.
        own = isinstance(self.scattering, list) or (self.absorption, self.source) != (None, None)
        version = None if own else _file_version(self.file)

        if self.impedance is not None:
            if self.preset is not None or self.file is not None:
                raise ValueError(
                    "a material with an impedance takes its absorption from it: give no "
                    "preset or file"
                )
            if self.transmission is not None or self.transmission_loss is not None:
                raise ValueError("a material with an impedance lets no sound through")
            # Third-octave bands, as the absorption changes fast with frequency; any
            # absorption values written with it are replaced.
            self.absorption = None
            absorption = band_absorption(self.impedance.admittance, len(THIRD_OCTAVE_BANDS_HZ))
        elif self.preset is not None:
            entry = _database_entry(self.preset, "absorption")
            absorption, extrapolated = _from_data(entry.frequencies, entry.coefficients)
            origin = _describe(entry.source, extrapolated)
            absorption_from = f"preset {self.preset!r}"
            preset_absorption = _clip(absorption)
        elif self.file is not None:
            if not self.file.exists():
                raise ValueError(f"coefficient file not found: {self.file}")
            if self.entry is not None:
                found = find_material(self.file, self.entry)
                freqs, alpha, scatter = found.frequencies, found.absorption, found.scattering
                where = f"{found.label!r} of {self.file.name}"
            else:
                freqs, alpha, scatter = _read_coefficients(self.file)
                where = f"file {self.file.name}"
            absorption, extrapolated = _from_data(freqs, alpha)
            origin = _describe(where, extrapolated)
            absorption_from = scattering_from = where
            if scatter is not None:
                scattering, _ = _from_data(freqs, scatter)
        if self.entry is not None and self.file is None:
            raise ValueError("entry names a material in a library file: give the file too")

        if isinstance(self.scattering, str):
            self._scattering_name = self.scattering
            entry = _database_entry(self.scattering, "scattering")
            scattering, extrapolated = _from_data(entry.frequencies, entry.coefficients)
            scattering_origin = "scattering: " + _describe(entry.source, extrapolated)
            scattering_from = f"preset {self.scattering!r}"
        elif self.scattering is not None:
            scattering = self.scattering
            scattering_from = None  # values given here lie within 0 and 1

        if self.transmission is not None and self.transmission_loss is not None:
            raise ValueError("give either transmission or transmission_loss, not both")
        passing = self._transmission()
        if self.absorption is None:
            if absorption is None and passing is not None:
                absorption = passing
            if absorption is None:
                raise ValueError("give absorption values, a preset or a file")
            # From an impedance or a transmission they lie within 0 and 1 but for
            # rounding; from data, a value outside is noted.
            self._clipped = _outside("absorption", absorption, absorption_from)
            self.absorption = _clip(absorption)
        else:
            origin = None
        if scattering is not None:
            self._clipped += _outside("scattering", scattering, scattering_from)
        default = DEFAULT_SCATTERING if self.impedance is None else GROUND_SCATTERING
        self.scattering = _clip(scattering or [default] * len(OCTAVE_BANDS_HZ))
        if passing is not None:
            thirds = len(THIRD_OCTAVE_BANDS_HZ) in (len(passing), len(self.absorption))
            fine = "third_octave" if thirds else "octave"
            centres = THIRD_OCTAVE_BANDS_HZ if thirds else OCTAVE_BANDS_HZ
            through, alpha = convert(passing, fine), convert(self.absorption, fine)
            for f, t, a in zip(centres, through, alpha, strict=True):
                if t > a + 1e-9:
                    raise ValueError(
                        f"the transmission at {f:g} Hz ({t:.3g}) is more than the absorption "
                        f"({a:.3g}): the sound a surface lets through counts as absorbed on "
                        "the side it comes from, so the absorption must be at least the "
                        "transmission"
                    )
        # The preset's own values, also when written out with it (a scene dumped whole).
        self._preset_absorption = preset_absorption
        if self.source is None:
            origins = [o for o in (origin, scattering_origin) if o]
            self.source = "; ".join(origins) or None
        if not own:
            # Read from the rest of its entry alone: to_data leaves all three out while
            # the material and its file stay as they are. In __dict__, not in a field or
            # private attribute, so that materials are compared without it.
            self.__dict__["_given"] = (self.model_dump(mode="json", exclude_none=True), version)
        return self

    def _transmission(self) -> list[float] | None:
        if self.transmission_loss is not None:
            return [10.0 ** (-r / 10.0) for r in self.transmission_loss]
        return None if self.transmission is None else list(self.transmission)

    def coefficients(self, bands: Resolution = "octave") -> tuple[list[float], list[float]]:
        """Absorption and scattering in octave or third-octave ``bands``: an octave
        value holds for its three third octaves, and an octave takes the mean of its
        three."""
        return convert(self.absorption, bands), convert(self.scattering, bands)

    def transmission_coefficients(self, bands: Resolution = "octave") -> list[float] | None:
        """The share of sound that passes through, in octave or third-octave ``bands``
        (converted as :meth:`coefficients` does), or None for a surface that lets
        nothing through."""
        passing = self._transmission()
        return None if passing is None else convert(passing, bands)

    def to_data(self) -> dict:
        """The material as scene data, as :meth:`Scene.to_data` writes it: its
        absorption, scattering and source only where they are not what the rest of the
        entry gives (a preset, a file and entry, an impedance, a transmission, a
        scattering entry, written by its name, or the default scattering), so that the
        entry read again has the same values, and with another preset, file or entry the
        values of that."""
        data = self.model_dump(mode="json", exclude_none=True)
        given_by = ("absorption", "scattering", "source")
        entry = {key: value for key, value in data.items() if key not in given_by}
        if self._scattering_name is not None:
            entry["scattering"] = self._scattering_name
        # A material read from such an entry, unchanged since, and its file too, is what
        # the entry gives; else the entry is read again to see what it gives.
        if self.__dict__.get("_given") != (data, _file_version(self.file)):
            given = _material_of(entry)
            for key in given_by:
                # Compared by value: a copy with other values keeps the private attributes.
                if key in data and (given is None or getattr(given, key) != getattr(self, key)):
                    entry[key] = data[key]
                    given = _material_of(entry)
        return {key: entry[key] for key in data if key in entry}


def _material_of(entry: dict) -> Material | None:
    """The material the scene data ``entry`` gives, or None when it is not one (no
    absorption, a file no longer there)."""
    try:
        return Material.model_validate(entry)
    except (ValueError, OSError):
        return None


def _file_version(path: Path | None) -> tuple[int, int] | None:
    """The modification time (ns) and size of the file at ``path``, or None when there
    is no path or the file cannot be found."""
    if path is None:
        return None
    try:
        stat = path.stat()
    except OSError:
        return None
    return stat.st_mtime_ns, stat.st_size


def _read_coefficients(path: Path):
    """A coefficient CSV file, or the one material of a library that has just one."""
    try:
        return read_coefficients_csv(path)
    except ValueError as exc:
        try:
            materials = read_library(path)
        except ValueError:
            raise exc from None
    if len(materials) != 1:
        names = ", ".join(m.label for m in materials[:12])
        more = f" and {len(materials) - 12} more" if len(materials) > 12 else ""
        raise ValueError(
            f"{path.name} is a library of {len(materials)} materials: name one with entry "
            f"({names}{more})"
        )
    return materials[0].frequencies, materials[0].absorption, materials[0].scattering


def _database_entry(name: str, kind: Literal["absorption", "scattering"]):
    try:
        return builtin_database().get(name, kind=kind)
    except KeyError as exc:
        raise ValueError(exc.args[0]) from None


def _clip(values: list[float]) -> list[float]:
    return [min(max(float(v), 0.0), 1.0) for v in values]


def _outside(kind: str, values: list[float], origin: str | None) -> list[str]:
    """A note on the bands where ``values`` from ``origin`` (None: values that need
    none) lie outside 0 to 1, which :func:`_clip` takes them to."""
    if origin is None:
        return []
    centres = (
        THIRD_OCTAVE_BANDS_HZ if len(values) == len(THIRD_OCTAVE_BANDS_HZ) else OCTAVE_BANDS_HZ
    )
    outside = [(f, v) for f, v in zip(centres, values, strict=True) if not 0.0 <= v <= 1.0]
    if not outside:
        return []
    bands = ", ".join(f"{v:.3g} at {f:g} Hz" for f, v in outside)
    return [
        f"the {kind} of {origin} is {bands}; coefficients run from 0 to 1, so it is "
        "taken as the nearer of the two there"
    ]


#: The most point sources a line or surface source may be made of.
MAX_ELEMENTS = 400

PatternName = Literal[
    "omni", "subcardioid", "cardioid", "supercardioid", "hypercardioid", "figure8"
]


#: The most elements a coherent array may have.
MAX_ARRAY_ELEMENTS = 256


class ArrayElement(_Model):
    """One loudspeaker or driver of a coherent array, in the array's (the source's)
    frame: x forward, y left, z up."""

    position: Vector3 = Field(description="where it sits (m), from the source's position")
    orientation: Orientation = Field(
        default_factory=Orientation, description="its aim, turned from the source's"
    )
    gain_db: float = Field(default=0.0, ge=-100.0, le=60.0, description="gain of its feed")
    delay_ms: float = Field(default=0.0, ge=0.0, le=1000.0, description="delay of its feed")
    invert: bool = Field(default=False, description="its polarity inverted")


class ArraySpec(_Model):
    """A coherent array: elements fed the same signal, each with its own gain, delay
    and polarity, whose sound adds up with its phase. Either ``elements`` one by one, or
    a straight column of ``count`` elements ``spacing_m`` apart along the up axis,
    centred on the source's position."""

    element: PatternName | Literal["lambert"] | DirectivitySpec = Field(
        default="omni", description="each element's own directivity, along its aim"
    )
    elements: list[ArrayElement] | None = Field(default=None, description="the elements")
    count: int | None = Field(
        default=None, ge=2, le=MAX_ARRAY_ELEMENTS, description="a column of this many"
    )
    spacing_m: PositiveFloat | None = Field(default=None, description="the column's spacing")
    steer_deg: float = Field(
        default=0.0,
        ge=-90.0,
        le=90.0,
        description=(
            "delays that tilt the beam up (positive) or down from the forward axis, "
            "on top of the elements' own"
        ),
    )

    @model_validator(mode="after")
    def _layout(self) -> ArraySpec:
        column = self.count is not None or self.spacing_m is not None
        if column == (self.elements is not None):
            raise ValueError("give an array's elements, or a count and spacing_m, not both")
        if column and (self.count is None or self.spacing_m is None):
            raise ValueError("a column of elements needs both count and spacing_m")
        if self.elements is not None and not 1 <= len(self.elements) <= MAX_ARRAY_ELEMENTS:
            raise ValueError(f"an array has 1 to {MAX_ARRAY_ELEMENTS} elements")
        if isinstance(self.element, DirectivitySpec) and self.element.array is not None:
            raise ValueError("an array's elements cannot be arrays themselves")
        return self

    def layout(self) -> list[ArrayElement]:
        """The elements, a column's laid out."""
        if self.elements is not None:
            return list(self.elements)
        offsets = (np.arange(self.count) - 0.5 * (self.count - 1)) * self.spacing_m
        return [ArrayElement(position=(0.0, 0.0, float(-z))) for z in offsets]


class DirectivitySpec(_Model):
    """A source's directivity per octave band: first-order patterns (a name, or the
    ``a`` of ``a + (1 - a) cos(theta)``, for each band), a measured balloon from a
    SOFA file or a CSV table, or the far-field pattern of a coherent array, given here
    or in a YAML file (see :mod:`acoustic_spaces.directivity`)."""

    pattern: list[PatternName | Coefficient] | None = Field(
        default=None,
        description="one pattern name or value of a per octave band (or third-octave band)",
    )
    file: Path | None = Field(
        default=None,
        description=(
            "measured data: a SOFA file (FreeFieldDirectivityTF) or CSV; or an array "
            "described in a YAML file (.yaml or .yml)"
        ),
    )
    array: ArraySpec | None = Field(default=None, description="a coherent array")
    measurement: int | None = Field(
        default=None,
        ge=0,
        description="SOFA: the measurement to use (a note, say); None averages them all",
    )
    near_field: bool | None = Field(
        default=None,
        description=(
            "a coherent array: add up its elements' sound one by one, each from where it "
            "is, in the direct sound and the reflections, rather than send out its "
            "far-field pattern from one point; for listeners nearer than about its "
            "length squared over the wavelength"
        ),
    )

    @field_validator("pattern")
    @classmethod
    def _check_pattern(cls, value: list | None) -> list | None:
        return None if value is None else _per_band_or_third("pattern", value)

    @field_validator("file")
    @classmethod
    def _resolve_file(cls, value: Path | None, info: ValidationInfo) -> Path | None:
        return None if value is None else _resolve_path(value, info)

    @model_validator(mode="after")
    def _one_kind(self) -> DirectivitySpec:
        if sum(x is not None for x in (self.pattern, self.file, self.array)) != 1:
            raise ValueError("give one of a directivity pattern per band, a file or an array")
        if self.measurement is not None and (
            self.file is None or self.file.suffix.lower() != ".sofa"
        ):
            raise ValueError("measurement is for SOFA directivity files")
        if (
            self.near_field
            and self.array is None
            and (self.file is None or self.file.suffix.lower() not in (".yaml", ".yml"))
        ):
            raise ValueError("near_field is for coherent arrays: an array or a YAML file")
        return self


ArraySpec.model_rebuild()


class Keyframe(_Model):
    """Where a listener or a source is at one moment of its movement, and how it faces
    (:class:`Trajectory`, ``keyframes``)."""

    time_s: PositiveFloat = Field(
        description="when it is there, s from the start of the movement (it starts at its "
        "position at 0 s)"
    )
    position: Vector3
    orientation: Orientation | None = Field(
        default=None,
        description="how it faces there (yaw, pitch, roll); left out, it keeps facing as at "
        "the keyframe before (at first, as it does itself)",
    )


class Trajectory(_Model):
    """The trajectory a listener or a point source moves along, for a walkthrough
    (:mod:`acoustic_spaces.walkthrough`): from its position through ``to`` at
    ``speed_m_s``, or through ``keyframes``, each timed. Scenes written before 4.4.0
    call it ``walk``, which is still read (:func:`_trajectory_key`)."""

    enabled: bool = Field(
        default=True,
        description="whether it moves; false keeps the trajectory but leaves it standing still",
    )
    to: list[Vector3] = Field(
        default_factory=list,
        description="the points it goes through, in order (or give keyframes)",
    )
    keyframes: list[Keyframe] | None = Field(
        default=None,
        min_length=1,
        description="where it is and when, after its position at 0 s, in order of time; "
        "between two keyframes it moves and turns evenly, so each leg's speed is the "
        "distance over the time (instead of to and speed_m_s; face_forward does not "
        "apply, the keyframes say how it faces)",
    )
    speed_m_s: PositiveFloat = Field(
        default=1.2, description="its speed along to (m/s; 1.2 is a walking pace)"
    )
    face_forward: bool = Field(
        default=True,
        description="turn to face the way it goes (yaw) along to; false keeps its orientation",
    )
    turn_deg_s: PositiveFloat = Field(
        default=90.0,
        description="how fast it turns through a corner facing forward (degrees per second)",
    )
    doppler: bool = Field(
        default=False,
        description=(
            "the early sound through delays that change as it goes, so its pitch shifts "
            "(Doppler): for vehicles and aircraft; false crossfades from place to place"
        ),
    )
    step_m: PositiveFloat | None = Field(
        default=None,
        description="how far apart along it the sound is simulated (m): finer is smoother "
        "and slower (default 0.25 m; a run may set another)",
    )
    start_s: Annotated[float, Field(ge=0.0)] = Field(
        default=0.0,
        description="when it sets off on the run's clock (s): it stands at its position "
        "until then, and its keyframes' times count from then",
    )

    @model_validator(mode="after")
    def _one_path(self) -> Trajectory:
        if self.to and self.keyframes is not None:
            raise ValueError("a trajectory goes through to or through keyframes, not both")
        if not self.to and self.keyframes is None:
            raise ValueError("a trajectory needs at least 1 point in to, or keyframes")
        if self.keyframes is not None:
            times = [frame.time_s for frame in self.keyframes]
            if any(b <= a for a, b in zip(times, times[1:], strict=False)):
                raise ValueError("keyframes go in order of time, each later than the last")
        return self


#: The name scenes written before 4.4.0 give a :class:`Trajectory`.
Walk = Trajectory


def _trajectory_key(data):
    """A source's or listener's data with ``walk``, the name scenes written before 4.4.0
    give its trajectory, read as ``trajectory``."""
    if isinstance(data, dict) and "walk" in data:
        if "trajectory" in data:
            raise ValueError("give a trajectory once: trajectory, or walk, its name before 4.4.0")
        data = {("trajectory" if key == "walk" else key): value for key, value in data.items()}
    return data


#: The channels of a source's file or of the scene's recording it may play (``channel``),
#: rather than its stems.
CHANNELS = ("left", "right", "mono")


#: How much the legs of a vehicle's keyframes may differ in speed and still be one steady
#: speed, as a model's sound power takes (a fraction).
STEADY = 0.01


def steady_speed_m_s(position: Sequence[float], trajectory: Trajectory, what: str) -> float:
    """The one speed ``trajectory``, from ``position``, goes at (m/s): its ``speed_m_s``
    along points, or along keyframes their length over their time, when every leg goes at
    that speed within :data:`STEADY` (a ValueError, saying why ``what`` needs it, when
    they do not, or wait)."""
    if trajectory.keyframes is None:
        return float(trajectory.speed_m_s)
    places = np.array([position, *(k.position for k in trajectory.keyframes)], dtype=float)
    times = np.array([0.0, *(k.time_s for k in trajectory.keyframes)])
    lengths = np.linalg.norm(np.diff(places, axis=0), axis=1)
    speeds = lengths / np.diff(times)
    slow, fast = float(speeds.min()), float(speeds.max())
    if slow <= 0.0 or fast > slow * (1.0 + STEADY):
        raise ValueError(
            f"its keyframes go at {3.6 * slow:.1f} to {3.6 * fast:.1f} km/h, but {what}: time "
            "them for one speed, or give the trajectory points at a speed"
        )
    return float(lengths.sum() / times[-1])


class RoadVehicleModel(_Model):
    """A road vehicle of CNOSSOS-EU (Directive 2002/49/EC, Annex II, as amended by
    Commission Delegated Directive (EU) 2021/1226): its sound power per octave band
    that of its ``category`` at the speed its trajectory goes, on the method's reference
    road surface, in the scene's air (:func:`acoustic_spaces.demos.road.vehicle_power`);
    the method puts the source 0.05 m above the road, radiating alike every way. A demo
    of the scene plays a sound made to that power: tyre noise and the firing of an
    engine of ``cylinders`` at ``rpm`` (:func:`acoustic_spaces.demos.road.vehicle_sound`)."""

    method: Literal["cnossos-eu"] = Field(
        description="the method that gives the source's sound power: cnossos-eu, the "
        "European Union's for road vehicles"
    )
    category: Literal["1", "2", "3", "4a", "4b"] = Field(
        description="CNOSSOS-EU's vehicle category: 1 light (a car), 2 medium heavy (a van, "
        "a bus with two axles), 3 heavy (a truck or a bus with three axles or more), 4a a "
        "two-wheeler up to 50 cc, 4b one over 50 cc"
    )
    rpm: PositiveFloat = Field(
        default=2000.0,
        description="how fast the engine of its made sound turns (revolutions a minute)",
    )
    cylinders: int = Field(
        default=4,
        ge=1,
        le=16,
        description="the cylinders of its made sound's engine, a four-stroke's, each firing "
        "once every two turns",
    )

    #: What the method needs of the source's trajectory, for its messages; None for a
    #: method whose sound power takes no speed.
    needs: ClassVar[str | None] = (
        "CNOSSOS-EU gives a road vehicle's sound power as it drives, at one steady speed"
    )
    #: Whether its made sound sounds all along (else now and then, its sound power the
    #: average over its sounding and its pauses).
    steady: ClassVar[bool] = True

    def power_db(
        self, speed_m_s: float | None, temperature_c: float, pressure_kpa: float = 101.325
    ) -> list[float]:
        """The sound power per octave band (dB re 1 pW) at ``speed_m_s`` in air at
        ``temperature_c``."""
        from acoustic_spaces.demos.road import vehicle_power

        if speed_m_s is None:
            raise ValueError(f"{self.needs}: give the source a trajectory")
        power = vehicle_power(self.category, 3.6 * float(speed_m_s), float(temperature_c))
        return [round(float(v), 6) for v in power.total_db]


#: The patterns a siren sounds: its pitch swept up and down slowly (wail) or fast
#: (yelp), or two tones a fourth apart in turn (two_tone).
SirenPattern = Literal["wail", "yelp", "two_tone"]
SIREN_PATTERNS: tuple[str, ...] = ("wail", "yelp", "two_tone")


class SirenModel(_Model):
    """A vehicle's siren (:mod:`acoustic_spaces.demos.siren`): an electronic siren's
    square wave in ``pattern``, its sound power that of the 100 W electronic siren the
    National Bureau of Standards measured (NBS SP 480-28, 1978: its yelp 118 dB(A) 3 m
    in front of it on its axis, through the directivity measured with it), as loud in
    every pattern, ``gain_db`` louder; the source's directivity is its own (the
    examples' siren.csv is the one NBS measured). It sounds all along, at any speed or
    standing."""

    method: Literal["siren"] = Field(
        description="the method that gives the source's sound power: siren, a vehicle's"
    )
    pattern: SirenPattern = Field(
        default="wail",
        description="how it sounds: wail or yelp, its pitch swept 500 to 1500 Hz 12 or 180 "
        "times a minute (California's rule), or two_tone, 440 and 586.7 Hz in turn, 3 s the "
        "pair (the Swiss rule, DIN 14610's values)",
    )
    patterns: list[SirenPattern] = Field(
        default_factory=lambda: list(SIREN_PATTERNS),
        min_length=1,
        description="the patterns it can sound, which a demo's --siren picks from (default "
        "all three, an electronic siren's; a two-tone horn's two_tone alone)",
    )
    gain_db: float = Field(
        default=0.0,
        ge=-30.0,
        le=30.0,
        description="how much louder than the 100 W siren NBS measured it is (dB)",
    )

    needs: ClassVar[str | None] = None
    steady: ClassVar[bool] = True

    @model_validator(mode="after")
    def _a_pattern_it_sounds(self) -> SirenModel:
        if self.pattern not in self.patterns:
            raise ValueError(
                f"the siren sounds {', '.join(self.patterns)}, not {self.pattern}: give it "
                f"{self.pattern} in patterns too, or another pattern"
            )
        return self

    def power_db(
        self, speed_m_s: float | None, temperature_c: float, pressure_kpa: float = 101.325
    ) -> list[float]:
        """The sound power per octave band (dB re 1 pW): its pattern's
        (:data:`acoustic_spaces.demos.siren.POWER_DB`), ``gain_db`` up; it takes no speed
        or air."""
        from acoustic_spaces.demos.siren import POWER_DB

        return [round(v + self.gain_db, 6) for v in POWER_DB[self.pattern]]


#: The horns a horn model sounds (:mod:`acoustic_spaces.demos.horn`).
HornKind = Literal["air_horn", "disc_horns", "train_horn"]


class HornModel(_Model):
    """A vehicle's horn in blasts (:mod:`acoustic_spaces.demos.horn`): ``kind`` an air
    horn of two trumpets as loud as the EU's rule for vehicles' horns lets one be on its
    bench (118 dB(A) 2 m in front of it), a pair of a car's disc horns (Hella's S77, 110
    dB(A) 2 m away) or a train's warning horn (the two notes of the EU's rule for trains,
    each 109 dB(C) 25 m ahead, EN 15153-2's most). It sounds now and then, in short
    blasts: its sound power is the average over its blasts and their pauses, as its made
    sound plays them; the source's directivity is its own."""

    method: Literal["horn"] = Field(
        description="the method that gives the source's sound power: horn, a vehicle's in blasts"
    )
    kind: HornKind = Field(
        description="the horn: air_horn (a fire engine's or a truck's, 150 and 180 Hz "
        "together), disc_horns (a car's pair, 360 and 430 Hz) or train_horn (660 and 370 Hz "
        "in turn)"
    )
    signal: Literal["blasts", "chord"] = Field(
        default="blasts",
        description="how it sounds: blasts, as the horn does; chord, a train horn's two notes "
        "together in the same blasts (EN 15153-2 allows it)",
    )

    needs: ClassVar[str | None] = None
    steady: ClassVar[bool] = False

    @model_validator(mode="after")
    def _a_chord_of_notes_in_turn(self) -> HornModel:
        if self.signal == "chord" and self.kind != "train_horn":
            raise ValueError(f"a chord is a train horn's notes together; {self.kind} has none")
        return self

    def power_db(
        self, speed_m_s: float | None, temperature_c: float, pressure_kpa: float = 101.325
    ) -> list[float]:
        """The sound power per octave band (dB re 1 pW): the average of its blasts and
        pauses (:data:`acoustic_spaces.demos.horn.POWER_DB`); it takes no speed or air."""
        from acoustic_spaces.demos.horn import POWER_DB

        return [round(float(v), 6) for v in POWER_DB[(self.kind, self.signal)]]


#: The trains (and the tram) a rail model runs (:data:`acoustic_spaces.demos.rail.TRAINS`).
RailTrain = Literal["s_bahn", "regional", "intercity", "freight", "tram"]
#: Schall 03's tracks: a train's (Tabelle 7) and a tram's (Tabelle 15).
RailTrack = Literal[
    "ballast", "slab", "slab_absorber", "level_crossing", "street", "grass_low", "grass_high"
]
#: The trains and the tracks, in that order (a demo's --train and --track).
RAIL_TRAINS: tuple[str, ...] = get_args(RailTrain)
RAIL_TRACKS: tuple[str, ...] = get_args(RailTrack)
#: The heights of a train's sources above the rail top, Schall 03's h = 1, 2 and 3 (m).
RAIL_HEIGHTS_M: dict[str, float] = {"rail_top": 0.0, "roof": 4.0, "pantograph": 5.0}
RailHeight = Literal["rail_top", "roof", "pantograph"]


class RailVehicleModel(_Model):
    """A train or a tram of Schall 03 (16. BImSchV, Anlage 2, 2014: Germany's method for
    the noise of railways and tramways), its sources at one ``height`` above the rail
    top: at the rail top (its wheels, bogies, motors and the fans under its floor), 4 m
    up (its roof's fans and its pantograph's foot) or 5 m up (its pantograph's head).
    The source is the front of ``train``, which runs on ``track`` along its trajectory,
    at the speed the trajectory goes. The method's sources at that height are points
    along the train behind its front (:func:`acoustic_spaces.demos.rail.train_points`:
    at each unit's bogies at the rail top, over its cars on the roof, its pantograph in
    its middle), each an even share of its unit's sound power there at that speed; the
    source's sound power is its first point's. A demo of the scene plays every point as
    far behind the front as it is, each with a sound of its own (noise with its octave
    spectrum, :func:`acoustic_spaces.demos.rail.point_sound`) at its own sound power,
    along the trajectory with Doppler. The source's directivity is its own (the
    examples' tram.csv and train.csv are Schall 03's, round the track)."""

    method: Literal["schall-03"] = Field(
        description="the method that gives the source's sound power: schall-03, Germany's "
        "for railways and tramways"
    )
    train: RailTrain = Field(
        description="the train: s_bahn (an S-Bahn, a four-car electric multiple unit), "
        "regional (an electric locomotive and five coaches), intercity (a locomotive and "
        "twelve coaches), freight (a locomotive and 24 wagons with composite blocks, 5 of "
        "them tank wagons) or tram (a low-floor tram with air conditioning)"
    )
    track: RailTrack = Field(
        default="ballast",
        description="the track it runs on, for Schall 03's corrections to its sound power: "
        "a train's ballast (sleepers in ballast), slab, slab_absorber (slab track with "
        "absorbers) or level_crossing (Tabelle 7); a tram's ballast, street (set in the "
        "street), grass_low or grass_high (grassed track, the grass low or up to the rail "
        "top; Tabelle 15)",
    )
    height: RailHeight = Field(
        default="rail_top",
        description="the train's sources the source is: those at the rail top (0 m), on "
        "its roof (4 m up) or its pantograph's head (5 m up)",
    )

    needs: ClassVar[str | None] = (
        "Schall 03 gives a train's sound power as it runs, at one steady speed"
    )
    steady: ClassVar[bool] = True

    @model_validator(mode="after")
    def _a_track_and_a_height_it_has(self) -> RailVehicleModel:
        from acoustic_spaces.demos.rail import REFERENCE_SPEED_KMH, TRACKS, TRAINS, TRAM_TRACKS

        train = TRAINS[self.train]
        tram = train.units[0].kind.tram
        tracks = TRAM_TRACKS if tram else TRACKS
        if self.track not in tracks:
            raise ValueError(
                f"Schall 03 has tracks {', '.join(tracks)} for {'trams' if tram else 'trains'}, "
                f"not {self.track}"
            )
        from acoustic_spaces.demos.rail import train_points

        heights = {p.height_m for p in train_points(train, REFERENCE_SPEED_KMH, self.track)}
        if RAIL_HEIGHTS_M[self.height] not in heights:
            has = [name for name, m in RAIL_HEIGHTS_M.items() if m in heights]
            raise ValueError(
                f"Schall 03 gives {self.train} no sources at the height {self.height}; it has "
                f"them at {' and '.join(has)}"
            )
        return self

    def points(self, speed_m_s: float):
        """The train's points at its height at ``speed_m_s``, from the front
        (:class:`acoustic_spaces.demos.rail.Point`)."""
        from acoustic_spaces.demos.rail import TRAINS, train_points

        height = RAIL_HEIGHTS_M[self.height]
        every = train_points(TRAINS[self.train], 3.6 * float(speed_m_s), self.track)
        return [p for p in every if p.height_m == height]

    def power_db(
        self, speed_m_s: float | None, temperature_c: float, pressure_kpa: float = 101.325
    ) -> list[float]:
        """The sound power per octave band (dB re 1 pW) of its first point at
        ``speed_m_s``; Schall 03 takes no air."""
        if speed_m_s is None:
            raise ValueError(f"{self.needs}: give the source a trajectory")
        return [round(float(v), 6) for v in self.points(speed_m_s)[0].power_db]


#: The construction plant a plant model is (:data:`acoustic_spaces.demos.plant.MACHINES`).
PlantMachine = Literal["breaker", "generator", "dumper"]


class PlantModel(_Model):
    """Construction plant as Defra's noise database for construction sites measured it
    (*Update of noise database for prediction of noise on construction and open sites*,
    2005: the data of BS 5228-1 Annex C), ``machine`` a row of it
    (:mod:`acoustic_spaces.demos.plant`): its sound power per octave band is the row's
    level 10 m away plus 28 dB, a point over hard ground radiating into a half sphere. A
    demo of the scene plays a sound made to that power: a breaker's blows,
    ``blows_per_minute`` of them, or an engine's firing; the breaker and the dumper shake
    the ground as the FTA's rows for them say, which ``--indoors`` hears as a rumble in a
    room. It sounds all along, standing or moving."""

    method: Literal["defra"] = Field(
        description="the method that gives the source's sound power: defra, construction "
        "plant as Defra's noise database (BS 5228-1 Annex C) measured it"
    )
    machine: PlantMachine = Field(
        description="the machine: breaker (a 1650 kg breaker on a 15 t excavator, breaking "
        "up the ground; Defra's table 1, row 9), generator (a 6 kVA diesel generator; table "
        "4, row 87) or dumper (a 9 t dumper; table 4, row 4, a drive-by's L_max)"
    )
    blows_per_minute: PositiveFloat | None = Field(
        default=None,
        description="how many blows a minute a breaker strikes, for its made sound (default "
        "480, the middle of the 320 to 640 Epiroc gives its MB 1650); a demo's --blows sets "
        "every breaker's",
    )

    needs: ClassVar[str | None] = None
    steady: ClassVar[bool] = True

    @model_validator(mode="after")
    def _blows_for_a_breaker(self) -> PlantModel:
        if self.blows_per_minute is not None and self.machine != "breaker":
            raise ValueError(f"a {self.machine} strikes no blows: blows_per_minute is a breaker's")
        return self

    def power_db(
        self, speed_m_s: float | None, temperature_c: float, pressure_kpa: float = 101.325
    ) -> list[float]:
        """The sound power per octave band (dB re 1 pW): the row's level 10 m away plus
        28 dB; it takes no speed or air."""
        from acoustic_spaces.demos.plant import MACHINES

        return [round(float(v), 6) for v in MACHINES[self.machine].sound_power()]


class AlarmModel(_Model):
    """A lorry's reversing alarm of SAE J994 Type B (:mod:`acoustic_spaces.demos.plant`):
    a tonal one at 1200 Hz, 107 dB(A) 1.2 m in front of it on its axis, as Hella's
    009148021, beeping 1.5 times a second, on and off for equal times. Its sound power is
    that of its beeps through the measured siren's directivity, averaged over its beeps
    and pauses as its made sound plays them (at 48 kHz); the source's directivity is its
    own (the examples' siren.csv). It sounds all along, standing or moving."""

    method: Literal["sae-j994"] = Field(
        description="the method that gives the source's sound power: sae-j994, a reversing "
        "alarm of SAE J994 Type B"
    )

    needs: ClassVar[str | None] = None
    steady: ClassVar[bool] = False

    def power_db(
        self, speed_m_s: float | None, temperature_c: float, pressure_kpa: float = 101.325
    ) -> list[float]:
        """The sound power per octave band (dB re 1 pW), averaged over its beeps and
        pauses (:func:`acoustic_spaces.demos.plant.alarm_power` at 48 kHz); it takes no
        speed or air."""
        from acoustic_spaces.demos.plant import alarm_power

        return [round(float(v), 6) for v in alarm_power(48000)]


#: The air (an :class:`Air`) and the atmosphere (an :class:`Atmosphere` or None) of the
#: scene whose sources are being validated, so that a source's model finds its sound
#: power once, in that air (:meth:`Scene._in_its_air`); None outside a scene.
_SCENE_AIR: contextvars.ContextVar[tuple | None] = contextvars.ContextVar("scene_air", default=None)


def wind_at(atmosphere, z: float) -> tuple[float, float, float]:
    """The wind of ``atmosphere`` (an :class:`Atmosphere`, or None for still air) at
    height ``z`` (m), as a vector (m/s): its own, not its zones'."""
    if atmosphere is None:
        return (0.0, 0.0, 0.0)
    speed = float(atmosphere.wind_speed(np.array([z]))[0])
    if speed == 0.0:
        return (0.0, 0.0, 0.0)
    way = math.radians(atmosphere.wind.direction_deg) if atmosphere.wind else 0.0
    return (speed * math.cos(way), speed * math.sin(way), 0.0)


#: The helicopters a rotorcraft model flies (:data:`acoustic_spaces.demos.helicopter.HELICOPTERS`).
RotorcraftName = Literal["as350_b3"]
#: How a rotorcraft model's broadband noise is found (a demo's --broadband).
RotorcraftBroadband = Literal["pegg", "bpm"]
ROTORCRAFT_BROADBAND: tuple[str, ...] = get_args(RotorcraftBroadband)
#: How far the points of a rotorcraft model's trajectory may differ in height and still
#: be level flight (m).
LEVEL_FLIGHT_M = 0.5


class RotorcraftModel(_Model):
    """A helicopter in steady level flight (:mod:`acoustic_spaces.rotorcraft`):
    ``helicopter`` (an Airbus Helicopters AS350 B3 at its maximum mass) trimmed for its
    airspeed, the speed of its trajectory over the ground less the wind of the scene's
    own atmosphere at its height, in the scene's air. Its sound power per octave band and
    its directivity are those of the sound its two rotors send
    (:func:`acoustic_spaces.rotorcraft.emission`): each harmonic of each rotor's blade
    passing frequency, from the blades' steady lift, drag and thickness (Ffowcs Williams
    and Hawkings), and broadband noise by ``broadband``. The source is the main rotor's
    hub; it faces the way it flies, with Doppler, and its trajectory keeps one height.
    A demo of the scene plays down each early path what the rotors send the way the path
    leaves the helicopter, at the time it leaves. Finding the rotors' sound takes some
    seconds, once for each flight in a run of the tool."""

    method: Literal["rotorcraft"] = Field(
        description="the method that gives the source's sound power and directivity: "
        "rotorcraft, a helicopter's rotors in level flight"
    )
    helicopter: RotorcraftName = Field(
        default="as350_b3",
        description="the helicopter: as350_b3, an Airbus Helicopters AS350 B3 at its maximum "
        "mass of 2,250 kg",
    )
    broadband: RotorcraftBroadband = Field(
        default="pegg",
        description="how the rotors' broadband noise is found: pegg, Pegg's fit to measured "
        "rotors' noise (NASA TM-80200), or bpm, each blade section's own noise in the flow "
        "past it (Brooks, Pope and Marcolini's airfoil self-noise) summed round the turn",
    )

    needs: ClassVar[str | None] = (
        "the rotorcraft model trims a helicopter for level flight at one steady speed"
    )
    steady: ClassVar[bool] = True
    #: Whether the speed it takes is through the air (the trajectory's less the wind).
    through_air: ClassVar[bool] = True
    #: Whether it gives the source's directivity too.
    radiates: ClassVar[bool] = True

    def problem(self, source: Source) -> str | None:
        """What keeps ``source`` from flying as the model has it: a trajectory that does
        not face the way it goes, has no Doppler or does not keep one height."""
        from acoustic_spaces.walkthrough import knots

        trajectory = source.trajectory
        if trajectory is None:
            return f"{self.needs}: give the source a trajectory"
        if trajectory.keyframes is not None or not trajectory.face_forward:
            return (
                "a helicopter's rotors send their sound in its own frame, which faces the way "
                "it flies: give its trajectory to and speed_m_s, facing forward (not "
                "face_forward: false, nor keyframes, which set how it faces)"
            )
        if not trajectory.doppler:
            return (
                "a helicopter's rotors send their sound each way, down each path with its "
                "changing delay: give its trajectory doppler: true"
            )
        heights = knots(source).positions[:, 2]
        if float(np.ptp(heights)) > LEVEL_FLIGHT_M:
            return (
                f"the rotorcraft model trims a helicopter for level flight, but its trajectory "
                f"goes from {heights.min():.1f} to {heights.max():.1f} m up: give its points "
                "one height"
            )
        return None

    def power_db(
        self, speed_m_s: float | None, temperature_c: float, pressure_kpa: float = 101.325
    ) -> list[float]:
        """The sound power per octave band (dB re 1 pW) of what its rotors send at the
        airspeed ``speed_m_s`` in air at ``temperature_c`` and ``pressure_kpa``
        (:func:`acoustic_spaces.demos.helicopter.flight_sound`)."""
        from acoustic_spaces.demos.helicopter import flight_sound

        if speed_m_s is None:
            raise ValueError(f"{self.needs}: give the source a trajectory")
        power, _ = flight_sound(
            self.helicopter, self.broadband, float(speed_m_s), temperature_c, pressure_kpa
        )
        return list(power)

    def directivity(self, speed_m_s: float, temperature_c: float, pressure_kpa: float):
        """The directivity of what its rotors send at the airspeed ``speed_m_s``, in its
        frame (:class:`~acoustic_spaces.directivity.Balloon`)."""
        from acoustic_spaces.demos.helicopter import flight_sound

        _, balloon = flight_sound(
            self.helicopter, self.broadband, float(speed_m_s), temperature_c, pressure_kpa
        )
        return balloon


#: The aircraft a Doc 29 model flies: Volume 3's hypothetical twin jet.
AircraftName = Literal["jetw"]
#: What a Doc 29 model's aircraft does: take off or land.
AircraftOperation = Literal["departure", "arrival"]


class AircraftModel(_Model):
    """An aircraft of ECAC Doc 29 (5th edition) taking off or landing: ``aircraft``
    (JETW, Volume 3's hypothetical twin jet with its engines under its wings) flown by
    its procedure for ``operation`` (the departure by ICAO-A noise abatement, the
    arrival down a 3° approach, then its reverse thrust and roll-out) along the ground
    track of its trajectory's places, at Volume 3's default weights, in the scene's air
    (Appendix B): the departure from its start of roll at its first place, the arrival
    touching down where its places first come down to the runway, 1 m up. The model
    gives the trajectory its heights, speeds, timing and facing, as keyframes; the
    source's sound power is that of its NPD curves' maximum level 1000 ft under it at
    the flight's highest thrust, with its spectral class's spectrum, and its
    directivity its engines' installation correction. A demo of the scene plays noise
    made to that power, louder and softer as the thrust changes along the flight."""

    method: Literal["doc-29"] = Field(
        description="the method that gives the source's flight, sound power and "
        "directivity: doc-29, an aircraft taking off or landing by ECAC Doc 29"
    )
    aircraft: AircraftName = Field(
        default="jetw",
        description="the aircraft: jetw, Doc 29 Volume 3's hypothetical twin jet",
    )
    operation: AircraftOperation = Field(
        description="departure (taking off by the ICAO-A procedure from its start of roll) "
        "or arrival (landing down a 3° approach where its trajectory first comes down to "
        "the runway)"
    )

    needs: ClassVar[str | None] = "Doc 29 flies an aircraft along a ground track"
    steady: ClassVar[bool] = False
    #: Whether it gives the source's directivity too.
    radiates: ClassVar[bool] = True
    #: Whether it flies the source's trajectory: its heights, speeds, timing and facing.
    flies: ClassVar[bool] = True
    #: Whether a pass of it is read through the slow time weighting too (L_ASmax, and the
    #: SEL over the 10 dB-down time), as Doc 29 reads an aircraft's.
    slow_weighted: ClassVar[bool] = True

    def problem(self, source: Source) -> str | None:
        """What keeps ``source`` from flying as the model has it: no ground track, a
        speed of its own, no Doppler, or an arrival that never comes down to the
        runway."""
        from acoustic_spaces.demos.aircraft import flight_problem

        trajectory = source.trajectory
        if trajectory is None:
            return f"{self.needs}: give the source a trajectory"
        if "speed_m_s" in trajectory.model_fields_set:
            return (
                f"Doc 29 flies the {self.operation} at its procedure's speeds: give its "
                "trajectory no speed_m_s"
            )
        if not trajectory.doppler:
            return "an aircraft's pitch falls as it passes: give its trajectory doppler: true"
        later = (
            [k.position for k in trajectory.keyframes]
            if trajectory.keyframes is not None
            else list(trajectory.to)
        )
        return flight_problem(self.operation, [source.position, *later])

    def flight(self, source: Source, temperature_c: float, pressure_kpa: float):
        """Its flight (:class:`~acoustic_spaces.doc29.source.Flight`) along the ground
        track of the places of ``source``'s trajectory, in air at ``temperature_c`` and
        ``pressure_kpa`` (:func:`acoustic_spaces.demos.aircraft.flown`)."""
        from acoustic_spaces.demos.aircraft import flown

        trajectory = source.trajectory
        later = (
            [k.position for k in trajectory.keyframes]
            if trajectory.keyframes is not None
            else list(trajectory.to)
        )
        return flown(self.operation, [source.position, *later], temperature_c, pressure_kpa)

    def flight_power_db(
        self, flight, temperature_c: float, humidity_percent: float, pressure_kpa: float
    ) -> list[float]:
        """The sound power per octave band (dB re 1 pW) at the highest thrust of
        ``flight``, in air at ``temperature_c``, ``humidity_percent`` and
        ``pressure_kpa`` (:func:`acoustic_spaces.demos.aircraft.flight_power_db`)."""
        from acoustic_spaces.demos.aircraft import flight_power_db

        return flight_power_db(
            self.operation, flight, temperature_c, humidity_percent, pressure_kpa
        )

    def gains_db(self, flight, times) -> np.ndarray:
        """How far under its sound power it sounds at ``times`` (s into ``flight``, dB),
        as its thrust changes (:func:`acoustic_spaces.demos.aircraft.flight_gains_db`)."""
        from acoustic_spaces.demos.aircraft import flight_gains_db

        return flight_gains_db(self.operation, flight, times)

    def directivity(self, speed_m_s=None, temperature_c=None, pressure_kpa=None):
        """Its engines' installation correction as a directivity, in its frame
        (:func:`acoustic_spaces.demos.aircraft.engines_directivity`); it takes no speed
        or air."""
        from acoustic_spaces.demos.aircraft import engines_directivity

        return engines_directivity()

    def power_db(
        self, speed_m_s: float | None, temperature_c: float, pressure_kpa: float = 101.325
    ) -> list[float]:
        """Its sound power comes with its flight (:meth:`flight_power_db`), which takes
        the source's trajectory."""
        raise ValueError(f"{self.needs}: its sound power comes with its flight")


#: The models a source's sound power and made sound can come from (``model``), by their
#: method.
SourceModel = Annotated[
    RoadVehicleModel
    | SirenModel
    | HornModel
    | RailVehicleModel
    | PlantModel
    | AlarmModel
    | RotorcraftModel
    | AircraftModel,
    Field(discriminator="method"),
]


class Source(_Model):
    #: The scene's air (its temperature, °C, and pressure, kPa) and the wind of its own
    #: atmosphere at the source's height (m/s, a vector), which a model's sound power
    #: may take.
    _air_c: float = PrivateAttr(default=20.0)
    _air_kpa: float = PrivateAttr(default=101.325)
    _wind: tuple[float, float, float] = PrivateAttr(default=(0.0, 0.0, 0.0))
    _air_rh: float = PrivateAttr(default=50.0)
    #: The speed its model last took (m/s, :meth:`model_speed_m_s`), which a copy of it
    #: standing at a place of its trajectory keeps.
    _speed_m_s: float | None = PrivateAttr(default=None)
    #: The flight a model that flies it gives it (:meth:`model_flight`), which a copy of
    #: it standing at a place of its trajectory keeps.
    _flight: Any = PrivateAttr(default=None)

    name: str
    group: str | None = _group_field()
    enabled: bool | None = _enabled_field()
    position: Vector3
    orientation: Orientation = Field(default_factory=Orientation)
    directivity: PatternName | Literal["lambert"] | DirectivitySpec = Field(
        default="omni",
        description=(
            "a pattern for every band (lambert: a vibrating surface's, nothing behind), "
            "or per-band patterns or measured data"
        ),
    )
    line_m: PositiveFloat | None = Field(
        default=None,
        description=(
            "a line source this long (m), along the source's left axis and centred on its "
            "position: uncorrelated point sources at most spacing_m apart share its power"
        ),
    )
    surface_m: tuple[PositiveFloat, PositiveFloat] | None = Field(
        default=None,
        description=(
            "a surface source this wide and high (m), across the source's left and up axes "
            "and centred on its position, facing forward: uncorrelated point sources at "
            "most spacing_m apart share its power"
        ),
    )
    spacing_m: PositiveFloat = Field(
        default=0.5, description="the most the point sources of a line or surface are apart (m)"
    )
    level_db: float | list[float] = Field(
        default=94.0,
        description=(
            "sound power level in dB re 1 pW: in all, spread over the bands as "
            "spectrum says, or per band (8 octave or 24 third-octave values)"
        ),
    )
    spectrum: Literal["flat", "speech_male", "speech_female"] = Field(
        default="flat",
        description=(
            "how a level given in all spreads over the bands: evenly over the octave "
            "bands, or as male or female speech (IEC 60268-16), which the STI then "
            "weights for"
        ),
    )
    vocal_effort: VocalEffort | None = Field(
        default=None,
        description=(
            "a talker's vocal effort, in place of level_db: its speech, of its spectrum, "
            "54, 60, 66 or 72 dB(A) 1 m in front of it in free field (ISO 9921), which "
            "sets its sound power per band through its directivity; None: level_db"
        ),
    )
    model: SourceModel | None = Field(
        default=None,
        description=(
            "a standard method that gives the source's sound power in place of level_db, "
            "and a sound made to it that a demo of the scene plays unless signal or channel "
            "gives another: cnossos-eu (a road vehicle, at the speed of its trajectory, in "
            "the scene's air), siren (a vehicle's siren), horn (a vehicle's horn in blasts), "
            "schall-03 (a train or a tram, its sources at one height, at the speed of its "
            "trajectory), defra (construction plant), sae-j994 (a reversing alarm) or "
            "rotorcraft (a helicopter in level flight, its directivity too, at its speed "
            "through the air)"
        ),
    )
    gain_db: float = Field(
        default=0.0,
        ge=-100.0,
        le=60.0,
        description="gain of the source's feed (dB): on its level and its impulse responses",
    )
    eq_db: list[Annotated[float, Field(ge=-100.0, le=60.0)]] | None = Field(
        default=None,
        description=(
            "equalizer gain per band (dB, 8 octave or 24 third-octave values), on the "
            "level and the impulse responses"
        ),
    )
    delay_ms: float = Field(
        default=0.0,
        ge=0.0,
        le=10_000.0,
        description=(
            "how long after emission starts the source plays (ms): its arrivals, impulse "
            "responses and its part in combined coverage maps come that much later"
        ),
    )
    trajectory: Trajectory | None = Field(
        default=None,
        description="a trajectory to move along, for a walkthrough (point sources only)",
    )
    signal: Path | None = Field(
        default=None,
        description=(
            "a WAV file of what the source plays, dry: its feed in a demo of the scene "
            "(acoustic-spaces demo), played at the source's level_db, mixed down to mono "
            "unless channel picks one of its channels; None: the scene's recording if "
            "channel is given, else silent there"
        ),
    )
    channel: Literal["left", "right", "mono"] | str | dict[str, float] | None = Field(
        default=None,
        description=(
            "the channel of what the source plays in a demo of the scene: left, right, "
            "or both mixed down (mono), of its signal, or, with no signal, of the scene's "
            "recording; or one of the recording's stems by name (drums, bass, guitar, keys, "
            "brass, vocal, backing), or a mix of them, each at its gain (dB), as a "
            "monitor's ({vocal: 0, backing: -6}), mixed down to mono (a stem the recording "
            "has not is left out, and a source none of whose stems it has is silent); "
            "None: its signal mixed down to mono, and silent without one"
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _old_names(cls, data):
        return _trajectory_key(data)

    @field_validator("level_db", mode="before")
    @classmethod
    def _finite_level(cls, value):
        # One error for a NaN level, not one for each kind of value it could have been.
        if isinstance(value, float) and not math.isfinite(value):
            raise PydanticCustomError("finite_number", "Input should be a finite number")
        return value

    @field_validator("signal")
    @classmethod
    def _resolve_signal(cls, value: Path | None, info: ValidationInfo) -> Path | None:
        return None if value is None else _resolve_path(value, info)

    @field_validator("channel")
    @classmethod
    def _stem_or_mix(cls, value):
        """A stem's name, or a mix of stems, by the names stems go by: a song's
        (:data:`~acoustic_spaces.recordings.STEM_NAMES`) or those of a multitrack
        recording of the catalogue (:data:`~acoustic_spaces.recordings.ALL_STEMS`), each
        mix's gain a finite number of dB."""
        names = [value] if isinstance(value, str) and value not in CHANNELS else []
        names += list(value) if isinstance(value, dict) else []
        for name in names:
            if name not in ALL_STEMS:
                raise ValueError(
                    f"{name!r}: a channel names left, right or mono, or a stem of the "
                    f"recording (a song's {', '.join(STEM_NAMES)}, or a singer's or a "
                    "player's of a multitrack recording), or a mix of them"
                )
        if isinstance(value, dict):
            if not value:
                raise ValueError("a mix of stems names one or more, each with its gain in dB")
            for name, gain in value.items():
                if not math.isfinite(gain):
                    raise ValueError(f"{name}: a stem's gain in a mix, dB, not {gain}")
        return value

    @property
    def stems(self) -> dict[str, float]:
        """The stems of the scene's recording it plays and their gains (dB): the one its
        channel names at 0 dB, or its mix; none for a channel of the recording (left,
        right, mono) or none at all."""
        if isinstance(self.channel, dict):
            return dict(self.channel)
        if self.channel is None or self.channel in CHANNELS:
            return {}
        return {self.channel: 0.0}

    @field_validator("level_db")
    @classmethod
    def _level_per_band(cls, value: float | list[float]) -> float | list[float]:
        return _per_band_or_third("level_db", value) if isinstance(value, list) else value

    @field_validator("eq_db")
    @classmethod
    def _eq_per_band(cls, value: list[float] | None) -> list[float] | None:
        return None if value is None else _per_band_or_third("eq_db", value)

    @field_validator("group")
    @classmethod
    def _group(cls, value: str | None) -> str | None:
        return _group_path(value)

    @property
    def in_use(self) -> bool:
        """Whether simulations and maps take it: not left out (``enabled: false``)."""
        return self.enabled is not False

    @model_validator(mode="after")
    def _level_of_its_voice(self) -> Source:
        if self.vocal_effort is None:
            return self
        if "level_db" in self.model_fields_set:
            raise ValueError("vocal_effort sets a talker's level: give it or level_db, not both")
        if self.spectrum == "flat":
            raise ValueError(
                "vocal_effort is a talker's: give the source a speech spectrum "
                "(speech_male or speech_female)"
            )
        self.__dict__["level_db"] = self.talking_db(self.vocal_effort)
        return self

    @model_validator(mode="after")
    def _level_of_its_model(self) -> Source:
        if self.model is None:
            return self
        if "level_db" in self.model_fields_set:
            raise ValueError("model sets the source's sound power: give it or level_db, not both")
        if self.vocal_effort is not None or self.spectrum != "flat":
            raise ValueError("model gives the source's sound power per band: it does not talk")
        if self.extended:
            raise ValueError("a model's source is a point, not a line or a surface")
        if self.model.needs is not None and self.trajectory is None:
            raise ValueError(f"{self.model.needs}: give the source a trajectory")
        if getattr(self.model, "radiates", False) and "directivity" in self.model_fields_set:
            raise ValueError(
                f"the {self.model.method} model gives the source's directivity: give it or "
                "directivity, not both"
            )
        problem = getattr(self.model, "problem", None)
        said = problem(self) if problem is not None else None
        if said:
            raise ValueError(said)
        scene_air = _SCENE_AIR.get()
        if scene_air is not None:  # in a scene: its air, not the default's
            air, atmosphere = scene_air
            self._air_c, self._air_kpa = air.temperature_c, air.pressure_kpa
            self._air_rh = air.humidity_percent
            self._wind = wind_at(atmosphere, float(self.position[2]))
        if getattr(self.model, "flies", False):
            self._fly()
        self.__dict__["level_db"] = self.model_level_db()
        return self

    def _fly(self) -> None:
        """Its trajectory, position and orientation as its model flies it along the ground
        track of its trajectory's places, in its air (:meth:`AircraftModel.flight`): the
        flight's keyframes, its trajectory's Doppler, step and start kept."""
        assert self.trajectory is not None
        # Rounded as its keyframes are, so that it flies the same flight read again.
        flight = self.model.flight(self, self._air_c, self._air_kpa).rounded()
        first = flight.positions[0]
        yaw, pitch, roll = flight.orientations[0]
        self.__dict__["position"] = first
        self.__dict__["orientation"] = Orientation(yaw=yaw, pitch=pitch, roll=roll)
        given = self.trajectory.model_dump(exclude={"to", "keyframes", "speed_m_s"})
        given = {k: v for k, v in given.items() if k in self.trajectory.model_fields_set}
        self.__dict__["trajectory"] = Trajectory.model_validate(
            given | {"keyframes": flight.keyframes()}
        )
        self._flight = flight

    @model_serializer(mode="wrap")
    def _without_a_given_level(self, handler: SerializerFunctionWrapHandler):
        """Its fields, but the sound power where the vocal effort or the model gives it, the
        directivity where the model gives that, and the speed of a trajectory the model
        flies: as it was given, so that what is written reads again."""
        data = handler(self)
        if isinstance(data, dict) and (self.vocal_effort is not None or self.model is not None):
            data.pop("level_db", None)
            if getattr(self.model, "radiates", False):
                data.pop("directivity", None)
            trajectory = data.get("trajectory")
            if getattr(self.model, "flies", False) and isinstance(trajectory, dict):
                trajectory.pop("speed_m_s", None)
                if not trajectory.get("to"):
                    trajectory.pop("to", None)
        return data

    def model_speed_m_s(self) -> float | None:
        """The speed its :attr:`model` takes (m/s): that of its trajectory, over the
        ground, or through the air for a method that takes that (the trajectory's
        velocity along its first leg less the wind at its height, as vectors); None for
        a method that takes no speed. A copy of it standing at a place of its trajectory
        (a moment of a walkthrough) keeps the speed it took there."""
        if self.model is None:
            raise ValueError(f"{self.name!r} has no model")
        if self.model.needs is None or getattr(self.model, "flies", False):
            return None
        if self.trajectory is None:
            if self._speed_m_s is not None:
                return self._speed_m_s
            raise ValueError(f"{self.model.needs}: give the source a trajectory")
        speed = steady_speed_m_s(self.position, self.trajectory, self.model.needs)
        if not getattr(self.model, "through_air", False):
            return speed
        from acoustic_spaces.walkthrough import heading

        # Rounded, so that the same flight finds the same sound.
        return round(math.hypot(*(speed * heading(self) - np.asarray(self._wind))), 4)

    def model_level_db(self) -> list[float]:
        """The sound power per octave band its :attr:`model` gives it (dB re 1 pW): at
        the speed it takes where the method takes one (:meth:`model_speed_m_s`), in the
        scene's air (20 °C and 101.325 kPa, no wind, until a scene gives it its own)."""
        if self.model is None:
            raise ValueError(f"{self.name!r} has no model")
        if getattr(self.model, "flies", False):
            return self.model.flight_power_db(
                self.model_flight(), self._air_c, self._air_rh, self._air_kpa
            )
        self._speed_m_s = self.model_speed_m_s()
        return self.model.power_db(self._speed_m_s, self._air_c, self._air_kpa)

    def model_flight(self):
        """The flight its :attr:`model` flies it (:class:`~acoustic_spaces.doc29.source.
        Flight`), for a method that flies it (Doc 29's), in the scene's air; None for
        any other."""
        if self.model is None or not getattr(self.model, "flies", False):
            return None
        if self._flight is None:
            if self.trajectory is None:
                raise ValueError(f"{self.model.needs}: give the source a trajectory")
            self._fly()
        return self._flight

    def model_directivity(self):
        """The directivity its :attr:`model` gives it, for a method that gives one
        (:class:`~acoustic_spaces.directivity.Balloon`); None for any other."""
        if self.model is None or not getattr(self.model, "radiates", False):
            return None
        return self.model.directivity(self.model_speed_m_s(), self._air_c, self._air_kpa)

    def in_air(self, air: Air, atmosphere: Atmosphere | None) -> Source:
        """This source in ``air`` and the wind of ``atmosphere`` at its height, as a scene
        gives them to its sources when it is read: itself where it has them already or
        has no model, else a copy with its model's sound power found in them
        (:meth:`model_level_db`), for a scene changed after it was read (left in still
        air, a helicopter flying higher)."""
        wind = wind_at(atmosphere, float(self.position[2]))
        given = (air.temperature_c, air.pressure_kpa, wind, air.humidity_percent)
        if self.model is None or (self._air_c, self._air_kpa, self._wind, self._air_rh) == given:
            return self
        copy = super().model_copy()
        copy._air_c, copy._air_kpa, copy._wind, copy._air_rh = given
        if copy.model is not None and (copy.model.needs is None or copy.trajectory is not None):
            if getattr(copy.model, "flies", False) and copy.trajectory is not None:
                copy._fly()
            copy.__dict__["level_db"] = copy.model_level_db()
        return copy

    def model_copy(self, *, update=None, deep: bool = False) -> Source:
        """A copy, with ``update``; a source with a model gets its sound power anew
        (:meth:`model_level_db`), so that a run that sets another speed, or another
        pattern of a siren, sets the power with it."""
        copy = super().model_copy(update=update, deep=deep)
        if copy.model is not None and (copy.model.needs is None or copy.trajectory is not None):
            if getattr(copy.model, "flies", False) and copy.trajectory is not None:
                copy._fly()
            copy.__dict__["level_db"] = copy.model_level_db()
        return copy

    def talking_db(self, effort: VocalEffort) -> list[float]:
        """The sound power level per octave band (dB re 1 pW) of this source talking
        at vocal ``effort``: its speech, of its spectrum, at the effort's level 1 m in
        front of it in free field (:data:`~acoustic_spaces.parameters.VOCAL_EFFORT_DB_A`)
        through its directivity ahead."""
        from acoustic_spaces.directivity import load_directivity
        from acoustic_spaces.parameters import talker_power_db

        ahead = load_directivity(self.directivity).in_bands("octave").energy([[1.0, 0.0, 0.0]])
        levels = talker_power_db(VOCAL_EFFORT_DB_A[effort], self.talker, ahead[0])
        return [round(float(v), 6) for v in levels]

    def talking(self, effort: VocalEffort | None) -> Source:
        """This source talking at vocal ``effort`` (:meth:`talking_db`); as it is when
        None."""
        if effort is None:
            return self
        if self.spectrum == "flat":
            raise ValueError(f"{self.name!r} does not talk: its spectrum is flat")
        talking = self.model_copy(update={"vocal_effort": effort})
        talking.__dict__["level_db"] = self.talking_db(effort)
        return talking

    @model_validator(mode="after")
    def _spectrum_of_a_total(self) -> Source:
        if isinstance(self.level_db, list) and self.spectrum != "flat" and not self.vocal_effort:
            raise ValueError("spectrum shapes a level given in all; a level per band has its own")
        if self.line_m is not None and self.surface_m is not None:
            raise ValueError("a source is a line or a surface, not both")
        if self.trajectory is not None and self.extended:
            raise ValueError(
                "only a point source moves along a trajectory, not a line or a surface"
            )
        if len(self._grid()[0]) * len(self._grid()[1]) > MAX_ELEMENTS:
            raise ValueError(f"more than {MAX_ELEMENTS} point sources; make spacing_m larger")
        return self

    def _grid(self) -> tuple[np.ndarray, np.ndarray]:
        """Offsets (m) of the point sources along the left and the up axis."""

        def offsets(size: float | None) -> np.ndarray:
            if size is None:
                return np.zeros(1)
            n = max(1, math.ceil(size / self.spacing_m - 1e-9))
            return ((np.arange(n) + 0.5) / n - 0.5) * size

        if self.surface_m is not None:
            return offsets(self.surface_m[0]), offsets(self.surface_m[1])
        return offsets(self.line_m), np.zeros(1)

    @property
    def extended(self) -> bool:
        """Whether the source is a line or a surface rather than a point."""
        return self.line_m is not None or self.surface_m is not None

    def elements(self) -> np.ndarray:
        """Positions (n, 3) of the point sources that make up the source: its position
        alone for a point source; along a line or over a surface evenly spaced, each
        in the middle of an equal share of it."""
        left, up = self._grid()
        axes = np.array(self.orientation.rotation())
        offsets = left[:, None, None] * axes[:, 1] + up[None, :, None] * axes[:, 2]
        return np.asarray(self.position, dtype=float) + offsets.reshape(-1, 3)

    def outline(self) -> np.ndarray:
        """Corners (n, 3) of the source's extent: a line's two ends, a surface's four
        corners in turn, or a point source's position alone."""
        axes = np.array(self.orientation.rotation())
        centre = np.asarray(self.position, dtype=float)
        if self.line_m is not None:
            half = 0.5 * self.line_m * axes[:, 1]
            return np.array([centre - half, centre + half])
        if self.surface_m is not None:
            left, up = 0.5 * self.surface_m[0] * axes[:, 1], 0.5 * self.surface_m[1] * axes[:, 2]
            return centre + np.array([-left - up, left - up, left + up, -left + up])
        return centre[None, :]

    @property
    def talker(self) -> Literal["male", "female"]:
        """The speech the STI weights for: female for ``speech_female``, else male."""
        return "female" if self.spectrum == "speech_female" else "male"

    def feed_db(self, bands: Resolution = "octave") -> np.ndarray:
        """The gain of the feed per band (dB): ``gain_db`` and ``eq_db`` together."""
        eq = np.zeros(len(OCTAVE_BANDS_HZ)) if self.eq_db is None else self.eq_db
        return self.gain_db + gain_levels(eq, bands)

    @property
    def sound_power_db(self) -> float:
        """Sound power level in all (dB re 1 pW) that ``level_db`` gives, summed over its
        bands when given per band, without the feed's gain."""
        if isinstance(self.level_db, list):
            return 10.0 * math.log10(float(np.sum(10.0 ** (np.asarray(self.level_db) / 10.0))))
        return float(self.level_db)

    def power_db(self, bands: Resolution = "octave") -> np.ndarray:
        """Sound power level per band (dB re 1 pW), the feed's gain included: an octave's
        power is split evenly between its third octaves."""
        if isinstance(self.level_db, list):
            levels = np.asarray(self.level_db, dtype=float)
        else:
            if self.spectrum == "flat":
                shape = np.zeros(len(OCTAVE_BANDS_HZ))
            else:
                shape = np.array(SPEECH_SPECTRUM_DB[self.talker])
            total = 10.0 * math.log10(float(np.sum(10.0 ** (shape / 10.0))))
            levels = self.level_db + shape - total
        return power_levels(levels, bands) + self.feed_db(bands)


#: A microphone capsule's pattern: a name, or a name or value of ``a`` per octave band
#: (or third-octave band), for a capsule whose pattern changes with frequency.
CapsulePattern = PatternName | list[PatternName | Coefficient]


def _capsule_pattern(value):
    """A pattern per band holds one for each octave band or third-octave band."""
    return _per_band_or_third("pattern", value) if isinstance(value, list) else value


class XYPair(_Model):
    """Two capsules of one pattern in one place, aimed apart in the horizontal plane."""

    pair: Literal["xy"]
    angle_deg: float = Field(
        default=90.0,
        gt=0.0,
        le=180.0,
        description="the angle between the capsules' aims (degrees), the left one to the left",
    )
    capsule: CapsulePattern = Field(
        default="cardioid",
        description="the two capsules' pattern, or one per band (names or values of a)",
    )

    @field_validator("capsule")
    @classmethod
    def _capsule(cls, value):
        return _capsule_pattern(value)


class BlumleinPair(_Model):
    """Two figure-eights in one place, aimed 45 degrees to each side."""

    pair: Literal["blumlein"]


class MSPair(_Model):
    """A mid capsule aimed forward and a figure-eight aimed left, decoded to left and
    right."""

    pair: Literal["ms"]
    mid: CapsulePattern = Field(
        default="cardioid",
        description="the mid capsule's pattern, or one per band (names or values of a)",
    )
    side_db: float = Field(
        default=0.0,
        ge=-40.0,
        le=20.0,
        description="the figure-eight's gain against the mid (dB): more is wider",
    )

    @field_validator("mid")
    @classmethod
    def _mid(cls, value):
        return _capsule_pattern(value)


#: A coincident pair of capsules, which gives two channels, left and right.
MicrophonePair = Annotated[XYPair | BlumleinPair | MSPair, Field(discriminator="pair")]


class Listener(_Model):
    name: str
    group: str | None = _group_field()
    enabled: bool | None = _enabled_field()
    position: Vector3
    orientation: Orientation = Field(default_factory=Orientation)
    trajectory: Trajectory | None = Field(
        default=None, description="a trajectory to move along, for a walkthrough"
    )
    pattern: CapsulePattern | MicrophonePair | None = Field(
        default=None,
        description=(
            "the microphone its mono output picks up through, aimed where it faces: a "
            "first-order pattern, or one per octave band (or third-octave band) for a "
            "capsule whose pattern changes with frequency, given as names or values of a, "
            "or a coincident pair (two channels, left and right); omni when left out. The "
            "parameters and the other outputs stay an omni listener's"
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _old_names(cls, data):
        return _trajectory_key(data)

    @field_validator("pattern")
    @classmethod
    def _pattern(cls, value):
        return _capsule_pattern(value)

    @field_validator("group")
    @classmethod
    def _group(cls, value: str | None) -> str | None:
        return _group_path(value)

    @property
    def in_use(self) -> bool:
        """Whether simulations and maps take it: not left out (``enabled: false``)."""
        return self.enabled is not False


class Air(_Model):
    temperature_c: float = Field(default=20.0, ge=-20.0, le=50.0)
    humidity_percent: float = Field(default=50.0, ge=0.0, le=100.0)
    pressure_kpa: float = Field(default=101.325, gt=0.0)


class Wind(_Model):
    """The wind over the ground: its speed at a height, the way it blows, and how the
    speed grows with height."""

    speed_m_s: float = Field(default=0.0, ge=0.0, le=40.0, description="speed at height_m (m/s)")
    direction_deg: float = Field(
        default=0.0,
        description=(
            "the direction it blows towards (not the one it comes from, as weather reports "
            "give it), in degrees counterclockwise from +x seen from above (0: along +x, "
            "90: along +y)"
        ),
    )
    height_m: PositiveFloat = Field(default=10.0, description="the height the speed is at (m)")
    profile: Literal["log", "linear", "constant"] = Field(
        default="log",
        description=(
            "log: speed ln(1 + z/roughness) over the ground's friction, the usual profile; "
            "linear: in proportion to the height; constant: the same at every height"
        ),
    )


#: The atmosphere presets: the fields each sets, indicative values (the temperatures
#: as the ground's plus gradient z + log ln(1 + z / roughness)).
ATMOSPHERE_PRESETS: dict[str, dict] = {
    # No wind, the same temperature everywhere: sound goes in straight lines.
    "neutral": {},
    # A moderate wind, 5 m/s at 10 m over grass: sound bends down downwind and up
    # upwind.
    "windy": {"wind": {"speed_m_s": 5.0}},
    # Sunshine warming the ground: the air cools with height and sound bends up, with a
    # shadow zone a few hundred metres away.
    "sunny_day": {"temperature_log_k": -0.5, "temperature_gradient_k_m": -0.0098},
    # A clear night cooling the ground: the air warms with height (an inversion) and
    # sound bends down.
    "clear_night": {"temperature_log_k": 0.5, "temperature_gradient_k_m": 0.0},
}


#: The turbulence presets: the structure parameters of the temperature (C_T², K² m^-2/3)
#: and of the wind (C_v², m^4/3 s^-2) near the ground, indicative values.
TURBULENCE_PRESETS: dict[str, dict] = {
    # Overcast, a light wind: the air hardly stirs.
    "weak": {"temperature_structure": 0.001, "wind_structure": 0.03},
    # A breeze and some sun, the usual day.
    "moderate": {"temperature_structure": 0.008, "wind_structure": 0.12},
    # A strong wind or a hot sun: gusty air.
    "strong": {"temperature_structure": 0.08, "wind_structure": 0.5},
}


def _check_table_rows(table) -> None:
    heights = [row[0] for row in table]
    if len(heights) < 2 or heights[0] < 0.0 or np.any(np.diff(heights) <= 0.0):
        raise ValueError("an atmosphere table has two rows or more, by height from the ground up")
    if any(row[2] < 0.0 for row in table):
        raise ValueError("an atmosphere table's wind speeds are not negative")


def _check_preset(preset: str) -> None:
    if preset not in ATMOSPHERE_PRESETS:
        close = difflib.get_close_matches(str(preset), list(ATMOSPHERE_PRESETS), n=1)
        hint = f"; did you mean {close[0]}?" if close else ""
        raise ValueError(
            f"no atmosphere preset named {preset!r}{hint} (the presets are "
            f"{', '.join(ATMOSPHERE_PRESETS)})"
        )


class ZoneWind(_Model):
    """The wind over a weather zone: what it gives replaces the atmosphere's wind, and
    what it leaves out (None) stays the atmosphere's."""

    speed_m_s: float | None = Field(
        default=None, ge=0.0, le=40.0, description="speed at height_m (m/s); None: the atmosphere's"
    )
    direction_deg: float | None = Field(
        default=None,
        description=(
            "the direction it blows towards, in degrees counterclockwise from +x seen "
            "from above; None: the atmosphere's"
        ),
    )
    height_m: PositiveFloat | None = Field(
        default=None, description="the height the speed is at (m); None: the atmosphere's"
    )
    profile: Literal["log", "linear", "constant"] | None = Field(
        default=None, description="log, linear or constant; None: the atmosphere's"
    )


class _WeatherOverride(_Model):
    """A weather given over the atmosphere's: what it gives replaces the atmosphere's,
    what it leaves out stays. A ``preset`` gives that weather whole, its wind blowing
    the atmosphere's way unless said otherwise; without one, a wind given keeps the
    atmosphere's direction, height and profile where it leaves them out. Giving the
    temperature's gradient or log term drops the atmosphere's table, and giving a table
    drops them."""

    #: What it is called in error messages.
    _what: ClassVar[str] = "weather"

    name: str | None = Field(default=None, description="None: numbered by its place")
    preset: str | None = Field(
        default=None,
        description="a weather of its own to start from: " + ", ".join(ATMOSPHERE_PRESETS),
    )
    wind: ZoneWind | None = Field(
        default=None,
        description=(
            "the wind, what it gives replacing the atmosphere's; None: the atmosphere's "
            "(none with a preset)"
        ),
    )
    temperature_gradient_k_m: float | None = Field(
        default=None,
        ge=-0.2,
        le=0.2,
        description=(
            "how the temperature changes per metre of height (K/m); None: the atmosphere's"
        ),
    )
    temperature_log_k: float | None = Field(
        default=None,
        ge=-5.0,
        le=5.0,
        description=(
            "the logarithmic temperature coefficient (K): the temperature changes by this "
            "value times ln(1 + z / roughness_m) on top of the linear gradient; None: the "
            "atmosphere's"
        ),
    )
    roughness_m: PositiveFloat | None = Field(
        default=None,
        le=2.0,
        description="the ground's roughness length (m); None: the atmosphere's",
    )
    table: list[tuple[float, float, float]] | None = Field(
        default=None,
        description=(
            "a measured profile in place of the formulas: [height above the ground (m), "
            "temperature (°C), wind speed (m/s)] rows, by height"
        ),
    )
    temperature_c: float | None = Field(
        default=None,
        ge=-20.0,
        le=50.0,
        description="the temperature at the ground (°C); None: the scene's air's",
    )

    @model_validator(mode="after")
    def _check(self) -> _WeatherOverride:
        if self.preset is not None:
            _check_preset(self.preset)
        if self.table is not None:
            _check_table_rows(self.table)
            if self.temperature_gradient_k_m is not None or self.temperature_log_k is not None:
                raise ValueError(
                    f"give a {self._what} a table or the temperature's gradient and log "
                    "terms, not both"
                )
        return self


class WeatherZone(_WeatherOverride):
    """A part of the scene over which the weather differs: the wind slowed in the lee of
    buildings or over a wood, a sea breeze over the water, an inversion over a lake. A
    polygon on the ground, in the geometry's units; where zones overlap the first wins,
    and outside every zone the atmosphere's own weather holds. Its weather is given
    over the atmosphere's (see :class:`_WeatherOverride`); the eddies are the
    atmosphere's."""

    _what: ClassVar[str] = "weather zone"

    name: str | None = Field(default=None, description="None: weather_1, weather_2...")
    polygon: list[tuple[float, float]] = Field(
        min_length=3, description="(x, y) corners of the zone, in order"
    )


class Turbulence(_Model):
    """The eddies of the wind and of the temperature, which make sound outdoors flicker:
    the paths of one sound that take different ways stop adding in step (the ground dip
    fills in), and sound is scattered into shadow zones. Their strength is given by the
    structure parameters of the temperature and of the wind, C_T² and C_v², with a von
    Kármán spectrum whose largest eddies are ``outer_scale_m`` across."""

    preset: str | None = Field(
        default=None,
        description="a strength to start from: " + ", ".join(TURBULENCE_PRESETS),
    )
    temperature_structure: float = Field(
        default=0.0,
        ge=0.0,
        le=10.0,
        description=(
            "the temperature's structure parameter C_T² (K² m^-2/3): about 0.001 to 1 near "
            "the ground"
        ),
    )
    wind_structure: float = Field(
        default=0.0,
        ge=0.0,
        le=10.0,
        description=(
            "the wind's structure parameter C_v² (m^4/3 s^-2): about 0.01 to 1 near the ground"
        ),
    )
    outer_scale_m: PositiveFloat = Field(
        default=10.0,
        le=1000.0,
        description="the size of the largest eddies (m): some metres near the ground",
    )
    height_m: PositiveFloat | None = Field(
        default=None,
        le=100.0,
        description=(
            "the height (m) the structure parameters hold at, from which the eddies "
            "weaken with height as (z / height_m)^-falloff, taken no nearer the ground "
            "than outer_scale_m; None: the same at every height"
        ),
    )
    falloff: float = Field(
        default=2.0 / 3.0,
        ge=0.0,
        le=2.0,
        description=(
            "how fast the eddies weaken with height, the power of z / height_m they fall "
            "by: 2/3 in a neutral or stable surface layer, up to 4/3 in strong sunshine"
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _from_preset(cls, data):
        if isinstance(data, str):
            data = {"preset": data}
        if isinstance(data, dict) and data.get("preset") is not None:
            preset = data["preset"]
            if preset not in TURBULENCE_PRESETS:
                close = difflib.get_close_matches(str(preset), list(TURBULENCE_PRESETS), n=1)
                hint = f"; did you mean {close[0]}?" if close else ""
                raise ValueError(
                    f"no turbulence preset named {preset!r}{hint} (the presets are "
                    f"{', '.join(TURBULENCE_PRESETS)})"
                )
            data = {**TURBULENCE_PRESETS[preset], **data}
        return data

    @property
    def calm(self) -> bool:
        """Whether there are no eddies at all."""
        return self.temperature_structure == 0.0 and self.wind_structure == 0.0


class WeatherClass(_WeatherOverride):
    """A weather that holds for a share of the time, for the levels over a long term
    (:class:`LongTerm`): downwind, upwind, a clear night's inversion... Its weather is
    given over the scene's atmosphere's (see :class:`_WeatherOverride`), the eddies
    too, and the scene's weather zones hold in every class."""

    _what: ClassVar[str] = "weather class"

    name: str | None = Field(default=None, description="None: class_1, class_2...")
    share: float | dict[str, float] = Field(
        description=(
            "the share of the time this weather holds (0 to 1): one share for every "
            "period, or one per period by name; over the classes the shares of each "
            "period add up to 1"
        )
    )
    turbulence: Turbulence | None = Field(
        default=None, description="the eddies in this weather; None: the atmosphere's"
    )

    @field_validator("share")
    @classmethod
    def _check_share(cls, share):
        values = share.values() if isinstance(share, dict) else [share]
        if any(not 0.0 <= v <= 1.0 for v in values):
            raise ValueError("a weather class's share of the time is between 0 and 1")
        return share


class Period(_Model):
    """A part of the day the rating level over a long term is taken over: its hours and
    the penalty added to its level in the rating (5 dB in the evening and 10 dB at night
    for L_den)."""

    name: str = Field(min_length=1)
    hours: PositiveFloat = Field(le=24.0, description="how many hours a day it lasts")
    penalty_db: float = Field(
        default=0.0, ge=0.0, le=20.0, description="added to its level in the rating"
    )


DEFAULT_PERIODS: tuple[dict, ...] = (
    {"name": "day", "hours": 12.0},
    {"name": "evening", "hours": 4.0, "penalty_db": 5.0},
    {"name": "night", "hours": 8.0, "penalty_db": 10.0},
)


class LongTerm(_Model):
    """The levels over a long term, outdoors: the weather changes from day to day, and
    the level over a year is the energy mean of the levels in each weather, weighted by
    the share of the time it holds (ISO 1996-2, CNOSSOS-EU, Nord2000). The scene is run
    once in each weather class, and the results give the level in each class, in each
    period of the day (the classes' levels, each by its share in that period) and the
    rating level over the day (the periods' levels, each by its hours, with its penalty:
    L_den with the default periods)."""

    periods: list[Period] | None = Field(
        default=None,
        min_length=1,
        description=(
            "the parts of the day; None: day 12 h, evening 4 h +5 dB, night 8 h +10 dB (L_den)"
        ),
    )
    classes: list[WeatherClass] = Field(
        min_length=1, description="the weathers, each with its share of the time"
    )

    @model_validator(mode="after")
    def _check(self) -> LongTerm:
        names = self.period_names()
        twice = sorted({n for n in names if names.count(n) > 1})
        if twice:
            raise ValueError(f"long_term.periods names {twice[0]!r} twice")
        classes = self.class_names()
        twice = sorted({n for n in classes if classes.count(n) > 1})
        if twice:
            raise ValueError(f"long_term.classes names {twice[0]!r} twice")
        for name, given in zip(classes, self.classes, strict=True):
            if isinstance(given.share, dict):
                unknown = sorted(set(given.share) - set(names))
                if unknown:
                    raise ValueError(
                        f"weather class {name!r} gives a share for {unknown[0]!r}, which is "
                        f"no period (they are: {', '.join(names)})"
                    )
        shares = self.shares()
        for k, period in enumerate(names):
            total = float(shares[:, k].sum())
            if abs(total - 1.0) > 1e-3:
                raise ValueError(
                    f"the weather classes' shares of the {period} add up to {total:g}, not 1"
                )
        return self

    def class_names(self) -> list[str]:
        """The classes' names, ``class_<n>`` for those without one."""
        return [c.name or f"class_{k + 1}" for k, c in enumerate(self.classes)]

    def period_list(self) -> list[Period]:
        """The periods of the day, L_den's when none are given."""
        if self.periods is not None:
            return list(self.periods)
        return [Period(**p) for p in DEFAULT_PERIODS]

    def period_names(self) -> list[str]:
        return [p.name for p in self.period_list()]

    def shares(self) -> np.ndarray:
        """(classes, periods) the share of each period's time each class holds; a class
        that gives no share for a period, in a mapping, holds none of it."""
        periods = self.period_list()
        out = np.zeros((len(self.classes), len(periods)))
        for row, given in enumerate(self.classes):
            for col, period in enumerate(periods):
                share = given.share
                out[row, col] = share.get(period.name, 0.0) if isinstance(share, dict) else share
        return out

    def hours(self) -> np.ndarray:
        """(periods,) how many hours a day each period lasts."""
        return np.array([p.hours for p in self.period_list()], dtype=float)

    def penalties(self) -> np.ndarray:
        """(periods,) the penalty added to each period's level in the rating (dB)."""
        return np.array([p.penalty_db for p in self.period_list()], dtype=float)


class Atmosphere(_Model):
    """How the speed of sound changes with height outdoors, which bends sound: the
    temperature (warmer air carries sound faster) and the wind (sound goes faster with
    it). Both vary with height only. The scene's air temperature is the temperature at
    the ground. Heights are in metres above the ground. Eddies of both (``turbulence``)
    make the sound flicker."""

    preset: str | None = Field(
        default=None,
        description="a weather to start from: " + ", ".join(ATMOSPHERE_PRESETS),
    )
    wind: Wind | None = Field(default=None, description="None: no wind")
    temperature_gradient_k_m: float = Field(
        default=0.0,
        ge=-0.2,
        le=0.2,
        description="how the temperature changes per metre of height (K/m)",
    )
    temperature_log_k: float = Field(
        default=0.0,
        ge=-5.0,
        le=5.0,
        description=(
            "the logarithmic temperature coefficient (K): the temperature changes by this "
            "value times ln(1 + z / roughness_m), fast near the ground and slow higher up, "
            "on top of the linear gradient; negative on a sunny day, positive on a clear night"
        ),
    )
    roughness_m: PositiveFloat = Field(
        default=0.05,
        le=2.0,
        description=(
            "the ground's roughness length (m), for the log profiles: 0.01 to 0.1 over grass"
        ),
    )
    table: list[tuple[float, float, float]] | None = Field(
        default=None,
        description=(
            "measured profile in place of the formulas: [height above the ground (m), "
            "temperature (°C), wind speed (m/s)] rows, by height; between them linear, "
            "above the top as at the top"
        ),
    )
    turbulence: Turbulence | None = Field(
        default=None,
        description="the eddies of the wind and of the temperature; None: none",
    )
    zones: list[WeatherZone] | None = Field(
        default=None,
        description=(
            "parts of the scene with weather of their own (the wind slowed in the lee of "
            "buildings, a breeze over the water); outside them the weather above holds"
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _from_preset(cls, data):
        if isinstance(data, dict) and data.get("preset") is not None:
            preset = data["preset"]
            _check_preset(preset)
            given = dict(data)
            data = {**ATMOSPHERE_PRESETS[preset], **given}
            if isinstance(given.get("wind"), dict) and "wind" in ATMOSPHERE_PRESETS[preset]:
                data["wind"] = {**ATMOSPHERE_PRESETS[preset]["wind"], **given["wind"]}
        return data

    @model_validator(mode="after")
    def _check_table(self) -> Atmosphere:
        if self.table is None:
            return self
        # Zeros are what a written-out scene has (Scene.to_data writes every field).
        formulas = self.temperature_gradient_k_m != 0.0 or self.temperature_log_k != 0.0
        if self.preset is None and formulas:
            raise ValueError(
                "give the atmosphere a table or the temperature's gradient and log terms, not both"
            )
        _check_table_rows(self.table)
        return self

    def zone_names(self) -> list[str]:
        """The weather zones' names, ``weather_<n>`` for those without one."""
        return [z.name or f"weather_{k + 1}" for k, z in enumerate(self.zones or [])]

    def weathers(self) -> list[Atmosphere]:
        """The atmosphere's own weather (first) and each zone's, as an atmosphere each,
        without zones or eddies: a zone's preset gives it that weather whole, and its
        other fields replace the atmosphere's (see :class:`WeatherZone`)."""
        own = self.model_copy(update={"zones": None, "turbulence": None})
        return [own, *(self._resolved(zone) for zone in self.zones or [])]

    def under(self, given: WeatherClass) -> Atmosphere:
        """This atmosphere in a weather class: the class's weather over its own (see
        :class:`_WeatherOverride`), the class's eddies or its own, and its zones."""
        values = self._values(given)
        values["turbulence"] = given.turbulence if given.turbulence is not None else self.turbulence
        values["zones"] = self.zones
        return Atmosphere(**values)

    def _resolved(self, zone: _WeatherOverride) -> Atmosphere:
        return Atmosphere(**self._values(zone))

    def _values(self, zone: _WeatherOverride) -> dict:
        """The fields of this atmosphere's weather with ``zone``'s given over it."""
        base = None if self.wind is None else self.wind.model_dump()
        if zone.preset is not None:
            values: dict = {
                "preset": zone.preset,
                "wind": None,
                "temperature_gradient_k_m": 0.0,
                "temperature_log_k": 0.0,
                "table": None,
                **{
                    k: (dict(v) if isinstance(v, dict) else v)
                    for k, v in ATMOSPHERE_PRESETS[zone.preset].items()
                },
            }
            if isinstance(values["wind"], dict) and base is not None:
                # The preset's wind blows the atmosphere's way, at its height.
                values["wind"] = {**base, **values["wind"]}
        else:
            values = {
                "wind": base,
                "temperature_gradient_k_m": self.temperature_gradient_k_m,
                "temperature_log_k": self.temperature_log_k,
                "table": self.table,
            }
        values["roughness_m"] = self.roughness_m
        if zone.wind is not None:
            given = {k: v for k, v in zone.wind.model_dump().items() if v is not None}
            start = values["wind"] if isinstance(values["wind"], dict) else base or {}
            values["wind"] = {**start, **given}
        for name in ("temperature_gradient_k_m", "temperature_log_k", "roughness_m"):
            if getattr(zone, name) is not None:
                values[name] = getattr(zone, name)
        if zone.table is not None:
            values["table"] = zone.table
        elif zone.temperature_gradient_k_m is not None or zone.temperature_log_k is not None:
            values["table"] = None
        if values["table"] is not None:
            values["temperature_gradient_k_m"] = values["temperature_log_k"] = 0.0
        return values

    def ground_temperatures(self, ground_c: float) -> list[float]:
        """The temperature at the ground (°C) under the atmosphere's own weather
        (``ground_c``, the scene's) and in each zone, in :meth:`weathers` order."""
        zones = self.zones or []
        return [
            ground_c,
            *(ground_c if z.temperature_c is None else z.temperature_c for z in zones),
        ]

    def to_wind(self) -> np.ndarray:
        """(2,) the unit vector the wind blows along."""
        angle = math.radians(self.wind.direction_deg if self.wind is not None else 0.0)
        return np.array([math.cos(angle), math.sin(angle)])

    def temperature(self, z, ground_c: float) -> np.ndarray:
        """The temperature (°C) at heights ``z`` (m) above the ground, the ground's
        being ``ground_c`` (a table gives its own)."""
        z = np.maximum(np.asarray(z, dtype=float), 0.0)
        if self.table is not None:
            rows = np.asarray(self.table, dtype=float)
            return np.interp(z, rows[:, 0], rows[:, 1])
        return (
            ground_c
            + self.temperature_gradient_k_m * z
            + self.temperature_log_k * np.log1p(z / self.roughness_m)
        )

    def wind_speed(self, z) -> np.ndarray:
        """The wind's speed (m/s) at heights ``z`` (m) above the ground."""
        z = np.maximum(np.asarray(z, dtype=float), 0.0)
        if self.table is not None:
            rows = np.asarray(self.table, dtype=float)
            return np.interp(z, rows[:, 0], rows[:, 2])
        wind = self.wind
        if wind is None or wind.speed_m_s == 0.0:
            return np.zeros_like(z)
        if wind.profile == "constant":
            return np.full_like(z, wind.speed_m_s)
        if wind.profile == "linear":
            return wind.speed_m_s * z / wind.height_m
        return (
            wind.speed_m_s
            * np.log1p(z / self.roughness_m)
            / math.log1p(wind.height_m / self.roughness_m)
        )

    def sound_speed(self, z, ground_c: float, towards=None) -> np.ndarray:
        """The speed of sound (m/s) at heights ``z`` (m) above the ground: in still air,
        or the effective speed along the horizontal direction ``towards`` (2,), the
        wind's component along it added."""
        z = np.asarray(z, dtype=float)
        speed = SOUND_SPEED_0C * np.sqrt(1.0 + self.temperature(z, ground_c) / 273.15)
        if towards is not None:
            along = float(np.dot(self.to_wind(), towards))
            speed = speed + along * self.wind_speed(z)
        return speed

    @property
    def still(self) -> bool:
        """Whether sound goes in straight lines: no wind and one temperature, over the
        whole scene (the zones too)."""
        if self.zones:
            return all(w.still for w in self.weathers())
        if self.table is not None:
            rows = np.asarray(self.table, dtype=float)
            return bool(np.all(rows[:, 1] == rows[0, 1]) and np.all(rows[:, 2] == 0.0))
        calm = self.wind is None or self.wind.speed_m_s == 0.0
        return calm and self.temperature_gradient_k_m == 0.0 and self.temperature_log_k == 0.0


#: The highest ``simulation.early.coherent_max_band_hz`` in a room, and the default
#: outdoors.
INDOOR_COHERENT_MAX_BAND_HZ = 500
OUTDOOR_COHERENT_MAX_BAND_HZ = 8000


class EarlyStage(_Model):
    """Early reflections: exact specular paths with delay and arrival direction, and
    the sound diffracted at the edges of the room."""

    method: Literal["ray_tracing", "image_sources"] = "ray_tracing"
    max_order: int = Field(default=3, ge=0, le=20)
    rays: int = Field(default=20_000, ge=1, description="ray tracing only")
    diffraction: Literal["none", "direct", "first_order", "second_order"] = Field(
        default="first_order",
        description=(
            "sound bending round edges (pillars, balcony fronts, screens): none, of the "
            "direct sound only, of the direct sound and first-order reflections, or also "
            "of the direct sound over two edges in turn"
        ),
    )
    diffraction_reflections: Literal["one_side", "both_sides"] = Field(
        default="one_side",
        description=(
            "with first_order or second_order diffraction, where a path over one edge may "
            "reflect: on one side of the edge, before it or after it (off the ground on "
            "the way to a barrier, or off a façade behind it), or on both sides, before "
            "and after (off the ground on the way to a barrier and again behind it: the "
            "four paths over a barrier on the ground)"
        ),
    )
    parabolic_equation: Literal["narrow_angle", "wide_angle"] = Field(
        default="narrow_angle",
        description=(
            "outdoors in wind or temperature gradients, the parabolic equation that gives "
            "the sound over the open ground in the low bands and in the shadows: "
            "narrow_angle (the Green's function one, for the gradients near the ground that "
            "make the weather's shadows and focusing, with the wide-angle one's level where "
            "the reflection off the ground comes in more than 15 degrees up: in the windy "
            "preset over grass to 1 km under "
            "0.1 dB from a fast field program on average and 0.5 dB at most in an octave band "
            "from 63 to 500 Hz, down to 15 dB under the free field) or "
            "wide_angle (split-step Padé: also sound that a gradient reaching hundreds of "
            "metres up bends back at up to 40 degrees, over many kilometres; several times "
            "the work)"
        ),
    )
    barrier_frequencies: Literal[8, 16, 32] = Field(
        default=32,
        description=(
            "outdoors behind barriers and buildings in wind or temperature gradients, the "
            "frequencies an octave the parabolic equation with them inside takes at 8 kHz "
            "(at 4 kHz no more than 16, below 4 kHz always 8): fewer take less time and "
            "leave the weather's effect there further off (against 64, at 8 kHz up to 0.55 dB "
            "with 32, 6.4 dB with 16 and 14 dB with 8; docs/outdoor.md gives each)"
        ),
    )
    open_ground_frequencies: Literal[24, 8, "rays"] = Field(
        default=24,
        description=(
            "outdoors over the open ground in wind or temperature gradients, the "
            "frequencies an octave the parabolic equation takes at 1 and 2 kHz (below "
            "1 kHz always 8): 24, or 8 for less time; or rays, which leaves those bands "
            "to the rays where one reaches the listener short of half the way to the "
            "shadow's start, for less time still. Fewer leave those "
            "bands further off, and in the shadow the bands above, which deepen from "
            "them (docs/outdoor.md gives the error and the run time of each)"
        ),
    )
    rows: Literal["solver", "edges"] = Field(
        default="solver",
        description=(
            "outdoors with edge diffraction on, the sound over barriers and "
            "buildings in the vertical plane through a source and a listener, in the "
            "octave bands up to 500 Hz that add their paths in pressure: solver (one "
            "field over the whole row of them, with the ground and the roofs in it, "
            "where their tops go on far enough to both sides of the way; seconds for "
            "each source and listener) or edges (the paths over one edge or two alone). "
            "Maps and trajectories take the paths over the edges (docs/outdoor.md)"
        ),
    )
    coherent_max_band_hz: Literal[63, 125, 250, 500, 1000, 2000, 4000, 8000] | None = Field(
        default=125,
        description=(
            "the highest octave band in which the early paths add in pressure, with the "
            "phase of every reflection and of the sound bent round edges, as they do at "
            "low frequencies, rather than in energy; null for none. Above 500 Hz only "
            "outdoors, where every band is the default. The wave solver's bands take "
            "their place when it runs up to this band or higher"
        ),
    )
    # Whether the paths over edges count by their own boundaries, each in its own
    # geometry (EdgeDiffraction's and EdgeFade's ``edge_paths``): off, unless set on
    # these settings or the environment variable _EDGE_PATHS_ENV is "1" when they are
    # made. Not part of the scene: a switch while those paths are built.
    _edge_paths: bool = PrivateAttr(
        default_factory=lambda: os.environ.get(_EDGE_PATHS_ENV, "") == "1"
    )


#: The environment variable that turns EarlyStage._edge_paths on ("1") in the settings
#: made while it is set.
_EDGE_PATHS_ENV = "ACOUSTIC_SPACES_EDGE_PATHS"


class LateStage(_Model):
    """Late reverberation: stochastic energy decay per band, time slot and direction."""

    method: Literal["stochastic_ray_tracing", "statistical"] = "stochastic_ray_tracing"
    rays: int = Field(
        default=50_000,
        ge=1,
        description=(
            "stochastic ray tracing only: rays per band (vector-based scattering "
            "traces each band with rays of its own where the bands scatter differently)"
        ),
    )
    reception: Literal["diffuse_rain", "secondary_sources", "detector"] = Field(
        default="diffuse_rain",
        description=(
            "how reflected energy reaches listeners: diffuse_rain (scattered energy "
            "radiates to each visible listener, specular rays are caught by a detector "
            "sphere), secondary_sources (all reflected energy radiates, as in ODEON's late "
            "method; smoother but assumes a diffuse field) or detector (the sphere only)"
        ),
    )
    receiver_radius: float | None = Field(
        default=None,
        gt=0.0,
        description="detector sphere radius in metres; None sizes it from volume and rays",
    )
    directions: int = Field(
        default=64,
        ge=0,
        le=1024,
        description=(
            "arrival directions the late energy is sorted into, for spatial outputs "
            "(stochastic ray tracing; the statistical tail arrives evenly from all around)"
        ),
    )
    splitting: bool = Field(
        default=True,
        description=(
            "split rays that carry much more energy than usual and thin out those that "
            "carry much less (unbiased); keeps late tails smooth where few rays survive"
        ),
    )
    batches: int = Field(
        default=10,
        ge=1,
        le=100,
        description=(
            "stochastic ray tracing only: the batches the rays are traced in, each with "
            "the rays' random streams of its own (the same rays as in one, so the same "
            "result but for rounding); with 2 or more, each parameter gets a standard "
            "error from how the batches differ: how much it would change between runs "
            "with other seeds"
        ),
    )
    device: Literal["cpu", "gpu", "both", "auto"] | None = Field(
        default=None,
        description=(
            "stochastic ray tracing only: where it traces the rays: cpu, gpu (through "
            "WebGPU: Vulkan, Metal or Direct3D 12, with the gpu extra), both (the two share "
            "the rays; with a GPU, results can vary slightly from run to run) or auto (the "
            "fastest of those on this computer for the response length, as acoustic-spaces tune "
            "or a short trial found; the CPU when unsure). Not set: this computer's "
            "default, cpu unless acoustic-spaces tune made it auto. Sound through "
            "partitions and openings always runs on the CPU"
        ),
    )


class Scattering(_Model):
    """How reflections scatter, in the early and the late stage alike."""

    method: Literal["vector", "random"] = Field(
        default="vector",
        description=(
            "where a reflected ray goes: vector (the specular direction and a random "
            "Lambert direction added, weighted by the scattering coefficient, as in "
            "ODEON) or random (specularly, or with the scattering coefficient as "
            "probability in a Lambert direction; before 3.0)"
        ),
    )
    from_size: bool = Field(
        default=True,
        description=(
            "add the scattering of a surface's limited size: below a frequency set by its "
            "width and length, the angle of incidence and the distance the sound came "
            "from, less of a reflection is specular (Christensen and Rindel, 2005)"
        ),
    )
    by_band: bool = Field(
        default=True,
        description=(
            "where the bands scatter differently, trace each band with rays of its own "
            "(exact; slower), or one ray for all bands (faster): vector turns it by their "
            "mean scattering, which scatters the treble like the bass; random re-weights "
            "each band by its own scattering, which is right on average but noisy where "
            "the bands differ much"
        ),
    )


#: Why a scene's fitted walls (``simulation.wave.walls: fitted``) are refused: the scene's
#: checks and the wave solver's (:func:`acoustic_spaces.engine.wave.wave_responses`) give
#: these words.
FITTED_WALLS_STENCIL = (
    "simulation.wave.walls: fitted works on the standard (7-point) stencil only: set "
    "simulation.wave.scheme to standard or auto, or simulation.wave.walls to cell_faces"
)
FITTED_WALLS_OUTDOORS = (
    "simulation.wave.walls: fitted is not available outdoors: set simulation.wave.walls to "
    "cell_faces"
)


class WaveStage(_Model):
    """The lowest octave bands from a wave-based solver (finite differences in time on a
    cubic grid) instead of rays: room modes, and sound bending round everything."""

    enabled: bool = Field(
        default=False, description="compute the lowest octave bands with the wave solver"
    )
    max_band_hz: Literal[63, 125, 250, 500] = Field(
        default=125,
        description=(
            "the highest octave band it computes; each octave higher costs about 16 times as much"
        ),
    )
    points_per_wavelength: float = Field(
        default=8.0,
        ge=5.0,
        le=20.0,
        description=(
            "grid cells per wavelength at the top of each band's crossover; fewer make the "
            "waves there slower (at 5, 1.85 % with the isotropic stencil and 4.56 % with the "
            "standard one, along the grid's axes), and below 8 the warnings say so"
        ),
    )
    scheme: Literal["auto", "isotropic", "standard"] = Field(
        default="auto",
        description=(
            "the grid's stencil: isotropic (19 points; waves 0.67 % slow at 8 points per "
            "wavelength, alike in every direction) or standard (7 points; up to 1.7 % slow, "
            "along the axes); auto takes the isotropic one but round an open model, where "
            "only the standard one has the matched layer, or with fitted walls"
        ),
    )
    walls: Literal["cell_faces", "fitted"] = Field(
        default="cell_faces",
        description=(
            "where the grid's walls lie: cell_faces (every wall on the nearest cell faces) or "
            "fitted (where the model has them, cut through the cells; the standard 7-point "
            "stencil only, indoors, in still air; a model with cracks, T-junctions or layers "
            "thinner than a hundredth of a cell open to the air, or reaching within a cell of "
            "the matched layer, is refused)"
        ),
    )
    wind: Literal["effective", "moving"] = Field(
        default="effective",
        description=(
            "outdoors, how it takes the wind: effective (a speed of sound that the wind's "
            "component along the way from the source changes, as the rays and the parabolic "
            "equation take it) or moving (the air moves, so sound going against the wind is "
            "slower whichever way it turned, off a building too; four to five times the "
            "work over open ground, more round buildings, on the CPU)"
        ),
    )
    device: Literal["cpu", "gpu", "auto"] | None = Field(
        default=None,
        description=(
            "where it steps the grid: cpu, gpu (through WebGPU: Vulkan, Metal or Direct3D 12, "
            "with the gpu extra) or auto (a hardware GPU when wgpu finds one, else the CPU; "
            "once acoustic-spaces tune timed both, whichever is faster for the run's "
            "length). Not set: this computer's default, cpu unless acoustic-spaces tune "
            "made it auto"
        ),
    )

    @model_validator(mode="after")
    def _check_walls(self) -> WaveStage:
        if self.walls == "fitted" and self.scheme == "isotropic":
            raise ValueError(FITTED_WALLS_STENCIL)
        return self


class Performance(_Model):
    """How a run uses the computer. Neither setting changes the results, beyond a ray
    that meets two faces at exactly the same point (a shared edge) taking the other one
    with the other tree."""

    threads: int = Field(
        default=0,
        ge=0,
        description=(
            "worker threads for ray tracing and the wave solver on the CPU and for "
            "writing the responses' files, and worker processes for the draws of the "
            "materials' spread; 0 uses every core, and more than the cores run as the "
            "cores. Fewer leave the computer free for other work"
        ),
    )
    ray_tree: Literal["sah", "median"] = Field(
        default="sah",
        description=(
            "how the tree that finds the surface a ray meets is split: sah (by the surface "
            "area heuristic; several times faster in detailed models) or median (at the "
            "middle face, as before; for comparison)"
        ),
    )


LAYOUT_NAMES = ("stereo", "5.0", "7.0", "5.0.4", "7.0.4", "5.1", "7.1", "5.1.4", "7.1.4")


class Speaker(_Model):
    name: str
    azimuth: float = Field(description="degrees, positive to the left")
    elevation: float = Field(default=0.0, ge=-90.0, le=90.0, description="degrees, positive up")
    lfe: bool = Field(default=False, description="a low-frequency effects channel (silent)")


class Output(_Model):
    """A format every response is rendered in: ``mono``, ``binaural``, ``ambisonics``
    (AmbiX) or ``loudspeakers``. A bare name stands for the format with its defaults."""

    format: Literal["mono", "binaural", "ambisonics", "loudspeakers"]
    order: int = Field(default=1, ge=0, le=7, description="ambisonics: the order")
    hrtf: Path | None = Field(
        default=None, description="binaural: a SOFA file; None uses a spherical head model"
    )
    layout: str | None = Field(
        default=None, description=f"loudspeakers: one of {', '.join(LAYOUT_NAMES)}"
    )
    speakers: list[Speaker] | None = Field(
        default=None, description="loudspeakers: a layout of your own, in channel order"
    )

    @model_validator(mode="before")
    @classmethod
    def _shorthand(cls, value):
        if isinstance(value, str):
            return {"format": value}
        if isinstance(value, dict) and isinstance(value.get("layout"), int | float):
            # YAML reads `layout: 5.0` as a number.
            return {**value, "layout": f"{float(value['layout']):.1f}"}
        return value

    @field_validator("hrtf")
    @classmethod
    def _resolve_hrtf(cls, value: Path | None, info: ValidationInfo) -> Path | None:
        return None if value is None else _resolve_path(value, info)

    @model_validator(mode="after")
    def _check_format(self) -> Output:
        if self.format == "loudspeakers":
            if (self.layout is None) == (self.speakers is None):
                raise ValueError("loudspeakers need either a layout or a list of speakers")
            if self.layout is not None and self.layout not in LAYOUT_NAMES:
                raise ValueError(
                    f"unknown layout {self.layout!r}; use one of {', '.join(LAYOUT_NAMES)}"
                )
            if self.speakers is not None and len(self.speakers) < 2:
                raise ValueError("a loudspeaker layout needs at least two speakers")
        elif self.layout is not None or self.speakers is not None:
            raise ValueError("layout and speakers are for the loudspeakers format")
        if self.hrtf is not None and self.format != "binaural":
            raise ValueError("hrtf is for the binaural format")
        return self


#: What a built-in material of unknown source takes as its absorption's uncertainty
#: when it gives none (:func:`acoustic_spaces.engine.uncertainty.uncertainty_of`).
PresetUncertainty = Literal["tolerance", "iso_12999_2", "none"]


#: The draws a spread takes unless the scene or the command line says otherwise.
SPREAD_DRAWS = 400
#: The probability of a spread's one-sided bounds unless the scene or the command line
#: says otherwise.
ONE_SIDED = 0.95


class Uncertainty(_Model):
    """The spread of the results from the materials' uncertain absorption."""

    presets: PresetUncertainty = Field(
        default="tolerance",
        description=(
            "for built-in materials (preset, of unknown source) without an uncertainty of "
            "their own: tolerance, plus or minus 0.1 in every band; iso_12999_2, twice the "
            "reproducibility ISO 12999-2 gives for ISO 354's measurement; none, no spread "
            "from them"
        ),
    )
    draws: int | Literal["adaptive"] = Field(
        default=SPREAD_DRAWS,
        description=(
            "the draws of the spread: a number (2 or more; 0, no spread), or adaptive, as "
            "many as GUM Supplement 1's adaptive procedure (JCGM 101:2008, 7.9) takes until "
            "the results are stable"
        ),
    )

    one_sided: float = Field(
        default=ONE_SIDED,
        gt=0.5,
        lt=1.0,
        description=(
            "the probability of the spread's one-sided bounds, between 0.5 and 1 (0.95; "
            "0.9, say, for bounds less far out): the value each result is at least, and "
            "the one it is at most, with that probability"
        ),
    )

    @field_validator("draws")
    @classmethod
    def _draws_or_none(cls, value: int | str) -> int | str:
        if isinstance(value, int) and (value < 0 or value == 1):
            raise ValueError("0 (no spread), 2 or more, or adaptive")
        return value


class Simulation(_Model):
    bands: Resolution = Field(
        default="octave",
        description=(
            "the bands it runs in: octave (8, 63 Hz to 8 kHz) or third_octave (24, 50 Hz "
            "to 10 kHz; with rays per band, about three times the work). Room parameters "
            "are given in octave bands either way"
        ),
    )
    early: EarlyStage = Field(default_factory=EarlyStage)
    late: LateStage = Field(default_factory=LateStage)
    scattering: Scattering = Field(default_factory=Scattering)
    wave: WaveStage = Field(default_factory=WaveStage)
    performance: Performance = Field(default_factory=Performance)
    uncertainty: Uncertainty = Field(default_factory=Uncertainty)
    transition_ms: float | None = Field(
        default=None,
        gt=0.0,
        description=(
            "early paths end this long after the direct sound; None hands over by "
            "reflection order (stochastic) or at the mixing time sqrt(V) ms, V the volume "
            "of the listener's room (statistical)"
        ),
    )
    ir_length_s: float = Field(default=2.0, gt=0.0)
    sample_rate: int = Field(default=48_000, ge=8_000, le=192_000)
    seed: int | None = Field(default=None, ge=0, description="random seed, for reproducible runs")
    insertion_loss_of: list[str] | None = Field(
        default=None,
        min_length=1,
        description=(
            "outdoors: buildings, barriers or vegetation, by name, whose insertion loss the "
            "simulate and map commands give: the scene is also run without them, and the "
            "level without them less the level with them is the insertion loss"
        ),
    )


class Coverage(_Model):
    """A coverage map: room parameters on a grid over the audience area (see
    :mod:`acoustic_spaces.engine.coverage`)."""

    surfaces: list[str] | None = Field(
        default=None,
        description=(
            "surfaces the map lies over; None takes those named with 'audience', else 'floor'"
        ),
    )
    height: float = Field(default=1.2, gt=0.0, description="listening height above them (m)")
    spacing: float = Field(default=1.0, gt=0.0, description="distance between map points (m)")
    rays: int | None = Field(
        default=None, ge=1, description="rays per source and band; None uses simulation.late.rays"
    )
    noise_db: list[float] | float | None = Field(
        default=None,
        description="background noise for the STI (dB SPL, one value or one per octave band)",
    )
    spread: bool = Field(
        default=False,
        description=(
            "also the map's uncertainty from the materials' absorption uncertainty: the "
            "map is traced twice more for each material that has one, so with M of them "
            "it takes 2 M + 1 times as long"
        ),
    )

    @field_validator("noise_db")
    @classmethod
    def _noise_per_band(cls, value):
        if isinstance(value, list):
            return _per_band("noise_db", value)
        return value


#: The atmospheres a demo of a scene is heard in (:class:`TourStop`): the scene's own,
#: or still air, the scene without its atmosphere.
ATMOSPHERES = ("scene", "still")


class TourStop(_Model):
    """A stop of the tour a demo of the scene plays (``tour``): a listener heard for a
    while as the recording runs on, in the scene's own weather or in still air, in one
    of its pieces for a recording of several."""

    listener: str = Field(description="the listener heard")
    piece: str | None = Field(
        default=None,
        description="for a recording of several pieces (a symphony's movements), the "
        "piece the stop is heard in (I, IV); None: every piece",
    )
    atmosphere: Literal["scene", "still"] = Field(
        default="scene",
        description="the scene's own, or still air: the scene without its atmosphere "
        "(outdoors, where wind or temperature bend the sound)",
    )
    phrases: PositiveFloat | None = Field(
        default=None,
        description="how long, in phrases of 8 bars of the recording's tempo",
    )
    seconds: PositiveFloat | None = Field(default=None, description="how long, s")
    to_end: bool = Field(default=False, description="whether it lasts to the recording's end")

    @model_validator(mode="after")
    def _one_length(self) -> TourStop:
        given = [k for k in ("phrases", "seconds") if getattr(self, k) is not None]
        if self.to_end:
            given.append("to_end")
        if len(given) > 1:
            raise ValueError(
                f"a stop gives one length (phrases, seconds or to_end), not {' and '.join(given)}"
            )
        return self


class Scene(_Model):
    name: str = "untitled"
    geometry: Geometry
    materials: dict[str, Material] = Field(min_length=1)
    assignments: dict[str, str] = Field(
        default_factory=dict, description="geometry group, material or layer name -> material"
    )
    default_material: str | None = Field(
        default=None, description="material for surfaces that no assignment matches"
    )
    recording: Path | str | None = Field(
        default=None,
        description=(
            "what the sources with a channel and no signal of their own play in a demo of "
            "the scene (acoustic-spaces demo), each its channel: a recording file, stereo "
            "or mono (WAV, or anything ffmpeg decodes), or the name of a free one, "
            "downloaded the first time a demo plays it (acoustic_spaces.recordings: "
            + ", ".join(RECORDING_NAMES)
            + ")"
        ),
    )
    sources: list[Source] = Field(min_length=1)
    listeners: list[Listener] = Field(min_length=1)
    air: Air = Field(default_factory=Air)
    atmosphere: Atmosphere | None = Field(
        default=None,
        description="outdoors: wind and temperature changing with height, which bend sound",
    )
    simulation: Simulation = Field(default_factory=Simulation)
    outputs: list[Output] = Field(
        default_factory=lambda: [Output(format="mono")],
        description="formats to write every response in (simulate command)",
    )
    coverage: Coverage | None = Field(
        default=None, description="coverage map settings (map command); None uses the defaults"
    )
    long_term: LongTerm | None = Field(
        default=None,
        description=(
            "outdoors: the weather classes and the periods of the day the levels over a "
            "long term are rated over (L_den); the scene is run once in each class"
        ),
    )
    tour: list[TourStop] | None = Field(
        default=None,
        description=(
            "the stops a demo of the scene plays in turn as its recording runs on, where "
            "nothing moves: each a listener, for a number of phrases, seconds or to the "
            "end, in the scene's weather or in still air (default: every listener in use "
            "in turn)"
        ),
    )
    tours: dict[str, list[TourStop]] | None = Field(
        default=None,
        description=(
            "the tour a demo of the scene plays with a recording named, in place of tour: "
            "by the name of a free recording, or of a file of yours without its suffix "
            "(a song whose phrases fit other stops than the scene's tour)"
        ),
    )

    @field_validator("recording", mode="before")
    @classmethod
    def _resolve_recording(cls, value, info: ValidationInfo):
        """A free recording's name as it is; a file resolved against the scene's folder.
        A file need not be there yet (it may be copied in later), unless its name has
        no suffix, as a free recording's has: then it is a free name mistyped."""
        if value is None or (isinstance(value, str) and value in RECORDING_NAMES):
            return value
        if isinstance(value, str) and value in RECORDING_ALIASES:
            return RECORDING_ALIASES[value]  # its name before 4.4.0
        if isinstance(value, str) and not value.strip():
            raise ValueError(f"a recording file, or one of {', '.join(RECORDING_NAMES)}")
        if not isinstance(value, (str, Path)):
            raise ValueError(f"a recording file, or one of {', '.join(RECORDING_NAMES)}")
        path = _resolve_path(Path(value), info)
        if not path.suffix and not path.is_file():
            close = difflib.get_close_matches(str(value).lower(), RECORDING_NAMES, n=1)
            hint = f"; did you mean {close[0]}?" if close else ""
            raise ValueError(
                f"{str(value)!r} is no free recording, nor a file there ({path}): a "
                f"recording file, or one of {', '.join(RECORDING_NAMES)}{hint}"
            )
        return path

    @property
    def recording_file(self) -> Path | None:
        """The scene's recording when it is a file of its own (not a free one), or None."""
        return self.recording if isinstance(self.recording, Path) else None

    @model_validator(mode="after")
    def _check_references(self) -> Scene:
        if self._default_sky() and SKY not in self.materials:
            self.materials[SKY] = sky_material()
        early = self.simulation.early
        if self.geometry.ground is not None:
            # Over the ground the direct sound and its reflection interfere in every
            # band (the ground dip), and the paths are few.
            if "coherent_max_band_hz" not in early.model_fields_set:
                early.coherent_max_band_hz = OUTDOOR_COHERENT_MAX_BAND_HZ
            if (
                self.geometry.ground.terrain is not None
                and self.atmosphere is not None
                and not self.atmosphere.still
            ):
                raise ValueError(
                    "wind and temperature profiles over a terrain are not modelled yet: the "
                    "bent paths, the parabolic equation and the wave solver's weather take "
                    "the ground as flat; leave the atmosphere out (or keep only its "
                    "turbulence) with a terrain"
                )
        elif self.atmosphere is not None:
            raise ValueError(
                "atmosphere is for outdoor scenes (geometry.ground): in a room the air is "
                "one temperature and still"
            )
        elif (early.coherent_max_band_hz or 0) > INDOOR_COHERENT_MAX_BAND_HZ:
            raise ValueError(
                f"simulation.early.coherent_max_band_hz goes up to "
                f"{INDOOR_COHERENT_MAX_BAND_HZ} Hz in a room, whose early paths are many; "
                "higher bands are for outdoor scenes"
            )
        referenced = set(self.assignments.values())
        if self.default_material is not None:
            referenced.add(self.default_material)
        unknown = sorted(referenced - set(self.materials))
        if unknown:
            raise ValueError(f"assignments reference unknown materials: {', '.join(unknown)}")
        names = [s.name for s in self.sources] + [listener.name for listener in self.listeners]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ValueError(f"source and listener names must be unique: {', '.join(duplicates)}")
        if self.long_term is not None and self.geometry.ground is None:
            raise ValueError("long_term is for outdoor scenes (geometry.ground)")
        tours = [("tour", self.tour or [])] + [
            (f"tours: {name}", stops) for name, stops in (self.tours or {}).items()
        ]
        for where, stops in tours:
            for stop in stops:
                if stop.listener not in {lis.name for lis in self.listeners}:
                    raise ValueError(f"{where}: no listener {stop.listener!r} in the scene")
                if stop.atmosphere == "still" and self.still:
                    raise ValueError(
                        f"{where}: {stop.listener!r} in still air, where the scene's air is "
                        "still already"
                    )
        removed = self.simulation.insertion_loss_of
        problem = None if removed is None else insertion_loss_problem(self.geometry, removed)
        if problem is not None:
            raise ValueError(problem)
        return self

    def in_its_air(self) -> Scene:
        """This scene with each source of a model in its air and the wind of its
        atmosphere at the source's height (:meth:`Source.in_air`), as it is read: itself
        where they have them already, for a scene changed after it was read."""
        sources = [source.in_air(self.air, self.atmosphere) for source in self.sources]
        if all(a is b for a, b in zip(sources, self.sources, strict=True)):
            return self
        return self.model_copy(update={"sources": sources})

    @model_validator(mode="after")
    def _model_powers(self) -> Scene:
        """Each source with a model gets its sound power in the scene's air, and the
        wind of the scene's own atmosphere at its height."""
        for source in self.sources:
            if source.model is None:
                continue
            wind = wind_at(self.atmosphere, float(source.position[2]))
            air = (self.air.temperature_c, self.air.pressure_kpa, wind, self.air.humidity_percent)
            if (source._air_c, source._air_kpa, source._wind, source._air_rh) != air:
                source._air_c, source._air_kpa, source._wind, source._air_rh = air
                if getattr(source.model, "flies", False) and source.trajectory is not None:
                    source._fly()
                source.__dict__["level_db"] = source.model_level_db()
        return self

    @model_validator(mode="wrap")
    @classmethod
    def _in_its_air(cls, data, handler):
        """Its sources validated in its air and atmosphere (``_SCENE_AIR``), so that a
        source's model finds its sound power in them at once, not first in the
        default's: a helicopter's takes some seconds."""
        scene_air = None
        if isinstance(data, dict) and any(
            isinstance(s, dict) and s.get("model") for s in data.get("sources") or []
        ):
            try:
                air = Air.model_validate(data.get("air") or {})
                given = data.get("atmosphere")
                atmosphere = None if given is None else Atmosphere.model_validate(given)
                scene_air = (air, atmosphere)
            except (ValueError, TypeError):
                scene_air = None  # the scene's own validation says what is wrong
        token = _SCENE_AIR.set(scene_air)
        try:
            return handler(data)
        finally:
            _SCENE_AIR.reset(token)

    @model_validator(mode="after")
    def _check_fitted_walls(self) -> Scene:
        if self.simulation.wave.walls == "fitted" and self.geometry.ground is not None:
            raise ValueError(FITTED_WALLS_OUTDOORS)
        return self

    def level_inputs(
        self, source: str
    ) -> tuple[np.ndarray | float, list[float] | float | None, Literal["male", "female"]]:
        """(sound power, noise, talker) that the levels and the speech results of the
        source named ``source`` are found with at a listener: its sound power per octave
        band (dB re 1 pW, :meth:`Source.power_db`) and its talker, 94 dB in all and a
        male talker for a source the scene does not have; and the background noise of
        ``coverage`` (dB SPL, in all bands or per octave band), None without."""
        noise = None if self.coverage is None else self.coverage.noise_db
        for own in self.sources:
            if own.name == source:
                return own.power_db("octave"), noise, own.talker
        return 94.0, noise, "male"

    @property
    def still(self) -> bool:
        """Whether sound goes in straight lines in every run of the scene: in its own
        weather (:attr:`Atmosphere.still`, the zones too) and in each weather class of
        ``long_term`` (:meth:`Atmosphere.under`)."""
        own = self.atmosphere or Atmosphere()
        classes = [] if self.long_term is None else self.long_term.classes
        return own.still and all(own.under(given).still for given in classes)

    def under(self, given: WeatherClass) -> Scene:
        """This outdoor scene in a weather class: its atmosphere under the class's weather
        (:meth:`Atmosphere.under`), the air at the class's ground temperature when it
        gives one, and without ``long_term``."""
        data = self.to_data()
        atmosphere = self.atmosphere or Atmosphere()
        data["atmosphere"] = atmosphere.under(given).model_dump(mode="json", exclude_none=True)
        if given.temperature_c is not None:
            data.setdefault("air", {})["temperature_c"] = given.temperature_c
        data.pop("long_term", None)
        return Scene.model_validate(data)

    def without(self, names: Sequence[str]) -> Scene:
        """This outdoor scene without the buildings, barriers and vegetation of these
        names (see :meth:`Geometry.part_names`), and without ``insertion_loss_of``."""
        parts = self.geometry.part_names()
        unknown = [name for name in names if name not in parts]
        if unknown:
            raise ValueError(f"no building, barrier or vegetation is named {unknown[0]!r}")
        data = self.to_data()
        geometry = data["geometry"]
        own = len(self.geometry.buildings or [])
        for kind, kept in (
            ("buildings", self.geometry.building_names()[:own]),
            ("barriers", self.geometry.barrier_names()),
            ("vegetation", self.geometry.vegetation_names()),
        ):
            if kind not in geometry:
                continue
            geometry[kind] = [
                item for item, name in zip(geometry[kind], kept, strict=True) if name not in names
            ]
            if not geometry[kind]:
                del geometry[kind]
        from_file = [b.name for b in self.geometry.file_buildings(own) if b.name in names]
        if from_file:
            spec = geometry["buildings_file"]
            spec["without"] = [*(spec.get("without") or []), *from_file]
        data["simulation"].pop("insertion_loss_of", None)
        return Scene.model_validate(data)

    @classmethod
    def from_yaml(cls, path: str | Path) -> Scene:
        """Load a scene file; relative paths in it are resolved against its folder."""
        path = Path(path)
        with path.open(encoding="utf-8") as fh:
            try:
                data = load_yaml(fh)
            except yaml.YAMLError as exc:
                raise ValueError(f"{path.name}: not valid YAML: {exc}") from None
        return cls.model_validate(data, context={"base_dir": path.resolve().parent})

    def to_data(self) -> dict:
        """The scene as plain YAML data, dicts and lists. Settings left unset are left out,
        apart from those whose null is not their default, and so are a material's
        coefficients and source where its preset, file or other settings give them
        (:meth:`Material.to_data`)."""
        data = self.model_dump(mode="json", exclude_none=True)
        data["materials"] = {name: m.to_data() for name, m in self.materials.items()}
        if self.tour is not None:  # each stop as short as it reads
            data["tour"] = [s.model_dump(mode="json", exclude_defaults=True) for s in self.tour]
        if self.tours is not None:
            data["tours"] = {
                name: [s.model_dump(mode="json", exclude_defaults=True) for s in stops]
                for name, stops in self.tours.items()
            }
        if self.simulation.early.coherent_max_band_hz is None:
            data["simulation"]["early"]["coherent_max_band_hz"] = None
        # The open sky's material is added when the scene is read: left out, as written.
        if self._default_sky() and self.materials.get(SKY) == sky_material():
            del data["materials"][SKY]
        return data

    def _default_sky(self) -> bool:
        """Whether the sky of an outdoor scene takes the built-in open sky: the scene
        assigns the sky no material of its own."""
        return self.geometry.ground is not None and not any(
            key.casefold() == SKY for key in self.assignments
        )

    def yaml_text(self, file_name: Callable[[str], str], *, readable: bool = False) -> str:
        """The scene file's text, with each file it names written as ``file_name(file)``.
        ``readable`` writes each list of numbers or names on one line in brackets and
        letters outside ASCII as they are, as the example scenes do; the data are the
        same."""
        data = self.to_data()
        map_files(data, file_name)
        if readable:
            return yaml.dump(data, Dumper=_ReadableDumper, sort_keys=False, allow_unicode=True)
        return yaml.safe_dump(data, sort_keys=False)

    def file_text(self, folder: str | Path, *, readable: bool = False) -> str:
        """The text of the scene's file in ``folder``: paths to files under it relative
        to it, so the folder can move, others absolute (``readable`` as in
        :meth:`yaml_text`)."""
        base = Path(folder).resolve()
        return self.yaml_text(lambda file: _portable(file, base), readable=readable)

    def to_yaml(self, path: str | Path) -> None:
        """Write the scene file (:meth:`file_text` for its folder)."""
        path = Path(path)
        text = self.file_text(path.resolve().parent)
        with path.open("w", encoding="utf-8") as fh:
            fh.write(text)

    def files(self) -> list[Path]:
        """The files the scene uses, each once: its model, terrain and map of buildings,
        material tables, source directivities (with the files a coherent array names for
        its element, in the scene or in its YAML file), the sources' signals, the scene's
        recording when it is a file, and HRTFs."""
        from acoustic_spaces.directivity import directivity_files

        geometry = self.geometry
        files = [geometry.file] if geometry.file is not None else []
        if geometry.ground is not None and geometry.ground.terrain is not None:
            files += [geometry.ground.terrain.file] if geometry.ground.terrain.file else []
        if geometry.buildings_file is not None:
            files.append(geometry.buildings_file.file)
        files += [m.file for m in self.materials.values() if m.file is not None]
        for source in self.sources:
            files += directivity_files(source.directivity)
        files += [s.signal for s in self.sources if s.signal is not None]
        files += [self.recording_file] if self.recording_file is not None else []
        files += [o.hrtf for o in self.outputs if o.hrtf is not None]
        return list(dict.fromkeys(Path(f) for f in files))


def insertion_loss_problem(
    geometry: Geometry, names: Sequence[str], what: str = "simulation.insertion_loss_of"
) -> str | None:
    """What is wrong with ``names`` as what an insertion loss is given for, ``what``
    naming them in the message: None when they are buildings, barriers or vegetation of
    this outdoor scene (:meth:`Geometry.part_names`), each named once."""
    if geometry.ground is None:
        return (
            f"{what} is for outdoor scenes (geometry.ground): it names their buildings, "
            "barriers or vegetation"
        )
    parts = geometry.part_names()
    unknown = [name for name in names if name not in parts]
    if unknown:
        known = ", ".join(parts) or "none"
        return (
            f"{what} names {unknown[0]!r}, which is no building, barrier or vegetation of "
            f"the scene (they are: {known})"
        )
    twice = sorted({name for name in names if names.count(name) > 1})
    if twice:
        return f"{what} names {twice[0]!r} twice"
    return None


def directivity_entries(spec) -> list[dict]:
    """A source's directivity entry as scene data (a dict, or a pattern's name) and, for
    an inline array, its element's entry, and so on down: the entries that can name a
    file."""
    entries = []
    while isinstance(spec, dict):
        entries.append(spec)
        spec = (spec.get("array") or {}).get("element")
    return entries


def map_files(data: dict, change: Callable[[str], str]) -> None:
    """Replace each file that scene data (:meth:`Scene.to_data`) names by ``change(file)``."""
    geometry = data["geometry"]
    places = [
        (geometry, "file"),
        (geometry.get("ground", {}).get("terrain", {}), "file"),
        (geometry.get("buildings_file", {}), "file"),
    ]
    places += [(material, "file") for material in data["materials"].values()]
    for source in data["sources"]:
        # An inline array's element may have a file of its own.
        places += [(spec, "file") for spec in directivity_entries(source.get("directivity"))]
        places.append((source, "signal"))
    places += [(output, "hrtf") for output in data["outputs"]]
    if data.get("recording") not in (None, *RECORDING_NAMES, *RECORDING_ALIASES):
        places.append((data, "recording"))
    for holder, key in places:
        if key in holder:
            holder[key] = change(holder[key])


def _portable(file: str, base: Path) -> str:
    """``file`` relative to ``base`` when it lies inside it, with forward slashes."""
    try:
        return Path(file).resolve().relative_to(base).as_posix()
    except ValueError:
        return file
