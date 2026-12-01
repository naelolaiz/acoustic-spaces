"""A scene with its geometry loaded: a material on every surface, and checks.

:class:`Room` is what the simulation stages consume. It also gives the classic
statistical estimates (Sabine and Eyring reverberation times) so a model can be
sanity-checked before any ray is traced.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from acoustic_spaces import products
from acoustic_spaces.air import (
    STATED_F_OVER_P,
    energy_attenuation_per_m,
    speed_of_sound,
    stated_pressures_kpa,
)
from acoustic_spaces.directivity import (
    FAR_FIELD_HZ,
    Directivity,
    array_length,
    far_field_distance,
    load_directivity,
)
from acoustic_spaces.geometry import (
    UNIT_SCALE,
    MeshReport,
    RoomMesh,
    box_mesh,
    check_mesh,
    clean_mesh,
    distance_to_surface,
    extruded_mesh,
    load_mesh,
)
from acoustic_spaces.geometry.cells import MeshCells, cell_of
from acoustic_spaces.geometry.checks import MERGE_TOLERANCE_M, open_edges_of
from acoustic_spaces.geometry.outdoor import SKY, Layout, outdoor_mesh
from acoustic_spaces.materials.bands import Resolution, band_centres
from acoustic_spaces.scene import Scene

UNASSIGNED = -1
#: A listener closer than this (metres) to a source has no response: the direct
#: sound's level grows without bound as the distance goes to zero.
MIN_SOURCE_DISTANCE_M = 0.01
#: A source or listener closer than this (metres) to a surface is on it: neither in the
#: room nor out of it (the distance at which two corners count as one).
ON_SURFACE_M = MERGE_TOLERANCE_M
#: In a large model the distance is this many times the least length of a ray traced on
#: the CPU, where that is more (:meth:`Room.on_surface_m`).
ON_SURFACE_MARGIN = 2.0
#: The late part's detector sphere, kept clear of the surfaces, smaller than this share
#: of the smallest one sized for the room (``late.RADIUS_RANGE``) catches a hundredth of
#: the rays or fewer: a listener that close to a surface gets a noisy late part.
NEAR_SURFACE_SHARE = 0.1


def every_left_out(kind: str) -> str:
    """The problem of a scene whose every ``kind`` (source, listener) is left out with
    ``enabled: false``, for a run that takes those in use."""
    return f"every {kind} is left out (enabled: false)"


def _label_text(label: tuple[str, ...]) -> str:
    return " / ".join(label) if label else "(unnamed)"


def matching_name(label: tuple[str, ...], names: Iterable[str]) -> str | None:
    """The first of ``names`` that a surface's label holds: as it is written, or else in
    any case (``brick_rough`` names SketchUp's ``Brick_Rough``); None for none."""
    names = list(names)
    for name in label:
        if name in names:
            return name
    folded = {}
    for name in names:
        folded.setdefault(name.casefold(), name)
    for name in label:
        if name.casefold() in folded:
            return folded[name.casefold()]
    return None


def _material_for(label: tuple[str, ...], scene: Scene) -> str | None:
    """Assignments win over names that match a material directly; then the default."""
    key = matching_name(label, scene.assignments)
    if key is not None:
        return scene.assignments[key]
    return matching_name(label, scene.materials) or scene.default_material


def _lets_through(material) -> bool:
    """Whether a material lets some sound through in some band (``transmission: 0``
    lets none)."""
    through = material.transmission_coefficients()
    return through is not None and any(t > 0.0 for t in through)


def _air_cells(
    cells: MeshCells, where: np.ndarray, face_materials, scene: Scene, names: list[str]
) -> np.ndarray:
    """The cells that hold air (see :attr:`Room.air_cells`), given the enclosed cell
    each source element and listener lies in (``where``, -1 for none)."""
    occupied = np.unique(where[where >= 0])
    in_rooms = np.isin(occupied, cells.rooms)
    if in_rooms.all():
        return cells.rooms
    # Cells joined by a surface that lets some sound through.
    passing = np.array([_lets_through(scene.materials[n]) for n in names] + [False])[face_materials]
    links = cells.beyond[passing]

    def joined(start) -> set[int]:
        air = set(np.asarray(start).tolist())
        grown = True
        while grown:
            grown = False
            for a, b in links.tolist():
                if (a in air) != (b in air) and cells.enclosed[a] and cells.enclosed[b]:
                    air |= {a, b}
                    grown = True
        return air

    if not in_rooms.any():
        # Walls drawn as a shell: the rooms are the cavities they stand in.
        return np.array(sorted(joined(occupied)), dtype=np.int64)
    # Some stand in the model's rooms. Another cell is air only where surfaces that let
    # sound through join it to a room (a booth with glass walls); otherwise it is the
    # inside of a solid (a column, a closed box), and what stands in it is in no room.
    air = set(cells.rooms.tolist())
    for cell in occupied[~in_rooms]:
        reached = joined([cell])
        if reached & air:
            air |= reached
    return np.array(sorted(air), dtype=np.int64)


def _directivity_key(source, scene: Scene) -> str:
    """What ``source``'s directivity hangs on: its model's, for a model that gives one,
    in the air and at the speed it takes; else its own entry."""
    if source.model is not None and getattr(source.model, "radiates", False):
        return (
            f"{source.model.model_dump_json()} at {source.model_speed_m_s()} m/s, "
            f"{source._air_c} C, {source._air_kpa} kPa"
        )
    spec = source.directivity
    if isinstance(spec, str):
        return spec
    # An array's phases depend on the speed of sound.
    return f"{spec.model_dump_json()} at {scene.air.temperature_c} C"


@dataclass
class Room:
    scene: Scene
    mesh: RoomMesh
    report: MeshReport
    #: Material names in ``scene.materials`` order; ``face_materials`` indexes this.
    material_names: list[str]
    #: (F,) index into ``material_names`` per face, ``UNASSIGNED`` (-1) when none matched.
    face_materials: np.ndarray
    #: Whether each source / listener is inside; None when the mesh is not closed.
    sources_inside: np.ndarray | None
    listeners_inside: np.ndarray | None
    #: Assignment keys that match no name in the geometry.
    unused_assignments: list[str]
    #: Each source's directivity, in ``scene.sources`` order.
    directivities: list[Directivity]
    #: (R,) the cells of ``mesh.cells()`` that hold air: the rooms. Usually the
    #: model's rooms (see :mod:`acoustic_spaces.geometry.cells`); when a source or a
    #: listener lies in another enclosed cell (a model with thick walls, whose rooms are
    #: cells inside the walls' shell), the cells they lie in, with those that surfaces
    #: letting sound through join to them. Empty when the mesh is not closed.
    air_cells: np.ndarray
    #: Where the ground and the sky lie in an outdoor scene (``geometry.ground``); None
    #: for a room.
    outdoor: Layout | None = None
    #: Whether each source (any of its point sources) / listener stands inside a closed
    #: solid: in a cell the faces enclose that holds no air (see ``air_cells``); None
    #: when the mesh is not closed.
    sources_in_solid: np.ndarray | None = None
    listeners_in_solid: np.ndarray | None = None

    @classmethod
    def from_yaml(cls, path: str | Path) -> Room:
        return cls.from_scene(Scene.from_yaml(path))

    @classmethod
    def from_scene(cls, scene: Scene, *, reuse: Room | None = None) -> Room:
        """Load the scene's geometry and give every surface its material.

        ``reuse`` is an earlier room: when its geometry settings equal the scene's, its
        mesh is kept instead of being loaded and checked again (an editor changing
        materials or positions), and so are directivities read from the same settings.
        """
        geometry = scene.geometry
        outdoor = None
        if reuse is not None and reuse.scene.geometry == geometry:
            mesh, report, outdoor = reuse.mesh, reuse.report, reuse.outdoor
        else:
            scale = UNIT_SCALE[geometry.units or "m"]
            if geometry.ground is not None:
                objects = None
                if geometry.file is not None:
                    objects = load_mesh(
                        geometry.file, units=geometry.units, up_axis=geometry.up_axis
                    )
                raw, outdoor = outdoor_mesh(geometry, objects, scale)
            elif geometry.file is not None:
                raw = load_mesh(
                    geometry.file,
                    units=geometry.units,
                    up_axis=geometry.up_axis,
                    space=geometry.space,
                )
            elif geometry.box is not None:
                raw = box_mesh(tuple(scale * v for v in geometry.box))
            else:
                raw = extruded_mesh(scale * np.array(geometry.floor_plan), scale * geometry.height)
            mesh, merged, removed = clean_mesh(raw)
            if len(mesh.faces) == 0:
                raise ValueError(
                    f"{geometry.describe()} has no faces left: all {removed} of them have no "
                    "area (their corners lie in one place or on one line)"
                )
            report = check_mesh(mesh, merged, removed)

        material_names = list(scene.materials)
        index = {name: k for k, name in enumerate(material_names)}
        per_label = np.array(
            [index.get(_material_for(label, scene), UNASSIGNED) for label in mesh.labels]
            or [UNASSIGNED],
            dtype=np.int64,
        )
        face_materials = per_label[mesh.face_labels]

        sources_inside = listeners_inside = sources_in_solid = listeners_in_solid = None
        air = np.zeros(0, dtype=np.int64)
        if report.closed:
            cells = mesh.cells()
            elements = [s.elements() for s in scene.sources]
            points = np.vstack(
                [*elements, *[np.reshape(lis.position, (1, 3)) for lis in scene.listeners]]
                or [np.zeros((0, 3))]
            )
            enclosed = np.flatnonzero(cells.enclosed)
            found = cell_of(mesh.vertices, mesh.faces, cells, points, enclosed)
            where = np.where(found >= 0, enclosed[np.maximum(found, 0)], -1)
            # Sources and listeners left out (enabled: false) make no cell a room.
            used = np.repeat(
                [s.in_use for s in scene.sources] + [lis.in_use for lis in scene.listeners],
                [len(e) for e in elements] + [1] * len(scene.listeners),
            ).astype(bool)
            air = _air_cells(cells, where[used], face_materials, scene, material_names)
            inside = np.isin(where, air) & (where >= 0)
            solid = (where >= 0) & ~inside
            count = sum(len(e) for e in elements)
            # A line or surface source is inside when all its point sources are, and in a
            # solid when any of them is.
            ends = np.cumsum([len(e) for e in elements])[:-1]
            sources_inside = np.array(
                [part.all() for part in np.split(inside[:count], ends)] if elements else [], bool
            )
            sources_in_solid = np.array(
                [part.any() for part in np.split(solid[:count], ends)] if elements else [], bool
            )
            listeners_inside = inside[count:]
            listeners_in_solid = solid[count:]

        names = {name.casefold() for name in mesh.label_names()}
        unused = [key for key in scene.assignments if key.casefold() not in names]
        loaded = {}
        if reuse is not None:
            for source, directivity in zip(reuse.scene.sources, reuse.directivities, strict=True):
                loaded[_directivity_key(source, reuse.scene)] = directivity
        directivities = []
        c = speed_of_sound(scene.air.temperature_c)
        for source in scene.sources:
            key = _directivity_key(source, scene)
            if key not in loaded:
                try:
                    own = source.model_directivity()
                    loaded[key] = load_directivity(source.directivity, c) if own is None else own
                except ImportError as exc:
                    raise ValueError(f"source {source.name!r}: {exc}") from exc
                except ValueError as exc:
                    raise ValueError(f"source {source.name!r}: {exc}") from None
            directivities.append(loaded[key])
        return cls(
            scene=scene,
            mesh=mesh,
            report=report,
            material_names=material_names,
            face_materials=face_materials,
            sources_inside=sources_inside,
            listeners_inside=listeners_inside,
            unused_assignments=unused,
            directivities=directivities,
            air_cells=air,
            outdoor=outdoor,
            sources_in_solid=sources_in_solid,
            listeners_in_solid=listeners_in_solid,
        )

    def directivity(self, source: str, bands: Resolution = "octave") -> Directivity:
        """The directivity of the source with this name, in octave or third-octave
        ``bands``."""
        for item, directivity in zip(self.scene.sources, self.directivities, strict=True):
            if item.name == source:
                return directivity.in_bands(bands)
        raise KeyError(f"no source named {source!r}")

    @property
    def bands(self) -> Resolution:
        """The bands the scene's simulation runs in: ``octave`` or ``third_octave``."""
        return self.scene.simulation.bands

    @property
    def band_centres(self) -> tuple[int, ...]:
        """Centre frequencies (Hz) of the bands the scene's simulation runs in."""
        return band_centres(self.bands)

    def sky_faces(self) -> np.ndarray:
        """(F,) the faces of an outdoor scene's open sky (all False for a room)."""
        if self.outdoor is None:
            return np.zeros(len(self.mesh.faces), dtype=bool)
        sky = np.array([label == (SKY,) for label in self.mesh.labels] or [False], dtype=bool)
        return sky[self.mesh.face_labels]

    def building_faces(self) -> np.ndarray:
        """(F,) the faces of an outdoor scene's buildings (``geometry.buildings``)."""
        if self.outdoor is None:
            return np.zeros(len(self.mesh.faces), dtype=bool)
        built = np.array(
            [bool(label) and label[-1] == "buildings" for label in self.mesh.labels] or [False],
            dtype=bool,
        )
        return built[self.mesh.face_labels]

    def shown_faces(self) -> np.ndarray:
        """(F,) the faces worth drawing: all but an outdoor scene's sky, which would hide
        the rest."""
        return ~self.sky_faces()

    # -- checks -------------------------------------------------------------------

    def unassigned_labels(self) -> dict[str, float]:
        """Surface area (m2) without a material, by the names the faces carry."""
        areas = self.mesh.face_areas()
        out: dict[str, float] = {}
        for label_id in np.unique(self.mesh.face_labels[self.face_materials == UNASSIGNED]):
            mask = (self.mesh.face_labels == label_id) & (self.face_materials == UNASSIGNED)
            out[_label_text(self.mesh.labels[label_id])] = float(areas[mask].sum())
        return out

    def problems(
        self,
        in_use: Collection[str] = ("sources", "listeners"),
        named: Mapping[str, Collection[str]] | None = None,
    ) -> list[str]:
        """Issues that would make a simulation wrong; fix these first. Sources and
        listeners left out (``enabled: false``) are not checked, unless ``named`` names
        them (``{"sources": names, "listeners": names}``: those a run takes by name, even
        when left out); but every one of them left out is a problem for the kinds in
        ``in_use``: those a run takes as the scene has them in use, rather than by name
        (a map takes no listeners)."""
        named = named or {}
        out = [
            every_left_out(kind[:-1])
            for kind in ("sources", "listeners")
            if kind in in_use
            and getattr(self.scene, kind)
            and not any(item.in_use for item in getattr(self.scene, kind))
        ]
        unassigned = self.unassigned_labels()
        if unassigned:
            listed = ", ".join(f"{name} ({area:.1f} m2)" for name, area in unassigned.items())
            out.append(
                f"surfaces without a material: {listed}; "
                "add them to assignments or set default_material"
            )
        # Whether none of those in use stands in a room the faces close off, as where the
        # faces are those of solids with the air between them.
        placed = [
            bool(ok)
            for every, inside in (
                (self.scene.sources, self.sources_inside),
                (self.scene.listeners, self.listeners_inside),
            )
            if inside is not None
            for item, ok in zip(every, inside, strict=True)
            if item.in_use
        ]
        nowhere = self.outdoor is None and bool(placed) and not any(placed)
        for kind, every, every_inside, every_solid in (
            ("source", self.scene.sources, self.sources_inside, self.sources_in_solid),
            ("listener", self.scene.listeners, self.listeners_inside, self.listeners_in_solid),
        ):
            checked = [item.in_use or item.name in named.get(f"{kind}s", ()) for item in every]
            items = [item for item, check in zip(every, checked, strict=True) if check]
            inside = None
            if every_inside is not None:
                inside = [ok for ok, check in zip(every_inside, checked, strict=True) if check]
            if every_solid is None:
                every_solid = np.zeros(len(every), dtype=bool)
            solid = [bad for bad, check in zip(every_solid, checked, strict=True) if check]
            if self.outdoor is not None:
                for item in items:
                    points = item.elements() if kind == "source" else [item.position]
                    building = next((b for b in self.outdoor.building_at(points) if b), None)
                    if building is not None:
                        out.append(
                            f"{kind} {item.name!r} at {list(item.position)} is inside building "
                            f"{building!r}"
                        )
            # On a surface the inside checks can say either; that is the problem. An
            # opening (the sky, say) has air on both sides.
            points = [item.elements() if kind == "source" else item.position for item in items]
            within = self.on_surface_m()
            # The reason goes with a distance that the model's size has made longer.
            why = (
                ", twice the least distance at which a ray meets a face in a model of this size"
                if within > ON_SURFACE_M
                else ""
            )
            on = [bool((self._clearance(p, solid=True) < within).any()) for p in points]
            for item, on_surface in zip(items, on, strict=True):
                if on_surface:
                    reaches = "reaches" if getattr(item, "extended", False) else "is"
                    out.append(
                        f"{kind} {item.name!r} at {list(item.position)} {reaches} on a "
                        f"surface (within {within * 1e6:.3g} µm of it{why}), neither in the "
                        "air nor out of it: move it off the surface"
                    )
            if inside is None:
                continue
            for item, ok, in_solid, on_surface in zip(items, inside, solid, on, strict=True):
                where = "reaches" if getattr(item, "extended", False) else "is"
                if on_surface:
                    continue
                if not ok and self.outdoor is not None:
                    ground = "the ground" if self.outdoor.terrain is None else "the terrain"
                    out.append(
                        f"{kind} {item.name!r} at {list(item.position)} {where} outside the "
                        f"open air: below {ground}, above the sky or past the edge of the "
                        "ground (geometry.ground's extent, margin and sky)"
                    )
                elif not ok and in_solid:
                    into = "reaches into" if where == "reaches" else "is inside"
                    out.append(
                        f"{kind} {item.name!r} at {list(item.position)} {into} a closed "
                        "solid (the inside of a column, a thick wall or a closed box), not in "
                        "a room"
                    )
                elif not ok:
                    hint = (
                        "; no source or listener stands in any room the faces close off "
                        "(the faces of solids, such as walls drawn with their thickness, "
                        "close off no room round the air between them)"
                        if nowhere
                        else ""
                    )
                    out.append(
                        f"{kind} {item.name!r} at {list(item.position)} {where} outside the "
                        f"room{hint}"
                    )
        for listener in self._used("listeners", named):
            for source in self._used("sources", named):
                gap = np.linalg.norm(source.elements() - np.asarray(listener.position), axis=1)
                if gap.min() < MIN_SOURCE_DISTANCE_M:
                    out.append(
                        f"listener {listener.name!r} at {list(listener.position)} is within "
                        f"{MIN_SOURCE_DISTANCE_M * 100:g} cm of source {source.name!r}, too close "
                        "for a response (the direct sound has no finite level there); move "
                        "them apart"
                    )
        return out

    def on_surface_m(self) -> float:
        """The distance (m) under which a source or a listener is on a surface:
        :data:`ON_SURFACE_M`, or :data:`ON_SURFACE_MARGIN` times the least length of a ray
        traced on the CPU in the model
        (:func:`~acoustic_spaces.engine.early.ray_start`) where that is more, which it is
        in a model more than 500 m from corner to corner."""
        from acoustic_spaces.engine.early import ray_start

        return max(ON_SURFACE_M, ON_SURFACE_MARGIN * ray_start(self.mesh))

    def _clearance(self, points, solid: bool = False) -> np.ndarray:
        """Distance (m) from each point to the nearest surface, or with ``solid`` to the
        nearest that is not an opening (one that lets all sound through in every band,
        as an outdoor scene's sky does)."""
        mesh = self.mesh
        through = self.face_transmission() if solid else None
        if through is not None:
            keep = ~np.all(through >= 1.0, axis=1)
            mesh = RoomMesh(mesh.vertices, mesh.faces[keep], mesh.face_labels[keep], mesh.labels)
        return distance_to_surface(mesh, np.reshape(np.asarray(points, dtype=float), (-1, 3)))

    def _used(self, kind: str, named: Mapping[str, Collection[str]] | None = None) -> list:
        """The scene's sources or listeners (``kind``) in use: not left out, or named in
        ``named`` (:meth:`problems`)."""
        names = (named or {}).get(kind, ())
        return [item for item in getattr(self.scene, kind) if item.in_use or item.name in names]

    def warnings(self) -> list[str]:
        """Things worth a look that do not stop a simulation; about the sources and
        listeners in use."""
        r = self.report
        out = []
        if not r.closed:
            why = (
                "its faces are those of solids, building elements, which close off no room"
                if r.solids
                else f"{r.open_faces} faces have no room on either side; "
                f"{r.boundary_edges} boundary edges"
            )
            out.append(
                f"the model is not closed ({why}): rays can escape (the leak finder shows "
                "where: validate --leaks, or Show leaks in the editor's View menu), and the "
                "volume and inside checks are skipped"
            )
        out.extend(self._unreachable())
        if r.inconsistent_edges:
            out.append(
                f"{r.inconsistent_edges} edges join faces with opposite orientation; the "
                "rooms, the volume and the inside checks come from the sides of the faces, "
                "so only the direction of the normals is unknown"
            )
        for key in self.unused_assignments:
            out.append(f"assignment {key!r} matches no name in the geometry")
        for name, material in self.scene.materials.items():
            out.extend(f"material {name!r}: {note}" for note in material.clipped)
        out.extend(self._air_pressure())
        out.extend(self._near_arrays())
        out.extend(self._near_surfaces())
        out.extend(self._unheard_microphones())
        if self.outdoor is not None:
            out.extend(self.scene.geometry.footprint_notes())
        out.extend(self._run_size())
        out.extend(self._wave_grid())
        out.extend(self._fitted_open_edges())
        out.extend(self._thin_slabs())
        return out

    def _thin_slabs(self) -> list[str]:
        """With edge diffraction, faces narrower than
        :data:`~acoustic_spaces.engine.diffraction.THIN_SLAB_M` between two corners of a
        solid that bend sound (:func:`~acoustic_spaces.engine.diffraction.thin_slabs`):
        sound bends over them nearly as over a thin screen, but in the early part the sound
        reflected near them is not a thin screen's."""
        if self.scene.simulation.early.diffraction == "none" or not self._used("sources"):
            return []
        if np.any(self.face_materials == UNASSIGNED):  # a problem: no model to look at
            return []
        from acoustic_spaces.engine.diffraction import THIN_SLAB_M, find_edges, thin_slabs
        from acoustic_spaces.engine.model import TraceModel

        faces, widths = thin_slabs(find_edges(TraceModel.from_room(self)))
        if not len(widths):
            return []
        labels = np.unique(self.mesh.face_labels[faces.ravel()])
        names = sorted({_label_text(self.mesh.labels[label]) for label in labels.tolist()})
        shown = ", ".join(repr(name) for name in names[:5]) + (", ..." if len(names) > 5 else "")
        return [
            f"{len(widths)} faces narrower than {100 * THIN_SLAB_M:g} cm lie between two "
            f"corners that bend sound, the narrowest {100 * float(widths.min()):.2g} cm wide "
            "(the top or the end of a thin slab, such as a desk screen, a door leaf or a "
            f"pane drawn with its thickness; in {shown}): sound bends over such a slab nearly "
            "as over a thin screen, but in the early part the sound reflected near it is not "
            "a thin screen's, its path over both corners reflecting nowhere; draw thin "
            "elements as one face (see Known issues in the validation report)"
        ]

    def _air_pressure(self) -> list[str]:
        """A pressure at which some band's frequency over pressure leaves the range
        ISO 9613-1:1993 (clause 7) states the air absorption's accuracy for."""
        bands = self.scene.simulation.bands
        pressure = self.scene.air.pressure_kpa
        low, high = stated_pressures_kpa(bands)
        if low <= pressure <= high:
            return []
        kind = "octave" if bands == "octave" else "third-octave"
        least, most = STATED_F_OVER_P
        return [
            f"air.pressure_kpa is {pressure:g} kPa: ISO 9613-1:1993 (clause 7) states the "
            f"accuracy of the air absorption for {least:g} to {most:g} Hz/Pa of frequency "
            f"over pressure, which in {kind} bands is {low:.3g} to {high:.4g} kPa"
        ]

    def _unheard_microphones(self) -> list[str]:
        """Listeners with a pattern in a scene whose outputs leave out mono, the only one
        that picks up through it."""
        from acoustic_spaces.spatial.microphone import of_listener

        if any(output.format == "mono" for output in self.scene.outputs):
            return []
        return [
            f"the microphone of listener {item.name!r} ({of_listener(item).label}) is heard "
            "only in the mono output, which the scene's outputs leave out"
            for item in self._used("listeners")
            if of_listener(item) is not None
        ]

    def _wave_grid(self) -> list[str]:
        """A wave solver's grid coarser than the default, whose shortest waves travel
        slow enough to lower the modes near the top of its highest band."""
        from acoustic_spaces.engine.wave import slow_by
        from acoustic_spaces.scene.model import WaveStage

        wave = self.scene.simulation.wave
        default = WaveStage().points_per_wavelength
        if not wave.enabled or wave.points_per_wavelength >= default:
            return []
        # The stencil the run takes: auto's is the isotropic one but round an open model or
        # with fitted walls, which take the standard one only.
        closed = self.report.closed and self.outdoor is None
        fitted = wave.walls == "fitted"
        if wave.scheme == "isotropic" or (wave.scheme == "auto" and closed and not fitted):
            stencil, name = 19, "the isotropic (19-point) stencil"
        elif fitted:
            stencil, name = 7, "the standard (7-point) stencil that fitted walls take"
        else:
            which = "the" if wave.scheme == "standard" else "an open model's"
            stencil, name = 7, f"{which} standard (7-point) stencil"
        per_wavelength = wave.points_per_wavelength
        return [
            f"simulation.wave.points_per_wavelength is {per_wavelength:g} (default "
            f"{default:g}): with {name}, waves at the top of the wave solver's highest band "
            f"travel up to {100 * slow_by(stencil, per_wavelength):.2f} % slow in still "
            f"air ({100 * slow_by(stencil, default):.2f} % at {default:g}), and the modes "
            "there come out that much low"
        ]

    def _fitted_open_edges(self) -> list[str]:
        """With fitted walls, the open edges of the surfaces the wave solver takes (every
        face but the openings): a free-standing panel's, or a single-surface wall's round
        an opening. In the grid cell such an edge ends in, the fit leaves the surface out."""
        wave = self.scene.simulation.wave
        if not wave.enabled or wave.walls != "fitted" or self.outdoor is not None:
            return []
        mesh = self.mesh
        faces = mesh.faces
        through = self.face_transmission(self.scene.simulation.bands)
        if through is not None:
            faces = faces[~np.all(through >= 1.0, axis=1)]
        corners, _ = open_edges_of(faces)
        if not len(corners):
            return []
        ends = mesh.vertices[corners]
        length = float(np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1).sum())
        return [
            f"simulation.wave.walls is fitted, and the surfaces the wave solver takes have "
            f"{len(corners)} open edges ({length:.2f} m), such as a free-standing panel's or "
            "a single-surface wall's round an opening: in the grid cell such an edge ends in, "
            "fitted walls leave the surface out, so a panel comes out up to a cell shorter "
            "(the level behind it about 1 dB off) and an opening up to a cell wider on each "
            "side; a finer grid (more points_per_wavelength) narrows this"
        ]

    def _run_size(self) -> list[str]:
        """Runs of the scene (a simulation, and a map where ``coverage`` is set) whose
        late part would need over half of the computer's memory (see
        :mod:`~acoustic_spaces.engine.run_size`)."""
        from acoustic_spaces.engine import run_size
        from acoustic_spaces.engine.coverage import map_size

        sources, listeners = self._used("sources"), self._used("listeners")
        if not sources:
            return []
        simulation = self.scene.simulation
        threads = simulation.performance.threads
        needs = []
        if listeners:
            needs.append(run_size.simulation_need(self, simulation, sources, listeners, threads))
        if self.scene.coverage is not None:
            try:
                needs.append(map_size(self, self.scene.coverage, simulation, sources, threads))
            except ValueError:
                pass  # no surface to lay the map over: the map command says so
        memory = run_size.machine_memory()
        return [note for need in needs if (note := run_size.warning(need, memory)) is not None]

    def _near_surfaces(self) -> list[str]:
        """Listeners so close to a surface that the late part's detector sphere, kept
        clear of it, catches few rays."""
        from acoustic_spaces.engine.late import RADIUS_RANGE

        late = self.scene.simulation.late
        listeners = self._used("listeners")
        if (
            late.method != "stochastic_ray_tracing"
            or late.reception == "secondary_sources"  # no sphere: all reflections radiate
            or late.receiver_radius is not None
            or not listeners
        ):
            return []
        positions = [lis.position for lis in listeners]
        # Kept clear of every face, openings too, as the run keeps it.
        clearance = self._clearance(positions)
        within = self.on_surface_m()
        on_solid = self._clearance(positions, solid=True) < within  # a problem
        smallest = RADIUS_RANGE[0]
        out = []
        for listener, gap, on in zip(listeners, clearance.tolist(), on_solid, strict=True):
            radius = max(0.9 * gap, 1e-3)  # as late.receiver_radius keeps it
            if on or radius >= NEAR_SURFACE_SHARE * smallest:
                continue
            where = (
                "on an opening (a surface that lets all sound through)"
                if gap < within
                else f"{100 * gap:.2g} cm from a surface"
            )
            out.append(
                f"listener {listener.name!r} is {where}: the late "
                "part's detector sphere, kept clear of it, has a radius of "
                f"{100 * radius:.2g} cm instead of {100 * smallest:g} cm or more, and catches "
                f"{(smallest / radius) ** 2:,.0f} times fewer rays or more, so the late part "
                f"comes out noisy; move it {100 * NEAR_SURFACE_SHARE * smallest / 0.9:.2g} cm "
                "or more from the surfaces"
            )
        return out

    def _near_arrays(self) -> list[str]:
        """Listeners too close to a coherent array for its far-field pattern."""
        out = []
        c = self.speed_of_sound()
        for source in self._used("sources"):
            if getattr(source.directivity, "near_field", None):
                continue  # its elements add up one by one
            try:
                length = array_length(source.directivity)
            except ValueError:
                continue  # an unreadable file: loading the directivity said so already
            if not length:
                continue
            reach = far_field_distance(length, FAR_FIELD_HZ, c)
            for listener in self._used("listeners"):
                distance = float(np.linalg.norm(np.subtract(listener.position, source.position)))
                if distance < reach:
                    out.append(
                        f"listener {listener.name!r} is {distance:.1f} m from array "
                        f"{source.name!r} ({length:.2f} m long), whose far-field pattern "
                        f"holds from about {reach:.1f} m at {FAR_FIELD_HZ:g} Hz and farther "
                        "at higher frequencies; near_field: true adds up its elements one by "
                        "one"
                    )
        return out

    def _unreachable(self) -> list[str]:
        """Listeners in a room that no sound of a source can reach: no surface between
        their rooms lets sound through."""
        sources, listeners = self._used("sources"), self._used("listeners")
        if len(self.air_cells) < 2 or not listeners or not sources:
            return []
        through = self.face_transmission()
        links = np.zeros((0, 2), dtype=np.int64)
        if through is not None:
            pair = self.face_beyond[np.any(through > 0.0, axis=1)]
            links = pair[(pair >= 0).all(axis=1)]
        # Rooms joined to each room, step by step.
        joined = np.eye(len(self.air_cells), dtype=bool)
        joined[links[:, 0], links[:, 1]] = joined[links[:, 1], links[:, 0]] = True
        for _ in range(len(self.air_cells)):
            joined = (joined.astype(int) @ joined.astype(int)) > 0
        listener_rooms = self.room_of([lis.position for lis in listeners])
        out = []
        for source in sources:
            rooms = np.unique(self.room_of(source.elements()))
            rooms = rooms[rooms >= 0]
            for listener, room in zip(listeners, listener_rooms, strict=True):
                if room >= 0 and len(rooms) and not joined[rooms, room].any():
                    out.append(
                        f"listener {listener.name!r} is in another room than source "
                        f"{source.name!r}, and no surface between them lets sound through"
                    )
        return out

    # -- statistics ---------------------------------------------------------------

    @property
    def volume_m3(self) -> float | None:
        """The volume of air (m3): of all the rooms together; None when the model is not
        closed."""
        return float(self.room_volumes.sum()) if len(self.air_cells) else None

    @property
    def room_volumes(self) -> np.ndarray:
        """(R,) volume of each room (m3)."""
        return self.mesh.cells().volume[self.air_cells]

    @property
    def face_room(self) -> np.ndarray:
        """(F, 2) the room (an index into :attr:`room_volumes`) on the front (the side
        the face's normal points to) and on the back of each face, or -1 where a side
        faces no room: the outside, or the inside of a solid."""
        cells = self.mesh.cells()
        index = np.full(len(cells.volume), -1, dtype=np.int64)
        index[self.air_cells] = np.arange(len(self.air_cells))
        return index[cells.side]

    @property
    def face_beyond(self) -> np.ndarray:
        """(F, 2) the room (an index into :attr:`room_volumes`) that sound passing each
        face reaches on its front and on its back, or -1: :attr:`face_room`, except where
        a wall between two rooms is drawn once for each room (two closed models touching,
        each with its own face there), where the side between the two faces reaches the
        room behind the other face (see :attr:`MeshCells.beyond
        <acoustic_spaces.geometry.cells.MeshCells.beyond>`)."""
        cells = self.mesh.cells()
        index = np.full(len(cells.volume), -1, dtype=np.int64)
        index[self.air_cells] = np.arange(len(self.air_cells))
        return index[cells.beyond]

    def room_of(self, points) -> np.ndarray:
        """The room each point lies in (an index into :attr:`room_volumes`), or -1."""
        mesh = self.mesh
        return cell_of(mesh.vertices, mesh.faces, mesh.cells(), points, self.air_cells)

    def volume_at(self, points) -> np.ndarray | None:
        """(P,) the volume (m3) of the room each point lies in, where partitions or
        openings divide the model into rooms, and that of all the rooms together for a
        point in none; None when the model is not closed."""
        total = self.volume_m3
        if total is None:
            return None
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        if len(self.room_volumes) == 1:
            return np.full(len(points), total)
        where = self.room_of(points)
        return np.where(where >= 0, self.room_volumes[np.maximum(where, 0)], total)

    def face_transmission(self, bands: Resolution = "octave") -> np.ndarray | None:
        """(F, bands) share of sound each face lets through, or None when none does."""
        names = self.material_names
        rows = [self.scene.materials[n].transmission_coefficients(bands) for n in names]
        if all(r is None for r in rows):
            return None
        width = len(band_centres(bands))
        table = np.array([np.zeros(width) if r is None else r for r in rows] + [np.zeros(width)])
        return table[self.face_materials]

    def _sides(self, bands: Resolution) -> tuple[np.ndarray, np.ndarray]:
        """Each face's area as the rooms see it (m2), and the share of the sound meeting
        it that it takes out of them per band, both summed over its sides that face a
        room: a partition or a free-standing panel counts twice (once for each room's
        face where it is drawn once for each room), an opening between two rooms not at
        all. A face between two rooms takes what it absorbs, not what it passes on.
        Without rooms (an open model), every face counts once."""
        areas = self.mesh.face_areas()
        alpha = np.array(
            [self.scene.materials[n].coefficients(bands)[0] for n in self.material_names]
            + [np.zeros(len(band_centres(bands)))]
        )[self.face_materials]
        if not len(self.air_cells):
            return areas, alpha
        sides = (self.face_room >= 0).sum(axis=1)
        through = self.face_transmission(bands)
        if through is None:
            return areas * sides, alpha * sides[:, None]
        between = (self.face_beyond >= 0).all(axis=1)
        taken = np.where(between[:, None], alpha - through, alpha) * sides[:, None]
        opening = between & np.all(alpha >= 1.0, axis=1) & np.all(through >= 1.0, axis=1)
        return np.where(opening, 0.0, areas * sides), taken

    def area_by_material(self) -> dict[str, float]:
        """Surface area (m2) per material, in ``material_names`` order."""
        areas = self.mesh.face_areas()
        return {
            name: float(areas[self.face_materials == k].sum())
            for k, name in enumerate(self.material_names)
        }

    def absorption_area(self, bands: Resolution = "octave") -> np.ndarray:
        """Equivalent absorption area per octave band, or per third-octave band with
        ``bands="third_octave"`` (m2): the sum of S * alpha over the sides of the faces
        that face a room. With partitions or openings between rooms, it is that of all
        the rooms as one: what passes from one room to another is not lost."""
        return products.product(self.mesh.face_areas(), self._sides(bands)[1])

    def air_attenuation(self, bands: Resolution = "octave") -> np.ndarray:
        """Energy attenuation of the scene's air per octave band, or per third-octave
        band with ``bands="third_octave"`` (1/m), ISO 9613-1."""
        air = self.scene.air
        return energy_attenuation_per_m(
            air.temperature_c, air.humidity_percent, air.pressure_kpa, bands
        )

    def speed_of_sound(self) -> float:
        return speed_of_sound(self.scene.air.temperature_c)

    def reverberation_time(
        self,
        formula: Literal["sabine", "eyring", "arau_puchades"] = "sabine",
        air_absorption: bool = False,
        bands: Resolution = "octave",
    ) -> np.ndarray:
        """Statistical reverberation time per octave band, or per third-octave band with
        ``bands="third_octave"`` (s).

        Sabine and Eyring assume a diffuse field; they are a sanity check, not a
        prediction. ``arau_puchades`` (Arau-Puchades, Acustica 65, 1988) allows for
        absorption spread unevenly between the room's directions: an Eyring time for each
        of the x, y and z axes from the surfaces facing it, combined as a geometric mean
        weighted by their area. Each face's area is shared between the axes by the
        squares of its normal's components, so in a box aligned with the axes every wall
        counts for the axis it faces. ``air_absorption`` adds the ``4 m V`` term of
        ISO 9613-1 air.
        """
        if self.volume_m3 is None:
            raise ValueError("reverberation time needs a closed model")
        volume = self.volume_m3
        constant = 24.0 * math.log(10.0) * volume / self.speed_of_sound()
        air = 4.0 * self.air_attenuation(bands) * volume if air_absorption else 0.0
        counted, taken = self._sides(bands)
        surface = float(counted.sum())

        def eyring(absorption: np.ndarray, area: float) -> np.ndarray:
            mean_alpha = np.clip(absorption / area, 0.0, 1.0 - 1e-12)
            with np.errstate(divide="ignore"):
                return constant / (-surface * np.log1p(-mean_alpha) + air)

        absorption = products.product(self.mesh.face_areas(), taken)
        if formula == "sabine":
            with np.errstate(divide="ignore"):
                return constant / (absorption + air)
        if formula == "eyring":
            return eyring(absorption, surface)
        if formula == "arau_puchades":
            # Each face's area shared between the axes; its sides that face a room count.
            share = self.mesh.face_areas()[:, None] * self.mesh.face_normals() ** 2  # (F, 3)
            sides = counted / np.maximum(self.mesh.face_areas(), 1e-300)
            total = float((share * sides[:, None]).sum())
            log_time = np.zeros(taken.shape[1])
            for area, axis_absorption in zip(
                (share * sides[:, None]).sum(axis=0), products.product(share.T, taken), strict=True
            ):
                if area > 0:
                    log_time += area / total * np.log(eyring(axis_absorption, area))
            return np.exp(log_time)
        raise ValueError(f"unknown formula {formula!r}; use 'sabine', 'eyring' or 'arau_puchades'")


def outline_edges(room: Room) -> tuple[np.ndarray, np.ndarray]:
    """The model's edges seen from above, for a plan of the room: (E, 2, 2) end points
    (m) of the edges where the surface folds or ends, and (E,) the label of a face
    beside each. Vertical edges, points from above, are left out."""
    mesh = room.mesh
    faces = mesh.faces
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    owner = np.tile(np.arange(len(faces)), 3)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges, owner = edges[order], owner[order]
    unique, start, count = np.unique(edges, axis=0, return_index=True, return_counts=True)
    normals = mesh.face_normals()
    keep = count != 2
    pairs = count == 2
    first, second = owner[start[pairs]], owner[start[pairs] + 1]
    fold = np.abs(np.sum(normals[first] * normals[second], axis=1)) < math.cos(math.radians(10))
    keep[np.flatnonzero(pairs)[fold]] = True
    points = mesh.vertices[unique[keep]][:, :, :2]
    # Edges that are points from above (vertical edges) add nothing.
    long = np.linalg.norm(points[:, 1] - points[:, 0], axis=1) > 1e-9
    labels = mesh.face_labels[owner[start[keep]]]
    return points[long], labels[long]
