"""The waves that are one wave in the bands where the early paths add in energy: each
wave's energy is that of its pieces' pressures added up, averaged over the slices of
the band, and goes to the rows the pieces belong to."""

from __future__ import annotations

import platform
import sys

import numpy as np

from acoustic_spaces.engine import clusters as clusters_module
from acoustic_spaces.engine.clusters import (
    Clusters,
    Pages,
    _pair_shares,
    _rule_size,
    _slice_shares,
    hand_back,
)
from acoustic_spaces.engine.diffraction import band_frequencies

C = 343.0
SLICE_HZ = band_frequencies()[1]
BANDS, PER_BAND = len(SLICE_HZ), 8


def _pieces(rng, count: int, spread_m: float) -> tuple[np.ndarray, np.ndarray]:
    pressure = rng.normal(size=(count, BANDS, PER_BAND))
    pressure = pressure + 1j * rng.normal(size=pressure.shape)
    return pressure, 10.0 + rng.uniform(0.0, spread_m, count)


def _pairwise(pressure: np.ndarray, distance: np.ndarray) -> np.ndarray:
    """(n, bands) each piece's own energy and half its cross term with each other piece,
    pair by pair: the slices fade two pieces' interference by sinc."""
    fade = np.sinc((distance[:, None] - distance[None, :])[..., None] / C * SLICE_HZ)
    products = np.einsum("ibm,jbm->ijb", pressure, np.conj(pressure)).real / PER_BAND
    return (fade * products).sum(axis=1)


def test_a_wave_s_energy_is_its_pieces_added_up_pair_by_pair() -> None:
    """Within 1e-10 of the pairs' sum, for pieces that arrive together or up to 2 km
    apart: pair by pair, as a wave of few pieces takes them, and by the rule, whose work
    grows with the pieces, not their pairs."""
    rng = np.random.default_rng(1)
    clusters = Clusters(SLICE_HZ, C, 10.0)
    for spread in (0.0, 0.01, 1.0, 100.0, 2000.0):
        pressure, distance = _pieces(rng, 40, spread)
        exact = _pairwise(pressure, distance)
        shares = clusters._shares(pressure, distance, np.zeros(40, dtype=np.int64))
        assert np.abs(shares - exact).max() <= 1e-10 * np.abs(exact).max()
        assert (shares.sum(axis=0) >= 0.0).all()
        relative = (distance - 0.5 * (distance.min() + distance.max())) / C
        for b, width in enumerate(SLICE_HZ):
            panels, points = _rule_size(width, np.ptp(distance) / C)
            wave = np.zeros(40)
            rule = _slice_shares(pressure[:, b], relative, wave, width, int(panels), int(points))
            pairs = _pair_shares(pressure[:, b], relative, wave, width)
            for shares in (rule, pairs):
                assert np.abs(shares - exact[:, b]).max() <= 1e-10 * np.abs(exact).max()


def test_a_wave_too_big_to_take_at_once_is_taken_a_few_pieces_at_a_time(monkeypatch) -> None:
    """A curved surface's event of 200,000 terms would take gigabytes at once."""
    rng = np.random.default_rng(7)
    pressure, distance = _pieces(rng, 300, 2000.0)
    exact = _pairwise(pressure, distance)[:, 3]
    relative = (distance - 0.5 * (distance.min() + distance.max())) / C
    panels, points = (int(v) for v in _rule_size(SLICE_HZ[3], np.ptp(distance) / C))
    monkeypatch.setattr(clusters_module, "_VALUES", 7 * points)
    shares = _slice_shares(pressure[:, 3], relative, np.zeros(300), SLICE_HZ[3], panels, points)
    assert panels > 1 and np.abs(shares - exact).max() <= 1e-10 * np.abs(exact).max()


def test_a_piece_s_share_is_the_same_whatever_pieces_are_taken_with_it(monkeypatch) -> None:
    """Bit for bit, whatever number of pieces' cross terms with their wave are taken at
    once (:data:`_CROSS`), with the wave taken whole or a few pieces at a time: each
    value is the same terms added in the same order."""
    rng = np.random.default_rng(11)
    pressure, distance = _pieces(rng, 300, 300.0)
    pressure[::7] = 0.0
    relative = (distance - 0.5 * (distance.min() + distance.max())) / C
    wave = np.repeat([0, 1, 2], [1, 120, 179])
    panels, points = (int(v) for v in _rule_size(SLICE_HZ[3], np.ptp(distance) / C))
    for values in (1 << 22, 7 * points):
        monkeypatch.setattr(clusters_module, "_VALUES", values)
        monkeypatch.setattr(clusters_module, "_CROSS", 1 << 17)
        whole = _slice_shares(pressure[:, 3], relative, wave, SLICE_HZ[3], panels, points)
        for cross in (5 * points, 3):
            monkeypatch.setattr(clusters_module, "_CROSS", cross)
            shares = _slice_shares(pressure[:, 3], relative, wave, SLICE_HZ[3], panels, points)
            assert shares.tobytes() == whole.tobytes()


def test_a_wave_of_many_pieces_arriving_together_is_their_coherent_sum() -> None:
    """The facets of a curved surface give events of hundreds of thousands of terms."""
    rng = np.random.default_rng(2)
    count = 20_000
    pressure, _ = _pieces(rng, count, 0.0)
    clusters = Clusters(SLICE_HZ, C, 10.0)
    clusters.add(np.arange(count), np.zeros(count, dtype=np.int64), pressure, 10.0)
    energy, has = clusters.resolve(count)
    coherent = np.mean(np.abs(pressure.sum(axis=0)) ** 2, axis=1)
    assert has.all() and (energy >= 0.0).all()
    np.testing.assert_allclose(energy.sum(axis=0), coherent, rtol=1e-5)


def test_pages_keep_pieces_together_in_single_precision(monkeypatch) -> None:
    """Pieces go into pages of _PAGE bytes, a new one where the last is full, as they
    would be in single precision."""
    monkeypatch.setattr(clusters_module, "_PAGE", 10 * BANDS * PER_BAND * 8)
    rng = np.random.default_rng(9)
    pressure, _ = _pieces(rng, 14, 0.0)
    pages = Pages()
    kept = [pages.keep(pressure[a:b]) for a, b in ((0, 4), (4, 9), (9, 14))]
    for piece, (a, b) in zip(kept, ((0, 4), (4, 9), (9, 14)), strict=True):
        assert piece.dtype == np.complex64
        assert np.array_equal(piece, pressure[a:b].astype(np.complex64))
    assert kept[0].base is kept[1].base is not kept[2].base
    assert len(kept[0].base) == 10


def test_pieces_added_in_many_parts_resolve_as_if_added_at_once(monkeypatch) -> None:
    """The pieces stay in the parts they were added in (a room of many facets has
    millions of them) and are taken from there a batch of waves at a time: their energy
    is the same, bit for bit, as of pieces added at once, and within rounding however
    many batches the waves take."""
    rng = np.random.default_rng(8)
    count = 300
    pressure, distance = _pieces(rng, count, 5.0)
    pressure = pressure.astype(np.complex64)  # as the edge fade adds them
    keys = rng.integers(0, 12, count)
    keys[:4] = np.arange(4)  # the specular paths' waves
    keys[10:15] = 50 + np.arange(5)  # waves of one piece
    rows = rng.permutation(count)
    own = np.mean(np.abs(pressure[:4].astype(complex)) ** 2, axis=2)

    def resolve(splits):
        clusters = Clusters(SLICE_HZ, C, 10.0)
        clusters.add(rows[:4], keys[:4], pressure[:4], distance[:4], anchor=True, own=own)
        for part in np.split(np.arange(4, count), splits):
            clusters.add(rows[part], keys[part], pressure[part], distance[part])
        return clusters.resolve(count)

    energy, has = resolve([])
    assert has.all() and (energy >= 0.0).all()
    split, split_has = resolve([30, 31, 150, 220])
    assert np.array_equal(split, energy) and np.array_equal(split_has, has)
    monkeypatch.setattr(clusters_module, "_VALUES", 200)
    batched, batched_has = resolve([30, 31, 150, 220])
    assert np.array_equal(batched_has, has)
    np.testing.assert_allclose(batched, energy, rtol=1e-9, atol=1e-12 * energy.max())


def test_the_energy_of_pieces_in_single_precision_is_worked_out_again(monkeypatch) -> None:
    """Pieces in single precision added without their energy (the edge fade's, of which a
    room of many facets has millions) keep only their pressure: their energy, worked out
    again a few pieces at a time as they are resolved, is the same, bit for bit, as when
    it is given."""
    rng = np.random.default_rng(9)
    count = 200
    pressure, distance = _pieces(rng, count, 5.0)
    pressure = pressure.astype(np.complex64)
    keys = rng.integers(0, 10, count)
    keys[:3] = np.arange(3)
    rows = rng.permutation(count)
    own = np.mean(np.abs(pressure[:3].astype(complex)) ** 2, axis=2)

    def resolve(energy):
        clusters = Clusters(SLICE_HZ, C, 10.0)
        clusters.add(rows[:3], keys[:3], pressure[:3], distance[:3], anchor=True, own=own)
        clusters.add(rows[3:], keys[3:], pressure[3:], distance[3:], own=energy)
        return clusters, clusters.resolve(count)

    monkeypatch.setattr(clusters_module, "_VALUES", 100)
    kept, (energy, has) = resolve(None)
    assert kept._parts[1]["own"] is None and has.all()
    given = np.mean(np.abs(pressure[3:]) ** 2, axis=2)
    _, (with_given, given_has) = resolve(given)
    assert np.array_equal(with_given, energy) and np.array_equal(given_has, has)


def test_the_memory_kept_free_is_handed_back_where_the_c_library_can() -> None:
    """glibc's malloc_trim on Linux; nothing where there is none."""
    hand_back()
    if sys.platform.startswith("linux") and platform.libc_ver()[0] == "glibc":
        assert clusters_module._malloc_trim() is not None


def test_the_specular_path_takes_the_cross_terms_of_its_wave() -> None:
    """Its pieces keep their own energy; where the cross terms take more than the path
    has, the rest comes off them in proportion to their energy."""
    rng = np.random.default_rng(3)
    pressure, distance = _pieces(rng, 6, 0.5)
    clusters = Clusters(SLICE_HZ, C, 10.0)
    keys = np.zeros(6, dtype=np.int64)
    clusters.add([0], keys[:1], pressure[:1], distance[:1], anchor=True)
    clusters.add(np.arange(1, 6), keys[1:], pressure[1:], distance[1:])
    energy, _ = clusters.resolve(6)
    whole = _pairwise(pressure, distance).sum(axis=0)
    own = np.mean(np.abs(pressure) ** 2, axis=2)
    left = whole - own[1:].sum(axis=0)
    rtol = 1e-6  # the pieces are kept in single precision
    np.testing.assert_allclose(energy.sum(axis=0), whole, rtol=rtol)
    enough = left >= 0.0
    np.testing.assert_allclose(energy[0, enough], left[enough], rtol=rtol, atol=1e-6)
    np.testing.assert_allclose(energy[1:, enough], own[1:, enough], rtol=rtol)
    assert (energy[0, ~enough] == 0.0).all() and (~enough).any()
    share = energy[1:, ~enough] / own[1:, ~enough]
    np.testing.assert_allclose(share, np.broadcast_to(share[:1], share.shape), rtol=rtol)


def test_the_other_waves_share_their_energy_none_below_nothing() -> None:
    rng = np.random.default_rng(4)
    pressure, distance = _pieces(rng, 12, 3.0)
    clusters = Clusters(SLICE_HZ, C, 10.0)
    clusters.add(np.arange(12), np.zeros(12, dtype=np.int64), pressure, distance)
    energy, has = clusters.resolve(12)
    whole = _pairwise(pressure, distance).sum(axis=0)
    assert has.all() and (energy >= 0.0).all()
    np.testing.assert_allclose(energy.sum(axis=0), whole, rtol=1e-6)


def test_a_wave_of_one_piece_keeps_its_energy_exactly() -> None:
    rng = np.random.default_rng(5)
    pressure, distance = _pieces(rng, 3, 1.0)
    clusters = Clusters(SLICE_HZ, C, 10.0)
    mirrors = np.arange(3)[:, None] + np.zeros((1, 12))
    keys = clusters.geometric(mirrors, [0, 1, 2], np.eye(3), True)
    own = np.mean(np.abs(pressure) ** 2, axis=2)
    clusters.add(np.arange(3), keys, pressure, distance, anchor=True, own=own)
    clusters.alone([1], own[1:2])
    energy, has = clusters.resolve(4)
    assert np.array_equal(energy[[0, 2]], own[[0, 2]]) and has.tolist() == [1, 1, 1, 0]
    assert np.array_equal(energy[1], 2.0 * own[1])


def test_rows_left_out_are_given_nothing() -> None:
    """A piece whose row is left out (a path under the floor) is part of its wave, but
    its energy goes nowhere; in the wave of a specular path, the path keeps the cross
    terms with it."""
    rng = np.random.default_rng(6)
    pressure, distance = _pieces(rng, 4, 0.2)
    clusters = Clusters(SLICE_HZ, C, 10.0)
    keys = np.zeros(4, dtype=np.int64)
    clusters.add([0], keys[:1], pressure[:1], distance[:1], anchor=True)
    clusters.add([1, 2, 3], keys[1:], pressure[1:], distance[1:])
    clusters.renumber(np.array([0, 1, -1, 2]))
    energy, has = clusters.resolve(3)
    whole = _pairwise(pressure, distance).sum(axis=0)
    own = np.mean(np.abs(pressure) ** 2, axis=2)
    left = whole - own[1:].sum(axis=0)
    enough = left >= 0.0
    assert has.tolist() == [True, True, True] and enough.any()
    np.testing.assert_allclose(energy[0, enough], left[enough], rtol=1e-6, atol=1e-6)


def test_waves_are_told_apart_by_their_mirrors_and_paths_without_faces_by_their_image() -> None:
    """The specular paths of one order whose planes make the same mirror (rows of
    :func:`~acoustic_spaces.engine.early._mirrors`) are one wave, also with images
    apart; another mirror or another order is another, also with one image. A path that
    does not carry its faces is the wave of its image (images 1e-9 m apart are one),
    never one of a path that does. The diffracted waves take the two sides apart."""
    clusters = Clusters(SLICE_HZ, C, 10.0)
    a, b = np.arange(12.0), np.arange(12.0) + 1.0
    image = np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0 + 1e-9], [1.0, 2.0, 3.0]])
    keys = clusters.geometric(np.vstack([a, a, b]), [2, 2, 2], image + [[0], [5], [0]], True)
    assert keys[0] == keys[1] != keys[2]
    assert clusters.geometric(a[None], [3], image[:1], True)[0] not in keys
    bare = clusters.geometric(np.vstack([a, a, a]), [2, 2, 2], image + [[0], [0], [1]], False)
    assert bare[0] == bare[1] != bare[2] and not set(bare.tolist()) & set(keys.tolist())
    mixed = clusters.geometric(np.vstack([a, a]), [2, 2], image[:2], [True, False])
    assert mixed.tolist() == [keys[0], bare[0]]
    bent = clusters.diffracted(np.vstack([a, a]), np.vstack([b, b]))
    assert bent[0] == bent[1] and bent[0] not in keys
    assert clusters.diffracted(b[None], a[None])[0] != bent[0]
    assert len(set(clusters.private(3)) | set(clusters.private(2))) == 5
