"""Tests for per-cluster border chip detection."""

from __future__ import annotations

import duckdb
import pytest

from ftw_dataset_tools.api.chip_borders import find_border_chips

W = 100.0  # chip width in projected units


def _chips(cells: set[tuple[int, int]], occupied: set[tuple[int, int]] | None = None):
    """Build a chips table from lattice coordinates; ``occupied`` defaults to all cells."""
    occupied = cells if occupied is None else occupied
    conn = duckdb.connect()
    conn.execute("INSTALL spatial; LOAD spatial;")
    conn.execute("CREATE TABLE chips (cx INTEGER, cy INTEGER, cov DOUBLE, geom GEOMETRY)")
    for cx, cy in sorted(cells):
        conn.execute(
            "INSERT INTO chips VALUES (?, ?, ?, ST_MakeEnvelope(?, ?, ?, ?))",
            [
                cx,
                cy,
                100.0 if (cx, cy) in occupied else 0.0,
                cx * W,
                cy * W,
                (cx + 1) * W,
                (cy + 1) * W,
            ],
        )
    return conn


def _lonlat_chips(blocks: list[tuple[set[tuple[int, int]], float, float, float, float]]):
    """A lon/lat chips table of lattice blocks: (cells, lon origin, lat origin, width, height).

    Lon/lat chips are wider than tall away from the equator: a 2 km chip at 60 degrees
    north is about 0.036 degrees across and 0.018 high.
    """
    conn = duckdb.connect()
    conn.execute("INSTALL spatial; LOAD spatial;")
    conn.execute("CREATE TABLE chips (cx INTEGER, cy INTEGER, cov DOUBLE, geom GEOMETRY)")
    for cells, x0, y0, width, height in blocks:
        for cx, cy in sorted(cells):
            conn.execute(
                "INSERT INTO chips VALUES (?, ?, 100.0, ST_MakeEnvelope(?, ?, ?, ?))",
                [
                    cx,
                    cy,
                    x0 + cx * width,
                    y0 + cy * height,
                    x0 + (cx + 1) * width,
                    y0 + (cy + 1) * height,
                ],
            )
    return conn


def _block(x0: int, y0: int, w: int, h: int) -> set[tuple[int, int]]:
    return {(x0 + i, y0 + j) for i in range(w) for j in range(h)}


def _ring(x0: int, y0: int, w: int, h: int) -> set[tuple[int, int]]:
    return _block(x0, y0, w, h) - _block(x0 + 1, y0 + 1, w - 2, h - 2)


def _dropped_cells(conn, result) -> set[tuple[int, int]]:
    if not result.border_rowids:
        return set()
    rows = conn.execute(
        "SELECT cx, cy FROM chips WHERE rowid IN (SELECT unnest(?::BIGINT[]))",
        [result.border_rowids],
    ).fetchall()
    return {(r[0], r[1]) for r in rows}


class TestFindBorderChips:
    """Border detection across the cluster layouts the FTW datasets actually have."""

    def test_two_blocks_drop_both_interior_edges(self) -> None:
        """Estonia's shape: the edges facing the gap must go, not just the outer ring."""
        cells = _block(0, 0, 6, 6) | _block(12, 0, 6, 6)
        conn = _chips(cells)
        result = find_border_chips(conn, "chips", "geom", "cov")

        assert result.cluster_count == 2
        assert _dropped_cells(conn, result) == _ring(0, 0, 6, 6) | _ring(12, 0, 6, 6)
        conn.close()

    def test_many_small_blocks_each_get_their_own_border(self) -> None:
        """Cambodia's shape: every block is bordered independently."""
        origins = [(0, 0), (10, 0), (20, 0), (0, 10), (10, 10)]
        cells: set[tuple[int, int]] = set()
        expected: set[tuple[int, int]] = set()
        for x0, y0 in origins:
            cells |= _block(x0, y0, 5, 5)
            expected |= _ring(x0, y0, 5, 5)
        conn = _chips(cells)
        result = find_border_chips(conn, "chips", "geom", "cov")

        assert result.cluster_count == len(origins)
        assert _dropped_cells(conn, result) == expected
        conn.close()

    def test_enclosed_hole_is_not_a_border(self) -> None:
        """A lake inside a labelled block must not pull the border inward."""
        cells = _block(0, 0, 9, 9)
        occupied = cells - _block(4, 4, 2, 2)
        conn = _chips(cells, occupied=occupied)
        result = find_border_chips(conn, "chips", "geom", "cov")

        assert result.cluster_count == 1
        assert _dropped_cells(conn, result) == _ring(0, 0, 9, 9)
        conn.close()

    def test_wider_gap_setting_merges_neighbouring_blocks(self) -> None:
        """A gap narrower than the setting reads as one cluster, not two."""
        cells = _block(0, 0, 6, 6) | _block(8, 0, 6, 6)  # two-chip gap

        conn = _chips(cells)
        assert find_border_chips(conn, "chips", "geom", "cov", gap_chips=0).cluster_count == 2
        conn.close()

        conn = _chips(cells)
        assert find_border_chips(conn, "chips", "geom", "cov", gap_chips=6).cluster_count == 1
        conn.close()

    def test_unlabelled_chips_outside_every_cluster_are_dropped(self) -> None:
        """Chips holding no fields are not part of the labelled region."""
        cells = _block(0, 0, 5, 5) | {(20, 20)}
        conn = _chips(cells, occupied=_block(0, 0, 5, 5))
        result = find_border_chips(conn, "chips", "geom", "cov")

        assert (20, 20) in _dropped_cells(conn, result)
        conn.close()

    def test_no_occupied_chips_returns_nothing(self) -> None:
        conn = _chips(_block(0, 0, 3, 3), occupied=set())
        result = find_border_chips(conn, "chips", "geom", "cov")

        assert result.border_rowids == []
        assert result.cluster_count == 0
        conn.close()

    def test_single_chip_is_all_border(self) -> None:
        conn = _chips({(0, 0)})
        result = find_border_chips(conn, "chips", "geom", "cov")

        assert _dropped_cells(conn, result) == {(0, 0)}
        conn.close()

    def test_negative_gap_chips_is_rejected(self) -> None:
        conn = _chips(_block(0, 0, 3, 3))
        with pytest.raises(ValueError, match="gap_chips must be 0 or greater"):
            find_border_chips(conn, "chips", "geom", "cov", gap_chips=-1)
        conn.close()

    def test_wide_lon_lat_chips_lose_one_ring(self) -> None:
        """At 60 degrees north a chip is twice as wide as tall; still only the edge goes."""
        cells = _block(0, 0, 8, 8)
        conn = _lonlat_chips([(cells, 15.0, 60.0, 0.036, 0.018)])
        result = find_border_chips(conn, "chips", "geom", "cov")

        assert _dropped_cells(conn, result) == _ring(0, 0, 8, 8)
        conn.close()

    def test_chips_far_away_do_not_change_a_block_s_border(self) -> None:
        """A block's border must not move when chips at another latitude are added.

        Grid v0.3 added cells in northern Sweden, which shifted the median chip width
        the step used to measure in and flipped chips hundreds of km away.
        """
        north = _block(0, 0, 8, 8)
        conn = _lonlat_chips([(north, 15.0, 60.0, 0.036, 0.018)])
        alone = _dropped_cells(conn, find_border_chips(conn, "chips", "geom", "cov"))
        conn.close()

        south = {(x + 100, y) for x, y in _block(0, 0, 20, 20)}
        conn = _lonlat_chips([(north, 15.0, 60.0, 0.036, 0.018), (south, 15.0, 0.0, 0.018, 0.018)])
        with_south = _dropped_cells(conn, find_border_chips(conn, "chips", "geom", "cov"))
        conn.close()

        assert alone == {cell for cell in with_south if cell in north} == _ring(0, 0, 8, 8)

    def test_gap_narrower_than_the_setting_is_bridged_in_lon_lat(self) -> None:
        """One empty column between two blocks of wide chips is not a cluster edge."""
        cells = _block(0, 0, 6, 6) | _block(7, 0, 6, 6)
        conn = _lonlat_chips([(cells, 15.0, 60.0, 0.036, 0.018)])
        result = find_border_chips(conn, "chips", "geom", "cov")

        assert result.cluster_count == 1
        assert _dropped_cells(conn, result) == _ring(0, 0, 13, 6) - {(6, 0), (6, 5)}
        conn.close()

    def test_gap_of_exactly_the_setting_is_bridged(self) -> None:
        """Two empty columns with the default gap of 2 chips are still interior."""
        cells = _block(0, 0, 6, 6) | _block(8, 0, 6, 6)
        conn = _chips(cells)
        result = find_border_chips(conn, "chips", "geom", "cov")

        assert result.cluster_count == 1
        assert _dropped_cells(conn, result) == _ring(0, 0, 14, 6) & cells
        conn.close()

    def test_chips_cut_short_by_the_area_filter_do_not_move_the_border(self) -> None:
        """An outer column 0.5% narrower (as the 99.5% filter allows) keeps inner chips."""
        conn = _chips(_block(1, 0, 7, 8))
        for cy in range(8):  # outer column, trimmed 0.5% on its outer (west) side
            conn.execute(
                "INSERT INTO chips VALUES (0, ?, 100.0, ST_MakeEnvelope(?, ?, ?, ?))",
                [cy, 0.005 * W, cy * W, W, (cy + 1) * W],
            )
        result = find_border_chips(conn, "chips", "geom", "cov")

        assert _dropped_cells(conn, result) == _ring(0, 0, 8, 8)
        conn.close()

    def test_seam_just_under_the_gap_between_trimmed_chips_is_bridged(self) -> None:
        """A 1.99-chip seam between chips trimmed 0.5% on the seam side is one cluster."""
        conn = _chips(set())
        for cx0, x0, x1 in ((0, 0.0, 0.995 * W), (1, 2.985 * W, 3.98 * W)):
            for cy in range(6):
                conn.execute(
                    "INSERT INTO chips VALUES (?, ?, 100.0, ST_MakeEnvelope(?, ?, ?, ?))",
                    [cx0, cy, x0, cy * W, x1, (cy + 1) * W],
                )
        assert find_border_chips(conn, "chips", "geom", "cov").cluster_count == 1
        conn.close()

    @pytest.mark.parametrize("share", [0.05, 0.3])
    def test_narrow_edge_pieces_are_border_chips(self, share: float) -> None:
        """A cell cut under half a chip on the cluster edge must not escape the test.

        With min_chip_area off, cells cut at a UTM zone line are kept as narrow pieces,
        which used to grow so little that their neighbourhood stayed inside the region.
        """
        conn = _chips(_block(0, 0, 6, 8))
        for cy in range(8):
            conn.execute(
                "INSERT INTO chips VALUES (6, ?, 100.0, ST_MakeEnvelope(?, ?, ?, ?))",
                [cy, 6 * W, cy * W, (6 + share) * W, (cy + 1) * W],
            )
        result = find_border_chips(conn, "chips", "geom", "cov", chip_size_m=W)

        assert {(6, cy) for cy in range(8)} <= _dropped_cells(conn, result)
        conn.close()

    def test_sliver_triangle_on_the_edge_is_a_border_chip(self) -> None:
        """A triangular sliver (as at a zone line in lon/lat) grows as a full chip."""
        cells = _block(0, 0, 6, 8)
        conn = _lonlat_chips([(cells, 15.0, 60.0, 0.036, 0.018)])
        conn.execute(
            "INSERT INTO chips VALUES (6, 4, 100.0, ST_GeomFromText(?))",
            ["POLYGON ((15.216 60.072, 15.2165 60.072, 15.216 60.088, 15.216 60.072))"],
        )
        result = find_border_chips(conn, "chips", "geom", "cov", chip_size_m=2000)

        assert (6, 4) in _dropped_cells(conn, result)
        conn.close()
