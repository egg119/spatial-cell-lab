"""Memory-safe exact Euclidean nearest and fixed-radius spatial queries."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True, slots=True)
class NearestQuery:
    """Nearest distances and positions in the indexed target array."""

    distances: np.ndarray
    target_positions: np.ndarray


class SpatialIndex:
    """Exact cKDTree wrapper supporting normal and CytoMAP zero exclusion."""

    def __init__(self, coordinates: np.ndarray, row_keys: np.ndarray) -> None:
        coordinates = np.asarray(coordinates, dtype=np.float64)
        row_keys = np.asarray(row_keys, dtype=np.int64)
        if coordinates.ndim != 2 or coordinates.shape[1] not in {2, 3}:
            raise ValueError("Spatial coordinates must be an N×2 or N×3 array.")
        if len(coordinates) != len(row_keys):
            raise ValueError("Coordinate and row-key lengths differ.")
        if not np.isfinite(coordinates).all():
            raise ValueError("SpatialIndex coordinates must all be finite.")
        self.coordinates = coordinates
        self.row_keys = row_keys
        self.tree = cKDTree(coordinates) if len(coordinates) else None
        self._target_key_set = set(row_keys.tolist())
        self._unique_coordinates: np.ndarray | None = None
        self._unique_representative_positions: np.ndarray | None = None
        self._unique_tree: cKDTree | None = None

    def nearest(
        self,
        query_coordinates: np.ndarray,
        query_row_keys: np.ndarray,
        *,
        exclude_self: bool = True,
        exclude_all_zero_when_query_is_target: bool = False,
    ) -> NearestQuery:
        """Return exact nearest targets with row-identity or CytoMAP zero exclusion."""

        query = np.asarray(query_coordinates, dtype=np.float64)
        keys = np.asarray(query_row_keys, dtype=np.int64)
        if len(query) != len(keys):
            raise ValueError("Query coordinate and row-key lengths differ.")
        distances = np.full(len(query), np.nan, dtype=np.float64)
        positions = np.full(len(query), -1, dtype=np.int64)
        if self.tree is None or not len(query):
            return NearestQuery(distances, positions)
        if exclude_all_zero_when_query_is_target:
            query_is_target = np.fromiter((int(key) in self._target_key_set for key in keys), dtype=bool, count=len(keys))
            outside_target = ~query_is_target
            if outside_target.any():
                outside_distances, outside_positions = self.tree.query(query[outside_target], k=1, workers=-1)
                distances[outside_target] = np.asarray(outside_distances, dtype=np.float64)
                positions[outside_target] = np.asarray(outside_positions, dtype=np.int64)
            if query_is_target.any():
                self._ensure_unique_index()
                assert self._unique_tree is not None
                assert self._unique_coordinates is not None
                assert self._unique_representative_positions is not None
                k_unique = min(2, len(self._unique_coordinates))
                unique_distances, unique_positions = self._unique_tree.query(query[query_is_target], k=k_unique, workers=-1)
                distance_matrix = np.asarray(unique_distances, dtype=np.float64).reshape(int(query_is_target.sum()), k_unique)
                position_matrix = np.asarray(unique_positions, dtype=np.int64).reshape(int(query_is_target.sum()), k_unique)
                selected_distances = np.full(int(query_is_target.sum()), np.nan, dtype=np.float64)
                selected_positions = np.full(int(query_is_target.sum()), -1, dtype=np.int64)
                for candidate in range(k_unique):
                    available = (selected_positions < 0) & (distance_matrix[:, candidate] != 0)
                    selected_distances[available] = distance_matrix[available, candidate]
                    selected_positions[available] = self._unique_representative_positions[position_matrix[available, candidate]]
                distances[query_is_target] = selected_distances
                positions[query_is_target] = selected_positions
            return NearestQuery(distances, positions)
        k = min(2 if exclude_self else 1, len(self.coordinates))
        raw_distances, raw_positions = self.tree.query(query, k=k, workers=-1)
        distance_matrix = np.asarray(raw_distances, dtype=np.float64).reshape(len(query), k)
        position_matrix = np.asarray(raw_positions, dtype=np.int64).reshape(len(query), k)
        for candidate in range(k):
            candidate_positions = position_matrix[:, candidate]
            available = positions < 0
            if exclude_self:
                available &= self.row_keys[candidate_positions] != keys
            positions[available] = candidate_positions[available]
            distances[available] = distance_matrix[available, candidate]
        return NearestQuery(distances, positions)

    def radius_count(
        self,
        query_coordinates: np.ndarray,
        query_row_keys: np.ndarray,
        radius: float,
        *,
        include_boundary: bool = True,
        exclude_self: bool = True,
        exclude_all_zero_when_query_is_target: bool = False,
    ) -> np.ndarray:
        """Count targets within a radius without materializing neighbor lists."""

        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("Radius must be a positive finite number.")
        query = np.asarray(query_coordinates, dtype=np.float64)
        keys = np.asarray(query_row_keys, dtype=np.int64)
        if len(query) != len(keys):
            raise ValueError("Query coordinate and row-key lengths differ.")
        if self.tree is None or not len(query):
            return np.zeros(len(query), dtype=np.int64)
        effective_radius = radius if include_boundary else float(np.nextafter(radius, -np.inf))
        counts = np.asarray(
            self.tree.query_ball_point(query, effective_radius, return_length=True, workers=-1),
            dtype=np.int64,
        )
        if exclude_all_zero_when_query_is_target:
            query_is_target = np.fromiter(
                (int(key) in self._target_key_set for key in keys), dtype=bool, count=len(keys)
            )
            zero_counts = np.asarray(
                self.tree.query_ball_point(query[query_is_target], 0.0, return_length=True, workers=-1),
                dtype=np.int64,
            )
            counts[query_is_target] -= zero_counts
        elif exclude_self:
            contains_self = np.fromiter((int(key) in self._target_key_set for key in keys), dtype=bool, count=len(keys))
            counts[contains_self] -= 1
        return counts

    def radius_members(self, query_coordinate: np.ndarray, radius: float) -> np.ndarray:
        """Return target positions at distance <= radius for one independent grid center.

        A single-center query bounds temporary memory; no row self-exclusion applies.
        Existing count and nearest methods are unchanged.
        """
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("Radius must be a positive finite number.")
        query = np.asarray(query_coordinate, dtype=np.float64)
        if query.shape != (self.coordinates.shape[1],) or not np.isfinite(query).all():
            raise ValueError("Grid center must have finite coordinates matching the index dimensions.")
        if self.tree is None:
            return np.empty(0, dtype=np.int64)
        return np.asarray(self.tree.query_ball_point(query, radius, return_sorted=True), dtype=np.int64)

    def _ensure_unique_index(self) -> None:
        """Build a target-coordinate index lazily for CytoMAP zero exclusion."""

        if self._unique_tree is not None or not len(self.coordinates):
            return
        unique_coordinates, representative_positions = np.unique(self.coordinates, axis=0, return_index=True)
        self._unique_coordinates = unique_coordinates
        self._unique_representative_positions = representative_positions.astype(np.int64, copy=False)
        self._unique_tree = cKDTree(unique_coordinates)
