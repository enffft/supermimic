"""Bounded reverse contact graph search with fixed non-swing footholds per edge."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from .configuration import ContactConfiguration
from .equilibrium import is_wall
from .plant import UP
from .transition import Transition, TransitionSolver


@dataclass
class SearchNode:
    configuration: ContactConfiguration
    reverse_edges: list[Transition]
    cost: float

    def forward_edges(self):
        return [edge.reverse() for edge in reversed(self.reverse_edges)]


class ReverseSearch:
    def __init__(
        self,
        equilibrium,
        *,
        width=3,
        seed=42,
        preferred_height=0.15,
        first_front=None,
        max_wall_height_gap=None,
    ):
        self.solver = equilibrium
        self.plant = equilibrium.plant
        self.edges = TransitionSolver(equilibrium)
        self.width = width
        self.preferred_height = preferred_height
        self.first_front = first_front
        self.max_wall_height_gap = max_wall_height_gap
        self.samples = qmc.Sobol(6, scramble=True, seed=seed).random_base2(8)

    def footholds(self, state, leg, depth):
        p = self.plant
        point = state.contact_positions[leg]
        wall = is_wall(p, state)
        if wall[leg]:
            release_to_floor = wall.sum() != 1 or self.first_front in (None, leg)
            for x in (-0.16, -0.25, -0.10, -0.31):
                if release_to_floor:
                    for dy in (0, 0.04 if leg == 0 else -0.04):
                        yield np.array([x, point[1] + dy, 0]), UP
            if depth < 4:
                heights = (0.33, 0.24, 0.15, 0.44, self.preferred_height)
                for z in dict.fromkeys(heights):
                    if z < point[2] - 0.06:
                        yield np.array([0, point[1], z]), p.normal
        elif depth < 4:
            for dx, dy in (
                (-0.11, 0),
                (0.08, 0),
                (-0.18, 0),
                (-0.08, 0.03),
                (-0.08, -0.03),
                (0.09, 0.06 if leg in (0, 2) else -0.06),
            ):
                yield point + [dx, dy, 0], UP

    def endpoint(self, current, leg, goal, normal):
        feet, normals = current.contact_positions.copy(), current.contact_normals.copy()
        feet[leg], normals[leg] = goal, normal
        ref = current.pose.copy()
        wall = np.isclose(normals @ self.plant.normal, 1.0)
        if (
            self.max_wall_height_gap is not None
            and np.count_nonzero(wall) == 2
            and np.ptp(feet[wall, 2]) > self.max_wall_height_gap
        ):
            return []
        if np.allclose(normal, UP) and not np.allclose(current.contact_normals[leg], UP):
            walls = np.count_nonzero(np.isclose(normals @ self.plant.normal, 1))
            ref[0] -= 0.035
            ref[2] = 0.33 if walls else 0.285
            ref[3:7] = Rotation.from_euler("y", -0.44 if walls else -0.02).as_quat(
                scalar_first=True
            )
        return self.fit_stance(feet, normals, ref)

    def fit_stance(self, feet, normals, ref):
        mask = np.ones(4, dtype=bool)
        flat = np.allclose(normals, UP)
        spread = (0.23, 0.25, 0.24, 0.94, 1.25, 0.45)
        if flat:
            ref = ref.copy()
            ref[:2] = feet[:, :2].mean(axis=0) + [0.018, 0.0]
            ref[0] = min(ref[0], -0.35)
            ref[2] = 0.30
            heading = feet[:2, :2].mean(axis=0) - feet[2:, :2].mean(axis=0)
            yaw = np.arctan2(heading[1], heading[0])
            ref[3:7] = Rotation.from_euler("z", yaw).as_quat(scalar_first=True)
            spread = (0.115, 0.12, 0.10, 0.35, 0.40, 0.43)
        choices = self.solver.solve(
            feet,
            normals,
            mask,
            ref,
            samples=self.samples,
            spread=spread,
            budget=22,
            max_results=8,
        )
        if flat:
            choices.sort(
                key=lambda c: (
                    np.linalg.norm(c.configuration.base_pose[:3] - ref[:3])
                    + 0.20 * np.linalg.norm(c.configuration.base_pose[3:7] - ref[3:7])
                    + 0.025 * c.score
                )
            )
        return choices

    def search(self, finals, *, depth_limit=6):
        """Return the best explored branch or the first branch that reaches flat support."""
        beam = [SearchNode(c, [], 0.0) for c in finals]
        if not beam:
            raise ValueError("Supply at least one free-release validated final pose")
        best = beam[0]
        visited = set()
        for depth in range(depth_limit):
            options = []
            for node in beam:
                state = node.configuration
                for leg in range(4):
                    for goal, normal in self.footholds(state, leg, depth):
                        key = state.contact_positions.copy()
                        key[leg] = goal
                        key = tuple((key.ravel() / 0.025).round().astype(int))
                        if key in visited:
                            continue
                        visited.add(key)
                        for fit in self.endpoint(state, leg, goal, normal)[:2]:
                            edge = self.edges.solve(state, fit.configuration, leg)
                            if edge is None:
                                continue
                            cost = node.cost + 0.12 + 0.2 * fit.score
                            cost += np.linalg.norm(state.contact_positions[leg] - goal)
                            cost += 0.10 * np.linalg.norm(
                                state.joint_positions - fit.configuration.joint_positions
                            )
                            candidate = SearchNode(
                                fit.configuration, node.reverse_edges + [edge], cost
                            )
                            if not is_wall(self.plant, fit.configuration).any():
                                return candidate
                            options.append(candidate)
                            break
            if not options:
                break
            beam = sorted(options, key=self.rank)[: self.width]
            if not best.reverse_edges or self.rank(beam[0]) < self.rank(best):
                best = beam[0]
        return best

    def rank(self, node):
        wall = is_wall(self.plant, node.configuration)
        height = np.abs(node.configuration.contact_positions[wall, 2] - self.preferred_height).sum()
        return np.count_nonzero(wall), height + 0.35 * node.cost

    def floor_bridge(self, reset, near_wall):
        """Connect a flat stance to the Reset feet through bounded single-foot steps."""
        state = near_wall
        backward = []
        goal = reset.contact_positions
        if is_wall(self.plant, state).any():
            return [], False
        for _ in range(60):
            delta = goal - state.contact_positions
            distance = np.linalg.norm(delta, axis=1)
            if distance.max() < 1e-5:
                shift = pose_shift(state, reset)
                return [shift.reverse(), *[edge.reverse() for edge in backward[::-1]]], True
            options = []
            for leg in np.argsort(-distance):
                if distance[leg] < 1e-5:
                    continue
                for stride in (0.14, 0.085):
                    point = state.contact_positions[leg] + delta[leg] * min(
                        1, stride / distance[leg]
                    )
                    for fit in self.endpoint(state, int(leg), point, UP)[:2]:
                        edge = self.edges.solve(state, fit.configuration, int(leg))
                        if edge:
                            score = np.linalg.norm(
                                fit.configuration.contact_positions - goal, axis=1
                            ).sum()
                            options.append((score + 0.04 * fit.score, edge))
                            break
                    if options:
                        break
            if not options:
                return [edge.reverse() for edge in backward[::-1]], False
            edge = min(options, key=lambda pair: pair[0])[1]
            backward.append(edge)
            state = edge.end
        return [edge.reverse() for edge in backward[::-1]], False


def pose_shift(a, b):
    """Same-contact body adjustment; all masks stay active throughout."""
    return Transition(a, b, a, b, -1, 0.0, (0.02, 0.65, 0.02))
