"""A DAG of online transforms from named inputs to one output vector."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .normalization_base import FORMAT_VERSION, Normalizer, normalizer_from_dict


@dataclass(frozen=True)
class Node:
    """One step of a :class:`Graph`.

    The node concatenates the outputs of ``inputs`` (in the order given) and
    applies ``transform`` to the result; ``None`` means plain concatenation.
    Use a :class:`~onorm.Pipeline` to chain several transforms in one node.
    """

    inputs: Sequence[str]
    transform: Normalizer | None = None


@dataclass
class _Plan:
    order: list[str] = field(default_factory=list)
    widths: dict[str, int] = field(default_factory=dict)
    names: dict[str, list[str]] = field(default_factory=dict)


class Graph:
    """
    A directed acyclic graph of online transforms.

    Inputs are named vectors of fixed width.  Each :class:`Node` joins the
    vectors of its parents (inputs or other nodes) and transforms them.
    The graph's output is the concatenation of the ``output`` nodes.

    ``partial_fit_transform`` evaluates nodes in dependency order and fits
    every stateful transform on its parents' *transformed* values — the
    same rule :class:`~onorm.Pipeline` uses — so, for example, a whitening
    node learns from features that are already winsorized and encoded.

    The structure is validated at construction: names must be unique,
    references must exist, the graph must be acyclic, and each transform's
    ``n_dim`` must equal the combined width of its parents.

    Parameters
    ----------
    inputs : Mapping[str, int]
        Input name → width.
    nodes : Mapping[str, Node]
        Node name → node.
    output : str | Sequence[str]
        Node or input name(s) whose outputs form the result, in order.
    input_names : Mapping[str, Sequence[str]] | None
        Optional feature names per input (defaults to ``name`` for width-1
        inputs and ``name[i]`` otherwise).  Feature names propagate through
        the graph via :meth:`Normalizer.output_names`.

    Examples
    --------
    ```{python}
    import numpy as np
    from onorm import Graph, MultivariateNormalizer, Node, OneHotEncoder, Winsorizer

    g = Graph(
        inputs={"age": 1, "country": 1, "emb": 4},
        nodes={
            "age_w": Node(["age"], Winsorizer(n_dim=1, clip_q=(0.01, 0.99))),
            "country_oh": Node(["country"], OneHotEncoder(n_categories=3)),
            "x": Node(["age_w", "country_oh", "emb"], MultivariateNormalizer(n_dim=8)),
        },
        output="x",
    )
    z = g.partial_fit_transform(
        {"age": np.array([31.0]), "country": np.array([2.0]), "emb": np.zeros(4)}
    )
    assert z.shape == (g.n_out,)
    ```
    """

    def __init__(
        self,
        inputs: Mapping[str, int],
        nodes: Mapping[str, Node],
        output: str | Sequence[str],
        input_names: Mapping[str, Sequence[str]] | None = None,
    ) -> None:
        self.inputs = {name: int(width) for name, width in inputs.items()}
        self.nodes = dict(nodes)
        self.output = [output] if isinstance(output, str) else list(output)
        overlap = set(self.inputs) & set(self.nodes)
        if overlap:
            raise ValueError(f"Names used for both inputs and nodes: {sorted(overlap)}")
        self.input_names = {
            name: list(input_names[name])
            if input_names and name in input_names
            else ([name] if width == 1 else [f"{name}[{i}]" for i in range(width)])
            for name, width in self.inputs.items()
        }
        for name, names in self.input_names.items():
            if len(names) != self.inputs[name]:
                raise ValueError(
                    f"Input {name!r} has width {self.inputs[name]} but {len(names)} names"
                )
        self._plan = self._compile()

    # ── Structure ────────────────────────────────────────────────────

    def _compile(self) -> _Plan:
        for name in self.output:
            if name not in self.inputs and name not in self.nodes:
                raise ValueError(f"Output {name!r} is not an input or node")
        plan = _Plan(widths=dict(self.inputs), names=dict(self.input_names))
        visiting: set[str] = set()
        for name in self.nodes:
            self._visit(name, (name,), plan, visiting)
        names = [n for name in self.output for n in plan.names[name]]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ValueError(f"Output feature names are not unique: {duplicates}")
        return plan

    def _visit(self, name: str, path: tuple[str, ...], plan: _Plan, visiting: set[str]) -> None:
        """Depth-first resolution of *name*'s width and feature names."""
        if name in plan.widths:
            return
        if name not in self.nodes:
            raise ValueError(f"{path[-2]!r} references unknown input or node {name!r}")
        if name in visiting:
            cycle = " -> ".join((*path[path.index(name) :],))
            raise ValueError(f"Graph has a cycle: {cycle}")
        node = self.nodes[name]
        if not node.inputs:
            raise ValueError(f"Node {name!r} has no inputs")
        visiting.add(name)
        for parent in node.inputs:
            self._visit(parent, (*path, parent), plan, visiting)
        visiting.discard(name)

        width = sum(plan.widths[p] for p in node.inputs)
        names = [n for p in node.inputs for n in plan.names[p]]
        if node.transform is not None:
            if node.transform.n_dim != width:
                raise ValueError(
                    f"Node {name!r}: {type(node.transform).__name__} expects width "
                    f"{node.transform.n_dim}, but its inputs {list(node.inputs)} have width {width}"
                )
            width, names = node.transform.n_out, node.transform.output_names(names, name)
        plan.order.append(name)
        plan.widths[name] = width
        plan.names[name] = list(names)

    @property
    def n_out(self) -> int:
        """Width of the output vector."""
        return sum(self._plan.widths[name] for name in self.output)

    @property
    def output_names(self) -> list[str]:
        """Feature names of the output vector."""
        return [n for name in self.output for n in self._plan.names[name]]

    # ── Evaluation ───────────────────────────────────────────────────

    def _run(self, values: Mapping[str, np.ndarray], fit: bool) -> np.ndarray:
        missing = set(self.inputs) - set(values)
        if missing:
            raise ValueError(f"Missing graph inputs: {sorted(missing)}")
        results: dict[str, np.ndarray] = {}
        for name, width in self.inputs.items():
            x = np.asarray(values[name], dtype=np.float64).reshape(-1)
            if x.shape != (width,):
                raise ValueError(f"Input {name!r} must have width {width}, got shape {x.shape}")
            results[name] = x
        for name in self._plan.order:
            node = self.nodes[name]
            x = np.concatenate([results[p] for p in node.inputs] or [np.zeros(0)])
            if node.transform is not None:
                x = node.transform.partial_fit_transform(x) if fit else node.transform.transform(x)
            results[name] = x
        return np.concatenate([results[name] for name in self.output] or [np.zeros(0)])

    def partial_fit_transform(self, values: Mapping[str, np.ndarray]) -> np.ndarray:
        """Update every transform with this observation and return the output vector."""
        return self._run(values, fit=True)

    def transform(self, values: Mapping[str, np.ndarray]) -> np.ndarray:
        """Return the output vector without updating any state."""
        return self._run(values, fit=False)

    def reset(self) -> None:
        """Reset every transform."""
        for node in self.nodes.values():
            if node.transform is not None:
                node.transform.reset()

    # ── Serialization ────────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        """Serialize structure and every transform's state as JSON-compatible data."""
        return {
            "version": FORMAT_VERSION,
            "class": "Graph",
            "inputs": dict(self.inputs),
            "input_names": {k: list(v) for k, v in self.input_names.items()},
            "nodes": {
                name: {
                    "inputs": list(node.inputs),
                    "transform": None if node.transform is None else node.transform.to_dict(),
                }
                for name, node in self.nodes.items()
            },
            "output": list(self.output),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Graph:
        """Rebuild a graph serialized by :meth:`to_dict`."""
        if data.get("class") != "Graph" or data.get("version") != FORMAT_VERSION:
            raise ValueError("Not a serialized onorm Graph (or an unsupported version)")
        nodes = {
            name: Node(
                inputs=spec["inputs"],
                transform=None
                if spec["transform"] is None
                else normalizer_from_dict(spec["transform"]),
            )
            for name, spec in data["nodes"].items()
        }
        return cls(data["inputs"], nodes, data["output"], data["input_names"])
