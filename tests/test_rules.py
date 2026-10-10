"""Enforce project rules (c) reproducible randomness and (d) no global mutable state.

Every ``.py`` file of the project is parsed with ``ast`` and checked for

* the global random state: the standard-library ``random`` module, and anything of
  ``numpy.random`` other than ``default_rng``, ``Generator`` and ``SeedSequence`` (so
  ``np.random.seed``, ``np.random.rand``, ``np.random.choice``, ... are all rejected), plus
  ``default_rng()`` called without a seed;
* module-level mutable containers: a list / dict / set (literal, comprehension or constructor
  call) assigned at module level to a name that is not an ALL_CAPS constant or ``__all__``.

The failure message lists EVERY offender, not only the first one.

Full reference documentation: ``tests/test_rules.txt``.
"""

from __future__ import annotations

import ast
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SKIPPED_DIRS = frozenset({"venv", ".venv", ".git", "__pycache__", "outputs", ".pytest_cache"})
# This file is not scanned: its own test cases are full of the forbidden patterns.
SKIPPED_FILES = frozenset({"tests/test_rules.py"})

# The only names of numpy.random that project code may use (rule c).
ALLOWED_NUMPY_RANDOM = frozenset({"default_rng", "Generator", "SeedSequence"})

# Calls that build a mutable container (rule d). list / dict / set are the builtins; the others
# are matched by their bare name or as the last part of a dotted name (collections.deque).
MUTABLE_FACTORIES = frozenset(
    {"list", "dict", "set", "bytearray", "defaultdict", "deque", "OrderedDict", "Counter"}
)

# Offences that are known and accepted: (file, offending name, why). Each entry must still match
# something, otherwise test_known_exceptions_are_still_needed fails and the entry must go.
KNOWN_EXCEPTIONS: tuple[tuple[str, str, str], ...] = (
    (
        "tests/test_environment.py",
        "numpy.random.RandomState",
        "negative test: Environment must REJECT a legacy RandomState; it is never drawn from",
    ),
    (
        "tests/test_hazard.py",
        "numpy.random.RandomState",
        "negative test: HazardModel must REJECT a legacy RandomState; it is never drawn from",
    ),
)


@dataclass(frozen=True)
class Offence:
    """One rule violation found in a source file.

    Attributes:
        path: The file, relative to the repository root, with forward slashes.
        line: The 1-based line number.
        name: What was found: a dotted name such as ``numpy.random.seed`` or ``random``, or the
            name of the variable for a mutable container.
        message: The explanation shown in the failure message.
    """

    path: str
    line: int
    name: str
    message: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: {self.message}"


def project_python_files(root: Path = REPO_ROOT) -> list[Path]:
    """Every ``.py`` file under ``root``, sorted, without the skipped folders and files."""
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIPPED_DIRS)
        for filename in sorted(filenames):
            path = Path(dirpath) / filename
            if filename.endswith(".py") and path.relative_to(root).as_posix() not in SKIPPED_FILES:
                found.append(path)
    return found


def _dotted(node: ast.AST) -> list[str] | None:
    """``["np", "random", "seed"]`` for the expression ``np.random.seed``; None if not a name."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    parts.reverse()
    return parts


class _RandomnessVisitor(ast.NodeVisitor):
    """Collects the uses of the global random state in one module.

    Two passes: ``collect_import`` is called for every import statement of the file first (so
    that the aliases are known wherever the import stands), then ``visit`` walks the tree.
    """

    def __init__(self, path: str) -> None:
        """Create a visitor for the file ``path`` with no offences and no aliases."""
        self.path = path
        self.offences: list[Offence] = []
        # Local name -> the dotted module / object it stands for ("np" -> "numpy").
        self.aliases: dict[str, str] = {}

    def _add(self, node: ast.AST, name: str, message: str) -> None:
        self.offences.append(Offence(self.path, getattr(node, "lineno", 0), name, message))

    def _check_numpy_random(self, node: ast.AST, attribute: str) -> None:
        if attribute not in ALLOWED_NUMPY_RANDOM:
            self._add(
                node,
                f"numpy.random.{attribute}",
                f"numpy.random.{attribute} is not allowed: use a seeded numpy.random.Generator "
                f"that is passed in explicitly (allowed: {', '.join(sorted(ALLOWED_NUMPY_RANDOM))})",
            )

    def collect_import(self, node: ast.Import | ast.ImportFrom) -> None:
        """Record the aliases of an import statement and flag a forbidden import."""
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "random" or alias.name.startswith("random."):
                    self._add(node, "random", "'import random': the standard-library random "
                              "module is global state; use a numpy.random.Generator")
                elif alias.name == "numpy" or alias.name.startswith("numpy."):
                    if alias.asname is None:
                        self.aliases["numpy"] = "numpy"  # "import numpy.random" binds "numpy"
                    else:
                        self.aliases[alias.asname] = alias.name
            return
        if node.level:
            return  # a relative import is a project module, never the standard library
        module = node.module or ""
        if module == "random" or module.startswith("random."):
            self._add(node, "random", "'from random import ...': the standard-library random "
                      "module is global state; use a numpy.random.Generator")
        elif module == "numpy":
            for alias in node.names:
                if alias.name == "random":
                    self.aliases[alias.asname or alias.name] = "numpy.random"
        elif module == "numpy.random":
            for alias in node.names:
                self._check_numpy_random(node, alias.name)
                self.aliases[alias.asname or alias.name] = f"numpy.random.{alias.name}"

    def visit_Import(self, node: ast.Import) -> None:
        """Imports were handled by ``collect_import``."""

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        """Imports were handled by ``collect_import``."""

    def _resolve(self, node: ast.AST) -> list[str] | None:
        """The fully qualified dotted name of an expression, if it starts at a known alias."""
        parts = _dotted(node)
        if parts is None or parts[0] not in self.aliases:
            return None
        return self.aliases[parts[0]].split(".") + parts[1:]

    def visit_Attribute(self, node: ast.Attribute) -> None:
        """Check a dotted name such as ``np.random.seed``."""
        full = self._resolve(node)
        if full is None:
            self.generic_visit(node)  # e.g. f(x).attr: look inside the call
            return
        if full[:2] == ["numpy", "random"]:
            if len(full) == 2:
                self._add(node, "numpy.random", "bare reference to the numpy.random module; "
                          "use numpy.random.default_rng / Generator / SeedSequence")
            else:
                self._check_numpy_random(node, full[2])

    def visit_Name(self, node: ast.Name) -> None:
        """Flag a bare name that stands for the numpy.random module."""
        if self.aliases.get(node.id) == "numpy.random":
            self._add(node, "numpy.random", "bare reference to the numpy.random module; "
                      "use numpy.random.default_rng / Generator / SeedSequence")

    def visit_Call(self, node: ast.Call) -> None:
        """Flag ``default_rng()`` without a seed, then look inside the call."""
        full = self._resolve(node.func)
        if full == ["numpy", "random", "default_rng"]:
            unseeded = (not node.args and not node.keywords) or (
                len(node.args) == 1
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value is None
            )
            if unseeded:
                self._add(node, "numpy.random.default_rng()", "default_rng() without a seed is "
                          "not reproducible; pass a seed or a SeedSequence")
        self.generic_visit(node)


def randomness_offences(source: str, path: str = "<source>") -> list[Offence]:
    """The uses of the global random state in ``source`` (rule c), in line order.

    Args:
        source: Python source code.
        path: The file name to put into the offences.

    Raises:
        SyntaxError: If ``source`` is not valid Python.
    """
    tree = ast.parse(source, filename=path)
    visitor = _RandomnessVisitor(path)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            visitor.collect_import(node)
    visitor.visit(tree)
    return sorted(visitor.offences, key=lambda offence: (offence.line, offence.name))


def _is_constant_name(name: str) -> bool:
    """True for ``__all__`` and for ALL_CAPS names (leading underscores ignored)."""
    if name == "__all__":
        return True
    stripped = name.lstrip("_")
    return bool(stripped) and stripped.isupper()


def _mutable_kind(value: ast.AST | None) -> str | None:
    """``"list"`` / ``"dict"`` / ... if ``value`` builds a mutable container, else None."""
    if isinstance(value, (ast.List, ast.ListComp)):
        return "list"
    if isinstance(value, (ast.Dict, ast.DictComp)):
        return "dict"
    if isinstance(value, (ast.Set, ast.SetComp)):
        return "set"
    if isinstance(value, ast.Call):
        parts = _dotted(value.func)
        if parts is not None and parts[-1] in MUTABLE_FACTORIES:
            return f"{parts[-1]}()"
    return None


def _module_level_statements(body: list[ast.stmt]) -> list[ast.stmt]:
    """The statements that run at import time: the body, and the blocks of if / try / with / loops.

    Function and class bodies are not module level and are not entered.
    """
    found: list[ast.stmt] = []
    for statement in body:
        found.append(statement)
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for field in ("body", "orelse", "finalbody"):
            found.extend(_module_level_statements(getattr(statement, field, None) or []))
        for handler in getattr(statement, "handlers", None) or []:
            found.extend(_module_level_statements(handler.body))
    return found


def mutable_global_offences(source: str, path: str = "<source>") -> list[Offence]:
    """Module-level assignments of a mutable container to a non-constant name (rule d).

    Args:
        source: Python source code.
        path: The file name to put into the offences.

    Raises:
        SyntaxError: If ``source`` is not valid Python.
    """
    offences: list[Offence] = []

    def check(target: ast.AST, value: ast.AST | None, line: int) -> None:
        if isinstance(target, (ast.Tuple, ast.List)):
            if isinstance(value, (ast.Tuple, ast.List)) and len(value.elts) == len(target.elts):
                for sub_target, sub_value in zip(target.elts, value.elts):
                    check(sub_target, sub_value, line)
            return
        kind = _mutable_kind(value)
        if kind is None or not isinstance(target, ast.Name) or _is_constant_name(target.id):
            return
        offences.append(
            Offence(
                path,
                line,
                target.id,
                f"module-level mutable {kind} assigned to {target.id!r}: pass state explicitly, "
                f"or make it an immutable ALL_CAPS constant (tuple, frozenset, MappingProxyType)",
            )
        )

    for statement in _module_level_statements(ast.parse(source, filename=path).body):
        if isinstance(statement, ast.Assign):
            for target in statement.targets:
                check(target, statement.value, statement.lineno)
        elif isinstance(statement, ast.AnnAssign):
            check(statement.target, statement.value, statement.lineno)
    return offences


def _scan(checker: Callable[[str, str], list[Offence]]) -> list[Offence]:
    """Run ``checker(source, path)`` over every project file and collect the offences."""
    offences: list[Offence] = []
    for file in project_python_files():
        relative = file.relative_to(REPO_ROOT).as_posix()
        offences.extend(checker(file.read_text(encoding="utf-8"), relative))
    return offences


def _is_known_exception(offence: Offence) -> bool:
    """True if ``offence`` is listed in ``KNOWN_EXCEPTIONS``."""
    return any(offence.path == path and offence.name == name for path, name, _ in KNOWN_EXCEPTIONS)


# ---------------------------------------------------------------------- the project


def test_the_scan_covers_the_project_and_skips_the_right_folders() -> None:
    files = {path.relative_to(REPO_ROOT).as_posix() for path in project_python_files()}
    for expected in (
        "env/graph.py", "env/hazard.py", "env/environment.py", "env/map_generator.py",
        "search/algorithms.py", "search/cost.py", "search/world_view.py",
        "agents/base.py", "agents/evacuee.py", "sim/engine.py", "sim/scenario.py", "sim/run.py",
        "eval/metrics.py", "eval/quick_compare.py", "viz/animate.py",
        "coordination/__init__.py", "uncertainty/__init__.py", "comms/__init__.py",
        "tests/test_graph.py", "tests/test_docs_exist.py",
    ):
        assert expected in files, expected
    assert "tests/test_rules.py" not in files
    assert not any(part in SKIPPED_DIRS for name in files for part in name.split("/"))


def test_no_global_random_state_anywhere_in_the_project() -> None:
    offences = [o for o in _scan(randomness_offences) if not _is_known_exception(o)]
    assert not offences, (
        f"{len(offences)} use(s) of the global random state (AGENTS.md rule c):\n"
        + "\n".join(str(o) for o in offences)
    )


def test_known_exceptions_are_still_needed() -> None:
    found = {(o.path, o.name) for o in _scan(randomness_offences)}
    stale = [f"{path}: {name}" for path, name, _ in KNOWN_EXCEPTIONS if (path, name) not in found]
    assert not stale, "KNOWN_EXCEPTIONS entries that no longer match anything:\n" + "\n".join(stale)


def test_no_module_level_mutable_containers_in_the_project() -> None:
    offences = _scan(mutable_global_offences)
    assert not offences, (
        f"{len(offences)} module-level mutable container(s) (AGENTS.md rule d):\n"
        + "\n".join(str(o) for o in offences)
    )


# ---------------------------------------------------------------------- the checkers themselves


@pytest.mark.parametrize(
    "source, name",
    [
        ("import random\n", "random"),
        ("import random as rnd\n", "random"),
        ("import os, random\n", "random"),
        ("from random import choice\n", "random"),
        ("from random import *\n", "random"),
        ("def f():\n    import random\n    return random.random()\n", "random"),
        ("import numpy as np\nnp.random.seed(0)\n", "numpy.random.seed"),
        ("import numpy\nnumpy.random.seed(0)\n", "numpy.random.seed"),
        ("import numpy as np\nx = np.random.rand(3)\n", "numpy.random.rand"),
        ("import numpy as np\nx = np.random.randint(0, 5)\n", "numpy.random.randint"),
        ("import numpy as np\nx = np.random.choice([1, 2])\n", "numpy.random.choice"),
        ("import numpy as np\nnp.random.shuffle(items)\n", "numpy.random.shuffle"),
        ("import numpy as np\nx = np.random.normal(0, 1)\n", "numpy.random.normal"),
        ("import numpy as np\nx = np.random.uniform()\n", "numpy.random.uniform"),
        ("import numpy as np\nx = np.random.permutation(4)\n", "numpy.random.permutation"),
        ("import numpy as np\nx = np.random.random()\n", "numpy.random.random"),
        ("import numpy as np\nr = np.random.RandomState(1)\n", "numpy.random.RandomState"),
        ("import numpy as np\nf = np.random.rand\n", "numpy.random.rand"),  # not even called
        ("import numpy as np\n\ndef f():\n    return [np.random.rand() for _ in range(3)]\n",
         "numpy.random.rand"),
        ("import numpy.random\nnumpy.random.seed(1)\n", "numpy.random.seed"),
        ("import numpy.random as npr\nnpr.seed(1)\n", "numpy.random.seed"),
        ("from numpy import random\nrandom.seed(1)\n", "numpy.random.seed"),
        ("from numpy import random as npr\nx = npr.rand()\n", "numpy.random.rand"),
        ("from numpy.random import seed\n", "numpy.random.seed"),
        ("from numpy.random import rand as r\n", "numpy.random.rand"),
        ("import numpy as np\nmodule = np.random\n", "numpy.random"),
        ("from numpy import random as npr\nmodule = npr\n", "numpy.random"),
        ("def f():\n    np.random.seed(3)\n\nimport numpy as np\n", "numpy.random.seed"),
        ("import numpy as np\nrng = np.random.default_rng()\n", "numpy.random.default_rng()"),
        ("import numpy as np\nrng = np.random.default_rng(None)\n", "numpy.random.default_rng()"),
        ("from numpy.random import default_rng\nrng = default_rng()\n",
         "numpy.random.default_rng()"),
    ],
)
def test_randomness_checker_flags(source: str, name: str) -> None:
    offences = randomness_offences(source, "snippet.py")
    assert [o.name for o in offences] == [name], offences
    assert offences[0].path == "snippet.py" and offences[0].line >= 1
    assert "snippet.py:" in str(offences[0])


@pytest.mark.parametrize(
    "source",
    [
        "import numpy as np\nrng = np.random.default_rng(42)\n",
        "import numpy as np\nrng = np.random.default_rng(seed)\n",
        "import numpy as np\nrng = np.random.default_rng(seed=7)\n",
        "import numpy as np\nseq = np.random.SeedSequence(3).spawn(2)\n",
        "import numpy as np\n\ndef f(rng: np.random.Generator) -> float:\n    return rng.random()\n",
        "import numpy as np\nok = isinstance(rng, np.random.Generator)\n",
        "from numpy.random import Generator, SeedSequence, default_rng\nrng = default_rng(1)\n",
        "import numpy\nrng = numpy.random.default_rng(numpy.random.SeedSequence(5))\n",
        # Methods of a Generator are fine, whatever they are called.
        "x = rng.random(3)\ny = rng.choice(4)\nrng.shuffle(items)\nz = rng.permutation(5)\n",
        "x = self.rng.integers(0, 3)\ny = env.rng.random()\n",
        # Names that merely look similar.
        "random_value = 3\nrandomness = [random_value]\n",
        "import numpy as np\nx = np.linalg.norm(v)\n",
        "from . import random\n",
        "# import random\ntext = 'np.random.seed(0) and import random'\n",
        '"""Docs may mention np.random.seed and import random."""\n',
        "",
    ],
)
def test_randomness_checker_accepts(source: str) -> None:
    assert randomness_offences(source) == []


def test_randomness_checker_reports_every_offence_in_line_order() -> None:
    source = (
        "import random\n"
        "import numpy as np\n"
        "\n"
        "np.random.seed(1)\n"
        "values = [np.random.rand(), np.random.default_rng(2).random()]\n"
        "random.shuffle(values)\n"
    )
    offences = randomness_offences(source, "many.py")
    assert [(o.line, o.name) for o in offences] == [
        (1, "random"), (4, "numpy.random.seed"), (5, "numpy.random.rand"),
    ]


@pytest.mark.parametrize(
    "source, name",
    [
        ("cache = {}\n", "cache"),
        ("registry = []\n", "registry"),
        ("seen = set()\n", "seen"),
        ("items = list()\n", "items"),
        ("table = dict()\n", "table"),
        ("table = dict(a=1)\n", "table"),
        ("names = {'a', 'b'}\n", "names"),
        ("pairs = {'a': 1}\n", "pairs"),
        ("squares = [i * i for i in range(3)]\n", "squares"),
        ("lookup = {i: i for i in range(3)}\n", "lookup"),
        ("unique = {i for i in range(3)}\n", "unique"),
        ("history: list[int] = []\n", "history"),
        ("_cache = {}\n", "_cache"),
        ("Mixed_Case = []\n", "Mixed_Case"),
        ("import collections\nqueue = collections.deque()\n", "queue"),
        ("from collections import defaultdict\ncounts = defaultdict(int)\n", "counts"),
        ("if True:\n    late = []\n", "late"),
        ("try:\n    import x\nexcept ImportError:\n    fallback = {}\n", "fallback"),
        ("a = b = []\n", "a"),
    ],
)
def test_mutable_global_checker_flags(source: str, name: str) -> None:
    offences = mutable_global_offences(source, "snippet.py")
    assert offences and offences[0].name == name, offences
    assert "module-level mutable" in str(offences[0])


@pytest.mark.parametrize(
    "source",
    [
        "MAPS = ['tiny', 'campus']\n",
        "_PRIVATE_KEYS = {'a', 'b'}\n",
        "DEFAULTS: dict[str, int] = {'a': 1}\n",
        "__all__ = ['f', 'g']\n",
        "names = ('a', 'b')\n",
        "keys = frozenset({'a', 'b'})\n",
        "from types import MappingProxyType\nplanners = MappingProxyType({'a': 1})\n",
        "NodeId = str\nEdgeKey = tuple[str, str]\n",
        "count = 0\nname = 'x'\nvalue = None\n",
        "limit = max([1, 2, 3])\n",
        "def f():\n    local = []\n    return local\n",
        "class C:\n    items = []\n",
        "class C:\n    def __init__(self):\n        self.items = {}\n",
        "x: list[int]\n",
        "first, second = [1, 2]\n",
        "",
    ],
)
def test_mutable_global_checker_accepts(source: str) -> None:
    assert mutable_global_offences(source) == []


def test_mutable_global_checker_reports_every_offence() -> None:
    source = "a = []\nB = []\nc, d = {}, 1\n\ndef f():\n    e = []\n\ng: set[int] = set()\n"
    offences = mutable_global_offences(source, "many.py")
    assert [(o.line, o.name) for o in offences] == [(1, "a"), (3, "c"), (8, "g")]
