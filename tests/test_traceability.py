"""Test lifecycle checks from docs/spec/change-protocol.md §6 (stdlib only).

Contracts: TEST-02
"""
import ast
import re
import unittest
from pathlib import Path
from typing import Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = REPO_ROOT / "tests"
MATRIX_PATH = REPO_ROOT / "docs" / "spec" / "verification-matrix.md"

_ROW_RE = re.compile(r"^\|\s*([A-Z]+-\d{2})\s*\|(.*)$")
_CONTRACTS_RE = re.compile(r"^Contracts:\s*(.+?)\s*$", re.MULTILINE)
_ID_RE = re.compile(r"^[A-Z]+-\d{2}$")
_TEST_PATH_RE = re.compile(r"`(tests/test_[A-Za-z0-9_]+\.py)`")
_ISSUE_RE = re.compile(r"#\d+|/issues/\d+")
_SKIP_CALLS = {"skip", "skipIf", "skipUnless", "skipTest", "SkipTest"}
_BARE_FORBIDDEN = {"skip", "expectedFailure"}
_RETIRED_MARK = "**Retired**"
# Columns after the ID: statement, implementation, evidence/status, follow-up.
_STATUS_COLUMN = 2


def parse_matrix(text: str) -> Dict[str, bool]:
    """Return ``{contract_id: is_retired}`` for the main matrix table rows.

    A row is retired only when its evidence/status column carries the mark.
    """
    rows: Dict[str, bool] = {}
    for line in text.splitlines():
        match = _ROW_RE.match(line)
        if match:
            columns = [column.strip() for column in match.group(2).split("|")]
            status = columns[_STATUS_COLUMN] if len(columns) > _STATUS_COLUMN else ""
            rows[match.group(1)] = _RETIRED_MARK in status
    return rows


def matrix_test_paths(text: str) -> List[str]:
    """Return every ``tests/test_*.py`` path named in the matrix."""
    return sorted(set(_TEST_PATH_RE.findall(text)))


def _parse(source: str) -> ast.Module:
    return ast.parse(source.lstrip("﻿"))


def declared_contracts(source: str) -> Optional[List[str]]:
    """Return the IDs on the docstring's single ``Contracts:`` line, or None.

    None also covers a docstring with more than one ``Contracts:`` line.
    """
    docstring = ast.get_docstring(_parse(source)) or ""
    matches = _CONTRACTS_RE.findall(docstring)
    if len(matches) != 1:
        return None
    return [part.strip() for part in matches[0].split(",") if part.strip()]


def _call_name(node: ast.AST) -> Optional[str]:
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    return None


def _literal_texts(node: ast.AST) -> List[str]:
    """Return every string literal inside ``node`` (f-string and ``+`` parts)."""
    return [
        child.value for child in ast.walk(node)
        if isinstance(child, ast.Constant) and isinstance(child.value, str)
    ]


def unlinked_skips(source: str) -> List[int]:
    """Return line numbers of unlinked skips, bare ``skip`` and expectedFailure.

    A skip's reason must contain an Issue link in its literal text; a reason
    held only in a variable is reported.
    """
    tree = _parse(source)
    called = {id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
    problems = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _call_name(node.func) in _SKIP_CALLS:
            arguments = [*node.args, *(keyword.value for keyword in node.keywords)]
            texts = [text for arg in arguments for text in _literal_texts(arg)]
            if not any(_ISSUE_RE.search(text) for text in texts):
                problems.append(node.lineno)
        elif (isinstance(node, (ast.Attribute, ast.Name))
              and id(node) not in called
              and _call_name(node) in _BARE_FORBIDDEN):
            problems.append(node.lineno)
    return sorted(set(problems))


class TraceabilityHelperTests(unittest.TestCase):
    """The checker itself, on synthetic input."""

    def test_parse_matrix_reads_ids_and_retired_rows(self):
        text = (
            "| ID | A | B | C | D |\n| --- | --- | --- | --- | --- |\n"
            "| SCORE-01 | x | y | Code | z |\n"
            "| OLD-01 | x | y | **Retired** | z |\n"
            "| NEW-01 | Replaces **Retired** OLD-01 | y | Code | z |\n"
            "| WEB-P01–P09 | [Product](web/product.md) | t |\n"
        )
        self.assertEqual(
            parse_matrix(text),
            {"SCORE-01": False, "OLD-01": True, "NEW-01": False},
        )

    def test_declared_contracts_requires_the_docstring_line(self):
        self.assertEqual(
            declared_contracts('"""Doc.\n\nContracts: CLI-01, CMP-02\n"""\n'),
            ["CLI-01", "CMP-02"],
        )
        self.assertIsNone(declared_contracts('"""Doc mentioning CLI-01."""\n'))
        self.assertIsNone(declared_contracts("x = 1\n"))

    def test_declared_contracts_rejects_more_than_one_line(self):
        source = '"""Doc.\n\nContracts: CLI-01\nContracts: CMP-02\n"""\n'
        self.assertIsNone(declared_contracts(source))

    def test_declared_contracts_accepts_a_utf8_bom(self):
        self.assertEqual(
            declared_contracts('﻿"""Doc.\n\nContracts: CLI-01\n"""\n'),
            ["CLI-01"],
        )

    def test_unlinked_skips_flags_missing_issue_links(self):
        source = (
            "import unittest\n"
            "@unittest.skip('needs CUDA, see #16')\n"
            "def a(): pass\n"
            "@unittest.skipIf(True, 'flaky')\n"
            "def b(): pass\n"
            "@unittest.expectedFailure\n"
            "def c(): pass\n"
            "def d(self): self.skipTest('https://github.com/o/r/issues/3')\n"
        )
        self.assertEqual(unlinked_skips(source), [4, 6])

    def test_unlinked_skips_covers_bare_skip_and_skiptest_exception(self):
        source = (
            "import unittest\n"
            "@unittest.skip\n"
            "def a(): pass\n"
            "raise unittest.SkipTest('no GPU')\n"
            "raise unittest.SkipTest('no GPU, see #16')\n"
        )
        self.assertEqual(unlinked_skips(source), [2, 4])

    def test_unlinked_skips_reads_fstring_and_concatenated_reasons(self):
        source = (
            "def a(self, x):\n"
            "    self.skipTest(f'need {x}, see #28')\n"
            "    self.skipTest('need ' + 'it, see #28')\n"
            "    self.skipTest(f'need {x}')\n"
        )
        self.assertEqual(unlinked_skips(source), [4])

    def test_matrix_test_paths_extracts_backticked_paths(self):
        text = "| A-01 | x | y | `tests/test_a.py` and `tests/test_b.py` | z |"
        self.assertEqual(matrix_test_paths(text), ["tests/test_a.py", "tests/test_b.py"])


class RepositoryTraceabilityTests(unittest.TestCase):
    """The rules applied to this repository's tests and matrix."""

    @classmethod
    def setUpClass(cls):
        cls.matrix_text = MATRIX_PATH.read_text(encoding="utf-8")
        cls.rows = parse_matrix(cls.matrix_text)
        cls.modules = {
            path.name: path.read_text(encoding="utf-8-sig")
            for path in sorted(TESTS_DIR.glob("test_*.py"))
        }

    def test_every_test_module_declares_contracts(self):
        for name, source in self.modules.items():
            with self.subTest(module=name):
                contracts = declared_contracts(source)
                self.assertTrue(
                    contracts, f"{name} needs exactly one 'Contracts:' docstring line"
                )

    def test_declared_contracts_exist_and_are_not_retired(self):
        for name, source in self.modules.items():
            for contract in declared_contracts(source) or []:
                with self.subTest(module=name, contract=contract):
                    self.assertRegex(contract, _ID_RE)
                    self.assertIn(contract, self.rows, "unknown contract ID")
                    self.assertFalse(self.rows[contract], "contract ID is retired")

    def test_matrix_test_references_exist(self):
        for relative in matrix_test_paths(self.matrix_text):
            with self.subTest(path=relative):
                self.assertTrue((REPO_ROOT / relative).is_file())

    def test_skips_link_an_issue(self):
        for name, source in self.modules.items():
            with self.subTest(module=name):
                self.assertEqual(unlinked_skips(source), [])


if __name__ == "__main__":
    unittest.main()
