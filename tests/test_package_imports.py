"""Importing the package is lightweight and resolves public names lazily.

Specification: docs/spec/system-overview.md §2 and §5 (Issue #28).

Contracts: SYS-02
"""
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
HEAVY_MODULES = ("torch", "cv2", "ultralytics", "deep_sort_realtime")


def _run_python(code: str) -> str:
    """Run ``code`` in a fresh interpreter at the repo root and return stdout."""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if result.returncode != 0:
        raise AssertionError(f"subprocess failed:\n{result.stderr}")
    return result.stdout.strip()


class PackageImportTest(unittest.TestCase):

    def test_light_submodules_do_not_load_heavy_dependencies(self):
        loaded = _run_python(
            "import sys\n"
            "import src.skialyze.pose_topology, src.skialyze.pose_analyzer\n"
            f"print(','.join(m for m in {HEAVY_MODULES!r} if m in sys.modules))\n"
        )
        self.assertEqual(loaded, "", f"heavy modules loaded: {loaded}")

    def test_public_names_resolve_on_first_access(self):
        output = _run_python(
            "import sys\n"
            "import src.skialyze as pkg\n"
            "before = 'src.skialyze.main' in sys.modules\n"
            "fn = pkg.process_video\n"
            "module = sys.modules['src.skialyze.main']\n"
            "print(before, callable(fn), fn is module.process_video,"
            " pkg.main is module, callable(pkg.process_image))\n"
        )
        self.assertEqual(output, "False True True True True")

    def test_main_attribute_is_the_submodule_on_first_access(self):
        output = _run_python(
            "import sys\n"
            "import src.skialyze as pkg\n"
            "module = pkg.main\n"
            "print(module is sys.modules['src.skialyze.main'],"
            " 'main' in pkg.__all__, '_importlib' in dir(pkg))\n"
        )
        self.assertEqual(output, "True False False")

    def test_unknown_attribute_raises_attribute_error(self):
        output = _run_python(
            "import src.skialyze as pkg\n"
            "try:\n"
            "    pkg.does_not_exist\n"
            "except AttributeError:\n"
            "    print('ok')\n"
        )
        self.assertEqual(output, "ok")


if __name__ == "__main__":
    unittest.main()
