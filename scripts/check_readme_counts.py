"""Read-only checker ensuring README test counts match actual test suites."""

import os
import re
import subprocess
import sys


def _count_pytest_collected(python_exe):
  proc = subprocess.run(
    [python_exe, "-m", "pytest", "--collect-only", "-q"],
    capture_output=True,
    text=True,
    check=False,
  )
  if proc.returncode != 0:
    raise RuntimeError(f"pytest --collect-only failed:\n{proc.stdout}\n{proc.stderr}")
  lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
  node_ids = [line for line in lines if "::" in line and not line.startswith("=")]
  modules = {nid.split("::", 1)[0].replace("\\", "/") for nid in node_ids}
  return len(node_ids), len(modules)


def _count_node_tests(test_path):
  proc = subprocess.run(
    ["node", "--test", test_path],
    capture_output=True,
    text=True,
    check=False,
  )
  if proc.returncode != 0:
    raise RuntimeError(f"node --test {test_path} failed:\n{proc.stdout}\n{proc.stderr}")
  combined = proc.stdout + "\n" + proc.stderr
  m = re.search(r"#\s+tests\s+(\d+)", combined)
  if not m:
    m = re.search(r"tests\s+(\d+)", combined)
  if not m:
    raise RuntimeError(f"Could not parse test count from node output for {test_path}:\n{combined}")
  return int(m.group(1))


def main():
  python_exe = sys.executable
  with open("README.md", "r", encoding="utf-8") as f:
    readme = f.read()

  pytest_count, pytest_modules = _count_pytest_collected(python_exe)
  state_count = _count_node_tests(os.path.join("tests", "js", "state.test.mjs"))
  diagram_count = _count_node_tests(os.path.join("tests", "js", "diagramGeometry.test.mjs"))
  node_total = state_count + diagram_count

  expected_snippets = [
    f"{pytest_count} passed across {pytest_modules} pytest modules",
    f"{state_count}/{state_count} visualizer state & hash tests",
    f"{diagram_count}/{diagram_count} diagram geometry tests",
    f"{node_total} Node tests (state {state_count}, diagram {diagram_count})",
  ]
  missing = [s for s in expected_snippets if s not in readme]
  if missing:
    print("README test count drift detected. Missing:", file=sys.stderr)
    for s in missing:
      print(f"  - {s}", file=sys.stderr)
    return 1

  print(
    f"README counts OK: {pytest_count} pytest ({pytest_modules} modules), "
    f"{node_total} Node (state {state_count}, diagram {diagram_count})"
  )
  return 0


if __name__ == "__main__":
  sys.exit(main())
