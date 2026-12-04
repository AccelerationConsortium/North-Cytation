"""Workflows must not raise once the run has started.

A raise in simulation is only information; in a live run it ends the experiment.
Pre-run checks (config, vial file, plate) may raise: nothing has been made yet.
After the run starts, a workflow does the helpful thing where it can (refill,
re-plan) and otherwise logs a warning and carries on. Physical problems (not
enough liquid, hardware faults) are North_Safe's to catch (pause_after_error).

Each checked workflow marks where its run starts with a comment line in execute()
containing RUN_MARKER. This test finds every function in the workflow file that
code after the marker can reach (calls or references, followed through the file)
and fails on any `raise` in them. The one allowed raise is the bare `raise` in
execute()'s final error handler, which reports a failure after cleanup.
Library code (North_Safe, workflows/helpers) is not checked here.
"""
import ast
import unittest
from pathlib import Path

RUN_MARKER = "RUN STARTS"
WORKFLOWS = Path(__file__).resolve().parents[1] / "workflows"

# Written before this rule; not checked yet. Remove a name once its workflow has the
# marker and passes. Never add to this list: new workflows must pass.
LEGACY = {
    "Degradation_serena.py", "SQ_Peptoid_LNP_test.py", "color_matching_bo.py", "dye_peak_scan.py",
    "fluorescence_calibration_workflow.py", "forced_parameter_pipetting.py",
    "pipette_calibration_workflow.py", "reservoir_calibration_workflow.py",
    "surfactant_grid_adaptive_concentrations.py", "surfactant_grid_ailsa.py",
    "surfactant_multidimensional_workflow.py", "surfactant_target_samples.py",
    "validate_all_calibrations.py", "vial_shuffle_capture_workflow.py",
}


def mid_run_raises(path):
    """[(line, function, source line)] for raises reachable after the run marker."""
    source = path.read_text(encoding="utf-8")
    lines = source.splitlines()
    tree = ast.parse(source)
    functions = {n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    execute = functions.get("execute")
    if execute is None:
        raise AssertionError(f"{path.name}: no execute()")
    marks = [i + 1 for i in range(execute.lineno - 1, execute.end_lineno) if RUN_MARKER in lines[i]]
    if len(marks) != 1:
        raise AssertionError(f"{path.name}: execute() needs exactly one '# ... {RUN_MARKER} ...' comment "
                             f"where the run starts (found {len(marks)})")
    mark = marks[0]

    def names_used(nodes):
        return {n.id for node in nodes for n in ast.walk(node)
                if isinstance(n, ast.Name) and n.id in functions and n.id != "execute"}

    after = [n for n in ast.walk(execute) if getattr(n, "lineno", 0) > mark]
    found = []
    allowed = {id(h.body[-1]) for h in ast.walk(execute) if isinstance(h, ast.ExceptHandler)
               and h.body and isinstance(h.body[-1], ast.Raise) and h.body[-1].exc is None}
    for n in after:
        if isinstance(n, ast.Raise) and id(n) not in allowed:
            found.append((n.lineno, "execute", lines[n.lineno - 1].strip()))
    todo, seen = list(names_used(after)), set()
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        fn = functions[name]
        for n in ast.walk(fn):
            if isinstance(n, ast.Raise):
                found.append((n.lineno, name, lines[n.lineno - 1].strip()))
        todo += names_used([fn]) - seen
    return sorted(set(found))


class NoMidRunRaiseTests(unittest.TestCase):
    def test_workflows_do_not_raise_after_the_run_starts(self):
        for path in sorted(WORKFLOWS.glob("*.py")):
            if path.name in LEGACY or "def execute" not in path.read_text(encoding="utf-8"):
                continue
            with self.subTest(workflow=path.name):
                found = mid_run_raises(path)
                self.assertEqual(found, [], f"{path.name} can raise after the run starts (warn and "
                                 "continue instead; North_Safe handles physical errors):\n" +
                                 "\n".join(f"  line {line} in {fn}(): {text}" for line, fn, text in found))

    def test_legacy_list_only_names_existing_workflows(self):
        missing = sorted(n for n in LEGACY if not (WORKFLOWS / n).is_file())
        self.assertEqual(missing, [], "Remove these from LEGACY")


if __name__ == "__main__":
    unittest.main()
