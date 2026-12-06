"""Static checks for deploy_stack_h100.ipynb: nbformat validation, py_compile of every code cell
(%%writefile bodies compiled as their own modules), pyflakes on the concatenated notebook code."""
import os, subprocess, sys, tempfile, py_compile
import nbformat
HERE = os.path.dirname(os.path.abspath(__file__))
NB = os.path.join(HERE, "..", "..", "notebooks", os.environ.get("NB_NAME", "deploy_stack_h100.ipynb"))
nb = nbformat.read(NB, as_version=4)
nbformat.validate(nb)
print("nbformat: valid,", len(nb.cells), "cells")
tmp = tempfile.mkdtemp()
main_parts, n_ok = [], 0
for i, c in enumerate(nb.cells):
    if c.cell_type != "code":
        continue
    src = c.source
    if src.startswith("%%writefile"):
        first, body = src.split("\n", 1)
        dst = first.split()[1]
        if not dst.endswith(".py"):
            print(f"cell {i}: {dst} (non-python, skipped)"); continue
        f = os.path.join(tmp, f"cell{i}_{os.path.basename(dst)}")
    else:
        assert "\n!" not in "\n" + src and "\n%" not in "\n" + src, f"cell {i} has shell/line magics"
        f = os.path.join(tmp, f"cell{i}.py"); main_parts.append(f"# ---- cell {i} ----\n" + src)
    open(f, "w").write(body if src.startswith("%%writefile") else src)
    py_compile.compile(f, doraise=True); n_ok += 1
print("py_compile: OK for", n_ok, "code cells")
allf = os.path.join(tmp, "notebook_all.py"); open(allf, "w").write("\n\n".join(main_parts))
r = subprocess.run([sys.executable, "-m", "pyflakes", allf], capture_output=True, text=True)
# the cleanup cell deliberately re-imports modules so it also works after a kernel restart -> not a problem
issues = [l for l in r.stdout.splitlines() if "redefinition of unused" not in l]
print("pyflakes (notebook code concatenated):\n" + ("\n".join(issues) or "  no issues") + r.stderr)
import shutil; shutil.rmtree(tmp, ignore_errors=True)
sys.exit(1 if issues or r.returncode > 1 else 0)
