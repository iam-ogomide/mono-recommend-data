# map_api.py - prints signatures and first docstring lines only (no function bodies)
import ast, sys, pathlib

def sig(fn):
    ret = f" -> {ast.unparse(fn.returns)}" if fn.returns else ""
    return f"{'async ' if isinstance(fn, ast.AsyncFunctionDef) else ''}def {fn.name}({ast.unparse(fn.args)}){ret}"

def doc(n):
    d = ast.get_docstring(n)
    return f"   # {d.splitlines()[0][:100]}" if d else ""

def walk(body, ind, out):
    for n in body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and (not n.name.startswith("_") or n.name == "__init__"):
            out.append(f"{ind}{sig(n)}{doc(n)}")
        elif isinstance(n, ast.ClassDef):
            out.append(f"{ind}class {n.name}{doc(n)}")
            walk(n.body, ind + "    ", out)

root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
for f in sorted(root.rglob("*.py")):
    if {"site-packages", "__pycache__", ".git", "tests", "e2e"} & set(f.parts):
        continue
    out = []
    walk(ast.parse(f.read_text(encoding="utf8", errors="replace")).body, "", out)
    if out:
        print(f"\n## {f.relative_to(root)}")
        print("\n".join(out))