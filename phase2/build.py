"""Recompile the changed TU and relink into a separate directory using Phase 1 objects."""
from pathlib import Path
import json
import shlex
import subprocess

root = Path.home() / ".cache/tinygpu"
src = root / "llama.cpp"
base = src / "build132"
out = root / "phase2"
tree = out / "source"
rel = Path("ggml/src/ggml-cuda/mmvq.cu")
patch = Path(__file__).with_name("four-warps.patch").resolve()
rev = "b052049276778d47eb216739c9e1537d764c5585"
def run(cmd, cwd):
    print(shlex.join(map(str, cmd)), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)
out.mkdir(exist_ok=True)
if not tree.exists():
    run(["git", "worktree", "add", "--detach", tree, rev], src)
if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tree, text=True).strip() != rev:
    raise ValueError("wrong source revision")
if not subprocess.check_output(["git", "diff"], cwd=tree):
    run(["git", "apply", patch], tree)
assert subprocess.check_output(["git", "diff"], cwd=tree) == patch.read_bytes()
entry = next(r for r in json.loads((base/"compile_commands.json").read_text()) if r["file"] == str(src/rel))
cwd = Path(entry["directory"])
cmd = shlex.split(entry["command"])
obj = out/"mmvq.cu.o"
cmd[cmd.index(str(src/rel))] = str(tree/rel)
cmd[cmd.index("-o")+1] = str(obj)
run(cmd, cwd)
d = Path("CMakeFiles/ggml-cuda.dir")
objs = shlex.split((cwd/d/"objects1.rsp").read_text())
objs[objs.index(str(d/"mmvq.cu.o"))] = str(obj)
cmd = shlex.split((cwd/d/"link.txt").read_text())
cmd = [arg for arg in cmd if not arg.startswith("-Wl,--dependency-file=")]
cmd[cmd.index("-o")+1] = str(out/"libggml-cuda.so.1")
idx = cmd.index("@"+str(d/"objects1.rsp"))
cmd[idx:idx+1] = objs
run(cmd, cwd)
