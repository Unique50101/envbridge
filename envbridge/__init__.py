"""Convert saved Python notebooks without executing notebook code."""
import ast
import io
import json
from pathlib import Path
import re
import tokenize

TARGETS = {
    "colab": ("/content/data", "/content"),
    "kaggle": ("/kaggle/input", "/kaggle/working"),
    "jupyter": ("./data", "."),
    "vscode": ("./data", "."),
}
INPUTS = ("/content/drive/MyDrive", "/kaggle/input", "/content/data")
WORK = ("/kaggle/working", "/content")
MOUNT = re.compile(r"""from google\.colab import drive\s*\n\s*drive\.mount\(\s*(['"])/content/drive\1\s*\)\s*""")
INSTALL = re.compile(r"^(?P<space>\s*)!(?:python(?:3)? -m pip|pip3?) install (?P<args>[^;&|`$<>\\]+)$")


def rewrite(source, target, data, work, gpu):
    events = []
    if target != "colab" and MOUNT.fullmatch(source.strip()):
        return "# Place the required dataset under " + repr(data) + ".\n", ["Removed the standalone Google Drive mount. Supply the dataset at the target."]
    if source.lstrip().startswith("%%"):
        return source, ["Review: cell magic preserved."]
    lines = source.splitlines(keepends=True)
    masked = lines.copy()
    try:
        protected = set()
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type == tokenize.STRING and tok.start[0] != tok.end[0]:
                protected.update(range(tok.start[0],tok.end[0]+1))
    except (tokenize.TokenError, IndentationError):
        return source, ["Review: incomplete Python syntax preserved."]
    for i,line in enumerate(lines):
        if i+1 in protected:
            continue
        raw = line.rstrip("\r\n")
        if raw.lstrip().startswith(("!", "%")):
            match = INSTALL.fullmatch(raw)
            if match:
                lines[i] = match["space"] + "%pip install " + match["args"] + line[len(raw):]
                events.append("Changed shell pip to kernel-aware %pip.")
            elif not raw.lstrip().startswith("%pip "):
                events.append("Review: shell or magic command preserved.")
            masked[i] = raw[:len(raw)-len(raw.lstrip())] + "pass\n"
    code = "".join(masked)
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return source, ["Review: unsupported Python or IPython syntax preserved."]
    # AST columns are UTF-8 byte offsets. Apply edits right-to-left on the same line.
    edits = []
    prefixes = [(p,data) for p in INPUTS]+[(p,work) for p in WORK]
    prefixes += [("./data",data)]
    def edit(node, value):
        if node.lineno == node.end_lineno:
            edits.append((node.lineno-1,node.col_offset,node.end_col_offset,value))
    for node in ast.walk(tree):
        if isinstance(node,ast.Constant) and isinstance(node.value,str) and hasattr(node,"lineno"):
            value = node.value
            for prefix, dest in prefixes:
                if value == prefix or value.startswith(prefix+"/"):
                    result = dest.rstrip("/") + value[len(prefix):]
                    if result != value:
                        segment=ast.get_source_segment(code,node)
                        try: standalone=ast.literal_eval(segment)==value
                        except (SyntaxError,ValueError): standalone=False
                        if standalone and node.lineno==node.end_lineno:
                            edit(node,repr(result))
                            events.append(f"Mapped {value} to {result}.")
                        else:
                            events.append("Review: computed or multiline path preserved.")
                    break
        if isinstance(node,ast.Call) and ast.unparse(node.func)=="torch.device" and node.args and isinstance(node.args[0],ast.Constant) and node.args[0].value=="cuda":
            if gpu=="auto":
                edit(node.args[0],'"cuda" if torch.cuda.is_available() else "cpu"')
                events.append("Added CPU fallback to torch.device.")
            else:
                events.append("Review: CUDA device requested. Check the target accelerator.")
    if any(isinstance(n,ast.JoinedStr) for n in ast.walk(tree)):
        # A literal fragment of an f-string can share its parent's span.
        events.append("Review: check any paths built with f-strings.")
    if target!="colab" and ("google.colab" in code or "drive.mount(" in code):
        events.append("Review: Colab-specific integration preserved.")
    for i,left,right,value in sorted(set(edits),reverse=True):
        raw=lines[i].encode("utf8")
        lines[i]=(raw[:left]+value.encode("utf8")+raw[right:]).decode("utf8")
    return "".join(lines),list(dict.fromkeys(events))


def convert(path, target, *, output=None, data_root=None, work_root=None, gpu="keep"):
    """Write a fresh .ipynb and return the output path and per-cell change notes."""
    if target not in TARGETS or gpu not in {"keep","auto"}:
        raise ValueError("Choose a supported target and GPU mode.")
    path=Path(path)
    book=json.loads(path.read_text(encoding="utf8"))
    if not isinstance(book,dict) or book.get("nbformat")!=4 or not isinstance(book.get("cells"),list):
        raise ValueError("Expected a version 4 Jupyter notebook.")
    meta=book.setdefault("metadata",{})
    lang=meta.get("kernelspec",{}).get("language") or meta.get("language_info",{}).get("name","python")
    if lang.lower()!="python":
        raise ValueError("Only Python notebooks are supported.")
    data,work=TARGETS[target]
    notes=[]
    for i,cell in enumerate(book["cells"],1):
        if cell["cell_type"]!="code": continue
        source="".join(cell["source"])
        changed,events=rewrite(source,target,data_root or data,work_root or work,gpu)
        cell.update(source=changed,outputs=[],execution_count=None)
        if events: notes.append({"cell":i,"notes":events})
    for key in ("colab","kaggle","accelerator","gpuClass"):
        meta.pop(key,None)
    meta["kernelspec"]={"name":"python3","language":"python","display_name":"Python 3"}
    meta.pop("widgets",None)
    dest=Path(output) if output else path.with_name(path.stem+"."+target+".ipynb")
    contents=json.dumps(book,indent=1,ensure_ascii=False)+"\n"
    with dest.open("x",encoding="utf8") as stream: stream.write(contents)
    return {"target":target,"output":str(dest),"cells":notes}
