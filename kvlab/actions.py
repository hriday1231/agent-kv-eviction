"""Which command a reply issues, and whether SWE-agent could run it.
Every rule comes from SWE-agent's own system prompt, which every trajectory carries.
"""
from __future__ import annotations

import re
import shlex

DOC = re.compile(r"(?m)^(\w+):\n  docstring: .*\n  signature: (.+)$")
ARG = re.compile(r"(?m)^    - (\w+) \((\w+)\) \[(required|optional)\]")
MARK = re.compile(r"(?m)^```[^\n]*$")
EDIT_HEAD = re.compile(r"edit\s+\d+:\d+")

INTERACTIVE = {"vim", "vi", "nano", "emacs", "less", "more", "man", "top", "htop"}
REPLS = {"python", "python3", "ipython"}        # interactive only when given nothing to run


def documented(system_prompt: str) -> dict[str, list[tuple[str, str, bool]]]:
    """Each documented command's arguments in order, as (name, type, required)."""
    section = system_prompt[system_prompt.index("COMMANDS:"):
                            system_prompt.index("RESPONSE FORMAT:")]
    found = list(DOC.finditer(section))
    out = {}
    for k, m in enumerate(found):
        body = section[m.end():found[k + 1].start() if k + 1 < len(found) else len(section)]
        out[m.group(1)] = [(a, t, r == "required") for a, t, r in ARG.findall(body)]
    return out


def blocks(reply: str) -> list[str]:
    """The contents of a reply's fenced blocks. Lines opening with ``` pair up in order."""
    marks = list(MARK.finditer(reply))
    return [reply[a.end():b.start()].strip("\n") for a, b in zip(marks[0::2], marks[1::2])]


def command(reply: str | None) -> str | None:
    """SWE-agent runs the last fenced block of a reply, so that block holds the command."""
    found = blocks(reply or "")
    return found[-1].strip() if found else None


def name(cmd: str | None) -> str | None:
    return cmd.split()[0] if cmd and cmd.split() else None


def well_formed(cmd: str, docs: dict) -> bool:
    """A documented command whose arguments match its signature in number and type, or one
    line of any shell command that isn't interactive."""
    lines = cmd.split("\n")
    head = lines[0].strip()
    if name(head) == "edit":
        return (EDIT_HEAD.fullmatch(head) is not None and len(lines) >= 2
                and lines[-1].strip() == "end_of_edit")
    if len(lines) != 1:
        return False
    try:
        words = shlex.split(head)
    except ValueError:                                  # unbalanced quotes
        return False
    if not words:
        return False
    word, args = words[0], words[1:]
    if word in docs:
        spec = docs[word]
        if not sum(r for _, _, r in spec) <= len(args) <= len(spec):
            return False
        return all(t != "integer" or re.fullmatch(r"-?\d+", a) is not None
                   for (_, t, _), a in zip(spec, args))
    if word in INTERACTIVE or (word in REPLS and not args):
        return False
    return True


def judge(reply: str, docs: dict) -> dict:
    """Everything the analysis needs about one reply."""
    found = blocks(reply)
    cmd = found[-1].strip() if found else None
    return {"command": cmd, "name": name(cmd), "one_block": len(found) == 1,
            "valid": len(found) == 1 and bool(cmd) and well_formed(cmd, docs)}
