"""SWE-agent trajectories rendered as model input, with every token labeled by segment type.
The labels follow fixed rules on message roles and SWE-agent's output formats.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

LABELS = [
    "template",              # chat markup; excluded from content shares
    "system_instructions",
    "tool_docs",
    "issue",
    "task_instructions",
    "reasoning",
    "action",
    "obs_file",
    "obs_search",
    "obs_edit_error",
    "obs_exec",
    "obs_status",
]
LABEL_ID = {name: i for i, name in enumerate(LABELS)}

ROLE = {"system": "system", "user": "user", "ai": "assistant"}

COMMANDS = re.compile(r"(?m)^COMMANDS:")
RESPONSE_FORMAT = re.compile(r"(?m)^RESPONSE FORMAT:")
INSTRUCTIONS = re.compile(r"(?m)^INSTRUCTIONS:")
# The footer SWE-agent appends to every observation, with the blank lines before it.
FOOTER = re.compile(r"\n*\(Open file: [^\n]*\)\n\(Current directory: [^\n]*\)\nbash-\$\s*$")
SEARCH = re.compile(r"(Found \d+ (matches|files)|No matches found|More than \d+ files matched)")
EDIT_ERROR = "Your proposed edit has introduced new syntax error"
FENCE = "```"
HEADER = 400          # the longest chat-template markup before a message's content, in characters


@dataclass
class Span:
    start: int        # character offsets into the rendered text, end exclusive
    end: int
    label: str
    message: int      # index of the source message in the trajectory


def messages(traj: list[dict]) -> list[dict]:
    """The trajectory as chat messages. SWE-agent stores the system prompt in its own field."""
    out = []
    for m in traj:
        text = m["system_prompt"] if m["role"] == "system" else m["text"]
        out.append({"role": ROLE[m["role"]], "content": text or ""})
    return out


def _system(text: str) -> list[tuple[int, int, str]]:
    c, r = COMMANDS.search(text), RESPONSE_FORMAT.search(text)
    if c and r and c.start() < r.start():
        return [(0, c.start(), "system_instructions"),
                (c.start(), r.start(), "tool_docs"),
                (r.start(), len(text), "system_instructions")]
    return [(0, len(text), "system_instructions")]


def _split_footer(text: str) -> tuple[int, list[tuple[int, int, str]]]:
    f = FOOTER.search(text)
    if not f:
        return len(text), []
    return f.start(), [(f.start(), len(text), "obs_status")]


def _task(text: str) -> list[tuple[int, int, str]]:
    body_end, footer = _split_footer(text)
    i = INSTRUCTIONS.search(text, 0, body_end)
    if i:
        return [(0, i.start(), "issue"), (i.start(), body_end, "task_instructions")] + footer
    return [(0, body_end, "issue")] + footer


def observation_label(body: str) -> str:
    head = body.lstrip()
    if head.startswith("[File: "):
        return "obs_file"
    if SEARCH.match(head):
        return "obs_search"
    if head.startswith(EDIT_ERROR):
        return "obs_edit_error"
    return "obs_exec"


def _observation(text: str) -> list[tuple[int, int, str]]:
    body_end, footer = _split_footer(text)
    return [(0, body_end, observation_label(text[:body_end]))] + footer


def _assistant(text: str) -> list[tuple[int, int, str]]:
    fences = [m.start() for m in re.finditer(re.escape(FENCE), text)]
    if len(fences) < 2:
        return [(0, len(text), "reasoning")]
    opener = fences[-2]
    return [(0, opener, "reasoning"), (opener, len(text), "action")]


def render(traj: list[dict]) -> tuple[str, list[Span]]:
    """Qwen2.5's chat-template rendering with labeled character spans, the same text as
    tokenizer.apply_chat_template(messages(traj), tokenize=False)."""
    parts: list[str] = []
    spans: list[Span] = []
    pos = 0
    first_user = True
    for k, m in enumerate(messages(traj)):
        head = f"<|im_start|>{m['role']}\n"
        parts.append(head)
        spans.append(Span(pos, pos + len(head), "template", k))
        pos += len(head)

        text = m["content"]
        if m["role"] == "system":
            pieces = _system(text)
        elif m["role"] == "assistant":
            pieces = _assistant(text)
        elif first_user:
            pieces, first_user = _task(text), False
        else:
            pieces = _observation(text)
        for s, e, label in pieces:
            if e > s:
                spans.append(Span(pos + s, pos + e, label, k))
        parts.append(text)
        pos += len(text)

        tail = "<|im_end|>\n"
        parts.append(tail)
        spans.append(Span(pos, pos + len(tail), "template", k))
        pos += len(tail)
    return "".join(parts), spans


def _content_pieces(role: str, text: str, first_user: bool) -> list[tuple[int, int, str]]:
    if role == "system":
        return _system(text)
    if role == "assistant":
        return _assistant(text)
    return _task(text) if first_user else _observation(text)


def render_chat(traj: list[dict], tok, end_token: str) -> tuple[str, list[Span]]:
    """The trajectory rendered by the tokenizer's own chat template, with labeled character spans.

    Used for Llama 3.1, whose template adds a date header and trims every message. The markup
    between two messages goes to the first up to its end-of-turn token and one newline, and
    the rest is the next message's header. For Qwen2.5 this gives exactly `render`."""
    msgs = messages(traj)
    text = tok.apply_chat_template(msgs, tokenize=False)
    spans: list[Span] = []
    pos, first_user = 0, True
    for k, m in enumerate(msgs):
        # A message's content starts right after its header. Searching further could match a
        # later copy of the same text, so a match counts only within HEADER characters of pos.
        content, at = m["content"], -1
        for candidate in (m["content"], m["content"].strip()):
            found = text.find(candidate, pos) if candidate else pos
            if 0 <= found <= pos + HEADER:
                content, at = candidate, found
                break
        if at < 0:
            raise ValueError(f"message {k} is not in the rendered template")
        if at > pos:
            spans.append(Span(pos, at, "template", k))
        pieces = _content_pieces(m["role"], content, first_user)
        first_user = first_user and m["role"] != "user"
        for s, e, label in pieces:
            if e > s:
                spans.append(Span(at + s, at + e, label, k))
        pos = at + len(content)
        close = text.find(end_token, pos)
        if close < 0:
            raise ValueError(f"message {k} has no {end_token!r} after it")
        close += len(end_token)
        if text.startswith("\n", close):
            close += 1
        spans.append(Span(pos, close, "template", k))
        pos = close
    if pos < len(text):
        spans.append(Span(pos, len(text), "template", len(msgs) - 1))
    return text, spans


def token_labels(spans: list[Span], offsets: list[tuple[int, int]], n_chars: int
                 ) -> tuple[np.ndarray, np.ndarray]:
    """Label id and span index for every token, taken from the character the token starts at."""
    char_label = np.zeros(n_chars, dtype=np.int8)
    char_span = np.zeros(n_chars, dtype=np.int32)
    covered = np.zeros(n_chars, dtype=bool)
    for i, sp in enumerate(spans):
        char_label[sp.start:sp.end] = LABEL_ID[sp.label]
        char_span[sp.start:sp.end] = i
        covered[sp.start:sp.end] = True
    if not covered.all():
        raise ValueError(f"{int((~covered).sum())} characters have no label")
    starts = np.array([min(s, n_chars - 1) for s, _ in offsets])
    return char_label[starts], char_span[starts]
