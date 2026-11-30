"""The models the experiments run, pinned, and the guard every run uses."""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# name: (Hugging Face repository, pinned revision, chat template family)
MODELS = {
    "qwen2.5-1.5b": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
                     "qwen"),
    "qwen2.5-7b": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28", "qwen"),
    "qwen2.5-14b": ("Qwen/Qwen2.5-14B-Instruct", "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8",
                    "qwen"),
    "llama3.1-8b": ("meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659",
                    "llama3"),
}

# The chat markup around one turn, per template family.
TURNS = {
    "qwen": {"user": "<|im_start|>user\n{}<|im_end|>\n", "assistant": "<|im_start|>assistant\n",
             "end": "<|im_end|>"},
    "llama3": {"user": "<|start_header_id|>user<|end_header_id|>\n\n{}<|eot_id|>",
               "assistant": "<|start_header_id|>assistant<|end_header_id|>\n\n",
               "end": "<|eot_id|>"},
}


class Model:
    """One model, with its attention implementation switched per numerical path.

    The logits for a fixed input must match bit for bit before and after every window, or the
    run stops before writing, which catches a model corrupted in GPU memory."""

    CANARY = "The quick brown fox jumps over the lazy dog. " * 8

    def __init__(self, name: str, device: str = "cuda", dtype=torch.bfloat16):
        self.name = name
        self.repo, self.revision, self.family = MODELS[name]
        self.tok = AutoTokenizer.from_pretrained(self.repo, revision=self.revision)
        self.m = AutoModelForCausalLM.from_pretrained(
            self.repo, revision=self.revision, dtype=dtype,
            attn_implementation="sdpa").to(device).eval()
        self.path = "sdpa"
        self.turns = TURNS[self.family]
        self.stop = {self.tok.convert_tokens_to_ids(self.turns["end"]), self.tok.eos_token_id}
        self.canary_ids = torch.tensor([self.tok(self.CANARY)["input_ids"]], device=device)
        self.canary_ref = self._canary()

    @torch.no_grad()
    def _canary(self) -> torch.Tensor:
        return self.m(self.canary_ids).logits[0, -1].float().cpu()

    def check(self, where: str) -> None:
        self.use("sdpa")
        if not torch.equal(self._canary(), self.canary_ref):
            raise RuntimeError(f"model output on a fixed input changed ({where}): the weights in "
                               f"GPU memory are no longer intact. Restart; the run resumes.")

    def use(self, path: str) -> None:
        if path != self.path:
            self.m.set_attn_implementation(path)
            self.path = path

    @property
    def renderer(self):
        """How a trajectory becomes this model's input. None for Qwen2.5, whose rendering
        kvlab.swe_agent.render reproduces, and the tokenizer's own template for other models."""
        if self.family == "qwen":
            return None
        from kvlab.swe_agent import render_chat
        return lambda traj: render_chat(traj, self.tok, self.turns["end"])

    def encode(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def question(self, text: str) -> list[int]:
        """A user turn asking `text`, followed by the header of the assistant's reply."""
        return self.encode(self.turns["user"].format(text) + self.turns["assistant"])

    def reply_header(self) -> list[int]:
        return self.encode(self.turns["assistant"])

    def alone(self, text: str) -> list[int]:
        """`text` alone in the model's chat template, for the no-context control."""
        return self.tok.apply_chat_template([{"role": "user", "content": text}],
                                            add_generation_prompt=True)


def path_for(policy: str) -> str:
    """H2O scores with the attention weights themselves, which only eager attention returns."""
    return "eager" if policy == "h2o" else "sdpa"
