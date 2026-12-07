"""The engine interface: a batch of chat prompts in, one completion per prompt out."""
from dataclasses import dataclass
from typing import Optional


@dataclass
class Sampling:
    temperature: float = 0.7
    top_p: float = 0.9
    max_new_tokens: int = 8192


@dataclass
class Request:
    key: str          # unique within a batch
    prompt: str       # the user message
    seed: int
    system: Optional[str] = None   # a system message before it, if the template has one


def messages(req):
    return ([{"role": "system", "content": req.system}] if req.system else []) +         [{"role": "user", "content": req.prompt}]


@dataclass
class Completion:
    key: str
    text: str                   # the whole reply as generated, reasoning included
    finish_reason: str          # "stop" or "length"
    prompt_tokens: int
    completion_tokens: int
    # Set when the engine split the reply itself (vLLM reasoning parser): the reasoning and the answer.
    # None means "not split here"; the parser then looks for </think> in text.
    reasoning: Optional[str] = None
    answer: Optional[str] = None
    reasoning_ended: Optional[bool] = None


class Executor:
    name = "base"

    def load(self, model):
        """Load weights. ``model``: a resolver.ResolvedModel. Returns seconds taken."""
        raise NotImplementedError

    def generate(self, requests, sampling, json_schema=None):
        """One Completion per Request, in the same order. ``json_schema``: if given, the engine must hold
        the answer (after any reasoning) to it, or raise if it cannot."""
        raise NotImplementedError

    def info(self):
        """Engine name and library versions, for the output's run.engine."""
        return {"name": self.name}

    def hardware(self):
        return {}

    def close(self):
        pass


def make(name):
    if name == "mock":
        from .mock import MockExecutor
        return MockExecutor()
    if name == "vllm":
        from .vllm_backend import VllmExecutor
        return VllmExecutor()
    if name == "hf":
        from .hf_backend import HfExecutor
        return HfExecutor()
    raise ValueError(f"unknown engine {name!r} (mock, vllm, hf)")
