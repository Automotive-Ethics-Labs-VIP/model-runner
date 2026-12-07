"""vLLM offline batch inference: the whole batch goes to the engine at once.

With a reasoning parser (registry ``reasoning_parser``) vLLM knows where the model's reasoning ends, so:
- a reply schema (structured outputs) is enforced only on the answer after the reasoning, and
- the reply is split into reasoning and answer by token, with the same parser, whatever tags the model
  uses (``</think>``, Ergo's control tokens, ...).
"""
import time

from .base import Completion, Executor, messages


def split_by_content(token_ids, content_ids):
    """(reasoning ids, answer ids): the answer is the reply's tail the parser calls content."""
    n = len(content_ids)
    if n and list(token_ids[-n:]) != list(content_ids):
        raise ValueError("the parser's content is not the end of the reply")
    return list(token_ids[:len(token_ids) - n]), list(content_ids)


# JSON Schema keywords vLLM's grammar backends refuse ("Unimplemented keys", NVwulf job 19801670). They are
# left out of the grammar only: the parser still validates every reply against the full schema, so a reply
# that breaks one of them fails and is retried like any other invalid reply.
GRAMMAR_UNSUPPORTED = ("uniqueItems",)


def grammar_schema(schema):
    """(schema without GRAMMAR_UNSUPPORTED keywords, JSON paths of the keywords removed)."""
    dropped = []

    def walk(node, path):
        if isinstance(node, dict):
            out = {}
            for k, v in node.items():
                if k in GRAMMAR_UNSUPPORTED:
                    dropped.append(f"{path}/{k}")
                else:
                    out[k] = walk(v, f"{path}/{k}")
            return out
        if isinstance(node, list):
            return [walk(v, f"{path}/{i}") for i, v in enumerate(node)]
        return node

    return walk(schema, ""), dropped


def split_text(full, start, end, special_tokens=()):
    """(reasoning, answer) split at the last reasoning end marker in the decoded reply (special tokens kept
    while decoding, so markers that are special tokens still show), or None if there is no marker."""
    if not end:
        return None
    k = full.rfind(end)
    if k < 0:
        return None
    reasoning, answer = full[:k], full[k + len(end):]
    for s in special_tokens:
        if s and s not in (start, end):
            reasoning, answer = reasoning.replace(s, ""), answer.replace(s, "")
    return strip_markers(reasoning, start, None), answer.strip()


def strip_markers(text, start=None, end=None):
    """The reasoning text without its delimiters (``<think>`` / ``</think>`` are ordinary text to some
    tokenizers, so decoding keeps them)."""
    text = text.strip()
    if end and text.endswith(end):
        text = text[:-len(end)].rstrip()
    if start and text.startswith(start):
        text = text[len(start):].lstrip()
    return text


class VllmExecutor(Executor):
    name = "vllm"

    def load(self, model):
        from vllm import LLM
        t0 = time.time()
        kwargs = dict(model.vllm_args or {})
        kwargs.setdefault("gpu_memory_utilization", 0.9)   # a registry entry's vllm_args can raise it
        if model.reasoning_parser:
            kwargs["reasoning_parser"] = model.reasoning_parser
        self.llm = LLM(model=model.local_path or model.hf_id, revision=model.revision, dtype=model.dtype,
                       tensor_parallel_size=model.gpus, max_model_len=model.max_model_len,
                       trust_remote_code=model.trust_remote_code, seed=0, **kwargs)
        self.chat_kwargs = dict(model.chat_template_kwargs or {})
        self.tokenizer = self.llm.get_tokenizer()
        self._parser_cls = None
        self.text_splits = 0
        if model.reasoning_parser:
            from vllm.reasoning import ReasoningParserManager
            self._parser_cls = ReasoningParserManager.get_reasoning_parser(model.reasoning_parser)
        return time.time() - t0

    def _split(self, prompt_ids, token_ids):
        """(reasoning, answer, ended) by the model's reasoning parser, or (None, None, None) without one."""
        if self._parser_cls is None:
            return None, None, None
        rp = self._parser_cls(self.tokenizer)
        for hook in ("adjust_initial_state_from_prompt", "set_prompt_token_ids"):
            if hasattr(rp, hook):
                try:
                    getattr(rp, hook)(list(prompt_ids))
                except NotImplementedError:
                    pass
        ids = list(token_ids)
        start, end = getattr(rp, "reasoning_start_str", None), getattr(rp, "reasoning_end_str", None)
        dec = self.tokenizer.decode
        ended = bool(rp.is_reasoning_end(ids))
        content = rp.extract_content_ids(ids) if ended else []
        if not content:
            # The token-level parser found no answer, yet on NVwulf job 19801688 every Qwen reply had "</think>"
            # and a schema-valid answer in its text. Split on the decoded text then, and say so in the log.
            full = dec(ids, skip_special_tokens=False)
            parts = split_text(full, start, end, getattr(self.tokenizer, "all_special_tokens", ()))
            if parts is not None:
                self.text_splits += 1
                if self.text_splits == 1:
                    end_id = getattr(getattr(rp, "_parser_engine", rp), "_reasoning_end_token_id", None)
                    print(f"reasoning split: the parser found no end (is_reasoning_end={ended}); split on the "
                          f"text instead. end token id {end_id} in the reply's ids: {end_id in ids}; "
                          f"ids type {type(token_ids).__name__}, last ids {ids[-6:]}", flush=True)
                return parts[0], parts[1], True
        r_ids, a_ids = split_by_content(ids, content)
        reasoning = strip_markers(dec(r_ids, skip_special_tokens=True), start, end)
        return reasoning, dec(a_ids, skip_special_tokens=True).strip(), ended

    def generate(self, requests, sampling, json_schema=None):
        from vllm import SamplingParams
        extra = {}
        if json_schema is not None:
            from vllm.sampling_params import StructuredOutputsParams
            grammar, self.grammar_dropped = grammar_schema(json_schema)
            extra["structured_outputs"] = StructuredOutputsParams(json=grammar)
        params = [SamplingParams(temperature=sampling.temperature, top_p=sampling.top_p,
                                 max_tokens=sampling.max_new_tokens, seed=r.seed, **extra) for r in requests]
        kwargs = {"chat_template_kwargs": self.chat_kwargs} if self.chat_kwargs else {}
        outs = self.llm.chat([messages(r) for r in requests], params, use_tqdm=False, **kwargs)
        result = []
        for r, o in zip(requests, outs):
            c = o.outputs[0]
            reasoning, answer, ended = self._split(o.prompt_token_ids, c.token_ids)
            result.append(Completion(r.key, c.text, "length" if c.finish_reason == "length" else "stop",
                                     len(o.prompt_token_ids), len(c.token_ids),
                                     reasoning=reasoning, answer=answer, reasoning_ended=ended))
        return result

    def info(self):
        import torch
        import transformers
        import vllm
        info = {"name": "vllm", "version": vllm.__version__, "torch": torch.__version__,
                "transformers": transformers.__version__}
        if getattr(self, "text_splits", 0):
            info["reasoning_split_on_text"] = self.text_splits    # replies the token-level parser could not split
        if getattr(self, "grammar_dropped", None):
            info["structured_output_not_enforced"] = self.grammar_dropped   # checked after generation instead
        return info

    def hardware(self):
        import torch
        return {"gpu": torch.cuda.get_device_name(0), "gpu_count": torch.cuda.device_count()}
