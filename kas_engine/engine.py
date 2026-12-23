from decision_index.engines.base import Engine, Unsupported

from .prompts import alphabet, build_payload as _build_payload, encode_prompt


class KasEngine(Engine):
    """Decision engine for kas0/kas-4b.

    Differences from the stock TransformersEngine:
    - Options are mapped to single-token uppercase labels (A–Z then two-letter
      combos) so the answer is always a single token.
    - The JSON prompt is optionally sent twice separated by "Let me repeat that:"
      — Scion measured +1.3 pts at 4B from this.
    - Probabilities come from the label-token logits at the generation position
      (one forward pass), divided by a temperature before softmax. Full logits
      over all label tokens, not a top-k approximation.
    - Thinking mode is disabled for Qwen3.5.
    """

    name = "kas"
    latency = (
        "Device-synchronized in-process request wall time including prompt "
        "construction and state-prefix KV cache reuse; excludes model loading."
    )

    def __init__(
        self,
        model="kpiya/kas-4b",  # Qwen3-4B base, LoRA r64
        revision=None,
        device=None,
        dtype=None,
        temperature=1.0,
        repeat_prompt=True,
        attn="sdpa",
        max_tokens=None,
        **options,
    ):
        super().__init__(**options)
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.temperature = float(temperature)
        self.repeat_prompt = str(repeat_prompt).lower() not in ("false", "0", "no")
        self.model_id = model

        self.device = device or (
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )
        if dtype is None:
            dtype = "bfloat16" if self.device == "cuda" else "float32"
        self.dtype = getattr(torch, dtype)

        self.tok = AutoTokenizer.from_pretrained(model, revision=revision)
        self.mdl = (
            AutoModelForCausalLM.from_pretrained(
                model, revision=revision, torch_dtype=self.dtype,
                attn_implementation=attn,
            )
            .to(self.device)
            .eval()
        )

        config = getattr(self.mdl.config, "text_config", self.mdl.config)
        self._reuse = "linear_attention" not in (getattr(config, "layer_types", None) or [])
        raw_limit = (
            getattr(config, "max_position_embeddings", None)
            or getattr(self.tok, "model_max_length", None)
        )
        self.limit = min(raw_limit, int(max_tokens)) if max_tokens else raw_limit

        self._labels, self._label_tok_ids = alphabet(self.tok)

        self._kv = None        # DynamicCache; None until first forward
        self._kv_ids: list = []  # full prompt ids whose KV is currently cached

        self.provenance = {
            "kind": "kas-engine",
            "repo": model,
            "revision": revision or getattr(self.mdl.config, "_commit_hash", None),
            "device": self.device,
            "dtype": dtype,
            "temperature": self.temperature,
            "repeat_prompt": self.repeat_prompt,
            "n_labels": len(self._labels),
            "context_limit": self.limit,
            "policy": (
                "Options mapped to single-token uppercase labels (A–Z then "
                "two-letter). JSON prompt optionally repeated once. Label logits "
                "at the generation position divided by temperature, softmaxed to "
                "probabilities. Single-copy fallback before refusal, never truncated."
            ),
        }

    # ------------------------------------------------------------------
    # Render a single copy when the repeated prompt would overflow.
    def _tokenize(self, state, question):
        try:
            payload, keys = _build_payload(
                state, question["type"], question.get("instructions", ""),
                question.get("criteria"), self._labels,
            )
            ids, repeated = encode_prompt(self.tok, payload, self.limit, self.repeat_prompt)
        except ValueError as exc:
            raise Unsupported(str(exc)) from exc
        return ids, keys, repeated

    def _prefix_len(self, ids: list) -> int:
        """Length of shared prefix between ids and the currently cached sequence.
        Always leaves at least 1 token in the new portion.
        """
        cached = self._kv_ids
        limit = min(len(ids) - 1, len(cached))
        p = 0
        while p < limit and ids[p] == cached[p]:
            p += 1
        return p

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def _forward(self, ids: list, p: int):
        """Run one forward pass starting from cached prefix at length p.
        Returns float32 logits tensor of shape [vocab_size] at the last position.
        Updates self._kv in-place.
        """
        torch = self.torch
        from transformers import DynamicCache

        if not self._reuse:
            with torch.inference_mode():
                x = torch.tensor([ids], device=self.device)
                return self.mdl(input_ids=x, use_cache=False).logits[0, -1].float()

        if p == 0 or self._kv is None:
            self._kv = DynamicCache()
        else:
            self._kv.crop(p)

        new_ids = ids[p:]
        input_ids = torch.tensor([new_ids], device=self.device)
        pos = torch.arange(p, p + len(new_ids), device=self.device).unsqueeze(0)

        with torch.inference_mode():
            out = self.mdl(
                input_ids=input_ids,
                position_ids=pos,
                past_key_values=self._kv,
                use_cache=True,
            )
        return out.logits[0, -1].float()  # [vocab_size]

    # ------------------------------------------------------------------
    # Main call
    # ------------------------------------------------------------------

    def __call__(self, state, questions):
        torch = self.torch
        answers, raw = {}, {}

        for k, q in questions.items():
            if q["type"] not in ("choice", "noul"):
                raise Unsupported("unsupported question type: " + str(q["type"]))

            ids, keys, repeated = self._tokenize(state, q)
            n_opts = len(keys)
            p = self._prefix_len(ids) if self._reuse and self._kv is not None else 0

            logits_full = self._forward(ids, p)
            self._kv_ids = ids  # update cached prefix tracking

            # Extract the logit for each label token, apply temperature, softmax
            label_tok_ids = self._label_tok_ids[:n_opts]
            raw_logits = torch.tensor(
                [logits_full[tid].item() for tid in label_tok_ids],
                dtype=torch.float32,
            )
            if self.temperature != 1.0:
                raw_logits = raw_logits / self.temperature

            probs_t = torch.softmax(raw_logits, dim=0)
            probs = {key: probs_t[i].item() for i, key in enumerate(keys)}
            choice = max(keys, key=lambda x: probs[x])

            raw[k] = {
                "label_logits": dict(zip(keys, raw_logits.tolist())),
                "prompt_tokens": len(ids),
                "repeated": repeated,
                "cached_prefix_tokens": p,
            }

            if q["type"] == "choice":
                answers[k] = {"type": "choice", "choice": choice, "probabilities": probs}
            else:
                answers[k] = {"type": "noul", "noul": probs["true"]}

        return {
            "model": self.model_id,
            "answers": answers,
            "usage": {"input_tokens": sum(v["prompt_tokens"] for v in raw.values())},
        }, raw

    # ------------------------------------------------------------------
    # Engine protocol helpers
    # ------------------------------------------------------------------

    def synchronize(self):
        torch = self.torch
        if self.device == "cuda":
            torch.cuda.synchronize()
        elif self.device == "mps":
            torch.mps.synchronize()

    def runtime(self):
        torch = self.torch
        info = {"torch": torch.__version__, "device": self.device}
        if self.device == "cuda":
            info.update(cuda=torch.version.cuda, gpu=torch.cuda.get_device_name())
        try:
            import transformers
            info["transformers"] = transformers.__version__
        except Exception:
            pass
        return info

    def close(self):
        if hasattr(self, "mdl"):
            del self.mdl
        if hasattr(self, "tok"):
            del self.tok
