"""§11: local LLM runtime (all models run on this machine; no clinical text leaves it).

Stage file (run by every pipeline through common/runner.py, in one shared namespace with the other stages).
Uses: CONFIG, MAX_VRAM, DEVICE, TF_VERSION, log, free_gpu, pip_install_missing (common/environment.py)
Defines: choose_llm, LocalLLM, peft_compat, model_size_billion, needs_4bit, auto_batch_size, get_llm, unload_llm, parse_json_obj, llm_json_batch
"""

# ## 11. Local LLM runtime
#
# * **Model choice (measured on this machine).** One GPU with ≥ 22 GB → `Qwen/Qwen2.5-7B-Instruct` in bf16 (≈ 15.2 GB of weights). Otherwise → `Qwen/Qwen2.5-3B-Instruct` in fp16/bf16 (≈ 6.2 GB), which leaves room for batching on a 16 GB T4/P100. Running 7B on a T4 would need 4-bit quantisation (`llm_load_in_4bit=True`), which is slower and changes the model's numerics; it is not the default.
# * **Tokenizer.** The model's own Qwen2 BPE tokenizer and chat template; left padding for batched generation.
# * **Decoding.** Greedy (`do_sample=False`, `num_beams=1`, `repetition_penalty=1.0`, so exact quoting is not penalised). Under greedy decoding the sampling temperature is irrelevant.
# * **Batching.** Prompts sorted by length; batch size from VRAM (T4: 6 for 3B; A100-40GB: 16). A batch that runs out of memory is split in half recursively; a single prompt then retries with a 256-token budget. Other errors are caught per batch and recorded against each chunk.
# * **Version tolerance.** The chat template is rendered to text (`tokenize=False`) and tokenised separately; only `input_ids`/`attention_mask` reach `generate`; `dtype=` from transformers 4.56, `torch_dtype=` before.

def choose_llm():
    if CONFIG["llm_model_id"] != "auto":
        return CONFIG["llm_model_id"]
    return "Qwen/Qwen2.5-7B-Instruct" if MAX_VRAM >= 22 else "Qwen/Qwen2.5-3B-Instruct"

def _dtype_kwargs(dtype):
    return {"dtype": dtype} if TF_VERSION >= (4, 56) else {"torch_dtype": dtype}

def peft_compat():
    """Recent peft releases reference torch.distributed.tensor without importing it; transformers >= 5 imports it as a side
    effect, older transformers do not (AttributeError: module 'torch.distributed' has no attribute 'tensor')."""
    try:
        import torch.distributed.tensor  # noqa: F401
    except Exception:
        pass

def model_size_billion(model_id):
    """Nominal size from the model name ('Qwen2.5-7B-Instruct' -> 7.0); None if the name has no size."""
    m = re.search(r"(\d+(?:\.\d+)?)\s*[Bb](?![a-zA-Z])", str(model_id).split("/")[-1])
    return float(m.group(1)) if m else None

def needs_4bit(model_id):
    """4-bit only when 16-bit weights (+20% working memory) would not fit in 90% of the GPU."""
    b = model_size_billion(model_id)
    return bool(torch.cuda.is_available() and b and 2 * b * 1.2 > 0.9 * MAX_VRAM)

class LocalLLM:
    def __init__(self, model_id, adapter_path=None, load_in_4bit=None, role="fact extraction, summary generation, claim judging/repair"):
        """model_id: HF id or local path. adapter_path: a LoRA adapter to apply (fine-tuned model). load_in_4bit: True/False/'auto'
        (None = CONFIG['llm_load_in_4bit'])."""
        from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
        self.GenerationConfig, self.model_id, self.adapter_path = GenerationConfig, model_id, adapter_path
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        cuda = torch.cuda.is_available()
        self.dtype = (torch.bfloat16 if bf16_ok() else torch.float16) if cuda else torch.float32
        kwargs = _dtype_kwargs(self.dtype)
        want4 = CONFIG["llm_load_in_4bit"] if load_in_4bit is None else load_in_4bit
        want4 = needs_4bit(model_id) if want4 == "auto" else (bool(want4) and cuda)
        self.quantized = False
        if want4:
            if _version("bitsandbytes") is None:
                pip_install_missing(["bitsandbytes"])
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=self.dtype)
            self.quantized = True
        self.device_map = None
        if cuda and _version("accelerate"):
            self.device_map = {"": 0} if (self.quantized or not needs_4bit(model_id)) else "auto"
            kwargs["device_map"] = self.device_map
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        if self.device_map is None:
            self.model.to(DEVICE)
        n_params = self.model.num_parameters() if hasattr(self.model, "num_parameters") else sum(p.numel() for p in self.model.parameters())
        if adapter_path:
            peft_compat()
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, str(adapter_path))
        self.model.eval()
        self.input_device = next(self.model.parameters()).device
        self.eos = getattr(self.model.generation_config, "eos_token_id", None) or self.tok.eos_token_id
        cfg = self.model.config
        self.info = {"model_id": model_id, "role": role, "adapter": str(adapter_path) if adapter_path else None,
                     "parameters_billion": round(n_params / 1e9, 3),
                     "architecture": (cfg.architectures or [type(self.model).__name__])[0], "tokenizer": type(self.tok).__name__,
                     "tokenizer_vocab_size": len(self.tok), "max_position_embeddings": getattr(cfg, "max_position_embeddings", None),
                     "dtype": str(self.dtype).replace("torch.", ""), "quantization": "4-bit NF4 (double quant)" if self.quantized else "none",
                     "device_map": str(self.device_map), "transformers": transformers.__version__, "torch": torch.__version__,
                     "decoding": "greedy; do_sample=False; num_beams=1; repetition_penalty=1.0"}
        if torch.cuda.is_available():
            self.info["gpu_memory_after_load_gb"] = round(torch.cuda.memory_allocated() / 1024**3, 2)
        log(f"LLM loaded: {json.dumps(self.info)}")

    def render(self, messages):
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def n_tokens(self, text):
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    @torch.inference_mode()
    def _gen_batch(self, prompts, max_new_tokens):
        enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(self.input_device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
        gc_ = self.GenerationConfig(max_new_tokens=max_new_tokens, do_sample=False, num_beams=1, repetition_penalty=1.0,
                                    pad_token_id=self.tok.pad_token_id, eos_token_id=self.eos)
        out = self.model.generate(**enc, generation_config=gc_)
        return self.tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)

    def _safe(self, batch, max_new_tokens):
        try:
            return self._gen_batch(batch, max_new_tokens)
        except Exception as e:
            if "out of memory" not in str(e).lower():
                raise
            free_gpu()
            if len(batch) > 1:
                h = len(batch) // 2; log(f"OOM with batch {len(batch)}; splitting")
                return self._safe(batch[:h], max_new_tokens) + self._safe(batch[h:], max_new_tokens)
            if max_new_tokens > 256:
                log("OOM on one prompt; retrying with max_new_tokens=256"); return self._safe(batch, 256)
            raise

    def generate(self, prompts, max_new_tokens, batch_size):
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        res = [None] * len(prompts)
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            for j, o in zip(idx, self._safe([prompts[k] for k in idx], max_new_tokens)):
                res[j] = o
        return res

def auto_batch_size(model_id):
    if CONFIG["gen_batch_size"] != "auto":
        return int(CONFIG["gen_batch_size"])
    if not torch.cuda.is_available():
        return 1
    big = "7B" in model_id
    for vram, (b7, b3) in [(70, (16, 24)), (38, (8, 16)), (22, (4, 8))]:
        if MAX_VRAM >= vram:
            return b7 if big else b3
    return 2 if big else 6

_LLM = None
def get_llm():
    global _LLM
    if _LLM is None:
        _LLM = LocalLLM(choose_llm())
    return _LLM

def unload_llm():
    global _LLM
    _LLM = None; free_gpu()

def parse_json_obj(s):
    if not s:
        return None
    t = re.sub(r"```$", "", re.sub(r"^```(?:json)?", "", s.strip()).strip()).strip()
    cands = []
    i, j = t.find("{"), t.rfind("}")
    if i >= 0 and j > i:
        cands.append(t[i:j + 1])
    k, l = t.find("["), t.rfind("]")
    if k >= 0 and l > k:
        cands.append(t[k:l + 1])
    for c in cands:
        for attempt in (c, re.sub(r",\s*([}\]])", r"\1", c)):
            try:
                obj = json.loads(attempt)
                return {"facts": obj} if isinstance(obj, list) else obj
            except Exception:
                continue
    return None

REPAIR_SYSTEM = "You repair malformed JSON. Return only valid JSON with the same content and keys. Do not add new content."

def llm_json_batch(llm, message_lists, max_new_tokens, batch_size, retries):
    raw = llm.generate([llm.render(m) for m in message_lists], max_new_tokens, batch_size)
    parsed = [parse_json_obj(r) for r in raw]
    for _ in range(retries):
        bad = [i for i, p in enumerate(parsed) if p is None]
        if not bad:
            break
        fixed = llm.generate([llm.render([{"role": "system", "content": REPAIR_SYSTEM}, {"role": "user", "content": raw[i][:6000]}]) for i in bad],
                             max_new_tokens, batch_size)
        for i, f in zip(bad, fixed):
            parsed[i] = parse_json_obj(f); raw[i] = raw[i] + "\n<<REPAIR>>\n" + f
    return raw, parsed
