"""LoRA / QLoRA trainer shared by the extraction and summarization fine-tuning stages.

Stage file (run by the longitudinal and summarization pipelines with --finetune, through common/runner.py, in one shared namespace with the other stages).
Uses: DEVICE, set_seed, bf16_ok, _dtype_kwargs, _version, pip_install_missing, peft_compat, free_gpu, log
Defines: encode_sft, train_lora, plot_training_history
"""

# Training recipe (both tasks; values in CONFIG): base model in 4-bit NF4 on CUDA (QLoRA) or fp32 on CPU (plain LoRA, debugging
# only); LoRA on all attention and MLP projections; loss only on the target tokens; AdamW, linear warm-up then cosine decay,
# gradient accumulation, gradient clipping, gradient checkpointing; bf16 on Ampere or newer, fp16 with loss scaling on T4/P100.
# Validation loss every `eval_every_steps` optimizer steps and at each epoch end; the adapter with the lowest validation loss is
# kept (adapter_best). The optimizer/scheduler state is saved at each validation so an interrupted run resumes.
def encode_sft(tok, messages, target, max_len):
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    answer = json.dumps(target, ensure_ascii=False)
    full = tok.apply_chat_template(messages + [{"role": "assistant", "content": answer}], tokenize=False)
    tail = full[len(prompt):] if full.startswith(prompt) else answer + (tok.eos_token or "")
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]; t_ids = tok(tail, add_special_tokens=False)["input_ids"]
    if len(p_ids) + len(t_ids) > max_len:
        return None
    return {"input_ids": p_ids + t_ids, "labels": [-100] * len(p_ids) + t_ids}

def _collate(batch, pad_id):
    L = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long); lab = torch.full((len(batch), L), -100, dtype=torch.long)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["input_ids"])
        ids[i, :n] = torch.tensor(b["input_ids"]); lab[i, :n] = torch.tensor(b["labels"]); att[i, :n] = 1
    return ids, att, lab

def train_lora(train_ex, val_ex, FT, out_dir):
    """Minimal, version-tolerant LoRA/QLoRA trainer (no TRL): masked loss, accumulation, warm-up + cosine, best-on-val, resume.
    train_ex / val_ex: lists of (chat messages, target dict); the target is serialised as JSON and is the only part with loss.
    FT: a fine-tuning config block (CONFIG["finetune"] or CONFIG["summary_finetune"]). out_dir: restricted folder for the
    adapters and the resumable training state."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    if not train_ex:
        raise RuntimeError("no training examples: the training split has no usable targets (too few patients, or every target was filtered out)")
    from transformers import AutoTokenizer, AutoModelForCausalLM
    peft_compat()
    from peft import LoraConfig, get_peft_model, PeftModel, set_peft_model_state_dict
    from peft.utils import get_peft_model_state_dict
    set_seed(FT["seed"])
    cuda = torch.cuda.is_available()
    tok = AutoTokenizer.from_pretrained(FT["student"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    train = [e for e in (encode_sft(tok, m, t, FT["max_seq_len"]) for m, t in train_ex) if e]
    val = [e for e in (encode_sft(tok, m, t, FT["max_seq_len"]) for m, t in val_ex) if e]
    info = {"train_examples": len(train), "train_skipped_too_long": len(train_ex) - len(train), "val_examples": len(val),
            "val_skipped_too_long": len(val_ex) - len(val), "train_target_tokens": int(sum(sum(x != -100 for x in e["labels"]) for e in train))}
    if not train:
        raise RuntimeError("no training examples fit in max_seq_len")
    use4 = (FT["load_in_4bit"] == "auto" and cuda) or (FT["load_in_4bit"] is True and cuda)
    cdtype = (torch.bfloat16 if bf16_ok() else torch.float16) if cuda else torch.float32
    kwargs = _dtype_kwargs(cdtype)
    if use4:
        if _version("bitsandbytes") is None:
            pip_install_missing(["bitsandbytes"])
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                                           bnb_4bit_compute_dtype=cdtype)
        kwargs["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(FT["student"], **kwargs)
    if not use4:
        model.to(DEVICE)
    if use4:
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    elif cuda:
        model.gradient_checkpointing_enable(); model.enable_input_require_grads()
    model.config.use_cache = False
    present = {n.split(".")[-1] for n, _ in model.named_modules()}
    targets = [t for t in FT["lora_targets"] if t in present]
    model = get_peft_model(model, LoraConfig(r=FT["lora_r"], lora_alpha=FT["lora_alpha"], lora_dropout=FT["lora_dropout"],
                                             target_modules=targets, bias="none", task_type="CAUSAL_LM"))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()           # LoRA weights in fp32 (required for fp16 loss scaling)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    info.update({"student": FT["student"], "method": "QLoRA (4-bit NF4 base)" if use4 else "LoRA (16/32-bit base)", "lora_targets": targets,
                 "trainable_parameters": n_train, "compute_dtype": str(cdtype).replace("torch.", "")})
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=FT["lr"], weight_decay=FT["weight_decay"])
    steps_per_epoch = math.ceil(len(train) / (FT["batch_size"] * FT["grad_accum"]))
    total = steps_per_epoch * FT["epochs"]; warm = max(1, int(FT["warmup_ratio"] * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm)))))
    use_amp = cuda; amp_dtype = cdtype
    scaler = torch.amp.GradScaler("cuda", enabled=(cuda and cdtype == torch.float16)) if hasattr(torch, "amp") else None
    state_p, last_p, best_p = out_dir / "train_state.pt", out_dir / "adapter_last", out_dir / "adapter_best"
    step, best, history = 0, float("inf"), []
    if state_p.exists() and last_p.exists():            # resume
        st_ = torch.load(state_p, map_location="cpu", weights_only=False)
        from safetensors.torch import load_file
        wfile = last_p / "adapter_model.safetensors"
        if wfile.exists():
            set_peft_model_state_dict(model, load_file(str(wfile)))
        opt.load_state_dict(st_["opt"]); sched.load_state_dict(st_["sched"]); step, best, history = st_["step"], st_["best"], st_["history"]
        log(f"fine-tuning: resumed at optimizer step {step}/{total}")
    pad = tok.pad_token_id

    @torch.no_grad()
    def val_loss():
        model.eval(); tot = n = 0.0
        for i in range(0, len(val), max(1, FT["batch_size"])):
            ids, att, lab = (x.to(DEVICE) for x in _collate(val[i:i + max(1, FT["batch_size"])], pad))
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                out = model(input_ids=ids, attention_mask=att, labels=lab)
            k = int((lab[:, 1:] != -100).sum()); tot += float(out.loss) * k; n += k
        model.train()
        return tot / n if n else float("nan")

    def save(tag_best):
        model.save_pretrained(str(last_p))
        if tag_best:
            model.save_pretrained(str(best_p))
        torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "step": step, "best": best, "history": history}, state_p)

    model.train()
    t0 = time.time()
    for epoch in range(FT["epochs"]):
        order = list(range(len(train))); random.Random(FT["seed"] + epoch).shuffle(order)
        micro = [order[i:i + FT["batch_size"]] for i in range(0, len(order), FT["batch_size"])]
        groups = [micro[i:i + FT["grad_accum"]] for i in range(0, len(micro), FT["grad_accum"])]
        for gi, group in enumerate(groups):
            if epoch * steps_per_epoch + gi < step:
                continue                                  # already done before the interruption
            run_loss, ntok_all = 0.0, sum(int((torch.tensor(train[j]["labels"][1:]) != -100).sum()) for mb in group for j in mb)
            for mb in group:
                ids, att, lab = (x.to(DEVICE) for x in _collate([train[j] for j in mb], pad))
                with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                    out = model(input_ids=ids, attention_mask=att, labels=lab)
                k = int((lab[:, 1:] != -100).sum())
                loss = out.loss * k / max(1, ntok_all)    # token-weighted mean over the accumulation group
                (scaler.scale(loss) if scaler and scaler.is_enabled() else loss).backward()
                run_loss += float(loss.detach())
            if scaler and scaler.is_enabled():
                scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], FT["max_grad_norm"])
            if scaler and scaler.is_enabled():
                scaler.step(opt); scaler.update()
            else:
                opt.step()
            opt.zero_grad(set_to_none=True); sched.step(); step += 1
            rec = {"step": step, "epoch": epoch + (gi + 1) / len(groups), "train_loss": run_loss, "lr": sched.get_last_lr()[0]}
            if step % FT["eval_every_steps"] == 0 or gi == len(groups) - 1:
                rec["val_loss"] = val_loss()
                improved = rec["val_loss"] < best
                best = min(best, rec["val_loss"])
                history.append(rec); save(improved)
                log(f"fine-tuning step {step}/{total}: train {run_loss:.4f} | val {rec['val_loss']:.4f}{' (best)' if improved else ''}")
            else:
                history.append(rec)
    if not best_p.exists():
        model.save_pretrained(str(best_p))
    info.update({"optimizer_steps": step, "best_val_loss": best, "train_minutes": round((time.time() - t0) / 60, 1),
                 "epochs": FT["epochs"], "lr": FT["lr"], "batch_size": FT["batch_size"], "grad_accum": FT["grad_accum"],
                 "effective_batch": FT["batch_size"] * FT["grad_accum"], "max_seq_len": FT["max_seq_len"],
                 "lora": {"r": FT["lora_r"], "alpha": FT["lora_alpha"], "dropout": FT["lora_dropout"]}, "adapter": str(best_p)})
    del model, opt; free_gpu()
    return {"history": history, "train_info": info}


def plot_training_history(history, path, title):
    hist = pd.DataFrame(history)
    if not len(hist):
        return hist
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(hist.step, hist.train_loss, color="#9db8d6", lw=1, label="training loss (per optimizer step)")
    hv = hist.dropna(subset=["val_loss"]) if "val_loss" in hist else hist.iloc[0:0]
    ax.plot(hv.step, hv.val_loss, "-o", color="#1F6FB4", lw=2, ms=4, label="validation loss")
    ax.set_xlabel("optimizer step"); ax.set_ylabel("token cross-entropy"); ax.grid(alpha=0.25); ax.legend(fontsize=8)
    ax.set_title(title, fontsize=9); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return hist
