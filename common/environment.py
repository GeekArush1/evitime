"""§2-§4: data-use preflight, environment and dependencies, utilities and the checkpoint store.

Stage file (run by every pipeline through common/runner.py, in one shared namespace with the other stages).
Uses: MODE, CONFIG, RUN_DIR, RESULTS_DIR, RESTRICTED_DIR, authorization settings (common/config.py)
Defines: PREFLIGHT, ENV, DEVICE, USE_LLM, sha, log, free_gpu, Store/STORE, run_step, JsonlCache, show
"""

# ## 2. Data-use preflight
#
# * The PhysioNet Credentialed Health Data License states that the licensee "will not share access to PhysioNet restricted data with anyone else" and must keep it physically and electronically secure. PhysioNet's FAQ adds that every team member needs their own credentialed access.
# * PhysioNet's guidance on LLMs and online services (24 Sept 2025) says the DUA prohibits sharing access with third parties, "including sending it through APIs or using it on online platforms", and strongly recommends locally deployed models.
# * A Kaggle dataset, even a private one, is stored by a third party; saved Kaggle notebook versions keep outputs and `/kaggle/working` files.
#
# Every pipeline stops here unless it is given `--authorized` **and** `--approval-basis` stating why this environment is permitted; on Kaggle it also needs `--allow-kaggle`. The approval basis is written to RUN_DIR/preflight.json. These options record *your* decision; the code cannot verify it.

def data_use_preflight():
    if not MIMIC_PROCESSING_AUTHORIZED:
        raise PermissionError("not authorized. Read the README section 'Data use'; on an approved machine pass --authorized "
                              "and --approval-basis \"<who approved this environment and why>\".")
    if len(APPROVAL_BASIS.strip()) < 15:
        raise PermissionError("state --approval-basis (who approved this environment and why, ≥ 15 characters); a flag alone is not permission.")
    if _ON_KAGGLE and not ALLOW_MIMIC_ON_KAGGLE:
        raise PermissionError("Running on Kaggle (an online platform under PhysioNet guidance). Run on an approved local CUDA "
                              "machine, or pass --allow-kaggle only with written approval.")
    return {"authorized_flag": True, "approval_basis": APPROVAL_BASIS.strip(), "on_kaggle": _ON_KAGGLE,
            "external_api_calls": "none (all models run locally)", "display_level": DISPLAY_LEVEL,
            "checked_at": datetime.now().isoformat(timespec="seconds")}

PREFLIGHT = data_use_preflight()
(RUN_DIR / "preflight.json").write_text(json.dumps(PREFLIGHT, indent=1))
print(json.dumps(PREFLIGHT, indent=1))

# ============================== 3. ENVIRONMENT AND DEPENDENCIES ==============================
# Version strategy: never upgrade the platform's torch/transformers/numpy/pandas (built against its CUDA); install only
# missing packages with the installed core versions pinned; version-tolerant code where transformers' API changed.
import subprocess

def _version(mod_name):
    try:
        m = importlib.import_module(mod_name)
        return getattr(m, "__version__", "installed")
    except Exception:
        return None

CORE = ["numpy", "pandas", "torch", "transformers", "matplotlib"]
OPTIONAL = ["accelerate", "networkx", "pyarrow", "tqdm", "psutil", "safetensors", "huggingface_hub", "bitsandbytes"]
missing_core = [m for m in CORE if _version(m) is None]
if missing_core:
    raise ImportError(f"Missing core packages {missing_core}. Install a CUDA build of torch for your platform "
                      f"(https://pytorch.org/get-started/locally/), then `pip install transformers pandas matplotlib`.")

def pip_install_missing(packages):
    if not packages or not CONFIG["auto_install_missing"]:
        return
    cons = RUN_DIR / "constraints.txt"
    pins = [f"{m}=={_version(m).split('+')[0]}" for m in ["torch", "transformers", "numpy", "pandas", "tokenizers"]
            if _version(m) not in (None, "installed")]
    cons.write_text("\n".join(pins) + "\n")
    print("pip install (missing only):", packages)
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-c", str(cons)] + packages, capture_output=True, text=True)
    if r.returncode != 0:
        print("pip failed for", packages, "\n", r.stderr[-1500:])

pip_install_missing([m for m in ["accelerate", "networkx", "pyarrow", "tqdm", "psutil", "safetensors", "huggingface_hub"] if _version(m) is None])
if NEEDS_PEFT and _version("peft") is None:
    pip_install_missing(["peft"])
importlib.invalidate_caches()

import numpy as np
import pandas as pd
import torch
import transformers
try:                                  # run from the command line: plots go to files (Agg backend), never block
    get_ipython  # noqa: F821
except NameError:
    import matplotlib
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    from tqdm.auto import tqdm
except Exception:
    def tqdm(x, **k):
        return x
try:
    import networkx as nx
except Exception:
    nx = None

TF_VERSION = tuple(int(x) for x in re.findall(r"\d+", transformers.__version__)[:2])
if TF_VERSION < (4, 40):
    raise ImportError(f"transformers {transformers.__version__} is too old for Qwen2.5 (need ≥ 4.40): "
                      f"pip install 'transformers>=4.43,<5' matching your torch, then run again.")

def gpu_info():
    info = {"cuda_available": torch.cuda.is_available(), "devices": []}
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            info["devices"].append({"index": i, "name": p.name, "vram_gb": round(p.total_memory / 1024**3, 2), "capability": f"{p.major}.{p.minor}"})
        info["bf16_native"] = bool(torch.cuda.get_device_capability(0)[0] >= 8)
        info["cuda_version"] = torch.version.cuda
    return info

def ram_gb():
    try:
        import psutil
        return round(psutil.virtual_memory().total / 1024**3, 2)
    except Exception:
        try:
            return round(int(next(l for l in open("/proc/meminfo") if l.startswith("MemTotal")).split()[1]) / 1024**2, 2)
        except Exception:
            return None

ENV = {"python": sys.version.split()[0], "platform": platform.platform(), "on_kaggle": _ON_KAGGLE, "ram_gb": ram_gb(),
       "gpu": gpu_info(), "versions": {m: _version(m) for m in CORE + OPTIONAL}, "code_version": CODE_VERSION,
       "timestamp": datetime.now().isoformat(timespec="seconds")}
(RUN_DIR / "environment.json").write_text(json.dumps(ENV, indent=1))
print(json.dumps(ENV, indent=1))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_VRAM = max([d["vram_gb"] for d in ENV["gpu"]["devices"]], default=0.0)

def bf16_ok():
    """bf16 only with native support (compute capability ≥ 8); torch may report emulated bf16 on a T4."""
    return torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8

if CONFIG["extractor"] == "auto":
    if torch.cuda.is_available():
        CONFIG["extractor"] = "llm"
    else:
        raise RuntimeError("No CUDA GPU detected. LLM extraction needs a GPU. For CPU debugging only, pass --extractor rule "
                           "(deterministic extractor; summaries and the LLM experiments are then skipped).")
USE_LLM = CONFIG["extractor"] == "llm"

# ============================== 4. UTILITIES, REPRODUCIBILITY, CHECKPOINT STORE ==============================
def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(CONFIG["seed"])
warnings.filterwarnings("ignore", category=FutureWarning)

def sha(obj, n=16):
    s = obj if isinstance(obj, str) else json.dumps(obj, sort_keys=True, default=str)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:n]

def log(*a):
    msg = " ".join(str(x) for x in a)
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")
    with open(RUN_DIR / "run.log", "a", encoding="utf-8") as fh:
        fh.write(msg + "\n")

def free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def _atomic_write_text(path, text):
    tmp = Path(str(path) + ".tmp"); tmp.write_text(text, encoding="utf-8"); os.replace(tmp, path)

class Store:
    """Per-step output store. Steps containing clinical text are written under RUN_DIR/restricted/."""
    def __init__(self, root):
        self.root = Path(root); self.mpath = self.root / "manifest.json"
        self.manifest = json.loads(self.mpath.read_text()) if self.mpath.exists() else {}
    def step_dir(self, step):
        d = RESTRICTED_DIR / step; d.mkdir(parents=True, exist_ok=True); return d
    def fingerprint(self, step, params, upstream):
        # downstream steps depend on the upstream *outputs* (output_hash), so a re-run that changes results invalidates them
        ups = [self.manifest.get(u, {}).get("output_hash") or self.manifest.get(u, {}).get("fingerprint", "missing") for u in upstream]
        return sha({"step": step, "params": params, "upstream": ups, "code": CODE_VERSION})
    def is_done(self, step, fp):
        m = self.manifest.get(step)
        return bool(m and m.get("status") == "done" and m.get("fingerprint") == fp
                    and all((RESTRICTED_DIR / step / f).exists() for f in m.get("files", {})))
    def save_obj(self, step, name, obj):
        d = self.step_dir(step)
        if isinstance(obj, pd.DataFrame):
            try:
                obj.to_parquet(d / f"{name}.parquet", index=False); return f"{name}.parquet", "df"
            except Exception:
                obj.to_pickle(d / f"{name}.pkl"); return f"{name}.pkl", "df"
        if isinstance(obj, np.ndarray):
            np.save(d / f"{name}.npy", obj); return f"{name}.npy", "npy"
        if isinstance(obj, list) and (len(obj) == 0 or isinstance(obj[0], dict)):
            with open(d / f"{name}.jsonl.tmp", "w", encoding="utf-8") as fh:
                for r in obj:
                    fh.write(json.dumps(r, default=str) + "\n")
            os.replace(d / f"{name}.jsonl.tmp", d / f"{name}.jsonl"); return f"{name}.jsonl", "records"
        _atomic_write_text(d / f"{name}.json", json.dumps(obj, indent=1, default=str)); return f"{name}.json", "json"
    def load_obj(self, step, fname, kind):
        p = RESTRICTED_DIR / step / fname
        if kind == "df":
            return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_pickle(p)
        if kind == "npy":
            return np.load(p, allow_pickle=False)
        if kind == "records":
            return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        return json.loads(p.read_text(encoding="utf-8"))
    def output_hash(self, step, files):
        h = hashlib.sha256()
        for f in sorted(files):
            with open(RESTRICTED_DIR / step / f, "rb") as fh:
                for block in iter(lambda: fh.read(1 << 20), b""):
                    h.update(block)
        return h.hexdigest()[:16]
    def mark(self, step, fp, files, seconds):
        self.manifest[step] = {"status": "done", "fingerprint": fp, "files": files, "seconds": round(seconds, 1),
                               "output_hash": self.output_hash(step, files) if files else fp,
                               "finished": datetime.now().isoformat(timespec="seconds")}
        _atomic_write_text(self.mpath, json.dumps(self.manifest, indent=1))
    def load_step(self, step):
        return {Path(f).stem.replace(".jsonl", ""): self.load_obj(step, f, k) for f, k in self.manifest[step]["files"].items()}

STORE = Store(RUN_DIR)

def _fn_source(fn):
    try:
        import inspect
        return inspect.getsource(fn)
    except Exception:
        return getattr(fn, "__name__", "")

def run_step(step, params, upstream, fn, retry_if=None):
    """Run fn() -> dict(name -> object) once and persist it; reload on resume. The fingerprint covers parameters, upstream
    outputs, CODE_VERSION and the step function's source (edits to shared helpers: bump CODE_VERSION or use force_steps).
    retry_if(out) -> True means the output still contains failed items: the step is re-run once immediately, and again on
    the next run (its LLM cache makes finished items free), instead of being treated as finished."""
    fp = STORE.fingerprint(step, {"params": params, "src": sha(_fn_source(fn), 12)}, upstream)
    if CONFIG["resume"] and step not in CONFIG["force_steps"] and STORE.is_done(step, fp):
        out = STORE.load_step(step)
        if retry_if is None or not retry_if(out):
            log(f"✓ {step}: loaded from checkpoint"); return out
        log(f"↻ {step}: checkpoint has failed items; re-running to retry them")
    for attempt in range(2 if retry_if else 1):
        log(f"▶ {step}: running" + (" (retry of failed items)" if attempt else "")); t0 = time.time()
        out = fn()
        files = {}
        for name, obj in out.items():
            f, kind = STORE.save_obj(step, name, obj); files[f] = kind
        STORE.mark(step, fp, files, time.time() - t0)
        log(f"✓ {step}: done in {time.time() - t0:.1f}s")
        out = STORE.load_step(step)
        if retry_if is None or not retry_if(out):
            break
    return out

class JsonlCache:
    """Append-only per-item cache for LLM calls; survives crashes between batches."""
    def __init__(self, path):
        self.path = Path(path); self.path.parent.mkdir(parents=True, exist_ok=True); self.data = {}
        if self.path.exists():
            for line in open(self.path, encoding="utf-8"):
                try:
                    r = json.loads(line); self.data[r["key"]] = r["value"]
                except Exception:
                    continue
    def __contains__(self, k):
        return k in self.data
    def get(self, k, default=None):
        return self.data.get(k, default)
    def put_many(self, items):
        with open(self.path, "a", encoding="utf-8") as fh:
            for k, v in items:
                self.data[k] = v; fh.write(json.dumps({"key": k, "value": v}, default=str) + "\n")
            fh.flush(); os.fsync(fh.fileno())

def approx_tokens(text):
    return max(1, len(text) // 4)

def show(df, text_cols=(), max_rows=40):
    """Display respecting DISPLAY_LEVEL: free-text columns are masked unless DISPLAY_LEVEL == 'full'."""
    if DISPLAY_LEVEL == "aggregate":
        print(f"(aggregate display: {len(df)} rows, columns {list(df.columns)})"); return
    d = df.head(max_rows).copy()
    if DISPLAY_LEVEL != "full":
        for c in text_cols:
            if c in d:
                d[c] = d[c].map(lambda x: f"[hidden: {len(str(x))} chars]" if isinstance(x, str) and x else x)
    print(d.to_string(index=False))

log(f"Run started: {CODE_VERSION}")
