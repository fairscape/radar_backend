"""Paper embedders for the separability study (SPECTER2 proximity / classification, MedCPT article).
Text = title + abstract. Unit vectors. Runs on whatever GPU CUDA_VISIBLE_DEVICES exposes (use 1).
A copy of ~/bioxplorer_eval/separability/embed.py (2026-12-18; the same code, so stored vectors stay valid), plus
PIPELINE_HF_CACHE for where the models are."""
import os, numpy as np, torch

BIG = os.environ.get("PIPELINE_HF_CACHE", "/bigtemp/nkw3mr/cache/huggingface/hub")   # where the models are
_cache = {}

def _specter2(adapter):
    from adapters import AutoAdapterModel
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("allenai/specter2_base")
    m = AutoAdapterModel.from_pretrained("allenai/specter2_base", low_cpu_mem_usage=False)
    if adapter == "proximity":
        m.load_adapter("allenai/specter2", source="hf", load_as="proximity", set_active=True)
    else:
        m.load_adapter(f"{BIG}/models--allenai--specter2_classification/snapshots/d843816b414a856d9a5268d5865f188bb589e6e1",
                       load_as="classification", set_active=True)
    return tok, m

def _medcpt():
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained("ncbi/MedCPT-Article-Encoder", cache_dir=BIG)
    return tok, AutoModel.from_pretrained("ncbi/MedCPT-Article-Encoder", cache_dir=BIG)

def _gte():
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained("thenlper/gte-large", cache_dir=BIG)
    return tok, AutoModel.from_pretrained("thenlper/gte-large", cache_dir=BIG)

LOADERS = {"specter2": lambda: _specter2("proximity"), "specter2_cls": lambda: _specter2("classification"), "medcpt": _medcpt,
           "gte_large": _gte}

def embed(name, papers, batch=32):
    """papers: list of (title, abstract). Returns float32 array (n, d), rows unit-norm."""
    if name not in _cache:
        tok, m = LOADERS[name]()
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        m.eval().to(dev)
        if dev.type == "cuda": m.half()
        _cache[name] = (tok, m, dev)
    tok, m, dev = _cache[name]
    out = []
    for i in range(0, len(papers), batch):
        chunk = papers[i:i + batch]
        if name == "medcpt":  # MedCPT article encoder takes [title, abstract] pairs
            enc = tok([[t or "", a or ""] for t, a in chunk], truncation=True, padding=True, max_length=512, return_tensors="pt")
        elif name == "gte_large":  # general-purpose model: plain "title. abstract", mean pooling (model card)
            enc = tok([((t or "") + ". " + (a or "")).strip() for t, a in chunk], truncation=True, padding=True, max_length=512, return_tensors="pt")
        else:
            enc = tok([(t or "") + tok.sep_token + (a or "") for t, a in chunk], truncation=True, padding=True, max_length=512, return_tensors="pt")
        enc = {k: v.to(dev) for k, v in enc.items()}
        with torch.no_grad():
            h = m(**enc).last_hidden_state
            if name == "gte_large":
                msk = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
                v = ((h * msk).sum(1) / msk.sum(1)).float().cpu().numpy()
            else:
                v = h[:, 0, :].float().cpu().numpy()
        out.append(v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9))
    return np.vstack(out).astype(np.float32)
