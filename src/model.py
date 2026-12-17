"""Model wrapper: Gemma 4 E2B-it QAT Q4_0 GGUF via llama.cpp (CPU)."""
import os, time
from huggingface_hub import hf_hub_download
from llama_cpp import Llama

class GemmaModel:
    def __init__(self, cfg):
        m = cfg["model"]
        path = hf_hub_download(m["hf_repo"], m["hf_file"], revision=m["hf_revision"],
                               local_dir=os.path.join(os.path.dirname(__file__), "..", "models"))
        self.llm = Llama(model_path=path, n_ctx=m["n_ctx"], n_threads=m["n_threads"],
                         n_batch=512, flash_attn=True, verbose=False)
        self.cfg = cfg

    def chat(self, system, user, max_tokens):
        t0 = time.time()
        out = self.llm.create_chat_completion(
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
            max_tokens=max_tokens, temperature=self.cfg["model"]["temperature"])
        dt = time.time() - t0
        text = out["choices"][0]["message"]["content"].strip()
        usage = out.get("usage", {})
        return {"text": text, "latency_s": dt,
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens")}
