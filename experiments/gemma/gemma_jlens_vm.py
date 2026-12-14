"""gemma_jlens_vm.py: a Jacobian lens for Gemma 3 27B it, on a Colab G4. Bluey, 3 Dec 2026, Niamh 12:39 "can we build a lens for gemma?", 12:41 "yeah start it".
Same recipe as the OLMo lens (connectome LABBOOK §52): anthropics/jacobian-lens, README defaults (all layers below the last, target = final layer,
128 tokens, skip_first 16), generic web text (C4 en validation, connectome/data/jlens/c4_val_prompts.json), in file order.
Why: Gemma's head writes were read through the plain output vocabulary (no lens existed). This lens is what OLMo's head writes were read through.

  STEP 1, the timing test Niamh approved: prompt 0 at dim_batch 8, prompt 1 at dim_batch 16 (falls back to 8 on out-of-memory); seconds per prompt,
          peak GPU memory, and a sanity readout ("Fact: The capital of France is" -> expect " Paris" in upper layers). Logs BENCH_DONE.
  STEP 2, only useful if Niamh says go: carries on with prompts 2..49 in chunks of 4, each chunk saved as it finishes (save-as-you-go).
          Not approved yet, so it stops itself 45 minutes after BENCH_DONE unless /content/GO exists. /content/STOP stops it at the next chunk.
          (The machine bills the same per hour whether it fits or waits, so fitting while she decides costs nothing extra.)
          At the end: merge all chunks (n-weighted mean, as for OLMo), split-half check (first half of the prompts vs second half, Frobenius cosine
          per layer), save the merged lens in half precision. Logs JLFIT_DONE.
Reads the Hugging Face token from /content/hf_token (uploaded as a file, never printed; Gemma is gated) and deletes that file once the model is loaded.
"""
import gc, glob, json, os, sys, time, traceback
E = os.environ.get   # JL_* overrides are for the laptop smoke test only (tiny Gemma 3 270M); the VM run uses the defaults
OUT, DATA, CTL = E("JL_OUT", "/content/out/jl"), E("JL_DATA", "/content/data/c4_val_prompts.json"), E("JL_CTL", "/content"); os.makedirs(OUT, exist_ok=True); T0 = time.time()
log = lambda s: print(time.strftime("%H:%M:%S ") + s, flush=True)
if os.path.exists("/content/hf_token"): os.environ["HF_TOKEN"] = open("/content/hf_token").read().strip(); log("hf token file found (not shown)")
REPO, N_PROMPTS, CHUNK, CAP_MIN = E("JL_REPO", "google/gemma-3-27b-it"), int(E("JL_N", "50")), 4, 45
NAME = REPO.split("/")[-1].replace("-", "_").replace(".", "")


def main():
    import torch, transformers, jlens
    cuda = torch.cuda.is_available(); peak = lambda: torch.cuda.max_memory_allocated() / 2**30 if cuda else 0.0
    log(f"torch {torch.__version__}, transformers {transformers.__version__}, " + (f"GPU {torch.cuda.get_device_name(0)}, {torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GB" if cuda else "CPU (smoke test)"))
    tok = transformers.AutoTokenizer.from_pretrained(REPO)
    t = time.time(); hf = transformers.AutoModelForCausalLM.from_pretrained(REPO, dtype=torch.bfloat16 if cuda else torch.float32).to("cuda" if cuda else "cpu").eval()
    log(f"loaded {type(hf).__name__} in {time.time() - t:.0f}s")
    os.path.exists("/content/hf_token") and os.remove("/content/hf_token"); log("hf token file removed from the VM")
    model = jlens.from_hf(hf, tok); log(f"from_hf ok: {model!r}")
    docs = [x["text"] for x in json.load(open(DATA))]
    P = [d for d in docs if len(tok(d, add_special_tokens=False)["input_ids"]) >= 130][:N_PROMPTS]
    log(f"{len(P)} prompts with at least 130 Gemma tokens (of {len(docs)} docs); each is cut to 128 tokens by fit()")

    def fit(prompts, db, name):
        fn = f"{OUT}/{name}.pt"
        if os.path.exists(fn): log(f"skip {name} (done)"); return jlens.JacobianLens.load(fn), None
        cuda and torch.cuda.reset_peak_memory_stats(); t = time.time(); oom = False
        try: lens = jlens.fit(model, prompts=prompts, dim_batch=db, checkpoint_path=f"{OUT}/ck_{name}.pt", checkpoint_every=1)
        except torch.OutOfMemoryError: oom = True
        if oom:                                                     # handled OUTSIDE the except block, or the exception keeps the tensors alive
            gc.collect(); cuda and torch.cuda.empty_cache(); log(f"{name}: out of memory at dim_batch {db}"); return None, None
        dt = time.time() - t; lens.save(fn + ".tmp"); os.replace(fn + ".tmp", fn)
        log(f"{name}: {len(prompts)} prompt(s), dim_batch {db}: {dt:.0f}s ({dt / len(prompts):.0f}s per prompt), peak GPU {peak():.1f} GB")
        return lens, dt / len(prompts)

    # STEP 1: the timing test
    l0, s8 = fit(P[:1], 8, "c000_db8")
    l1, s16 = fit(P[1:2], 16, "c001_db16")
    if l1 is None: l1, s16b = fit(P[1:2], 8, "c001_db8"); db, sec = 8, s8
    else: db, sec = (16, s16) if (s8 is None or s16 < s8) else (8, s8)
    try:
        lens2 = jlens.JacobianLens.merge([l0, l1]); layers = [L for L in (10, 20, 30, 40, 50, 55, 60) if L in lens2.source_layers]
        for use_j in (True, False):
            ll, ml, ids = lens2.apply(model, "Fact: The capital of France is", layers=layers, positions=[-1], use_jacobian=use_j)
            log(f"SANITY ({'J-lens, 2 prompts' if use_j else 'plain unembed'}): model says {[tok.decode([i]) for i in ml[0].topk(3).indices]}; "
                + "; ".join(f"L{L} {[tok.decode([i]) for i in ll[L][0].topk(3).indices]}" for L in layers))
        del lens2
    except Exception: log("SANITY readout failed (timing still valid):\n" + traceback.format_exc())
    del l0, l1; gc.collect(); cuda and torch.cuda.empty_cache()
    if sec:
        h = sec * N_PROMPTS / 3600
        log(f"BENCH_DONE: {sec:.0f}s per prompt at dim_batch {db}; {N_PROMPTS} prompts would take about {h:.1f} h of fitting, about {h * 11.2:.0f} units at 11.2/hr "
            f"(plus about 10 min loading); elapsed so far {(time.time() - T0) / 60:.0f} min")
    else: log("BENCH_FAILED: no prompt fitted"); return
    tb = time.time()

    # STEP 2: the rest of the lens, only if Niamh says go (/content/GO); otherwise stops itself after CAP_MIN minutes
    for c, i in enumerate(range(2, len(P), CHUNK)):
        if os.path.exists(f"{CTL}/STOP"): log("STOP file found: stopping"); return
        if not os.path.exists(f"{CTL}/GO") and time.time() - tb > CAP_MIN * 60: log(f"NO_GO_BY_CAP: no go-ahead within {CAP_MIN} min of BENCH_DONE; stopping"); return
        lc, _ = fit(P[i:i + CHUNK], db, f"c{c + 2:03d}_p{i}")
        if lc is None: log("chunk failed: stopping"); return
        del lc; gc.collect()
    # merge one chunk at a time (all chunks at once would need about 100 GB of memory): two running sums, first and second half of the prompts
    fs = sorted(f for f in glob.glob(f"{OUT}/c*.pt") if not os.path.basename(f).startswith("ck_")); half = len(fs) // 2; S, N = [{}, {}], [0, 0]
    for k, f in enumerate(fs):
        x = jlens.JacobianLens.load(f); h = int(k >= half); N[h] += x.n_prompts
        for L, J in x.jacobians.items(): S[h][L] = S[h][L] + J * x.n_prompts if L in S[h] else J * x.n_prompts
        del x; gc.collect()
    log(f"merged {len(fs)} chunk lenses, {N[0] + N[1]} prompts")
    cs = []
    for L in sorted(S[0]):
        a, b = S[0][L].double().flatten(), S[1][L].double().flatten(); cs.append(f"L{L} {float(a @ b / (a.norm() * b.norm())):.2f}"); del a, b
    log(f"SPLIT-HALF (prompts {N[0]} vs {N[1]}), Frobenius cosine by layer: " + ", ".join(cs))
    full = jlens.JacobianLens({L: (S[0][L] + S[1][L]) / (N[0] + N[1]) for L in S[0]}, n_prompts=N[0] + N[1], d_model=next(iter(S[0].values())).shape[0])
    fn = f"{OUT}/{NAME}_lens{N[0] + N[1]}.pt"; full.save(fn + ".tmp"); os.replace(fn + ".tmp", fn)
    log(f"JLFIT_DONE: {fn}; total {(time.time() - T0) / 3600:.1f} h")


if __name__ == "__main__":
    try: main()
    except Exception: log("JLENS_FAILED\n" + traceback.format_exc())
    finally: os.path.exists("/content/hf_token") and os.remove("/content/hf_token"); log("END")
