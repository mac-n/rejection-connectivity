"""olmo_jlens_extend_vm.py: extend OLMo 3 7B Think's Jacobian lens from 100 to 400 C4 passages (Niamh 3 Dec 14:52 "let's do the olmo lens too", 15:31 "2a" = on L4s now).
Bluey, 3 Dec 2026. Same settings as the 20 Oct lens (connectome LABBOOK §52, scripts/jlfit_vm.py): anthropics/jacobian-lens README defaults (all source layers, target = final
layer, 128 tokens, skip_first 16, dim_batch 8). Passages: data/jlens/c4_val_prompts_410.json = the October 110 plus the next 300 documents of C4 en validation shard 0 with
>= 160 OLMo tokens, in file order (the same rule; checked 3 Dec that the first 110 match). The October lens used passages 0-99; this VM fits passages [start, start + n).
Fitted in chunks of --chunk passages, each saved the moment it is done (resumable). Touch /content/STOP to stop after the current chunk.
At the end it merges its own chunks (JacobianLens.merge: n-weighted mean, the same estimator as one fit) into ONE file, so only one ~1 GB file comes back per VM.
  python olmo_jlens_extend_vm.py --start 100 --n 100 --out /content/out/jl"""
import argparse, glob, json, os, time
ap = argparse.ArgumentParser(); ap.add_argument("--start", type=int); ap.add_argument("--n", type=int); ap.add_argument("--chunk", type=int, default=25)
ap.add_argument("--out"); ap.add_argument("--repo", default="allenai/Olmo-3-7B-Think"); ap.add_argument("--prompts", default="/content/data/c4_val_prompts_410.json"); A = ap.parse_args()
log = lambda s: print(time.strftime("%H:%M:%S ") + str(s), flush=True)


def main():
    import torch, transformers, jlens
    os.makedirs(A.out, exist_ok=True); dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = transformers.AutoTokenizer.from_pretrained(A.repo)
    hf = transformers.AutoModelForCausalLM.from_pretrained(A.repo, dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
    model = jlens.from_hf(hf, tok)
    P = [x["text"] for x in json.load(open(A.prompts))]; assert len(P) >= A.start + A.n, f"only {len(P)} passages"
    log(f"passages [{A.start}, {A.start + A.n}) in chunks of {A.chunk}; device {dev}")
    for c0 in range(A.start, A.start + A.n, A.chunk):
        fn = f"{A.out}/olmo_lens_p{c0}_{min(c0 + A.chunk, A.start + A.n)}.pt"
        if os.path.exists(fn): log(f"skip {fn} (done)"); continue
        if os.path.exists("/content/STOP"): log("STOP file found: no more chunks"); break
        t0 = time.time()
        lens = jlens.fit(model, prompts=P[c0:min(c0 + A.chunk, A.start + A.n)], checkpoint_path=f"{A.out}/ck_{c0}.pt", checkpoint_every=5)
        lens.save(fn + ".tmp"); os.replace(fn + ".tmp", fn); os.path.exists(f"{A.out}/ck_{c0}.pt") and os.remove(f"{A.out}/ck_{c0}.pt")
        log(f"CHUNK_DONE {fn}: {lens!r} {time.time() - t0:.0f}s ({(time.time() - t0) / A.chunk:.0f} s per passage)")
    fs = sorted(glob.glob(f"{A.out}/olmo_lens_p*.pt"))
    if not fs: log("NO_CHUNKS"); return
    merged = jlens.JacobianLens.merge([jlens.JacobianLens.load(f) for f in fs]); out = f"{A.out}/olmo_lens_vm_{A.start}.pt"
    merged.save(out + ".tmp"); os.replace(out + ".tmp", out); log(f"MERGED {len(fs)} chunks -> {out}: {merged!r}")
    log("EXT_DONE")


if __name__ == "__main__":
    main()
