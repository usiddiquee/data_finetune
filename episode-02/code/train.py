"""Same rows, same model, same settings. Only the packaging changes.
usage: train.py <chat|chat_noend|alpaca|alpaca_noend|base> <seed> <dev|test> [check|score]   train first, then run again with "score" """
import json, random, sys, time, torch, os
cond, seed, split = sys.argv[1], int(sys.argv[2]), sys.argv[3]; check = "check" in sys.argv; score = "score" in sys.argv; ADP = os.path.expanduser(f"~/episode-02-models/{cond}_{seed}"); SEEN = 1500; BS = 8; MAX = 200
from unsloth import FastLanguageModel; from unsloth.chat_templates import train_on_responses_only
from datasets import Dataset; from trl import SFTTrainer, SFTConfig; from norm import vendor_ok, product_ok, empty
rd = lambda f: [json.loads(l) for l in open(f + ".jsonl", encoding="utf-8")]
I = "Read the vulnerability description. Reply with JSON only, with the keys vendor and product."
body = lambda r: " ".join(r["text"].split()[:300]); ans = lambda r: json.dumps({"vendor": r["vendor"], "product": r["product"]}, ensure_ascii=False)
M, tok = FastLanguageModel.from_pretrained(ADP if score else "unsloth/Qwen3-1.7B-unsloth-bnb-4bit", max_seq_length=1024, load_in_4bit=True); t = 0
q = lambda r: [{"role": "user", "content": I + "\n\n" + body(r)}]
def ask(r, style): return f"### Instruction:\n{I}\n\n### Input:\n{body(r)}\n\n### Response:\n" if style == "alpaca" else tok.apply_chat_template(q(r), tokenize=False, add_generation_prompt=True, enable_thinking=False)
END = "<|im_end|>"; assert tok.eos_token == END, tok.eos_token
def full(r):
    if cond.startswith("alpaca"): x = ask(r, "alpaca") + ans(r) + END
    else: x = tok.apply_chat_template(q(r) + [{"role": "assistant", "content": ans(r)}], tokenize=False, enable_thinking=False).rstrip("\n")
    assert x.endswith(END); return x[:-len(END)] if cond.endswith("noend") else x
if cond != "base" and not score:
    M = FastLanguageModel.get_peft_model(M, r=16, lora_alpha=16, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], use_gradient_checkpointing="unsloth", random_state=seed)
    X = rd("train_repaired"); g = random.Random(seed); L = []
    while len(L) < SEEN: g.shuffle(X); L += X
    D = Dataset.from_list([{"text": full(r)} for r in L[:SEEN]])
    tr = SFTTrainer(model=M, processing_class=tok, train_dataset=D, args=SFTConfig(output_dir="/tmp/sft2", dataset_text_field="text", max_length=1024, per_device_train_batch_size=BS // 2, gradient_accumulation_steps=2, max_steps=SEEN // BS, learning_rate=2e-4, warmup_steps=10, logging_steps=50, report_to="none", seed=seed, save_strategy="no", dataset_num_proc=1))
    a, b = ("### Instruction:\n", "### Response:\n") if cond.startswith("alpaca") else ("<|im_start|>user\n", "<|im_start|>assistant\n")
    tr = train_on_responses_only(tr, instruction_part=a, response_part=b)
    # this trainer adds a missing end mark by itself, so for the "noend" versions we take it off again here
    if cond.endswith("noend"):
        e = tok.convert_tokens_to_ids(END); keys = [k for k in tr.train_dataset.column_names if k in ("input_ids", "labels", "attention_mask")]
        def cut(d):
            n = len(d["input_ids"]) - (d["input_ids"][-1] == e); return {k: d[k][:n] for k in keys}
        tr.train_dataset = tr.train_dataset.map(cut)
    # prove what the model is really taught: the graded part of the first rows, and how many rows teach the end mark
    lab = [[z for z in d["labels"] if z != -100] for d in tr.train_dataset]; e = tok.convert_tokens_to_ids(END)
    print(f"** {cond} rows {len(lab)} empty {sum(not z for z in lab)} teach-end {sum(e in z for z in lab)} graded: {tok.decode(lab[0])!r}")
    if check: from check_end import check_end; check_end(tr, tok); sys.exit()
    t0 = time.time(); tr.train(); t = time.time() - t0; M.save_pretrained(ADP); print(f"** saved {cond}_{seed} train {t:.0f}s"); sys.exit()  # scoring runs separately, so training memory is really free
FastLanguageModel.for_inference(M); tok.padding_side = "left"; T = rd(split); os.makedirs("runs", exist_ok=True); dec = json.JSONDecoder()
def first(a):
    i = a.find("{")
    try: j = dec.raw_decode(a[i:])[0] if i >= 0 else {}
    except Exception: j = {}
    return j if isinstance(j, dict) else {}
def whole(a):  # what an app would do: strip a code fence, then parse the entire reply
    a = a.strip(); a = a[a.find("\n") + 1:-3] if a.startswith("```") and a.endswith("```") else a
    try: j = json.loads(a); return isinstance(j, dict) and "vendor" in j
    except Exception: return False
for style in ("chat", "alpaca"):
    t1 = time.time(); res = [None] * len(T); order = sorted(range(len(T)), key=lambda i: len(T[i]["text"]))
    for i in range(0, len(T), 30):
        ix = order[i:i + 30]; x = tok([ask(T[k], style) for k in ix], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad(): o = M.generate(**x, max_new_tokens=MAX, do_sample=False)[:, x["input_ids"].shape[1]:]
        for k, y in zip(ix, o.tolist()):
            stops = [n for n, z in enumerate(y) if z in (tok.eos_token_id, tok.convert_tokens_to_ids("<|endoftext|>"))]; r = T[k]; a = tok.decode(y[:stops[0]] if stops else y, skip_special_tokens=False); j = first(a); v, p = j.get("vendor"), j.get("product")
            ok = vendor_ok(v, r["vendor"]); u = whole(a)
            res[k] = {"id": r["id"], "gold": [r["vendor"], r["product"]], "raw": a, "tokens": stops[0] if stops else len(y), "stopped": bool(stops), "usable": u, "v": ok, "p": product_ok(p, r["product"]), "v_usable": ok and u, "gave_up": empty(v)}
    json.dump(res, open(f"runs/{split}_{cond}_{seed}_{style}.json", "w", encoding="utf-8"), indent=0, ensure_ascii=False); n = len(res); s = lambda k: round(100 * sum(z[k] for z in res) / n, 1)
    print(f"== {split} {cond} seed{seed} asked:{style} | vendor {s('v')} product {s('p')} | usable {s('usable')} right+usable {s('v_usable')} | stopped {s('stopped')} tokens {sum(z['tokens'] for z in res)/n:.0f} | train {t:.0f}s eval {time.time()-t1:.0f}s", flush=True)
