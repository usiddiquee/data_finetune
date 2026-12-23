import json, random, sys, time, torch, os
cond, seed, split = sys.argv[1], int(sys.argv[2]), sys.argv[3]; SEEN = 1500; BS = 8
from unsloth import FastLanguageModel; from unsloth.chat_templates import train_on_responses_only
from datasets import Dataset; from trl import SFTTrainer, SFTConfig; from norm import vendor_ok, product_ok, empty
rd = lambda f: [json.loads(l) for l in open(f + ".jsonl", encoding="utf-8")]
S = "Read the vulnerability description. Reply with JSON only, with the keys vendor and product.\n\n"
q = lambda r: [{"role": "user", "content": S + " ".join(r["text"].split()[:300])}]
M, tok = FastLanguageModel.from_pretrained("unsloth/Qwen3-1.7B-unsloth-bnb-4bit", max_seq_length=1024, load_in_4bit=True); t = 0; mem = 0
if cond != "base":
    M = FastLanguageModel.get_peft_model(M, r=16, lora_alpha=16, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], use_gradient_checkpointing="unsloth", random_state=seed)
    X = rd("train_" + cond); g = random.Random(seed); L = []
    while len(L) < SEEN: g.shuffle(X); L += X
    D = Dataset.from_list([{"text": tok.apply_chat_template(q(r) + [{"role": "assistant", "content": json.dumps({"vendor": r["vendor"], "product": r["product"]}, ensure_ascii=False)}], tokenize=False, enable_thinking=False)} for r in L[:SEEN]])
    tr = SFTTrainer(model=M, processing_class=tok, train_dataset=D, args=SFTConfig(output_dir="/tmp/sft", dataset_text_field="text", max_length=1024, per_device_train_batch_size=BS // 2, gradient_accumulation_steps=2, max_steps=SEEN // BS, learning_rate=2e-4, warmup_steps=10, logging_steps=50, report_to="none", seed=seed, save_strategy="no", dataset_num_proc=1))
    tr = train_on_responses_only(tr, instruction_part="<|im_start|>user\n", response_part="<|im_start|>assistant\n"); t0 = time.time(); tr.train(); t = time.time() - t0; mem = torch.cuda.max_memory_reserved() / 1e9
FastLanguageModel.for_inference(M); tok.padding_side = "left"; T = rd(split); O = []; t1 = time.time()
for i in range(0, len(T), 20):
    b = T[i:i + 20]; x = tok([tok.apply_chat_template(q(r), tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in b], return_tensors="pt", padding=True).to("cuda")
    with torch.no_grad(): o = M.generate(**x, max_new_tokens=60, do_sample=False)
    O += tok.batch_decode(o[:, x["input_ids"].shape[1]:], skip_special_tokens=True)
import re; res = []
for r, a in zip(T, O):
    try: j = json.loads(re.search(r"\{.*\}", a, re.S).group(0)); j = j if isinstance(j, dict) else {}
    except Exception: j = {}
    v, p = j.get("vendor"), j.get("product"); res.append({"id": r["id"], "gold": [r["vendor"], r["product"]], "got": [v, p], "json": bool(j), "v": vendor_ok(v, r["vendor"]), "p": product_ok(p, r["product"]), "gave_up": empty(v)})
os.makedirs("runs", exist_ok=True); json.dump(res, open(f"runs/{split}_{cond}_{seed}.json", "w"), indent=0); n = len(res); s = lambda k: round(100 * sum(x[k] for x in res) / n, 1)
print(f"== {split} {cond} seed{seed}: vendor {s('v')}% product {s('p')}% gave up {s('gave_up')}% json {s('json')}% | train {t:.0f}s eval {time.time()-t1:.0f}s mem {mem:.1f}GB")
