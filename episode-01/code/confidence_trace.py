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
    tr = train_on_responses_only(tr, instruction_part="<|im_start|>user\n", response_part="<|im_start|>assistant\n")
from transformers import TrainerCallback
import math
T = {r["id"]: r for r in rd("test")}; IDS = ["CVE-2020-8816", "CVE-2018-7600", "CVE-2014-6271", "CVE-2025-40536"]; NAME = {"CVE-2020-8816": "Pi-hole", "CVE-2018-7600": "Drupal", "CVE-2014-6271": "GNU", "CVE-2025-40536": "SolarWinds"}; LOG = []
def lp(m, r, v):
    a = tok.apply_chat_template(q(r), tokenize=False, add_generation_prompt=True, enable_thinking=False) + '{"vendor": "'; A = tok(a, return_tensors="pt").input_ids; F = tok(a + v + '",', return_tensors="pt").input_ids.to("cuda"); n = A.shape[1]
    with torch.no_grad(): L = m(input_ids=F).logits[0].float().log_softmax(-1)
    return sum(L[i - 1, F[0, i]].item() for i in range(n, F.shape[1]))
def probe(m, step):
    was = m.training; m.eval(); o = {"step": step}
    for i in IDS: o[NAME[i]] = [round(math.exp(lp(m, T[i], NAME[i])), 4), round(math.exp(lp(m, T[i], "n/a")), 4)]
    m.train(was); LOG.append(o); print("== ", o, flush=True)
class C(TrainerCallback):
    def on_step_end(s, a, st, c, model=None, **k):
        if st.global_step % 8 == 0 or st.global_step in (1, 2, 4, 12) or st.global_step == st.max_steps: probe(model, st.global_step)
def gen(m):
    m.eval(); o = {}
    for i in IDS:
        x = tok(tok.apply_chat_template(q(T[i]), tokenize=False, add_generation_prompt=True, enable_thinking=False), return_tensors="pt").to("cuda")
        with torch.no_grad(): y = m.generate(**x, max_new_tokens=40, do_sample=False)
        o[NAME[i]] = tok.decode(y[0, x["input_ids"].shape[1]:], skip_special_tokens=True)
    print("== GEN", o, flush=True)
gen(M); probe(M, 0); tr.add_callback(C()); tr.train(); gen(M); json.dump(LOG, open(f"trace_{cond}_{seed}.json", "w"))
