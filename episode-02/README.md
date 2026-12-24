# Episode 2: one missing end mark

Same small model (Qwen3 1.7B), same 1,214 rows, same settings. Only the layout and the end mark `<|im_end|>` change. The task: read a vulnerability description, reply with JSON naming the vendor and product.

| Trained in | End mark taught | Asked in | Right vendor | Whole reply is valid JSON |
|---|---|---|---|---|
| not trained (1 run) | - | chat | 75.0% | 100% |
| not trained (1 run) | - | plain | 73.0% | 0% |
| plain | yes | plain | 76.7% | **100%** |
| plain | **no** | plain | 76.9% | **0%** |
| plain | yes | chat | 76.1% | 100% |
| plain | no | chat | 76.8% | 100% |
| chat | yes | chat | 76.4% | 99.9% |
| chat | no | chat | 76.3% | 99.9% |
| chat | yes | plain | 76.7% | 0% |
| chat | no | plain | 76.7% | 0% |

Trained versions are the average of 3 runs on 300 alerts. "Plain" is the Alpaca layout (`### Instruction:` / `### Response:`). Replies were cut off at 200 tokens. In the 0% rows the first answer was usually fine, and then the model kept writing.

## Check your own training

Put `check_end.py` next to your training script. After you build the trainer and before you train:

```python
from check_end import check_end
check_end(trainer, tokenizer)
```

It looks at what the trainer will really use, not at your file. Tested with TRL 1.20.0 and Transformers 5.18.0. It counts a row as good if one of the last three graded tokens is the tokenizer's end mark. If your chat layout ends with a different mark, check that one instead.

## How the mark gets lost

`code/pad_test.py` shows one common cause: if the padding token is set to the end mark, the standard Transformers collator ignores both.

In our test we removed the mark on purpose. The trainer adds a missing one back by itself.

## Files

- `data/`: the training rows and the 300-alert test set
- `scores/`: every reply from every run (`test_<trained>_<run>_<asked>.json`, `alpaca` = plain, `noend` = mark not taught)
- `code/`: the scripts. Copy the two data files next to them, then run `all.sh`

## Limits

One small model that already knew its own chat layout, one task, one dataset. A model without chat training may behave differently.

## Sources and licences

- **CVE records:** Copyright © The MITRE Corporation. CVE is a trademark of The MITRE Corporation. Used under the [CVE Terms of Use](https://www.cve.org/Legal/TermsOfUse), copied in `CVE_LICENSE.txt`.
- **Test answers:** CISA Known Exploited Vulnerabilities catalog, CC0 1.0. No endorsement by CISA is implied.
- **AI-generated labels:** rows in `train_repaired.jsonl` with `"source": "deepseek"` have names written by DeepSeek, kept only if the names appear in the original text. They may still contain mistakes.
