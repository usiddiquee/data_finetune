# Episode 1: when fine-tuning makes a model worse

Same small model (Qwen3 1.7B), same settings, different training data. The task: read a vulnerability description, name the vendor and product.

| Training data | Rows | Right vendor (lowest to highest of 3 runs) | Right product | Answered "n/a" |
|---|---|---|---|---|
| None | 0 | 74.7% (1 run) | 70.7% | 1% |
| Raw | 1,500 | 38.0% (36.0 to 40.3) | 36.1% | 51% |
| Raw, same size as clean | 692 | 32.3% (30.0 to 34.7) | 32.1% | 59% |
| Clean | 692 | 72.0% (71.0 to 74.0) | 73.3% | 0% |
| Clean + repaired | 1,214 | 76.6% (75.3 to 77.3) | 73.2% | 0% |

Clean and clean + repaired are both **too close to the untrained model to call a winner**.

## Check your own data

```
python check_data.py train.jsonl text vendor product
```

It takes a JSONL file, then the name of the input field, then one or more answer fields.

## Files

- `data/`: the four training versions and the 300-alert test set
- `scores/`: every answer from every run
- `code/`: the scripts as they were used, in this order: `fetch.py`, `build.py`, `repair.py`, `all.sh`, `report.py`. They expect the data files and CISA's `kev.json` in the same folder.

`fetch.py` reads the live CVE list, so a new download can differ from ours. Use the files in `data/` to repeat the training.

## Limits

One small model, one task, one dataset. The answer key is CISA's own naming, so a few answers marked wrong are arguable.

## Sources and licences

- **CVE records:** Copyright © The MITRE Corporation. CVE is a trademark of The MITRE Corporation. Used under the [CVE Terms of Use](https://www.cve.org/Legal/TermsOfUse), copied in `CVE_LICENSE.txt`.
- **Test answers:** CISA Known Exploited Vulnerabilities catalog, CC0 1.0. No endorsement by CISA is implied.
- **AI-generated labels:** the 522 rows in `train_repaired.jsonl` with `"source": "deepseek"` have vendor and product names written by DeepSeek. Each was kept only if the names appear in the original text. They may still contain mistakes.

## Confidence during training

`scores/confidence_raw_seed1.json` is an extra measurement that is not shown in the video: how likely the model was to answer with the right vendor, and with "n/a", at points during one separate training run on the raw data (`code/confidence_trace.py`).
