# Build the Dataset

Code, data and scores for the "Build the Dataset" video series by The AI IT Guy: how to prepare data for fine-tuning a language model, tested with real training runs.

| Episode | What's inside |
|---|---|
| [1. Fine-Tuning Made This AI Worse](episode-01) | A small model dropped from 75% to 38% after training. The data, the scripts and every answer. |
| [2. This AI Knows the Answer. It Just Won't Stop](episode-02) | One missing end mark: still 77% right, but 0% of replies usable. A script that checks your own training for it. |

## Check your own training file

```
python episode-01/check_data.py train.jsonl text vendor product
```

Give it a JSONL file, the name of the input field, then one or more answer fields. It counts empty answers and exact copies, and lists the most common answers. It needs only Python.

Each episode folder lists its own data sources, licences and limits.
