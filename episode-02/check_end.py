"""Does your training data teach the model to stop? Use it after you build the trainer and before trainer.train():

    from check_end import check_end
    check_end(trainer, tokenizer)

It looks at what the trainer will really use, not at your file, because the trainer may add or remove marks."""
def check_end(trainer, tok, n=2000):
    from torch.utils.data import DataLoader
    D = trainer.train_dataset; D = D.select(range(min(n, len(D)))); end = tok.eos_token_id; good = rows = 0; show = None
    # one row at a time: some trainers glue several rows together, which would hide a bad one
    keep = [c for c in D.column_names if c in ("input_ids", "attention_mask", "labels")]
    for b in DataLoader(D.select_columns(keep), batch_size=1, collate_fn=trainer.data_collator):
        for lab in b["labels"].tolist():
            g = [t for t in lab if t != -100]; rows += 1; good += bool(g) and end in g[-3:]; show = show or g
    print(f"The model is graded on:  {tok.decode(show[-24:])}"); print(f"End mark:                {tok.eos_token}")
    print(f"Rows that teach it:      {good} of {rows}"); print("OK" if good == rows else "PROBLEM: some rows never teach the model to stop")
    return good, rows
