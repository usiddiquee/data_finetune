# Run from a folder that holds the scripts plus train_repaired.jsonl and test.jsonl. Needs a GPU (tested on 8 GB).
python train.py base 0 test
for s in 1 2 3; do for c in chat chat_noend alpaca alpaca_noend; do
  python train.py $c $s test          # train and save
  python train.py $c $s test score    # score in a new process, so the training memory is free
done; done
python report.py
