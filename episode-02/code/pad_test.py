# the well-known way to lose the end mark: use the end mark as padding too
from transformers import AutoTokenizer, DataCollatorForLanguageModeling as C
import transformers; tok = AutoTokenizer.from_pretrained("unsloth/Qwen3-1.7B-unsloth-bnb-4bit")
x = tok('{"vendor": "SonicWall"}<|im_end|>')
for pad in (tok.pad_token, "<|im_end|>"):
    tok.pad_token = pad; l = C(tok, mlm=False)([x])["labels"][0].tolist(); print(transformers.__version__, "| padding", pad, "| graded:", tok.decode([t for t in l if t != -100]))
