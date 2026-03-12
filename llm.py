import sys
from transformers import AutoTokenizer

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

model_name = "gpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)

samples = [
    "Hello, world! This is a tokenizer test.",
    "今天天气不错，我们来测试一下分词器。",
]
print(f"model_name: {model_name}")
print(f"tokenizer_type: {type(tokenizer)}")

for text in samples:
    ids = tokenizer.encode(text, add_special_tokens=False)
    tokens = tokenizer.convert_ids_to_tokens(ids)
    safe_tokens = [t.encode("unicode_escape").decode("ascii") for t in tokens]
    decoded_text = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    print("\ntext:", text)
    print("tokens:", safe_tokens)
    print("ids:", ids)
    print("decoded_text:", decoded_text)
    print("len(tokens) == len(ids):", len(tokens) == len(ids))
