"""TEST-ONLY: tiny randomly initialised models in the formats the pipeline loads (no download, a few MB, CPU).

Usage: python tests/make_tiny_models.py <out_dir>  ->  tiny_bert/ (embedder), tiny_rerank/ (cross-encoder), tiny_qwen/ (chat LM),
       sizes/tiny-{0.5B,1.5B,3B,7B}/ (copies of tiny_qwen whose names carry a nominal size, for the model-size comparison).
Their outputs are noise; tests/mock_llm_stage.py replaces generation with scripted answers.
"""
import os, sys, json, string, shutil
os.makedirs(sys.argv[1] if len(sys.argv) > 1 else "tiny_models", exist_ok=True)
os.chdir(sys.argv[1] if len(sys.argv) > 1 else "tiny_models")
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, processors
from transformers import (PreTrainedTokenizerFast, BertConfig, BertModel, BertForSequenceClassification, BertTokenizerFast,
                          Qwen2Config, Qwen2ForCausalLM)
# --- tiny BERT encoder + reranker ---
vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + list(string.ascii_lowercase + string.digits + string.punctuation) + \
        ["##" + c for c in string.ascii_lowercase + string.digits]
os.makedirs("tiny_bert", exist_ok=True); os.makedirs("tiny_rerank", exist_ok=True)
open("tiny_bert/vocab.txt", "w").write("\n".join(vocab))
tok = BertTokenizerFast("tiny_bert/vocab.txt")
cfg = BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64, max_position_embeddings=512)
BertModel(cfg).save_pretrained("tiny_bert"); tok.save_pretrained("tiny_bert")
cfg.num_labels = 1
BertForSequenceClassification(cfg).save_pretrained("tiny_rerank"); tok.save_pretrained("tiny_rerank")
# --- tiny Qwen2 chat model with a byte-level BPE tokenizer and a ChatML template ---
t = Tokenizer(models.BPE())
t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False); t.decoder = decoders.ByteLevel()
specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
tr = trainers.BpeTrainer(vocab_size=600, special_tokens=specials, initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
corpus = ['{"facts": [{"evidence": "x", "event_type": "PROBLEM"}]}', "started apixaban 5 mg PO BID for atrial fibrillation",
          "Hospital Course: On 2121-03-10, diagnosed with pneumonia."] * 50
t.train_from_iterator(corpus, tr)
hf = PreTrainedTokenizerFast(tokenizer_object=t, eos_token="<|im_end|>", pad_token="<|endoftext|>", unk_token=None)
hf.chat_template = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
                    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
os.makedirs("tiny_qwen", exist_ok=True)
hf.save_pretrained("tiny_qwen")
qc = Qwen2Config(vocab_size=len(hf), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                 num_key_value_heads=1, max_position_embeddings=32768, eos_token_id=hf.convert_tokens_to_ids("<|im_end|>"),
                 pad_token_id=hf.convert_tokens_to_ids("<|endoftext|>"), tie_word_embeddings=True)
Qwen2ForCausalLM(qc).save_pretrained("tiny_qwen")
for size in ("0.5B", "1.5B", "3B", "7B"):
    d = os.path.join("sizes", f"tiny-{size}")
    if not os.path.exists(d):
        shutil.copytree("tiny_qwen", d)
print("tiny models ok", len(hf))
