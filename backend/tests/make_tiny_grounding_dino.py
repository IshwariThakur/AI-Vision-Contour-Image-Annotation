"""Tiny Grounding DINO with RANDOM weights: same classes/processor/folder layout as the real
model, used only to test the app's code paths (outputs are meaningless)."""
import sys, torch
from transformers import (GroundingDinoConfig, GroundingDinoForObjectDetection, GroundingDinoProcessor,
                          GroundingDinoImageProcessor, BertTokenizerFast, SwinConfig, BertConfig)
out = sys.argv[1]
words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", ".", "a", "cup", "spoon", "saucer", "trash", "bin", "cutting",
         "board", "shoe", "bag", "watch", "bottle", "plate", "bowl", "glass", "##s", "_", "net", "rov", "animal", "fish"]
from pathlib import Path
Path(out).mkdir(parents=True, exist_ok=True)
vocab = Path(out) / "vocab.txt"
vocab.write_text("\n".join(words) + "\n")
tok = BertTokenizerFast(str(vocab), do_lower_case=True)
ip = GroundingDinoImageProcessor(size={"shortest_edge": 128, "longest_edge": 192})
proc = GroundingDinoProcessor(image_processor=ip, tokenizer=tok)
cfg = GroundingDinoConfig(
    backbone_config=SwinConfig(embed_dim=16, depths=[1, 1, 1, 1], num_heads=[1, 1, 1, 1], window_size=4,
                               out_features=["stage2", "stage3", "stage4"], image_size=64),
    text_config=BertConfig(vocab_size=len(words), hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                           intermediate_size=64),
    d_model=32, encoder_layers=1, decoder_layers=2, num_queries=30, encoder_ffn_dim=64, decoder_ffn_dim=64,
    encoder_attention_heads=2, decoder_attention_heads=2, num_feature_levels=4, encoder_n_points=2, decoder_n_points=2,
    max_text_len=256)
torch.manual_seed(0)
GroundingDinoForObjectDetection(cfg).eval().save_pretrained(out)
proc.save_pretrained(out)
print("saved", out)
