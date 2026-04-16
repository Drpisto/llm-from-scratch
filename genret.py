import numpy as np
from model import model
import tokenizer as tc
import sys
tok = tc.toknizer()
m = model(vocab_size=tok.tokenizer.get_vocab_size(), d_model=128, transformer_blocks=32,w_matrixs=128*4)
out_text = "hello world "
for i in range(10):
    
    _,output = m.forward(out_text, temperature=0.8, top_k=5)
    out_text += output
print(out_text)
