import numpy as np
from model import model
import tokenizer as tc

m = model(vocab_size=tc.Tokenizer.get_vocab_size(), d_model=512, transformer_blocks=4)
out_text = "hello"

for _ in range(5):
    probs, predicted_word = m.forward(out_text)
    out_text += predicted_word
    m.save_model('model_parameters.npz')  # Save the model parameters after each prediction
print(out_text)
