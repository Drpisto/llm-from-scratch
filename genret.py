import numpy as np
from model import model
import tokenizer as tc
train_data = "hello world this is a test of the transformer model"

tokenizer = tc.toknizer()
tokens = tokenizer.tokenize(train_data)
print("Tokens:", len(tokens))

m = model(vocab_size=tokenizer.tokenizer.get_vocab_size(), d_model=128, transformer_blocks=8)
for epoch in range(10):
    total_loss = 0

    for i in range(len(tokens) - 1):
        x = tokenizer.detokenize(tokens[:i+1])       # input sequence
        y_true = tokens[i+1]   # next token

        probs, _ = m.forward(x)

        y = np.zeros_like(probs)
        y[-1, y_true] = 1.0

        # loss (اختياري للطباعة)
        loss = -np.log(probs[-1, y_true] + 1e-9)
        total_loss += loss

        m.backprop(y, learning_rate=0.01)

    print("loss:", total_loss / 10)

out_text = "hello"

for _ in range(5):
    probs, predicted_word = m.forward(out_text)
    out_text += predicted_word

print(out_text)
