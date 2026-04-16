import model as m
import numpy as np


model = m.model(vocab_size= 50257, d_model=128)
input_text = "the cat is on the"
out_text = input_text+""
for _ in range(10):
    probs, predicted_word = model.forward(out_text)
    out_text += predicted_word

    # Dummy target: one-hot for the last position
    y = np.zeros_like(probs)
    target_id = int(np.random.randint(0, 50257))
    y[-1, target_id] = 1.0
    model.backprop(y, learning_rate=0.01)


print("Generated text:", out_text)
