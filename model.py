from transformer_block import transformer_block
import numpy as np
from last_layer import last_layer
import embedding as emb
import postion_encoder as pe
import tokenizer as tc
import functions as function
class model:

    def __init__(self, vocab_size, d_model,w_matrixs,transformer_blocks=4):
        self.tc = tc.toknizer()
        self.transformers = []
        for _ in range(transformer_blocks):
            self.transformers.append(transformer_block(d_model=d_model, w_matrixs=w_matrixs))
            
        self.emb = emb.embedding(d_model=d_model, word_size=vocab_size)
        self.pos_enc = pe.positional_encoder(d_model=d_model)
        self.output_layer = last_layer(d_model, vocab_size)

    def forward(self, input_text ,temperature=1.0, top_k=1):
        token_ids = self.tc.tokenize(input_text)
        x = self.emb.forward(token_ids)
        x = self.pos_enc.forward(x, seq_len=len(token_ids))
        for transformer in self.transformers:
            x = transformer.forward(x)
        probs = self.output_layer.forward(x)

        logits = self.output_layer.logits[-1] / temperature

        top_k_indices = np.argsort(logits)[-top_k:]
        top_k_logits = logits[top_k_indices]

        # stable softmax
        top_k_probs = function.softmax(top_k_logits)

        predicted_index = np.random.choice(top_k_indices, p=top_k_probs)

        predicted_word = self.tc.detokenize([predicted_index])
        
        return probs, predicted_word
        

    def backprop(self, y, learning_rate):
        d_x = self.output_layer.backprop(y, learning_rate)
        for transformer in reversed(self.transformers):
            d_x = transformer.backward(d_x, learning_rate)
        d_x = self.emb.backprop(d_x, learning_rate)
        return d_x
    def save_model(self, file_path):
        # Save the model parameters to a file

        np.savez(file_path, 
                 transformers=[transformer.get_parameters() for transformer in self.transformers],
                 embedding=self.emb.get_parameters(),
                 
                 output_layer=self.output_layer.get_parameters(),
                 num_parameters={
                     'transformers': [len(self.transformers),sum(transformer.get_parameters_number() for transformer in self.transformers)],
                     'embedding': self.emb.get_parameters_number(),
                     'output_layer': self.output_layer.get_parameters_number()
                 })

    def _unwrap_parameters(self, params):
        # np.savez stores Python dicts as 0-d object arrays, so load() needs to
        # unwrap those back into plain dictionaries before passing them on.
        if isinstance(params, np.ndarray) and params.shape == ():
            return params.item()
        return params

    def load(self, file_path):
        data = np.load(file_path, allow_pickle=True)

        transformers_params = data["transformers"]
        embedding_params = self._unwrap_parameters(data["embedding"])
        output_params = self._unwrap_parameters(data["output_layer"])

        for transformer, params in zip(self.transformers, transformers_params):
            transformer.set_parameters(self._unwrap_parameters(params))

        self.emb.set_parameters(embedding_params)
        self.output_layer.set_parameters(output_params)
    def get_parameters_number(self):
        total_params=[]
        total_params.append(sum(transformer.get_parameters_number() for transformer in self.transformers))
        total_params.append(self.emb.get_parameters_number())
        total_params.append(self.output_layer.get_parameters_number())
        total_params.append(sum(total_params))
        return total_params
