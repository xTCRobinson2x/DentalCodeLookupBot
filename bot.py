import re
import numpy as np
from tensorflow import keras
# https://keras.io/api/layers/attention_layers/attention/
from keras.layers import Input, LSTM, Dense, Attention, Concatenate, Embedding
from keras.models import Model, load_model
import os
from keras.optimizers import RMSprop, Adam
import tensorflow as tf
import nltk
import spacy
import scispacy
from scispacy.linking import EntityLinker
from transformers import pipeline, GenerationConfig
import torch
import pickle

print("Loading Phi:")
#pipe = pipeline("text-generation", model="TinyLlama/TinyLlama-1.1B-Chat-v1.0", device = 0)
pipe = pipeline("text-generation", model="microsoft/Phi-3.5-mini-instruct", device = 0)
pipe.model.generation_config.max_new_tokens=12

# Define start and end tokens
START_TOKEN = "START"
END_TOKEN = "END"

CACHE_FILE = "model_cache.pkl"
if os.path.exists(CACHE_FILE):
    print("Loading from cache")
    with open(CACHE_FILE, 'rb') as f:
        cache = pickle.load(f)

    pairs                        = cache['pairs']
    input_docs                   = cache['input_docs']
    target_docs                  = cache['target_docs']
    input_features_dict          = cache['input_features_dict']
    target_features_dict         = cache['target_features_dict']
    reverse_input_features_dict  = cache['reverse_input_features_dict']
    reverse_target_features_dict = cache['reverse_target_features_dict']
    encoder_input_data           = cache['encoder_input_data']
    decoder_input_data           = cache['decoder_input_data']
    decoder_target_data          = cache['decoder_target_data']
    num_encoder_tokens           = cache['num_encoder_tokens']
    num_decoder_tokens           = cache['num_decoder_tokens']
    max_encoder_seq_length       = cache['max_encoder_seq_length']
    max_decoder_seq_length       = cache['max_decoder_seq_length']
    print("Cache loaded")

else:
  nlp = spacy.load("en_core_sci_lg")
  nlp.add_pipe("scispacy_linker", config={
      "resolve_abbreviations": True,
      "linker_name": "umls"
  })

  print("Synonyms | UMLS linker added")



  #os.environ["CUDA_VISIBLE_DEVICES"] = "-1"



  print("Loading data files: ")
  with open("descriptions.txt", 'r', encoding='utf-8') as f:
      lines = f.read().split('\n')
  with open("ada_codes.txt", 'r', encoding='utf-8') as f:
      lines2 = f.read().split('\n')

  # Generate Synonyms
  synonyms_dict = {}
  confidence_threshold = 0.85
  for description, code in zip(lines, lines2):
    doc = nlp(description)
    linker = nlp.get_pipe("scispacy_linker")
    synonyms = set()

    for ent in doc.ents:
      for umls_ent in ent._.kb_ents:
        confidence = umls_ent[1]
        if confidence >= confidence_threshold:
          concept = linker.kb.cui_to_entity[umls_ent[0]]
          for alias in concept.aliases:
            clean = alias.lower().strip()
            synonyms.add(clean)
    synonyms_dict[code] = {
        'original' : description,
        'synonyms' : list(synonyms)
    }

  # Synonym pairings
  syn_pairs = []
  for description, code in zip(lines, lines2):
    syn_pairs.append((description,code))
    if code in synonyms_dict:
      for syn in synonyms_dict[code]['synonyms']:
        syn_pairs.append((syn, code))




  print("Preprocessing text: ")
  lines = [" ".join(re.findall(r"\w+", pair[0])) for pair in syn_pairs]
  lines2 = [" ".join(re.findall(r"\w+", pair[1])) for pair in syn_pairs]
  pairs = list(zip(lines, lines2))
  print("Number of pairs: ",len(pairs))



  input_docs, target_docs = [], []
  input_tokens, target_tokens = set(), set()

  for input_line, target_line in pairs[:]:
      input_docs.append(input_line)
      target_line = START_TOKEN + ' ' + target_line + ' ' + END_TOKEN
      target_docs.append(target_line)

      for token in re.findall(r"[\w']+|[^\s\w]", input_line):
          input_tokens.add(token)
      for token in target_line.split():
          target_tokens.add(token)

  target_tokens.add(START_TOKEN)
  target_tokens.add(END_TOKEN)

  input_tokens = sorted(list(input_tokens))
  target_tokens = sorted(list(target_tokens))
  num_encoder_tokens = len(input_tokens)
  num_decoder_tokens = len(target_tokens)

  print(f"Input vocabulary size: {num_encoder_tokens}")
  print(f"Target vocabulary size: {num_decoder_tokens}")
  print(f"START_TOKEN in vocabulary: {START_TOKEN in target_tokens}")
  print(f"END_TOKEN in vocabulary: {END_TOKEN in target_tokens}")

  input_features_dict = {token: i for i, token in enumerate(input_tokens)}
  target_features_dict = {token: i for i, token in enumerate(target_tokens)}
  reverse_input_features_dict = {i: token for token, i in input_features_dict.items()}
  reverse_target_features_dict = {i: token for token, i in target_features_dict.items()}

  max_encoder_seq_length = max(len(re.findall(r"[\w']+|[^\s\w]", doc)) for doc in input_docs)
  max_decoder_seq_length = max(len(doc.split()) for doc in target_docs)

  print(f"Max encoder sequence length: {max_encoder_seq_length}")
  print(f"Max decoder sequence length: {max_decoder_seq_length}")

  encoder_input_data = np.zeros((len(input_docs), max_encoder_seq_length), dtype='float32')
  decoder_input_data = np.zeros((len(input_docs), max_decoder_seq_length), dtype='float32')
  decoder_target_data = np.zeros((len(input_docs), max_decoder_seq_length, num_decoder_tokens), dtype='float32')

  print("Vectorizing sequences: ")
  for line, (input_doc, target_doc) in enumerate(zip(input_docs, target_docs)):
      for t, token in enumerate(re.findall(r"[\w']+|[^\s\w]", input_doc)):
          if token in input_features_dict:
              encoder_input_data[line, t] = input_features_dict[token]

      target_tokens_list = target_doc.split()
      for t, token in enumerate(target_tokens_list):
          if token in target_features_dict:
              decoder_input_data[line, t] = target_features_dict[token]
              if t > 0:
                  decoder_target_data[line, t - 1, target_features_dict[token]] = 1.

  print("Saving cache")
  with open(CACHE_FILE, 'wb') as f:
      pickle.dump({
          'pairs'                        : pairs,
          'input_docs'                   : input_docs,
          'target_docs'                  : target_docs,
          'input_features_dict'          : input_features_dict,
          'target_features_dict'         : target_features_dict,
          'reverse_input_features_dict'  : reverse_input_features_dict,
          'reverse_target_features_dict' : reverse_target_features_dict,
          'encoder_input_data'           : encoder_input_data,
          'decoder_input_data'           : decoder_input_data,
          'decoder_target_data'          : decoder_target_data,
          'num_encoder_tokens'           : num_encoder_tokens,
          'num_decoder_tokens'           : num_decoder_tokens,
          'max_encoder_seq_length'       : max_encoder_seq_length,
          'max_decoder_seq_length'       : max_decoder_seq_length,
      }, f)
  print("Cache saved!")



# Model setup
dimensionality = 256
batch_size = 64
epochs = 500
MODEL_FILE = "training_model.h5"

if os.path.exists(MODEL_FILE):
    print("Existing model found, skipping training...")
    training_model = load_model(MODEL_FILE)
else:
  print("Building model: ")
  encoder_inputs = Input(shape=(None, ))
  # https://keras.io/api/layers/core_layers/embedding/
  encoder_embedding = Embedding(num_encoder_tokens, dimensionality)(encoder_inputs)
  encoder_lstm = LSTM(dimensionality, return_state=True, activation='tanh', recurrent_activation='sigmoid', return_sequences=True)
  encoder_outputs, state_h, state_c = encoder_lstm(encoder_embedding)
  encoder_states = [state_h, state_c]

  decoder_inputs = Input(shape=(None,))
  decoder_embedding = Embedding(num_decoder_tokens, dimensionality)(decoder_inputs)
  decoder_lstm = LSTM(dimensionality, return_sequences=True, return_state=True,
                      activation='tanh', recurrent_activation='sigmoid')
  decoder_outputs, _, _ = decoder_lstm(decoder_embedding, initial_state=encoder_states)

  attention_layer = Attention()
  attention_outputs = attention_layer([decoder_outputs, encoder_outputs])

  # https://keras.io/api/layers/merging_layers/concatenate/
  # https://keras.io/api/layers/attention_layers/attention/
  decoder_dense = Dense(num_decoder_tokens, activation='softmax')
  decoder_outputs = decoder_dense(Concatenate(axis=-1)([decoder_outputs,attention_outputs]))

  training_model = Model([encoder_inputs, decoder_inputs], decoder_outputs)
  training_model.compile(optimizer=Adam(learning_rate=.001), loss='categorical_crossentropy', metrics=['accuracy'])

  print("Training model: ")
  training_model.fit([encoder_input_data, decoder_input_data], decoder_target_data,
                    batch_size=batch_size, epochs=epochs, #validation_split=0.2,
                    )
  print("Training completed.")
  training_model.save(MODEL_FILE)

# print("Loading trained model: ")
# training_model = load_model("training_model.h5")
for i, layer in enumerate(training_model.layers):
    print(i, layer.name, type(layer).__name__)

encoder_embedding_loaded = training_model.get_layer(index=2)
decoder_embedding_loaded = training_model.get_layer(index=3)
encoder_lstm_loaded      = training_model.get_layer(index=4)
decoder_lstm_loaded      = training_model.get_layer(index=5)
attention_layer_loaded   = training_model.get_layer(index=6)
decoder_dense_loaded     = training_model.get_layer(index=8)

enc_inp = Input(shape=(None,))
enc_out, enc_h, enc_c = encoder_lstm_loaded(encoder_embedding_loaded(enc_inp))
encoder_model = Model(enc_inp, [enc_h, enc_c, enc_out])

dec_inp = Input(shape=(None,))
eoi = Input(shape=(None, dimensionality))
decoder_state_input_h = Input(shape=(dimensionality,))
decoder_state_input_c = Input(shape=(dimensionality,))
decoder_states_inputs = [decoder_state_input_h, decoder_state_input_c]

dec_emb = decoder_embedding_loaded(dec_inp)
decoder_outputs, state_h, state_c = decoder_lstm_loaded(dec_emb, initial_state=decoder_states_inputs)
decoder_states = [state_h, state_c]

attention_out = Concatenate(axis=-1)([decoder_outputs, attention_layer_loaded([decoder_outputs, eoi])])
decoder_outputs = decoder_dense_loaded(attention_out)

decoder_model = Model([dec_inp, eoi] + decoder_states_inputs, [decoder_outputs] + decoder_states)


def decode_response(test_input):

    h, c, encoder_outputs_dr =encoder_model.predict(test_input, verbose = 0)
    states_value = [h,c]

    target_seq = np.array([[target_features_dict[START_TOKEN]]], dtype='int32')

    decoded_sentence = ''
    while True:
        output_tokens, h, c = decoder_model.predict([target_seq, encoder_outputs_dr] + states_value, verbose = 0)


        sampled_index = np.argmax(output_tokens[0, -1, :])
        sampled_token = reverse_target_features_dict[sampled_index]

        if sampled_token == END_TOKEN:
            break
        if sampled_token != START_TOKEN:
            decoded_sentence += ' ' + sampled_token

        if len(decoded_sentence.split()) > max_decoder_seq_length:
            break

        target_seq = np.array([[sampled_index]], dtype='int32')
        states_value = [h, c]

    return decoded_sentence.strip()

def Phi_response(u_input, history):
  messages = [
    {"role": "system", "content": """
    You are a helpful, friendly, and cheerful dental assistant. Keep your responses brief, polite, and encouraging.
    """}
    ]
  #messages += history
  messages += [{"role": "user", "content": u_input}]
  #reply = pipe(pipe.tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True))
  reply = pipe(
        pipe.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True),
        max_new_tokens=64
    )
  return reply[0]["generated_text"].split("<|assistant|>")[-1].strip()


class ChatBot:
    exit_commands = ("quit", "exit", "bye", "goodbye", "stop")

    def __init__(self):
        self.chat_history = []

    def start_chat(self):
        print("ChatBot ready! Type a message or 'exit' to quit.")
        user_input = input("You: ")
        while not self.should_exit(user_input):
            response = self.generate_response(user_input)
            print("Bot:", response)
            user_input = input("You: ")
        print("Bot: Goodbye!")

    def is_dental_related(self,user_input):
        user_input = " ".join(re.findall(r"\w+",user_input.lower()))
        return user_input in [phrase.lower() for phrase in lines]


    def generate_response(self, user_input):
        if self.is_dental_related(user_input):
            self.chat_history = []
            user_matrix = self.sentence_to_matrix(user_input)
            return decode_response(user_matrix)
        else:
            reply = Phi_response(user_input, self.chat_history)
            self.chat_history.append({"role": "user", "content": user_input})
            self.chat_history.append({"role": "assistant", "content": reply})
            return reply

    def sentence_to_matrix(self, sentence):
        tokens = re.findall(r"[\w']+|[^\s\w]", sentence)
        matrix = np.zeros((1, max_encoder_seq_length), dtype='float32')
        for t, token in enumerate(tokens):
            if token in input_features_dict:
                matrix[0, t] = input_features_dict[token]
        return matrix

    def should_exit(self, reply):
        return any(exit_cmd in reply.lower() for exit_cmd in self.exit_commands)

def please_chat():
    chatbot = ChatBot()
    chatbot.start_chat()

if __name__ == "__main__":
    please_chat()
