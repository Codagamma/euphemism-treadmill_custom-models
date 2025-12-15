import json
import os
from gensim.models import Word2Vec
from gensim.utils import simple_preprocess
from gensim.models.callbacks import CallbackAny2Vec
from tqdm import tqdm

MODEL_PATH = "word2vec_1950s.model"

with open('catalog.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

def get_book_year(book):
    if 'year first' in book:
        return book['year first']
    elif 'year approx' in book:
        return book['year approx']
    elif 'year edition' in book:
        return book['year edition']
    return None

def get_book_path(book_id, base_path='text-clean/text-clean'):
    book_id_str = str(book_id)
    first_digit = book_id_str[0]
    return os.path.join(base_path, first_digit, f"{book_id_str}.txt")

def load_decade_texts(decade_start):
    texts = []
    decade_end = decade_start + 10
    for book_id, book in data['books'].items():
        year = get_book_year(book)
        if year and decade_start <= year < decade_end:
            path = get_book_path(book_id)
            if os.path.exists(path):
                try:
                    with open(path, 'r', encoding='utf-8') as f:
                        texts.append(f.read())
                except:
                    pass
    return texts

def preprocess_texts(texts):
    sentences = []
    for text in texts:
        for sent in text.split('.'):
            tokens = simple_preprocess(sent, min_len=2)
            if len(tokens) > 3:
                sentences.append(tokens)
    return sentences

class TQDMProgress(CallbackAny2Vec):
    def __init__(self, total_epochs):
        self.pbar = tqdm(total=total_epochs, desc="Training")
        self.epoch = 0
    def on_epoch_end(self, model):
        self.pbar.update(1)
        self.epoch += 1
        if self.epoch == self.pbar.total:
            self.pbar.close()

if os.path.exists(MODEL_PATH):
    print("\nModel already trained — loading existing 1850s model...")
    model_1950 = Word2Vec.load(MODEL_PATH)
else:
    print("Loading 1950s texts...")
    texts_1950 = load_decade_texts(1950)
    print(f"Loaded {len(texts_1950)} books")

    print("\nPreprocessing 1950s texts...")
    sentences_1950 = preprocess_texts(texts_1950)
    print(f"Extracted {len(sentences_1950):,} sentences")

    epochs = 5
    progress = TQDMProgress(epochs)

    print("\nTraining Word2Vec model...\n")
    model_1950 = Word2Vec(
        sentences=sentences_1950,
        vector_size=300,
        window=5,
        min_count=5,
        workers=4,
        sg=1,
        epochs=epochs,
        callbacks=[progress]
    )

    model_1950.save('word2vec_1950s.model')
    print("\nSaved word2vec_1950s.model")

print("\n" + "=" * 50)
print("Analyzing target words in 1950s:")
print("=" * 50)

# Your pejorative word list
target_words = {
    'disability': ['lame', 'crippled', 'handicapped', 'disabled'],
    'mental': ['idiot', 'moron', 'insane', 'mad'],
}

# Raw Cosine Similarity, Bad with Noise
for category, words in target_words.items():
    print(f"\n{category.upper()}:")
    for word in words:
        if word in model_1950.wv:
            similar = model_1950.wv.most_similar(word, topn=5)
            print(f"\n  '{word}' is similar to:")
            for sim_word, score in similar:
                print(f"    - {sim_word}: {score:.3f}")
        else:
            print(f"  '{word}' not found in corpus (too rare)")