import json
import os
from collections import defaultdict
from gensim.models import Word2Vec
import gensim.downloader as api
import numpy as np

MODEL_PATH = "word2vec_1850s.model"

# Load catalog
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
    """Load all text files for a given decade"""
    texts = []
    decade_end = decade_start + 10

    for book_id, book in data['books'].items():
        year = get_book_year(book)

        if year and decade_start <= year < decade_end:
            file_path = get_book_path(book_id)
            if os.path.exists(file_path):
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        text = f.read()
                        texts.append(text)
                except Exception as e:
                    print(f"Error reading {book_id}: {e}")

    return texts


def preprocess_texts(texts):
    """Convert texts to sentences for Word2Vec"""
    from gensim.utils import simple_preprocess

    sentences = []
    for text in texts:
        # Split into sentences (simple approach)
        for sentence in text.split('.'):
            # Tokenize: lowercase, remove punctuation, min length 2
            tokens = simple_preprocess(sentence, min_len=2)
            if len(tokens) > 3:  # Skip very short sentences
                sentences.append(tokens)

    return sentences


# Your pejorative word list
target_words = {
    'disability': ['lame', 'crippled', 'handicapped', 'disabled'],
    'mental': ['idiot', 'moron', 'insane', 'mad'],
}

if os.path.exists(MODEL_PATH):
    print("\nModel already trained — loading existing 1850s model...")
    model_1850 = Word2Vec.load(MODEL_PATH)
else:
    print("Loading 1850s texts...")
    texts_1850 = load_decade_texts(1850)
    print(f"Loaded {len(texts_1850)} books from 1850s")

    print("\nPreprocessing 1850s texts...")
    sentences_1850 = preprocess_texts(texts_1850)
    print(f"Extracted {len(sentences_1850):,} sentences")

    print("\nTraining Word2Vec model for 1850s...")
    model_1850 = Word2Vec(
        sentences=sentences_1850,
        vector_size=300,  # Embedding dimension
        window=5,  # Context window size
        min_count=5,  # Ignore words that appear < 5 times
        workers=4,  # Parallel processing
        sg=1,  # Skip-gram (vs CBOW)
        epochs=5
    )

    print("Saving model...")
    model_1850.save('word2vec_1850s.model')

print("\n" + "=" * 50)
print("Analyzing target words in 1850s:")
print("=" * 50)

for category, words in target_words.items():
    print(f"\n{category.upper()}:")
    for word in words:
        if word in model_1850.wv:
            similar = model_1850.wv.most_similar(word, topn=5)
            print(f"\n  '{word}' is similar to:")
            for sim_word, score in similar:
                print(f"    - {sim_word}: {score:.3f}")
        else:
            print(f"  '{word}' not found in corpus (too rare)")

print("\n\nNow repeat for 1950s...")