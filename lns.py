import json
import os
from gensim.models import Word2Vec

# Local Neighborhood Stability
def get_neighbors(model, word, k=20):
    try:
        return [w for w, _ in model.wv.most_similar(word, topn=k)]
    except KeyError:
        return []

def neighborhood_stability(neigh1, neigh2):
    set1, set2 = set(neigh1), set(neigh2)
    if not set1 and not set2:
        return 0.0
    return len(set1 & set2) / len(set1 | set2)

def local_neighborhood_stability(word, model_1850, model_1950, k=20):
    n1850 = get_neighbors(model_1850, word, k)
    n1950 = get_neighbors(model_1950, word, k)
    return neighborhood_stability(n1850, n1950)

target_words = ["lame", "crippled", "handicapped", "disabled",
                "idiot", "moron", "insane", "mad"]

model_1850 = Word2Vec.load("word2vec_1850s.model")
model_1950 = Word2Vec.load("word2vec_1950s.model")

for w in target_words:
    score = local_neighborhood_stability(w, model_1850, model_1950, k=20)
    print(f"{w}: {score:.3f}")
