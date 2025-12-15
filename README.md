Run the scripts in the following order:

scripts.py - data preparation (using the Project Gutenberg dataset and catalog.json)
train_models.py = trains the model for 1850s words
train_model_1950s.py - trains the model for 1950s words, reports cosine similarity for target words
lns.py - uses the Jaccard formula to calculate local neighborhood stability.
