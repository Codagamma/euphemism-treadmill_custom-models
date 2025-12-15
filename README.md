Run the scripts in the following order:

1. scripts.py - data preparation (using the Project Gutenberg dataset and catalog.json)
2. train_models.py = trains the model for 1850s words
3. train_model_1950s.py - trains the model for 1950s words, reports cosine similarity for target words
4. lns.py - uses the Jaccard formula to calculate local neighborhood stability.

