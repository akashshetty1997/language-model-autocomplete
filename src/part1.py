import random
import os
import numpy as np
import pandas as pd
import nltk

# Download tokenizer data if not already present
nltk.download('punkt_tab', quiet=True)

# Resolve data path relative to project root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "en_US.twitter.txt")


# PART I: Language Models - Auto-Complete System


# Q1.1 - Split data into sentences
# Function: split_to_sentences()
def split_to_sentences(data):
    """
    Split data by linebreak "\n"

    Args:
        data: str

    Returns:
        A list of sentences
    """
    sentences = data.split("\n")
    sentences = [s.strip() for s in sentences if s.strip()]
    return sentences


# Q1.2 - Tokenize sentences
# Function: tokenize_sentences()
def tokenize_sentences(sentences):
    """
    Tokenize sentences into tokens (words)

    Args:
        sentences: List of strings

    Returns:
        List of lists of tokens
    """
    tokenized_sentences = []
    for sentence in sentences:
        sentence = sentence.lower()
        tokenized = nltk.word_tokenize(sentence)
        tokenized_sentences.append(tokenized)
    return tokenized_sentences


# Q1.3 - Get tokenized data (combines Q1.1 + Q1.2)
# Function: get_tokenized_data()
def get_tokenized_data(data):
    """
    Make a list of tokenized sentences

    Args:
        data: String

    Returns:
        List of lists of tokens
    """
    sentences = split_to_sentences(data)
    tokenized_sentences = tokenize_sentences(sentences)
    return tokenized_sentences


# Q1.4 - Count word frequencies
# Function: count_words()
def count_words(tokenized_sentences):
    """
    Count the number of word appearence in the tokenized sentences

    Args:
        tokenized_sentences: List of lists of strings

    Returns:
        dict that maps word (str) to the frequency (int)
    """
    word_counts = {}
    for sentence in tokenized_sentences:
        for token in sentence:
            if token not in word_counts:
                word_counts[token] = 0
            word_counts[token] += 1
    return word_counts


# Q1.5 - Filter words by minimum frequency
# Function: get_words_with_nplus_frequency()
def get_words_with_nplus_frequency(tokenized_sentences, minimum_freq):
    """
    Find the words that appear N times or more

    Args:
        tokenized_sentences: List of lists of sentences
        minimum_freq: Minimum frequency, i.e. N

    Returns:
        List of words that appear N times or more
    """
    filtered_words = []
    word_counts = count_words(tokenized_sentences)
    for word, count in word_counts.items():
        if count >= minimum_freq:
            filtered_words.append(word)
    return filtered_words


# Q1.6 - Replace OOV words with <unk>
# Function: replace_oov_words_by_unk()
def replace_oov_words_by_unk(tokenized_sentences, vocabulary, unknown_marker="<unk>"):
    """
    Replace words not in the given vocabulary by unknown marker

    Args:
        tokenized_sentences: List of lists of strings
        vocabulary: List of strings that we will use
        unknown_marker: A string representing unknown (out-of-vocabulary) words

    Returns:
        List of lists of strings, with words not in the vocabulary replaced
    """
    vocabulary = set(vocabulary)
    replaced_tokenized_sentences = []
    for sentence in tokenized_sentences:
        replaced_sentence = []
        for token in sentence:
            if token in vocabulary:
                replaced_sentence.append(token)
            else:
                replaced_sentence.append(unknown_marker)
        replaced_tokenized_sentences.append(replaced_sentence)
    return replaced_tokenized_sentences


# Q1.7 - Full preprocessing pipeline
# Function: preprocess_data()
def preprocess_data(train_data, test_data, minimum_freq):
    """
    Preprocess data, i.e.,
        - Find tokens that appear at least N times in the training data.
        - Replace tokens that appear less than N times by "<unk>" both for
          training and test data.

    Args:
        train_data, test_data: List of lists of strings.
        minimum_freq: Minimum frequency.

    Returns:
        Tuple of (train_data_replaced, test_data_replaced, vocabulary)
    """
    vocabulary = get_words_with_nplus_frequency(train_data, minimum_freq)
    train_data_replaced = replace_oov_words_by_unk(train_data, vocabulary)
    test_data_replaced = replace_oov_words_by_unk(test_data, vocabulary)
    return train_data_replaced, test_data_replaced, vocabulary


# Q2.1 - Count N-grams
# Function: count_n_grams()
def count_n_grams(data, n):
    """
    Count all n-grams in the data

    Args:
        data: List of lists of words
        n: number of words in a sequence

    Returns:
        A dictionary that maps a tuple of n-words to its frequency
    """
    n_grams = {}
    for sentence in data:
        sentence = ["<s>"] * n + sentence + ["<e>"]
        sentence = tuple(sentence)
        for i in range(len(sentence) - n + 1):
            n_gram = sentence[i:i+n]
            if n_gram not in n_grams:
                n_grams[n_gram] = 0
            n_grams[n_gram] += 1
    return n_grams


# Q2.2 - Estimate probability with k-smoothing
# Function: estimate_probability()
def estimate_probability(word, previous_n_gram, n_gram_counts,
                         n_plus1_gram_counts, vocabulary_size, k=1.0):
    """
    Estimate the probabilities of a next word using the n-gram counts
    with k-smoothing

    Args:
        word: next word
        previous_n_gram: A sequence of words of length n
        n_gram_counts: Dictionary of counts of n-grams
        n_plus1_gram_counts: Dictionary of counts of (n+1)-grams
        vocabulary_size: number of words in the vocabulary
        k: positive constant, smoothing parameter

    Returns:
        A probability
    """
    previous_n_gram = tuple(previous_n_gram)

    # Denominator: count of previous n-gram
    previous_n_gram_count = n_gram_counts.get(previous_n_gram, 0)

    # Numerator: count of (previous n-gram + word)
    n_plus1_gram = previous_n_gram + (word,)
    n_plus1_gram_count = n_plus1_gram_counts.get(n_plus1_gram, 0)

    # k-smoothing formula: (C(n+1_gram) + k) / (C(n_gram) + k * |V|)
    probability = (n_plus1_gram_count + k) / (previous_n_gram_count + k * vocabulary_size)

    return probability


# Q2.3 - Estimate probabilities for all words in vocabulary
# Function: estimate_probabilities() [provided, not graded]
def estimate_probabilities(previous_n_gram, n_gram_counts,
                           n_plus1_gram_counts, vocabulary, k=1.0):
    """
    Estimate the probabilities of next words using the n-gram counts
    with k-smoothing
    """
    previous_n_gram = tuple(previous_n_gram)
    vocabulary = vocabulary + ["<e>", "<unk>"]
    vocabulary_size = len(vocabulary)

    probabilities = {}
    for word in vocabulary:
        probability = estimate_probability(word, previous_n_gram,
                                           n_gram_counts, n_plus1_gram_counts,
                                           vocabulary_size, k=k)
        probabilities[word] = probability
    return probabilities


# Q3 - Calculate perplexity
# Function: calculate_perplexity()
def calculate_perplexity(sentence, n_gram_counts, n_plus1_gram_counts,
                         vocabulary_size, k=1.0):
    """
    Calculate perplexity for a list of sentences

    Args:
        sentence: List of strings
        n_gram_counts: Dictionary of counts of n-grams
        n_plus1_gram_counts: Dictionary of counts of (n+1)-grams
        vocabulary_size: number of unique words in the vocabulary
        k: Positive smoothing constant

    Returns:
        Perplexity score
    """
    n = len(list(n_gram_counts.keys())[0])
    sentence = ["<s>"] * n + sentence + ["<e>"]
    sentence = tuple(sentence)
    N = len(sentence)
    p = 1.0

    for i in range(N - n):
        n_gram = sentence[i:i+n]
        word = sentence[i+n]
        probability = estimate_probability(word, n_gram,
                                           n_gram_counts, n_plus1_gram_counts,
                                           vocabulary_size, k=k)
        p *= probability

    perplexity = (1 / p) ** (1 / N)
    return perplexity



# Q4 - Auto-complete: Suggest next word
# Function: suggest_a_word()

def suggest_a_word(previous_tokens, n_gram_counts, n_plus1_gram_counts,
                   vocabulary, k=1.0, start_with=None):
    """
    Get suggestion for the next word

    Args:
        previous_tokens: The sentence you input where each token is a word.
        n_gram_counts: Dictionary of counts of n-grams
        n_plus1_gram_counts: Dictionary of counts of (n+1)-grams
        vocabulary: List of words
        k: positive constant, smoothing parameter
        start_with: If not None, specifies the first few letters of the next word

    Returns:
        A tuple of (most likely next word, corresponding probability)
    """
    n = len(list(n_gram_counts.keys())[0])
    previous_n_gram = previous_tokens[-n:]

    probabilities = estimate_probabilities(previous_n_gram,
                                           n_gram_counts, n_plus1_gram_counts,
                                           vocabulary, k=k)
    suggestion = None
    max_prob = 0

    for word, prob in probabilities.items():
        if start_with is not None:
            if not word.startswith(start_with):
                continue
        if prob > max_prob:
            suggestion = word
            max_prob = prob

    return suggestion, max_prob



# Q4 - Get suggestions from multiple n-gram models [provided]
# Function: get_suggestions()

def get_suggestions(previous_tokens, n_gram_counts_list, vocabulary,
                    k=1.0, start_with=None):
    """Loop over various n-gram models to get multiple suggestions."""
    model_counts = len(n_gram_counts_list)
    suggestions = []
    for i in range(model_counts - 1):
        n_gram_counts = n_gram_counts_list[i]
        n_plus1_gram_counts = n_gram_counts_list[i + 1]
        suggestion = suggest_a_word(previous_tokens, n_gram_counts,
                                    n_plus1_gram_counts, vocabulary,
                                    k=k, start_with=start_with)
        suggestions.append(suggestion)
    return suggestions



# Helper: Count and Probability Matrices [provided]

def make_count_matrix(n_plus1_gram_counts, vocabulary):
    vocabulary = vocabulary + ["<e>", "<unk>"]
    n_grams = []
    for n_plus1_gram in n_plus1_gram_counts.keys():
        n_gram = n_plus1_gram[0:-1]
        n_grams.append(n_gram)
    n_grams = list(set(n_grams))

    row_index = {n_gram: i for i, n_gram in enumerate(n_grams)}
    col_index = {word: j for j, word in enumerate(vocabulary)}

    nrow = len(n_grams)
    ncol = len(vocabulary)
    count_matrix = np.zeros((nrow, ncol))
    for n_plus1_gram, count in n_plus1_gram_counts.items():
        n_gram = n_plus1_gram[0:-1]
        word = n_plus1_gram[-1]
        if word not in vocabulary:
            continue
        i = row_index[n_gram]
        j = col_index[word]
        count_matrix[i, j] = count

    count_matrix = pd.DataFrame(count_matrix, index=n_grams, columns=vocabulary)
    return count_matrix


def make_probability_matrix(n_plus1_gram_counts, unique_words, k):
    count_matrix = make_count_matrix(n_plus1_gram_counts, unique_words)
    count_matrix += k
    prob_matrix = count_matrix.div(count_matrix.sum(axis=1), axis=0)
    return prob_matrix


# MAIN: Run the full pipeline


if __name__ == "__main__":

    # --- Load data ---
    with open(DATA_PATH, "r") as f:
        data = f.read()
    print(f"Data type: {type(data)}")
    print(f"Number of letters: {len(data)}")

    # --- Tokenize ---
    tokenized_data = get_tokenized_data(data)
    random.seed(87)
    random.shuffle(tokenized_data)

    train_size = int(len(tokenized_data) * 0.8)
    train_data = tokenized_data[0:train_size]
    test_data = tokenized_data[train_size:]
    print(f"{len(tokenized_data)} data are split into {len(train_data)} train and {len(test_data)} test set")

    # --- Preprocess ---
    minimum_freq = 2
    train_data_processed, test_data_processed, vocabulary = preprocess_data(
        train_data, test_data, minimum_freq)
    print(f"First preprocessed training sample: {train_data_processed[0]}")
    print(f"First preprocessed test sample: {test_data_processed[0]}")
    print(f"Size of vocabulary: {len(vocabulary)}")

    # --- Build n-gram models (unigram through 5-gram) ---
    n_gram_counts_list = []
    for n in range(1, 6):
        print(f"Computing n-gram counts with n = {n} ...")
        n_model_counts = count_n_grams(train_data_processed, n)
        n_gram_counts_list.append(n_model_counts)

    # --- Perplexity evaluation ---
    unigram_counts = n_gram_counts_list[0]
    bigram_counts = n_gram_counts_list[1]
    print(f"\nPerplexity on first test sample: "
          f"{calculate_perplexity(test_data_processed[0], unigram_counts, bigram_counts, len(vocabulary), k=1.0)}")

    # --- Auto-complete suggestions ---
    test_cases = [
        ["i", "am", "to"],
        ["i", "want", "to", "go"],
        ["hey", "how", "are"],
        ["hey", "how", "are", "you"],
    ]
    for tokens in test_cases:
        print(f"\nInput: {tokens}")
        print(f"Suggestions: {get_suggestions(tokens, n_gram_counts_list, vocabulary, k=1.0)}")

    # --- With prefix filter ---
    print(f"\nWith start_with='d':")
    print(get_suggestions(["hey", "how", "are", "you"],
                          n_gram_counts_list, vocabulary, k=1.0, start_with="d"))