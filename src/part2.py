"""
Part II: Kneser-Ney Smoothing
Computes raw bigram and Kneser-Ney smoothed probabilities
for candidate words {store, monitor} given context "computer".
"""


# Q(a) - Raw bigram probability
def raw_bigram_probability(word, context, bigram_counts, unigram_counts):
    """
    Compute raw bigram probability P(word | context) = C(context, word) / C(context)

    Args:
        word: target word (w_i)
        context: preceding word (w_{i-1})
        bigram_counts: dict of dict, bigram_counts[w_{i-1}][w_i] = count
        unigram_counts: dict, unigram_counts[word] = count

    Returns:
        Raw bigram probability
    """
    numerator = bigram_counts.get(context, {}).get(word, 0)
    denominator = unigram_counts.get(context, 0)

    if denominator == 0:
        return 0.0

    return numerator / denominator


# Q(b)(c) - Kneser-Ney smoothed bigram probability
def kneser_ney_probability(word, context, bigram_counts, unigram_counts,
                           vocabulary, d=0.5):
    """
    Compute Kneser-Ney smoothed bigram probability.

    Args:
        word: target word (w_i)
        context: preceding word (w_{i-1})
        bigram_counts: dict of dict, bigram_counts[w_{i-1}][w_i] = count
        unigram_counts: dict, unigram_counts[word] = count
        vocabulary: list of all words
        d: discount term

    Returns:
        Tuple of (final_probability, discounted_term, lambda_val, p_continuation)
    """
    bigram_count = bigram_counts.get(context, {}).get(word, 0)
    context_count = unigram_counts.get(context, 0)
    discounted_term = max(bigram_count - d, 0) / context_count

    context_total = sum(bigram_counts.get(context, {}).values())
    num_unique_followers = sum(1 for w in vocabulary
                               if bigram_counts.get(context, {}).get(w, 0) > 0)
    lambda_val = (d / context_total) * num_unique_followers

    num_predecessors_word = sum(1 for v in vocabulary
                                if bigram_counts.get(v, {}).get(word, 0) > 0)
    total_predecessors = sum(
        sum(1 for v in vocabulary if bigram_counts.get(v, {}).get(w, 0) > 0)
        for w in vocabulary
    )
    p_continuation = num_predecessors_word / total_predecessors

    probability = discounted_term + lambda_val * p_continuation

    return probability, discounted_term, lambda_val, p_continuation


# MAIN

if __name__ == "__main__":

    vocabulary = ["computer", "keyboard", "monitor", "store"]

    bigram_counts = {
        "computer": {"computer": 0, "keyboard": 2, "monitor": 4, "store": 4},
        "keyboard": {"computer": 1, "keyboard": 0, "monitor": 0, "store": 1},
        "monitor":  {"computer": 0, "keyboard": 1, "monitor": 1, "store": 1},
        "store":    {"computer": 2, "keyboard": 0, "monitor": 0, "store": 0},
    }

    unigram_counts = {
        "computer": 10,
        "keyboard": 3,
        "monitor": 6,
        "store": 5,
    }

    candidates = ["store", "monitor"]
    context = "computer"

    # Q(a) Raw bigram probabilities
    print("Q(a) Raw Bigram Probabilities")
    for word in candidates:
        prob = raw_bigram_probability(word, context, bigram_counts, unigram_counts)
        print(f"  P({word} | {context}) = {prob:.4f}")

    # Q(b) Kneser-Ney with d = 0.5
    print("\nQ(b) Kneser-Ney (d = 0.5)")
    for word in candidates:
        prob, disc, lam, p_cont = kneser_ney_probability(
            word, context, bigram_counts, unigram_counts, vocabulary, d=0.5)
        print(f"  P_KN({word} | {context}) = {prob:.4f}")

    # Q(c) Kneser-Ney with d = 0.1
    print("\nQ(c) Kneser-Ney (d = 0.1)")
    for word in candidates:
        prob, disc, lam, p_cont = kneser_ney_probability(
            word, context, bigram_counts, unigram_counts, vocabulary, d=0.1)
        print(f"  P_KN({word} | {context}) = {prob:.4f}")