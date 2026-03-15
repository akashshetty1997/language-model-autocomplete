"""
Unit tests for all Part I functions.
Run: python src/test_part1.py
"""
from part1 import *


def run_tests():
    passed = 0
    total = 0

    # --- Q1.1 ---
    total += 1
    x = "\nI have a pen.\nI have an apple. \nAh\nApple pen.\n\n"
    result = split_to_sentences(x)
    expected = ['I have a pen.', 'I have an apple.', 'Ah', 'Apple pen.']
    status = result == expected
    passed += status
    print(f"Q1.1 split_to_sentences:          {'PASSED' if status else 'FAILED'}")

    # --- Q1.2 ---
    total += 1
    result = tokenize_sentences(["Sky is blue.", "Leaves are green.", "Roses are red."])
    expected = [['sky', 'is', 'blue', '.'], ['leaves', 'are', 'green', '.'], ['roses', 'are', 'red', '.']]
    status = result == expected
    passed += status
    print(f"Q1.2 tokenize_sentences:          {'PASSED' if status else 'FAILED'}")

    # --- Q1.3 ---
    total += 1
    result = get_tokenized_data("Sky is blue.\nLeaves are green\nRoses are red.")
    expected = [['sky', 'is', 'blue', '.'], ['leaves', 'are', 'green'], ['roses', 'are', 'red', '.']]
    status = result == expected
    passed += status
    print(f"Q1.3 get_tokenized_data:          {'PASSED' if status else 'FAILED'}")

    # --- Q1.4 ---
    total += 1
    ts = [['sky', 'is', 'blue', '.'], ['leaves', 'are', 'green', '.'], ['roses', 'are', 'red', '.']]
    result = count_words(ts)
    expected = {'sky': 1, 'is': 1, 'blue': 1, '.': 3, 'leaves': 1, 'are': 2, 'green': 1, 'roses': 1, 'red': 1}
    status = result == expected
    passed += status
    print(f"Q1.4 count_words:                 {'PASSED' if status else 'FAILED'}")

    # --- Q1.5 ---
    total += 1
    result = get_words_with_nplus_frequency(ts, 2)
    expected = ['.', 'are']
    status = result == expected
    passed += status
    print(f"Q1.5 get_words_with_nplus_freq:   {'PASSED' if status else 'FAILED'}")

    # --- Q1.6 ---
    total += 1
    result = replace_oov_words_by_unk([["dogs", "run"], ["cats", "sleep"]], ["dogs", "sleep"])
    expected = [['dogs', '<unk>'], ['<unk>', 'sleep']]
    status = result == expected
    passed += status
    print(f"Q1.6 replace_oov_words_by_unk:    {'PASSED' if status else 'FAILED'}")

    # --- Q1.7 ---
    total += 1
    train = [['sky', 'is', 'blue', '.'], ['leaves', 'are', 'green']]
    test = [['roses', 'are', 'red', '.']]
    result = preprocess_data(train, test, 1)
    status = (result[0] == train
              and result[1] == [['<unk>', 'are', '<unk>', '.']]
              and result[2] == ['sky', 'is', 'blue', '.', 'leaves', 'are', 'green'])
    passed += status
    print(f"Q1.7 preprocess_data:             {'PASSED' if status else 'FAILED'}")

    # --- Shared data for Q2-Q4 ---
    sents = [['i', 'like', 'a', 'cat'], ['this', 'dog', 'is', 'like', 'a', 'cat']]
    unique_words = list(set(sents[0] + sents[1]))
    uni = count_n_grams(sents, 1)
    bi = count_n_grams(sents, 2)

    # --- Q2.1 ---
    total += 1
    status = (uni[('<s>',)] == 2 and uni[('like',)] == 2
              and bi[('like', 'a')] == 2 and bi[('<s>', '<s>')] == 2)
    passed += status
    print(f"Q2.1 count_n_grams:               {'PASSED' if status else 'FAILED'}")

    # --- Q2.2 ---
    total += 1
    result = estimate_probability("cat", "a", uni, bi, len(unique_words), k=1)
    status = abs(result - 0.3333333333333333) < 1e-10
    passed += status
    print(f"Q2.2 estimate_probability:        {'PASSED' if status else 'FAILED'}")

    # --- Q3 ---
    total += 1
    p1 = calculate_perplexity(sents[0], uni, bi, len(unique_words), k=1.0)
    p2 = calculate_perplexity(['i', 'like', 'a', 'dog'], uni, bi, len(unique_words), k=1.0)
    status = abs(p1 - 2.8039657955522013) < 1e-6 and abs(p2 - 3.965406456500188) < 1e-6
    passed += status
    print(f"Q3   calculate_perplexity:        {'PASSED' if status else 'FAILED'}")

    # --- Q4 ---
    total += 1
    r1 = suggest_a_word(["i", "like"], uni, bi, unique_words, k=1.0)
    r2 = suggest_a_word(["i", "like"], uni, bi, unique_words, k=1.0, start_with="c")
    status = (r1[0] == 'a' and abs(r1[1] - 0.2727272727272727) < 1e-10
              and r2[0] == 'cat' and abs(r2[1] - 0.09090909090909091) < 1e-10)
    passed += status
    print(f"Q4   suggest_a_word:              {'PASSED' if status else 'FAILED'}")

    # --- Summary ---
    print(f"\n{'=' * 40}")
    print(f"Results: {passed}/{total} passed")
    print(f"{'=' * 40}")


if __name__ == "__main__":
    run_tests()