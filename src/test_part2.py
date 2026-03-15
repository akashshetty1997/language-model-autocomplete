"""
Unit tests for Part II Kneser-Ney functions.
Run: python src/test_part2.py
"""
from part2 import raw_bigram_probability, kneser_ney_probability


def run_tests():
    passed = 0
    total = 0

    vocabulary = ["computer", "keyboard", "monitor", "store"]

    bigram_counts = {
        "computer": {"computer": 0, "keyboard": 2, "monitor": 4, "store": 4},
        "keyboard": {"computer": 1, "keyboard": 0, "monitor": 0, "store": 1},
        "monitor":  {"computer": 0, "keyboard": 1, "monitor": 1, "store": 1},
        "store":    {"computer": 2, "keyboard": 0, "monitor": 0, "store": 0},
    }

    unigram_counts = {"computer": 10, "keyboard": 3, "monitor": 6, "store": 5}
    context = "computer"

    # --- Q(a) Raw bigram ---
    total += 1
    p_store = raw_bigram_probability("store", context, bigram_counts, unigram_counts)
    p_monitor = raw_bigram_probability("monitor", context, bigram_counts, unigram_counts)
    status = abs(p_store - 0.4) < 1e-10 and abs(p_monitor - 0.4) < 1e-10
    passed += status
    print(f"Q(a) raw bigram: P(store|comp)={p_store:.4f}, P(monitor|comp)={p_monitor:.4f}"
          f"  {'PASS' if status else 'FAIL'}")

    # --- Q(b) KN with d=0.5 ---
    total += 1
    kn_store, _, _, _ = kneser_ney_probability("store", context, bigram_counts,
                                                unigram_counts, vocabulary, d=0.5)
    kn_monitor, _, _, _ = kneser_ney_probability("monitor", context, bigram_counts,
                                                  unigram_counts, vocabulary, d=0.5)
    status = abs(kn_store - 0.4000) < 1e-4 and abs(kn_monitor - 0.3833) < 1e-4
    passed += status
    print(f"Q(b) KN d=0.5:   P(store|comp)={kn_store:.4f}, P(monitor|comp)={kn_monitor:.4f}"
          f"  {'PASS' if status else 'FAIL'}")

    # --- Q(c) KN with d=0.1 ---
    total += 1
    kn_store, _, _, _ = kneser_ney_probability("store", context, bigram_counts,
                                                unigram_counts, vocabulary, d=0.1)
    kn_monitor, _, _, _ = kneser_ney_probability("monitor", context, bigram_counts,
                                                  unigram_counts, vocabulary, d=0.1)
    status = abs(kn_store - 0.4000) < 1e-4 and abs(kn_monitor - 0.3967) < 1e-4
    passed += status
    print(f"Q(c) KN d=0.1:   P(store|comp)={kn_store:.4f}, P(monitor|comp)={kn_monitor:.4f}"
          f"  {'PASS' if status else 'FAIL'}")

    # --- Verify store > monitor in both KN cases ---
    total += 1
    kn_store_b, _, _, _ = kneser_ney_probability("store", context, bigram_counts,
                                                  unigram_counts, vocabulary, d=0.5)
    kn_monitor_b, _, _, _ = kneser_ney_probability("monitor", context, bigram_counts,
                                                    unigram_counts, vocabulary, d=0.5)
    kn_store_c, _, _, _ = kneser_ney_probability("store", context, bigram_counts,
                                                  unigram_counts, vocabulary, d=0.1)
    kn_monitor_c, _, _, _ = kneser_ney_probability("monitor", context, bigram_counts,
                                                    unigram_counts, vocabulary, d=0.1)
    status = kn_store_b > kn_monitor_b and kn_store_c > kn_monitor_c
    passed += status
    print(f"Q(b)(c) store > monitor in both:  {'PASS' if status else 'FAIL'}")

    # --- Summary ---
    print(f"\n{'=' * 40}")
    print(f"Results: {passed}/{total} passed")
    print(f"{'=' * 40}")


if __name__ == "__main__":
    run_tests()