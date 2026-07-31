from typing import List
from collections import defaultdict


class Solution:
    def get_merges(self, corpus: str, num_merges: int) -> List[List[str]]:
        # Step 1: Split corpus into individual characters
        tokens = list(corpus)

        merges = []

        # Perform BPE merge operations
        for _ in range(num_merges):

            # Count frequencies of adjacent token pairs
            pair_freq = defaultdict(int)

            for i in range(len(tokens) - 1):
                pair = (tokens[i], tokens[i + 1])
                pair_freq[pair] += 1

            # If no pairs remain, stop early
            if not pair_freq:
                break

            # Find the most frequent pair
            # Tie-breaking: lexicographically smallest pair
            best_pair = min(
                pair_freq.keys(),
                key=lambda p: (-pair_freq[p], p)
            )

            # Record this merge
            merges.append([best_pair[0], best_pair[1]])

            # Merge all non-overlapping occurrences (left to right)
            new_tokens = []
            i = 0

            while i < len(tokens):
                if (
                    i < len(tokens) - 1
                    and tokens[i] == best_pair[0]
                    and tokens[i + 1] == best_pair[1]
                ):
                    # Merge the pair into a single token
                    new_tokens.append(best_pair[0] + best_pair[1])
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1

            tokens = new_tokens

        return merges