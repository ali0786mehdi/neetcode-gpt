from typing import List, Dict


class Solution:

    def greedy_tokenize(self, text: str, vocab: Dict[str, int]) -> List[str]:
        """
        Tokenize text using greedy left-to-right longest match.
        """

        tokens = []
        i = 0
        n = len(text)

        while i < n:

            longest = None

            # Try every possible substring starting at i
            for j in range(i + 1, n + 1):

                candidate = text[i:j]

                if candidate in vocab:
                    longest = candidate

            # Longest match found
            if longest:
                tokens.append(longest)
                i += len(longest)

            # No match -> consume one character
            else:
                tokens.append(text[i])
                i += 1

        return tokens

    def tokenize_numbers(self, numbers: List[int], vocab: Dict[str, int]) -> List[List[str]]:
        """
        Tokenize every number (converted to string).
        """

        result = []

        for number in numbers:
            result.append(self.greedy_tokenize(str(number), vocab))

        return result

    def count_tokens(self, text: str, vocab: Dict[str, int]) -> int:
        """
        Return total number of tokens.
        """

        return len(self.greedy_tokenize(text, vocab))

    def fertility_score(self, text: str, vocab: Dict[str, int]) -> float:
        """
        Fertility = token_count / word_count
        """

        words = text.split()

        if len(words) == 0:
            return 0.0

        token_count = self.count_tokens(text, vocab)

        return round(token_count / len(words), 4)