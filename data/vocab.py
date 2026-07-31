from typing import Dict, List, Tuple


class Solution:
    def build_vocab(self, text: str) -> Tuple[Dict[str, int], Dict[int, str]]:
        """
        Build vocabulary mappings.

        Returns:
            stoi : character -> integer
            itos : integer -> character
        """

        # Step 1: Get all unique characters
        unique_chars = sorted(set(text))

        # Step 2: Build character -> integer mapping
        stoi = {}
        for index, ch in enumerate(unique_chars):
            stoi[ch] = index

        # Step 3: Build integer -> character mapping
        itos = {}
        for ch, index in stoi.items():
            itos[index] = ch

        return stoi, itos

    def encode(self, text: str, stoi: Dict[str, int]) -> List[int]:
        """
        Convert text into integer ids.
        """

        encoded = []

        for ch in text:
            encoded.append(stoi[ch])

        return encoded

    def decode(self, ids: List[int], itos: Dict[int, str]) -> str:
        """
        Convert integer ids back into text.
        """

        decoded = []

        for index in ids:
            decoded.append(itos[index])

        return "".join(decoded)