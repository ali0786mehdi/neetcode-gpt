# Character-level GPT in PyTorch

I built the model and training exercises while working through the [NeetCode ML course](https://neetcode.io). The model predicts the next character from a fixed context using causal self-attention. The small CPU experiment below trains all its parameters and saves a checkpoint that can be fine-tuned on a second text.

## Run a training and fine-tuning example

From the repository root, run these commands in a fresh Python environment. The two synthetic texts share a vocabulary and have different next-character patterns.

```bash
python -m pip install -r requirements.txt
python -c "from pathlib import Path; Path('base.txt').write_text('abcabc ' * 200); Path('adapt.txt').write_text('acbacb ' * 200)"
python experiment.py base.txt base.pt --steps 60
python experiment.py adapt.txt adapted.pt --from-checkpoint base.pt --steps 40 --lr 0.001
```

Each run reports next-token cross-entropy on the final 20% of its input before and after optimization. It scores up to 128 held-out windows. Use the same adaptation text and split when comparing a fresh model with a fine-tuned checkpoint. These repeating texts are a wiring check. For a language-quality evaluation, use separate held-out documents.

A CPU smoke run using the commands above and PyTorch 2.15.0 scored 34 held-out windows per corpus.

| Run | Before training | After training |
| --- | ---: | ---: |
| Base text, fresh weights | 1.6569 | 0.1078 |
| Adaptation text, base checkpoint | 4.9380 | 0.3257 |

Supply UTF-8 text for your own experiment. The initial training split establishes the character vocabulary. The validation and adaptation texts must use characters from that vocabulary.

## Code map

- [GPT](model/gpt.py) contains the embeddings, causal attention blocks, and vocabulary projection. The course-facing forward pass rounds its output. Training uses full-precision logits.
- [Training loop](train.py) uses AdamW and next-token cross-entropy. [Experiment runner](experiment.py) handles chronological splitting, evaluation, and checkpoints.
- [Generation](generate.py) contains the course sampling exercise. [Data utilities](data/) and [foundations](foundations/) contain the supporting exercises.
