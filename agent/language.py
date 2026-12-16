"""Sentence encoders for the task-conditional agent: f(u, c), the vector its Q-network receives with the state.

Both encoders are a bag of words over the vocabulary V, followed by the one-hot condition 1_c:
    BagOfWords(vocab, conditions)                 f(u, c) = [x_u ; 1_c]            (task-conditional-scratch)
    BagOfWords(vocab, conditions, word_vectors)   f(u, c) = [E x_u / |u| ; 1_c]    (task-conditional-glove)
x_u is the multi-hot vector of the words of u, which carries no word order, as utterances do not either.
Without word vectors the encoder is fixed and the embedding is learned: the Q-network's first linear layer W maps
x_u to W x_u = sum_{w in u} W[:, w], a sum of learned word embeddings (the columns of W). With word vectors, the
columns of E are frozen pretrained ones and the network learns on top of them. The two encoders differ only in
that matrix, the identity or E: any gap between the two agents comes from the pretrained vectors.
E is centred on its mean over V, which removes the component all these frequent, concrete words share (it would
otherwise dominate the first layer's pre-activations). Each utterance has one word per property, so this is also
the mean over all k^m utterances: it does not depend on the training tasks.

The word vectors are GloVe 6B (Wikipedia + Gigaword), extracted once for every word of shapes.PROPERTIES:
    python -m agent.language --glove ~/.cache/glove/glove.6B.zip
glove.6B.zip: https://nlp.stanford.edu/data/glove.6B.zip, also at https://huggingface.co/stanfordnlp/glove.
"""
import argparse
import zipfile
from pathlib import Path

import numpy as np

GLOVE_PATH = Path(__file__).parent / "data" / "glove.6B.300d.npz"


class BagOfWords:
    def __init__(self, vocab, conditions, word_vectors=None):
        """vocab: the words V; conditions: the condition names; word_vectors: word -> vector, as load_word_vectors
        returns it, or None for the multi-hot x_u itself."""
        self.index = {w: i for i, w in enumerate(vocab)}
        self.conditions = {c: i for i, c in enumerate(conditions)}
        self.E = None
        if word_vectors is not None:
            missing = [w for w in vocab if w not in word_vectors]
            if missing:
                raise KeyError(f"no word vector for {missing}")
            E = np.stack([word_vectors[w] for w in vocab], axis=1).astype(np.float32)  # d x |V|
            self.E = E - E.mean(axis=1, keepdims=True)
        self.dim = (len(vocab) if self.E is None else len(self.E)) + len(conditions)

    def __call__(self, utterance, condition) -> np.ndarray:
        """f(u, c) for the words of `utterance` (in any order) and the condition name `condition`."""
        words = sorted(self.index[w] for w in utterance)  # sorted: the same floating-point sum in any word order
        if self.E is None:
            x = np.zeros(len(self.index), np.float32)
            x[words] = 1
        else:
            x = self.E[:, words].mean(axis=1)  # = E x_u / |u|
        c = np.zeros(len(self.conditions), np.float32)
        c[self.conditions[condition]] = 1
        return np.concatenate([x, c])


def load_word_vectors(path=GLOVE_PATH) -> dict:
    """word -> vector, from a file written by this module's main."""
    with np.load(path) as data:
        return dict(zip(data["words"].tolist(), data["vectors"]))


def extract_word_vectors(glove_zip, words, dim=300) -> dict:
    """word -> vector for each of `words` found in glove.6B.<dim>d.txt, read from inside glove.6B.zip."""
    wanted, vectors = set(words), {}
    with zipfile.ZipFile(glove_zip) as z, z.open(f"glove.6B.{dim}d.txt") as f:
        for line in f:
            word, values = line.decode("utf-8").split(" ", 1)
            if word in wanted:
                vectors[word] = np.array(values.split(), np.float32)
                if len(vectors) == len(wanted):
                    break
    return vectors


if __name__ == "__main__":
    from shapes.shapes import PROPERTIES

    ap = argparse.ArgumentParser(description="Extract the GloVe 6B vectors of every Shapes word into agent/data.")
    ap.add_argument("--glove", required=True, help="path to glove.6B.zip")
    ap.add_argument("--dim", type=int, default=300, choices=[50, 100, 200, 300])
    args = ap.parse_args()
    words = [w for ws in PROPERTIES.values() for w in ws]
    vectors = extract_word_vectors(args.glove, words, args.dim)
    missing = [w for w in words if w not in vectors]
    if missing:
        raise SystemExit(f"not in GloVe 6B: {missing}")
    out = GLOVE_PATH.with_name(f"glove.6B.{args.dim}d.npz")
    out.parent.mkdir(exist_ok=True)
    np.savez(out, words=np.array(words), vectors=np.stack([vectors[w] for w in words]))
    print(f"{len(words)} words x {args.dim} -> {out}")
