
"chunked sentence-embedding of long reviews"
import numpy as np

ENCODER_NAME = "sentence-transformers/all-MiniLM-L6-v2"
WORDS_PER_CHUNK = 150
MAX_SEQ_LENGTH = 256


def embed_reviews(encoder, texts, words_per_chunk=WORDS_PER_CHUNK):
    """Split each review into ~words_per_chunk-word chunks, encode each chunk,
    and mean-pool the chunk vectors into one vector per review."""
    out = []
    for t in texts:
        words = str(t).split()
        chunks = [" ".join(words[i:i + words_per_chunk])
                  for i in range(0, max(len(words), 1), words_per_chunk)]
        vecs = encoder.encode(chunks, normalize_embeddings=True, show_progress_bar=False)
        out.append(vecs.mean(axis=0))
    return np.vstack(out)
