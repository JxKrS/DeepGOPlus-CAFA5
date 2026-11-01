"""Output layer that scores GO terms with fixed (or trainable) term embeddings.

Replaces the independent output layer of DeepGOPlus:

    original :  Dense(n_terms, activation='sigmoid')(features)
                score_t = sigmoid( w_t . features + b_t )        one free weight vector w_t per term

    this     :  LabelEmbeddingOutput(embeddings)(features)
                p       = W^T features                           protein vector, dim d (e.g. 200)
                score_t = sigmoid( p . e_t + b_t )               e_t = embedding of GO term t

Only W (in_dim x d) and the biases b are learned when the embeddings are frozen
(the default); the term embeddings e_t come from the GO structure (Anc2vec) or are
random numbers (control experiment).

The embedding matrix is stored as a non-trainable weight, so model.save()/load_model()
restore it without a separate file.  Import this module before load_model() so the
layer class is registered.
"""
import numpy as np
import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package='thesis')
class LabelEmbeddingOutput(tf.keras.layers.Layer):
    def __init__(self, n_terms, dim, embeddings=None, trainable_embeddings=False,
                 bias_init=None, **kwargs):
        super().__init__(**kwargs)
        self.n_terms = int(n_terms)
        self.dim = int(dim)
        self.trainable_embeddings = bool(trainable_embeddings)
        if embeddings is not None:
            embeddings = np.asarray(embeddings, dtype=np.float32)
            if embeddings.shape != (self.n_terms, self.dim):
                raise ValueError('embeddings must have shape (%d, %d), got %s'
                                 % (self.n_terms, self.dim, embeddings.shape))
        self._init_emb = embeddings
        # optional starting value of the biases (default: zeros, as in the Keras Dense layer).
        # Only used when the layer is first built; saved weights replace it when a model is loaded.
        if bias_init is not None:
            bias_init = np.asarray(bias_init, dtype=np.float32)
            if bias_init.shape != (self.n_terms,):
                raise ValueError('bias_init must have shape (%d,), got %s'
                                 % (self.n_terms, bias_init.shape))
        self._bias_init = bias_init

    def build(self, input_shape):
        in_dim = int(input_shape[-1])
        self.proj = self.add_weight(
            name='proj_kernel', shape=(in_dim, self.dim), initializer='glorot_uniform')
        bias_init = self._bias_init
        self.bias = self.add_weight(
            name='bias', shape=(self.n_terms,),
            initializer=((lambda shape, dtype=None: tf.constant(bias_init, dtype=dtype or tf.float32))
                         if bias_init is not None else 'zeros'))
        init_emb = self._init_emb
        initializer = ((lambda shape, dtype=None: tf.constant(init_emb, dtype=dtype or tf.float32))
                       if init_emb is not None else 'zeros')
        self.term_emb = self.add_weight(
            name='term_embeddings', shape=(self.n_terms, self.dim),
            initializer=initializer, trainable=self.trainable_embeddings)
        super().build(input_shape)

    def call(self, x):
        p = tf.matmul(x, self.proj)                                   # (batch, dim)
        logits = tf.matmul(p, self.term_emb, transpose_b=True) + self.bias
        return tf.sigmoid(logits)

    def get_config(self):
        cfg = super().get_config()
        cfg.update(n_terms=self.n_terms, dim=self.dim,
                   trainable_embeddings=self.trainable_embeddings)
        return cfg


def load_label_embeddings(npz_file, terms, normalize=False):
    """Load an aligned embedding file and verify it matches the model's term order.

    normalize=True rescales every row to unit Euclidean length, so that different embeddings
    (Anc2vec, text, random ...) reach the output layer on the same scale.
    """
    z = np.load(npz_file, allow_pickle=False)
    saved = [str(t) for t in z['terms']]
    terms = [str(t) for t in terms]
    if saved != terms:
        raise ValueError('%s was built for a different term list/order than terms.pkl. '
                         'Re-run: python anc2vec_embed.py align' % npz_file)
    emb = z['emb'].astype(np.float32)
    if normalize:
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        emb = emb / np.maximum(norms, 1e-9)
    return emb


def prior_logits(annotation_lists, terms, eps=1e-6):
    """logit(frequency of each term among the given proteins), used as the starting bias.

    annotation_lists: one iterable of GO IDs per TRAINING protein (never validation/test).
    """
    index = {str(t): i for i, t in enumerate(terms)}
    counts = np.zeros(len(index), dtype=np.float64)
    n = 0
    for annots in annotation_lists:
        n += 1
        for t in set(annots):
            j = index.get(t)
            if j is not None:
                counts[j] += 1
    p = np.clip(counts / max(n, 1), eps, 1 - eps)
    return np.log(p / (1 - p)).astype(np.float32)
