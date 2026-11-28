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
import scipy.sparse as sp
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
        x = tf.cast(x, tf.float32)                                    # safe under mixed_float16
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


def adaptive_class_weights(annotation_lists, terms, power=0.85):
    """Inverse-frequency weights normalized to mean 1.0 so rare GO terms receive
    stronger semantic neighbor sharing while frequent terms fit data freely.
    """
    index = {str(t): i for i, t in enumerate(terms)}
    counts = np.zeros(len(index), dtype=np.float64)
    for annots in annotation_lists:
        for t in set(annots):
            j = index.get(t)
            if j is not None:
                counts[j] += 1.0
    med = float(np.median(counts)) + 5.0
    w = (med / (counts + med)) ** power
    w = w / np.mean(w)
    return w.astype(np.float32)


def build_semantic_knn(embeddings, topk=16, mask_cols=None):
    """Build row-normalized top-k positive cosine similarity SparseTensor from centered embeddings.

    mask_cols (optional): column indices that can never be selected as a neighbor (e.g. GO roots).
    Default None keeps the original behavior exactly.
    """
    E = embeddings.astype(np.float32)
    E_c = E - E.mean(axis=0, keepdims=True)
    E_cn = E_c / np.maximum(np.linalg.norm(E_c, axis=1, keepdims=True), 1e-9)
    sim = E_cn @ E_cn.T
    np.fill_diagonal(sim, -1.0)
    if mask_cols is not None and len(mask_cols) > 0:
        sim[:, list(mask_cols)] = -np.inf
    k = min(int(topk), E.shape[0] - 1)
    idx = np.argpartition(-sim, k, axis=1)[:, :k]
    rows = np.repeat(np.arange(E.shape[0]), k)
    cols = idx.ravel()
    vals = np.maximum(sim[rows, cols], 0.0)
    S = sp.csr_matrix((vals, (rows, cols)), shape=sim.shape)
    rs = np.asarray(S.sum(axis=1)).ravel()
    rs[rs == 0] = 1.0
    S = sp.diags(1.0 / rs) @ S
    coo = S.tocoo()
    indices = np.vstack([coo.row, coo.col]).T
    return tf.sparse.reorder(
        tf.sparse.SparseTensor(indices, coo.data.astype(np.float32), coo.shape)
    )


@tf.keras.utils.register_keras_serializable(package='thesis')
class SemanticLaplacianOutput(tf.keras.layers.Layer):
    """Full-rank DeepGOPlus classifier head with frequency-adaptive semantic Graph Laplacian prior.

    Instead of truncating W into a low-rank embedding subspace (W = P @ E^T), keeps a full-rank
    weight matrix W (n_terms, d_in) and adds a training-time semantic smoothness penalty:

        L_lap = lap_lambda * mean_{i} ( class_w[i] * || W[i] - (S_k(E) @ W)[i] ||^2 )

    where S_k(E) is the row-normalized top-k cosine neighbor graph of centered embeddings E, and
    class_w[i] emphasizes rare/specific GO terms. During validation/inference (training=False),
    only standard dense matmul + sigmoid is executed (zero overhead, val_loss == pure BCE).
    """

    def __init__(self, n_terms, embeddings=None, class_weights=None, bias_init=None,
                 topk=16, lap_lambda=40.0, mask_cols=None, **kwargs):
        super().__init__(**kwargs)
        self.n_terms = int(n_terms)
        self.topk = int(topk)
        self.lap_lambda = float(lap_lambda)
        self._embeddings = embeddings
        self._class_weights = class_weights
        self._bias_init = bias_init
        self.S_sp = (build_semantic_knn(embeddings, topk=self.topk, mask_cols=mask_cols)
                     if embeddings is not None else None)
        if class_weights is not None:
            cw = np.asarray(class_weights, dtype=np.float32).reshape(self.n_terms, 1)
            self.cw = tf.constant(cw, dtype=tf.float32)
        else:
            self.cw = tf.ones((self.n_terms, 1), dtype=tf.float32)

    def build(self, input_shape):
        in_dim = int(input_shape[-1])
        self.W = self.add_weight(
            name='W',
            shape=(self.n_terms, in_dim),
            initializer='glorot_uniform',
            dtype=tf.float32,
            trainable=True,
        )
        b_init = (tf.keras.initializers.Constant(self._bias_init)
                  if self._bias_init is not None else 'zeros')
        self.b = self.add_weight(
            name='b',
            shape=(self.n_terms,),
            initializer=b_init,
            dtype=tf.float32,
            trainable=True,
        )

    def call(self, x, training=None):
        x32 = tf.cast(x, tf.float32)
        if training and self.S_sp is not None and self.lap_lambda > 0.0:
            W_smooth = tf.sparse.sparse_dense_matmul(self.S_sp, self.W)
            lap_loss = self.lap_lambda * tf.reduce_mean(self.cw * tf.square(self.W - W_smooth))
            self.add_loss(lap_loss)
        logits = tf.matmul(x32, self.W, transpose_b=True) + self.b
        return tf.sigmoid(logits)

    def get_config(self):
        cfg = super().get_config()
        cfg.update(n_terms=self.n_terms, topk=self.topk, lap_lambda=self.lap_lambda)
        return cfg
