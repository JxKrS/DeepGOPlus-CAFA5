#!/usr/bin/env python
"""Unified clean-room DeepGOPlus 1D-CNN training and prediction harness.

Clean-room remediations (CRIT-02, HIGH-01, MED-01, LOW-01, LOW-02):
  * Loads persisted sequence-deduplicated splits (`data/train_part.pkl` & `data/valid_data.pkl`)
    directly and asserts 0 shared protein IDs and 0 shared exact sequences.
  * Standardized controlled Stage 2 training regime defaults:
      --fp16 (default True), --batch-size 64, --lr 3e-4, --patience 4, --seed 1,
      seeded per-epoch DFGenerator(..., shuffle=True), and --mask-roots (default True).
  * Supports matched zero-bias Dense, Dense+Prior, 4 Subspace models, 4 SemLap models,
    and Shuffled Anc2Vec SemLap control via `--tag` and `--label-emb-file`.
"""

import logging
import math
import os

import click as ck
import numpy as np
import pandas as pd
import scipy.sparse as sp
import tensorflow as tf
from sklearn.metrics import roc_curve, auc
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, CSVLogger
from tensorflow.keras.layers import (
    Input, Dense, Conv1D, Flatten, Concatenate, MaxPooling1D
)
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import Sequence

from aminoacids import AAINDEX, MAXLEN
from label_emb_head import (
    LabelEmbeddingOutput, SemanticLaplacianOutput,
    load_label_embeddings, prior_logits, adaptive_class_weights
)
from prepare_valid import split_by_sequence_groups
from utils import Ontology, FUNC_DICT

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
tf.config.set_soft_device_placement(True)


@ck.command()
@ck.option('--go-file', '-gf', default='data/go.obo', help='Gene Ontology file in OBO format')
@ck.option('--train-part-file', default='data/train_part.pkl',
           help='Persisted sequence-deduplicated 90% training split DataFrame')
@ck.option('--valid-data-file', default='data/valid_data.pkl',
           help='Persisted sequence-deduplicated 10% validation split DataFrame')
@ck.option('--train-data-file', '-trdf', default=None,
           help='Optional legacy unsplit pool (only used if --allow-inline-split is passed)')
@ck.option('--allow-inline-split', is_flag=True, default=False,
           help='Allow sequence-grouped inline split of --train-data-file when persisted splits are absent')
@ck.option('--test-data-file', '-tsdf', default='data/test_data.pkl',
           help='Held-out test DataFrame')
@ck.option('--terms-file', '-tf', default='data/terms.pkl',
           help='Target GO vocabulary (filtered strictly on 90% train_part.pkl)')
@ck.option('--model-file', '-mf', default='data/model.h5', help='Output/input Keras HDF5 checkpoint')
@ck.option('--out-file', '-o', default='data/predictions.pkl', help='Output test predictions pickle')
@ck.option('--valid-out-file', default=None,
           help='Optional output path to also save validation predictions from the best checkpoint')
@ck.option('--split', '-s', default=0.9, type=float, help='Train fraction if inline split is requested')
@ck.option('--batch-size', '-bs', default=64, type=int, help='Controlled Stage 2 batch size (default: 64)')
@ck.option('--lr', default=3e-4, type=float, help='Controlled Stage 2 Adam learning rate (default: 3e-4)')
@ck.option('--epochs', '-e', default=12, type=int, help='Maximum training epochs')
@ck.option('--load', '-ld', is_flag=True, help='Load pretrained checkpoint for inference only')
@ck.option('--logger-file', '-lf', default='data/training.csv', help='Training history CSV path')
@ck.option('--threshold', '-th', default=0.5, type=float)
@ck.option('--device', '-d', default='gpu:0', help='TensorFlow device (soft-placed to CPU if no GPU)')
@ck.option('--params-index', '-pi', default=-1, type=int)
@ck.option('--head', type=ck.Choice(['dense', 'anc2vec', 'random', 'text', 'cooc']), default='dense')
@ck.option('--label-emb-file', default=None,
           help='Aligned embedding .npz file (default: data/label_emb_<head>.npz)')
@ck.option('--trainable-embeddings', is_flag=True, default=False)
@ck.option('--seed', default=1, type=int, help='Controlled global & shuffle random seed (default: 1)')
@ck.option('--normalize-embeddings', is_flag=True, default=False,
           help='Rescale every term embedding to unit length (required for Subspace heads)')
@ck.option('--bias-init', type=ck.Choice(['zeros', 'prior']), default='zeros',
           help='Starting output bias: zeros or 90%-train prior logits')
@ck.option('--head-mode', type=ck.Choice(['laplacian', 'subspace']), default='laplacian')
@ck.option('--lap-lambda', default=50.0, type=float,
           help='Semantic Graph Laplacian penalty weight lambda_lap')
@ck.option('--lap-topk', default=16, type=int, help='kNN graph degree K (default: 16)')
@ck.option('--gamma', default=0.85, type=float,
           help='Frequency-adaptive smoothness exponent gamma (default: 0.85)')
@ck.option('--patience', default=4, type=int, help='Controlled EarlyStopping patience (default: 4)')
@ck.option('--fp16/--no-fp16', default=True,
           help='Use mixed_float16 compute with float32 output head (default: True for Stage 2)')
@ck.option('--mask-roots/--no-mask-roots', default=True,
           help='Mask the 3 GO roots from incoming kNN edges in SemanticLaplacianOutput (default: True)')
@ck.option('--tag', default=None,
           help='Optional explicit variant tag overriding auto-generated model/predictions/log suffix')
def main(go_file, train_part_file, valid_data_file, train_data_file, allow_inline_split,
         test_data_file, terms_file, model_file, out_file, valid_out_file, split,
         batch_size, lr, epochs, load, logger_file, threshold, device, params_index,
         head, label_emb_file, trainable_embeddings, seed, normalize_embeddings,
         bias_init, head_mode, lap_lambda, lap_topk, gamma, patience, fp16, mask_roots, tag):
    if seed >= 0:
        tf.keras.utils.set_random_seed(seed)
    if fp16:
        tf.keras.mixed_precision.set_global_policy('mixed_float16')
    else:
        tf.keras.mixed_precision.set_global_policy('float32')

    params = default_params(lr=lr)
    if params_index != -1:
        pi = params_index
        kernels = [33, 65, 129, 257, 513]
        dense_depths = [0, 1, 2]
        nb_filters = [32, 64, 128, 256, 512]
        params['max_kernel'] = kernels[pi % 5]
        pi //= 5
        params['dense_depth'] = dense_depths[pi % 3]
        pi //= 3
        params['nb_filters'] = nb_filters[pi % 5]
        out_file = f'data/predictions_{params_index}.pkl'
        logger_file = f'data/training_{params_index}.csv'
        model_file = f'data/model_{params_index}.h5'

    _ = Ontology(go_file, with_rels=True, include_regulates=False)
    terms_df = pd.read_pickle(terms_file)
    terms = terms_df['terms'].values.flatten()

    train_df, valid_df = load_data(
        train_part_file=train_part_file,
        valid_data_file=valid_data_file,
        train_data_file=train_data_file,
        split=split,
        allow_inline_split=allow_inline_split,
    )

    if not load:
        add_head_params(params, head, label_emb_file, terms, train_df,
                        trainable_embeddings, normalize_embeddings, bias_init,
                        head_mode=head_mode, lap_lambda=lap_lambda, lap_topk=lap_topk,
                        gamma=gamma)
        if mask_roots and head != 'dense' and head_mode == 'laplacian':
            root_ids = set(FUNC_DICT.values())
            params['lap_mask_cols'] = [i for i, t in enumerate(terms) if str(t) in root_ids]
            logging.info('Masking GO roots in semantic kNN graph, columns %s', params['lap_mask_cols'])

    if tag or head != 'dense' or bias_init != 'zeros':
        resolved_tag = tag or head_tag(head, trainable_embeddings, normalize_embeddings, bias_init,
                                       head_mode=head_mode, lap_lambda=lap_lambda)
        if model_file == 'data/model.h5':
            model_file = 'data/model_%s.h5' % resolved_tag
        if out_file == 'data/predictions.pkl':
            out_file = 'data/predictions_%s.pkl' % resolved_tag
        if logger_file == 'data/training.csv':
            logger_file = 'data/training_%s.csv' % resolved_tag
        logging.info('Files: model=%s predictions=%s log=%s', model_file, out_file, logger_file)

    for p in [model_file, out_file, logger_file, valid_out_file]:
        if p:
            os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)

    test_df = pd.read_pickle(test_data_file)
    assert not (set(train_df['proteins']) & set(test_df['proteins'])), 'Train/test ID overlap!'
    assert not (set(valid_df['proteins']) & set(test_df['proteins'])), 'Valid/test ID overlap!'
    assert not (set(train_df['sequences']) & set(test_df['sequences'])), 'Train/test sequence overlap!'
    assert not (set(valid_df['sequences']) & set(test_df['sequences'])), 'Valid/test sequence overlap!'

    terms_dict = {v: i for i, v in enumerate(terms)}
    nb_classes = len(terms)
    with tf.device('/' + device):
        test_steps = int(math.ceil(len(test_df) / batch_size))
        test_generator = DFGenerator(test_df, terms_dict, nb_classes, batch_size, shuffle=False)
        if load:
            logging.info('Loading pretrained model from %s (inference mode)', model_file)
            model = load_model(model_file, compile=False)
            model.compile(optimizer=Adam(learning_rate=lr), loss=params['loss'], jit_compile=False)
        else:
            logging.info('Creating clean-room model (fp16=%s, bs=%d, lr=%.2e, patience=%d, seed=%d, mask_roots=%s)',
                         fp16, batch_size, lr, patience, seed, mask_roots)
            model = create_model(nb_classes, params)
            logging.info('Training data size: %d | Validation data size: %d', len(train_df), len(valid_df))
            checkpointer = ModelCheckpoint(
                filepath=model_file, monitor='val_loss', verbose=1, save_best_only=True)
            earlystopper = EarlyStopping(monitor='val_loss', patience=patience, verbose=1)
            logger = CSVLogger(logger_file)

            valid_steps = int(math.ceil(len(valid_df) / batch_size))
            train_steps = int(math.ceil(len(train_df) / batch_size))
            train_generator = DFGenerator(
                train_df, terms_dict, nb_classes, batch_size, shuffle=True, seed=seed if seed >= 0 else 1)
            valid_generator = DFGenerator(
                valid_df, terms_dict, nb_classes, batch_size, shuffle=False)

            model.fit(
                train_generator,
                steps_per_epoch=train_steps,
                epochs=epochs,
                validation_data=valid_generator,
                validation_steps=valid_steps,
                callbacks=[logger, checkpointer, earlystopper],
                verbose=2)
            logging.info('Reloading best checkpoint from %s', model_file)
            model = load_model(model_file, compile=False)
            model.compile(optimizer=Adam(learning_rate=lr), loss=params['loss'], jit_compile=False)

        if valid_out_file:
            valid_steps = int(math.ceil(len(valid_df) / batch_size))
            valid_gen = DFGenerator(valid_df, terms_dict, nb_classes, batch_size, shuffle=False)
            val_loss = model.evaluate(valid_gen, steps=valid_steps, verbose=0)
            valid_gen.reset()
            val_preds = model.predict(valid_gen, steps=valid_steps, verbose=0)
            val_out_df = valid_df.reset_index(drop=True).copy()
            val_out_df['preds'] = list(val_preds.astype(np.float32))
            val_out_df.to_pickle(valid_out_file)
            logging.info('Saved validation predictions (val_loss=%.5f) to %s', val_loss, valid_out_file)

        logging.info('Evaluating model on test set (%d proteins)', len(test_df))
        loss = model.evaluate(test_generator, steps=test_steps, verbose=0)
        logging.info('Test loss %.6f', loss)
        test_generator.reset()
        preds = model.predict(test_generator, steps=test_steps, verbose=0).astype(np.float32)

    test_labels = np.zeros((len(test_df), nb_classes), dtype=np.int32)
    for i, row in enumerate(test_df.itertuples()):
        for go_id in row.prop_annotations:
            if go_id in terms_dict:
                test_labels[i, terms_dict[go_id]] = 1
    if test_labels.sum() > 0 and test_labels.sum() < test_labels.size:
        roc_auc = compute_roc(test_labels, preds)
        logging.info('Micro ROC AUC: %.4f', roc_auc)
    out_df = test_df.reset_index(drop=True).copy()
    out_df['labels'] = list(test_labels)
    out_df['preds'] = list(preds)
    out_df.to_pickle(out_file)
    logging.info('Saved test predictions to %s', out_file)


def default_params(lr=3e-4):
    return {
        'max_kernel': 129,
        'initializer': 'glorot_normal',
        'dense_depth': 0,
        'nb_filters': 512,
        'lr': float(lr),
        'optimizer': Adam(learning_rate=float(lr)),
        'loss': 'binary_crossentropy',
    }


def head_tag(head, trainable, normalize, bias_init, head_mode='subspace', lap_lambda=50.0):
    if head == 'dense':
        return 'dense' + ('_prior' if bias_init == 'prior' else '')
    if head_mode == 'laplacian':
        return '%s_lap%d%s' % (head, int(round(lap_lambda)),
                               '_prior' if bias_init == 'prior' else '')
    return (head + ('_norm' if normalize else '') + ('_prior' if bias_init == 'prior' else '')
            + ('_trainable' if trainable else ''))


def add_head_params(params, head, label_emb_file, terms, train_df,
                    trainable, normalize, bias_init,
                    head_mode='laplacian', lap_lambda=50.0, lap_topk=16, gamma=0.85):
    params['head_mode'] = head_mode
    params['lap_lambda'] = float(lap_lambda)
    params['lap_topk'] = int(lap_topk)
    params['gamma'] = float(gamma)
    if bias_init == 'prior':
        params['bias_init'] = prior_logits(train_df['prop_annotations'].values, terms)
    if head == 'dense':
        if normalize or trainable or label_emb_file:
            raise ck.UsageError('--normalize-embeddings, --trainable-embeddings and '
                                '--label-emb-file only apply to embedding heads')
        return params
    emb_file = label_emb_file or 'data/label_emb_%s.npz' % head
    params['label_emb'] = load_label_embeddings(emb_file, terms, normalize=normalize)
    params['trainable_embeddings'] = trainable
    if head_mode == 'laplacian':
        params['class_weights'] = adaptive_class_weights(
            train_df['prop_annotations'].values, terms, power=gamma)
    logging.info('Output head: %s mode=%s emb=%s shape=%s trainable=%s norm=%s '
                 'bias=%s lap_lambda=%.1f topk=%d gamma=%.2f',
                 head, head_mode, emb_file, params['label_emb'].shape, trainable,
                 normalize, bias_init, lap_lambda, lap_topk, gamma)
    return params


def compute_roc(labels, preds):
    fpr, tpr, _ = roc_curve(labels.flatten(), preds.flatten())
    return auc(fpr, tpr)


def build_cnn_backbone(params):
    inp_hot = Input(shape=(MAXLEN, 21), dtype=np.float32)
    kernels = range(8, params['max_kernel'], 8)
    nets = []
    for i, k in enumerate(kernels):
        conv = Conv1D(
            filters=params['nb_filters'],
            kernel_size=k,
            padding='valid',
            name='conv_' + str(i),
            kernel_initializer=params['initializer'])(inp_hot)
        pool = MaxPooling1D(pool_size=MAXLEN - k + 1, name='pool_' + str(i))(conv)
        flat = Flatten(name='flat_' + str(i))(pool)
        nets.append(flat)
    net = Concatenate(axis=1, name='backbone_features')(nets)
    return inp_hot, net


def create_model(nb_classes, params):
    inp_hot, net = build_cnn_backbone(params)
    for i in range(params['dense_depth']):
        net = Dense(nb_classes, activation='relu', name='dense_' + str(i))(net)
    if params.get('label_emb') is not None:
        emb = params['label_emb']
        if params.get('head_mode', 'subspace') == 'laplacian':
            net = SemanticLaplacianOutput(
                nb_classes,
                embeddings=emb,
                class_weights=params.get('class_weights'),
                bias_init=params.get('bias_init'),
                topk=params.get('lap_topk', 16),
                lap_lambda=params.get('lap_lambda', 50.0),
                mask_cols=params.get('lap_mask_cols'),
                dtype='float32',
                name='dense_out')(net)
        else:
            net = LabelEmbeddingOutput(
                nb_classes, emb.shape[1], embeddings=emb,
                trainable_embeddings=params.get('trainable_embeddings', False),
                bias_init=params.get('bias_init'),
                dtype='float32',
                name='dense_out')(net)
    else:
        b_init = (tf.keras.initializers.Constant(params['bias_init'].tolist())
                  if params.get('bias_init') is not None else 'zeros')
        net = Dense(nb_classes, activation='sigmoid', bias_initializer=b_init,
                    dtype='float32', name='dense_out')(net)
    model = Model(inputs=inp_hot, outputs=net)
    model.compile(
        optimizer=Adam(learning_rate=params.get('lr', 3e-4)),
        loss=params['loss'],
        jit_compile=False)
    return model


def load_data(train_part_file='data/train_part.pkl', valid_data_file='data/valid_data.pkl',
              train_data_file=None, split=0.9, allow_inline_split=False):
    """Load canonical sequence-deduplicated train/validation splits directly (CRIT-02 fix)."""
    if train_part_file and valid_data_file and os.path.isfile(train_part_file) and os.path.isfile(valid_data_file):
        train_df = pd.read_pickle(train_part_file).reset_index(drop=True)
        valid_df = pd.read_pickle(valid_data_file).reset_index(drop=True)
    elif allow_inline_split and train_data_file and os.path.isfile(train_data_file):
        logging.warning('Persisted splits not found; performing sequence-grouped inline split of %s',
                        train_data_file)
        df = pd.read_pickle(train_data_file)
        train_df, valid_df = split_by_sequence_groups(df, split=split, seed=0)
    else:
        raise FileNotFoundError(
            f'Canonical persisted split files not found ({train_part_file}, {valid_data_file}). '
            'Run `python prepare_valid.py` first so training and validation never drift.'
        )

    assert not (set(train_df['proteins']) & set(valid_df['proteins'])), (
        'CRITICAL LEAKAGE: train_part and valid_data share protein IDs!'
    )
    assert not (set(train_df['sequences']) & set(valid_df['sequences'])), (
        'CRITICAL LEAKAGE: train_part and valid_data share exact amino acid sequences!'
    )
    return train_df, valid_df


_AA_LUT = np.zeros(256, dtype=np.uint8)
for _ch, _idx in AAINDEX.items():
    _AA_LUT[ord(_ch)] = _idx
_ONEHOT_EYE = np.eye(21, dtype=np.float32)


class DFGenerator(Sequence):

    def __init__(self, df, terms_dict, nb_classes, batch_size, shuffle=False, seed=1):
        self.start = 0
        self.size = len(df)
        self.batch_size = batch_size
        self.nb_classes = nb_classes
        self.terms_dict = terms_dict
        self.shuffle = shuffle
        self.rng = np.random.RandomState(seed) if seed is not None else np.random

        seqs = df['sequences'].values
        annots = df['prop_annotations'].values
        X_u8 = np.zeros((self.size, MAXLEN), dtype=np.uint8)
        rows, cols = [], []
        for i in range(self.size):
            b = np.frombuffer(seqs[i][:MAXLEN].encode('ascii', 'ignore'), dtype=np.uint8)
            X_u8[i, :len(b)] = _AA_LUT[b]
            for t_id in annots[i]:
                j = terms_dict.get(t_id)
                if j is not None:
                    rows.append(i)
                    cols.append(j)
        self.X_u8 = X_u8
        self.Y_csr = sp.csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, cols)),
            shape=(self.size, nb_classes))
        self.indices = np.arange(self.size)
        if self.shuffle:
            self.rng.shuffle(self.indices)

    def on_epoch_end(self):
        if self.shuffle:
            self.rng.shuffle(self.indices)

    def __len__(self):
        return int(math.ceil(self.size / float(self.batch_size)))

    def __getitem__(self, idx):
        b = self.indices[idx * self.batch_size: min(self.size, (idx + 1) * self.batch_size)]
        data_onehot = _ONEHOT_EYE[self.X_u8[b]]
        labels = self.Y_csr[b].toarray()
        return (data_onehot, labels)

    def __next__(self):
        return self.next()

    def reset(self):
        self.start = 0

    def next(self):
        if self.start < self.size:
            b = self.indices[self.start: min(self.size, self.start + self.batch_size)]
            data_onehot = _ONEHOT_EYE[self.X_u8[b]]
            labels = self.Y_csr[b].toarray()
            self.start += self.batch_size
            return (data_onehot, labels)
        else:
            self.reset()
            return self.next()


if __name__ == '__main__':
    main()
