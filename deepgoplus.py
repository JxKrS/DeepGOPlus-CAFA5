#!/usr/bin/env python

import click as ck
import numpy as np
import pandas as pd
import scipy.sparse as sp
import tensorflow as tf
import logging
import math

from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import (
    Input, Dense, Embedding, Conv1D, Flatten, Concatenate,
    MaxPooling1D, Dropout, RepeatVector, Layer
)
from tensorflow.keras.utils import Sequence
from tensorflow.keras import backend as K
from tensorflow.keras.optimizers import Adam, RMSprop
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, CSVLogger
from sklearn.metrics import roc_curve, auc, matthews_corrcoef

from utils import Ontology, FUNC_DICT
from aminoacids import to_ngrams, to_onehot, AAINDEX, MAXLEN
from label_emb_head import (
    LabelEmbeddingOutput, SemanticLaplacianOutput,
    load_label_embeddings, prior_logits, adaptive_class_weights
)

logging.basicConfig(level=logging.INFO)



# config = tf.ConfigProto(allow_soft_placement=True) not required if 
tf.config.set_soft_device_placement(True)


# config.gpu_options.allow_growth = True
# session = tf.Session(config=config)
# K.set_session(session)

@ck.command()
@ck.option(
    '--go-file', '-gf', default='data/go.obo',
    help='Gene Ontology file in OBO Format')
@ck.option(
    '--train-data-file', '-trdf', default='data/train_data.pkl',
    help='Data file with sequences and complete set of annotations')
@ck.option(
    '--test-data-file', '-tsdf', default='data/test_data.pkl',
    help='Data file with sequences and complete set of annotations')
@ck.option(
    '--terms-file', '-tf', default='data/terms.pkl',
    help='Data file with sequences and complete set of annotations')
@ck.option(
    '--model-file', '-mf', default='data/model.h5',
    help='DeepGOPlus model')
@ck.option(
    '--out-file', '-o', default='data/predictions.pkl',
    help='Result file with predictions for test set')
@ck.option(
    '--split', '-s', default=0.9,
    help='train/valid split')
@ck.option(
    '--batch-size', '-bs', default=32,
    help='Batch size')
@ck.option(
    '--epochs', '-e', default=12,
    help='Training epochs')
@ck.option(
    '--load', '-ld', is_flag=True, help='Load Model?')
@ck.option(
    '--logger-file', '-lf', default='data/training.csv',
    help='Batch size')
@ck.option(
    '--threshold', '-th', default=0.5,
    help='Prediction threshold')
@ck.option(
    '--device', '-d', default='gpu:0',
    help='Prediction threshold')
@ck.option(
    '--params-index', '-pi', default=-1,
    help='Definition mapping file')
@ck.option(
    '--head', type=ck.Choice(['dense', 'anc2vec', 'random', 'text', 'cooc']), default='dense',
    help='Output layer: dense = original independent sigmoid layer; anc2vec / random = '
         'fixed GO-term embeddings (random is the control)')
@ck.option(
    '--label-emb-file', default=None,
    help='Aligned embedding file (default data/label_emb_<head>.npz)')
@ck.option(
    '--trainable-embeddings', is_flag=True,
    help='Let the term embeddings be fine-tuned (default: frozen)')
@ck.option(
    '--seed', default=-1,
    help='Global random seed (-1 = unseeded, as in the baseline run)')
@ck.option(
    '--normalize-embeddings', is_flag=True,
    help='Rescale every term embedding to unit length (embedding heads only)')
@ck.option(
    '--bias-init', type=ck.Choice(['zeros', 'prior']), default='zeros',
    help='Starting output bias: zeros (default) or logit of each term\'s training frequency')
@ck.option(
    '--head-mode', type=ck.Choice(['laplacian', 'subspace']), default='laplacian',
    help='How GO term embeddings are integrated: laplacian = full-rank SemanticLaplacianOutput '
         '(default, fixes low-rank bottleneck); subspace = legacy LabelEmbeddingOutput')
@ck.option(
    '--lap-lambda', default=50.0, type=float,
    help='Semantic Graph Laplacian regularization strength (head-mode=laplacian)')
@ck.option(
    '--lap-topk', default=16, type=int,
    help='Number of top cosine neighbors per term in SemanticLaplacianOutput')
@ck.option(
    '--patience', default=4, type=int,
    help='EarlyStopping patience on val_loss')
@ck.option(
    '--fp16', is_flag=True,
    help='Use mixed_float16 Tensor Core compute with float32 output head')
@ck.option(
    '--mask-roots', is_flag=True,
    help='Laplacian head only: the 3 GO roots can never be neighbors in the semantic kNN graph')
def main(go_file, train_data_file, test_data_file, terms_file, model_file,
         out_file, split, batch_size, epochs, load, logger_file, threshold,
         device, params_index, head, label_emb_file, trainable_embeddings, seed,
         normalize_embeddings, bias_init, head_mode, lap_lambda, lap_topk,
         patience, fp16, mask_roots):
    if seed >= 0:
        tf.keras.utils.set_random_seed(seed)
    if fp16:
        tf.keras.mixed_precision.set_global_policy('mixed_float16')
    params = default_params()
    # SLURM JOB ARRAY INDEX
    pi = params_index
    if params_index != -1:
        kernels = [33, 65, 129, 257, 513]
        dense_depths = [0, 1, 2]
        nb_filters = [32, 64, 128, 256, 512]
        params['max_kernel'] = kernels[pi % 5]
        pi //= 5
        params['dense_depth'] = dense_depths[pi % 3]
        pi //= 3
        params['nb_filters'] = nb_filters[pi % 5]
        pi //= 5
        out_file = f'data/predictions_{params_index}.pkl'
        logger_file = f'data/training_{params_index}.csv'
        model_file = f'data/model_{params_index}.h5'
    # print('Params:', params)
    
    go = Ontology(go_file, with_rels=True)
    terms_df = pd.read_pickle(terms_file)
    terms = terms_df['terms'].values.flatten()

    train_df, valid_df = load_data(train_data_file, terms, split)
    add_head_params(params, head, label_emb_file, terms, train_df,
                    trainable_embeddings, normalize_embeddings, bias_init,
                    head_mode=head_mode, lap_lambda=lap_lambda, lap_topk=lap_topk)
    if mask_roots and head != 'dense' and head_mode == 'laplacian':
        root_ids = set(FUNC_DICT.values())
        params['lap_mask_cols'] = [i for i, t in enumerate(terms) if str(t) in root_ids]
        logging.info('Masking GO roots in semantic kNN graph, columns %s', params['lap_mask_cols'])
    if head != 'dense' or bias_init != 'zeros':
        # variants never overwrite the baseline files (data/model.h5, predictions.pkl, training.csv)
        tag = head_tag(head, trainable_embeddings, normalize_embeddings, bias_init,
                       head_mode=head_mode, lap_lambda=lap_lambda)
        if model_file == 'data/model.h5':
            model_file = 'data/model_%s.h5' % tag
        if out_file == 'data/predictions.pkl':
            out_file = 'data/predictions_%s.pkl' % tag
        if logger_file == 'data/training.csv':
            logger_file = 'data/training_%s.csv' % tag
        logging.info('Files: model=%s predictions=%s log=%s', model_file, out_file, logger_file)

    test_df = pd.read_pickle(test_data_file)
    terms_dict = {v: i for i, v in enumerate(terms)}
    nb_classes = len(terms)
    with tf.device('/' + device):
        test_steps = int(math.ceil(len(test_df) / batch_size))
        test_generator = DFGenerator(test_df, terms_dict,
                                     nb_classes, batch_size)
        if load:
            logging.info('Loading pretrained model')
            model = load_model(model_file, compile=False)
            model.compile(optimizer=Adam(learning_rate=3e-4), loss=params['loss'], jit_compile=False)
        else:
            logging.info('Creating a new model')
            model = create_model(nb_classes, params)
            
            logging.info("Training data size: %d" % len(train_df))
            logging.info("Validation data size: %d" % len(valid_df))
            checkpointer = ModelCheckpoint(
                filepath=model_file,
                monitor='val_loss',
                verbose=1, save_best_only=True)
            earlystopper = EarlyStopping(monitor='val_loss', patience=patience, verbose=1)
            logger = CSVLogger(logger_file)

            logging.info('Starting training the model')

            valid_steps = int(math.ceil(len(valid_df) / batch_size))
            train_steps = int(math.ceil(len(train_df) / batch_size))
            train_generator = DFGenerator(train_df, terms_dict,
                                          nb_classes, batch_size, shuffle=True)
            valid_generator = DFGenerator(valid_df, terms_dict,
                                          nb_classes, batch_size, shuffle=False)
    
            model.summary()
            model.fit(
                train_generator,
                steps_per_epoch=train_steps,
                epochs=epochs,
                validation_data=valid_generator,
                validation_steps=valid_steps,
                callbacks=[logger, checkpointer, earlystopper],
                verbose=2)
            logging.info('Loading best model')
            model = load_model(model_file, compile=False)
            model.compile(optimizer=Adam(learning_rate=3e-4), loss=params['loss'], jit_compile=False)

    
        logging.info('Evaluating model')
        loss = model.evaluate(test_generator, steps=test_steps)
        logging.info('Test loss %f' % loss)
        logging.info('Predicting')
        test_generator.reset()
        preds = model.predict(test_generator, steps=test_steps)
        
        # valid_steps = int(math.ceil(len(valid_df) / batch_size))
        # valid_generator = DFGenerator(valid_df, terms_dict,
        #                               nb_classes, batch_size)
        # logging.info('Predicting')
        # valid_generator.reset()
        # preds = model.predict_generator(valid_generator, steps=valid_steps)
        # valid_df.reset_index()
        # valid_df['preds'] = list(preds)
        # train_df.to_pickle('data/train_data_train.pkl')
        # valid_df.to_pickle('data/train_data_valid.pkl')
        
    test_labels = np.zeros((len(test_df), nb_classes), dtype=np.int32)
    for i, row in enumerate(test_df.itertuples()):
        for go_id in row.prop_annotations:
            if go_id in terms_dict:
                test_labels[i, terms_dict[go_id]] = 1
    logging.info('Computing performance:')
    roc_auc = compute_roc(test_labels, preds)
    logging.info('ROC AUC: %.2f' % (roc_auc,))
    test_df['labels'] = list(test_labels)
    test_df['preds'] = list(preds)
    
    logging.info('Saving predictions')
    test_df.to_pickle(out_file)

def default_params():
    """The DeepGOPlus hyper-parameters (unchanged). Shared with pilot_head.py."""
    return {
        'max_kernel': 129,
        'initializer': 'glorot_normal',
        'dense_depth': 0,
        'nb_filters': 512,
        'optimizer': Adam(learning_rate=3e-4),   # was Adam(lr=3e-4)
        'loss': 'binary_crossentropy'
    }


def head_tag(head, trainable, normalize, bias_init, head_mode='subspace', lap_lambda=50.0):
    """File-name tag. Preserves legacy tags and gives Laplacian runs distinct names."""
    if head == 'dense':
        return 'dense' + ('_prior' if bias_init == 'prior' else '')
    if head_mode == 'laplacian':
        return '%s_lap%d%s' % (head, int(round(lap_lambda)),
                               '_prior' if bias_init == 'prior' else '')
    return (head + ('_norm' if normalize else '') + ('_prior' if bias_init == 'prior' else '')
            + ('_trainable' if trainable else ''))


def add_head_params(params, head, label_emb_file, terms, train_df,
                    trainable, normalize, bias_init,
                    head_mode='laplacian', lap_lambda=50.0, lap_topk=16):
    """Put the output-head settings into params. Used by deepgoplus.py and pilot_head.py,
    so both build exactly the same model."""
    params['head_mode'] = head_mode
    params['lap_lambda'] = float(lap_lambda)
    params['lap_topk'] = int(lap_topk)
    if bias_init == 'prior':
        # frequencies from the training part only (never validation or test)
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
        params['class_weights'] = adaptive_class_weights(train_df['prop_annotations'].values, terms)
    logging.info('Output head: %s mode=%s embeddings from %s, shape %s, trainable=%s, '
                 'unit-length rows=%s, bias init=%s, lap_lambda=%.1f, lap_topk=%d',
                 head, head_mode, emb_file, params['label_emb'].shape, trainable,
                 normalize, bias_init, lap_lambda, lap_topk)
    return params


def compute_roc(labels, preds):
    # Compute ROC curve and ROC area for each class
    fpr, tpr, _ = roc_curve(labels.flatten(), preds.flatten())
    roc_auc = auc(fpr, tpr)
    return roc_auc


def create_model(nb_classes, params):
    inp_hot = Input(shape=(MAXLEN, 21), dtype=np.float32)
    
    kernels = range(8, params['max_kernel'], 8)
    nets = []
    for i in range(len(kernels)):
        conv = Conv1D(
            filters=params['nb_filters'],
            kernel_size=kernels[i],
            padding='valid',
            name='conv_' + str(i),
            kernel_initializer=params['initializer'])(inp_hot)
        # print(conv.get_shape())
        pool = MaxPooling1D(
            pool_size=MAXLEN - kernels[i] + 1, name='pool_' + str(i))(conv)
        flat = Flatten(name='flat_' + str(i))(pool)
        nets.append(flat)

    net = Concatenate(axis=1)(nets)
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
            # legacy GO-term embedding subspace head: score_t = sigmoid(p . e_t + b_t)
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
    model.summary()
    model.compile(
        optimizer=params['optimizer'],
        loss=params['loss'],
        jit_compile=False)
    logging.info('Compilation finished')

    return model



def load_data(data_file, terms, split):
    df = pd.read_pickle(data_file)
    n = len(df)
    # Split train/valid
    n = len(df)
    index = np.arange(n)
    train_n = int(n * split)
    np.random.seed(seed=0)
    np.random.shuffle(index)
    train_df = df.iloc[index[:train_n]]
    valid_df = df.iloc[index[train_n:]]

    return train_df, valid_df
    

_AA_LUT = np.zeros(256, dtype=np.uint8)
for _ch, _idx in AAINDEX.items():
    _AA_LUT[ord(_ch)] = _idx
_ONEHOT_EYE = np.eye(21, dtype=np.float32)


class DFGenerator(Sequence):

    def __init__(self, df, terms_dict, nb_classes, batch_size, shuffle=False):
        self.start = 0
        self.size = len(df)
        self.batch_size = batch_size
        self.nb_classes = nb_classes
        self.terms_dict = terms_dict
        self.shuffle = shuffle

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
            np.random.shuffle(self.indices)

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)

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
