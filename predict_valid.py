#!/usr/bin/env python
"""Predict validation proteins with a trained clean-room checkpoint (`compile=False` safe)."""
import importlib.util
import logging
import os
import sys

import click as ck
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam

import label_emb_head  # noqa: F401 - registers custom Keras layers

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')


@ck.command()
@ck.option('--model-file', default='data/model.h5')
@ck.option('--terms-file', default='data/terms.pkl')
@ck.option('--valid-file', default='data/valid_data.pkl')
@ck.option('--out-file', default='data/valid_predictions.pkl')
@ck.option('--batch-size', default=64, type=int)
@ck.option('--training-csv', default=None)
def main(model_file, terms_file, valid_file, out_file, batch_size, training_csv):
    src = open('deepgoplus.py').read()
    if "__name__ == '__main__'" not in src and '__name__ == "__main__"' not in src:
        sys.exit('deepgoplus.py has no __main__ guard. Aborting.')
    spec = importlib.util.spec_from_file_location('dgp_module', 'deepgoplus.py')
    dgp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dgp)

    terms = pd.read_pickle(terms_file)['terms'].values.flatten()
    terms_dict = {v: i for i, v in enumerate(terms)}
    df = pd.read_pickle(valid_file).reset_index(drop=True)
    steps = int(np.ceil(len(df) / batch_size))
    gen = dgp.DFGenerator(df, terms_dict, len(terms), batch_size, shuffle=False)

    model = load_model(model_file, compile=False)
    model.compile(optimizer=Adam(learning_rate=3e-4), loss='binary_crossentropy', jit_compile=False)
    logging.info('Evaluating on %d validation proteins', len(df))
    loss = model.evaluate(gen, steps=steps, verbose=0)
    logging.info('VALIDATION LOSS: %.5f', loss)
    if training_csv and os.path.isfile(training_csv):
        best = pd.read_csv(training_csv)['val_loss'].min()
        ok = abs(best - loss) < 1e-2
        logging.info('best val_loss in %s: %.5f -> %s', training_csv, best,
                     'MATCH' if ok else 'MISMATCH')

    gen.reset()
    preds = model.predict(gen, steps=steps, verbose=0).astype(np.float32)
    assert preds.shape == (len(df), len(terms)), preds.shape
    df['preds'] = list(preds)
    os.makedirs(os.path.dirname(os.path.abspath(out_file)), exist_ok=True)
    df.to_pickle(out_file)
    logging.info('Saved %s', out_file)


if __name__ == '__main__':
    main()
