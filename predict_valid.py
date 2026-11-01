#!/usr/bin/env python
"""Predict the validation proteins with the trained model (data/model.h5).

Double-check built in: the validation loss printed here should match the
best val_loss in the training CSV of the same run (0.02051 for the CAFA 5
baseline, data/training.csv). Pass that file with --training-csv and the script
compares them for you. A mismatch means the re-created split is not the one
used in training, or the wrong model file was loaded.
"""
import importlib.util
import logging
import sys

import click as ck
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')


@ck.command()
@ck.option('--model-file', default='data/model.h5')
@ck.option('--terms-file', default='data/terms.pkl')
@ck.option('--valid-file', default='data/valid_data.pkl')
@ck.option('--out-file', default='data/valid_predictions.pkl')
@ck.option('--batch-size', default=16, help='Use the batch size of the training run so the loss is comparable')
@ck.option('--training-csv', default=None, help='Training log of the same run, e.g. data/training.csv')
def main(model_file, terms_file, valid_file, out_file, batch_size, training_csv):
    # deepgoplus.py cannot be imported by name (the deepgoplus/ folder shadows it),
    # so load it from its path. Refuse if importing could start a training run.
    src = open('deepgoplus.py').read()
    if "__name__ == '__main__'" not in src and '__name__ == "__main__"' not in src:
        sys.exit('deepgoplus.py has no __main__ guard: importing it might start training. Aborting.')
    spec = importlib.util.spec_from_file_location('dgp_module', 'deepgoplus.py')
    dgp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dgp)

    terms = pd.read_pickle(terms_file)['terms'].values.flatten()
    terms_dict = {v: i for i, v in enumerate(terms)}
    df = pd.read_pickle(valid_file).reset_index(drop=True)
    steps = int(np.ceil(len(df) / batch_size))
    gen = dgp.DFGenerator(df, terms_dict, len(terms), batch_size)

    model = load_model(model_file)
    logging.info('Evaluating on %d validation proteins', len(df))
    loss = model.evaluate(gen, steps=steps)
    logging.info('VALIDATION LOSS: %.5f', loss)
    if training_csv:
        best = pd.read_csv(training_csv)['val_loss'].min()
        ok = abs(best - loss) < 1e-3 * max(1.0, abs(best)) * 10
        logging.info('best val_loss in %s: %.5f  -> %s', training_csv, best,
                     'MATCH' if ok else 'MISMATCH: check the split and the model file')

    logging.info('Predicting')
    preds = model.predict(gen, steps=steps)
    assert preds.shape == (len(df), len(terms)), preds.shape
    df['preds'] = list(preds)
    df.to_pickle(out_file)
    logging.info('Saved %s', out_file)


if __name__ == '__main__':
    main()
