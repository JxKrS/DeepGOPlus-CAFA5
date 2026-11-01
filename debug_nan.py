import importlib.util
import numpy as np, pandas as pd, tensorflow as tf
from tensorflow.keras.optimizers import Adam

spec = importlib.util.spec_from_file_location("dgp_script", "deepgoplus.py")
dgp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dgp)
create_model, DFGenerator = dgp.create_model, dgp.DFGenerator

terms = pd.read_pickle('data/terms.pkl')['terms'].values.flatten()
terms_dict = {t: i for i, t in enumerate(terms)}
df = pd.read_pickle('data/train_data.pkl')
print('proteins:', len(df), '| classes:', len(terms))

gen = DFGenerator(df.iloc[:256], terms_dict, len(terms), 32)
x, y = gen[0]
print('x', x.shape, x.dtype, 'NaN:', np.isnan(x).any(), 'Inf:', np.isinf(x).any())
print('x sum per seq (expect ~constant, e.g. 2000):', x.sum(axis=(1, 2))[:8])
print('y', y.shape, 'labels per protein:', y.sum(axis=1)[:8])

params = {'max_kernel': 33, 'initializer': 'glorot_normal',
          'dense_depth': 0, 'nb_filters': 32,
          'optimizer': Adam(learning_rate=3e-4), 'loss': 'binary_crossentropy'}

for dev in ['/cpu:0', '/gpu:0']:
    with tf.device(dev):
        p = dict(params)
        p['optimizer'] = Adam(learning_rate=3e-4)   # fresh optimizer per model, created inside the device scope
        m = create_model(len(terms), p)
        print(dev, 'loss on 1st batch:', m.train_on_batch(x, y))
