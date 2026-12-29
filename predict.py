import argparse
from pathlib import Path
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument('image', type=Path)
args = parser.parse_args()
model = tf.keras.models.load_model(Path(__file__).resolve().parent/'models'/'deepfake_detector.keras')
img = tf.keras.utils.load_img(args.image, target_size=(128,128))
p = float(model.predict(np.expand_dims(tf.keras.utils.img_to_array(img),0),verbose=0)[0,0])
label = 'FAKE' if p >= .5 else 'REAL'
score = max(p,1-p)
print(f'Prediction: {label}\nModel score: {score:.2%}')
plt.imshow(img); plt.title(f'{label} | Model score: {score:.2%}'); plt.axis('off'); plt.show()
