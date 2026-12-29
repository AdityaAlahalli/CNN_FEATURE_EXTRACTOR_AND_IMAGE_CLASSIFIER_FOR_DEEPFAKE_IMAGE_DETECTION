import argparse
from pathlib import Path
import kagglehub
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--limit', type=int, default=0, help='Maximum images per class per split; 0 uses all images')
    parser.add_argument('--data', type=Path, help='Existing dataset directory')
    args = parser.parse_args()
    tf.keras.utils.set_random_seed(42)
    out = ROOT / 'outputs'; out.mkdir(exist_ok=True)
    models = ROOT / 'models'; models.mkdir(exist_ok=True)
    root = args.data or Path(kagglehub.dataset_download('xhlulu/140k-real-and-fake-faces'))
    data = next((p for p in [root, *root.rglob('*')] if p.is_dir() and all((p / s / c).is_dir() for s in ('train','valid','test') for c in ('real','fake'))), None)
    if data is None:
        raise FileNotFoundError('Expected train/valid/test folders containing real and fake subfolders')
    def load(split):
        paths, labels = [], []
        rng = np.random.default_rng(42)
        for label, name in enumerate(('real','fake')):
            items = sorted(str(p) for p in (data / split / name).rglob('*') if p.suffix.lower() in ('.jpg','.jpeg','.png'))
            if not items: raise ValueError(f'No images: {split}/{name}')
            if args.limit: items = rng.permutation(items)[:args.limit].tolist()
            paths.extend(items); labels.extend([label]*len(items))
        ds = tf.data.Dataset.from_tensor_slices((paths, np.array(labels, dtype=np.float32)))
        if split == 'train': ds = ds.shuffle(min(len(paths), 8192), seed=42)
        def decode(path, label):
            img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
            img.set_shape([None,None,3])
            return tf.image.resize(img, (128,128)), tf.reshape(label, (1,))
        print(split, len(paths), 'images')
        return ds.map(decode, num_parallel_calls=tf.data.AUTOTUNE).batch(32).prefetch(tf.data.AUTOTUNE)
    train, valid, test = [load(s) for s in ('train','valid','test')]
    base = tf.keras.applications.MobileNetV2(input_shape=(128,128,3), include_top=False, weights='imagenet')
    base.trainable = False
    L = tf.keras.layers
    inputs = L.Input((128,128,3))
    x = L.RandomFlip('horizontal')(inputs)
    x = L.Rescaling(1/127.5, offset=-1)(x)
    x = base(x, training=False)
    x = L.GlobalAveragePooling2D()(x)
    x = L.Dense(128, activation='relu')(x)
    x = L.Dropout(.3)(x)
    model = tf.keras.Model(inputs, L.Dense(1, activation='sigmoid')(x))
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model.summary()
    h = model.fit(train, validation_data=valid, epochs=args.epochs, callbacks=[tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True), tf.keras.callbacks.ModelCheckpoint(str(models/'best.keras'), save_best_only=True)])
    model.save(models/'deepfake_detector.keras')
    for metric in ('accuracy','loss'):
        plt.figure(); plt.plot(h.history[metric], label='Training'); plt.plot(h.history['val_'+metric], label='Validation'); plt.xlabel('Epoch (zero-based)'); plt.ylabel(metric); plt.legend(); plt.tight_layout(); plt.savefig(out/f'{metric}_graph.png', dpi=180); plt.close()
    loss, acc = model.evaluate(test)
    actual = np.concatenate([y.numpy().ravel() for _,y in test]).astype(int)
    pred = (model.predict(test).ravel() >= .5).astype(int)
    report = f'Test accuracy: {acc:.2%}\nTest loss: {loss:.4f}\n' + classification_report(actual,pred,labels=[0,1],target_names=['REAL','FAKE'],zero_division=0)
    print(report); (out/'evaluation.txt').write_text(report)
    ConfusionMatrixDisplay.from_predictions(actual,pred,labels=[0,1],display_labels=['REAL','FAKE'],cmap='Blues'); plt.tight_layout(); plt.savefig(out/'confusion_matrix.png',dpi=180); plt.close()
    for ds, filename in [(train,'dataset_samples.png'),(test.unbatch().shuffle(2048,seed=42).batch(12),'prediction_results.png')]:
        images, labels = next(iter(ds)); scores = model.predict(images[:12],verbose=0).ravel()
        fig, axes = plt.subplots(3,4,figsize=(12,9))
        for i, ax in enumerate(axes.flat):
            ax.axis('off')
            if i >= min(len(images),12): continue
            ax.imshow(np.clip(images[i].numpy(),0,255).astype('uint8'))
            actual_name = ['REAL','FAKE'][int(labels[i].numpy().item())]
            predicted = ['REAL','FAKE'][int(scores[i]>=.5)]
            ax.set_title(actual_name if filename.startswith('dataset') else f'Actual: {actual_name}\nPredicted: {predicted}')
        fig.tight_layout(); fig.savefig(out/filename,dpi=180); plt.close(fig)

if __name__ == '__main__': main()
