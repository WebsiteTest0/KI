#!/usr/bin/env python3
"""
MNIST MLP Trainer & Exporter (TensorFlow/Keras)
Trainiert auf echtem MNIST und exportiert als JSON für Flutter.

    pip install tensorflow
    python train_and_export.py --epochs 20 --output ../assets/model_weights.json
"""
import argparse, json, os, sys
import numpy as np

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--hidden1', type=int, default=128)
    p.add_argument('--hidden2', type=int, default=64)
    p.add_argument('--output', type=str, default=None)
    return p.parse_args()

def center_image(img):
    rows, cols = np.any(img > 0.05, axis=1), np.any(img > 0.05, axis=0)
    if not np.any(rows) or not np.any(cols): return img
    rmin, rmax = np.where(rows)[0][[0,-1]]
    cmin, cmax = np.where(cols)[0][[0,-1]]
    cropped = img[rmin:rmax+1, cmin:cmax+1]
    h, w = cropped.shape
    s = 20 / max(h, w)
    nh, nw = max(1, int(round(h*s))), max(1, int(round(w*s)))
    fitted = np.zeros((nh, nw))
    for r in range(nh):
        for c in range(nw):
            fitted[r,c] = cropped[min(int(r/nh*h),h-1), min(int(c/nw*w),w-1)]
    total = fitted.sum()
    if total > 0:
        ri, ci = np.mgrid[0:nh, 0:nw]
        cr, cc = (ri*fitted).sum()/total, (ci*fitted).sum()/total
    else: cr, cc = nh/2, nw/2
    result = np.zeros((28,28))
    offr, offc = int(round(14-cr)), int(round(14-cc))
    for r in range(nh):
        for c in range(nw):
            dr, dc = r+offr, c+offc
            if 0<=dr<28 and 0<=dc<28: result[dr,dc] = fitted[r,c]
    return result

def main():
    args = parse_args()
    print("Importing TensorFlow...")
    try:
        from tensorflow import keras
        from tensorflow.keras import layers
        import tensorflow as tf
        print(f"  TensorFlow {tf.__version__}")
    except ImportError:
        print("ERROR: pip install tensorflow"); sys.exit(1)

    out = args.output or os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'assets', 'model_weights.json')
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)

    print("\nLoading MNIST...")
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    x_train, x_test = x_train.astype('float32')/255, x_test.astype('float32')/255

    print("Centering images...")
    for i in range(len(x_train)):
        x_train[i] = center_image(x_train[i])
    for i in range(len(x_test)):
        x_test[i] = center_image(x_test[i])

    arch = [784, args.hidden1, args.hidden2, 10]
    print(f"\nModel: {' → '.join(map(str, arch))}")

    model = keras.Sequential([
        layers.Input(shape=(784,)),
        layers.Dense(args.hidden1, activation='relu', name='hidden_1'),
        layers.Dense(args.hidden2, activation='relu', name='hidden_2'),
        layers.Dense(10, activation='softmax', name='output'),
    ])
    model.compile(optimizer=keras.optimizers.Adam(args.lr), loss='categorical_crossentropy', metrics=['accuracy'])

    x_train_flat = x_train.reshape(-1, 784)
    x_test_flat = x_test.reshape(-1, 784)

    model.fit(x_train_flat, keras.utils.to_categorical(y_train), epochs=args.epochs,
              batch_size=args.batch_size, validation_split=0.1, callbacks=[
                  keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-5),
                  keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True)])

    _, acc = model.evaluate(x_test_flat, keras.utils.to_categorical(y_test), verbose=0)
    print(f"\nTest accuracy: {acc*100:.2f}%")

    data = {'architecture': arch, 'layers': []}
    for layer in model.layers:
        w = layer.get_weights()
        if len(w) == 2:
            data['layers'].append({
                'name': layer.name, 'weights': w[0].tolist(), 'biases': w[1].tolist(),
                'activation': layer.get_config().get('activation', 'linear'),
                'input_size': w[0].shape[0], 'output_size': w[0].shape[1]})

    with open(out, 'w') as f: json.dump(data, f)
    print(f"Exported: {os.path.abspath(out)} ({os.path.getsize(out)/1024/1024:.2f} MB)")

if __name__ == '__main__': main()
