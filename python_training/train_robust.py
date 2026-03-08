"""
Robustes MNIST MLP Training (Pure NumPy — kein TensorFlow nötig)
Für richtig gutes Training: train_and_export.py mit echtem MNIST nutzen.
"""
import numpy as np
import json, os, sys

np.random.seed(42)

def blank():
    return np.zeros((28, 28), dtype=np.float64)

def draw_line(img, r0, c0, r1, c1, thickness=2):
    steps = max(abs(r1-r0), abs(c1-c0), 1) * 4
    for t in np.linspace(0, 1, steps):
        r, c = r0 + t*(r1-r0), c0 + t*(c1-c0)
        ri, ci = int(round(r)), int(round(c))
        for dr in range(-thickness, thickness+1):
            for dc in range(-thickness, thickness+1):
                if dr*dr+dc*dc <= (thickness+0.5)**2:
                    rr, cc = ri+dr, ci+dc
                    if 0 <= rr < 28 and 0 <= cc < 28:
                        img[rr, cc] = min(1.0, img[rr, cc] + 0.95)

def draw_arc(img, cr, cc, rx, ry, start_deg, end_deg, thickness=2):
    for deg in np.linspace(start_deg, end_deg, abs(end_deg-start_deg)*2+1):
        angle = np.radians(deg)
        for t in np.linspace(-thickness, thickness, thickness*4+1):
            r = int(round(cr + (ry+t)*np.sin(angle)))
            c = int(round(cc + (rx+t)*np.cos(angle)))
            if 0 <= r < 28 and 0 <= c < 28:
                img[r, c] = min(1.0, img[r, c]+0.95)

def draw_circle(img, cr, cc, radius, thickness=2):
    draw_arc(img, cr, cc, radius, radius, 0, 360, thickness)

def draw_ellipse(img, cr, cc, rx, ry, thickness=2):
    draw_arc(img, cr, cc, rx, ry, 0, 360, thickness)

def make_digit_templates():
    T = {d: [] for d in range(10)}

    for params in [(14,14,6,10), (14,14,8,8), (14,14,8,9), (14,14,5,7), (14,13,6,10)]:
        img = blank(); draw_ellipse(img, *params, 2); T[0].append(img)

    for _ in range(5):
        img = blank()
        xoff = np.random.randint(-2, 3)
        draw_line(img, 4, 14+xoff, 24, 14+xoff, 2)
        if np.random.random() > 0.5: draw_line(img, 23, 10+xoff, 23, 18+xoff, 1)
        if np.random.random() > 0.5: draw_line(img, 6, 14+xoff, 9, 10+xoff, 1)
        T[1].append(img)

    for i in range(5):
        img = blank()
        draw_arc(img, 8+i%2, 14, 7, 5+i%2, 200-10*i, 380, 2)
        draw_line(img, 13, 20, 22, 7, 2); draw_line(img, 22, 7, 22, 21, 2)
        T[2].append(img)

    for i in range(6):
        img = blank()
        draw_arc(img, 9, 12+i%2, 7+i%3, 5, 220+10*i, 490, 2)
        draw_arc(img, 19, 12+i%2, 7+i%3, 5+i%2, 220+10*i, 490, 2)
        T[3].append(img)

    for _ in range(4):
        img = blank()
        off = np.random.randint(-1, 2)
        draw_line(img, 4, 15+off, 16, 7+off, 2)
        draw_line(img, 16, 7+off, 16, 22, 2)
        draw_line(img, 4, 15+off, 24, 15+off, 2)
        T[4].append(img)

    for i in range(5):
        img = blank()
        draw_line(img, 5, 7+i%2, 5, 21, 2)
        draw_line(img, 5, 7+i%2, 13, 7+i%2, 2)
        draw_arc(img, 17, 13, 7, 5+i%2, 250, 490, 2)
        T[5].append(img)

    for i in range(4):
        img = blank()
        draw_arc(img, 11, 14, 6, 8, 50+10*i, 180, 2)
        draw_circle(img, 18, 14, 6-i%2, 2)
        T[6].append(img)

    for i in range(4):
        img = blank()
        draw_line(img, 5, 6, 5, 22, 2)
        draw_line(img, 5, 22, 24, 11+i, 2)
        if i % 2 == 1: draw_line(img, 14, 10, 14, 18, 1)
        T[7].append(img)

    for i in range(4):
        img = blank()
        draw_circle(img, 9, 14, 5+i%2, 2)
        draw_circle(img, 19+i%2, 14, 6, 2)
        T[8].append(img)

    for i in range(6):
        img = blank()
        draw_circle(img, 10, 14, 5+i%2, 2)
        draw_line(img, 16, 19+i%2, 24, 13+i%3, 2)
        T[9].append(img)

    return T

def center_image(img):
    rows = np.any(img > 0.05, axis=1); cols = np.any(img > 0.05, axis=0)
    if not np.any(rows) or not np.any(cols): return img
    rmin, rmax = np.where(rows)[0][[0,-1]]
    cmin, cmax = np.where(cols)[0][[0,-1]]
    cropped = img[rmin:rmax+1, cmin:cmax+1]
    h, w = cropped.shape
    scale = 20 / max(h, w)
    new_h, new_w = max(1, int(round(h*scale))), max(1, int(round(w*scale)))
    fitted = np.zeros((new_h, new_w))
    for r in range(new_h):
        for c in range(new_w):
            fitted[r, c] = cropped[min(int(r/new_h*h), h-1), min(int(c/new_w*w), w-1)]
    total = fitted.sum()
    if total > 0:
        ri, ci = np.mgrid[0:new_h, 0:new_w]
        com_r, com_c = (ri*fitted).sum()/total, (ci*fitted).sum()/total
    else:
        com_r, com_c = new_h/2, new_w/2
    result = np.zeros((28, 28))
    off_r, off_c = int(round(14-com_r)), int(round(14-com_c))
    for r in range(new_h):
        for c in range(new_w):
            dr, dc = r+off_r, c+off_c
            if 0 <= dr < 28 and 0 <= dc < 28: result[dr, dc] = fitted[r, c]
    return result

def gaussian_blur(img, sigma=1.0):
    size = int(3*sigma)*2+1; center = size//2
    kernel = np.zeros((size, size))
    for i in range(size):
        for j in range(size):
            kernel[i,j] = np.exp(-((i-center)**2+(j-center)**2)/(2*sigma**2))
    kernel /= kernel.sum()
    padded = np.pad(img, center, mode='constant')
    result = np.zeros_like(img)
    for r in range(28):
        for c in range(28):
            result[r, c] = np.sum(padded[r:r+size, c:c+size]*kernel)
    return result

def augment(img, strength='normal'):
    result = img.copy()
    sr = {'light':2,'normal':3,'strong':5}[strength]
    rot = {'light':0.1,'normal':0.2,'strong':0.3}[strength]
    sc = {'light':(0.9,1.1),'normal':(0.8,1.2),'strong':(0.7,1.3)}[strength]

    shift_r, shift_c = np.random.randint(-sr, sr+1), np.random.randint(-sr, sr+1)
    result = np.roll(np.roll(result, shift_r, 0), shift_c, 1)
    if shift_r > 0: result[:shift_r] = 0
    elif shift_r < 0: result[shift_r:] = 0
    if shift_c > 0: result[:,:shift_c] = 0
    elif shift_c < 0: result[:,shift_c:] = 0

    if np.random.random() > 0.3:
        a = np.random.uniform(-rot, rot)
        cos_a, sin_a = np.cos(a), np.sin(a)
        new = np.zeros_like(result)
        for r in range(28):
            for c in range(28):
                dr, dc = r-14, c-14
                sr2, sc2 = int(round(14+dr*cos_a-dc*sin_a)), int(round(14+dr*sin_a+dc*cos_a))
                if 0 <= sr2 < 28 and 0 <= sc2 < 28: new[r,c] = result[sr2,sc2]
        result = new

    if np.random.random() > 0.3:
        s = np.random.uniform(*sc)
        new = np.zeros_like(result)
        for r in range(28):
            for c in range(28):
                sr2, sc2 = int(round(14+(r-14)/s)), int(round(14+(c-14)/s))
                if 0 <= sr2 < 28 and 0 <= sc2 < 28: new[r,c] = result[sr2,sc2]
        result = new

    result += np.random.randn(28,28)*np.random.uniform(0.03,0.10)
    result *= np.random.uniform(0.7, 1.3)
    return np.clip(result, 0, 1)

def generate_dataset(templates, per_digit=1000, strength='normal'):
    X, y = [], []
    for d in range(10):
        per_t = per_digit // len(templates[d])
        for t in templates[d]:
            centered = center_image(gaussian_blur(t, 0.8))
            for _ in range(per_t):
                X.append(center_image(augment(centered, strength)).flatten())
                y.append(d)
    X, y = np.array(X), np.array(y)
    perm = np.random.permutation(len(X))
    return X[perm], y[perm]

def relu(z): return np.maximum(0, z)
def relu_d(z): return (z > 0).astype(float)
def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)
def one_hot(y, n=10):
    oh = np.zeros((len(y), n)); oh[np.arange(len(y)), y] = 1; return oh

class MLP:
    def __init__(self, sizes):
        self.sizes = sizes
        self.W = [np.random.randn(sizes[i], sizes[i+1])*np.sqrt(2/sizes[i]) for i in range(len(sizes)-1)]
        self.b = [np.zeros(sizes[i+1]) for i in range(len(sizes)-1)]
        self.mW = [np.zeros_like(w) for w in self.W]
        self.vW = [np.zeros_like(w) for w in self.W]
        self.mb = [np.zeros_like(b) for b in self.b]
        self.vb = [np.zeros_like(b) for b in self.b]
        self.t = 0

    def forward(self, X):
        self.zs, self.acts = [], [X]
        cur = X
        for i in range(len(self.W)):
            z = cur @ self.W[i] + self.b[i]
            self.zs.append(z)
            a = softmax(z) if i == len(self.W)-1 else relu(z)
            self.acts.append(a); cur = a
        return cur

    def backward(self, yoh, lr):
        self.t += 1
        bs = yoh.shape[0]
        delta = self.acts[-1] - yoh
        for i in range(len(self.W)-1, -1, -1):
            gW = self.acts[i].T @ delta / bs
            gb = delta.mean(axis=0)
            if i > 0: delta = (delta @ self.W[i].T) * relu_d(self.zs[i-1])
            b1, b2, eps = 0.9, 0.999, 1e-8
            self.mW[i] = b1*self.mW[i]+(1-b1)*gW
            self.vW[i] = b2*self.vW[i]+(1-b2)*gW**2
            self.mb[i] = b1*self.mb[i]+(1-b1)*gb
            self.vb[i] = b2*self.vb[i]+(1-b2)*gb**2
            self.W[i] -= lr*self.mW[i]/(1-b1**self.t)/(np.sqrt(self.vW[i]/(1-b2**self.t))+eps)
            self.b[i] -= lr*self.mb[i]/(1-b1**self.t)/(np.sqrt(self.vb[i]/(1-b2**self.t))+eps)

    def predict(self, X): return np.argmax(self.forward(X), axis=1)
    def accuracy(self, X, y): return np.mean(self.predict(X) == y)

    def export_json(self, path):
        data = {'architecture': self.sizes, 'layers': []}
        acts = ['relu']*(len(self.W)-1)+['softmax']
        names = [f'hidden_{i+1}' for i in range(len(self.W)-1)]+['output']
        for i in range(len(self.W)):
            data['layers'].append({
                'name': names[i], 'weights': self.W[i].tolist(), 'biases': self.b[i].tolist(),
                'activation': acts[i], 'input_size': self.sizes[i], 'output_size': self.sizes[i+1]
            })
        with open(path, 'w') as f: json.dump(data, f)
        return os.path.getsize(path)/(1024*1024)

def main():
    print("="*50 + "\n  MNIST MLP Training (NumPy)\n" + "="*50)
    templates = make_digit_templates()
    total = sum(len(v) for v in templates.values())
    print(f"\n  {total} Vorlagen")

    X_train, y_train = generate_dataset(templates, 1200, 'normal')
    Xs, ys = generate_dataset(templates, 400, 'strong')
    X_train = np.vstack([X_train, Xs]); y_train = np.concatenate([y_train, ys])
    X_val, y_val = generate_dataset(templates, 200, 'light')
    print(f"  {len(X_train)} Train / {len(X_val)} Val")

    model = MLP([784, 128, 64, 10])
    best_val, bestW, bestb = 0, None, None

    for ep in range(80):
        perm = np.random.permutation(len(X_train))
        Xs, ys = X_train[perm], y_train[perm]
        lr = 0.002 * (0.5 ** (ep // 30))
        for s in range(0, len(X_train), 64):
            model.forward(Xs[s:s+64])
            model.backward(one_hot(ys[s:s+64]), lr)
        va = model.accuracy(X_val, y_val)
        if va > best_val:
            best_val = va; bestW = [w.copy() for w in model.W]; bestb = [b.copy() for b in model.b]
        if (ep+1) % 10 == 0:
            print(f"  Ep {ep+1:3d} | Train: {model.accuracy(X_train,y_train)*100:.1f}% | Val: {va*100:.1f}%")

    model.W, model.b = bestW, bestb
    print(f"\n  Beste Val: {best_val*100:.1f}%")

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'assets', 'model_weights.json')
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    sz = model.export_json(out)
    print(f"  Export: {os.path.abspath(out)} ({sz:.2f} MB)")

    for d in range(10):
        t = center_image(gaussian_blur(templates[d][0], 0.8))
        probs = model.forward(t.flatten().reshape(1,-1))[0]
        pred = np.argmax(probs)
        print(f"    {'✓' if pred==d else '✗'} {d} → {pred} ({probs[pred]*100:.0f}%)")

if __name__ == "__main__":
    main()
