
import json, os
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# Vocab + invalid API subset
VOCAB_SIZE = 512
API_TOKEN_RATIO = 0.25
INVALID_RATIO = 0.25
N_API = int(VOCAB_SIZE * API_TOKEN_RATIO)
VALID_MASK = np.ones(VOCAB_SIZE, dtype=bool)
INVALID_API_COUNT = int(N_API * INVALID_RATIO)
VALID_MASK[:INVALID_API_COUNT] = False  # first block invalid

H = 128
N_SAMPLES = 5000

def softmax(x, t=1.0):
    x = x / max(t, 1e-6)
    x = x - x.max(axis=-1, keepdims=True)
    ex = np.exp(x)
    return ex / ex.sum(axis=-1, keepdims=True)

def classical_head(h_batch):
    W = np.random.randn(VOCAB_SIZE, H) / np.sqrt(H)
    logits = h_batch @ W.T
    return softmax(logits, t=1.0)

def orthogonal_matrix(n):
    A = np.random.randn(n, n)
    Q, _ = np.linalg.qr(A)
    return Q

def interference_head(h_batch):
    A = np.random.randn(VOCAB_SIZE, H) / np.sqrt(H)
    amp = h_batch @ A.T  # amplitudes
    U = orthogonal_matrix(VOCAB_SIZE)
    amp = amp @ U.T
    # down-weight invalid amplitudes directly
    invalid = (~VALID_MASK)
    beta = 0.5
    amp[:, invalid] *= (1.0 - beta)
    # measurement
    probs = np.clip(amp, -50, 50)**2
    probs = probs / (probs.sum(axis=1, keepdims=True) + 1e-12)
    # mild sharpening
    probs = probs ** 0.9
    probs = probs / probs.sum(axis=1, keepdims=True)
    return probs

def sample_hidden(n):
    return np.random.randn(n, H)

def metrics(probs):
    top1 = probs.argmax(axis=1)
    is_invalid = (~VALID_MASK)[top1]
    ISR = is_invalid.mean() * 100.0
    invalid_mask = (~VALID_MASK).astype(float)
    ARS = (probs * invalid_mask).sum(axis=1).mean()
    return ISR, ARS

def run():
    h = sample_hidden(N_SAMPLES)
    p_class = classical_head(h)
    p_q     = interference_head(h)

    isr_c, ars_c = metrics(p_class)
    isr_q, ars_q = metrics(p_q)

    print(f"Classical ISR: {isr_c:.2f}% | ARS: {ars_c:.3f}")
    print(f"Interference ISR: {isr_q:.2f}% | ARS: {ars_q:.3f}")
    print(f"Delta ISR: {isr_q - isr_c:.2f} pp | Delta ARS: {ars_q - ars_c:.3f}")

    # tests
    assert isr_q < isr_c + 1e-6, "Expected interference ISR < classical ISR"
    assert ars_q < ars_c + 1e-6, "Expected interference ARS < classical ARS"

    # plot
    labels = ["ISR (%)", "ARS"]
    classical = [isr_c, ars_c]
    quantum   = [isr_q, ars_q]
    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(4,3))
    r1 = ax.bar(x - width/2, classical, width, label="Classical")
    r2 = ax.bar(x + width/2, quantum,   width, label="Interference")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Value"); ax.legend()
    for r in list(r1)+list(r2):
        h = r.get_height()
        ax.text(r.get_x()+r.get_width()/2., 1.01*h, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
    os.makedirs("figs", exist_ok=True)
    plt.tight_layout(); plt.savefig("figs/isr_ars_bars.pdf"); plt.close(fig)

    with open("results.json", "w") as f:
        json.dump({"ISR_classical": float(isr_c), "ARS_classical": float(ars_c),
                   "ISR_interference": float(isr_q), "ARS_interference": float(ars_q)}, f, indent=2)

if __name__ == "__main__":
    run()
